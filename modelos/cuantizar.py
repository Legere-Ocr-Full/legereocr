"""Cuantización INT8 de los modelos ONNX de LegereOCR (herramienta EXPERIMENTAL, opt-in con ``LEGERE_INT8=1``).

Receta (VERIFICADA, no re-decidir): **static QDQ S8S8 per-channel, NO dynamic**.
La cuantización dynamic de ONNX Runtime solo toca MatMul/LSTM y el DBNet del
detector es casi todo Conv (62 Conv, 0 MatMul): dynamic apenas aportaría.
Static QDQ con calibración cuantiza los Conv y habilita las fusiones
QLinearConv (kernels VNNI ``MlasConvSymDispatchAvx512Vnni`` en CPUs con AVX-512 VNNI).

- ``op_types_to_quantize=["Conv"]``: se cuantiza el backbone convolucional y la
  cabeza queda en FP32 (ConvTranspose+Sigmoid en el det; MatMul/atención en el
  rec) — el mismo perfil que muestra el artefacto del rec ya publicado
  (38 Conv con QDQ per-channel axis=0, 13 MatMul intactos).
- ``per_channel=True`` (S8S8: activación y peso QInt8).
- ``reduce_range=False`` por defecto: el artefacto va destinado a CPUs con
  AVX-512 VNNI; ``--reduce-range`` solo para medir en CPUs sin VNNI (saturación de VPMADDUBSW).

Calibración SIN datos reales (política del repo): las páginas escaneadas
sintéticas de ``ejemplos/*.pdf`` renderizadas a varios DPI y preprocesadas con
EXACTAMENTE el mismo pipeline del motor (``deteccion.preprocesar`` para el det;
``recortar_caja``+``normalizar_recorte`` sobre las cajas del det FP32 para el rec).

Uso (desde la raíz del repo):
    .venv\\Scripts\\python.exe modelos\\cuantizar.py              # lo que falte
    .venv\\Scripts\\python.exe modelos\\cuantizar.py --forzar     # regenera todo
    .venv\\Scripts\\python.exe modelos\\cuantizar.py --solo det   # solo el detector
    .venv\\Scripts\\python.exe modelos\\cuantizar.py --reduce-range  # CPU sin VNNI

Requiere el paquete ``onnx`` (tooling de build, no dependencia de runtime).
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = RAIZ / "modelos"
EJEMPLOS = RAIZ / "ejemplos"
sys.path.insert(0, str(RAIZ))

from legereocr.ingesta.pdf import iterar_paginas_pdf  # noqa: E402
from legereocr.motores.deteccion import Detector, preprocesar  # noqa: E402
from legereocr.motores.reconocimiento import (  # noqa: E402
    normalizar_recorte, recortar_caja)

log = logging.getLogger("cuantizar")

RUTA_DET_FP32 = MODELOS / "ch_PP-OCRv5_det_mobile.onnx"
RUTA_DET_INT8 = MODELOS / "ch_PP-OCRv5_det_mobile_int8.onnx"
RUTA_REC_FP32 = MODELOS / "latin_PP-OCRv5_rec_mobile.onnx"
RUTA_REC_INT8 = MODELOS / "latin_PP-OCRv5_rec_mobile_int8.onnx"

DPIS_CALIBRACION = (150, 220, 300)       # variedad de tamaño de glifo
LIMITES_DET = (736, 960, 1280)           # mismos órdenes que det_limite_lado real
ANCHO_LOTE_REC = 320                     # bucket típico del rec
MAX_CROPS_REC = 300                      # "~300 crops del dominio"


def _paginas_calibracion() -> list[np.ndarray]:
    """Páginas BGR de los PDFs sintéticos de ejemplos/ a varios DPI."""
    pdfs = sorted(EJEMPLOS.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"sin PDFs de calibración en {EJEMPLOS}")
    imagenes: list[np.ndarray] = []
    for ruta in pdfs:
        for dpi in DPIS_CALIBRACION:
            for pagina in iterar_paginas_pdf(ruta, dpi=dpi):
                img = pagina.imagen
                if img is not None:
                    imagenes.append(img)
    log.info("calibración: %d renders (%d PDFs x %d DPIs)",
             len(imagenes), len(pdfs), len(DPIS_CALIBRACION))
    return imagenes


def _lector_det(imagenes: list[np.ndarray], nombre_entrada: str):
    """CalibrationDataReader del det: el preprocesado REAL del motor."""
    from onnxruntime.quantization import CalibrationDataReader

    class _Lector(CalibrationDataReader):
        def __init__(self) -> None:
            self._muestras = iter(
                [{nombre_entrada: preprocesar(img, limite)[0]}
                 for img in imagenes for limite in LIMITES_DET])

        def get_next(self):
            return next(self._muestras, None)

    return _Lector()


def _lector_rec(imagenes: list[np.ndarray], nombre_entrada: str):
    """CalibrationDataReader del rec: crops de las cajas del det FP32."""
    from onnxruntime.quantization import CalibrationDataReader

    detector = Detector(RUTA_DET_FP32)
    tensores: list[np.ndarray] = []
    for img in imagenes:
        for caja in detector.detectar(img):
            recorte = recortar_caja(img, caja)
            tensor, _ = normalizar_recorte(recorte, ANCHO_LOTE_REC)
            tensores.append(tensor[np.newaxis])      # [1,3,48,320]
            if len(tensores) >= MAX_CROPS_REC:
                break
        if len(tensores) >= MAX_CROPS_REC:
            break
    log.info("calibración rec: %d crops", len(tensores))

    class _Lector(CalibrationDataReader):
        def __init__(self) -> None:
            self._muestras = iter([{nombre_entrada: t} for t in tensores])

        def get_next(self):
            return next(self._muestras, None)

    return _Lector()


def _nombre_entrada(ruta: Path) -> str:
    import onnxruntime as ort

    sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
    return sesion.get_inputs()[0].name


def _preprocesar_grafo(ruta: Path) -> Path:
    """quant_pre_process (shape inference + optimización); si falla, el crudo."""
    from onnxruntime.quantization.shape_inference import quant_pre_process

    destino = Path(tempfile.mkdtemp(prefix="legere_quant_")) / ruta.name
    try:
        quant_pre_process(str(ruta), str(destino))
        return destino
    except Exception as exc:  # sympy ausente u otro tropiezo del tooling
        log.warning("quant_pre_process falló (%s); se calibra el grafo crudo", exc)
        return ruta


def cuantizar(fp32: Path, salida: Path, lector, reduce_range: bool) -> None:
    """Static QDQ S8S8 per-channel sobre los Conv."""
    from onnxruntime.quantization import (QuantFormat, QuantType,
                                          quantize_static)

    preparado = _preprocesar_grafo(fp32)
    quantize_static(
        str(preparado), str(salida), lector,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,     # S8S8
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=reduce_range,
        op_types_to_quantize=["Conv"],       # cabeza en FP32 (ver docstring)
    )
    log.info("%s: %.1f MB -> %.1f MB", salida.name,
             fp32.stat().st_size / 2**20, salida.stat().st_size / 2**20)


def _humo(ruta: Path, forma: tuple[int, ...]) -> None:
    """El artefacto carga en ORT y una inferencia dummy sale finita."""
    import onnxruntime as ort

    sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
    entrada = sesion.get_inputs()[0].name
    salida = sesion.run(None, {entrada: np.zeros(forma, dtype=np.float32)})[0]
    if not np.isfinite(salida).all():
        raise SystemExit(f"humo de {ruta.name}: salida no finita")
    log.info("humo %s: salida %s OK", ruta.name, salida.shape)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--solo", choices=("det", "rec"),
                        help="cuantizar solo ese modelo")
    parser.add_argument("--forzar", action="store_true",
                        help="regenerar aunque el artefacto exista")
    parser.add_argument("--reduce-range", action="store_true",
                        help="pesos a 7 bits (solo para medir en CPUs sin VNNI)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    objetivos = []
    if args.solo in (None, "det"):
        objetivos.append(("det", RUTA_DET_FP32, RUTA_DET_INT8, (1, 3, 640, 640)))
    if args.solo in (None, "rec"):
        objetivos.append(("rec", RUTA_REC_FP32, RUTA_REC_INT8, (1, 3, 48, 320)))

    imagenes: list[np.ndarray] | None = None
    for clave, fp32, int8, forma in objetivos:
        if int8.exists() and not args.forzar:
            log.info("%s ya existe (use --forzar para regenerar)", int8.name)
            continue
        if not fp32.exists():
            raise SystemExit(f"falta el FP32 {fp32} (motores.descarga)")
        if imagenes is None:
            imagenes = _paginas_calibracion()
        entrada = _nombre_entrada(fp32)
        lector = (_lector_det(imagenes, entrada) if clave == "det"
                  else _lector_rec(imagenes, entrada))
        cuantizar(fp32, int8, lector, args.reduce_range)
        _humo(int8, forma)


if __name__ == "__main__":
    main()

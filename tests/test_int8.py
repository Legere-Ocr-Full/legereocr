"""Tests de los artefactos INT8 (static QDQ S8S8 per-channel) y de su cableado.

Criterio de activación del INT8 (documentado aquí porque este módulo lo cubre):

- ``perfiles.resolver_perfil`` NUNCA activa ``Perfil.int8`` en automático: el
  INT8 es opt-in explícito (``LEGERE_INT8=1``). La auto-activación por
  VNNI+artefacto quedó RETIRADA tras medirla en el servidor objetivo (Ryzen 9
  9900X con AVX-512 VNNI, jun-2026): el rec INT8 degrada texto con lotes >1
  (contención GT 130/135 vs 135/135 en FP32) y no acelera (kernel 0.99x).
- ``LEGERE_INT8=0`` fuerza FP32 siempre (hoy redundante; contrato estable);
  ``LEGERE_INT8=1`` activa INT8 aunque no haya VNNI (medición) y resuelve los
  artefactos ``<modelo>_int8.onnx`` junto al FP32 (``modelos_dir``:
  $LEGERE_MODELOS, ./modelos o junto al paquete).
- ``motores.sesiones.resolver_ruta_modelo`` hace la sustitución al crear la
  sesión: campo explícito ``rec_int8``/``det_int8`` del perfil (si deriva del
  nombre del FP32) o la convención hermana ``*_int8.onnx`` en el mismo
  directorio; sin variante disponible la sesión queda en FP32 sin error.

Los tests que usan los .onnx INT8 reales se saltan limpiamente si no existen
(generarlos: ``.venv\\Scripts\\python.exe modelos\\cuantizar.py``); los del
cableado corren siempre (archivos ficticios en tmp_path).
"""

from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from legereocr.motores.sesiones import crear_sesion, resolver_ruta_modelo
from legereocr.perfiles import Perfil, resolver_perfil

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
RUTA_DET = MODELOS / "ch_PP-OCRv5_det_mobile.onnx"
RUTA_REC = MODELOS / "latin_PP-OCRv5_rec_mobile.onnx"
RUTA_DET_INT8 = MODELOS / "ch_PP-OCRv5_det_mobile_int8.onnx"
RUTA_REC_INT8 = MODELOS / "latin_PP-OCRv5_rec_mobile_int8.onnx"
RUTA_CHARSET = MODELOS / "rec_latin_charset.txt"

requiere_rec_int8 = pytest.mark.skipif(
    not (RUTA_REC_INT8.exists() and RUTA_CHARSET.exists()),
    reason="modelos/latin_PP-OCRv5_rec_mobile_int8.onnx no generado (modelos/cuantizar.py)")
requiere_det_int8 = pytest.mark.skipif(
    not RUTA_DET_INT8.exists(),
    reason="modelos/ch_PP-OCRv5_det_mobile_int8.onnx no generado (modelos/cuantizar.py)")
requiere_paridad = pytest.mark.skipif(
    not (RUTA_REC_INT8.exists() and RUTA_DET.exists() and RUTA_CHARSET.exists()),
    reason="faltan modelos (FP32 o INT8) para la paridad sintética")

# Hardware simulado: servidor con VNNI y laptop sin él (mismos del diseño (docs/DISENO.md)).
HW_VNNI = {"hilos_logicos": 24, "nucleos_fisicos": 12, "ram_total_mb": 65536,
           "ram_disponible_mb": 58000, "avx2": True, "avx512": True, "vnni": True,
           "nombre_cpu": "AMD Ryzen 9 9900X", "metodo_nucleos": "simulado"}
HW_SIN_VNNI = dict(HW_VNNI, avx512=False, vnni=False, nombre_cpu="AMD Ryzen 5 5600H")


@pytest.fixture(autouse=True)
def _sin_entorno_int8(monkeypatch):
    """Aísla de LEGERE_INT8/LEGERE_MODELOS que pudiera tener la sesión del desarrollador."""
    monkeypatch.delenv("LEGERE_INT8", raising=False)
    monkeypatch.delenv("LEGERE_MODELOS", raising=False)


def _dir_con_artefactos(tmp_path: Path, *nombres: str) -> Path:
    """Directorio de modelos ficticio con los archivos dados (vacíos: solo existencia)."""
    for nombre in nombres:
        (tmp_path / nombre).write_bytes(b"onnx ficticio")
    return tmp_path


# ---------------------------------------------------------------------------
# Activación en resolver_perfil (sin modelos reales)
# ---------------------------------------------------------------------------

def test_perfil_sin_artefactos_queda_fp32_aunque_haya_vnni(tmp_path):
    perfil = resolver_perfil("auto", HW_VNNI, modelos_dir=tmp_path)
    assert perfil.int8 is False
    assert perfil.rec_int8 is None and perfil.det_int8 is None


def test_vnni_con_artefactos_no_activa_int8_solo(tmp_path, caplog):
    """REGRESIÓN (consolidación servidor jun-2026): la auto-activación está RETIRADA.

    Antes, VNNI + artefacto ``*_int8.onnx`` encendían el INT8 sin pedirlo; en el
    servidor objetivo (la única máquina donde esa rama se disparaba) el rec INT8
    degradaba texto (contención GT 130/135 vs 135/135 FP32: come dígitos del
    medio de montos, duplica/come letras) sin acelerar (kernel 0.99x). El
    default debe quedar FP32 aunque la capacidad esté a la vista, y el log debe
    delatar que el INT8 quedó disponible-pero-no-activado (nada de magia muda).
    """
    import logging

    carpeta = _dir_con_artefactos(tmp_path, "latin_PP-OCRv5_rec_mobile_int8.onnx",
                                  "ch_PP-OCRv5_det_mobile_int8.onnx")
    with caplog.at_level(logging.INFO, logger="legereocr.perfiles"):
        perfil = resolver_perfil("auto", HW_VNNI, modelos_dir=carpeta)
    assert perfil.nombre == "equilibrado"            # auto da equilibrado en el hw simulado
    assert perfil.int8 is False
    assert perfil.rec_int8 is None and perfil.det_int8 is None
    assert any("int8=no(opt-in)" in r.getMessage() for r in caplog.records)


def test_legere_int8_1_activa_det_int8_en_perfil_minimo(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_INT8", "1")
    carpeta = _dir_con_artefactos(tmp_path, "PP-OCRv6_tiny_det_int8.onnx")
    perfil = resolver_perfil("minimo", HW_VNNI, modelos_dir=carpeta)
    assert perfil.int8 is True
    assert perfil.rec_int8 is None
    assert perfil.det_int8 and perfil.det_int8.endswith("PP-OCRv6_tiny_det_int8.onnx")


def test_sin_vnni_no_se_activa_solo(tmp_path):
    carpeta = _dir_con_artefactos(tmp_path, "latin_PP-OCRv5_rec_mobile_int8.onnx",
                                  "ch_PP-OCRv5_det_mobile_int8.onnx")
    perfil = resolver_perfil("auto", HW_SIN_VNNI, modelos_dir=carpeta)
    assert perfil.int8 is False
    assert perfil.rec_int8 is None and perfil.det_int8 is None


def test_legere_int8_0_fuerza_fp32(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_INT8", "0")
    carpeta = _dir_con_artefactos(tmp_path, "latin_PP-OCRv5_rec_mobile_int8.onnx")
    perfil = resolver_perfil("auto", HW_VNNI, modelos_dir=carpeta)
    assert perfil.int8 is False and perfil.rec_int8 is None


def test_legere_int8_1_fuerza_aunque_no_haya_vnni(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_INT8", "1")
    carpeta = _dir_con_artefactos(tmp_path, "latin_PP-OCRv5_rec_mobile_int8.onnx")
    perfil = resolver_perfil("minimo", HW_SIN_VNNI, modelos_dir=carpeta)
    assert perfil.int8 is True
    assert perfil.rec_int8 and perfil.rec_int8.endswith("_int8.onnx")


def test_legere_int8_1_sin_artefactos_avisa_pero_activa(tmp_path, monkeypatch, caplog):
    import logging

    monkeypatch.setenv("LEGERE_INT8", "1")
    with caplog.at_level(logging.WARNING, logger="legereocr.perfiles"):
        perfil = resolver_perfil("minimo", HW_SIN_VNNI, modelos_dir=tmp_path)
    assert perfil.int8 is True          # las sesiones buscarán la convención hermana
    assert perfil.rec_int8 is None and perfil.det_int8 is None
    assert any("sin artefactos" in r.message for r in caplog.records)


def test_legere_int8_invalida_se_ignora(tmp_path, monkeypatch, caplog):
    import logging

    monkeypatch.setenv("LEGERE_INT8", "quizas")
    with caplog.at_level(logging.WARNING, logger="legereocr.perfiles"):
        perfil = resolver_perfil("auto", HW_SIN_VNNI, modelos_dir=tmp_path)
    assert perfil.int8 is False
    assert any("LEGERE_INT8" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Sustitución de ruta en sesiones (archivos ficticios)
# ---------------------------------------------------------------------------

def test_resolver_ruta_sin_int8_devuelve_fp32(tmp_path):
    fp32 = _dir_con_artefactos(tmp_path, "rec.onnx", "rec_int8.onnx") / "rec.onnx"
    assert resolver_ruta_modelo(fp32, None) == fp32
    assert resolver_ruta_modelo(fp32, SimpleNamespace(int8=False)) == fp32


def test_resolver_ruta_convencion_hermana(tmp_path):
    carpeta = _dir_con_artefactos(tmp_path, "rec.onnx", "rec_int8.onnx")
    perfil = SimpleNamespace(int8=True, rec_int8=None, det_int8=None)
    assert resolver_ruta_modelo(carpeta / "rec.onnx", perfil) == carpeta / "rec_int8.onnx"


def test_resolver_ruta_campo_explicito_y_modelo_ajeno(tmp_path):
    carpeta = _dir_con_artefactos(tmp_path, "rec.onnx", "rec_int8_rr.onnx",
                                  "det.onnx", "ori.onnx")
    perfil = SimpleNamespace(int8=True, rec_int8=str(carpeta / "rec_int8_rr.onnx"),
                             det_int8=None)
    # el campo del rec aplica al rec (aunque el nombre lleve sufijo de variante)...
    assert resolver_ruta_modelo(carpeta / "rec.onnx", perfil) == carpeta / "rec_int8_rr.onnx"
    # ...pero JAMÁS sustituye a otro modelo (det u orientación): siguen FP32
    assert resolver_ruta_modelo(carpeta / "det.onnx", perfil) == carpeta / "det.onnx"
    assert resolver_ruta_modelo(carpeta / "ori.onnx", perfil) == carpeta / "ori.onnx"


def test_resolver_ruta_nombre_suelto_se_busca_junto_al_fp32(tmp_path):
    carpeta = _dir_con_artefactos(tmp_path, "rec.onnx", "rec_int8.onnx")
    perfil = SimpleNamespace(int8=True, rec_int8="rec_int8.onnx", det_int8=None)
    assert resolver_ruta_modelo(carpeta / "rec.onnx", perfil) == carpeta / "rec_int8.onnx"


def test_resolver_ruta_sin_variante_disponible_queda_fp32(tmp_path):
    fp32 = _dir_con_artefactos(tmp_path, "rec.onnx") / "rec.onnx"
    perfil = SimpleNamespace(int8=True, rec_int8=None, det_int8=None)
    assert resolver_ruta_modelo(fp32, perfil) == fp32


# ---------------------------------------------------------------------------
# Artefactos INT8 reales: carga, inferencia dummy y paridad sintética
# ---------------------------------------------------------------------------

@pytest.mark.slow
@requiere_rec_int8
def test_rec_int8_carga_e_inferencia_dummy(tmp_path):
    sesion = crear_sesion(RUTA_REC_INT8, dir_cache=tmp_path)
    entrada = sesion.get_inputs()[0].name
    salida = sesion.run(None, {entrada: np.zeros((1, 3, 48, 320), dtype=np.float32)})[0]
    assert salida.ndim == 3 and salida.shape[0] == 1
    assert salida.shape[-1] == 504          # mismas clases CTC que el FP32
    assert np.isfinite(salida).all()


@pytest.mark.slow
@requiere_det_int8
def test_det_int8_carga_e_inferencia_dummy(tmp_path):
    sesion = crear_sesion(RUTA_DET_INT8, dir_cache=tmp_path)
    entrada = sesion.get_inputs()[0].name
    salida = sesion.run(None, {entrada: np.zeros((1, 3, 640, 640), dtype=np.float32)})[0]
    assert salida.shape == (1, 1, 640, 640)  # mapa de probabilidad como el FP32
    assert np.isfinite(salida).all()


@pytest.mark.slow
@requiere_rec_int8
def test_crear_sesion_carga_variante_int8_segun_perfil(tmp_path, caplog):
    """Con ``int8`` activo en el perfil, la sesión del rec FP32 carga la variante."""
    import logging

    perfil = SimpleNamespace(int8=True, rec_int8=str(RUTA_REC_INT8), det_int8=None,
                             intra_op=2, arena=False, spinning=False)
    with caplog.at_level(logging.INFO, logger="legereocr.motores.sesiones"):
        sesion = crear_sesion(RUTA_REC, perfil, dir_cache=tmp_path)
    assert any("variante INT8" in r.message for r in caplog.records)
    entrada = sesion.get_inputs()[0].name
    salida = sesion.run(None, {entrada: np.zeros((1, 3, 48, 320), dtype=np.float32)})[0]
    assert salida.shape[-1] == 504


def _render_pagina_sintetica(lineas: list[str]) -> np.ndarray:
    """Página sintética BGR (texto negro sobre blanco) — misma receta que test_motores."""
    from PIL import Image, ImageDraw, ImageFont

    fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 38)
    img = Image.new("RGB", (1280, 80 + 100 * len(lineas)), "white")
    dibujo = ImageDraw.Draw(img)
    for i, texto in enumerate(lineas):
        dibujo.text((60, 50 + i * 100), texto, fill="black", font=fuente)
    return np.asarray(img)[:, :, ::-1].copy()


@pytest.mark.slow
@requiere_paridad
def test_paridad_sintetica_rec_int8_contra_fp32():
    """Similitud de texto >= 99 % entre rec FP32 y rec INT8 sobre las mismas cajas."""
    from legereocr.motores.deteccion import Detector
    from legereocr.motores.reconocimiento import Reconocedor

    lineas = ["El contratista entregará los informes mensuales",
              "Valor del contrato: $25.000.000 de pesos",
              "Bogotá, treinta de diciembre de dos mil veinte"]
    img = _render_pagina_sintetica(lineas)
    cajas = Detector(RUTA_DET).detectar(img)
    assert len(cajas) >= len(lineas)

    ref = Reconocedor(RUTA_REC, RUTA_CHARSET).reconocer(img, cajas)
    var = Reconocedor(RUTA_REC_INT8, RUTA_CHARSET).reconocer(img, cajas)
    assert len(ref) == len(var)

    num = den = 0.0
    for a, b in zip(ref, var):
        peso = max(len(a.texto), 1)
        num += SequenceMatcher(None, a.texto, b.texto).ratio() * peso
        den += peso
    similitud = num / den
    assert similitud >= 0.99, f"paridad rec INT8 insuficiente: {similitud:.4f}"
    delta_conf = abs(float(np.mean([l.confianza for l in ref]))
                     - float(np.mean([l.confianza for l in var])))
    assert delta_conf < 0.05, f"delta de confianza sospechoso: {delta_conf:.4f}"


def _iou_envolventes(a: np.ndarray, b: np.ndarray) -> float:
    ax0, ay0, ax1, ay1 = a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()
    bx0, by0, bx1, by1 = b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()
    inter = (max(0.0, min(ax1, bx1) - max(ax0, bx0))
             * max(0.0, min(ay1, by1) - max(ay0, by0)))
    union = ((ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter)
    return inter / max(union, 1e-9)


@pytest.mark.slow
@requiere_det_int8
def test_paridad_sintetica_det_int8_contra_fp32():
    """Cada línea que ve el det FP32 la ve también el INT8 (pareja IoU >= 0.5)."""
    from legereocr.motores.deteccion import Detector

    lineas = ["El contratista entregará los informes mensuales",
              "Valor del contrato: $25.000.000 de pesos",
              "Bogotá, treinta de diciembre de dos mil veinte"]
    img = _render_pagina_sintetica(lineas)
    cajas_fp32 = Detector(RUTA_DET).detectar(img)
    cajas_int8 = Detector(RUTA_DET_INT8).detectar(img)
    assert len(cajas_fp32) >= len(lineas)
    for caja in cajas_fp32:
        assert any(_iou_envolventes(caja, otra) >= 0.5 for otra in cajas_int8), \
            "una línea del FP32 quedó sin pareja en el det INT8"


def test_perfil_campos_int8_por_defecto():
    """Contrato del dataclass: añadidos opcionales, nada roto para construcción previa."""
    perfil = Perfil(nombre="x", det_modelo="det_mobile", rec_modelo="rec_latin",
                    int8=False, workers=1, intra_op=1, rec_batch=1, cv2_hilos=1,
                    arena=False, det_limite_lado=960, tiling=False)
    assert perfil.rec_int8 is None and perfil.det_int8 is None

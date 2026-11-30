"""Obtención y verificación del modelo de fórmulas (Pix2Text-MFR 1.5, MIT).

Fuente oficial: ``breezedeus/pix2text-mfr-1.5`` en Hugging Face, fijada por COMMIT y por SHA-256 de
cada archivo, sobre HTTPS. Los ONNX del autor (codificador y decodificador, ~120 MB) se bajan a una
carpeta temporal, se verifican y solo entonces pasan a ``<modelos>/formulas/``; a partir del
decodificador se generan, en local, los pesos ``.npz`` y el grafo de un paso con caché K/V
(ver ``formulas.pesos``; requiere el paquete ``onnx`` solo en este momento).

    python -m legereocr.formulas.modelo [carpeta_modelos]
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

REPO = "breezedeus/pix2text-mfr-1.5"
COMMIT = "1cef9f0bdcd6a4c63df7de1311fb0894593340cc"
URL = f"https://huggingface.co/{REPO}/resolve/{COMMIT}/"
LICENCIA = "MIT"
SUBCARPETA = "formulas"

SHA256 = {
    "encoder_model.onnx": "080a3f660f08bc9ebcacdd96e34be6b6400f8c7e62d7cd0dd8251badc37f610b",
    "decoder_model.onnx": "917deb98e91a0453c5f234f58a0f32f9fb037de8527c7eb4ed394daf9e692f2a",
    "tokenizer.json": "4ffbeb2143e6a38324bb6111b7a8109530d38a076a8439aa5777535f0a32758a",
}
BYTES = {
    "encoder_model.onnx": 87_510_770,
    "decoder_model.onnx": 32_026_253,
    "tokenizer.json": 113_168,
}

# Artefactos DERIVADOS en local del decodificador verificado (``formulas.pesos``), fijados igual que
# los del autor. El ``.npz`` se fija por la HUELLA de su contenido (``pesos.huella_pesos``: nombre,
# tipo, forma y bytes de cada array), no por el archivo: el contenedor zip puede variar con la versión
# de numpy. El grafo de un paso, por el SHA-256 del archivo (opset e ir_version fijos: serialización
# determinista; regenerado dos veces con onnx 1.23 da los mismos bytes).
HUELLA_PESOS = "6fce17092a444852044a4bfaa856a6ebb449d94cafe24967a62a71a21a756fe9"
SHA256_PASO = "493e336571a03b50f723d52a4dfa39f2c095c570773ca2f87d887e321aa33891"


# PP-FormulaNet_plus (Paddle, Apache-2.0) exportado a ONNX con ``paddle2onnx`` (ver
# ``benchmark/formulas/exportar_formulanet.py``): Paddle NO publica ONNX de FormulaNet, así que el
# ``.onnx`` no se baja: se exporta una vez desde los pesos oficiales (HF, commit fijado abajo) y se
# deja en ``<modelos>/<carpeta>/`` junto con ``vocab.json``. Se fijan los SHA-256 del artefacto
# exportado; una reexportación con otra versión de paddle2onnx puede dar otros bytes.
LICENCIA_FORMULANET = "Apache-2.0"
FORMULANET = {
    "s": {"carpeta": "formulas_formulanet_s", "repo": "PaddlePaddle/PP-FormulaNet_plus-S",
          "commit": "3d46f557e3a1752f4bf81202395af3b5ecfadfd2", "lado": 384,
          "sha256_onnx": "fa97483bba9c774768a5b09d3739e0d5c1d839f328fa87e52621adbcbcc4cda6"},
    "m": {"carpeta": "formulas_formulanet_m", "repo": "PaddlePaddle/PP-FormulaNet_plus-M",
          "commit": "712e6e2e4c313b1ea163be5c350127b82662c58d", "lado": 384,
          "sha256_onnx": "53aa361a58c26e2a66154b9b4b51a00d688990e08d3645fcfe5472672cdfd7f9"},
    "l": {"carpeta": "formulas_formulanet_l", "repo": "PaddlePaddle/PP-FormulaNet_plus-L",
          "commit": "0809597a77f735bfb35354edb632f2e6dff606f3", "lado": 768,
          "sha256_onnx": "1d9dae7e1dacfea547d6ee4a2e5483cf2d32dddcc5a7b590e3b6285e72189101"},
}
SHA256_VOCAB_FORMULANET = "29f567534f206f897fcb0d6f4c5af399ed8d7fa64cb3d6f8be76f9b845c2ec0d"


def formulanet_disponible(variante: str, modelos_dir: str | Path = "modelos") -> bool:
    """¿Está exportada la variante (``model.onnx`` + ``vocab.json``) y el layout S que localiza las fórmulas?"""
    info = FORMULANET.get(variante)
    if info is None:
        return False
    carpeta = Path(modelos_dir) / info["carpeta"]
    return ((carpeta / "model.onnx").is_file() and (carpeta / "vocab.json").is_file()
            and (Path(modelos_dir) / "pp_doclayout_s.onnx").is_file())


class ModeloFormulasError(RuntimeError):
    """Modelo ausente o alterado."""


def carpeta_modelo(modelos_dir: str | Path = "modelos") -> Path:
    return Path(modelos_dir) / SUBCARPETA


def modelo_disponible(modelos_dir: str | Path = "modelos") -> bool:
    """¿Están los tres archivos del modelo y el layout PP-DocLayout-S que localiza las fórmulas?"""
    carpeta = carpeta_modelo(modelos_dir)
    return (all((carpeta / n).is_file() for n in SHA256)
            and (Path(modelos_dir) / "pp_doclayout_s.onnx").is_file())


def _sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


_verificados: dict[tuple, bool] = {}


def leer_verificado(ruta: str | Path, esperado: str) -> bytes:
    """Bytes del archivo verificados sobre el MISMO buffer que se va a usar (sin ventana TOCTOU)."""
    ruta = Path(ruta)
    try:
        datos = ruta.read_bytes()
    except FileNotFoundError:
        raise ModeloFormulasError(
            f"falta {ruta}: instale el modelo con `python -m legereocr.formulas.modelo`") from None
    if hashlib.sha256(datos).hexdigest() != esperado:
        raise ModeloFormulasError(f"{ruta}: SHA-256 distinto del fijado; archivo alterado o corrupto, no se carga")
    return datos


def verificar_modelo(carpeta: str | Path) -> None:
    """Exige que cada archivo coincida con su SHA-256 fijado (una vez por proceso y archivo)."""
    carpeta = Path(carpeta)
    for nombre, esperado in SHA256.items():
        ruta = carpeta / nombre
        if not ruta.is_file():
            raise ModeloFormulasError(
                f"falta {ruta}: instale el modelo con `python -m legereocr.formulas.modelo`")
        st = ruta.stat()
        clave = (str(ruta), st.st_size, st.st_mtime_ns)
        if _verificados.get(clave):
            continue
        if _sha256(ruta) != esperado:
            raise ModeloFormulasError(f"{ruta}: SHA-256 distinto del fijado; archivo alterado o corrupto, no se carga")
        _verificados[clave] = True


def descargar(modelos_dir: str | Path = "modelos") -> Path:
    """Baja, verifica e instala el modelo; genera los artefactos derivados. Devuelve la carpeta."""
    destino = carpeta_modelo(modelos_dir)
    destino.mkdir(parents=True, exist_ok=True)
    if not URL.startswith("https://"):
        raise ModeloFormulasError("la descarga exige HTTPS")
    from ..motores import descarga

    with tempfile.TemporaryDirectory(prefix="legere_formulas_") as tmp:
        for nombre, esperado in SHA256.items():
            ruta = Path(tmp) / nombre
            # El abridor de los modelos del núcleo: redirecciones solo a HTTPS y corte en 1.5× el
            # tamaño fijado (un espejo hostil no llena el disco antes de que falle el hash).
            try:
                obtenido = descarga._descargar_url(
                    URL + nombre, ruta, maximo=int(BYTES[nombre] * descarga._FACTOR_TOPE))
            except descarga.ErrorDescarga as e:
                raise ModeloFormulasError(str(e)) from e
            if obtenido != esperado:
                raise ModeloFormulasError(f"{nombre}: SHA-256 inesperado tras la descarga; se descarta")
            shutil.move(str(ruta), str(destino / nombre))
    from .pesos import construir_grafo_paso, extraer_pesos
    from .reconocedor import NOMBRE_PASO, NOMBRE_PESOS

    extraer_pesos(destino / "decoder_model.onnx", destino / NOMBRE_PESOS)
    construir_grafo_paso(destino / NOMBRE_PESOS, destino / NOMBRE_PASO)
    return destino


if __name__ == "__main__":
    print(descargar(sys.argv[1] if len(sys.argv) > 1 else "modelos"))

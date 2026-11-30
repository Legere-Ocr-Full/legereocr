"""Obtención y verificación de PP-Chart2Table para ``legereocr.graficos`` (opt-in; Apache-2.0).

Paddle NO publica un ONNX de este modelo: se baja el safetensors oficial (``PaddlePaddle/PP-Chart2Table_safetensors``,
fijado por COMMIT y por SHA-256 de cada archivo, sobre HTTPS), se exporta una vez a dos grafos ONNX y se cuantiza
el decodificador a 4 bits (``c2t_exportar``; requiere el extra ``graficos-modelo`` y ~12 GB de memoria SOLO
durante la instalación). El resultado queda en ``<modelos>/graficos_c2t/`` y cada archivo se verifica contra los
SHA-256 de abajo antes de cargarse. La conversión es reproducible: el mismo safetensors da los mismos bytes
(medido dos veces, 22-oct-2026, torch 2.14 / onnx 1.23 / onnxruntime 1.31).

    pip install torch transformers safetensors   # extra graficos-modelo
    python -m legereocr.graficos.c2t_modelo [carpeta_modelos]

Licencia del modelo: Apache-2.0 (ficha del repositorio oficial); uso comercial permitido con aviso de la licencia.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

REPO = "PaddlePaddle/PP-Chart2Table_safetensors"
COMMIT = "13f9fa591480881e8eba90080dee5f82020007b2"
URL = f"https://huggingface.co/{REPO}/resolve/{COMMIT}/"
LICENCIA = "Apache-2.0"
SUBCARPETA = "graficos_c2t"

# Fuente (lo que se baja)
SHA256_FUENTE = {
    "model.safetensors": "725fec36a72e44cf5e1b5e8f1055b1a7d015b730919809a5cfa352f56b4d60bd",
    "config.json": "2cd3a8a9c9b598d4d4757479fe5441cad4c88bf1d54ede60b57e99d0a7d27ec5",
    "vocab.json": "87a257b04b17642a0688c98cd1df89c398bda4fee532d6f88b38a659ecb4ac8d",
}
BYTES_FUENTE = {"model.safetensors": 2_242_172_856, "config.json": 2_001, "vocab.json": 3_383_407}

# Artefactos DERIVADOS en local (lo que se carga)
SHA256 = {
    "vision.onnx": "4135ad676b32df317f71f7a3cb8432c5814aef1036bc5e4bb379ab3be8f5a525",
    "decoder.onnx": "a2db9c7eea65141f862220307d03c36cc31fb00bafa477b64542e4d70337658e",
    "decoder.onnx.data": "030cb84a6dda79304d21e0e52d1d59a1cf5a40fc0cda33b4b8fb6c0a38c68ba9",
    "fichas.npy": "0bce680ca5be2f7e22b3bf75c47d40e31faae75c544a6dae9914c78920cb1ba3",
    "vocab.json": "87a257b04b17642a0688c98cd1df89c398bda4fee532d6f88b38a659ecb4ac8d",
}


class ModeloGraficoError(RuntimeError):
    """Modelo ausente, alterado o imposible de instalar."""


def carpeta_modelo(modelos_dir: str | Path = "modelos") -> Path:
    return Path(modelos_dir) / SUBCARPETA


def modelo_disponible(modelos_dir: str | Path = "modelos") -> bool:
    """¿Están todos los archivos del modelo? (``stat``, barato; la huella se comprueba al cargar)."""
    c = carpeta_modelo(modelos_dir)
    return all((c / n).is_file() for n in SHA256)


def _sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 22), b""):
            h.update(bloque)
    return h.hexdigest()


_verificados: dict[tuple, bool] = {}


def verificar_modelo(carpeta: str | Path) -> None:
    """Exige que cada archivo coincida con su SHA-256 fijado (una vez por proceso y archivo)."""
    carpeta = Path(carpeta)
    for nombre, esperado in SHA256.items():
        ruta = carpeta / nombre
        if not ruta.is_file():
            raise ModeloGraficoError(f"falta {ruta}: instale el modelo con `python -m legereocr.graficos.c2t_modelo`")
        st = ruta.stat()
        clave = (str(ruta.resolve()), st.st_size, st.st_mtime_ns)
        if _verificados.get(clave):
            continue
        if _sha256(ruta) != esperado:
            raise ModeloGraficoError(f"{ruta}: SHA-256 distinto del fijado; archivo alterado o corrupto, no se carga")
        _verificados[clave] = True


def descargar(modelos_dir: str | Path = "modelos", fuente: str | Path | None = None) -> Path:
    """Baja (o toma de ``fuente``, carpeta con los tres archivos), verifica, exporta, cuantiza, verifica el
    resultado y lo instala. Devuelve la carpeta."""
    from ..motores import descarga

    destino = carpeta_modelo(modelos_dir)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="legere_c2t_") as tmp:
        tmp = Path(tmp)
        src = tmp / "fuente"
        src.mkdir()
        for nombre, esperado in SHA256_FUENTE.items():
            ruta = src / nombre
            if fuente is not None:
                shutil.copy2(Path(fuente) / nombre, ruta)
                obtenido = _sha256(ruta)
            else:
                try:
                    obtenido = descarga._descargar_url(URL + nombre, ruta,
                                                       maximo=int(BYTES_FUENTE[nombre] * descarga._FACTOR_TOPE))
                except descarga.ErrorDescarga as e:
                    raise ModeloGraficoError(str(e)) from e
            if obtenido != esperado:
                raise ModeloGraficoError(f"{nombre}: SHA-256 inesperado; se descarta")
        try:
            from . import c2t_exportar
            fp32 = tmp / "fp32"
            c2t_exportar.exportar(src, fp32)
            listo = tmp / "listo"
            c2t_exportar.cuantizar(fp32, listo)
        except ImportError as e:
            raise ModeloGraficoError(
                "instalar el modelo exige torch, transformers y safetensors (extra graficos-modelo) "
                f"(torch, transformers, safetensors): {e}") from e
        shutil.copy2(src / "vocab.json", listo / "vocab.json")
        verificar_modelo(listo)
        nuevo = destino.parent / (SUBCARPETA + ".nuevo")
        if nuevo.exists():
            shutil.rmtree(nuevo)
        shutil.move(str(listo), str(nuevo))
    if destino.exists():
        shutil.rmtree(destino)
    nuevo.rename(destino)
    return destino


if __name__ == "__main__":
    print(descargar(sys.argv[1] if len(sys.argv) > 1 else "modelos"))

"""Registro de los modelos de traducción (Opus-MT tc-big, CC-BY 4.0) con SHA-256 fijado en código.

Cada par vive en ``<modelos>/traduccion/<carpeta>/``. Los archivos pequeños (``source.spm``, ``target.spm``) se
pueden bajar por HTTPS de Hugging Face a una revisión FIJA; los ONNX NO tienen espejo público (no existe un ONNX
de tc-big en/es con revisión fijable de una fuente fiable): se generan con ``scripts/convertir_traduccion.py`` o se
copian de un alojamiento propio (decisión del dueño del proyecto). El SHA-256 de CADA archivo se exige al cargar
(mismo gate de cadena de suministro que ``motores/descarga.py``); ``LEGERE_VERIFICAR_MODELOS=0`` lo desactiva para
una conversión propia legítima (el export de optimum no es determinista: sus bytes difieren de los fijados aquí).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from legereocr.traduccion.marian import ErrorTraduccion

CARPETA = "traduccion"

_HF = "https://huggingface.co/Helsinki-NLP/{}/resolve/{}/{}"


@dataclass(frozen=True)
class ParTraduccion:
    par: str                              # "es-en" | "en-es"
    carpeta: str                          # nombre de la carpeta bajo modelos/traduccion/
    origen: str
    destino: str
    revision: str                         # commit fijo del repo de Hugging Face del que sale el modelo
    repo: str
    eos: int
    pad: int
    d_modelo: int
    cabezas: int
    archivos: dict                        # nombre -> (bytes, sha256)
    bajables: dict                        # nombre -> sha256 ya publicado idéntico en el repo de HF (descargables)


ONNX_FP32 = ("encoder_model.onnx", "decoder_model_merged.onnx")
ONNX_INT8 = ("encoder_model_int8.onnx", "decoder_model_merged_int8.onnx")

PARES: dict[str, ParTraduccion] = {
    "es-en": ParTraduccion(
        par="es-en", carpeta="opus-mt-tc-big-cat_oci_spa-en", origen="es", destino="en",
        repo="opus-mt-tc-big-cat_oci_spa-en", revision="bf61da0ad53492bb780ec0b2c52981b9c95332e9",
        eos=44614, pad=54728, d_modelo=1024, cabezas=16,
        archivos={
            "encoder_model.onnx": (530747167, "fd0fd7036dc26f21401d54893723bc003b67ad59d37ca76559f85781b00b5c95"),
            "decoder_model_merged.onnx": (856253847, "2c6a77a7c46bc9a06cee0a28c51ec280307a4fb251dfe465ef7655077d0f259c"),
            "encoder_model_int8.onnx": (304323937, "403e5e213267b9cefdfd87173c50c115c861911d614dee670bffcf1ba36fdb78"),
            "decoder_model_merged_int8.onnx": (386274814, "687331a3e26f6f46b8ec6739269f69573230f6d45111213e56d9a3605ac9d7ef"),
            "source.spm": (820182, "0a23783d3c79054e9033fa55aaaeeeb6513cf712063ea87b4eeff5014ee49134"),
            "target.spm": (802657, "e8ba58a95c4029a5c5a16c43f6784ee30fe197a1766bf2dbacc9f9b255f9361e"),
            "vocab.json": (1420439, "91dd4770d3ac2bb445904194a56a9420124d919627d333f14e127d4ed6ea9eb7"),
        },
        bajables={"source.spm": "0a23783d3c79054e9033fa55aaaeeeb6513cf712063ea87b4eeff5014ee49134",
                  "target.spm": "e8ba58a95c4029a5c5a16c43f6784ee30fe197a1766bf2dbacc9f9b255f9361e"}),
    "en-es": ParTraduccion(
        par="en-es", carpeta="opus-mt-tc-big-en-es", origen="en", destino="es",
        repo="opus-mt-tc-big-en-es", revision="8f4d4924189681076e9c642b2fd85278d793fd4d",
        eos=44893, pad=55026, d_modelo=1024, cabezas=16,
        archivos={
            "encoder_model.onnx": (531967775, "6a71da7ab40dc0ed0f30c864707b2bd7052eba14b6c7dff5e08d77479adf8f7e"),
            "decoder_model_merged.onnx": (858696255, "a29f6b548fe9e14941905ffdd6a33708488b4f93f79077ddfbf76a4cb90dda70"),
            "encoder_model_int8.onnx": (305544545, "8df37629a34ab4ff9393837f4cbdb86fd3b314c23fbffea6eb738b5c45d9daa1"),
            "decoder_model_merged_int8.onnx": (387801766, "f54937209080377a440a2c015651badfc3f2bf25e09885373df1e1c50e63aa77"),
            "source.spm": (804235, "b1763341d3a71262ed5aacc3f8287d3c3c2f2ae82295e11d03aea80879c98009"),
            "target.spm": (824118, "c70086dcac73d9c759cca0b5f195a073033906dcd29433d6c5fe74e66b2cc8da"),
            "vocab.json": (1433050, "a416d11b86ae5e69091eb8e8888c735397bfcb1a678d084e7b600fb6c336c85d"),
        },
        bajables={"source.spm": "b1763341d3a71262ed5aacc3f8287d3c3c2f2ae82295e11d03aea80879c98009",
                  "target.spm": "c70086dcac73d9c759cca0b5f195a073033906dcd29433d6c5fe74e66b2cc8da"}),
}

IDIOMAS = ("es", "en")


def par_de(origen: str, destino: str) -> ParTraduccion:
    clave = f"{origen}-{destino}"
    if clave not in PARES:
        raise ValueError(f"par de idiomas no soportado: {clave!r}; hay {', '.join(sorted(PARES))}")
    return PARES[clave]


def carpeta_de(par: ParTraduccion, modelos_dir: str | Path | None = None) -> Path:
    """``<modelos>/traduccion/<carpeta>``; ``LEGERE_MODELOS`` o ``modelos`` si no se da ``modelos_dir``."""
    raiz = Path(modelos_dir) if modelos_dir else Path(os.environ.get("LEGERE_MODELOS") or "modelos")
    return raiz / CARPETA / par.carpeta


def verificar_archivo(par: ParTraduccion, ruta: Path) -> str:
    """Exige que ``ruta`` coincida con el SHA-256 fijado para su nombre. Devuelve el SHA calculado."""
    from legereocr.motores.descarga import ModeloAlteradoError
    from legereocr.motores.sesiones import (VAR_VERIFICAR_MODELOS, _avisar_una_vez, _estado_sha256,
                                            _verificacion_activa)

    if not ruta.is_file():
        raise ErrorTraduccion(f"falta {ruta.name} en {ruta.parent}: ver docs/TRADUCCION.md (scripts/convertir_traduccion.py)")
    sha, _ = _estado_sha256(ruta)
    esperado = par.archivos.get(ruta.name)
    if esperado is None:
        raise ErrorTraduccion(f"{ruta.name} no es un archivo del registro de {par.par}")
    if sha == esperado[1]:
        return sha
    if not _verificacion_activa():
        _avisar_una_vez(f"trad-desactivada:{ruta}:{sha}",
                        "modelo %s: SHA-256 %s... NO coincide con el fijado; se carga porque %s=0", ruta, sha[:12],
                        VAR_VERIFICAR_MODELOS)
        return sha
    raise ModeloAlteradoError(
        f"modelo de traducción '{ruta}': SHA-256 {sha[:12]}... no coincide con el fijado en el código "
        f"({esperado[1][:12]}...): archivo alterado o corrupto, NO se carga. Si es una conversión propia legítima "
        f"(el export de optimum no es determinista), {VAR_VERIFICAR_MODELOS}=0.")


def descargar_pequenos(par: ParTraduccion, modelos_dir: str | Path | None = None) -> list[Path]:
    """Baja por HTTPS los archivos pequeños del registro (``source.spm``, ``target.spm``) a la revisión FIJA del
    repo de Hugging Face y verifica su SHA-256. Los ONNX no tienen espejo: ``scripts/convertir_traduccion.py``."""
    from legereocr.motores import descarga as d

    carpeta = carpeta_de(par, modelos_dir)
    carpeta.mkdir(parents=True, exist_ok=True)
    bajados = []
    for nombre, sha in par.bajables.items():
        destino = carpeta / nombre
        if destino.is_file() and d._sha256_archivo(destino) == sha:
            continue
        tmp = d._temporal_junto_a(destino)
        try:
            obtenido = d._descargar_url(_HF.format(par.repo, par.revision, nombre), tmp, maximo=8 << 20)
            if obtenido != sha:
                raise d.ErrorDescarga(f"{nombre}: SHA-256 {obtenido[:12]}... no coincide con el fijado ({sha[:12]}...)")
            d._publicar(tmp, destino, lambda p: d._sha256_archivo(p) == sha)
        finally:
            d._borrar_temporal(tmp)
        bajados.append(destino)
    return bajados


def faltantes(par: ParTraduccion, cuantizado: bool = True, modelos_dir: str | Path | None = None) -> list[str]:
    """Nombres de los archivos que faltan en disco para usar ``par`` (con INT8 o fp32)."""
    carpeta = carpeta_de(par, modelos_dir)
    onnx = ONNX_INT8 if cuantizado else ONNX_FP32
    return [n for n in (*onnx, "source.spm", "target.spm", "vocab.json") if not (carpeta / n).is_file()]

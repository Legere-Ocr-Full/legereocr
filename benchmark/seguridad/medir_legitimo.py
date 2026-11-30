"""A2: el arreglo de la entrada no confiable no cambia lo legítimo (texto y tiempo).

Dos medidas, solo agregados en la salida (sirve con el corpus real, que es SOLO LECTURA):

- ``imagenes``: cada imagen se decodifica con ``leer_imagen_y_dpi`` de HEAD (sin el arreglo,
  sacada con ``git show``) y con la del árbol de trabajo; arreglo y dpi deben ser idénticos
  bit a bit. Con ``--ocr`` se corre además el OCR completo con las dos y se compara el texto.
- ``pdf``: cada PDF se ingiere (texto nativo de todas sus páginas) con el presupuesto de
  contenido activo y desactivado (``LEGERE_MAX_CONTENIDO_PAGINA=0``); se cuentan las
  páginas rechazadas, las que cambian de texto y el costo de tiempo.

Uso (bajo tope)::

    python -I benchmark/con_tope.py --gb 8 -- ^
        .venv/Scripts/python.exe -I benchmark/seguridad/medir_legitimo.py imagenes DIR... [--ocr] --salida r.json
    ... medir_legitimo.py pdf DIR --salida r.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def _imagenes_de_head():
    """Módulo ``legereocr.ingesta.imagenes`` tal como está en HEAD (paquete real para lo relativo)."""
    import legereocr.ingesta  # noqa: F401 - el paquete padre de los imports relativos
    fuente = subprocess.run(["git", "-C", str(RAIZ), "show", "HEAD:legereocr/ingesta/imagenes.py"],
                            capture_output=True, check=True).stdout
    tmp = Path(tempfile.mkdtemp(prefix="legere_head_")) / "imagenes_head.py"
    tmp.write_bytes(fuente)
    spec = importlib.util.spec_from_file_location("legereocr.ingesta._imagenes_head", tmp)
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo
    spec.loader.exec_module(modulo)
    return modulo


def _con_lector(lector):
    """Sustituye ``leer_imagen_y_dpi`` en todos los módulos de legereocr que la tengan."""
    previos = []
    for nombre, mod in list(sys.modules.items()):
        if nombre.startswith("legereocr") and not nombre.endswith("_imagenes_head") \
                and getattr(mod, "leer_imagen_y_dpi", None) is not None:
            previos.append((mod, mod.leer_imagen_y_dpi))
            mod.leer_imagen_y_dpi = lector
    return previos


def _texto(doc) -> str:
    return "\n".join(l.texto for p in doc.paginas for l in p.lineas)


def medir_imagenes(dirs: list[Path], ocr: bool, patron: str = "*", ligero: bool = False) -> dict:
    import numpy as np

    from legereocr.ingesta import imagenes as nuevo
    viejo = _imagenes_de_head()
    rutas = sorted(r for d in dirs for r in d.glob(patron)
                   if r.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"))
    res = {"imagenes": len(rutas), "arreglo_distinto": 0, "dpi_distinto": 0, "error_nuevo": 0,
           "error_viejo": 0, "t_decod_viejo_s": 0.0, "t_decod_nuevo_s": 0.0}
    lector_nuevo = nuevo.leer_imagen_y_dpi
    for k, ruta in enumerate(rutas):
        pares = [(viejo.leer_imagen_y_dpi, "viejo"), (lector_nuevo, "nuevo")]
        if k % 2:
            pares.reverse()                 # alterna el orden: la caché del disco no favorece a nadie
        salida = {}
        for lector, cual in pares:
            t0 = time.perf_counter()
            try:
                salida[cual] = lector(ruta)
            except Exception:  # noqa: BLE001 - se cuenta
                salida[cual] = None
                res[f"error_{cual}"] += 1
            res[f"t_decod_{cual}_s"] += time.perf_counter() - t0
        a, b = salida["viejo"], salida["nuevo"]
        if a is not None and b is not None:
            res["arreglo_distinto"] += int(a[0].shape != b[0].shape or not np.array_equal(a[0], b[0]))
            res["dpi_distinto"] += int(a[1] != b[1])
    if ocr:
        from legereocr import Legere
        res.update(ocr_imagenes=0, texto_distinto=0, t_ocr_viejo_s=0.0, t_ocr_nuevo_s=0.0,
                   ocr_via="texto" if ligero else "analizar")
        with Legere() as lg:
            lg.analizar(rutas[0])                                  # calentamiento
            for k, ruta in enumerate(rutas):
                textos = {}
                orden = [("viejo", viejo.leer_imagen_y_dpi), ("nuevo", lector_nuevo)]
                if k % 2:
                    orden.reverse()
                for cual, lector in orden:
                    previos = _con_lector(lector)
                    try:
                        t0 = time.perf_counter()
                        textos[cual] = lg.texto(ruta) if ligero else _texto(lg.analizar(ruta))
                        res[f"t_ocr_{cual}_s"] += time.perf_counter() - t0
                    finally:
                        for mod, f in previos:
                            mod.leer_imagen_y_dpi = f
                res["ocr_imagenes"] += 1
                res["texto_distinto"] += int(textos["viejo"] != textos["nuevo"])
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()}


def _ingerir(ruta: Path, presupuesto: bool):
    from legereocr import ingesta
    from legereocr.ingesta import pdf as ingesta_pdf
    if presupuesto:
        os.environ.pop("LEGERE_MAX_CONTENIDO_PAGINA", None)
    else:
        os.environ["LEGERE_MAX_CONTENIDO_PAGINA"] = "0"
    ingesta_pdf._MEDIDAS_FUERA_DE_PDFIUM.clear()
    ingesta_pdf._DESCIFRADO.clear()
    t0 = time.perf_counter()
    paginas = [(p.texto_nativo, getattr(p, "_error_render", None))
               for p in ingesta.iterar_paginas(ruta, dpi=72)]
    return paginas, time.perf_counter() - t0


def medir_pdf(directorio: Path) -> dict:
    from legereocr.ingesta import IngestaError, SeguridadError
    rutas = sorted(directorio.rglob("*.pdf")) + sorted(directorio.rglob("*.PDF"))
    res = {"pdf": len(set(rutas)), "pdf_no_abre": 0, "paginas": 0, "paginas_rechazadas": 0,
           "rechazos_contenido": 0, "texto_distinto": 0, "t_con_s": 0.0, "t_sin_s": 0.0,
           "t_medicion_s": 0.0}
    for ruta in sorted(set(rutas)):
        try:
            _ingerir(ruta, False)                                   # calentamiento de disco
            sin, t_sin = _ingerir(ruta, False)
            con, t_con = _ingerir(ruta, True)
        except IngestaError:
            res["pdf_no_abre"] += 1
            continue
        res["paginas"] += len(con)
        res["t_con_s"] += t_con
        res["t_sin_s"] += t_sin
        for (texto_con, err_con), (texto_sin, _) in zip(con, sin):
            if err_con is not None:
                res["paginas_rechazadas"] += 1
                res["rechazos_contenido"] += int(isinstance(err_con, SeguridadError)
                                                 and "contenido" in str(err_con))
            res["texto_distinto"] += int(texto_con != texto_sin)
        # costo aislado de la medición QPDF, sin pdfium
        from legereocr.ingesta import pdf as ingesta_pdf
        os.environ.pop("LEGERE_MAX_CONTENIDO_PAGINA", None)
        ingesta_pdf._MEDIDAS_FUERA_DE_PDFIUM.clear()
        ingesta_pdf._DESCIFRADO.clear()
        t0 = time.perf_counter()
        for i in range(len(con)):
            try:
                ingesta_pdf.verificar_contenido(ruta, i)
            except IngestaError:
                pass
        res["t_medicion_s"] += time.perf_counter() - t0
    if res["paginas"]:
        res["ms_medicion_por_pagina"] = 1000 * res["t_medicion_s"] / res["paginas"]
        res["sobrecosto_ingesta_pct"] = 100 * (res["t_con_s"] - res["t_sin_s"]) / max(res["t_sin_s"], 1e-9)
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("modo", choices=("imagenes", "pdf"))
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--ocr", action="store_true")
    ap.add_argument("--patron", default="*", help="glob de las imágenes (para partir una corrida)")
    ap.add_argument("--ligero", action="store_true", help="OCR con Legere().texto en vez de analizar")
    ap.add_argument("--salida", type=Path, default=None)
    a = ap.parse_args()
    res = medir_imagenes(a.dirs, a.ocr, a.patron, a.ligero) if a.modo == "imagenes" else medir_pdf(a.dirs[0])
    texto = json.dumps(res, ensure_ascii=False, indent=1)
    if a.salida:
        a.salida.write_text(texto, encoding="utf-8")
    print(texto)
    return 0


if __name__ == "__main__":
    sys.exit(main())

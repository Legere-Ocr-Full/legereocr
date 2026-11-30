r"""Identidad del PDF transcrito con y sin ``LEGERE_FOTO_IMAGEN_CONF`` (0 contra 0.80) sobre una lista de imagenes.

    LEGERE_MODELOS=<modelos> .venv\Scripts\python.exe -I -X utf8 benchmark\fotos\identidad_fotoimagen.py \
        --carpeta DIR | --manifiesto manifiesto.json [--n N] --salida r.json

Para cada imagen: hay foto?; el contenido de la pagina (flujo + XObjects) es identico con la regla puesta y quitada?
Solo debe cambiar en paginas de foto. El texto y las cajas del Documento no dependen de la regla (vive en el escritor).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(RAIZ))


def _huella(ruta: Path) -> str:
    import pikepdf
    h = hashlib.sha256()
    with pikepdf.open(str(ruta)) as pdf:
        for pag in pdf.pages:
            h.update(pag.Contents.read_bytes() if not isinstance(pag.Contents, pikepdf.Array)
                     else b"".join(c.read_bytes() for c in pag.Contents))
            xo = pag.get("/Resources", {}).get("/XObject", {})
            for k in sorted(xo.keys()):
                h.update(k.encode())
                h.update(xo[k].read_raw_bytes())
    return h.hexdigest()


def _huella_doc(doc) -> str:
    h = hashlib.sha256()
    for p in doc.paginas:
        for ln in p.lineas:
            h.update(repr((ln.texto, tuple(round(float(v), 2) for v in ln.caja), round(float(ln.confianza), 4))).encode())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--carpeta")
    g.add_argument("--manifiesto")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    if a.carpeta:
        rutas = sorted(str(p) for p in Path(a.carpeta).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    else:
        rutas = [m["imagen"] for m in json.loads(Path(a.manifiesto).read_text(encoding="utf-8"))]
    rutas = [r for r in rutas if Path(r).exists()]
    if a.n:
        rutas = rutas[:a.n]
    from legereocr import Legere
    from legereocr.salidas.pdf_transcrito import pdf_transcrito
    leg = Legere(modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
    tmp = Path(tempfile.mkdtemp(prefix="idf_"))
    filas = []
    TODO = {"LEGERE_FOTO_IMAGEN_CONF": "0.80", "LEGERE_FOTO_RELECTURA": "0.25"}      # lo nuevo, encendido
    NADA = {"LEGERE_FOTO_IMAGEN_CONF": "0", "LEGERE_FOTO_RELECTURA": "0"}
    for k, r in enumerate(rutas):
        for kk, v in NADA.items():
            os.environ[kk] = v
        doc, imagenes = leg._doc_e_imagenes(r, None, None, con_figuras=True)
        foto = any(((p.diagnostico or {}).get("foto") or (p.diagnostico or {}).get("foto_correccion"))
                   for p in doc.paginas)
        h = {}
        for etiqueta, env in (("sin", NADA), ("con", TODO)):
            for kk, v in env.items():
                os.environ[kk] = v
            sal = tmp / f"{k}_{etiqueta}.pdf"
            pdf_transcrito(doc, sal, imagenes=imagenes or None, idioma=leg._idioma, dominio=leg._dominio)
            h[etiqueta] = _huella(sal)
            sal.unlink()
        huella_doc = _huella_doc(doc)
        doc_igual = True
        if not foto:      # el Documento con la relectura encendida: texto y cajas identicos
            imagenes.__exit__(None, None, None)
            for kk, v in TODO.items():
                os.environ[kk] = v
            doc2, imagenes = leg._doc_e_imagenes(r, None, None, con_figuras=True)
            doc_igual = _huella_doc(doc2) == huella_doc
        imagenes.__exit__(None, None, None)
        filas.append({"n": k, "foto": foto, "identico": h["sin"] == h["con"], "doc_identico": doc_igual})
        print(k, foto, h["sin"] == h["con"], doc_igual, flush=True)
    leg.cerrar()
    res = {"imagenes": len(filas), "con_foto": sum(f["foto"] for f in filas),
           "distintos_sin_foto": sum(1 for f in filas if not f["foto"] and not f["identico"]),
           "distintos_con_foto": sum(1 for f in filas if f["foto"] and not f["identico"]),
           "docs_distintos_sin_foto": sum(1 for f in filas if not f["foto"] and not f["doc_identico"])}
    print(res)
    Path(a.salida).write_text(json.dumps({"resumen": res, "filas": filas}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

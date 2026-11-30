"""Espacio de coordenadas de hOCR/ALTO: documentos cacheados, escritura por espacio, identidad y paneles.

  python -I -X utf8 benchmark/banco_salidas/hocrespacio.py docs-gt  --salida D            # Documentos del GT 172 (OCR real)
  python -I -X utf8 benchmark/banco_salidas/hocrespacio.py escribir --docs D/docs/legere --salida S --espacio corregida|original
  python -I -X utf8 benchmark/banco_salidas/hocrespacio.py identidad A B                  # byte a byte entre dos carpetas
  python -I -X utf8 benchmark/banco_salidas/hocrespacio.py paneles --docs D/docs/legere --salida V --ids a,b,c

Los Documentos del banco de 74 se cachean con ``benchmark/hocralto/cachear_docs.py``. Variables: ``LEGERE_REPO_PRINCIPAL`` (datos
y modelos gitignorados). ``escribir`` corre con el ``legereocr`` del repo desde donde se lanza: para el antes/después, lánzalo
desde una copia del código anterior y desde la actual. Todo lo que escribe lleva texto de las páginas: va FUERA del repo.
"""
from __future__ import annotations

import argparse
import os
import pickle
import re
import sys
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
AQUI = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AQUI))


def _docs_gt(salida: Path) -> int:
    os.environ.setdefault("LEGERE_ARENA", "0")
    os.environ.setdefault("LEGERE_MODELOS", str(RAIZ / "modelos"))
    from legereocr import Legere
    imagenes = sorted((RAIZ / "benchmark" / "fase0" / "corpus" / "imagenes").glob("*.png"))
    destino = salida / "docs" / "legere"
    destino.mkdir(parents=True, exist_ok=True)
    ocr = Legere()
    try:
        for img in imagenes:
            dest = destino / f"{img.stem}.pkl"
            if not dest.is_file():
                dest.write_bytes(pickle.dumps(ocr.analizar(img, regiones=True, tablas=True)))
    finally:
        ocr.cerrar()
    print(f"{len(imagenes)} documentos")
    return 0


def _escribir(docs: Path, salida: Path, espacio: str) -> int:
    import legereocr
    from legereocr.salidas.alto import alto
    from legereocr.salidas.hocr import hocr
    print("legereocr:", Path(legereocr.__file__).resolve().parents[1].name)
    for p in sorted(docs.glob("*.pkl")):
        doc = pickle.loads(p.read_bytes())
        carpeta = salida / p.stem
        carpeta.mkdir(parents=True, exist_ok=True)
        (carpeta / "hocr.html").write_text(hocr(doc, espacio=espacio), "utf-8", newline="")
        (carpeta / "alto.xml").write_text(alto(doc, espacio=espacio), "utf-8", newline="")
    return 0


def _identidad(a: Path, b: Path) -> int:
    iguales = distintos = 0
    for f in sorted(a.rglob("*")):
        if f.is_file():
            g = b / f.relative_to(a)
            if g.is_file() and f.read_bytes() == g.read_bytes():
                iguales += 1
            else:
                distintos += 1
                print("distinto:", f.relative_to(a))
    print(f"iguales {iguales}, distintos {distintos}")
    return 1 if distintos else 0


def _paneles(docs: Path, salida: Path, ids: list[str]) -> int:
    import cv2
    import numpy as np
    from legereocr.salidas.geometria_palabras import ImagenesDePagina  # noqa: F401
    from legereocr.salidas.alto import alto
    from legereocr.salidas.hocr import hocr
    salida.mkdir(parents=True, exist_ok=True)

    def cajas(xml: str) -> list[tuple[int, int, int, int]]:
        return [tuple(int(v) for v in m) for m in re.findall(r'class="ocrx_word"[^>]*title="bbox (\d+) (\d+) (\d+) (\d+);', xml)]

    def leer(ruta: str):
        return cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_COLOR)

    def dibujar(img, lista, color):
        for x0, y0, x1, y1 in lista:
            cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        return img

    for id_ in ids:
        doc = pickle.loads((docs / f"{id_}.pkl").read_bytes())
        orig = leer(doc.ruta)
        pag = doc.paginas[0]
        # corregida: la imagen que ve el pipeline (se reproduce la transformación desde el archivo)
        from legereocr.salidas.geometria_palabras import imagen_gris_de_pagina
        gris = imagen_gris_de_pagina(doc, pag)
        corr = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR) if gris is not None else np.full((pag.alto, pag.ancho, 3), 255, np.uint8)
        nuevo = dibujar(orig.copy(), cajas(hocr(doc, espacio="original")), (0, 0, 255))
        viejo = dibujar(corr, cajas(hocr(doc, espacio="corregida")), (255, 0, 0))
        lado = 900
        partes = []
        for im in (orig, viejo, nuevo):
            f = lado / max(im.shape[:2])
            partes.append(cv2.resize(im, (max(1, int(im.shape[1] * f)), max(1, int(im.shape[0] * f)))))
        alto_max = max(p.shape[0] for p in partes)
        lienzo = np.full((alto_max, sum(p.shape[1] for p in partes) + 20, 3), 255, np.uint8)
        x = 0
        for p in partes:
            lienzo[:p.shape[0], x:x + p.shape[1]] = p
            x += p.shape[1] + 10
        cv2.imencode(".png", lienzo)[1].tofile(str(salida / f"{id_}.png"))
        print(id_, "ok")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("docs-gt")
    s.add_argument("--salida", type=Path, required=True)
    s = sub.add_parser("escribir")
    s.add_argument("--docs", type=Path, required=True)
    s.add_argument("--salida", type=Path, required=True)
    s.add_argument("--espacio", choices=["corregida", "original"], required=True)
    s = sub.add_parser("identidad")
    s.add_argument("a", type=Path)
    s.add_argument("b", type=Path)
    s = sub.add_parser("paneles")
    s.add_argument("--docs", type=Path, required=True)
    s.add_argument("--salida", type=Path, required=True)
    s.add_argument("--ids", required=True)
    a = ap.parse_args()
    if a.cmd == "docs-gt":
        return _docs_gt(a.salida)
    if a.cmd == "escribir":
        return _escribir(a.docs, a.salida, a.espacio)
    if a.cmd == "identidad":
        return _identidad(a.a, a.b)
    return _paneles(a.docs, a.salida, a.ids.split(","))


if __name__ == "__main__":
    raise SystemExit(main())

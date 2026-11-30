"""Compuerta T1: ida y vuelta del gancho de traducción sobre imágenes reales del banco.

Para cada imagen: un pase de OCR (el mismo de ``Legere.word`` / ``pdf_transcrito``), y contra lo que sale HOY
(sin gancho) compara markdown, estructura, hOCR, ALTO, Word (document.xml) y PDF transcrito (contenido de página)
con la traducción IDENTIDAD ``{id: texto original}``. Además simula una traducción a MAYÚSCULAS y otra que alarga
~30 %, y comprueba que no se pierde ningún segmento, cuántos avisos de «no traducir» da y que el PDF reduce letra.

Uso (bajo ``benchmark/con_tope.py --gb 8``)::

    python benchmark/traduccion/ida_vuelta.py --corpus RUTA/imagenes --cada 4 --salida r.json

Solo conteos y métricas en la salida; ninguna ruta ni texto del documento.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import pikepdf

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from legereocr import Legere                                                    # noqa: E402
from legereocr.salidas import (alto, documento_a_word, estructura, hocr, markdown,   # noqa: E402
                               pdf_transcrito, reinsertar, segmentos_traducibles)


def _pdf_contenido(doc, imagenes, ruta: Path) -> bytes:
    pdf_transcrito(doc, ruta, imagenes=imagenes or None)
    with pikepdf.open(ruta) as p:
        return b"".join(pag.Contents.read_bytes() for pag in p.pages)


def _docx_xml(doc, imagenes, ocr, ruta: Path) -> bytes:
    documento_a_word(doc, ruta, imagenes or None, modelos_dir=ocr._modelos_dir, perfil=ocr._perfil)
    return zipfile.ZipFile(ruta).read("word/document.xml")


def _tamanos(contenido: bytes) -> list[float]:
    return [float(m) for m in re.findall(rb"/F\d ([\d.]+) Tf", contenido)]


def _salidas(doc, imagenes, ocr, tmp: Path, tag: str) -> dict:
    return {"markdown": markdown(doc),
            "estructura": json.dumps(estructura(doc), sort_keys=True, default=str),
            "hocr": hocr(doc), "alto": alto(doc),
            "word": _docx_xml(doc, imagenes, ocr, tmp / f"{tag}.docx"),
            "pdf": _pdf_contenido(doc, imagenes, tmp / f"{tag}.pdf")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", required=True, help="carpeta con imágenes (png/jpg)")
    ap.add_argument("--cada", type=int, default=4, help="toma una imagen de cada N (orden alfabético)")
    ap.add_argument("--salida", required=True)
    args = ap.parse_args(argv)

    imagenes_ruta = sorted(p for p in Path(args.corpus).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    muestra = imagenes_ruta[::max(1, args.cada)]
    ocr = Legere()
    res = {"n": 0, "segmentos": 0, "celdas": 0, "con_tabla": 0, "identidad_diferencias": {}, "ids_distintos_entre_caminos": 0,
           "mayusculas": {"segmentos_perdidos": 0, "avisos_no_traducir": 0, "reinsertados": 0},
           "alargar30": {"segmentos_perdidos": 0, "avisos_no_traducir": 0, "reinsertados": 0, "pdf_letra_menor": 0,
                         "pdf_letra_igual": 0, "pdf_letra_mayor": 0},
           "sin_cambios_con_gancho_apagado": True, "segundos": 0.0}
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        for i, ruta in enumerate(muestra):
            doc, imgs = ocr._doc_e_imagenes(ruta, None, None, con_figuras=True, imagen_nativas=True)
            with imgs:
                segs = segmentos_traducibles(doc)
                res["n"] += 1
                res["segmentos"] += len(segs)
                res["celdas"] += sum(1 for s in segs if s.tipo == "celda")
                res["con_tabla"] += int(any(s.tipo == "celda" for s in segs))
                base = _salidas(doc, imgs, ocr, tmp, "base")
                ident = reinsertar(doc, {s.id: s.texto for s in segs})
                otra = _salidas(ident, imgs, ocr, tmp, "ident")
                for clave in base:
                    if base[clave] != otra[clave]:
                        res["identidad_diferencias"][clave] = res["identidad_diferencias"].get(clave, 0) + 1
                if base["markdown"] != markdown(doc):          # el original no cambia por haber usado el gancho
                    res["sin_cambios_con_gancho_apagado"] = False
                for nombre, f in (("mayusculas", str.upper),
                                  ("alargar30", lambda t: t + " " + " ".join(["extra"] * max(1, len(t) // 24)))):
                    nuevo = reinsertar(doc, {s.id: f(s.texto) for s in segs})
                    inf = nuevo.diagnostico["traduccion"]
                    res[nombre]["segmentos_perdidos"] += len(segs) - len(segmentos_traducibles(nuevo))
                    res[nombre]["avisos_no_traducir"] += sum(a["tipo"] == "no_traducir_alterado" for a in inf["avisos"])
                    res[nombre]["reinsertados"] += inf["reinsertados"]
                    if nombre == "alargar30":
                        t_nuevo = _tamanos(_pdf_contenido(nuevo, imgs, tmp / "largo.pdf"))
                        t_base = _tamanos(base["pdf"])
                        m_n, m_b = (min(t_nuevo) if t_nuevo else 0), (min(t_base) if t_base else 0)
                        res[nombre]["pdf_letra_menor" if m_n < m_b - 1e-6 else
                                    "pdf_letra_mayor" if m_n > m_b + 1e-6 else "pdf_letra_igual"] += 1
                if i % 4 == 0:                                  # ids iguales por los dos caminos de la API
                    doc2, imgs2 = ocr._doc_e_imagenes(ruta, None, None, con_figuras=False)
                    with imgs2:
                        pass
                    if [(s.id, s.texto) for s in segmentos_traducibles(doc2)] != [(s.id, s.texto) for s in segs]:
                        res["ids_distintos_entre_caminos"] += 1
            print(f"{i + 1}/{len(muestra)}", file=sys.stderr, flush=True)
    res["segundos"] = round(time.perf_counter() - t0, 1)
    Path(args.salida).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

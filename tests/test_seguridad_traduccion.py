"""Seguridad del gancho de traducción: el texto traducido es ENTRADA HOSTIL y pasa por los mismos escapes que
el texto del OCR (hOCR, ALTO, CSV, Markdown, Word, PDF) y por una limpieza propia de controles y bidi.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile

import pikepdf
import pytest

from legereocr import relaciones
from legereocr.salidas import (alto, estructura, hocr, markdown, pdf_transcrito, reinsertar, segmentos_traducibles)
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

BIDI = "‮‭‪‫‬⁦⁧⁨⁩"
PAYLOADS = [
    "<script>alert(1)</script>",
    'x" onmouseover="alert(1)',
    "]]><![CDATA[ <b>",
    "[clic](javascript:alert(1))",
    "<img src=x onerror=alert(1)>",
    "a & b < c > d",
    "(parentesis) \\ barra \\( cierre ) PDF",
]


def _linea(texto, x0, y0, x1, y1):
    return Linea(texto=texto, caja=(float(x0), float(y0), float(x1), float(y1)), confianza=0.97,
                 palabras=[Palabra(w, (x0, y0, x1, y1), 0.97) for w in texto.split()])


def _doc():
    lineas = [_linea("Un parrafo normal de prueba para traducir", 100, 200, 800, 232),
              _linea("segunda linea del mismo parrafo de prueba", 100, 240, 800, 272)]
    pagina = Pagina(indice=0, ancho=1000, alto=1200, lineas=lineas, transformacion=Transformacion(),
                    diagnostico={"dpi_efectivo": 150.0})
    relaciones.extraer_pagina(pagina)
    return Documento(paginas=[pagina], ruta="s.pdf", version_pipeline="t")


@pytest.mark.parametrize("carga", PAYLOADS)
def test_cargas_hostiles_salen_escapadas_en_todas_las_salidas(tmp_path, carga):
    doc = _doc()
    seg = segmentos_traducibles(doc)[0]
    nuevo = reinsertar(doc, {seg.id: carga})
    # hOCR y ALTO siguen siendo XML bien formado y sin elementos inyectados
    for xml in (hocr(nuevo), alto(nuevo)):
        raiz = ET.fromstring(xml)
        etiquetas = {e.tag.split("}")[-1] for e in raiz.iter()}
        assert not ({"script", "img", "b"} & etiquetas)
        assert not any("onmouseover" in k or "onerror" in k for e in raiz.iter() for k in e.attrib)
    md = markdown(nuevo)
    assert "<script" not in md and "<img" not in md
    if "javascript" in carga:
        assert "\\[" in md                  # el corchete queda escapado: no forma enlace
    # el PDF se escribe y se puede reabrir (paréntesis y barras literales escapados)
    pdf = tmp_path / "h.pdf"
    pdf_transcrito(nuevo, pdf)
    with pikepdf.open(pdf) as p:
        assert len(p.pages) == 1


def test_word_con_cargas_hostiles_es_xml_valido(tmp_path):
    pytest.importorskip("docx")
    from legereocr.salidas import documento_a_word

    doc = _doc()
    seg = segmentos_traducibles(doc)[0]
    nuevo = reinsertar(doc, {seg.id: "<script>x</script> ]]> & \x00 \x1b fin"})
    destino = tmp_path / "h.docx"
    documento_a_word(nuevo, destino)
    ET.fromstring(zipfile.ZipFile(destino).read("word/document.xml"))      # XML válido (sin NUL ni controles)


def test_bidi_y_controles_se_quitan_del_texto_traducido():
    doc = _doc()
    seg = segmentos_traducibles(doc)[0]
    nuevo = reinsertar(doc, {seg.id: f"hola {BIDI}mundo\x00\x07\x1b\x85 fin\ud800"})
    texto = " ".join(l.texto for l in nuevo.paginas[0].lineas)
    assert not any(c in texto for c in BIDI) and "\x00" not in texto and "\x1b" not in texto
    assert "hola mundo" in texto
    assert not any(c in str(estructura(nuevo)) for c in BIDI)


def test_formula_en_celda_se_blinda_en_csv():
    from legereocr.tablas import Celda, Tabla

    pagina = _doc().paginas[0]
    celdas = [Celda(0, 0, 1, 1, (100, 600, 400, 660), "Concepto", 0.9, 0.9, 0.9, True),
              Celda(1, 0, 1, 1, (100, 660, 400, 720), "dato", 0.9, 0.9, 0.9, False)]
    pagina.tablas = [Tabla(region=(100, 600, 400, 720), confianza_region=0.9, n_filas=2, n_columnas=1, celdas=celdas,
                           encabezados=["Concepto"], registros=[{"Concepto": "dato"}])]
    doc = Documento(paginas=[pagina], ruta="s.pdf", version_pipeline="t")
    ident = next(s.id for s in segmentos_traducibles(doc) if s.texto == "dato")
    nuevo = reinsertar(doc, {ident: "=HYPERLINK(\"http://x\",\"a\")"})
    tabla = nuevo.paginas[0].tablas[0]
    assert tabla.registros[0]["Concepto"].startswith("=")          # el dato queda tal cual...
    assert tabla.csv().splitlines()[1].startswith("'=") or tabla.csv().splitlines()[1].startswith("\"'=")   # ...el CSV lo blinda
    assert "<" not in tabla.markdown().replace("&lt;", "")


def test_limites_de_tamano():
    doc = _doc()
    seg = segmentos_traducibles(doc)[0]
    with pytest.raises(ValueError):
        reinsertar(doc, {seg.id: "x" * 100_001})
    with pytest.raises(TypeError):
        reinsertar(doc, {seg.id: b"bytes"})
    with pytest.raises(TypeError):
        reinsertar(doc, {1: "a"})


def test_id_desconocido_no_inyecta_ni_se_refleja_sin_tope():
    doc = _doc()
    nuevo = reinsertar(doc, {"<script>" + "A" * 5000: "x"})
    avisos = nuevo.diagnostico["traduccion"]["avisos"]
    assert avisos[0]["tipo"] == "id_desconocido" and len(avisos[0]["id"]) <= 80


def test_ids_con_script_no_cambian_nada():
    doc = _doc()
    nuevo = reinsertar(doc, {"p0.b0.__class__": "x", "../../etc/passwd": "y"})
    assert markdown(nuevo) == markdown(doc)

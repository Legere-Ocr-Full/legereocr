"""``agregar_tabla``: tabla nativa de Word (se lee el XML del docx generado)."""
from __future__ import annotations

import io

import pytest

pytest.importorskip("docx")

from docx import Document  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402

from legereocr.salidas.tablas_doc import CeldaDoc, TablaDoc  # noqa: E402
from legereocr.salidas.word_tablas import agregar_tabla  # noqa: E402
from legereocr.tipos import Linea  # noqa: E402

ESC = 0.36          # px -> pt (200 dpi)


def _ln(texto, caja):
    return Linea(texto, caja, 0.9, [])


def _celda(f, c, caja, texto="", bordes=None, **kw):
    lineas = [_ln(texto, (caja[0] + 10, caja[1] + 8, caja[0] + 10 + 12 * len(texto), caja[1] + 40))] \
        if texto else []
    return CeldaDoc(fila=f, columna=c, caja=caja, texto=texto, lineas=lineas,
                    bordes=bordes or {"arriba": False, "abajo": False, "izq": False, "der": False},
                    **kw)


def _tabla(celdas, xs, ys, **kw):
    return TablaDoc(caja=(xs[0], ys[0], xs[-1], ys[-1]), n_filas=len(ys) - 1,
                    n_columnas=len(xs) - 1, celdas=celdas, fronteras_x=xs, fronteras_y=ys, **kw)


def _recargar(doc):
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return Document(buf)


def _xml(tabla_docx):
    return tabla_docx._tbl


def test_anchos_nunca_pasan_del_maximo_y_alto_minimo_real():
    xs, ys = [0, 1000, 2000, 3000], [0, 100, 300]          # 3000 px * 0.36 = 1080 pt
    celdas = [_celda(f, c, (xs[c], ys[f], xs[c + 1], ys[f + 1]), "a") for f in range(2)
              for c in range(3)]
    doc = Document()
    t = agregar_tabla(doc, _tabla(celdas, xs, ys), esc=ESC, ancho_max_pt=468, sangria_pt=18)
    t = _recargar(doc).tables[0]
    cols = [int(g.get(qn("w:w"))) for g in t._tbl.tblGrid.findall(qn("w:gridCol"))]
    assert sum(cols) <= (468 - 18) * 20 + 3
    assert len(set(cols)) == 1
    filas = t._tbl.findall(qn("w:tr"))
    alturas = [int(f.trPr.find(qn("w:trHeight")).get(qn("w:val"))) for f in filas]
    assert alturas[0] == pytest.approx(100 * ESC * 20, abs=2)
    assert alturas[1] == pytest.approx(200 * ESC * 20, abs=2)
    assert filas[0].trPr.find(qn("w:trHeight")).get(qn("w:hRule")) == "atLeast"
    ind = t._tbl.tblPr.find(qn("w:tblInd"))
    assert int(ind.get(qn("w:w"))) == 360


def test_bordes_solo_en_las_aristas_con_regla():
    xs, ys = [0, 300, 600], [0, 100, 200]
    sin = {"arriba": False, "abajo": False, "izq": False, "der": False}
    celdas = [
        _celda(0, 0, (0, 0, 300, 100), "a", {**sin, "abajo": True}),
        _celda(0, 1, (300, 0, 600, 100), "b"),
        _celda(1, 0, (0, 100, 300, 200), "c"),
        _celda(1, 1, (300, 100, 600, 200), "d", {**sin, "izq": True}),
    ]
    doc = Document()
    agregar_tabla(doc, _tabla(celdas, xs, ys), esc=ESC, ancho_max_pt=500)
    t = _recargar(doc).tables[0]

    def lados(f, c):
        b = t.cell(f, c)._tc.tcPr.find(qn("w:tcBorders"))
        return set() if b is None else {e.tag.split("}")[1] for e in b}

    assert lados(0, 0) == {"bottom"} and lados(1, 0) == {"top", "right"}   # arista compartida
    assert lados(0, 1) == set() and lados(1, 1) == {"left"}
    assert t._tbl.tblPr.find(qn("w:tblBorders")) is None


def test_combinadas_texto_y_tamano_de_la_tinta():
    xs, ys = [0, 300, 600], [0, 100, 200]
    celdas = [
        _celda(0, 0, (0, 0, 600, 100), "Titulo", colspan=2, tam_px=25.0, negrita=True),
        _celda(1, 0, (0, 100, 300, 200), "uno", tam_px=25.0),
        _celda(1, 1, (300, 100, 600, 200), ""),
    ]
    celdas[0].colspan = 2
    doc = Document()
    agregar_tabla(doc, _tabla(celdas, xs, ys), esc=ESC, ancho_max_pt=500)
    t = _recargar(doc).tables[0]
    assert t.cell(0, 0)._tc is t.cell(0, 1)._tc
    run = t.cell(0, 0).paragraphs[0].runs[0]
    assert run.text == "Titulo" and run.bold
    assert run.font.size.pt == 9.0                            # 25 px * 0.36 pt, a 0.5 pt
    assert not t.cell(1, 0).paragraphs[0].runs[0].bold
    assert t.cell(1, 0).paragraphs[0].paragraph_format.space_after.pt == 0
    mar = t._tbl.tblPr.find(qn("w:tblCellMar"))
    assert int(mar.find(qn("w:top")).get(qn("w:w"))) == 0
    assert t._tbl.tblPr.find(qn("w:tblLayout")).get(qn("w:type")) == "fixed"


def test_alineaciones_y_texto_vertical():
    xs, ys = [0, 300, 600, 900], [0, 200]
    cel = [
        CeldaDoc(0, 0, caja=(0, 0, 300, 200), texto="izq", lineas=[_ln("izq", (10, 10, 70, 40))]),
        CeldaDoc(0, 1, caja=(300, 0, 600, 200), texto="centro",
                 lineas=[_ln("centro", (400, 80, 500, 120))]),
        CeldaDoc(0, 2, caja=(600, 0, 900, 200), texto="der",
                 lineas=[_ln("der", (800, 150, 890, 190))], vertical=True),
    ]
    doc = Document()
    agregar_tabla(doc, _tabla(cel, xs, ys), esc=ESC, ancho_max_pt=500)
    t = _recargar(doc).tables[0]
    jc = [t.cell(0, k).paragraphs[0]._p.pPr.find(qn("w:jc")) for k in range(3)]
    assert jc[0] is None or jc[0].get(qn("w:val")) == "left"
    assert jc[1].get(qn("w:val")) == "center" and jc[2].get(qn("w:val")) == "right"
    va = [t.cell(0, k)._tc.tcPr.find(qn("w:vAlign")).get(qn("w:val")) for k in range(3)]
    assert va == ["top", "center", "bottom"]
    td = t.cell(0, 2)._tc.tcPr.find(qn("w:textDirection"))
    assert td is not None and td.get(qn("w:val")) == "btLr"
    assert t.cell(0, 0)._tc.tcPr.find(qn("w:textDirection")) is None


def test_renglon_con_huecos_va_con_tabuladores():
    xs, ys = [0, 600], [0, 100]
    c = CeldaDoc(0, 0, caja=(0, 0, 600, 100), texto="SEXO PAIS",
                 lineas=[_ln("SEXO", (10, 10, 100, 40)), _ln("PAIS", (400, 12, 480, 42))])
    doc = Document()
    agregar_tabla(doc, _tabla([c], xs, ys), esc=ESC, ancho_max_pt=500)
    p = _recargar(doc).tables[0].cell(0, 0).paragraphs
    assert len(p) == 1 and "SEXO" in p[0].text and "\t" in p[0].text and p[0].text.endswith("PAIS")
    assert len(p[0]._p.pPr.find(qn("w:tabs"))) == 2


def test_dentro_de_una_celda_y_sin_fronteras():
    ext = Document()
    marco = _tabla([_celda(0, 0, (0, 0, 600, 300), "")], [0, 600], [0, 300])
    t_ext = agregar_tabla(ext, marco, esc=ESC, ancho_max_pt=400)
    celdas = [_celda(f, c, (c * 200, f * 100, c * 200 + 200, f * 100 + 100), "x") for f in range(2)
              for c in range(3)]
    interna = TablaDoc(caja=(0, 0, 600, 200), n_filas=2, n_columnas=3, celdas=celdas)   # sin malla
    agregar_tabla(t_ext.cell(0, 0), interna, esc=ESC, ancho_max_pt=200)
    t = _recargar(ext).tables[0]
    assert len(t.cell(0, 0).tables) == 1
    cols = [int(g.get(qn("w:w"))) for g in t.cell(0, 0).tables[0]._tbl.tblGrid.findall(qn("w:gridCol"))]
    assert len(cols) == 3 and sum(cols) <= 200 * 20 + 3


def test_celdas_en_la_misma_posicion_no_se_funden_etiqueta_y_valor():
    """Etiqueta chica arriba y valor grande debajo en la misma celda lógica: un párrafo cada uno."""
    xs, ys = [0, 1000], [0, 300]
    etiqueta = _celda(0, 0, (0, 0, 1000, 60), "Municipio", tam_px=30)
    valor = _celda(0, 0, (0, 70, 1000, 280), "Embraer", tam_px=60)
    doc = Document()
    agregar_tabla(doc, _tabla([valor, etiqueta], xs, ys), esc=ESC, ancho_max_pt=468)
    t = _recargar(doc).tables[0]
    pars = t.cell(0, 0).paragraphs
    assert [p.text for p in pars] == ["Municipio", "Embraer"]
    assert pars[0].runs[0].font.size.pt < pars[1].runs[0].font.size.pt


def test_tamano_de_letra_de_celda_girada_sale_del_ancho_de_la_caja():
    """Sin tamaño medido, una celda con texto girado usa el grosor de su caja (el alto de la letra), no su largo."""
    from legereocr.salidas.word_tablas import _tam_pt

    ln = Linea("ESPECIFICO", (10.0, 10.0, 40.0, 400.0), 0.95, [])        # 30 px de grosor, 390 de largo
    girada = CeldaDoc(fila=0, columna=0, texto="ESPECIFICO", lineas=[ln], vertical=True)
    derecha = CeldaDoc(fila=0, columna=0, texto="ESPECIFICO", lineas=[ln], vertical=False)
    assert _tam_pt(girada, 0.5) < 12
    assert _tam_pt(derecha, 0.5) > _tam_pt(girada, 0.5)

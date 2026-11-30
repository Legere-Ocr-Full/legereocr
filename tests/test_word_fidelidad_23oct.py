"""Fidelidad del Word (23-oct): cada elemento queda en su y; nada abre renglones ni páginas de más."""
from __future__ import annotations

import pytest

pytest.importorskip("docx")

from docx import Document  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402

from legereocr.salidas import maqueta as Q  # noqa: E402
from legereocr.salidas import word as W  # noqa: E402
from legereocr.salidas.maqueta import FiguraM, Parrafo, Renglon, Tramo  # noqa: E402
from legereocr.salidas.tablas_doc import CeldaDoc, TablaDoc  # noqa: E402
from legereocr.tipos import Linea  # noqa: E402


class _Fig:
    png = b""
    alt = ""


def _p(texto, y0, inter=10.0, tam=8.0, **kw):
    return Parrafo(renglones=[Renglon([Tramo(texto, tam)])], interlineado=inter, y0=y0, alto=inter, **kw)


# --- anchos -----------------------------------------------------------------------------------
def test_proteger_ancho_cuenta_el_espacio_entre_tramos():
    """«Entrate » + «genzia»: el espacio de en medio también ocupa; sin contarlo Word partía el renglón."""
    trs = [Tramo("Entrate ", 11.5), Tramo("genzia", 11.5)]
    junto = Q._ancho_arial("Entrate genzia", False) * 11.5
    Q._proteger_ancho([Renglon(trs)], junto * 0.9)
    assert trs[0].escala < 1.0 and trs[1].escala < 1.0
    sin_espacio = Q._ancho_arial("Entrategenzia", False) * 11.5
    trs2 = [Tramo("Entrate ", 11.5), Tramo("genzia", 11.5)]
    Q._proteger_ancho([Renglon(trs2)], sin_espacio * 1.01)       # con el espacio no cabe aunque sin él sí
    assert trs2[0].escala < 1.0


def _derecha_pt(p, ancho, celda=False):
    doc = Document()
    cont = doc.add_table(rows=1, cols=1).cell(0, 0) if celda else doc
    W._escribir_parrafo(W._Destino(cont, celda), p, False, ancho)
    return int(cont.paragraphs[0]._p.pPr.find(qn("w:ind")).get(qn("w:right"))) / 20.0


def test_holgura_de_tabulador_dentro_del_texto_y_fuera_de_celda():
    """El tabulador viaja DENTRO del texto del tramo y el renglón es de página (no de celda)."""
    p = Parrafo(renglones=[Renglon([Tramo("uno\tdos mas", 8.0)]), Renglon([Tramo("otro", 8.0)])],
                tabuladores=[(60.0, "izq")], sangria_der=0.0)
    assert -W._HOLGURA_TABS_MAX_PT <= _derecha_pt(p, 70.0) < 0


# --- figuras ----------------------------------------------------------------------------------
def test_figura_al_lado_de_un_parrafo_flota_en_vez_de_apilarse():
    fig = FiguraM(figura=_Fig(), ancho=40, alto=22, x=300, y0=100)
    texto = _p("RESUMEN", 101.0, inter=10.0)
    elementos, flotan = Q._flotar_figuras_de_fila([texto, fig])
    assert flotan == [fig] and fig.flotante and elementos == [texto]


def test_figura_sola_en_su_renglon_sigue_en_linea():
    fig = FiguraM(figura=_Fig(), ancho=40, alto=22, x=300, y0=100)
    elementos, flotan = Q._flotar_figuras_de_fila([_p("antes", 60.0), fig, _p("despues", 140.0)])
    assert flotan == [] and fig in elementos


# --- interlineado -----------------------------------------------------------------------------
def test_renglones_sueltos_apilados_bajan_al_paso_real():
    a, b, c = _p("uno", 100.0, inter=27.6, tam=24.0), _p("dos", 123.4, inter=27.6, tam=24.0), \
        _p("tres", 146.8, inter=27.6, tam=24.0)
    Q._afinar_interlineados([a, b, c])
    paso = 23.4                                   # paso entre líneas base del original
    assert b.interlineado <= paso + 0.1
    assert b.interlineado >= Q._PISO_INTERLINEADO * 24.0 - 0.1
    base = lambda p: p.y0 + Q._BASE_EXACTA * p.interlineado          # noqa: E731
    assert base(b) - base(a) == pytest.approx(paso, abs=0.2)         # la base no se movió


def test_interlineado_no_baja_del_piso():
    a, b = _p("uno", 100.0, inter=27.6, tam=24.0), _p("dos", 105.0, inter=27.6, tam=24.0)
    Q._afinar_interlineados([a, b])
    assert a.interlineado >= Q._PISO_INTERLINEADO * 24.0 - 0.1


# --- tablas más cortas / más altas que su caja ------------------------------------------------
def _tabla_de_alto(ys):
    xs = [0, 500]
    celdas = [CeldaDoc(fila=f, columna=0, caja=(0, ys[f], 500, ys[f + 1]), texto="a",
                       lineas=[Linea("a", (10, ys[f] + 5, 40, ys[f] + 30), 0.9, [])],
                       bordes={"arriba": False, "abajo": False, "izq": False, "der": False})
              for f in range(len(ys) - 1)]
    return TablaDoc(caja=(0, ys[0], 500, ys[-1]), n_filas=len(ys) - 1, n_columnas=1, celdas=celdas,
                    fronteras_x=xs, fronteras_y=ys)


def _alto_real(tabla):
    return sum(r.height.pt for r in tabla.rows)


def test_tabla_mas_corta_que_su_caja_deja_espaciador():
    t = _tabla_de_alto([0, 100, 200])
    caja = Q.TablaM(tabla=t, ancho=180.0, alto=200 * 0.36 + 30.0)       # la caja pide 30 pt más de lo que mide
    doc = Document()
    W._escribir_elementos(W._Destino(doc, False), [caja], False, 0.36, 400.0)
    cuerpo = doc.element.body
    parrafos = [e for e in cuerpo if e.tag == qn("w:p")]
    assert parrafos, "tras la tabla debe quedar un espaciador con la diferencia"
    ln = parrafos[-1].find(qn("w:pPr")).find(qn("w:spacing")).get(qn("w:line"))
    assert int(ln) / 20.0 == pytest.approx(30.0, abs=1.0)


def test_tabla_mas_alta_que_su_caja_come_el_espacio_siguiente():
    t = _tabla_de_alto([0, 100, 200])
    caja = Q.TablaM(tabla=t, ancho=180.0, alto=200 * 0.36 - 20.0)       # la tabla real mide 20 pt más
    sig = _p("despues", 0.0)
    sig.antes = 25.0
    doc = Document()
    W._escribir_elementos(W._Destino(doc, False), [caja, sig], False, 0.36, 400.0)
    ult = [e for e in doc.element.body if e.tag == qn("w:p")][-1]
    antes = int(ult.find(qn("w:pPr")).find(qn("w:spacing")).get(qn("w:before"))) / 20.0
    assert antes == pytest.approx(5.0, abs=0.6)                         # 25 - 20 de deuda


def test_deuda_nunca_deja_espacio_negativo():
    d = W._Destino(Document(), False)
    d.deuda = 10.0
    assert d.neto(4.0) == 0.0 and d.deuda == pytest.approx(6.0)
    assert d.neto(20.0) == pytest.approx(14.0) and d.deuda == 0.0


# --- página manuscrita --------------------------------------------------------------------------
def _pagina_con_confianzas(confs):
    import numpy as np

    from legereocr.tipos import Pagina, Transformacion

    img = np.full((400, 600, 3), 255, np.uint8)
    lineas = []
    for k, c in enumerate(confs):
        y = 40 + 60 * k
        img[y + 10:y + 30, 50:300] = 30                      # tinta
        lineas.append(Linea(f"renglon {k}", (50, y, 300, y + 40), c, []))
    pag = Pagina(indice=0, ancho=600, alto=400, lineas=lineas,
                 transformacion=Transformacion(), diagnostico={"dpi_efectivo": 200})
    return pag, img


def test_pagina_mal_leida_va_como_recorte_con_el_texto_en_el_alternativo():
    pag, img = _pagina_con_confianzas([0.6, 0.7, 0.99])
    nueva, figs = W._recortes_de_lineas_dudosas(pag, img)
    assert [ln.texto for ln in nueva.lineas] == ["renglon 2"]            # la firme sigue siendo texto
    assert sorted(f.alt for f in figs) == ["renglon 0", "renglon 1"]
    assert all(f.transparente for f in figs)
    assert len(pag.lineas) == 3                                          # la original no se toca


def test_pagina_bien_leida_no_se_toca():
    pag, img = _pagina_con_confianzas([0.99, 0.98, 0.97])
    nueva, figs = W._recortes_de_lineas_dudosas(pag, img)
    assert nueva is pag and figs == []
    nueva, figs = W._recortes_de_lineas_dudosas(_pagina_con_confianzas([0.5, 0.5])[0], None)
    assert figs == []                                                    # sin imagen no hay recorte posible


def test_pagina_mal_leida_teclea_las_lineas_dentro_de_una_tabla():
    pag, img = _pagina_con_confianzas([0.6, 0.7, 0.99])
    nueva, figs = W._recortes_de_lineas_dudosas(pag, img, [(0, 0, 600, 130)])    # la tabla cubre los renglones 0 y 1
    assert [ln.texto for ln in nueva.lineas] == ["renglon 0", "renglon 1", "renglon 2"]
    assert figs == []


# --- anclaje de las flotantes (oct-25) --------------------------------------------------------
def test_flotantes_se_anclan_al_primer_parrafo_de_la_pagina_no_al_ultimo():
    d = Document()
    d.add_paragraph("parrafo previo")
    n_antes = len(W._hijos_cuerpo(d))
    for i in range(60):                                   # texto que desborda a otra página
        d.add_paragraph(f"renglon {i}")
    par = W._primer_parrafo_de_pagina(d, n_antes)
    assert par.text == "renglon 0"
    assert par.text != d.paragraphs[-1].text


def test_pagina_que_empieza_con_tabla_recibe_un_parrafo_minimo_al_principio():
    d = Document()
    d.add_paragraph("pagina anterior")
    n_antes = len(W._hijos_cuerpo(d))
    d.add_table(rows=1, cols=1)
    d.add_paragraph("despues de la tabla")
    par = W._primer_parrafo_de_pagina(d, n_antes)
    hijos = W._hijos_cuerpo(d)
    assert hijos[n_antes] is par._p and par.text == ""   # justo antes de la tabla
    assert hijos[n_antes + 1].tag == qn("w:tbl")


def test_pagina_sin_elementos_crea_un_parrafo_minimo():
    d = Document()
    n_antes = len(W._hijos_cuerpo(d))
    par = W._primer_parrafo_de_pagina(d, n_antes)
    assert par.text == "" and W._hijos_cuerpo(d)[n_antes] is par._p


def test_pagina_que_desborda_ancla_la_figura_al_principio_de_su_pagina(tmp_path, monkeypatch):
    import numpy as np
    from legereocr.salidas.figuras_doc import FiguraDoc
    from legereocr.tipos import Documento, Pagina, Transformacion

    cv2 = pytest.importorskip("cv2")
    png = cv2.imencode(".png", np.full((20, 40, 3), 90, np.uint8))[1].tobytes()

    def pagina(i):
        lineas = [Linea(texto=f"p{i} renglon {k}", caja=(100.0, 40.0 + 24 * k, 500.0, 60.0 + 24 * k),
                        confianza=0.99, palabras=[]) for k in range(40)]
        return Pagina(indice=i, ancho=800, alto=1100, lineas=lineas, transformacion=Transformacion())

    # la figura (transparente) pisa el primer renglón de cada página: flota, posición relativa a la página
    monkeypatch.setattr(W, "_figuras_de_pagina", lambda *a, **k: [
        FiguraDoc(caja=(120.0, 40.0, 220.0, 70.0), png=png, clase="sello", transparente=True)])
    doc = Documento(paginas=[pagina(0), pagina(1)], ruta="x", version_pipeline="t")
    img = np.full((1100, 800, 3), 255, np.uint8)
    out = tmp_path / "t.docx"
    W.documento_a_word(doc, out, {0: img, 1: img})
    d = Document(str(out))
    con_ancla = [p for p in d.paragraphs if p._p.findall(".//" + qn("wp:anchor"))]
    assert len(con_ancla) == 2
    assert con_ancla[0].text.startswith("p0 renglon 0")     # no el último renglón de la página
    assert con_ancla[1].text.startswith("p1 renglon 0")

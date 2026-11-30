"""Tipografia, segunda vuelta: cursiva por renglon con evidencia, mismo titulo en negrita en PDF y Word,
color de tinta y enlaces (URL y correos). Todo sintetico, sin modelos."""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from legereocr.salidas import tipografia as tp
from legereocr.tipos import Bloque, Documento, Linea, Pagina, Palabra, Transformacion

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


# ----------------------------------------------------------------------------------------------- cursiva

def test_palabra_suelta_con_poca_evidencia_no_es_cursiva():
    d = -0.12                                   # inclinacion de cursiva, pero con poca evidencia (siglas, letras redondas)
    assert tp._cursiva_renglon([None, (d, 2e6), None]) == [False, False, False]
    assert tp._cursiva_renglon([(0.0, 8e7), (d, 2e6), (0.0, 8e7)]) == [False, False, False]


def test_cursiva_real_con_evidencia_va_en_tramos():
    d = -0.13
    medidas = [(0.0, 8e7), (d, 8e7), (d, 8e7), (d, 8e7), (0.0, 8e7)]
    assert tp._cursiva_renglon(medidas) == [False, True, True, True, False]
    # una palabra suelta con MUCHA evidencia si es cursiva (nombre de especie, et al.)
    assert tp._cursiva_renglon([(0.0, 8e7), (d, 2e8), (0.0, 8e7)]) == [False, True, False]


def test_palabra_sin_medida_hereda_solo_si_las_vecinas_coinciden():
    d = -0.13
    assert tp._cursiva_renglon([(d, 8e7), None, (d, 8e7)]) == [True, True, True]
    assert tp._cursiva_renglon([(0.0, 8e7), None, (d, 8e7)])[1] is False


def test_inclinacion_ignora_las_columnas_de_letras_diagonales():
    """AIA: las A llevan diagonales y la I un palo vertical; con el texto, solo se mide la I."""
    img = np.full((120, 300, 3), 255, np.uint8)
    cv2.line(img, (30, 100), (50, 20), (0, 0, 0), 5)        # A: diagonales casi verticales
    cv2.line(img, (150, 20), (150, 100), (0, 0, 0), 5)      # I
    cv2.line(img, (230, 100), (250, 20), (0, 0, 0), 5)
    med = tp.Medidor(img, None, tam_ref=20.0)
    caja = (20, 10, 280, 110)
    sin_texto = med.inclinacion(caja)
    con_texto, den = med.inclinacion_texto(caja, "AIA")
    assert sin_texto is not None and abs(sin_texto) > abs(con_texto)
    assert con_texto is not None and abs(con_texto) < 0.02 and den > 0
    assert med.inclinacion_texto(caja, "AVA") == (None, 0.0)       # solo diagonales: sin evidencia


# ----------------------------------------------------------------------------------------------- titulos

def _linea(texto, caja):
    return Linea(texto=texto, caja=caja, confianza=0.95, palabras=[Palabra(texto=texto, caja=caja, confianza=0.95)])


def test_titulo_en_negrita_es_el_mismo_en_pdf_y_word():
    from legereocr.salidas._comun import renglones_de
    from legereocr.salidas.pdf_transcrito import _negritas_de_pagina

    cuerpo = [_linea("texto de cuerpo numero %d de la pagina" % i, (100, 400 + 60 * i, 900, 440 + 60 * i))
              for i in range(8)]
    titulo = _linea("TOTAL GENERAL", (100, 100, 700, 220))
    pag = Pagina(indice=0, ancho=1000, alto=1000, lineas=[titulo] + cuerpo, transformacion=Transformacion(),
                 diagnostico={"dpi_efectivo": 200.0}, bloques=[Bloque(tipo="titulo", caja=titulo.caja, lineas=[titulo])])
    esc = 72.0 / 200.0
    ids = _negritas_de_pagina(renglones_de(pag.lineas), pag, esc)
    assert ids == {id(titulo)}
    assert tp.cajas_titulo_negrita(pag, esc) == [titulo.caja]
    frag = SimpleNamespace(palabras=[("TOTAL", (100, 100, 300, 220)), ("x", (900, 800, 950, 850))],
                           negrita=[False, False])
    tp.aplicar_titulos([frag], pag, esc)
    assert frag.negrita == [True, False]


def test_titulo_grande_con_estilo_medido_regular_no_sale_en_negrita():
    """Ser más grande no hace negrita: si la imagen midió el título como regular, la regla de tamaño no lo promueve."""
    from legereocr.salidas._comun import renglones_de
    from legereocr.salidas.pdf_transcrito import _negritas_de_pagina

    cuerpo = [_linea("texto de cuerpo numero %d de la pagina" % i, (100, 400 + 60 * i, 900, 440 + 60 * i))
              for i in range(8)]
    titulo = _linea("TOTAL GENERAL", (100, 100, 700, 220))
    pag = Pagina(indice=0, ancho=1000, alto=1000, lineas=[titulo] + cuerpo, transformacion=Transformacion(),
                 diagnostico={"dpi_efectivo": 200.0}, bloques=[Bloque(tipo="titulo", caja=titulo.caja, lineas=[titulo])])
    esc = 72.0 / 200.0
    lineas = renglones_de(pag.lineas)
    estilos = tp.Estilos()          # nada en negrita, pero todo MEDIDO (trazo normal)
    for ln in lineas:
        for p in ln.palabras:
            estilos.puntajes[tp.clave_caja(p.caja)] = 1.0
    assert _negritas_de_pagina(lineas, pag, esc, estilos) == set()
    assert _negritas_de_pagina(lineas, pag, esc) == {id(titulo)}           # sin medida: el respaldo de siempre
    estilos[tp.clave_caja(titulo.palabras[0].caja)] = (True, False)         # medido en negrita: la medida manda
    assert _negritas_de_pagina(lineas, pag, esc, estilos) == set()          # (la negrita medida entra por palabra)
    frag = SimpleNamespace(palabras=[("TOTAL", (100, 100, 300, 220))], negrita=[False], puntaje=[1.0])
    tp.aplicar_titulos([frag], pag, esc)
    assert frag.negrita == [False]


# ----------------------------------------------------------------------------------------------- color

def _frag(palabras, em=30.0, base=80.0):
    return SimpleNamespace(palabras=palabras, em=em, base=base, negrita=[], cursiva=[], color=[])


def _pagina_color():
    img = np.full((800, 900, 3), 255, np.uint8)
    frags = []
    colores = [(0, 0, 0), (0, 0, 0), (0, 0, 220), (0, 0, 0), (120, 120, 120)] + [(0, 0, 0)] * 6
    for fila, color in enumerate(colores):
        y = 60 + 65 * fila
        cv2.putText(img, "WORD", (40, y), cv2.FONT_HERSHEY_DUPLEX, 1.6, color, 4, cv2.LINE_AA)
        frags.append(_frag([("WORD", (30, y - 40, 260, y + 12))], base=float(y)))
    return img, frags


def test_color_solo_para_tinta_distinta_del_negro_de_la_pagina():
    img, frags = _pagina_color()
    tp.colorear(frags, tp.Medidor(img, None, tam_ref=30.0))
    cols = [f.color[0] for f in frags]
    assert cols[0] is None and cols[1] is None and cols[3] is None     # negro: nada que emitir
    r, g, b = cols[2]
    assert r > 150 and g < 90 and b < 90                               # el rojo (BGR 0,0,220) sale rojo
    assert cols[4] is None                                             # el gris esta apagado (falsos en fotos)


def test_papel_con_dominante_de_color_no_da_falsos_colores():
    img, frags = _pagina_color()
    img = (img.astype(np.float32) * np.array([0.78, 0.9, 1.0], np.float32)[None, None, :]).astype(np.uint8)
    tp.colorear(frags, tp.Medidor(img, None, tam_ref=30.0))
    assert frags[0].color[0] is None and frags[1].color[0] is None and frags[3].color[0] is None


def test_sin_imagen_en_color_no_hay_colores():
    gris = np.full((100, 300), 255, np.uint8)
    f = _frag([("HOLA", (10, 10, 100, 60))])
    tp.colorear([f], tp.Medidor(gris, None, tam_ref=20.0))
    assert f.color == [None]


# ----------------------------------------------------------------------------------------------- enlaces

def test_partir_enlaces_solo_patrones_inequivocos():
    texto = "Ver https://ejemplo.org/a?x=1, www.ejemplo.com.co. Escribir a ana.ruiz@ejemplo.co)"
    t = tp.partir_enlaces(texto)
    assert [d for _, d in t if d] == ["https://ejemplo.org/a?x=1", "https://www.ejemplo.com.co",
                                      "mailto:ana.ruiz@ejemplo.co"]
    assert "".join(x for x, _ in t) == texto
    for falso in ("version 1.2.3", "arXiv:2001.00735, 2020.", "a@b", "3.5@2.50", "http://x", "e.g. ver tabla 3.2"):
        assert tp.partir_enlaces(falso) == [(falso, None)]


def test_pdf_transcrito_lleva_anotacion_link(tmp_path):
    import pikepdf

    from legereocr.salidas.pdf_transcrito import pdf_transcrito

    ln = _linea("Sitio www.ejemplo.org hoy", (200, 100, 1100, 160))
    pag = Pagina(indice=0, ancho=1700, alto=2200, lineas=[ln], transformacion=Transformacion(),
                 diagnostico={"dpi_efectivo": 200.0}, bloques=[])
    salida = tmp_path / "t.pdf"
    pdf_transcrito(Documento(paginas=[pag], ruta="sintetico", version_pipeline="t"), salida)
    with pikepdf.open(salida) as pdf:
        anots = list(pdf.pages[0].get("/Annots", []))
        assert len(anots) == 1
        assert str(anots[0].A.URI) == "https://www.ejemplo.org"
        x0, y0, x1, y1 = (float(v) for v in anots[0].Rect)
        assert 200 * 0.36 < x0 < x1 < 1100 * 0.36 and y1 > y0


def test_word_hiperenlaza_url_y_correo(tmp_path):
    docx = pytest.importorskip("docx")
    from legereocr.salidas.word import _enlazar_runs

    d = docx.Document()
    par = d.add_paragraph()
    r = par.add_run("Ver https://ejemplo.org y escribir a ana@ejemplo.co hoy")
    r.italic = True
    _enlazar_runs(par)
    rels = [rel.target_ref for rel in d.part.rels.values() if rel.is_external]
    assert sorted(rels) == ["https://ejemplo.org", "mailto:ana@ejemplo.co"]
    assert len(par._p.findall(".//" + _W + "hyperlink")) == 2
    todo = "".join(t.text for t in par._p.iter(_W + "t"))
    assert todo == "Ver https://ejemplo.org y escribir a ana@ejemplo.co hoy"
    assert all(rr.find(_W + "rPr/" + _W + "i") is not None for rr in par._p.iter(_W + "r"))     # conserva el formato
    ruta = tmp_path / "e.docx"
    d.save(str(ruta))
    assert docx.Document(str(ruta)) is not None


def test_azul_y_rojo_puros_conservan_su_canal_en_word_y_pdf():
    """La imagen llega en BGR: texto azul puro (B=255) sale 0000FF y el rojo puro FF0000, en el Word y en el PDF."""
    import docx

    from legereocr.salidas.pdf_transcrito import _ops_texto
    from legereocr.salidas.word import _color_del_run

    img = np.full((900, 900, 3), 255, np.uint8)
    frags = []
    colores = [(255, 0, 0), (0, 0, 255)] + [(0, 0, 0)] * 9               # BGR: azul puro, rojo puro, negros
    for fila, color in enumerate(colores):
        y = 60 + 70 * fila
        cv2.putText(img, "WORD", (40, y), cv2.FONT_HERSHEY_DUPLEX, 1.6, color, 4, cv2.LINE_AA)
        frags.append(_frag([("WORD", (30, y - 40, 260, y + 12))], base=float(y)))
    tp.colorear(frags, tp.Medidor(img, None, tam_ref=30.0))
    azul, rojo = frags[0].color[0], frags[1].color[0]
    assert azul[2] > 200 and azul[0] < 60 and azul[1] < 60
    assert rojo[0] > 200 and rojo[1] < 60 and rojo[2] < 60
    # Word: el hex del run
    d = docx.Document()
    r1, r2 = d.add_paragraph().add_run("a"), d.add_paragraph().add_run("b")
    _color_del_run(r1, azul)
    _color_del_run(r2, rojo)
    h1, h2 = [int(str(r.font.color.rgb), 16) for r in (r1, r2)]
    assert (h1 >> 16) < 60 and (h1 & 0xFF) > 200                       # 0000FF aprox.
    assert (h2 >> 16) > 200 and (h2 & 0xFF) < 60                       # FF0000 aprox.
    # PDF: operador rg de la palabra (azul: 0 0 1, rojo: 1 0 0)
    ln = _linea("WORD", (30, 20, 260, 72))
    pag = Pagina(indice=0, ancho=900, alto=900, lineas=[ln], transformacion=Transformacion(),
                 diagnostico={"dpi_efectivo": 72.0}, bloques=[])
    for rgb, esperado in ((azul, "rg"), (rojo, "rg")):
        est = tp.Estilos()
        est.colores[tp.clave_caja(ln.palabras[0].caja)] = rgb
        ops = _ops_texto(ln, pag, 1.0, 900.0, estilos=est).decode("latin-1")
        v = [float(x) for x in ops.split(" rg")[0].split()[-3:]]
        assert ops.count(" rg") == 1 and v == pytest.approx([c / 255.0 for c in rgb], abs=0.002)
    assert azul[2] > azul[0] and rojo[0] > rojo[2]

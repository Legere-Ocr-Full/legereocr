"""Figura entera, tercera vuelta (oct-24): tabla de reglas con celdas vacias, membrete y pie de figura."""
from __future__ import annotations

from legereocr.tablas.detector import RegionLayout
from tests.test_figura_entera import (ALTO, ANCHO, _correr, _grafico, _lienzo, _pal, _restaurar)  # noqa: F401


def _lista_de_chequeo(draw, palabras):
    """Formulario: 9 filas por 3 columnas con reglas continuas y casi todas las celdas vacias."""
    x0, y0, x1, y1 = 150, 300, 1050, 750
    cols = [x0, 620, 840, x1]
    for k in range(10):
        y = y0 + k * 50
        draw.line([(x0, y), (x1, y)], fill=(40, 40, 40), width=2)
    for x in cols:
        draw.line([(x, y0), (x, y1)], fill=(40, 40, 40), width=2)
    _pal(draw, palabras, (180, 312), "DOCUMENTOS", tam=26)
    _pal(draw, palabras, (700, 312), "S/A", tam=26)
    _pal(draw, palabras, (900, 312), "N/A", tam=26)
    for r, t in enumerate(("Acta", "Prorrogas", "Adiciones")):
        _pal(draw, palabras, (180, 362 + r * 50), t, tam=26)
    return (140.0, 290.0, 1060.0, 760.0)


def test_rejilla_de_reglas_con_celdas_vacias_es_tabla(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img, draw = _lienzo()
    palabras: list = []
    region = _lista_de_chequeo(draw, palabras)
    figs = _correr(img, palabras, [RegionLayout("image", 0, 0.9, region)])
    assert not any(f.entera for f in figs)
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_REGLAS", "0")                 # apagada: vuelve a salir como imagen
    img, draw = _lienzo()
    palabras = []
    region = _lista_de_chequeo(draw, palabras)
    assert any(f.entera for f in _correr(img, palabras, [RegionLayout("image", 0, 0.9, region)]))


def test_grafico_con_marco_no_es_rejilla_de_reglas(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img, draw = _lienzo()
    palabras: list = []
    region = _grafico(draw, palabras)
    figs = _correr(img, palabras, [RegionLayout("chart", 18, 0.71, tuple(map(float, region)))])
    assert len([f for f in figs if f.entera]) == 1


def _tinta_y_palabras(textos_pie, y_pie=790, centrado=False):
    import numpy as np
    from legereocr.tipos import Palabra
    tinta = np.zeros((700, 900), bool)
    tinta[10:410, 60:760] = True                                   # masa grafica de la region (x0=140, y0=290)
    palabras = []
    x = 140 + (450 - 60 * len(textos_pie)) if centrado else 230
    for k, t in enumerate(textos_pie):
        palabras.append(Palabra(t, (float(x + k * 120), float(y_pie), float(x + k * 120 + 90), float(y_pie + 24)), 0.97))
    return tinta, palabras


def test_pie_con_inicio_de_leyenda_sale_de_la_figura():
    import legereocr.salidas.figuras_doc as fd
    tinta, pal = _tinta_y_palabras(["Figure", "3.", "Resultados", "de", "la", "prueba"])
    assert fd._palabras_de_pie(pal, tinta, 140, 290, (140.0, 290.0, 1040.0, 840.0)) == pal


def test_renglon_corto_centrado_sin_inicio_de_leyenda_no_es_pie():
    """Refutado: con la regla del renglon centrado salia tambien la leyenda de los graficos («Meters AGL Serie»)."""
    import legereocr.salidas.figuras_doc as fd
    tinta, pal = _tinta_y_palabras(["Resultados", "de", "la", "prueba"], y_pie=730, centrado=True)
    assert fd._palabras_de_pie(pal, tinta, 140, 290, (140.0, 290.0, 1040.0, 840.0)) == []


def test_renglon_pegado_a_la_figura_o_de_baja_confianza_no_es_pie():
    import legereocr.salidas.figuras_doc as fd
    tinta, pal = _tinta_y_palabras(["Meters", "AGL", "Serie"], y_pie=702, centrado=True)   # pegado al eje: rotulo
    assert fd._palabras_de_pie(pal, tinta, 140, 290, (140.0, 290.0, 1040.0, 840.0)) == []
    tinta, pal = _tinta_y_palabras(["Figure", "3."])
    pal[1] = type(pal[1])(pal[1].texto, pal[1].caja, 0.4)
    assert fd._palabras_de_pie(pal, tinta, 140, 290, (140.0, 290.0, 1040.0, 840.0)) == []


def test_rotulo_del_eje_no_se_toma_por_pie(monkeypatch):
    """«Meters AGL Serie» bajo el eje (sin «Figure» ni hueco) sigue dentro de la figura."""
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img, draw = _lienzo()
    palabras: list = []
    region = _grafico(draw, palabras)
    reg = [RegionLayout("chart", 18, 0.71, tuple(map(float, region)))]
    con = [(f.caja, len(f.palabras)) for f in _correr(img, palabras, reg) if f.entera]
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_PIES", "0")
    sin = [(f.caja, len(f.palabras)) for f in _correr(img, palabras, reg) if f.entera]
    assert con and con == sin


def test_membrete_texto_junto_al_logo_se_teclea(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_MEMBRETE", "1")
    img, draw = _lienzo()
    palabras: list = []
    draw.ellipse((160, 300, 300, 440), outline=(30, 60, 170), width=8)
    draw.polygon([(190, 420), (230, 330), (270, 420)], fill=(180, 30, 30))
    draw.rectangle((165, 445, 295, 455), fill=(30, 60, 170))
    for k, t in enumerate(("ALCALDIA", "MUNICIPAL", "NIT")):
        _pal(draw, palabras, (400 + k * 200, 340), t, tam=34)
    for k, t in enumerate(("Direccion", "Telefono", "Correo")):
        _pal(draw, palabras, (400 + k * 200, 400), t, tam=26)
    region = (150.0, 290.0, 1100.0, 470.0)
    figs = _correr(img, palabras, [RegionLayout("image", 0, 0.9, region)])
    ent = [f for f in figs if f.entera]
    assert not ent or all(f.caja[2] < 400 for f in ent)                         # el texto no queda dentro del recorte
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_MEMBRETE", "0")
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_BORDE", "0")

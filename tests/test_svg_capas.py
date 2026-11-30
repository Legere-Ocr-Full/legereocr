"""Capas de color dentro de un componente de tinta del calco (``mejora-svgcolor``, H3)."""
import cv2
import numpy as np

from legereocr.salidas import _capas_color, _vectorial


def _figura():
    """Figura de dos colores pegados (azul marino abajo, morado arriba) sobre papel claro."""
    img = np.full((220, 160, 3), 240, np.uint8)
    cv2.rectangle(img, (50, 110), (110, 200), (70, 40, 20), -1)       # BGR azul marino
    cv2.rectangle(img, (50, 40), (110, 112), (120, 40, 100), -1)      # BGR morado
    return cv2.GaussianBlur(img, (0, 0), 0.8)


def _colores(pv):
    return {c for c, _ in pv.grupos}


def test_capa_recupera_el_color_que_la_mediana_pierde():
    img = _figura()
    sin = _vectorial.construir(img, None, modo="calco", capas=False)
    con = _vectorial.construir(img, None, modo="calco", capas=True)
    assert len(con.grupos) > len(sin.grupos)
    morado = [c for c in _colores(con) if _capas_color.delta_e(c, (120, 40, 100)) < 20]
    assert morado, _colores(con)
    azul = [c for c in _colores(con) if _capas_color.delta_e(c, (70, 40, 20)) < 20]
    assert azul


def test_un_solo_color_no_agrega_capas():
    img = np.full((140, 300, 3), 240, np.uint8)
    cv2.rectangle(img, (30, 30), (260, 110), (70, 40, 20), -1)
    sin = _vectorial.construir(img, None, modo="calco", capas=False)
    con = _vectorial.construir(img, None, modo="calco", capas=True)
    assert len(con.grupos) == len(sin.grupos)
    assert len(con.calco.contornos) == len(sin.calco.contornos)


def test_capas_apagado_es_el_de_siempre():
    img = _figura()
    a = _vectorial.construir(img, None, modo="calco", capas=False)
    b = _vectorial.construir(img, None, modo="calco")                   # defecto
    assert (len(b.grupos) > len(a.grupos)) == bool(_vectorial._resolver_capas(None))
    assert a.grupos == _vectorial.construir(img, None, modo="calco", capas=False).grupos


def test_capa_no_cambia_el_borde_exterior():
    img = _figura()
    sin = _vectorial.construir(img, None, modo="calco", capas=False)
    con = _vectorial.construir(img, None, modo="calco", capas=True)
    n = len(sin.calco.contornos)
    assert all(np.array_equal(x, y) for x, y in zip(sin.calco.contornos, con.calco.contornos[:n]))

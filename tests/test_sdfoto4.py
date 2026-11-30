"""Cuarta vuelta de fotos: papel pegado al borde (ampliar antes de UVDoc), solo-color y guarda por renglón."""
import numpy as np

from legereocr import api
from legereocr.pre import foto
from legereocr.salidas import pdf_transcrito as _pt  # noqa: F401  (el módulo, no la función)


class _Ln:
    def __init__(self, texto, conf, caja):
        self.texto, self.confianza, self.caja = texto, conf, caja


class _In:
    def __init__(self, lineas):
        self.todas = lineas


def _foto_papel_arriba(lado=200):
    img = np.full((lado, lado, 3), 20, np.uint8)                   # tela oscura
    img[0:150, 40:160] = (230, 230, 230)                           # papel que llega al borde superior
    return img


def test_lados_con_papel_detecta_el_borde_superior():
    img = _foto_papel_arriba()
    mascara = np.zeros(img.shape[:2], np.uint8)
    mascara[10:140, 50:150] = 1
    assert foto._lados_con_papel(img, mascara) == ["arriba"]


def test_lados_con_papel_vacio_si_el_papel_no_toca():
    img = np.full((200, 200, 3), 20, np.uint8)
    img[40:160, 40:160] = 230
    mascara = np.zeros((200, 200), np.uint8)
    mascara[50:150, 50:150] = 1
    assert foto._lados_con_papel(img, mascara) == []


def test_ampliar_borde_papel_solo_por_los_lados_marcados():
    img = _foto_papel_arriba()
    out = foto._ampliar_borde_papel(img, {"foto_borde_papel": ["arriba"]})
    p = int(round(foto.PAD_BORDE_PAPEL * 200))
    assert out.shape == (200 + p, 200, 3)
    assert (out[0, 60] == img[0, 60]).all()                        # replica el borde: el papel sigue
    assert foto._ampliar_borde_papel(img, {}) is img


def test_solo_por_color_tela_roja_oscura():
    img = np.empty((200, 200, 3), np.uint8)
    img[:] = (10, 10, 40)
    img[50:150, 50:150] = 200
    assert foto._solo_por_color(img)
    gris = np.empty((200, 200, 3), np.uint8)
    gris[:] = 20
    gris[50:150, 50:150] = 200
    assert not foto._solo_por_color(gris)                          # marco de escáner sin color: no


def test_doble_lectura_por_modo(monkeypatch):
    monkeypatch.delenv("LEGERE_FOTO_DOBLE", raising=False)
    assert api._foto_doble_activa({"foto_solo_color": True}) == (api.FOTO_DOBLE_DEFECTO != "0")
    monkeypatch.setenv("LEGERE_FOTO_DOBLE", "color")
    assert api._foto_doble_activa({"foto_solo_color": True})
    assert not api._foto_doble_activa({"foto_solo_color": False})
    monkeypatch.setenv("LEGERE_FOTO_DOBLE", "1")
    assert api._foto_doble_activa({})
    monkeypatch.setenv("LEGERE_FOTO_DOBLE", "0")
    assert not api._foto_doble_activa({"foto_solo_color": True})


def test_guarda_marca_el_renglon_que_discrepa_de_una_lectura_dudosa():
    cor = _In([_Ln("BA HMNT VUALR FETLUALXT", 0.64, (0, 0, 400, 50)), _Ln("Total 5.94", 0.99, (0, 100, 400, 150))])
    alt = _In([_Ln("WE WANT YOUR FEEDBACK", 0.87, (0, 0, 400, 50)), _Ln("Total 5.94", 0.99, (0, 100, 400, 150))])
    assert api._lineas_dudosas_foto(cor, alt, "1") == [[0.0, 0.0, 400.0, 50.0]]


def test_guarda_deja_pasar_lo_que_coincide_o_la_otra_lectura_no_duda():
    cor = _In([_Ln("WE WANT YOUR FEEDBACK", 0.80, (0, 0, 400, 50)), _Ln("Total 5.94", 0.99, (0, 100, 400, 150))])
    alt = _In([_Ln("WE WANT YOUR FEEDBACKT", 0.87, (0, 0, 400, 50)), _Ln("Total 5.94", 0.99, (0, 100, 400, 150))])
    assert api._lineas_dudosas_foto(cor, alt, "1") == []          # coinciden
    alt2 = _In([_Ln("XXXX", 0.99, (0, 0, 400, 50)), _Ln("Total 5.94", 0.99, (0, 100, 400, 150))])
    cor2 = _In([_Ln("BA HMNT VUALR", 0.64, (0, 0, 400, 50)), _Ln("Total 5.94", 0.99, (0, 100, 400, 150))])
    assert api._lineas_dudosas_foto(cor2, alt2, "1") == []        # la lectura sin foto estaba segura: no se marca


def test_transcrito_reconoce_la_caja_marcada():
    from legereocr.salidas.pdf_transcrito import _guarda_foto
    ln = _Ln("x", 0.6, (10.0, 20.0, 300.0, 60.0))
    assert _guarda_foto(ln, [[10.4, 19.8, 300.0, 60.0]])
    assert not _guarda_foto(ln, [[100.0, 20.0, 300.0, 60.0]])
    assert not _guarda_foto(ln, [])

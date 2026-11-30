"""Word 23-oct-2026: renglones tabulados no desbordan el margen y un «+» no se vuelve casilla."""
from __future__ import annotations

from types import SimpleNamespace

from legereocr.salidas.maqueta import (_ancho_frag_pt, _Frag, _normalizar_casillas,
                                       _palabra_no_es_casilla, _proteger_tabulado)

ESC = 0.36


def _frag(texto, x0, x1, tam=14.0):
    pals = [(w, (x0, 0.0, x1, 20.0)) for w in texto.split()]
    return _Frag(palabras=pals, x0=x0, x1=x1, base=20.0, em=tam / ESC / 1.0, tam=tam)


def test_ultimo_trozo_que_roza_el_margen_se_comprime():
    f1 = _frag("All of these treatment plants receive domestic sewage", 206, 1167)
    f2 = _frag("explained due to the multi-step process such as spiking,", 1265, 2226)
    ext = (205.0, 2227.0)
    assert _ancho_frag_pt(f2) > 0.985 * (ext[1] - f2.x0) * ESC           # sin protección Word lo parte
    _proteger_tabulado([f1, f2], ext, ESC)
    assert _ancho_frag_pt(f2) <= 0.985 * (ext[1] - f2.x0) * ESC
    assert f2.escala >= 0.8


def test_trozo_que_cabe_no_se_toca():
    f1 = _frag("Nombre", 100, 400)
    f2 = _frag("valor", 900, 1100)
    esc0 = (f1.escala, f2.escala, f1.tam, f2.tam)
    _proteger_tabulado([f1, f2], (0.0, 2000.0), ESC)
    assert (f1.escala, f2.escala, f1.tam, f2.tam) == esc0


def test_trozo_que_pasa_el_siguiente_tabulador_se_comprime():
    f1 = _frag("una etiqueta bastante larga de formulario", 100, 600)
    f2 = _frag("valor", 640, 800)
    _proteger_tabulado([f1, f2], (0.0, 2000.0), ESC)
    assert _ancho_frag_pt(f1) <= 0.985 * ((640 - 100) * ESC - 1.0)


def test_palabras_que_no_son_casilla():
    for t in ("+", "\u00b1", "\u2022", "12", "silica", "ab"):
        assert _palabra_no_es_casilla(t), t
    for t in ("", " ", "O", "o", "0", "X", "x", "V", "[]"):
        assert not _palabra_no_es_casilla(t), t


def test_casilla_sobre_un_mas_se_descarta_y_la_real_se_queda():
    mas = SimpleNamespace(caja=(741.0, 383.0, 762.0, 404.0), forma="redonda", estado="marcada", marca="relleno")
    real = SimpleNamespace(caja=(100.0, 100.0, 120.0, 120.0), forma="cuadrada", estado="marcada", marca="visto")
    linea = SimpleNamespace(palabras=[SimpleNamespace(texto="+", caja=(735.0, 378.0, 768.0, 410.0)),
                                      SimpleNamespace(texto="X", caja=(98.0, 98.0, 122.0, 122.0))])
    pagina = SimpleNamespace(lineas=[linea])
    out = _normalizar_casillas([mas, real], [], pagina)
    assert [c[0] for c in out] == [real.caja]


# ---------------------------------------------------------------- figuras: lo que no es figura

import numpy as np  # noqa: E402
import pytest  # noqa: E402

cv2 = pytest.importorskip("cv2")

from legereocr.salidas import figuras_doc as F  # noqa: E402
from legereocr.tipos import Palabra  # noqa: E402


def _fig(caja, transparente=False):
    return F.FiguraDoc(caja=tuple(float(v) for v in caja), png=b"", clase="logo", transparente=transparente)


def test_casco_papel_foto_sobre_mesa_y_escaneo():
    foto = np.full((400, 300, 3), (60, 110, 160), np.uint8)             # mesa parda
    foto[20:300, 40:260] = (235, 235, 238)                              # papel claro, acaba en y=300
    casco = F._casco_papel(foto)
    assert casco is not None and 0.4 < float(casco[0].mean()) < 0.8
    assert F._casco_papel(np.full((400, 300, 3), 240, np.uint8)) is None  # escaneo: todo papel


def test_figura_fuera_del_papel_se_descarta():
    foto = np.full((400, 300, 3), (60, 110, 160), np.uint8)
    foto[20:300, 40:260] = (235, 235, 238)
    papel = F._casco_papel(foto)
    norm = np.full((400, 300), 255, np.uint8)
    dentro, fuera = _fig((60, 100, 160, 200)), _fig((100, 320, 200, 398))
    assert F._quitar_no_figuras([dentro, fuera], [], norm, papel) == [dentro]


def test_figura_cuya_tinta_es_texto_se_descarta_y_la_real_queda():
    norm = np.full((300, 400), 255, np.uint8)
    norm[40:60, 20:180] = 20                                            # una línea de texto
    norm[150:220, 220:320] = 30                                         # un logo con tinta propia
    palabras = [Palabra("referencias", (20.0, 40.0, 180.0, 60.0), 0.97)]
    texto, logo = _fig((10, 30, 190, 70)), _fig((210, 140, 330, 230))
    assert F._quitar_no_figuras([texto, logo], palabras, norm, None) == [logo]


def test_parche_gris_sin_tinta_sobre_texto_se_descarta():
    norm = np.full((300, 400), 200, np.uint8)                           # gris claro: sombra, sin tinta oscura
    palabras = [Palabra("celda", (10.0, 10.0, 90.0, 40.0), 0.9)]
    assert F._quitar_no_figuras([_fig((0, 0, 100, 60))], palabras, norm, None) == []
    sin_texto = _fig((200, 100, 300, 160))
    assert F._quitar_no_figuras([sin_texto], palabras, norm, None) == [sin_texto]


def test_tinta_parcial_de_letra_borrosa_no_encoge_la_letra():
    """Un importe borroso: la binarización atrapa un pedazo de trazo; la letra se mide con la caja del OCR
    (antes salía em ~4 px y el filtro de manchas borraba «50,000», leído con 0.995, del Word del ticket)."""
    from legereocr.salidas import maqueta as M
    b = np.zeros((120, 400), np.uint8)
    b[60:66, 200:215] = 255                                             # solo un pedazo de trazo
    f = M._medir_fragmento([("50,000", (100.0, 40.0, 300.0, 80.0))], b, 1.0)
    assert f.em > 15

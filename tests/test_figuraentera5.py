"""Figura entera, quinta vuelta (oct-25): guarda de cruce parcial con renglones firmes."""
from __future__ import annotations

import pytest

from legereocr.salidas.figuras_doc import _nucleo, _recortar_cruces, _renglones_firmes
from legereocr.tablas.detector import RegionLayout
from legereocr.tipos import Palabra
from tests.test_figura_entera import _correr, _grafico, _lienzo, _pal, _restaurar  # noqa: F401


def _escena():
    """Gráfico (region 140..960 x 290..760) y, debajo, un renglón de texto que arranca fuera de la región y entra a medias."""
    img, draw = _lienzo()
    palabras: list = []
    region = _grafico(draw, palabras)
    # el renglón corre de x=60 a x=1100 a la altura y=690..716: dentro de la región por el medio
    x = 60
    for t in ("Zorel", "plavinta", "ku", "brendo", "ti", "mostrela", "talindo", "en", "la", "frunda"):
        b = _pal(draw, palabras, (x, 690), t, tam=26)
        x = b[2] + 14
    return img, palabras, region


@pytest.fixture(autouse=True)
def _renglones_del_ocr(monkeypatch):
    """Las palabras de un mismo renglon visual (mismo y) forman UNA linea del OCR, como en el detector real."""
    import tests.test_figura_entera as tfe
    from types import SimpleNamespace
    from legereocr.tipos import Linea

    def pagina(palabras):
        filas: dict = {}
        for p in palabras:
            filas.setdefault(round(p.caja[1] / 8), []).append(p)
        lineas = [Linea(texto=" ".join(q.texto for q in ps), caja=(min(q.caja[0] for q in ps), min(q.caja[1] for q in ps),
                                                                     max(q.caja[2] for q in ps), max(q.caja[3] for q in ps)),
                        confianza=min(q.confianza for q in ps), palabras=ps) for ps in filas.values()]
        return SimpleNamespace(lineas=lineas, ancho=tfe.ANCHO, alto=tfe.ALTO, indice=0)
    monkeypatch.setattr(tfe, "_pagina", pagina)


def _hay_entera(figs):
    return [f for f in figs if f.entera]


def test_sin_guarda_la_figura_corta_el_renglon(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_CRUCE", "0")
    img, palabras, region = _escena()
    figs = _correr(img, palabras, [RegionLayout("chart", 18, 0.71, tuple(map(float, region)))])
    for f in _hay_entera(figs):
        dentro = [p for p in palabras if f.caja[0] <= (p.caja[0] + p.caja[2]) / 2 <= f.caja[2]
                  and f.caja[1] <= (p.caja[1] + p.caja[3]) / 2 <= f.caja[3]]
        assert any(p.texto == "plavinta" for p in dentro)       # el renglón queda partido: unas dentro y otras fuera


def test_recortar_deja_el_renglon_entero_fuera(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_CRUCE", "recortar")
    img, palabras, region = _escena()
    figs = _correr(img, palabras, [RegionLayout("chart", 18, 0.71, tuple(map(float, region)))])
    ent = _hay_entera(figs)
    renglon = [p for p in palabras if p.caja[1] > 685 and p.caja[3] < 725 and len(p.texto) > 3]
    for f in ent:
        for p in renglon:
            cx, cy = (p.caja[0] + p.caja[2]) / 2, (p.caja[1] + p.caja[3]) / 2
            assert not (f.caja[0] <= cx <= f.caja[2] and f.caja[1] <= cy <= f.caja[3])
    assert not any(f.palabras and any(p in renglon for p in f.palabras) for f in figs)


def test_abandonar_suelta_la_figura(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_CRUCE", "abandonar")
    img, palabras, region = _escena()
    figs = _correr(img, palabras, [RegionLayout("chart", 18, 0.71, tuple(map(float, region)))])
    assert not _hay_entera(figs)


def test_sin_cruce_la_figura_sale_igual(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img, draw = _lienzo()
    palabras: list = []
    region = _grafico(draw, palabras)
    reg = [RegionLayout("chart", 18, 0.71, tuple(map(float, region)))]
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_CRUCE", "0")
    a = [tuple(f.caja) for f in _correr(img, palabras, reg) if f.entera]
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_CRUCE", "recortar")
    b = [tuple(f.caja) for f in _correr(img, palabras, reg) if f.entera]
    assert a and len(a) == len(b)
    # los rotulos del eje derecho asoman 6 px por el borde de la region: la guarda incluye la palabra entera, no la corta
    assert abs(b[0][0] - a[0][0]) <= 3 and b[0][2] - a[0][2] <= 10 and b[0][2] >= a[0][2]


def test_recortar_cruces_abandona_si_pierde_demasiada_area():
    import numpy as np
    tinta = np.ones((400, 400), bool)
    caja = (0.0, 0.0, 400.0, 400.0)
    p = Palabra("constancia", (10.0, 150.0, 190.0, 180.0), 0.97)          # corta la caja por el medio de la izquierda
    nucleos = _renglones_firmes([p])
    assert nucleos and _nucleo(p.caja) in [n for n, _ in nucleos]
    n = _recortar_cruces(caja, nucleos, tinta, 0, 0)
    assert n is not None and n[1] >= 0 and n[3] <= 400
    gruesa = Palabra("constancia", (-300.0, 100.0, 300.0, 300.0), 0.97)   # bloque que ocupa media caja: ningún corte es barato
    assert _recortar_cruces(caja, _renglones_firmes([gruesa]), tinta, 0, 0) is None


def test_palabra_dudosa_o_corta_no_cuenta_como_renglon_firme():
    assert not _renglones_firmes([Palabra("ab", (0.0, 0.0, 40.0, 20.0), 0.99), Palabra("hola", (0.0, 0.0, 60.0, 20.0), 0.5)])


def test_renglon_vertical_partido_en_tiras_cuenta_como_cruce():
    from legereocr.salidas.figuras_doc import _cruces
    tiras = [Palabra(t, (float(232 + 4 * k), 414.0, float(235 + 4 * k), 524.0), 0.97) for k, t in enumerate(("TWO", "WAY", "TIME", "(SEC)"))]
    from legereocr.tipos import Linea
    linea = Linea(texto="TWO WAY TIME (SEC)", caja=(232.0, 414.0, 251.0, 524.0), confianza=0.97, palabras=tiras)
    nucleos = _renglones_firmes(tiras, [linea])
    assert _cruces((235.0, 300.0, 900.0, 900.0), nucleos)             # la primera tira queda fuera, las otras dentro
    assert not _cruces((200.0, 300.0, 900.0, 900.0), nucleos)


def test_renglon_del_ocr_con_hueco_ancho_cuenta_como_uno():
    from legereocr.salidas.figuras_doc import _cruces
    from legereocr.tipos import Linea
    ps = [Palabra("area", (194.0, 450.0, 256.0, 484.0), 0.97), Palabra("the", (319.0, 450.0, 364.0, 484.0), 0.97),
          Palabra("frame", (375.0, 450.0, 534.0, 484.0), 0.97)]
    linea = Linea(texto="area the frame", caja=(194.0, 450.0, 534.0, 484.0), confianza=0.97, palabras=ps)
    assert _cruces((322.0, 300.0, 900.0, 900.0), _renglones_firmes(ps, [linea]))        # 'area' fuera, el resto dentro
    resto = Linea(texto="the frame", caja=(319.0, 450.0, 534.0, 484.0), confianza=0.97, palabras=ps[1:])
    assert not _cruces((322.0, 300.0, 900.0, 900.0), _renglones_firmes(ps[1:], [resto]))


def test_firma_de_color_tragada_suelta_la_figura_entera(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from legereocr.salidas.figuras_doc import _Cand, _guardar_cruces
    imagen = np.full((600, 600, 3), 255, np.uint8)
    e = _Cand((100.0, 100.0, 500.0, 500.0), "entera", "image", 0.9, (100.0, 100.0, 500.0, 500.0), None)
    firma = SimpleNamespace(clase="firma", caja=(200.0, 200.0, 300.0, 260.0))
    otra = SimpleNamespace(clase="logo", caja=(200.0, 200.0, 300.0, 260.0))
    monkeypatch.delenv("LEGERE_FIGURA_ENTERA_FIRMAS", raising=False)
    assert _guardar_cruces([e], [], imagen, [], [], [firma]) == []                  # defecto: 'siempre'
    assert _guardar_cruces([e], [], imagen, [], [], [otra]) == [e]
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_FIRMAS", "cruce")
    assert _guardar_cruces([e], [], imagen, [], [], [firma]) == [e]                 # sin cruce de renglon, se queda
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_FIRMAS", "0")
    assert _guardar_cruces([e], [], imagen, [], [], [firma]) == [e]


def test_firma_fuerte_ignora_la_forma_de_la_tinta(monkeypatch):
    import numpy as np
    from legereocr.salidas.figuras_doc import _Cand, _guardar_cruces
    imagen = np.full((600, 600, 3), 255, np.uint8)
    e = _Cand((100.0, 100.0, 500.0, 500.0), "entera", "image", 0.9, (100.0, 100.0, 500.0, 500.0), None)
    traza = _Cand((200.0, 200.0, 300.0, 260.0), "traza")
    circulo = _Cand((200.0, 200.0, 260.0, 260.0), "tinta")
    imagen[205:255, 205:255] = 120                       # relleno oscuro y circular: _clase lo llamaria sello
    monkeypatch.delenv("LEGERE_FIGURA_ENTERA_FIRMAS", raising=False)
    assert _guardar_cruces([e], [traza], imagen, [], [], []) == []                  # prueba firme: trazo suelto
    assert _guardar_cruces([e], [circulo], imagen, [], [], []) == [e]               # solo la forma: no basta


def test_recortar_elige_el_corte_vertical_si_conserva_mas_tinta():
    import numpy as np
    tinta = np.ones((400, 400), bool)
    caja = (0.0, 0.0, 400.0, 400.0)
    # leyenda alta a la izquierda (x 0-100, 3/4 del alto): el corte vertical deja la figura entera a su derecha
    p = Palabra("leyenda", (-60.0, 0.0, 100.0, 300.0), 0.97)
    n = _recortar_cruces(caja, _renglones_firmes([p]), tinta, 0, 0)
    assert n is not None and n[0] >= 80 and n[1] == 0 and n[3] == 400

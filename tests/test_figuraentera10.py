"""Figura entera, decima vuelta: la regla de borde no se inventa junto a la entera, ningun renglon queda cortado por su borde
y la entera va anclada (no empuja el texto ni alarga la pagina)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

import legereocr.salidas.figuras_doc as fd
from legereocr.salidas import maqueta as Q
from legereocr.salidas.maqueta import Banda, Columna, FiguraM, Parrafo
from legereocr.tipos import Palabra


def _fig(entera=True):
    return SimpleNamespace(entera=entera, png=b"", alt="", caja=(0, 0, 1, 1))


def test_regla_junto_a_la_entera_no_se_emite():
    caja = (100.0, 2580.0, 1500.0, 3200.0)
    assert Q._regla_en_entera(1000.0, 2000.0, 2583.0, 2586.0, caja, 20.0)            # el borde de la foto, dentro
    assert Q._regla_en_entera(1000.0, 2000.0, 2570.0, 2573.0, caja, 20.0)            # a menos de 1 em por arriba
    assert not Q._regla_en_entera(1000.0, 2000.0, 2500.0, 2503.0, caja, 20.0)        # lejos: es un separador de verdad
    assert not Q._regla_en_entera(1000.0, 2000.0, 2583.0, 2586.0, (3000.0, 2580.0, 3500.0, 3200.0), 20.0)   # otro lado


def test_sin_cortes_crece_para_contener_la_ultima_letra():
    palabra = (1647.0, 2881.0, 1810.0, 2941.0)                    # la caja de la figura acaba a 1804: corta la A final
    caja = fd._sin_cortes((251.0, 2154.0, 1804.0, 3059.0), [palabra], 2477, 3200)
    assert caja is not None and caja[2] >= 1810.0 and caja[0] == 251.0


def test_sin_cortes_deja_fuera_lo_que_asoma_poco():
    palabra = (1000.0, 100.0, 1500.0, 160.0)                       # asoma 10 px por la derecha de una caja que acaba en 1010
    caja = fd._sin_cortes((0.0, 0.0, 1010.0, 400.0), [palabra], 2000, 2000)
    assert caja is not None
    assert not (fd._CORTE_MIN < fd._frac_en(fd._nucleo_estricto(palabra), caja) < fd._CORTE_MAX)


def test_sin_cortes_abandona_si_no_cabe_sin_perder_mucho():
    palabra = (100.0, 100.0, 700.0, 160.0)                         # dentro en 1/3: no crece y excluirla quita mas del 35 % del area
    assert fd._sin_cortes((0.0, 0.0, 300.0, 400.0), [palabra], 2000, 2000) is None


def test_sin_cortes_deja_igual_lo_que_no_cruza():
    cajas = [(20.0, 20.0, 80.0, 40.0), (500.0, 20.0, 560.0, 40.0)]
    assert fd._sin_cortes((0.0, 0.0, 200.0, 200.0), cajas, 1000, 1000) == (0.0, 0.0, 200.0, 200.0)


def test_guardar_cruces_barre_el_renglon_cortado(monkeypatch):
    monkeypatch.delenv("LEGERE_FIGURA_ENTERA_CORTES", raising=False)
    imagen = np.full((300, 600, 3), 255, np.uint8)
    p = Palabra("SUAZA", (350.0, 100.0, 420.0, 130.0), 0.99)
    e = fd._Cand((10.0, 10.0, 415.0, 250.0), "entera")
    sal = fd._guardar_cruces([e], [], imagen, [p], [])
    assert len(sal) == 1 and sal[0].caja[2] >= 420.0
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_CORTES", "0")
    e2 = fd._Cand((10.0, 10.0, 415.0, 250.0), "entera")
    assert fd._guardar_cruces([e2], [], imagen, [p], [])[0].caja[2] == 415.0


def test_anclar_enteras_saca_la_figura_del_flujo_y_de_las_bandas():
    a = FiguraM(figura=_fig(), ancho=100, alto=80, x=10, y0=50)
    b = FiguraM(figura=_fig(), ancho=100, alto=80, x=10, y0=300)
    texto = Parrafo(renglones=[], y0=300, alto=12)
    banda = Banda(columnas=[Columna(ancho=300, elementos=[texto]), Columna(ancho=100, elementos=[b])], y0=300, alto=80)
    elementos, flot = Q._anclar_enteras([a, banda])
    assert flot == [a, b] and all(f.flotante for f in flot)
    assert elementos == [texto]                                  # la banda con una sola columna de parrafos se despliega
    assert texto.sangria_der == 100.0                            # vuelta 13: conserva el ancho de la banda (la columna de la figura): mismos renglones que con =0 y nada encima de la figura


def test_anclar_enteras_se_apaga(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_ANCLA", "0")
    assert not Q._entera_ancla_activa()
    monkeypatch.delenv("LEGERE_FIGURA_ENTERA_ANCLA")
    assert Q._entera_ancla_activa()

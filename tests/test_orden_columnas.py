"""Preselector por calle vertical (columnas que la agrupación de centros no ve) y orden de doble página (lomo)."""
import pytest

from legereocr.post import orden, orden_red
from legereocr.tipos import Linea

ALTO_L = 20.0


@pytest.fixture(autouse=True)
def _senales_encendidas(monkeypatch):
    """Las pruebas miden las señales mismas: no dependen de qué defecto se haya decidido."""
    monkeypatch.setenv(orden_red.VAR_CANAL, "1")
    monkeypatch.setenv(orden.VAR_LOMO, "1")


def _l(texto, x0, y0, x1, y1=None):
    return Linea(texto, (float(x0), float(y0), float(x1), float(y1 if y1 is not None else y0 + ALTO_L)), 0.9, [])


def _columna(prefijo, x0, anchos, y0=100, paso=30):
    return [_l(f"{prefijo}{i}", x0, y0 + i * paso, x0 + a) for i, a in enumerate(anchos)]


ANCHOS_IRREGULARES = [300, 180, 290, 240, 310, 150, 280]   # 7 renglones: la agrupación por centros pide 8


def test_calle_vertical_ve_columnas_de_renglones_irregulares():
    lineas = _columna("a", 100, ANCHOS_IRREGULARES) + _columna("b", 520, ANCHOS_IRREGULARES[::-1])
    assert orden_red.canal_vertical(lineas)
    assert orden_red.merece_red(lineas)


def test_calle_vertical_no_se_dispara_con_una_columna_ni_con_texto_que_cruza():
    una = _columna("a", 100, [300] * 20)
    assert not orden_red.canal_vertical(una)
    cruzan = _columna("a", 100, [300] * 10) + _columna("b", 520, [300] * 10)
    cruzan += [_l(f"c{i}", 100, 420 + i * 30, 720) for i in range(8)]   # renglones que cruzan la calle
    assert not orden_red.canal_vertical(cruzan)


def test_calle_vertical_ignora_rotulos_angostos():
    rotulos = [_l(f"r{i}", 100, 100 + i * 30, 140) for i in range(10)] + \
              [_l(f"v{i}", 400, 100 + i * 30, 440) for i in range(10)]
    assert not orden_red.canal_vertical(rotulos)


def test_interruptor_del_canal(monkeypatch):
    lineas = _columna("a", 100, ANCHOS_IRREGULARES) + _columna("b", 520, ANCHOS_IRREGULARES[::-1])
    assert orden_red.columnas_por_geometria(lineas) < 2    # la agrupación por centros no lo ve
    monkeypatch.setenv(orden_red.VAR_CANAL, "0")
    assert not orden_red.merece_red(lineas)
    monkeypatch.setenv(orden_red.VAR_CANAL, "1")
    assert orden_red.merece_red(lineas)


def _doble_pagina():
    """Dos páginas con encabezado y 10 renglones cada una, lomo en x=1000 (página de 2000 x 1400)."""
    izq = [_l("IZQ-enc", 100, 80, 700)] + [_l(f"IZQ{i}", 100, 140 + i * 65, 700) for i in range(10)]
    der = [_l("DER-enc", 1300, 80, 1900)] + [_l(f"DER{i}", 1300, 140 + i * 65, 1900) for i in range(10)]
    return izq + der


def _textos(lineas):
    return [l.texto for l in lineas]


def test_doble_pagina_lee_la_izquierda_entera_antes_que_la_derecha():
    ordenadas = orden.ordenar(_doble_pagina(), 2000, 1400)
    t = _textos(ordenadas)
    assert t[:11] == ["IZQ-enc"] + [f"IZQ{i}" for i in range(10)] and t[11] == "DER-enc"
    assert [l.orden for l in ordenadas] == list(range(22))
    assert orden.buscar_lomo(_doble_pagina(), 2000, 1400) == pytest.approx(1000, abs=60)


def test_doble_pagina_con_interruptor_apagado(monkeypatch):
    monkeypatch.setenv(orden.VAR_LOMO, "0")
    assert orden.buscar_lomo(_doble_pagina(), 2000, 1400) is None


def test_lomo_no_aplica_a_pagina_vertical_ni_a_rejilla_de_diapositivas_ni_con_titulo_que_cruza():
    assert orden.buscar_lomo(_doble_pagina(), 1400, 2000) is None            # vertical
    rejilla = ([_l(f"A{i}", 100, 100 + i * 30, 700) for i in range(10)] +
               [_l(f"B{i}", 1300, 100 + i * 30, 1900) for i in range(10)] +
               [_l(f"C{i}", 100, 800 + i * 30, 700) for i in range(10)] +
               [_l(f"D{i}", 1300, 800 + i * 30, 1900) for i in range(10)])
    assert orden.buscar_lomo(rejilla, 2000, 1200) is None                   # banda horizontal vacía
    titulo = [_l("TITULO", 500, 40, 1500)] + _doble_pagina()[1:11] + _doble_pagina()[12:]
    assert orden.buscar_lomo(titulo, 2000, 1400) is None                    # un renglón cruza el lomo


def test_rejilla_de_diapositivas_se_lee_por_filas():
    rejilla = ([_l(f"A{i}", 100, 100 + i * 30, 700) for i in range(10)] +
               [_l(f"B{i}", 1300, 100 + i * 30, 1900) for i in range(10)] +
               [_l(f"C{i}", 100, 800 + i * 30, 700) for i in range(10)] +
               [_l(f"D{i}", 1300, 800 + i * 30, 1900) for i in range(10)])
    t = _textos(orden.ordenar(rejilla, 2000, 1200))
    assert t.index("B0") < t.index("C0")   # fila de arriba entera antes que la de abajo (no izquierda entera)


def test_orden_por_regiones_respeta_el_lomo():
    regiones = [orden_red.Region("text", 0.9, (1280, 60, 1920, 800), 0.0),    # la red lee la derecha primero
                orden_red.Region("text", 0.9, (80, 60, 720, 800), 1.0)]
    ordenadas = orden_red.ordenar_por_regiones(_doble_pagina(), regiones, 2000, 1400)
    assert _textos(ordenadas)[0].startswith("IZQ")


def test_por_defecto_ambas_senales_estan_apagadas(monkeypatch):
    """Opt-in hasta que la prueba fresca las avale: sin variable, el comportamiento es el de siempre."""
    monkeypatch.delenv(orden_red.VAR_CANAL, raising=False)
    monkeypatch.delenv(orden.VAR_LOMO, raising=False)
    lineas = _columna("a", 100, ANCHOS_IRREGULARES) + _columna("b", 520, ANCHOS_IRREGULARES[::-1])
    assert not orden_red.merece_red(lineas)
    assert orden.buscar_lomo(_doble_pagina(), 2000, 1400) is None

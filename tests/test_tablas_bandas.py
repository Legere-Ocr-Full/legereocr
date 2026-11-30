"""Tablas altas por bandas (``legereocr.tablas.bandas``): renglones, compuerta, aceptación por densidad y apilado."""
import pytest

from legereocr.tablas import bandas
from legereocr.tablas.estructura import CeldaEstructura, RejillaTabla


def _cajas(n, paso=20, alto=10):
    return [(0, i * paso, 50, i * paso + alto) for i in range(n)]


def _rejilla(filas, columnas):
    celdas = [CeldaEstructura(f, c, caja=(c * 10, f * 10, c * 10 + 9, f * 10 + 9)) for f in range(filas) for c in range(columnas)]
    return RejillaTabla(filas, columnas, celdas, 0.9)


@pytest.fixture(autouse=True)
def _entorno(monkeypatch):
    for v in ("LEGERE_TABLAS_BANDAS", "LEGERE_TABLAS_BANDAS_MIN", "LEGERE_TABLAS_BANDAS_RAZON", "LEGERE_TABLAS_BANDAS_DENSIDAD"):
        monkeypatch.delenv(v, raising=False)


def test_renglones_agrupa_palabras_del_mismo_renglon():
    cajas = _cajas(5) + [(60, 1, 90, 9)]            # una palabra más en el primer renglón
    assert len(bandas.renglones(cajas)) == 5


def test_pocas_filas_no_se_parten():
    assert bandas.cortes(_cajas(10), 400, filas_leidas=2) == []


def test_tabla_alta_colapsada_se_parte_en_bandas_de_14():
    cortes = bandas.cortes(_cajas(40), 800, filas_leidas=8)
    assert len(cortes) == 2 and cortes == sorted(cortes)
    assert all(0 < y < 800 for y in cortes)


def test_compuerta_no_parte_si_slanet_leyo_todas_las_filas():
    assert bandas.cortes(_cajas(40), 800, filas_leidas=40) == []


def test_apagado_por_entorno(monkeypatch):
    monkeypatch.setenv("LEGERE_TABLAS_BANDAS", "0")
    assert bandas.cortes(_cajas(40), 800, filas_leidas=8) == []


def test_compuerta_parte_si_faltan_filas_por_leer():
    assert bandas.cortes(_cajas(40), 800, filas_leidas=30)


def test_apilar_desplaza_filas_y_cajas():
    a, b = _rejilla(3, 2), _rejilla(2, 2)
    r = bandas.apilar([a, b], [0, 100])
    assert r.n_filas == 5 and len(r.celdas) == 10
    ultima = r.celdas[-1]
    assert ultima.fila == 4 and ultima.caja[1] >= 100


def test_densidad_rechaza_bandas_que_pierden_columnas(monkeypatch):
    monkeypatch.setenv("LEGERE_TABLAS_BANDAS_GANANCIA", "0")
    monkeypatch.setenv("LEGERE_TABLAS_BANDAS_DENSIDAD", "0.9")
    entera = _rejilla(10, 11)
    assert not bandas.acepta(entera, _rejilla(10, 9))
    assert bandas.acepta(entera, _rejilla(12, 11))


def test_rechaza_bandas_que_inventan_filas(monkeypatch):
    monkeypatch.setenv("LEGERE_TABLAS_BANDAS_GANANCIA", "0")
    entera = _rejilla(10, 3)
    assert not bandas.acepta(entera, _rejilla(60, 3), n_renglones=30)
    assert bandas.acepta(entera, _rejilla(30, 3), n_renglones=30)


def test_ganancia_minima_defecto_exige_cinco_filas(monkeypatch):
    monkeypatch.delenv("LEGERE_TABLAS_BANDAS_GANANCIA", raising=False)
    entera = _rejilla(30, 3)
    assert not bandas.acepta(entera, _rejilla(31, 3))
    assert not bandas.acepta(entera, _rejilla(34, 3))
    assert not bandas.acepta(entera, _rejilla(29, 3))
    assert bandas.acepta(entera, _rejilla(35, 3))
    assert bandas.acepta(_rejilla(8, 9), _rejilla(81, 16))     # SLANet truncó: 8 a 81 filas


def test_ganancia_minima_configurable(monkeypatch):
    entera = _rejilla(30, 3)
    monkeypatch.setenv("LEGERE_TABLAS_BANDAS_GANANCIA", "0")
    assert bandas.acepta(entera, _rejilla(31, 3))              # 0 = comportamiento anterior, sin exigencia
    monkeypatch.setenv("LEGERE_TABLAS_BANDAS_GANANCIA", "3")
    assert not bandas.acepta(entera, _rejilla(31, 3))
    assert bandas.acepta(entera, _rejilla(33, 3))
    monkeypatch.setenv("LEGERE_TABLAS_BANDAS_GANANCIA", "x")
    assert not bandas.acepta(entera, _rejilla(34, 3))          # valor inválido: vuelve al defecto


def test_previa_no_parte_si_las_bandas_no_podrian_aceptarse():
    # 36 renglones, tope 39.6: leer 35 filas + ganancia 5 = 40 > 39.6
    assert bandas.cortes(_cajas(36), 800, filas_leidas=35) == []
    assert bandas.cortes(_cajas(36), 800, filas_leidas=34) != []


def test_previa_se_apaga_por_entorno(monkeypatch):
    monkeypatch.setenv("LEGERE_TABLAS_BANDAS_PREVIA", "0")
    assert bandas.cortes(_cajas(36), 800, filas_leidas=35) != []


@pytest.mark.parametrize("ganancia", ["0", "1", "5", "9"])
def test_previa_es_implicacion_exacta_del_rechazo(monkeypatch, ganancia):
    """Si la previa evita partir, ninguna cantidad de filas por bandas habría sido aceptada por ``acepta``."""
    monkeypatch.setenv("LEGERE_TABLAS_BANDAS_GANANCIA", ganancia)
    for n in range(22, 60, 3):
        for leidas in range(1, n):
            monkeypatch.setenv("LEGERE_TABLAS_BANDAS_PREVIA", "0")
            sin = bandas.cortes(_cajas(n), 4000, filas_leidas=leidas)
            monkeypatch.delenv("LEGERE_TABLAS_BANDAS_PREVIA")
            con = bandas.cortes(_cajas(n), 4000, filas_leidas=leidas)
            if sin and not con:
                for nb in range(0, 3 * n):
                    assert not bandas.acepta(_rejilla(leidas, 3), _rejilla(nb, 3), n), (n, leidas, nb)
            else:
                assert sin == con

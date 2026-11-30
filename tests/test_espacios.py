"""Espacios por geometría de tinta (legereocr/motores/espacios.py): sintético, sin modelos."""
import numpy as np
import pytest

from legereocr.motores import espacios as es

ANCHO = 200


def _tensor(bloques):
    """Tensor (3, 48, ANCHO) normalizado [-1, 1]: fondo blanco y bloques negros (x0, x1)."""
    g = np.full((48, ANCHO), 255.0, np.float32)
    for x0, x1 in bloques:
        g[10:38, x0:x1] = 0.0
    t = (g / 255.0 - 0.5) / 0.5
    return np.repeat(t[None], 3, axis=0)


def _ts(centros, pasos=25, ancho_lote=ANCHO):
    paso = ancho_lote / pasos
    return np.array([int(c / paso) for c in centros])


def test_inserta_en_hueco_ancho():
    # cuatro caracteres de 10 px con paso ~12; el hueco entre el 2.º y el 3.º mide 60 px
    bloques = [(10, 20), (24, 34), (94, 104), (108, 118)]
    centros = [15, 29, 99, 113]
    idx = es.indices_a_insertar(list("AB12"), _ts(centros), np.zeros((25, 5)), _tensor(bloques), ANCHO, ANCHO, 1.5)
    assert idx == [1]


def test_no_inserta_en_texto_continuo():
    bloques = [(10, 20), (24, 34), (38, 48), (52, 62)]
    centros = [15, 29, 43, 57]
    idx = es.indices_a_insertar(list("ABCD"), _ts(centros), np.zeros((25, 5)), _tensor(bloques), ANCHO, ANCHO, 1.5)
    assert idx == []


def test_no_inserta_entre_escrituras_no_latinas():
    bloques = [(10, 20), (24, 34), (94, 104), (108, 118)]
    centros = [15, 29, 99, 113]
    idx = es.indices_a_insertar(list("日本語字"), _ts(centros), np.zeros((25, 5)), _tensor(bloques), ANCHO, ANCHO, 1.5)
    assert idx == []


def test_recorte_en_blanco_no_inserta():
    # sin tinta, todo el ancho es «vacío»: antes insertaba un espacio entre cada par de caracteres
    idx = es.indices_a_insertar(list("AB12"), _ts([15, 29, 99, 113]), np.zeros((25, 5)), _tensor([]), ANCHO, ANCHO, 1.5)
    assert idx == []


def test_relleno_a_los_lados_no_cuenta_como_hueco():
    # tinta solo en el centro: los márgenes blancos izquierdo y derecho no son huecos entre caracteres
    bloques = [(90, 100), (104, 114), (118, 128), (132, 142)]
    centros = [95, 109, 123, 137]
    idx = es.indices_a_insertar(list("ABCD"), _ts(centros), np.zeros((25, 5)), _tensor(bloques), ANCHO, ANCHO, 1.5)
    assert idx == []


def test_insertar_espacios_alinea_listas():
    bloques = [(10, 20), (24, 34), (94, 104), (108, 118)]
    centros = [15, 29, 99, 113]
    car, conf, ts = es.insertar_espacios(list("AB12"), np.array([0.9, 0.8, 0.7, 0.6]), _ts(centros),
                                         np.zeros((25, 5)), _tensor(bloques), ANCHO, ANCHO, 1.5)
    assert "".join(car) == "AB 12"
    assert len(conf) == len(ts) == 5
    assert conf[2] == pytest.approx(0.7)


def test_variable_de_entorno(monkeypatch):
    # encendida por defecto (verificación independiente, oct 23): sin variable actúa con el umbral por defecto
    monkeypatch.delenv("LEGERE_ESPACIOS", raising=False)
    assert es.umbral_espacios() == es.UMBRAL_DEFECTO
    for v, esperado in (("0", None), ("off", None), ("1", es.UMBRAL_DEFECTO), ("0.8", 0.8),
                        ("-2", es.UMBRAL_DEFECTO), ("x", es.UMBRAL_DEFECTO)):
        monkeypatch.setenv("LEGERE_ESPACIOS", v)
        assert es.umbral_espacios() == esperado


def _hueco_de_medio_avance(par):
    # cuatro caracteres con paso ~16 px; entre el 3.º y el 4.º queda un hueco de 10 px (~0.6 avances)
    bloques = [(10, 20), (24, 34), (38, 48), (58, 68)]
    centros = [15, 29, 43, 63]
    return es.indices_a_insertar(list(par), _ts(centros), np.zeros((25, 5)), _tensor(bloques), ANCHO, ANCHO, 1.5)


def test_signo_angosto_seguido_de_letra_usa_umbral_bajo():
    assert _hueco_de_medio_avance("20,V") == [2]
    assert _hueco_de_medio_avance("N.ºF") == [2]


def test_dolar_seguido_de_digito_usa_umbral_bajo():
    assert _hueco_de_medio_avance("12$5") == [2]


def test_signo_entre_digitos_o_letras_conserva_umbral_alto():
    assert _hueco_de_medio_avance("20,15") == []
    assert _hueco_de_medio_avance("AB.C") == []
    assert _hueco_de_medio_avance("ABCD") == []

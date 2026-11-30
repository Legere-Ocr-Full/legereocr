"""Giro aceptado contra la página sin girar (orient3): una matriz de cifras no debe girarse a un lateral."""

import numpy as np
import pytest

from legereocr.motores import giro


class _Ln:
    def __init__(self, texto, confianza):
        self.texto, self.confianza = texto, confianza


@pytest.fixture(autouse=True)
def _contra0_encendida(monkeypatch):
    # la regla es opt-in; estas pruebas la ejercitan encendida (las del interruptor fijan su propio entorno)
    monkeypatch.setenv("LEGERE_GIRO_CONTRA0", "1")


def _ancha(y):
    return np.array([[10, y], [210, y], [210, y + 20], [10, y + 20]], np.float32)


def _alta(x):
    return np.array([[x, 10], [x + 20, 10], [x + 20, 210], [x, 210]], np.float32)


class _Orient:
    def __init__(self, probs):
        self.probs = probs

    def pagina_probs(self, img):
        return np.array(self.probs)


def _escenario(n_girada, texto_girada, conf_girada, n_derecha, texto_derecha, conf_derecha):
    """Página 300x200 (alto x ancho): a 0° tiene ``n_derecha`` líneas anchas; girada 90°, ``n_girada``.

    El reconocedor devuelve ``texto_girada`` para la página girada y ``texto_derecha`` para la original; en la
    verificación clásica la orientación directa (cajas sin rodar) lee con su confianza y la invertida muy baja.
    """
    img = np.full((300, 200, 3), 255, np.uint8)
    img[:, :5] = 0  # asimetría
    girada = np.ascontiguousarray(np.rot90(img, k=1))

    def detectar(pag):
        if pag.shape == girada.shape:
            return [_ancha(20 + 30 * i) for i in range(n_girada)]
        return [_ancha(20 + 30 * i) for i in range(n_derecha)] if n_derecha else [_alta(20 + 30 * i) for i in range(4)]

    class Rec:
        def reconocer(self, pag, cajas, recortes=None):
            directa = all(c[0][0] < c[2][0] for c in cajas)
            if pag.shape == girada.shape:
                return [_Ln(texto_girada, conf_girada if directa else 0.2) for _ in cajas]
            return [_Ln(texto_derecha, conf_derecha if directa else 0.2) for _ in cajas]

    return img, detectar, Rec()


def test_matriz_derecha_hoy_gira_y_con_contra0_no(monkeypatch):
    # girada: 6 columnas de cifras que leen bien; a 0° la prosa que rodea la matriz lee con letras
    img, det, rec = _escenario(6, "123456", 0.97, 5, "El plazo de ejecucion", 0.92)
    orient = _Orient([0.1, 0.8, 0.05, 0.05])
    monkeypatch.setenv("LEGERE_GIRO_CONTRA0", "0")
    assert giro.decidir_orientacion(img, orient, det, rec)[0] == 90
    monkeypatch.setenv("LEGERE_GIRO_CONTRA0", "1")
    angulo, diag = giro.decidir_orientacion(img, orient, det, rec)
    assert angulo == 0 and diag["orientacion_contra0"]["supera"] is False


def test_pagina_girada_de_verdad_se_acepta():
    # a 0° el texto está de lado: solo cajas altas (no alargadas), evidencia 0
    img, det, rec = _escenario(5, "El plazo de ejecucion", 0.95, 0, "xx", 0.3)
    angulo, diag = giro.decidir_orientacion(img, _Orient([0.1, 0.8, 0.05, 0.05]), det, rec)
    assert angulo == 90 and diag["orientacion_contra0"]["supera"] is True


def test_margen_mayor_si_lo_girado_son_solo_digitos():
    # evidencia girada = 1.4 x la de 0°: con letras pasa (1.3x), con solo dígitos no (1.6x)
    letras = _escenario(7, "abcdefghij", 0.9, 5, "abcdefghij", 0.9)
    digitos = _escenario(7, "0123456789", 0.9, 5, "abcdefghij", 0.9)
    assert giro.supera_a_derecha(letras[0], 90, letras[1], letras[2])["supera"] is True
    assert giro.supera_a_derecha(digitos[0], 90, digitos[1], digitos[2])["supera"] is False


def _caso_180(conf_cero):
    img = np.full((200, 300, 3), 255, np.uint8)
    img[:, :5] = 0
    vuelta = np.ascontiguousarray(np.rot90(img, k=2))

    def detectar(pag):
        return [_ancha(20 + 30 * i) for i in range(5)]

    class Rec:
        def reconocer(self, pag, cajas, recortes=None):
            directa = all(c[0][0] < c[2][0] for c in cajas)
            if pag.shape == vuelta.shape and np.array_equal(pag, vuelta):
                return [_Ln("0123456789", 0.9 if directa else 0.2) for _ in cajas]
            # a 0° ambas lecturas son cifras; la invertida (cabeza abajo) algo mejor que la directa
            return [_Ln("0123456789", conf_cero if directa else conf_cero + 0.1) for _ in cajas]

    return img, detectar, Rec()


def test_giro_180_tambien_se_compara_con_cero(monkeypatch):
    orient = _Orient([0.2, 0.05, 0.7, 0.05])
    img, det, rec = _caso_180(0.6)
    monkeypatch.setenv("LEGERE_GIRO_CONTRA0", "0")
    assert giro.decidir_orientacion(img, orient, det, rec)[0] == 180
    monkeypatch.delenv("LEGERE_GIRO_CONTRA0")
    assert giro.decidir_orientacion(img, orient, det, rec)[0] == 180  # por defecto el 180 no se compara (sellos)
    monkeypatch.setenv("LEGERE_GIRO_CONTRA0", "2")
    assert giro.decidir_orientacion(img, orient, det, rec)[0] == 0  # 0.9/0.6 = 1.5x < 1.6x (solo dígitos)
    img, det, rec = _caso_180(0.5)
    assert giro.decidir_orientacion(img, orient, det, rec)[0] == 180  # 1.8x


def test_interruptor(monkeypatch):
    monkeypatch.delenv("LEGERE_GIRO_CONTRA0", raising=False)
    assert not giro.contra0_activo(90) and not giro.contra0_activo(180)   # opt-in
    monkeypatch.setenv("LEGERE_GIRO_CONTRA0", "1")
    assert giro.contra0_activo(90) and not giro.contra0_activo(180)
    monkeypatch.setenv("LEGERE_GIRO_CONTRA0", "2")
    assert giro.contra0_activo(180)
    monkeypatch.setenv("LEGERE_GIRO_CONTRA0", "0")
    assert not giro.contra0_activo(90)

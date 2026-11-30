"""Páginas escasas: la orientación se decide leyendo las 4 hipótesis (motores/giro.py, orient2)."""

import numpy as np

from legereocr.motores import giro


class _Ln:
    def __init__(self, texto, confianza):
        self.texto, self.confianza = texto, confianza


def _caja():
    return np.array([[10, 10], [70, 10], [70, 20], [10, 20]], np.float32)


def test_cobertura_distingue_escasa_de_densa():
    vacia = np.full((800, 600, 3), 255, np.uint8)
    una_linea = vacia.copy()
    una_linea[700:712, 200:400] = 0
    densa = vacia.copy()
    for y in range(40, 760, 24):
        densa[y:y + 10, 40:560] = 0
    assert giro.cobertura_tinta(vacia) < giro.COBERTURA_ESCASA_MIN
    assert giro.COBERTURA_ESCASA_MIN < giro.cobertura_tinta(una_linea) <= giro.COBERTURA_ESCASA_MAX
    assert giro.cobertura_tinta(densa) > giro.COBERTURA_ESCASA_MAX


def test_escasa_gana_la_hipotesis_con_mas_evidencia():
    img = np.full((60, 80, 3), 255, np.uint8)
    img[5:15, 5:40] = 0  # asimetría para distinguir las 4 vistas
    de_pie = np.ascontiguousarray(np.rot90(img, k=1))

    class Rec:
        def reconocer(self, pag, cajas, recortes=None):
            bien = pag.shape == de_pie.shape and np.array_equal(pag, de_pie)
            return [_Ln("Pagina 3 de 40" if bien else "ab", 0.95 if bien else 0.3) for _ in cajas]

    r = giro.decidir_escasa(img, lambda p: [_caja()], Rec())
    assert r is not None and r["angulo"] == 90


def test_escasa_sin_evidencia_se_abstiene():
    class Mudo:
        def reconocer(self, pag, cajas, recortes=None):
            return [_Ln("", 0.0) for _ in cajas]
    assert giro.decidir_escasa(np.full((60, 80, 3), 255, np.uint8), lambda p: [_caja()], Mudo()) is None


def test_solo_digitos_pide_mas_margen():
    img = np.full((60, 80, 3), 255, np.uint8)

    class Rec:
        def __init__(self, a, b):
            self.a, self.b = a, b

        def reconocer(self, pag, cajas, recortes=None):
            de_pie = pag.shape == (60, 80, 3) and pag is img
            return [_Ln("1234567890", self.a if de_pie else self.b) for _ in cajas]

    # 0° gana por 1.4x: basta para texto con letras, no para dígitos
    assert giro.decidir_escasa(img, lambda p: [_caja()], Rec(0.98, 0.70)) is None
    assert giro.decidir_escasa(img, lambda p: [_caja()], Rec(0.98, 0.30)) is not None


def test_kill_switch_escasas(monkeypatch):
    assert giro.escasas_activo()
    monkeypatch.setenv("LEGERE_GIRO_ESCASAS", "0")
    assert not giro.escasas_activo()


def test_piso_de_confianza_rechaza_lectura_basura_que_gana_por_cociente(monkeypatch):
    img = np.full((60, 80, 3), 255, np.uint8)
    img[5:15, 5:40] = 0
    de_pie = np.ascontiguousarray(np.rot90(img, k=1))

    class Rec:
        def reconocer(self, pag, cajas, recortes=None):
            bien = pag.shape == de_pie.shape and np.array_equal(pag, de_pie)
            # texto largo con confianza baja (p. ej. CJK leído con el rec latino) gana por cociente a las demás vistas
            return [_Ln("abcdefghijklmnopqr" if bien else "ab", 0.50 if bien else 0.10) for _ in cajas]

    assert giro.decidir_escasa(img, lambda p: [_caja()], Rec())["angulo"] == 90   # opt-in: sin piso, gira
    monkeypatch.setenv("LEGERE_GIRO_PISO_ESCASAS", "0.65")
    assert giro.decidir_escasa(img, lambda p: [_caja()], Rec()) is None
    monkeypatch.setenv("LEGERE_GIRO_PISO_ESCASAS", "0")
    assert giro.decidir_escasa(img, lambda p: [_caja()], Rec())["angulo"] == 90

"""Polaridad del renglón (letra clara sobre fondo oscuro), ajuste vertical con texto en negrita y celdas oscuras del Word."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from legereocr.motores import recorte as R


def _renglon(fondo: int, letra: int, h: int = 40, w: int = 300) -> np.ndarray:
    im = np.full((h, w, 3), fondo, np.uint8)
    cv2.putText(im, "Matching 123", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (letra,) * 3, 2, cv2.LINE_AA)
    return im


def test_fondo_oscuro_detecta_letra_clara():
    assert R.fondo_oscuro(_renglon(20, 255))[0]
    assert R.fondo_oscuro(_renglon(110, 255))[0]


def test_renglon_normal_no_se_invierte():
    assert not R.fondo_oscuro(_renglon(255, 0))[0]
    assert not R.fondo_oscuro(_renglon(150, 0))[0]       # banda gris media con letra negra
    assert not R.fondo_oscuro(_renglon(205, 20))[0]


def test_sin_contraste_no_es_oscuro():
    assert not R.fondo_oscuro(np.full((30, 200, 3), 60, np.uint8))[0]


def test_luminancia_cabecera_de_color():
    azul = np.full((40, 300, 3), (95, 35, 20), np.uint8)     # BGR azul marino
    cv2.putText(azul, "Total", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    assert R.fondo_oscuro(azul)[0]


def test_normalizar_polaridad_deja_fondo_claro():
    n = R.normalizar_polaridad(_renglon(10, 255))
    assert n[:3].mean() > 128
    sin = _renglon(255, 0)
    assert R.normalizar_polaridad(sin) is sin


def test_modo_por_entorno(monkeypatch):
    monkeypatch.delenv("LEGERE_INVERTIDO", raising=False)
    assert R.modo_invertido() == "off"
    monkeypatch.setenv("LEGERE_INVERTIDO", "1")
    assert R.modo_invertido() == "auto"
    monkeypatch.setenv("LEGERE_INVERTIDO", "2")
    assert R.modo_invertido() == "dudosas"


def _texto_negrita() -> np.ndarray:
    h, w = 44, 400
    g = np.full((h, w), 200, np.uint8)
    g[6:12, 10:390:5] = 100          # ascendentes: poca tinta
    g[12:30, 10:390:2] = 100         # cuerpo: ~50 % de tinta...
    g[20:22, 10:390] = 100           # ...y una fila a >= 80 % sin ser regla (huecos cortos)
    g[20:22, 30::40] = 200
    g[30:38, 10:390:5] = 100         # colas
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def test_ajuste_vertical_no_parte_texto_en_negrita(monkeypatch):
    """Una fila de minúsculas en negrita borrosa cubre >= 80 % del ancho sin ser regla: no parte la banda de tinta."""
    rc = _texto_negrita()
    monkeypatch.setenv("LEGERE_REGLA_CONTINUA", "0")
    antes = R.ajustar_vertical(rc).shape[0]
    monkeypatch.delenv("LEGERE_REGLA_CONTINUA")
    despues = R.ajustar_vertical(rc).shape[0]
    assert despues > antes and despues >= 30


def test_ajuste_vertical_sigue_quitando_reglas(monkeypatch):
    h, w = 60, 400
    g = np.full((h, w), 230, np.uint8)
    g[0:2, :] = 40                    # regla horizontal continua arriba
    g[24:38, 20:380:2] = 30
    rc = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    assert R.ajustar_vertical(rc).shape[0] < h


def test_color_de_letra_clara_en_celda_oscura():
    from legereocr.salidas.tablas_doc import _color_de_letra_clara
    p = _renglon(30, 255)
    letra = _color_de_letra_clara(p, 30.0)
    assert letra is not None and letra.min() > 200
    assert _color_de_letra_clara(_renglon(30, 60), 30.0) is None      # sin letra clara no hay relleno oscuro


def _racha_lenta(fila) -> int:
    mejor = actual = 0
    for v in fila:
        actual = actual + 1 if v else 0
        mejor = max(mejor, actual)
    return mejor


def test_racha_mayor_vectorizada_equivale_a_la_lenta():
    rng = np.random.default_rng(3)
    for _ in range(300):
        fila = rng.random(int(rng.integers(1, 400))) < rng.random()
        assert R._racha_mayor(fila) == _racha_lenta(fila)
    assert R._racha_mayor(np.zeros(0, bool)) == 0
    assert R._racha_mayor(np.ones(37, bool)) == 37
    assert R._racha_mayor(np.zeros(10, bool)) == 0


def test_fondo_oscuro_word_es_opt_in(monkeypatch):
    from legereocr.salidas.tablas_doc import fondo_oscuro_activo
    monkeypatch.delenv("LEGERE_FONDO_OSCURO", raising=False)
    assert not fondo_oscuro_activo()
    monkeypatch.setenv("LEGERE_FONDO_OSCURO", "1")
    assert fondo_oscuro_activo()
    monkeypatch.setenv("LEGERE_FONDO_OSCURO", "0")
    assert not fondo_oscuro_activo()


def test_estadistica_polaridad_no_pierde_cuentas_entre_hilos(monkeypatch):
    import threading
    from legereocr.motores.reconocimiento import _polaridad
    for k in R.ESTADISTICA_POLARIDAD:
        R.ESTADISTICA_POLARIDAD[k] = 0
    rcs = [_renglon(20, 255)] * 20

    def trabajo():
        for _ in range(25):
            _polaridad(rcs, "auto")
    hilos = [threading.Thread(target=trabajo) for _ in range(8)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    assert R.ESTADISTICA_POLARIDAD["leidas"] == 8 * 25 * 20
    assert R.ESTADISTICA_POLARIDAD["invertidas"] == 8 * 25 * 20


def _banda(h=60, w=400, cuerpo=(22, 40), fondo=200, tinta=40):
    g = np.full((h, w), fondo, np.uint8)
    g[cuerpo[0]:cuerpo[1], 20:380:2] = tinta
    return g


def test_ajuste_vertical_banda_oscura_con_letra_clara_recorta_igual_que_la_inversa():
    """H1: el perfil de tinta de una banda oscura se calcula sobre el recorte invertido."""
    oscuro = np.full((90, 300, 3), 20, np.uint8)
    cv2.putText(oscuro, "Matching 123", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    assert R.fondo_oscuro(oscuro)[0]
    claro = 255 - oscuro
    sal_o, sal_c = R.ajustar_vertical(oscuro), R.ajustar_vertical(claro)
    assert sal_c.shape[0] < 90 and sal_o.shape == sal_c.shape


def test_ajuste_vertical_tachado_no_se_anula_como_regla():
    """H3: una raya continua con texto arriba y abajo es tachado: el recorte conserva el texto entero."""
    g = _banda(h=60, cuerpo=(14, 46))
    g[30:32, 10:390] = 40                     # raya continua a media altura
    sal = R.ajustar_vertical(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    assert sal.shape[0] >= 40


def test_ajuste_vertical_halo_de_regla_verdadera_se_anula():
    """H2: la fila >= 80 % pegada a una regla continua es su halo borroso y se anula; el recorte queda sin la regla."""
    g = _banda(h=60, cuerpo=(26, 44))
    g[0:2, :] = 40                            # regla continua arriba
    g[2:3, 10:390:3] = 40                     # halo: fila densa pero no continua (huecos)
    g[2:3, 100:105] = 200
    g[2:3, 200:205] = 200
    g[2:3, 300:305] = 200
    sal = R.ajustar_vertical(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    assert sal.shape[0] < 40


def _ajuste_antiguo(rc, margen=R.MARGEN_TINTA):
    """Copia del criterio anterior (toda fila >= 80 % es regla, sin polaridad): con LEGERE_REGLA_CONTINUA=0 debe coincidir."""
    from legereocr.percentil import percentil
    g = R._gris(rc)
    h, w = g.shape[:2]
    if h < 16 or w < h:
        return rc
    fondo, tinta = percentil(g, 90), percentil(g, 2)
    if fondo - tinta < 40:
        return rc
    osc = g < (fondo + tinta) / 2.0
    no_regla = osc.mean(axis=0) < 0.85
    if not no_regla.any():
        return rc
    perfil = osc[:, no_regla].mean(axis=1)
    perfil[perfil >= 0.8] = 0.0
    if perfil.max() <= 0:
        return rc
    nucleo = perfil >= 0.25 * perfil.max()
    bandas, y = [], 0
    while y < h:
        if nucleo[y]:
            ini = y
            while y + 1 < h and nucleo[y + 1]:
                y += 1
            bandas.append((ini, y, float(perfil[ini:y + 1].sum())))
        y += 1
    a, b, _ = max(bandas, key=lambda t: t[2])
    while a > 0 and perfil[a - 1] > 0.01:
        a -= 1
    while b < h - 1 and perfil[b + 1] > 0.01:
        b += 1
    if not (a <= h / 2.0 <= b + 1):
        return rc
    m = int(round(margen * (b - a + 1)))
    y0, y1 = max(0, a - m), min(h, b + 1 + m)
    return rc if y1 - y0 >= 0.9 * h else rc[y0:y1]


def test_ajuste_vertical_con_regla_continua_apagada_es_el_criterio_anterior(monkeypatch):
    monkeypatch.setenv("LEGERE_REGLA_CONTINUA", "0")
    rng = np.random.default_rng(5)
    for k in range(40):
        h, w = int(rng.integers(20, 70)), int(rng.integers(120, 400))
        g = np.full((h, w), 215, np.uint8)
        y0 = int(rng.integers(2, h // 2))
        g[y0:y0 + int(rng.integers(6, h // 2)), 10:w - 10:int(rng.integers(1, 4))] = 40
        if k % 3 == 0:
            g[0:2, :] = 40
        if k % 4 == 0:
            g = 255 - g                       # banda oscura: apagada, no hay polaridad
        rc = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        assert np.array_equal(R.ajustar_vertical(rc), _ajuste_antiguo(rc))


def _medida_con_mascaras(rc):
    """Referencia: la medida de polaridad con máscaras y ``np.median`` (la versión anterior a los histogramas)."""
    g = R._gris(rc)
    h, w = g.shape[:2]
    if h < 6 or w < 6:
        return 255.0, 0.0, 0.0, 0.0
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    claro, oscuro = g[g > t], g[g <= t]
    if not claro.size or not oscuro.size:
        return float(np.median(g)), float(t), 0.0, float(oscuro.size) / g.size
    b = max(1, h // 8)
    borde = np.concatenate([g[:b].ravel(), g[-b:].ravel(), g[:, :b].ravel(), g[:, -b:].ravel()])
    return float(np.median(borde)), float(t), float(claro.mean() - oscuro.mean()), oscuro.size / g.size


def test_medida_polaridad_por_histograma_es_la_de_mascaras():
    rng = np.random.default_rng(7)
    casos = [_renglon(20, 255), _renglon(240, 10), _renglon(110, 255, h=7, w=9)]
    for _ in range(200):
        h, w = int(rng.integers(1, 50)), int(rng.integers(1, 400))
        casos.append(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
        casos.append(np.full((h, w), int(rng.integers(0, 256)), np.uint8))
        casos.append(cv2.GaussianBlur(_renglon(int(rng.integers(0, 256)), int(rng.integers(0, 256))), (5, 5), 0))
    for rc in casos:
        a, b = _medida_con_mascaras(rc), R.medida_polaridad(rc)
        assert (a[0], a[1], a[3]) == (b[0], b[1], b[3])
        assert b[2] == pytest.approx(a[2], abs=1e-9)

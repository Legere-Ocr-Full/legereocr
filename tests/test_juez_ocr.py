"""Juez OCR barato (``legereocr.pre.juez_ocr``) y su modo ``LEGERE_DESENFOQUE=juez``: piezas numéricas y contrato con motores falsos
(sin modelos: rápida). La comparación con el juez completo y la medida de calidad están en ``benchmark/restauracion/juezocr``."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

from legereocr.pre import deconvolucion as D
from legereocr.pre import desenfoque, juez_ocr as J


def _pagina(alto=900, ancho=700) -> np.ndarray:
    img = np.full((alto, ancho), 235, np.uint8)
    rng = np.random.default_rng(3)
    for i in range(14):
        txt = "".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz0123456789 "), 28))
        cv2.putText(img, txt, (20, 50 + i * 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 40, 2, cv2.LINE_AA)
    return img


class _Detector:
    def detectar(self, img, limite_lado=None):
        alto, ancho = img.shape[:2]
        return [np.float32([[10, y], [ancho - 10, y], [ancho - 10, y + 40], [10, y + 40]]) for y in range(10, alto - 50, 60)]


class _Reconocedor:
    """Lee mejor lo más nítido: confianza = nitidez normalizada del recorte (Laplaciano)."""

    def __init__(self):
        self.llamadas = 0

    def reconocer(self, img, cajas, recortes=None, devolver_logits=False):
        self.llamadas += 1
        out = []
        for r in recortes:
            g = r if r.ndim == 2 else cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
            nit = float(cv2.Laplacian(g, cv2.CV_32F).var())
            out.append(SimpleNamespace(texto="x" * 20, confianza=min(nit / (nit + 500.0), 0.99)))
        return out


def _juez(img, **kw):
    rec = _Reconocedor()
    return J.JuezOCR(_Detector(), rec, img, 0.0, lado_det=0, **kw), rec


def test_l0_lote_coincide_con_la_pagina_entera():
    """El lote sobre una ventana da lo mismo que ``desenfoque.deconvolucionar`` en el interior (margen de borde aparte)."""
    img = cv2.GaussianBlur(_pagina(300, 400), (0, 0), 2.0)
    k = np.zeros((13, 13), np.float32)
    k[6, 6] = 1.0
    k = cv2.GaussianBlur(k, (0, 0), 2.0)
    k /= k.sum()
    papel, tinta = desenfoque._niveles(desenfoque._aplanar(img))
    x = (papel - desenfoque._aplanar(img).astype(np.float32)) / (papel - tinta)
    lote = J.l0_lote(x[None], k, 6)[0]
    u8 = np.clip(papel - lote * (papel - tinta), 0, 255).round().astype(np.uint8)
    ref = desenfoque.deconvolucionar(img, k, iteraciones=6)
    assert np.abs(u8[40:-40, 40:-40].astype(int) - ref[40:-40, 40:-40]).mean() < 3.0


def test_l0_lote_capturas_incluye_la_final():
    x = np.random.default_rng(1).random((2, 64, 80), dtype=np.float32)
    k = np.full((5, 5), 1 / 25, np.float32)
    final, snaps = J.l0_lote(x, k, 0, capturas=(2, 4, 6))
    assert len(snaps) == 3 and np.allclose(snaps[-1], final)
    assert np.allclose(J.l0_lote(x, k, 4), snaps[1], atol=1e-5)


def test_tam_fft_rapido():
    for n in (97, 106, 1009, 1618):
        m = desenfoque._tam_fft(n)
        assert m >= n
        for f in (2, 3, 5):
            while m % f == 0:
                m //= f
        assert m == 1


def test_deconvolucionar_sigue_igual_con_el_relleno_rapido(monkeypatch):
    img = cv2.GaussianBlur(_pagina(), (0, 0), 2.5)
    k = D.k_gauss(2.5)
    nuevo = desenfoque.deconvolucionar(img, k)
    monkeypatch.setattr(desenfoque, "_tam_fft", lambda n: n)
    viejo = desenfoque.deconvolucionar(img, k)
    assert nuevo.shape == viejo.shape and np.abs(nuevo.astype(int) - viejo).mean() < 0.5


def test_radio_centrado_y_vecinos():
    k = D.k_gauss(2.0)
    assert 3.0 < J.radio_psf(k) < 7.0
    desplazado = np.roll(k, (3, -2), (0, 1))
    c = J.centrar_nucleo(desplazado)
    yy, xx = np.mgrid[0:c.shape[0], 0:c.shape[1]]
    assert abs((yy * c).sum() / c.sum() - (c.shape[0] - 1) / 2) < 0.3 and abs(c.sum() - 1) < 1e-4
    v = J.vecinos("g", k)
    assert len(v) == 4 and all(abs(m.sum() - 1) < 1e-4 for m in v.values())


def test_agregar_reglas():
    par = (np.array([10.0, 20.0], np.float32), np.array([0.5, 1.0], np.float32))
    assert abs(J.agregar(par, "suma") - 25.0) < 1e-5
    assert abs(J.agregar(par, "media_car") - 22.5) < 1e-5
    assert abs(J.agregar(par, "minimo") - 1.0) < 1e-5
    assert J.agregar((np.zeros(0, np.float32), np.zeros(0, np.float32))) == 0.0


def test_estimar_nucleo_ciego_encuentra_el_movimiento():
    d = np.clip(1 - _pagina(300, 400).astype(np.float32) / 235.0, 0, 1)
    k_ver = D.k_linea(9, 30, 25)
    b = cv2.filter2D(d, -1, np.ascontiguousarray(k_ver[::-1, ::-1]), borderType=cv2.BORDER_REFLECT)
    k = J.estimar_nucleo_ciego(b[40:296, 40:296])   # ventana con texto en ambos renders de OpenCV 4 y 5
    assert k.shape == (25, 25) and abs(k.sum() - 1) < 1e-4 and (k >= 0).all()
    delta = np.zeros((25, 25), np.float32)
    delta[12, 12] = 1.0
    assert J.error_nucleo(k, k_ver)[0] > J.error_nucleo(delta, k_ver)[0] + 0.1       # mejor que «no hay desenfoque»


def test_tramos_repartidos_y_ventanas_comunes():
    juez, _ = _juez(_pagina())
    assert 1 <= len(juez.tramos) <= J.K_TRAMOS
    for c in juez.tramos:
        assert J._alto_ancho(c)[1] <= J.ANCHO_SEG + 1
    xw, locales = juez._ventanas(20)
    assert xw.shape[0] == len(locales) == len(juez.tramos)
    for c in locales:
        assert c.min() >= -1 and c[:, 0].max() <= xw.shape[2] + 1 and c[:, 1].max() <= xw.shape[1] + 1


def test_puntuar_un_solo_lote_y_cache():
    juez, rec = _juez(_pagina())
    antes = rec.llamadas
    r = juez.puntuar_nucleos({"crudo": None, "g2": D.k_gauss(2.0), "g3": D.k_gauss(3.0)})
    assert rec.llamadas == antes + 1 and set(r) == {"crudo", "g2", "g3"}
    juez.puntuar_nucleos({"g2": D.k_gauss(2.0)})
    assert rec.llamadas == antes + 1            # en caché


def test_elige_el_nucleo_que_afila_y_deja_la_nitida():
    img = cv2.GaussianBlur(_pagina(), (0, 0), 2.6)
    juez, _ = _juez(img)
    nombre, k, diag = J.elegir_psf(juez, {"g26": D.k_gauss(2.6), "g09": D.k_gauss(0.9)})
    assert nombre is not None and k is not None and diag["candidatos"] >= 3
    nitida, _ = _juez(_pagina())
    nombre2, k2, _ = J.elegir_psf(nitida, {"g26": D.k_gauss(2.6)}, ganancia_min=1.5)
    assert nombre2 is None and k2 is None


def test_elegir_parada_devuelve_una_de_las_candidatas():
    juez, _ = _juez(cv2.GaussianBlur(_pagina(), (0, 0), 2.0))
    its, punt = J.elegir_parada(juez, D.k_gauss(2.0), (2, 4, 6))
    assert its in (2, 4, 6) and set(punt) == {2, 4, 6}


def test_modo_juez_deconvolver_con_motores_falsos(monkeypatch):
    monkeypatch.setenv("LEGERE_DESENFOQUE", "juez")
    img = cv2.GaussianBlur(_pagina(), (0, 0), 2.6)
    sal, k, diag = D.deconvolver(img, (_Detector(), _Reconocedor()), modo="forzar")
    assert sal.shape == img.shape and sal.dtype == np.uint8
    assert "ms_prep_juez" in diag and diag["candidatos"] >= 2
    if k is not None:
        assert abs(k.sum() - 1) < 1e-3 and diag["deconv"]
    nitida = _pagina()
    sal2, k2, diag2 = D.deconvolver(nitida, (_Detector(), _Reconocedor()), modo="1")
    assert sal2 is nitida and k2 is None and diag2["omitida"] == "compuerta"


# ------------------------------------------------------------------------------------------------ modo híbrido ``juezl0``
def _pagina_grande(alto=1500, ancho=1100) -> np.ndarray:
    img = np.full((alto, ancho), 235, np.uint8)
    rng = np.random.default_rng(5)
    for i in range(24):
        txt = "".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz0123456789 "), 30))
        cv2.putText(img, txt, (20, 50 + i * 58), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 40, 2, cv2.LINE_AA)
    return img


def test_metodo_juezl0_se_reconoce(monkeypatch):
    monkeypatch.setenv("LEGERE_DESENFOQUE", "juezl0")
    assert desenfoque.metodo() == "juezl0" and D.modo_deconv() == "1"
    monkeypatch.setenv("LEGERE_DESENFOQUE", "juez_l0")
    assert desenfoque.metodo() == "juezl0"


def test_calibrada_rapida_separa_nitida_de_borrosa_y_deja_las_chicas():
    nitida = _pagina_grande()
    b_n, m_n, _ = D.calibrada_rapida(nitida)
    b_b, m_b, _ = D.calibrada_rapida(cv2.GaussianBlur(nitida, (0, 0), 2.6))
    assert b_n is False and b_b is True and m_b > m_n
    chica, _, motivo = D.calibrada_rapida(_pagina(300, 200))
    assert chica is None and motivo == "fuera_de_rango"


def test_calibrada_rapida_coincide_con_es_borrosa():
    for s in (0.0, 1.2, 2.0, 3.0):
        img = _pagina_grande() if s == 0 else cv2.GaussianBlur(_pagina_grande(), (0, 0), s)
        rapida, _, _ = D.calibrada_rapida(img)
        completa, _, _ = desenfoque.es_borrosa(img)
        assert rapida == completa, s


def test_modo_juezl0_nitida_sale_intacta_por_la_compuerta_rapida(monkeypatch):
    monkeypatch.setenv("LEGERE_DESENFOQUE", "juezl0")
    nitida = _pagina_grande()
    sal, k, diag = D.deconvolver(nitida, (_Detector(), _Reconocedor()), modo="1")
    assert sal is nitida and k is None and diag["omitida"] == "compuerta" and diag["compuerta"].get("rapida")


def test_modo_juezl0_borrosa_usa_base_l0_con_motores_falsos(monkeypatch):
    monkeypatch.setenv("LEGERE_DESENFOQUE", "juezl0")
    img = cv2.GaussianBlur(_pagina_grande(), (0, 0), 2.6)
    sal, k, diag = D.deconvolver(img, (_Detector(), _Reconocedor()), modo="forzar")
    assert sal.shape == img.shape and sal.dtype == np.uint8
    assert "ms_prep_juez" in diag
    if k is not None:
        assert abs(k.sum() - 1) < 1e-3 and diag["deconv"]
        if "l0" in diag.get("psf", ""):
            assert diag.get("base_l0") is True


def test_modo_juezl0_juez_ciego_no_toca_la_pagina_chica(monkeypatch):
    """Sin renglones que leer (detector vacío) y sin compuerta calibrada en rango, el híbrido NO retoca (en CORD retocar a ciegas perdía palabras)."""
    class _Vacio:
        def detectar(self, img, limite_lado=None):
            return []
    monkeypatch.setenv("LEGERE_DESENFOQUE", "juezl0")
    img = cv2.GaussianBlur(_pagina(), (0, 0), 2.6)               # 900x700: fuera de la escala calibrada
    sal, k, diag = D.deconvolver(img, (_Vacio(), _Reconocedor()), modo="forzar")
    assert sal is img and k is None and diag["omitida"] == "sin_tramos"


def test_vale_la_pena_nitida_no_abre_y_borrosa_si():
    nitida = _pagina_grande()
    ab_n, i_n = D.vale_la_pena(nitida)
    ab_b, i_b = D.vale_la_pena(cv2.GaussianBlur(nitida, (0, 0), 4.0))
    assert ab_n is False and i_n["etapa"] == 1
    assert ab_b is True and i_b["etapa"] == 2 and i_b["psf"] in ("gauss", "mov")
    miniatura, i_m = D.vale_la_pena(_pagina(150, 100))
    assert miniatura is False and i_m["motivo"] == "muy_chica"
    enorme, i_e = D.vale_la_pena(np.full((11000, 4000), 235, np.uint8))                 # lado largo > ~9900 px: fuera de la escala medible
    assert enorme is None and i_e["motivo"] == "fuera_de_rango"
    foto, i_f = D.vale_la_pena(np.full((5200, 4000), 235, np.uint8))                    # fotos grandes (13 MPx, esc ~ 0.4) SI se miden (antes fuera de rango)
    assert foto is False and i_f["motivo"] != "fuera_de_rango"


def test_vale_la_pena_textura_blanda_sin_desenfoque_real_no_abre(monkeypatch):
    # la etapa 1 (tonos intermedios) dice «borrosa»; la etapa 2 (PSF) no ve desenfoque: no se paga el juez
    monkeypatch.setattr(D, "calibrada_rapida", lambda g, esc_max=1.5, _salida=None, esc_min=0.4: (True, 0.6, "borrosa"))
    ab, info = D.vale_la_pena(_pagina_grande())
    assert ab is False and info["motivo"] == "psf_nitida" and info["psf"] == "nitida"


def test_modo_juezl0_compuerta_vieja_sigue_disponible_para_ab(monkeypatch):
    monkeypatch.setenv("LEGERE_DESENFOQUE", "juezl0")
    monkeypatch.setattr(D, "COMPUERTA_HIBRIDO", "vieja")
    nitida = _pagina_grande()
    sal, k, diag = D.deconvolver(nitida, (_Detector(), _Reconocedor()), modo="1")
    assert sal is nitida and diag["omitida"] == "compuerta" and diag["compuerta"].get("rapida")


def test_vale_la_pena_abre_por_ancho_de_borde_aunque_la_psf_no_vea_desenfoque(monkeypatch):
    def falsa(g, esc_max=1.5, _salida=None, esc_min=0.4):
        _salida["w_p25"] = 4.6                          # bordes anchos incluso en el cuartil más nítido
        return True, 0.7, "borrosa"
    monkeypatch.setattr(D, "calibrada_rapida", falsa)
    ab, info = D.vale_la_pena(_pagina_grande())
    assert info["psf"] == "nitida" and ab is True and info["w_p25"] == 4.6


def test_estimar_psf_rapido_decide_como_la_primera_version():
    from legereocr.pre import desenfoque as DS
    nitida = _pagina_grande()
    k = np.zeros((15, 15), np.float32)
    k[7, :] = 1.0 / 15
    for nombre, img in (("nitida", nitida), ("gauss", cv2.GaussianBlur(nitida, (0, 0), 4.0)), ("mov", cv2.filter2D(nitida, -1, k))):
        _, nuevo = DS.estimar_psf(img, 1.0, rapido=True)
        _, v1 = DS.estimar_psf(img, 1.0, rapido="v1")
        assert nuevo["tipo"] == v1["tipo"], (nombre, nuevo, v1)
        assert abs(nuevo["sigma_esp"] - v1["sigma_esp"]) < 0.3
    assert DS.estimar_psf(np.full((100, 100), 235, np.uint8), 1.0, rapido=True)[1]["tipo"] == "sin_texto"

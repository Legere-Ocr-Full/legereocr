"""Página nacida digital: la vista es el original; un escaneo con grano o una foto no lo son."""
import os

import cv2
import numpy as np

from legereocr.pre import digital, recetas, diagnostico


def _texto(img, *args, **kw):
    """``cv2.putText`` sobre un arreglo flotante (OpenCV 5 solo dibuja sobre uint8): dibuja en uint8 y devuelve a ``img``."""
    u = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    cv2.putText(u, *args, **kw)
    img[...] = u


def _infografia():
    img = np.full((500, 700, 3), (160, 90, 20), np.uint8)
    cv2.circle(img, (200, 250), 120, (40, 220, 250), -1)
    cv2.putText(img, "42", (150, 270), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
    return img


def test_fondo_exactamente_plano_es_digital():
    assert digital.nacida_digital(_infografia())


def test_grano_de_sensor_no_es_digital():
    rng = np.random.default_rng(0)
    img = _infografia().astype(np.int16) + rng.normal(0, 4, (500, 700, 3)).astype(np.int16)
    assert not digital.nacida_digital(np.clip(img, 0, 255).astype(np.uint8))


def test_gradiente_de_iluminacion_no_es_digital():
    x = np.tile(np.linspace(120, 250, 700, dtype=np.float32), (500, 1))
    assert not digital.nacida_digital(cv2.merge([x, x, x]).astype(np.uint8))


def test_vista_digital_es_el_original_y_no_cambia_la_imagen_ocr(monkeypatch):
    img = _infografia()
    cortes = {}
    for valor in ("0", "1"):
        monkeypatch.setenv("LEGERE_VISTA_DIGITAL", valor)
        vista = {}
        diag = diagnostico.diagnosticar(img)
        corr, _tr = recetas.corregir(img, diag, vista=vista)
        cortes[valor] = (corr, vista, diag)
    assert np.array_equal(cortes["0"][0], cortes["1"][0])           # el OCR no cambia
    v = cortes["1"][1].get("color")
    assert cortes["1"][2].get("vista_digital") is True
    assert v is not None and v.shape == cortes["1"][0].shape       # misma geometría que la imagen del OCR
    h, w = v.shape[:2]
    assert tuple(v[h // 2, w // 2 + 150]) == (160, 90, 20)         # el fondo conserva su color exacto (el OCR lo aplana)
    assert not cortes["0"][2].get("vista_digital")


def _hoja(valor=255):
    img = np.full((600, 450, 3), valor, np.uint8)
    for y in range(80, 520, 40):
        cv2.putText(img, "Linea de texto", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
    return img


def test_vineta_de_escaner_con_papel_saturado_no_es_digital(monkeypatch):
    # papel saturado a 255 en el centro (exactamente plano) pero con las esquinas oscuras y suaves: la vista de techo las quita
    img = _hoja().astype(np.float32)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2)
    v = np.clip(1 - 0.9 * np.maximum(r - 0.3, 0) ** 1.2 * 2.2, 0.1, 1)
    img = np.clip(img * (1.35 * v)[..., None], 0, 255).astype(np.uint8)
    monkeypatch.setattr(digital, "EXACTO_MIN", 0.5)       # aísla la señal de esquinas: lo plano solo no la descarta
    assert digital.medir(img)["esquina"] > digital.ESQUINA_MAX
    assert not digital.nacida_digital(img)
    assert digital.nacida_digital(_hoja().astype(np.uint8))


def test_pagina_subexpuesta_con_gradiente_no_es_digital():
    # sombra cuantizada: casi sin vecinos distintos pero ningún color domina el fondo
    g = np.tile(np.linspace(20, 60, 450, dtype=np.float32), (600, 1))
    img = cv2.merge([g, g, g]).astype(np.uint8)
    assert not digital.nacida_digital(img)


def test_diapositiva_oscura_plana_sigue_siendo_digital():
    assert digital.nacida_digital(_hoja(12))


def test_marco_negro_con_papel_de_escaner_no_es_digital(monkeypatch):
    # papel claro con grano suave rodeado de un marco negro exactamente plano (escaneo de recibo, foto sobre mesa negra)
    rng = np.random.default_rng(1)
    img = np.zeros((600, 450, 3), np.uint8)
    img[150:450, 125:325] = (200 + rng.integers(-2, 3, (300, 200))).astype(np.uint8)[..., None]
    assert not digital.nacida_digital(img)
    monkeypatch.setattr(digital, "PAPEL_GRANO_MAX", 9.0)         # sin la señal, el marco plano la haría pasar por digital
    assert digital.nacida_digital(img)


def test_diapositiva_negra_con_logo_claro_sigue_siendo_digital():
    img = np.zeros((600, 450, 3), np.uint8)
    cv2.circle(img, (225, 300), 90, (240, 240, 240), -1)
    assert digital.nacida_digital(img)


# ---- página mixta: escaneo oscuro pegado ----
def _pagina_con(parche: np.ndarray) -> np.ndarray:
    pag = np.full((1000, 700, 3), 255, np.uint8)
    cv2.putText(pag, "TITULO DIGITAL", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    pag[300:300 + parche.shape[0], 150:150 + parche.shape[1]] = parche
    return pag


def _escaneo_oscuro(gris=40, sigma=1.2, seed=0):
    rng = np.random.default_rng(seed)
    base = np.full((450, 400), gris, np.float32)
    _texto(base, "ACTA 202600000926", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (gris + 40,), 2)
    ruido = rng.normal(0, sigma, base.shape)
    g = np.clip(base + ruido, 0, 255).astype(np.uint8)
    return cv2.merge([g, g, g])


def test_escaneo_oscuro_pegado_se_detecta_como_region():
    pag = _pagina_con(_escaneo_oscuro())
    assert digital.nacida_digital(pag)
    reg = digital.region_ilegible(pag)
    assert reg is not None
    dentro = reg[300:750, 150:550].mean()
    fuera = reg[:250].mean()
    assert dentro > 0.9 and fuera == 0


def test_foto_en_color_pegada_no_es_region():
    rng = np.random.default_rng(1)
    foto = np.clip(rng.normal(60, 3, (450, 400, 3)) + np.array([30, 0, -30]), 0, 255).astype(np.uint8)   # oscura pero con croma
    assert digital.region_ilegible(_pagina_con(foto)) is None


def test_captura_oscura_plana_sin_grano_no_es_region():
    assert digital.region_ilegible(_pagina_con(np.full((450, 400, 3), 30, np.uint8))) is None


def test_escaneo_claro_pegado_no_es_region():
    assert digital.region_ilegible(_pagina_con(_escaneo_oscuro(gris=235))) is None


def test_pagina_digital_sin_nada_oscuro_no_tiene_region():
    assert digital.region_ilegible(_infografia()) is None


def test_vista_de_pagina_mixta_pega_la_corregida_solo_en_la_region(monkeypatch):
    pag = _pagina_con(_escaneo_oscuro(gris=30))
    res = {}
    for valor in ("0", "1"):
        monkeypatch.setenv("LEGERE_VISTA_MIXTA", valor)
        vista = {}
        diag = diagnostico.diagnosticar(pag)
        corr, tr = recetas.corregir(pag, diag, vista=vista)
        res[valor] = (corr, vista, diag, tr)
    assert np.array_equal(res["0"][0], res["1"][0])            # la imagen del OCR no cambia
    assert not res["0"][2].get("vista_mixta") and res["1"][2].get("vista_mixta")
    v0, v1 = res["0"][1]["color"], res["1"][1]["color"]
    assert v0.shape == v1.shape
    assert np.array_equal(v0[:200], v1[:200])                  # fuera de la región, el original


def test_degradado_gris_suave_pegado_no_es_region():
    deg = np.tile(np.linspace(5, 120, 400, dtype=np.float32), (450, 1)).astype(np.uint8)
    assert digital.region_ilegible(_pagina_con(cv2.merge([deg, deg, deg]))) is None

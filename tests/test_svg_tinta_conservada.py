"""El calco conserva la tinta: ni polígonos más gordos que el trazo ni relleno más pálido que el escaneo."""
import cv2
import numpy as np

from legereocr.salidas import _calco, _vectorial as V
from legereocr.salidas._calco import trazar


def _escaneo(blur=1.0, tinta=20, papel=245, ruido=0.0):
    """Barras de 3 px y de 2 px sobre un papel con rejilla de celdas llena de texto: verdad = ``(img0 < mitad)``."""
    img = np.full((240, 400, 3), papel, np.uint8)
    for k in range(12):
        cv2.rectangle(img, (20 + 30 * k, 30), (22 + 30 * k, 200), (tinta,) * 3, -1)
        cv2.rectangle(img, (30 + 30 * k, 210), (31 + 30 * k, 230), (tinta,) * 3, -1)
    verdad = (img[:, :, 0] < (papel + tinta) / 2)
    img = cv2.GaussianBlur(img, (0, 0), blur)
    if ruido:
        img = np.clip(img + np.random.default_rng(3).normal(0, ruido, img.shape), 0, 255).astype(np.uint8)
    return img, verdad


def _area_poligonos(calco):
    ext = [i for i, p in enumerate(calco.padres) if p < 0]
    hue = [i for i, p in enumerate(calco.padres) if p >= 0]
    a = lambda i: abs(cv2.contourArea(V._poligono(calco.contornos[i]).astype(np.float32)))   # noqa: E731
    return sum(a(i) for i in ext) - sum(a(i) for i in hue)


def test_poligonos_no_salen_mas_gordos_que_la_tinta(monkeypatch):
    img, verdad = _escaneo()
    monkeypatch.setattr(_calco, "PCT_TINTA_CALCO", 1.5)
    antes = _area_poligonos(trazar(img, tol=0.1, ibp=0)) / verdad.sum()
    monkeypatch.setattr(_calco, "PCT_TINTA_CALCO", 0.1)
    despues = _area_poligonos(trazar(img, tol=0.1, ibp=0)) / verdad.sum()
    assert abs(despues - 1.0) <= abs(antes - 1.0) + 1e-6
    assert 0.85 <= despues <= 1.12


def test_relleno_conserva_la_tinta_del_escaneo(monkeypatch):
    img, _ = _escaneo(blur=1.2, tinta=25)
    calco = trazar(img, tol=0.1, ibp=0)
    gris = img[:, :, 0].astype(np.float32)
    papel = float(np.median(gris))
    tinta_esc = float((papel - gris).clip(0).sum())

    def tinta_svg():
        grupos = V._agrupar(img, calco, "medido", 20.0)
        total = 0.0
        for col, idx in grupos:
            ext = sum(abs(cv2.contourArea(V._poligono(calco.contornos[i]).astype(np.float32))) for i in idx)
            hue = sum(abs(cv2.contourArea(V._poligono(calco.contornos[j]).astype(np.float32)))
                      for j, p in enumerate(calco.padres) if p in idx)
            total += (papel - float(np.mean(col))) * (ext - hue)
        return total / tinta_esc

    monkeypatch.setattr(V, "TINTA_CONSERVADA", False)
    antes = tinta_svg()
    monkeypatch.setattr(V, "TINTA_CONSERVADA", True)
    despues = tinta_svg()
    assert despues > antes + 0.03
    assert 0.9 <= despues <= 1.15


def test_el_relleno_conservado_no_pierde_el_tono():
    img = np.full((120, 200, 3), 238, np.uint8)
    cv2.line(img, (20, 20), (180, 100), (60, 60, 200), 3, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    calco = trazar(img, tol=0.1, ibp=0)
    col = V._agrupar(img, calco, "medido", None)[0][0]
    b, g, r = col
    assert r - b >= 60 and r > 100

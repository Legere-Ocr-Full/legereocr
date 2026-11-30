"""Tipografia rapida: los mapas por franjas, las sumas vectorizadas y el color en lote dan lo mismo que calcular sobre la
pagina entera y caja por caja. Todo sintetico, sin modelos."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from legereocr.salidas import tipografia as tp
from legereocr.salidas.maqueta import _tinta


def _pagina():
    """Pagina de 900x700 con dos columnas de renglones (una en azul) y un hueco grande entre ellas."""
    img = np.full((900, 700, 3), 245, np.uint8)
    cajas = []
    textos = ["Hola mundo AIA", "Resultado final", "tabla de datos", "Informe anual"]
    for col, x in enumerate((30, 420)):
        for r, y in enumerate((80, 150, 220, 600, 680)):
            t = textos[(r + col) % len(textos)]
            color = (200, 40, 30) if col == 1 and r % 2 == 0 else (20, 20, 20)
            cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3, cv2.LINE_AA)
            (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
            cajas.append(((x, y - h - 4, x + w, y + 8), t))
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    rng = np.random.default_rng(1)
    img = np.clip(img.astype(np.int16) + rng.integers(-4, 5, img.shape), 0, 255).astype(np.uint8)
    return img, cajas


def test_franjas_dan_lo_mismo_que_la_pagina_entera():
    img, cajas = _pagina()
    b = _tinta(img)
    entera = tp.Medidor(img, b, tam_ref=30.0)
    franjas = tp.Medidor(img, b, tam_ref=30.0)
    franjas.preparar([c for c, _t in cajas])
    assert len(franjas._bandas) >= 3                      # hay huecos entre renglones lejanos y entre columnas
    for c, t in cajas:
        assert franjas.trazo(c) == pytest.approx(entera.trazo(c), rel=1e-9)
        assert franjas.inclinacion(c) == pytest.approx(entera.inclinacion(c), rel=1e-6)
        ie, de = entera.inclinacion_texto(c, t)
        i2, d2 = franjas.inclinacion_texto(c, t)
        assert (i2 is None) == (ie is None) and d2 == pytest.approx(de, rel=1e-6)
        if ie is not None:
            assert i2 == pytest.approx(ie, rel=1e-6)
        np.testing.assert_allclose(franjas.histograma(c), entera.histograma(c), rtol=1e-5)
        np.testing.assert_allclose(franjas.absorcion(c), entera.absorcion(c), rtol=1e-6)


def test_inclinacion_texto_igual_al_reparto_letra_por_letra():
    """Referencia directa: una suma por columna de letra sobre los mapas de la pagina entera."""
    img, cajas = _pagina()
    med = tp.Medidor(img, _tinta(img), tam_ref=30.0)
    for c, t in cajas:
        med.trazo(c)                                       # fuerza la franja
        b, _ci = med._ubicar(c)
        tabla = tp._ancho_helv()
        anchos = [float(tabla[ord(ch) - 32]) for ch in t]
        total = sum(anchos)
        x0, y0, x1, y1 = c
        num = den = acum = 0.0
        for ch, w in zip(t, anchos):
            a = x0 + (x1 - x0) * acum / total
            acum += w
            bb = x0 + (x1 - x0) * acum / total
            if ch.isalpha() and ch not in tp.LETRAS_DIAGONALES:
                caja = (a - b.ox, y0 - b.oy, bb - b.ox, y1 - b.oy)
                num += tp._suma(b.sel_num, caja)
                den += tp._suma(b.sel_den, caja)
        esperado = (num / den if den >= 2000.0 else None)
        i, d = med.inclinacion_texto(c, t)
        assert d == pytest.approx(den, rel=1e-6)
        assert (i is None) == (esperado is None)
        if esperado is not None:
            assert i == pytest.approx(esperado, rel=1e-6)


def test_histograma_suma_es_la_suma_de_los_histogramas():
    img, cajas = _pagina()
    med = tp.Medidor(img, _tinta(img), tam_ref=30.0)
    cs = [c for c, _t in cajas] + [(0, 0, 4, 4)]           # una caja diminuta no aporta
    med.preparar(cs)
    esperado = np.zeros(8)
    n = 0
    for c in cs:
        h = med.histograma(c)
        if h is not None:
            esperado += h
            n += 1
    total, m = med.histograma_suma(cs, trozo=3)
    assert m == n
    np.testing.assert_allclose(total, esperado, rtol=2e-3)


def test_absorcion_en_lote_igual_a_la_formula_de_referencia():
    img, cajas = _pagina()
    med = tp.Medidor(img, _tinta(img), tam_ref=30.0)
    fondo = cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    lote = med.absorcion_lote([c for c, _t in cajas] + [(5, 5, 7, 7)], trozo=4)
    assert lote[-1] is None
    for (c, _t), v in zip(cajas, lote):
        x0, y0, x1, y1 = (int(round(q)) for q in c)
        pix = img[y0:y1, x0:x1].astype(np.float32)
        a = np.clip(1.0 - pix / np.maximum(fondo[y0:y1, x0:x1].astype(np.float32), 1.0), 0.0, 1.0).reshape(-1, 3)
        lum = a.mean(axis=1)
        k = max(8, int(lum.size * 0.12))
        ref = a[np.argpartition(lum, -k)[-k:]].mean(axis=0)
        if float(ref.max()) < 0.12:
            assert v is None
        else:
            np.testing.assert_allclose(v, ref, atol=2e-3)


def test_tinta_y_fondo_entrega_la_misma_mascara_que_maqueta():
    img, _cajas = _pagina()
    b, fondo = tp._tinta_y_fondo(img)
    assert np.array_equal(b, _tinta(img))
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert np.array_equal(fondo, cv2.morphologyEx(gris, cv2.MORPH_CLOSE,
                                                   cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))))
    assert np.array_equal(tp._tinta_y_fondo(gris)[0], _tinta(gris))


def test_medidor_con_fondo_dado_mide_igual():
    img, cajas = _pagina()
    b, fondo = tp._tinta_y_fondo(img)
    a = tp.Medidor(img, b, tam_ref=30.0)
    c2 = tp.Medidor(img, b, tam_ref=30.0, fondo=fondo)
    for c, _t in cajas:
        assert a.trazo(c) == c2.trazo(c)


def test_pagina_en_gris_y_sin_mascara():
    img, cajas = _pagina()
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    med = tp.Medidor(gris, None, tam_ref=30.0)
    assert med.absorcion(cajas[0][0]) is None               # sin color no hay absorcion
    assert med.trazo(cajas[0][0]) is not None

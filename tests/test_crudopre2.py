"""Segunda vuelta de crudopre: compuerta de viñeteo (foto), rayas diagonales fuera del estimador de inclinación y
fondo del aplanado que no baja del de un desenfoque corto. Imágenes sintéticas."""
from __future__ import annotations

import cv2
import numpy as np

from legereocr.pre import foto, geometria, recetas


def _pagina_texto(alto=600, ancho=450):
    img = np.full((alto, ancho), 240, np.uint8)
    for y in range(40, alto - 40, 22):
        cv2.putText(img, "texto de prueba renglon", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 20, 1, cv2.LINE_AA)
    return img


def test_vineta_se_trata_como_escaneo(monkeypatch):
    g = _pagina_texto(900, 700).astype(np.float32)
    yy, xx = np.mgrid[:900, :700]
    r = np.hypot((yy - 450) / 450.0, (xx - 350) / 350.0)
    g *= np.clip(1.25 - 0.9 * r ** 2, 0.15, 1.0)
    bgr = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    monkeypatch.setenv("LEGERE_FOTO_VINETA", "0")
    sin = foto.detectar_foto(bgr)
    monkeypatch.delenv("LEGERE_FOTO_VINETA")
    con = foto.detectar_foto(bgr)
    if sin["foto"]:                       # si la segmentación la toma por foto, la compuerta debe apagarla
        assert not con["foto"] and con.get("foto_vineta")
    else:
        assert not con["foto"]


def test_foto_real_con_borde_recto_sigue_siendo_foto():
    img = np.full((400, 600, 3), (60, 90, 120), np.uint8)             # mesa
    pag = _pagina_texto(300, 420)
    img[50:350, 90:510] = cv2.cvtColor(pag, cv2.COLOR_GRAY2BGR)
    assert foto.detectar_foto(img)["foto"] is True


def test_raya_diagonal_no_cambia_el_angulo(monkeypatch):
    g = _pagina_texto(900, 700)
    cv2.line(g, (560, 0), (140, 899), 10, 2)                          # pliegue a ~65° de la horizontal
    monkeypatch.delenv("LEGERE_SKEW_PLIEGUE", raising=False)      # por defecto apagado (opt-in)
    sin = geometria.estimar_skew(g)
    monkeypatch.setenv("LEGERE_SKEW_PLIEGUE", "1")
    con = geometria.estimar_skew(g)
    assert abs(con) <= abs(sin) + 1e-6 and abs(con) < 0.5


def test_sin_raya_el_estimador_es_el_mismo(monkeypatch):
    g = _pagina_texto(900, 700)
    monkeypatch.delenv("LEGERE_SKEW_PLIEGUE", raising=False)
    sin = geometria.estimar_skew(g)
    monkeypatch.setenv("LEGERE_SKEW_PLIEGUE", "1")
    assert geometria.estimar_skew(g) == sin


def test_aplanar_borde_no_oscurece_una_pagina_uniforme(monkeypatch):
    img = cv2.cvtColor(_pagina_texto(), cv2.COLOR_GRAY2BGR)
    monkeypatch.setenv("LEGERE_APLANAR_BORDE", "0")
    a = recetas.aplanar_fondo(img)
    monkeypatch.delenv("LEGERE_APLANAR_BORDE")
    b = recetas.aplanar_fondo(img)
    assert np.abs(a.astype(int) - b.astype(int)).mean() < 2.0


def test_aplanar_borde_conserva_el_papel_iluminado_junto_a_una_sombra_dura():
    g = np.full((400, 400), 230, np.uint8)
    cv2.putText(g, "ABC", (250, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 30, 3)
    g[:, :200] = (g[:, :200] * 0.35).astype(np.uint8)                  # sombra dura en la mitad izquierda
    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    tinta = recetas.aplanar_fondo(img)[20:70, 250:340, 0]
    assert int(tinta.min()) < 150


def test_aplanar_borde_no_toca_una_pagina_con_luz_casi_pareja(monkeypatch):
    g = _pagina_texto(400, 400)
    g = (g.astype(np.float32) * np.linspace(0.93, 1.0, 400, dtype=np.float32)[None, :]).astype(np.uint8)   # degradado suave
    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    monkeypatch.setenv("LEGERE_APLANAR_BORDE", "0")
    sin = recetas.aplanar_fondo(img)
    monkeypatch.delenv("LEGERE_APLANAR_BORDE")
    assert np.array_equal(recetas.aplanar_fondo(img), sin)       # la compuerta del piso no dispara: mismo resultado


def test_aplanar_borde_actua_con_una_sombra_dura(monkeypatch):
    g = np.full((400, 400), 230, np.uint8)
    cv2.putText(g, "ABC", (250, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 30, 3)
    g[:, :200] = (g[:, :200] * 0.35).astype(np.uint8)
    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    monkeypatch.setenv("LEGERE_APLANAR_BORDE", "0")
    sin = recetas.aplanar_fondo(img)
    monkeypatch.delenv("LEGERE_APLANAR_BORDE")
    assert not np.array_equal(recetas.aplanar_fondo(img), sin)

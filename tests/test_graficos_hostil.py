"""Entrada hostil al lector de gráficos: ruido y tramas no cuestan segundos de más ni lanzan."""
from __future__ import annotations

import time

import numpy as np

from legereocr.graficos import leer_grafico
from legereocr.graficos.prep import inclinacion


def test_ruido_binario_no_pasa_por_hough():
    rng = np.random.default_rng(40201)
    img = rng.integers(0, 2, (1500, 1500, 3), dtype=np.uint8) * 255
    t0 = time.perf_counter()
    assert inclinacion(img) == 0.0
    assert time.perf_counter() - t0 < 2.0


def test_trama_densa_devuelve_desconocido_sin_valores():
    tablero = (((np.indices((1200, 1200)).sum(0) // 8) % 2) * 255).astype(np.uint8)[:, :, None].repeat(3, 2)
    g = leer_grafico(tablero, [])
    assert g.tabla(True) == []


def test_imagenes_degeneradas():
    for forma in [(1, 1, 3), (1, 5000, 3), (5000, 1, 3), (39, 3000, 3)]:
        assert leer_grafico(np.full(forma, 127, np.uint8), []).tabla(True) == []


def test_recta_inclinada_sigue_midiendose():
    img = np.full((600, 800, 3), 255, np.uint8)
    import cv2
    cv2.line(img, (50, 100), (750, 112), (0, 0, 0), 3)
    assert 0.5 < abs(inclinacion(img)) < 2.0


def _pastel(porcentajes, colores):
    import cv2
    img = np.full((700, 700, 3), 255, np.uint8)
    ang = -90.0
    for p, c in zip(porcentajes, colores):
        d = 360.0 * p / 100.0
        cv2.ellipse(img, (350, 350), (280, 280), 0, ang, ang + d, c, -1, cv2.LINE_AA)
        ang += d
    return img


def test_sector_muy_fino_sin_impreso_sale_dudoso():
    img = _pastel([40, 35, 23.2, 1.8], [(200, 80, 30), (60, 160, 60), (40, 60, 200), (0, 200, 220)])
    g = leer_grafico(img, [])
    fino = [v for v in g.valores if v.valor < 2.0]
    assert all(v.dudoso for v in fino)
    assert len([v for v in g.tabla() if v[2] < 2.0]) == 0


def test_sector_normal_sin_impreso_sigue_emitiendose():
    img = _pastel([40, 35, 25], [(200, 80, 30), (60, 160, 60), (40, 60, 200)])
    g = leer_grafico(img, [])
    assert g.tipo == "sectores"
    assert sorted(round(v[2]) for v in g.tabla()) == [25, 35, 40]


def test_api_leer_grafico_acepta_gris_y_bgra(tmp_path, monkeypatch):
    from legereocr import Legere

    vistas = []
    with Legere(perfil="minimo", modelos_dir=str(tmp_path / "sin_modelos")) as leg:
        monkeypatch.setattr(Legere, "_ocr_recorte_grafico", lambda self, img: vistas.append(img.shape) or [])
        base = np.full((200, 300), 255, np.uint8)
        for entrada in (base, np.dstack([base, base, base, base])):
            assert leg.leer_grafico(entrada).tabla(True) == []
    assert vistas == [(200, 300, 3), (200, 300, 3)]


def test_caja_fuera_de_la_imagen_no_lee_el_resto():
    img = np.full((600, 800, 3), 255, np.uint8)
    img[200:500, 100:700] = (200, 80, 30)
    for caja in [(-500, -500, -10, -10), (0, 0, float("nan"), 100), (5000, 5000, 6000, 6000), (900, 900, 300, 300)]:
        g = leer_grafico(img, [], caja=caja)
        assert g.tabla(True) == []
        assert g.caja[2] <= 800 and g.caja[3] <= 600 or g.avisos

"""Niveles de tinta y papel (``pre.niveles``) y su receta. Sintético, sin modelos."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr import pre
from legereocr.pre import niveles


def _pagina(ancho=1400, alto=1000, fondo=240, tinta=30):
    img = Image.new("L", (ancho, alto), fondo)
    dibujo = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype("arialbd.ttf", 38)
    except OSError:
        fuente = ImageFont.load_default(38)
    for i, y in enumerate(range(60, alto - 80, 52)):
        dibujo.text((70, y), f"Linea de prueba numero {i} con texto sintetico de relleno", fill=tinta, font=fuente)
    return np.asarray(img)


def _con_niveles(pagina, papel, tinta):
    return (tinta + (papel - tinta) * pagina.astype(np.float32) / 255.0).round().astype(np.uint8)


@pytest.fixture(scope="module")
def base():
    return _pagina()


def test_pagina_lavada_recupera_negro_y_blanco(base):
    lavada = _con_niveles(base, 245.0, 215.0)
    salida = niveles.niveles_por_zona(lavada)
    p1, p99 = np.percentile(salida, (1.0, 99.0))
    assert p1 <= 30 and p99 >= 250
    assert salida.shape == lavada.shape and salida.dtype == np.uint8


def test_sombra_en_gradiente_queda_plana_y_la_tinta_negra(base):
    rampa = np.linspace(0.35, 1.0, base.shape[1], dtype=np.float32)[None, :]
    sombra = (_con_niveles(base, 240.0, 30.0).astype(np.float32) * rampa).astype(np.uint8)
    salida = niveles.niveles_por_zona(sombra)
    izq, der = salida[:, 70:300], salida[:, 800:1000]
    # el papel de la zona oscura sube al mismo blanco que el de la clara y la tinta de ambas queda negra
    assert abs(float(np.percentile(izq, 90)) - float(np.percentile(der, 90))) < 12
    assert float(np.percentile(izq, 1)) < 60 and float(np.percentile(der, 1)) < 60


def test_pagina_oscura_en_color_conserva_forma_y_no_muta(base):
    color = cv2.cvtColor(_con_niveles(base, 90.0, 12.0), cv2.COLOR_GRAY2BGR)
    copia = color.copy()
    salida = niveles.niveles_por_zona(color)
    assert salida.shape == color.shape
    assert np.array_equal(color, copia)
    assert float(np.percentile(salida, 90)) > 230


def test_pagina_sin_tinta_sale_intacta():
    en_blanco = np.full((600, 800), 238, np.uint8)
    assert niveles.niveles_por_zona(en_blanco) is en_blanco


def test_pagina_ya_a_plena_escala_sale_intacta():
    perfecta = _pagina(fondo=255, tinta=0)
    assert niveles.niveles_por_zona(perfecta) is perfecta


def test_receta_niveles_zona_es_el_defecto_y_se_apaga(base, monkeypatch):
    lavada = _con_niveles(base, 245.0, 225.0)
    diag = pre.diagnosticar(lavada)
    assert diag["bajo_contraste"]
    monkeypatch.setenv("LEGERE_NIVELES_ZONA", "0")
    sin, _ = pre.corregir(lavada, dict(diag))
    monkeypatch.delenv("LEGERE_NIVELES_ZONA", raising=False)
    con, _ = pre.corregir(lavada, dict(diag))
    assert np.percentile(con, 1) <= np.percentile(sin, 1)
    assert np.percentile(con, 99) >= 250
    assert not np.array_equal(con, sin)


def test_tinta_tenue_se_distingue_de_la_pagina_en_blanco_con_ruido(base):
    rng = np.random.RandomState(5)
    tenue = np.clip(_con_niveles(base, 240.0, 228.0) + rng.normal(0, 0.5, base.shape), 0, 255).astype(np.uint8)
    en_blanco = np.clip(240 + rng.normal(0, 4.0, base.shape), 0, 255).astype(np.uint8)
    assert pre.diagnosticar(tenue)["tinta_tenue"]
    assert not pre.diagnosticar(en_blanco)["tinta_tenue"]
    assert not pre.diagnosticar(base)["tinta_tenue"]


def test_tinta_tenue_se_recupera_con_niveles(base):
    rng = np.random.RandomState(6)
    tenue = np.clip(_con_niveles(base, 240.0, 228.0) + rng.normal(0, 0.5, base.shape), 0, 255).astype(np.uint8)
    salida, _ = pre.corregir(tenue, pre.diagnosticar(tenue))
    assert np.percentile(salida, 1) < 80 and np.percentile(salida, 99) > 240


def test_receta_niveles_zona_deja_la_limpia_intacta(base):
    limpia = _con_niveles(base, 252.0, 20.0)
    diag = pre.diagnosticar(limpia)
    salida, _ = pre.corregir(limpia, dict(diag))
    assert np.array_equal(salida, limpia)


def _sombra_con_tinta(base, papel, tinta):
    rampa = np.linspace(0.45, 1.0, base.shape[1], dtype=np.float32)[None, :]
    return (_con_niveles(base, papel, tinta).astype(np.float32) * rampa).astype(np.uint8)


def test_tras_aplanado_estira_la_tinta_tenue(base):
    from legereocr.pre import recetas
    plana = recetas.aplanar_fondo(_sombra_con_tinta(base, 250.0, 205.0))
    assert float(np.percentile(plana, 1)) > 150              # el aplanado deja la tinta casi tan clara como el papel
    salida = niveles.niveles_tras_aplanado(plana)
    assert float(np.percentile(salida, 1)) < 80 and float(np.percentile(salida, 99)) >= 250


def test_tras_aplanado_deja_intacta_la_pagina_sana(base):
    from legereocr.pre import recetas
    plana = recetas.aplanar_fondo(_sombra_con_tinta(base, 240.0, 30.0))
    assert niveles.niveles_tras_aplanado(plana) is plana

def test_tras_aplanado_en_foto_exige_razon_tinta_papel(base):
    """Una foto con tinta mediana 130 sobre papel 250 (razón 0.52: desenfoque, no tinta lavada) queda intacta;
    la tinta lavada de verdad (razón 0.87) se estira igual que fuera de una foto."""
    from legereocr.pre import recetas
    media = recetas.aplanar_fondo(_sombra_con_tinta(base, 250.0, 130.0))
    assert niveles.niveles_tras_aplanado(media) is not media                       # sin la razón, la regla de 100 dispara
    assert niveles.niveles_tras_aplanado(media, razon_min=niveles.RAZON_TINTA_FOTO) is media
    lavada = recetas.aplanar_fondo(_sombra_con_tinta(base, 250.0, 205.0))
    assert niveles.niveles_tras_aplanado(lavada, razon_min=niveles.RAZON_TINTA_FOTO) is not lavada


def test_receta_sombra_con_tinta_tenue_ya_no_pierde_contraste(base, monkeypatch):
    from legereocr.pre import recetas
    img = _sombra_con_tinta(base, 250.0, 205.0)
    diag = {"iluminacion_desigual": True, "borrosa": False}
    monkeypatch.setenv("LEGERE_NIVELES_ZONA", "2")
    con, _ = recetas.corregir(img.copy(), dict(diag))
    monkeypatch.setenv("LEGERE_NIVELES_ZONA", "0")
    sin, _ = recetas.corregir(img.copy(), dict(diag))
    assert float(np.percentile(con, 1)) < 80 < 150 < float(np.percentile(sin, 1))

"""Tests del módulo pre: diagnóstico, recetas y geometría sobre imágenes sintéticas.

Las fixtures se generan con PIL (texto legal en español renderizado) y numpy;
no se usa ningún documento real. Cada caso degradado se deriva de la misma
página limpia para aislar el defecto que se mide.
"""

import time

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr.pre import (
    afilar,
    aplanar_fondo,
    clahe,
    corregir,
    diagnosticar,
    estimar_skew,
    gamma_adaptativo,
    quitar_ruido,
    rotar_sin_recorte,
)
from legereocr.pre import diagnostico as diag_mod
from legereocr.tipos import Transformacion

FRASES = [
    "CONTRATO DE PRESTACIÓN DE SERVICIOS No 123 DE 2026",
    "Entre los suscritos a saber, la entidad contratante y el",
    "contratista, se celebra el presente contrato que se regirá",
    "por las siguientes cláusulas: PRIMERA. Objeto: el contratista",
    "se obliga a prestar sus servicios profesionales de manera",
    "autónoma e independiente, conforme a los estudios previos.",
    "SEGUNDA. Valor y forma de pago: el valor del contrato será",
    "la suma de TREINTA MILLONES DE PESOS ($30.000.000) M/CTE,",
    "pagaderos en mensualidades vencidas previa presentación del",
    "informe de actividades y certificación de cumplimiento.",
    "TERCERA. Plazo: el plazo de ejecución será de seis (6) meses",
    "contados a partir de la suscripción del acta de inicio.",
    "CUARTA. Obligaciones del contratista: cumplir el objeto del",
    "contrato con plena autonomía técnica y administrativa,",
    "presentar informes mensuales y acatar las instrucciones del",
    "supervisor designado por la entidad contratante.",
    "QUINTA. Supervisión: la supervisión del presente contrato",
    "será ejercida por el jefe de la oficina correspondiente.",
    "SEXTA. Garantías: el contratista constituirá garantía única",
    "de cumplimiento equivalente al diez por ciento (10%).",
]


def _imagen_documento(ancho=1600, alto=1200, fondo=235, tinta=30):
    """Página sintética de contrato: texto denso en negrita sobre papel gris claro."""
    img = Image.new("L", (ancho, alto), fondo)
    dibujo = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype("arialbd.ttf", 42)
    except OSError:
        fuente = ImageFont.load_default(42)
    y, i = 60, 0
    while y < alto - 100:
        dibujo.text((80, y), FRASES[i % len(FRASES)], fill=tinta, font=fuente)
        y += 56
        i += 1
    return np.asarray(img)


def _std_fondo(img):
    """Dispersión del fondo de iluminación, medida con una técnica independiente
    de la del módulo (dilatación fuerte + blur sobre miniatura fija)."""
    gris = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    chico = cv2.resize(gris, (200, 150), interpolation=cv2.INTER_AREA)
    chico = cv2.dilate(chico, np.ones((5, 5), np.uint8))
    return float(cv2.GaussianBlur(chico, (0, 0), 12).std())


@pytest.fixture(scope="module")
def base():
    return _imagen_documento()


@pytest.fixture(scope="module")
def casos(base):
    """Variantes degradadas de la misma página, una por defecto del diseño (docs/DISENO.md)."""
    rng = np.random.RandomState(7)
    rampa = np.linspace(0.5, 1.0, base.shape[1], dtype=np.float32)[None, :]
    rampa_suave = np.linspace(0.90, 1.0, base.shape[1], dtype=np.float32)[None, :]
    return {
        "limpia": base,
        "oscura": (base.astype(np.float32) * 0.4).astype(np.uint8),
        "lavada": (255.0 - (255.0 - base.astype(np.float32)) * 0.25).astype(np.uint8),
        "borrosa": cv2.GaussianBlur(base, (0, 0), 2.2),
        "ruidosa": np.clip(
            base.astype(np.float32) + rng.normal(0.0, 18.0, base.shape), 0, 255
        ).astype(np.uint8),
        "gradiente": (base.astype(np.float32) * rampa).astype(np.uint8),
        "gradiente_suave": (base.astype(np.float32) * rampa_suave).astype(np.uint8),
        "rotada": rotar_sin_recorte(base, 3.0),
    }


# ------------------------------- diagnóstico -------------------------------

def test_diagnostico_limpia_sin_banderas(casos):
    diag = diagnosticar(casos["limpia"])
    banderas = ["oscura", "lavada", "bajo_contraste", "borrosa", "ruidosa", "iluminacion_desigual"]
    assert all(diag[b] is False for b in banderas), diag
    assert abs(diag["skew_estimado_grados"]) <= 0.4
    for clave in ("brillo_medio", "contraste", "nitidez", "ruido", "sombra"):
        assert isinstance(diag[clave], float)


@pytest.mark.parametrize(
    "caso, encendidas, apagadas",
    [
        # oscura ×0.4 también baja la desviación estándar: bajo_contraste es físico
        ("oscura", ["oscura", "bajo_contraste"], ["lavada", "borrosa", "ruidosa", "iluminacion_desigual"]),
        ("lavada", ["lavada", "bajo_contraste"], ["oscura", "borrosa", "ruidosa", "iluminacion_desigual"]),
        ("borrosa", ["borrosa"], ["oscura", "lavada", "bajo_contraste", "ruidosa", "iluminacion_desigual"]),
        ("ruidosa", ["ruidosa"], ["oscura", "lavada", "bajo_contraste", "borrosa", "iluminacion_desigual"]),
        ("gradiente", ["iluminacion_desigual"], ["oscura", "lavada", "bajo_contraste", "borrosa", "ruidosa"]),
    ],
)
def test_diagnostico_clasifica(casos, caso, encendidas, apagadas):
    diag = diagnosticar(casos[caso])
    for bandera in encendidas:
        assert diag[bandera] is True, f"{caso}: {bandera} debería encenderse ({diag})"
    for bandera in apagadas:
        assert diag[bandera] is False, f"{caso}: {bandera} debería estar apagada ({diag})"


def test_diagnostico_gris_y_bgr_coinciden(casos):
    bgr = cv2.cvtColor(casos["oscura"], cv2.COLOR_GRAY2BGR)
    d_gris, d_bgr = diagnosticar(casos["oscura"]), diagnosticar(bgr)
    assert d_gris["oscura"] and d_bgr["oscura"]
    assert abs(d_gris["brillo_medio"] - d_bgr["brillo_medio"]) < 1.5


def test_diagnostico_imagen_vacia():
    with pytest.raises(ValueError):
        diagnosticar(np.empty((0, 0), np.uint8))


def test_diagnostico_es_barato(casos):
    grande = cv2.resize(
        cv2.cvtColor(casos["limpia"], cv2.COLOR_GRAY2BGR), (2000, 1500),
        interpolation=cv2.INTER_CUBIC,
    )
    diagnosticar(grande)   # calentamiento
    inicio = time.perf_counter()
    for _ in range(3):
        diagnosticar(grande)
    por_imagen = (time.perf_counter() - inicio) * 1000 / 3
    # presupuesto del diseño (docs/DISENO.md) es <20 ms en la máquina de desarrollo; margen
    # amplio para no hacer flaky el test en hardware lento o cargado
    assert por_imagen < 150, f"diagnóstico tardó {por_imagen:.1f} ms"


# ----------------------------- regla de oro -------------------------------

def test_limpia_sale_intacta_bit_a_bit(casos):
    bgr = cv2.cvtColor(casos["limpia"], cv2.COLOR_GRAY2BGR)
    salida, transformacion = corregir(bgr, diagnosticar(bgr), nivel=1)
    assert np.array_equal(salida, bgr)
    assert salida.dtype == bgr.dtype and salida.shape == bgr.shape
    assert transformacion == Transformacion(rotacion=0, deskew_grados=0.0, escala=1.0)

    salida_gris, _ = corregir(casos["limpia"], diagnosticar(casos["limpia"]), nivel=1)
    assert np.array_equal(salida_gris, casos["limpia"])


def test_corregir_con_diag_vacio_no_toca(casos):
    salida, transformacion = corregir(casos["limpia"], {}, nivel=1)
    assert np.array_equal(salida, casos["limpia"])
    assert transformacion.deskew_grados == 0.0


# ------------------------------- recetas ----------------------------------

def test_oscura_recupera_brillo(casos, monkeypatch):
    monkeypatch.setenv("LEGERE_NIVELES_ZONA", "0")      # la gamma es de la receta anterior a los niveles por zona
    objetivo = 140.0
    directa = gamma_adaptativo(casos["oscura"], brillo_objetivo=objetivo)
    assert abs(float(directa.mean()) - objetivo) <= 5.0

    salida, _ = corregir(casos["oscura"], diagnosticar(casos["oscura"]), nivel=1)
    assert abs(float(salida.mean()) - objetivo) <= 20.0


def test_lavada_recupera_contraste(casos):
    lavada = casos["lavada"]
    salida, _ = corregir(lavada, diagnosticar(lavada), nivel=1)
    # el CLAHE multiplica el contraste; la gamma NO oscurece el papel
    assert float(salida.std()) > 1.2 * float(lavada.std())
    assert float(salida.mean()) >= 0.9 * float(lavada.mean())


def test_gamma_no_oscurece_el_papel(casos, monkeypatch):
    monkeypatch.setenv("LEGERE_NIVELES_ZONA", "0")
    lavada = casos["lavada"]
    diag = diagnosticar(lavada)
    con_gamma_sola = {**diag, "bajo_contraste": False, "borrosa": False}
    salida, _ = corregir(lavada, con_gamma_sola, nivel=1)
    assert np.array_equal(salida, lavada)      # lavada sin otra bandera: gamma omitida
    monkeypatch.setenv("LEGERE_GAMMA_OSCURECE", "1")
    oscurecida, _ = corregir(lavada, con_gamma_sola, nivel=1)
    assert float(oscurecida.mean()) < float(lavada.mean()) - 40.0   # kill-switch: vieja conducta


def _formulario_poca_tinta():
    """Formulario limpio: papel blanco, pocas líneas de texto negro y un logo en color."""
    img = Image.new("RGB", (1600, 1200), (255, 255, 255))
    dibujo = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype("arial.ttf", 44)
    except OSError:
        fuente = ImageFont.load_default(44)
    dibujo.rectangle((80, 60, 280, 140), fill=(32, 60, 198))     # logo azul (RGB)
    for i, frase in enumerate(FRASES[:4]):
        dibujo.text((80, 220 + 90 * i), frase, fill=(0, 0, 0), font=fuente)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def test_formulario_limpio_poca_tinta_sale_intacto():
    bgr = _formulario_poca_tinta()
    diag = diagnosticar(bgr)
    assert diag["contraste"] < 40.0      # la desviación global SÍ es baja: ese era el error
    banderas = ["oscura", "lavada", "bajo_contraste", "borrosa", "ruidosa", "iluminacion_desigual"]
    assert not any(diag[b] for b in banderas), diag
    salida, transformacion = corregir(bgr, diag, nivel=1)
    assert np.array_equal(salida, bgr)
    assert transformacion == Transformacion(rotacion=0, deskew_grados=0.0, escala=1.0)
    salida2, _ = corregir(bgr, diag, nivel=2)
    assert np.array_equal(salida2, bgr)


def test_pagina_en_blanco_no_enciende_bajo_contraste():
    blanca = np.full((600, 800), 250, np.uint8)
    assert diagnosticar(blanca)["bajo_contraste"] is False


def test_gradiente_aplana_fondo(casos):
    gradiente = casos["gradiente"]
    antes = _std_fondo(gradiente)
    salida, _ = corregir(gradiente, diagnosticar(gradiente), nivel=1)
    despues = _std_fondo(salida)
    assert despues < antes * 0.5, f"std fondo {antes:.1f} -> {despues:.1f}"
    assert diagnosticar(salida)["iluminacion_desigual"] is False

    directa = aplanar_fondo(gradiente)
    assert _std_fondo(directa) < antes * 0.5


def test_nivel2_aplana_sombra_moderada(casos):
    suave = casos["gradiente_suave"]
    diag = diagnosticar(suave)
    assert diag_mod.UMBRAL_SOMBRA_MODERADA < diag["sombra"] < diag_mod.UMBRAL_SOMBRA

    salida_n1, _ = corregir(suave, diag, nivel=1)
    assert np.array_equal(salida_n1, suave)   # nivel 1 respeta la regla de oro

    salida_n2, _ = corregir(suave, diag, nivel=2)
    assert diagnosticar(salida_n2)["sombra"] < diag["sombra"] * 0.5


def test_quitar_ruido_apaga_bandera(casos):
    salida, _ = corregir(casos["ruidosa"], diagnosticar(casos["ruidosa"]), nivel=1)
    assert diagnosticar(salida)["ruidosa"] is False
    assert diagnosticar(quitar_ruido(casos["ruidosa"], nivel=2))["ruido"] < 2.0


def test_afilar_y_clahe_mejoran_su_metrica(casos):
    assert (
        diagnosticar(afilar(casos["borrosa"], cantidad=0.8))["nitidez"]
        > diagnosticar(casos["borrosa"])["nitidez"]
    )
    assert float(clahe(casos["lavada"], clip=2.0).std()) > float(casos["lavada"].std())


def test_recetas_no_mutan_la_entrada(casos):
    original = casos["ruidosa"].copy()
    quitar_ruido(casos["ruidosa"], nivel=1)
    gamma_adaptativo(casos["ruidosa"])
    aplanar_fondo(casos["ruidosa"])
    afilar(casos["ruidosa"])
    clahe(casos["ruidosa"])
    assert np.array_equal(casos["ruidosa"], original)


# ------------------------------- geometría --------------------------------

def test_estimar_skew_3_grados(base):
    for grados in (3.0, -3.0):
        rotada = rotar_sin_recorte(base, grados)
        assert abs(estimar_skew(rotada) - grados) < 0.7


def test_estimar_skew_convencion_pil(base):
    # PIL rota antihorario con grados positivos: ancla el signo del convenio
    rotada = np.asarray(
        Image.fromarray(base).rotate(3, resample=Image.BICUBIC, expand=True, fillcolor=235)
    )
    assert abs(estimar_skew(rotada) - 3.0) < 0.7


def test_rotada_queda_enderezada(casos):
    diag = diagnosticar(casos["rotada"])
    assert abs(diag["skew_estimado_grados"] - 3.0) < 0.7

    salida, transformacion = corregir(casos["rotada"], diag, nivel=1)
    assert abs(estimar_skew(salida)) < 0.7
    assert transformacion.deskew_grados == pytest.approx(-diag["skew_estimado_grados"])
    assert transformacion.rotacion == 0
    assert transformacion.escala == 1.0


def test_estimar_skew_sin_evidencia():
    assert estimar_skew(np.full((1200, 1600), 235, np.uint8)) == 0.0
    assert estimar_skew(np.full((20, 20), 0, np.uint8)) == 0.0


def test_rotar_sin_recorte_expande_y_rellena_blanco(base):
    bgr = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    rotada = rotar_sin_recorte(bgr, 5.0)
    assert rotada.shape[0] > bgr.shape[0] and rotada.shape[1] > bgr.shape[1]
    assert tuple(rotada[0, 0]) == (255, 255, 255)
    assert tuple(rotada[-1, -1]) == (255, 255, 255)

    sin_giro = rotar_sin_recorte(bgr, 0.0)
    assert np.array_equal(sin_giro, bgr) and sin_giro is not bgr

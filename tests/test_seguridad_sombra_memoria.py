"""D-2 (seguridad, oct-2026): el aplanado de sombras no gasta ~73 B/px en páginas enormes.

Por debajo de ``PIXELES_ACOTADO`` el cálculo es el de siempre (byte a byte); por encima, el mapa de papel, el peso, la máscara y la
ganancia se calculan en una copia reducida y se aplican a la imagen completa por franjas. Ninguna prueba usa modelos."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from legereocr.pre import sombra_dura as sd


def _pagina(alto: int, ancho: int, escala: float = 0.7, color: bool = True, ruido: float = 0.0) -> np.ndarray:
    """Página sintética con texto y sombra (45 % de luz) en la mitad derecha."""
    rng = np.random.default_rng(7)
    g = np.full((alto, ancho), 235, np.uint8)
    paso = int(48 * escala) + 6
    for y in range(40, alto - 30, paso):
        for x in range(30, ancho - 150, int(200 * escala)):
            cv2.putText(g, "Texto %d" % (x % 97), (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, 20, 2)
    if ruido:
        g = np.clip(g + rng.normal(0, ruido, g.shape), 0, 255).astype(np.uint8)
    g[:, ancho // 2:] = (g[:, ancho // 2:] * 0.45).astype(np.uint8)
    if not color:
        return g
    return np.stack([g * 0.94, g * 0.97, g], axis=2).astype(np.uint8)       # papel cálido


def _referencia(img: np.ndarray, modo: str = "mascara", mediana: str = "auto") -> np.ndarray:
    """El aplanado de siempre (cuerpo de ``aplanar_morfologico`` antes de D-2), sobre las piezas públicas del módulo."""
    g = sd._gris(img)
    papel = np.maximum(sd.mapa_papel(g), 1.0)
    if modo == "global":
        ref, w = 255.0, np.ones_like(papel)
    else:
        w, ref = sd.peso_sombra(papel)
    if sd.SOLO_PAPEL and modo != "global":
        mp = sd.mascara_papel(img, papel, w, g, sd.altura_x(g))
        fuerte = w >= 0.5
        cobertura = float((mp[fuerte] >= 0.5).mean()) if fuerte.any() else 0.0
        if cobertura < sd.PAPEL_COBERTURA_MIN:
            return img.copy()
        w = w * mp
    ganancia = 1.0 + w * (np.clip(ref / papel, 1.0, sd.GANANCIA_MAX) - 1.0)
    gn = ganancia[:, :, None] if img.ndim == 3 else ganancia
    salida = np.clip(img.astype(np.float32) * gn, 0, 255).astype(np.uint8)
    if sd.CROMA == "ycc" and img.ndim == 3:
        salida = sd._croma_iluminado(img, salida, papel, w, ganancia, g)
    usar = mediana == "si" or (mediana == "auto" and sd.altura_x(g) >= sd.XH_MEDIANA)
    if usar and sd.GANANCIA_MEDIANA > 0 and float(ganancia.max()) > sd.GANANCIA_MEDIANA:
        zona = (ganancia > sd.GANANCIA_MEDIANA).astype(np.float32)
        zona = cv2.GaussianBlur(zona, (0, 0), 1.5) * (w > 0)
        zona = zona[:, :, None] if img.ndim == 3 else zona
        suave = cv2.medianBlur(salida, 3).astype(np.float32)
        salida = np.clip(salida * (1.0 - zona) + suave * zona + 0.5, 0, 255).astype(np.uint8)
    return salida


@pytest.fixture
def espia(monkeypatch):
    """Cuenta las llamadas al camino acotado."""
    llamadas = []
    original = sd._aplanar_acotado

    def envuelta(*a, **k):
        llamadas.append(1)
        return original(*a, **k)

    monkeypatch.setattr(sd, "_aplanar_acotado", envuelta)
    return llamadas


@pytest.mark.parametrize("escala,color", [(0.7, True), (1.3, True), (0.7, False)])
def test_pagina_pequena_identica_a_la_referencia(espia, escala, color):
    img = _pagina(700, 900, escala, color, ruido=3.0 if escala > 1 else 0.0)
    assert img.shape[0] * img.shape[1] < sd.PIXELES_ACOTADO
    info: dict = {}
    sal = sd.aplanar_morfologico(img, info=info)
    assert info.get("aplicado", True) is not False and not np.array_equal(sal, img)      # sí aplanó
    assert np.array_equal(sal, _referencia(img))
    assert np.array_equal(sd.aplanar_morfologico(img, modo="global"), _referencia(img, "global"))
    assert espia == []


def test_el_umbral_queda_sobre_los_bancos():
    """GT 172 llega a 9.7 Mpx y el banco de salidas a 27.3 Mpx: el camino de siempre debe cubrirlos (identidad medida página a página)."""
    assert sd.PIXELES_ACOTADO > 27_400_000
    assert sd.PIXELES_TRABAJO <= sd.PIXELES_ACOTADO


@pytest.mark.parametrize("escala,color,ruido", [(0.7, True, 0.0), (1.3, True, 3.0), (0.7, False, 0.0)])
def test_pagina_grande_usa_el_camino_acotado_y_se_parece(monkeypatch, espia, escala, color, ruido):
    img = _pagina(900, 1200, escala, color, ruido)
    ref = _referencia(img)
    monkeypatch.setattr(sd, "PIXELES_ACOTADO", 100_000)
    monkeypatch.setattr(sd, "PIXELES_TRABAJO", 300_000)
    monkeypatch.setattr(sd, "FRANJA_PX", 60_000)
    sal = sd.aplanar_morfologico(img)
    assert espia == [1]
    assert sal.shape == img.shape and sal.dtype == np.uint8
    d = np.abs(sal.astype(np.int16) - ref.astype(np.int16))
    assert d.mean() < 1.5, d.mean()
    assert np.percentile(d, 99.9) <= 40
    # lo que no es sombra queda intacto (la mitad izquierda iluminada)
    izq = slice(0, img.shape[1] // 2 - 40)
    assert np.array_equal(sal[:, izq], img[:, izq])
    # la sombra se aplanó: la mitad derecha ya no es 0.45 de la izquierda
    assert sal[:, img.shape[1] // 2 + 40:].mean() > 1.6 * img[:, img.shape[1] // 2 + 40:].mean()


@pytest.mark.parametrize("escala,ruido", [(0.7, 0.0), (1.3, 3.0)])
def test_sin_costuras_entre_franjas(monkeypatch, escala, ruido):
    """Con franjas de 8 filas de contexto el resultado no depende del alto de la franja: una sola franja = muchas."""
    img = _pagina(900, 1200, escala, True, ruido)
    monkeypatch.setattr(sd, "PIXELES_ACOTADO", 100_000)
    monkeypatch.setattr(sd, "PIXELES_TRABAJO", 300_000)
    monkeypatch.setattr(sd, "FRANJA_PX", 10 ** 9)
    una = sd.aplanar_morfologico(img)
    for franja in (60_000, 1_200 * 37):
        monkeypatch.setattr(sd, "FRANJA_PX", franja)
        assert np.array_equal(sd.aplanar_morfologico(img), una), franja


def test_ampliador_igual_a_cv2_resize():
    rng = np.random.default_rng(3)
    for forma, (h, w) in (((37, 53), (400, 530)), ((37, 53, 2), (401, 531)), ((9, 11), (9, 11))):
        a = rng.random(forma).astype(np.float32)
        total = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        amp = sd._Ampliador(a, h, w)
        trozos = np.concatenate([amp(y, min(h, y + 57)) for y in range(0, h, 57)])
        assert np.abs(trozos - total).max() < 1e-4


def test_sin_sombra_sobre_papel_devuelve_copia_en_el_camino_acotado(monkeypatch):
    """Una «sombra» sobre la mesa (sin papel) no se aplana en ningún camino: la salida es una copia de la entrada."""
    img = _pagina(900, 1200, 0.7, True)
    img[:, 600:] = (20, 40, 70)              # a la derecha no hay papel sino una mesa marrón lisa
    monkeypatch.setattr(sd, "PIXELES_ACOTADO", 100_000)
    monkeypatch.setattr(sd, "PIXELES_TRABAJO", 300_000)
    info: dict = {}
    sal = sd.aplanar_morfologico(img, info=info)
    assert info.get("aplicado") is False
    assert np.array_equal(sal, img) and sal is not img

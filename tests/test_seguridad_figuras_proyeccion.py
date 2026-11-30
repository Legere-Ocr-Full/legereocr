"""Auditoría de seguridad: guarda de cruce de figuras, regiones de layout no finitas y proyección de croma.

Cada prueba de ataque falla con el código anterior y pasa con el arreglo; las de uso legítimo muestran que la salida
normal no cambia. 
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from legereocr.tipos import Palabra


# ------------------------------------------------------------------ D3-1: guarda de cruce de la figura entera

def _palabras_cruce(n: int, extra: int) -> list[Palabra]:
    """``n`` palabras firmes cruzan el borde de arriba (y = 400) y ``n`` el de abajo (y = 2400) de una figura, cada una con su
    borde interior a otra altura y 80 % por fuera; ``extra`` palabras firmes más en el resto de la página (no cruzan)."""
    pals = []
    for i in range(n):
        x = 20 + i * 19.0
        h = 14 + (i % 5)
        pals.append(Palabra("abc", (x, 400 - 0.8 * h, x + 12, 400 + 0.25 * h + i * 0.05), 0.95))
        pals.append(Palabra("abc", (x, 2400 - 0.25 * h - i * 0.05, x + 12, 2400 + 0.8 * h), 0.95))
    for j in range(extra):
        x, y = 20 + (j % 100) * 31.0, 2600 + (j // 100) * 18.0
        pals.append(Palabra("abcd", (x, y, x + 25, y + 12), 0.95))
    return pals


def _recortar_contando(monkeypatch, pals):
    from legereocr.salidas import figuras_doc as fd
    llamadas = [0]
    original = fd._cruces

    def contar(*a, **k):
        llamadas[0] += 1
        return original(*a, **k)

    monkeypatch.setattr(fd, "_cruces", contar)
    nucleos = fd._renglones_firmes(pals, None)
    tinta = np.ones((2000, 3100), bool)
    t = time.perf_counter()
    r = fd._recortar_piezas((10.0, 400.0, 3110.0, 2400.0), nucleos, tinta, 10, 400)
    return r, llamadas[0], time.perf_counter() - t


def test_d3_1_guarda_de_cruce_tiene_presupuesto(monkeypatch):
    """Con n palabras cruzando cada borde a alturas distintas, la búsqueda de cortes visitaba ~n² rectángulos y en cada uno
    recorría todos los renglones firmes de la página (n = 160 con 3000 palabras más: 71 s por figura). Ahora gasta de un
    presupuesto y, agotado, abandona la figura (sale como con la figura entera apagada)."""
    from legereocr.salidas import figuras_doc as fd
    r, llamadas, s = _recortar_contando(monkeypatch, _palabras_cruce(100, 300))
    assert llamadas <= getattr(fd, "_CRUCE_NODOS_MAX", 500) + 2, llamadas      # antes: 4877
    assert r is None
    assert s < 10.0


def test_d3_1_guarda_de_cruce_legitima_sigue_cortando(monkeypatch):
    """Pocas palabras cortadas por el borde: el corte de siempre (no se abandona), con pocos rectángulos."""
    r, llamadas, _ = _recortar_contando(monkeypatch, _palabras_cruce(6, 50))
    assert r is not None and len(r) == 1
    x0, y0, x1, y1 = r[0]
    assert (x0, x1) == (10.0, 3110.0) and 400.0 < y0 < 420.0 and 2380.0 < y1 < 2400.0
    assert llamadas < 100


# ------------------------------------------------------------------ D3-2: región de layout no finita

def _pagina_con_figura():
    import cv2
    from legereocr.tipos import Pagina, Transformacion
    img = np.full((1400, 1000, 3), 250, np.uint8)
    cv2.rectangle(img, (150, 200), (450, 420), (40, 40, 180), -1)          # un logotipo de color
    cv2.circle(img, (700, 900), 120, (20, 20, 20), 6)                     # un sello
    return Pagina(0, 1000, 1400, [], Transformacion()), img


@pytest.mark.parametrize("caja", [(math.nan, 0.0, 100.0, 100.0), (0.0, 0.0, math.inf, math.inf), (-math.inf, 5.0, 10.0, 10.0)])
@pytest.mark.parametrize("entera", [False, True])
def test_d3_2_region_de_layout_no_finita_no_tumba_las_figuras(caja, entera):
    """Una región ``chart``/``image``/``seal`` con una coordenada NaN o inf lanzaba ``ValueError``/``OverflowError`` en
    ``_cands_layout`` (``int(nan)``) y el Word, que lo atrapa, salía SIN NINGUNA figura de la página. Ahora la región se
    descarta y las figuras son las mismas que sin ella."""
    from legereocr.salidas import figuras_doc as fd
    from legereocr.tablas.detector import RegionLayout
    pag, img = _pagina_con_figura()
    sin = fd.figuras_de_pagina(pag, img, [], modelos_dir="no-existe", entera=entera, cache_layout={"todas": []})
    con = fd.figuras_de_pagina(pag, img, [], modelos_dir="no-existe", entera=entera,
                               cache_layout={"todas": [RegionLayout(c, 0, 0.95, caja) for c in ("chart", "image", "seal")]})
    assert sin, "la página de prueba debe tener figuras"
    assert [(f.caja, f.clase, f.png) for f in con] == [(f.caja, f.clase, f.png) for f in sin]


# ------------------------------------------------------------------ sin hallazgo: color, foto y vista ante entrada degenerada

@pytest.mark.parametrize("q", [[[0, 0], [10, 10], [20, 20], [30, 30]], [[0, 0], [600, 800], [600, 0], [0, 800]], [[5, 5]] * 4,
                               [[-1e6, -1e6], [1e6, -1e6], [1e6, 1e6], [-1e6, 1e6]], [[0, 0], [3e9, 0], [3e9, 3e9], [0, 3e9]]])
@pytest.mark.parametrize("forma", [(800, 600), (40, 6000), (32, 38000), (2, 3)])
def test_cuadrilatero_degenerado_no_lanza(q, forma):
    """Validación del cuadrilátero de foto (por defecto) con cuadriláteros colineales, cruzados, de área 0, fuera de la imagen o
    enormes, sobre imágenes normales, de 1:150 a 1:1200 y diminutas: devuelve un motivo o ``None``, nunca una excepción."""
    from legereocr.pre import foto
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (*forma, 3), dtype=np.uint8)
    r = foto.cuadrilatero_dudoso(img, {"esquinas": np.asarray(q, np.float32), "ocupacion": 0.9}, 1.0)
    assert r in (None, "fondo_de_pagina", "recto_casi_lleno")


@pytest.mark.parametrize("forma", [(1, 1), (1, 3000), (3000, 1), (3, 3000), (32, 6000)])
def test_foto_y_contraste_de_color_en_formas_extremas(forma):
    """``detectar_foto`` (viñeta, perfil radial, anillo plano) y el contraste de color de ``diagnosticar`` con 1 px de lado o
    1:1000: sin excepción y sin NaN/inf en las banderas que van al JSON."""
    from legereocr import pre
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (*forma, 3), dtype=np.uint8)
    d = pre.diagnosticar(img)
    assert all(math.isfinite(v) for v in d.values() if isinstance(v, float))


def test_proyeccion_croma_con_cajas_degeneradas():
    """``recetas.proyeccion_croma`` (lo llama el juez de ``color_legible`` con cajas del detector) con cajas NaN, inf, fuera de la
    imagen, de área 0, del tamaño de la página o miles: ``None`` o una imagen del mismo tamaño, nunca una excepción. Las cajas del
    detector vienen recortadas a la imagen (``deteccion.py``); con coordenadas de 2^31 o más, ``cv2.fillPoly`` tarda ~12 s por
    caja (teórico), por eso no están aquí."""
    import cv2
    from legereocr.pre import recetas
    img = np.full((600, 500, 3), (60, 170, 60), np.uint8)
    for y in range(60, 560, 45):
        cv2.putText(img, "Contrato 202600000926", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (195, 92, 108), 2)
    rect = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)   # noqa: E731
    casos = [[rect(math.nan, math.nan, math.nan, math.nan)] * 3, [rect(0, 0, 499, 599)] * 3,
             [rect(-5000, -5000, -4000, -4000)], [rect(50, 50, 50, 50)], [rect(50, 50, 10, 10)],
             [rect(x, y, x + 30, y + 20) for x in range(0, 500, 9) for y in range(0, 600, 11)]]
    for cajas in casos:
        r = recetas.proyeccion_croma(img, cajas)
        assert r is None or r.shape == img.shape


# ------------------------------------------------------------------ D3-3 / D3-4: pre.corregir directo con imágenes enormes

def _pagina_color_con_letra_gigante(alto: int, ancho: int) -> tuple[np.ndarray, list]:
    import cv2
    img = np.full((alto, ancho, 3), (60, 170, 60), np.uint8)
    cv2.rectangle(img, (ancho // 8, alto // 6), (ancho // 2, alto // 2), (195, 92, 108), -1)
    cv2.rectangle(img, (ancho // 2 + 40, alto // 6), (ancho - ancho // 8, alto // 2), (195, 92, 108), -1)
    # cajas a caballo entre el papel y la tinta: así el agrupamiento ve las dos clases
    cajas = [[[ancho // 8 - 60, alto // 6 + 20], [ancho // 2 + 60, alto // 6 + 20], [ancho // 2 + 60, alto // 2 + 60],
              [ancho // 8 - 60, alto // 2 + 60]]] * 3
    return img, cajas


def test_d3_3_proyeccion_croma_sobre_el_tope_hace_la_morfologia_reducida(monkeypatch):
    import cv2
    from legereocr.pre import recetas
    monkeypatch.setenv("LEGERE_MAX_LADO_IMG", "400")
    # el lado mínimo del tope es el objetivo de la ingesta (3200): se baja con la función para no construir 150 Mpx
    from legereocr.pre import foto
    monkeypatch.setattr(foto, "lado_maximo_pre", lambda: 400)
    img, cajas = _pagina_color_con_letra_gigante(1200, 1600)
    vistos = []
    original = cv2.morphologyEx

    def espiar(src, op, kernel, *a, **k):
        vistos.append((src.shape[:2], kernel.shape))
        return original(src, op, kernel, *a, **k)

    monkeypatch.setattr(cv2, "morphologyEx", espiar)
    reducida = recetas.proyeccion_croma(img, cajas)
    assert reducida is not None and reducida.shape == img.shape
    assert vistos and all(max(forma) <= 400 for forma, _ in vistos)       # antes: 1600 px y un núcleo de 500+
    monkeypatch.setattr(cv2, "morphologyEx", original)
    monkeypatch.setattr(foto, "lado_maximo_pre", lambda: 10 ** 6)
    completa = recetas.proyeccion_croma(img, cajas)
    assert np.mean(np.abs(reducida.astype(int) - completa.astype(int)) > 40) < 0.02    # el mismo resultado salvo el borde


def test_d3_3_hasta_el_tope_el_camino_no_cambia(monkeypatch):
    import cv2
    from legereocr.pre import recetas
    img, cajas = _pagina_color_con_letra_gigante(600, 800)
    vistos = []
    original = cv2.morphologyEx
    monkeypatch.setattr(cv2, "morphologyEx", lambda s, o, k, *a, **kw: (vistos.append(s.shape[:2]), original(s, o, k, *a, **kw))[1])
    recetas.proyeccion_croma(img, cajas)
    assert vistos and all(f == (600, 800) for f in vistos)


class _SesionFalsa:
    """UVDoc de mentira: devuelve la imagen tal cual y la rejilla identidad (sin el modelo real); anota la forma de la entrada."""
    def __init__(self, falla=None):
        self.formas, self.falla = [], falla

    def run(self, _salidas, entradas):
        if self.falla is not None:
            raise self.falla
        x = entradas["image"]
        self.formas.append(x.shape)
        h, w = x.shape[2:]
        ys, xs = np.meshgrid(np.linspace(-1, 1, h, dtype=np.float32), np.linspace(-1, 1, w, dtype=np.float32), indexing="ij")
        return [x, np.stack([xs, ys], -1)[None]]


def test_d3_4_uvdoc_recibe_la_imagen_reducida_y_la_salida_es_completa(monkeypatch):
    from legereocr.pre import foto
    falsa = _SesionFalsa()
    monkeypatch.setattr(foto, "ruta_uvdoc", lambda *_: "uvdoc.onnx")
    monkeypatch.setattr(foto, "_sesion", lambda *_a, **_k: falsa)
    monkeypatch.setattr(foto, "lado_maximo_pre", lambda: 300)
    img = np.random.default_rng(1).integers(0, 255, (500, 700, 3), dtype=np.uint8)
    img = __import__("cv2").GaussianBlur(img, (0, 0), 6)
    salida = foto.desabombar(img)
    assert max(falsa.formas[0][2:]) <= 300                              # la red no ve más que el tope
    assert salida.shape == img.shape and salida.dtype == np.uint8       # la salida, a la resolución completa
    assert np.abs(salida.astype(int) - img.astype(int)).mean() < 2.0    # rejilla identidad: la misma imagen
    s2, malla = foto.desabombar_con_malla(img)
    assert s2.shape == img.shape and malla.shape[-1] == 2


def test_d3_4_hasta_el_tope_uvdoc_recibe_la_imagen_entera(monkeypatch):
    from legereocr.pre import foto
    falsa = _SesionFalsa()
    monkeypatch.setattr(foto, "ruta_uvdoc", lambda *_: "uvdoc.onnx")
    monkeypatch.setattr(foto, "_sesion", lambda *_a, **_k: falsa)
    img = np.zeros((500, 700, 3), np.uint8)
    foto.desabombar(img)
    assert falsa.formas[0] == (1, 3, 500, 700)


@pytest.mark.parametrize("nombre", ["Fail", "RuntimeException", "InvalidArgument"])
def test_d3_4_el_fallo_de_ort_no_tumba_corregir_foto(monkeypatch, nombre):
    from legereocr.pre import foto
    ort = pytest.importorskip("onnxruntime.capi.onnxruntime_pybind11_state")
    monkeypatch.setattr(foto, "ruta_uvdoc", lambda *_: "uvdoc.onnx")
    monkeypatch.setattr(foto, "_sesion", lambda *_a, **_k: _SesionFalsa(getattr(ort, nombre)("sin memoria")))
    img = np.zeros((300, 400, 3), np.uint8)
    diag = {"foto": True}
    salida, pasos = foto.corregir_foto(img, diag)
    assert salida is img and pasos == []
    assert diag["foto_uvdoc_error"] == nombre

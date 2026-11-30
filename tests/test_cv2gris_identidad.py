"""Identidad bit a bit del camino de un canal para páginas grises guardadas como BGR (``gris_bgr``)."""
import cv2
import numpy as np
import pytest

from legereocr import gris_bgr
from legereocr.ingesta import imagenes
from legereocr.pre import geometria, niveles, recetas


def _pagina(alto=900, ancho=700, semilla=0, color=False):
    rng = np.random.default_rng(semilla)
    base = rng.integers(0, 256, (alto, ancho), dtype=np.uint8)
    base[::7] = 255
    img = cv2.merge((base, base, base))
    if color:
        img[alto // 2, ancho // 2, 1] ^= 1          # un solo píxel distinto en el centro
    return img


def _referencia_3canales(fn, img):
    return fn(img)


def test_deteccion_gris():
    assert gris_bgr.es_gris_bgr(_pagina())
    assert not gris_bgr.es_gris_bgr(_pagina(color=True))
    assert not gris_bgr.es_gris_bgr(_pagina()[:, :, 0])                  # ya es de un canal
    assert not gris_bgr.es_gris_bgr(np.zeros((50, 50, 3), np.uint8))     # demasiado chica: no se toca
    ult = _pagina(); ult[-1, -1, 2] = 7                                   # diferencia solo en la última fila
    assert not gris_bgr.es_gris_bgr(ult)
    vista = np.asfortranarray(_pagina())
    assert gris_bgr.es_gris_bgr(vista)


def _sin_atajo(monkeypatch):
    """Desactiva el camino de un canal: queda el cálculo original de tres canales (la referencia)."""
    monkeypatch.setattr(gris_bgr, "es_gris_bgr", lambda img: False)
    monkeypatch.setattr(niveles, "es_gris_bgr", lambda img: False)


def _suave(semilla=2, alto=800, ancho=640):
    img = _pagina(alto, ancho, semilla)
    return np.ascontiguousarray(cv2.GaussianBlur(img, (0, 0), 3))


OPERACIONES = {
    "rotar": lambda x: geometria.rotar_sin_recorte(x, 1.7),
    "rotar_neg": lambda x: geometria.rotar_sin_recorte(x, -14.0),
    "aplanar": recetas.aplanar_fondo,
    "afilar": recetas.afilar,
    "ruido1": lambda x: recetas.quitar_ruido(x, 1),
    "ruido2": lambda x: recetas.quitar_ruido(x, 2),
    "niveles": niveles.niveles_por_zona,
}


@pytest.mark.parametrize("nombre", sorted(OPERACIONES))
def test_identico_al_camino_de_tres_canales(nombre, monkeypatch):
    img = _suave()
    obtenido = OPERACIONES[nombre](img)
    _sin_atajo(monkeypatch)
    esperado = OPERACIONES[nombre](img)
    assert obtenido.shape == esperado.shape and obtenido.dtype == esperado.dtype
    assert np.array_equal(obtenido, esperado)


def test_color_pasa_por_el_camino_original(monkeypatch):
    img = _pagina(color=True)
    obtenido = geometria.rotar_sin_recorte(img, 2.0)
    _sin_atajo(monkeypatch)
    assert np.array_equal(obtenido, geometria.rotar_sin_recorte(img, 2.0))


def test_salida_de_cv2_no_depende_de_los_hilos():
    img = _suave(5, 1200, 900)
    previos = cv2.getNumThreads()
    try:
        salidas = []
        for hilos in (1, 3, 8):
            cv2.setNumThreads(hilos)
            salidas.append((geometria.rotar_sin_recorte(img, 2.3), cv2.resize(img, None, fx=0.41, fy=0.41, interpolation=cv2.INTER_AREA)))
    finally:
        cv2.setNumThreads(previos)
    for otra in salidas[1:]:
        assert np.array_equal(salidas[0][0], otra[0]) and np.array_equal(salidas[0][1], otra[1])


def test_hilos_cv2_una_pagina_vs_varias():
    from legereocr.paralelo import PoolPaginas
    visto = []
    pool = PoolPaginas(1)
    pool.cv2_hilos_solo, pool.cv2_hilos_base = 5, 2
    previos = cv2.getNumThreads()
    try:
        list(pool.mapear([1, 2], lambda x: visto.append(cv2.getNumThreads())))
        assert visto == [5, 5]
    finally:
        cv2.setNumThreads(previos)


# ---- segunda vuelta: bandera por objeto y por cabecera ----

def _codificar(ext, img, **kw):
    ok, buf = cv2.imencode(ext, img, list(kw.get("params", [])))
    assert ok
    return buf


def test_cabecera_png_y_jpeg_gris_garantizan_b_igual_g_igual_r():
    gris = _pagina()[:, :, 0]
    color = _pagina()
    color[:, :, 1] = 7
    for ext in (".png", ".jpg"):
        for img, esperado in ((gris, True), (color, False)):
            datos = _codificar(ext, img)
            assert gris_bgr.gris_por_cabecera(datos) is esperado
            if esperado:
                dec = cv2.imdecode(datos, cv2.IMREAD_COLOR)
                assert gris_bgr._canales_iguales(dec)
    assert gris_bgr.gris_por_cabecera(np.frombuffer(b"basura sin firma de imagen....", np.uint8)) is False


def test_bandera_por_objeto_no_se_hereda_a_copias_ni_vistas():
    img = gris_bgr.marcar_gris(_pagina())
    assert gris_bgr._marcada(img)
    assert not gris_bgr._marcada(img.copy())
    assert not gris_bgr._marcada(img[:-1])
    asig = img.copy()
    asig[0, 0, 0] ^= 1
    assert not gris_bgr.es_gris_bgr(asig)        # una copia modificada se recomprueba y NO es gris


def test_bandera_muere_con_el_arreglo_y_replicar_marca():
    img = gris_bgr.replicar(_pagina()[:, :, 0].copy())
    clave = id(img)
    assert gris_bgr._marcada(img)
    del img
    assert clave not in gris_bgr._CONOCIDAS


def test_ingesta_marca_png_gris_y_reescalar_identico(tmp_path):
    ruta = tmp_path / "g.png"
    cv2.imwrite(str(ruta), _pagina(1400, 1100)[:, :, 0])
    img, _, _ = imagenes._leer_imagen(ruta)
    assert gris_bgr._marcada(img)
    ref = cv2.resize(np.ascontiguousarray(img.copy()), (880, 1120), interpolation=cv2.INTER_AREA)
    r = imagenes.reescalar(img, 0.8)
    assert r.shape == ref.shape and np.array_equal(r, ref)
    assert gris_bgr._marcada(r)

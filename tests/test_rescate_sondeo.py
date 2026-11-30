"""Sondeo del rescate fotométrico: la detección reducida ordena las recetas y una página sin texto no deja candidatas."""
import numpy as np

from legereocr.pre import rescate


class _Detector:
    """Detector falso: una caja de 100 px por cada 10 de desviación estándar de la imagen."""

    def detectar(self, img, limite_lado=None):
        n = int(round(float(img.std()) / 10.0))
        return [np.array([[0, 10 * k], [100, 10 * k], [100, 10 * k + 10], [0, 10 * k + 10]], np.float32) for k in range(n)]


def _im(n):
    """Imagen con desviación estándar 10 x n (n = cajas que 've' el detector falso); n = 0 es una hoja uniforme."""
    im = np.full((200, 200, 3), 100, np.uint8)
    im[::2] = 100 + 20 * n
    return im


def test_masa_sondeo_suma_anchos_de_cajas_alargadas():
    assert rescate.masa_sondeo(_Detector(), _im(3)) == 300.0
    assert rescate.masa_sondeo(_Detector(), _im(0)) == 0.0


def test_ordena_por_masa_y_descarta_las_que_no_superan_la_base():
    class _Falso(_Detector):
        def detectar(self, img, limite_lado=None):      # la masa la fija el nivel de la imagen: se parte de 4 y las recetas lo suben
            return super().detectar(img, limite_lado)
    m0, ok, _ = rescate.ordenar_por_sondeo(_Falso(), _im(4), _im(4), masa_min=0.0)
    assert m0 == 400.0 and all(m > 0 for m, _ in ok)
    assert [m for m, _ in ok] == sorted((m for m, _ in ok), reverse=True)


def test_pagina_en_blanco_no_deja_candidatas():
    m0, ok, _ = rescate.ordenar_por_sondeo(_Detector(), _im(0), _im(0), masa_min=0.0)
    assert m0 == 0.0 and ok == []


def test_subconjunto_de_recetas_devuelve_las_mismas_imagenes():
    img = (np.random.default_rng(1).random((300, 300, 3)) * 120 + 100).astype(np.uint8)
    todas = dict(rescate.candidatas(img))
    sub = dict(rescate.candidatas(img, {"niv_cl2", "glob_g07"}))
    assert set(sub) <= {"niv_cl2", "glob_g07"}
    for n, im in sub.items():
        assert np.array_equal(im, todas[n])


def test_masa_minima_descarta_recetas_de_ruido():
    m0, ok, masas = rescate.ordenar_por_sondeo(_Detector(), _im(0), _im(5))      # 500 px de «texto» sobre base vacía: bajo MASA_MIN
    assert m0 == 0.0 and ok == [] and masas
    m0, ok, _ = rescate.ordenar_por_sondeo(_Detector(), _im(0), _im(5), masa_min=100.0)
    assert ok


def test_blanca_solo_si_papel_saturado_y_nada_leido():
    from types import SimpleNamespace as L
    nada = [L(texto="a", confianza=0.5)]
    texto = [L(texto="Valor total del contrato " * 4, confianza=0.9) for _ in range(12)]
    ruido = [L(texto="a.", confianza=0.9) for _ in range(300)]       # confianza total alta pero líneas de 2 caracteres
    assert rescate.es_blanca({"brillo_medio": 255.0}, nada)
    assert not rescate.es_blanca({"brillo_medio": 255.0}, texto)       # blanca pero con texto: se evalúa
    assert rescate.es_blanca({"brillo_medio": 255.0}, ruido)
    assert not rescate.es_blanca({"brillo_medio": 244.0}, nada)        # papel tenue de verdad (banco duro): no es blanca


def test_lectura_plausible_pide_un_renglon_de_largo_humano():
    from types import SimpleNamespace as L
    ruido = [L(texto="a.") for _ in range(50)] + [L(texto="")]
    assert not rescate.lectura_plausible(ruido)
    assert rescate.lectura_plausible(ruido + [L(texto="Valor total del contrato")])

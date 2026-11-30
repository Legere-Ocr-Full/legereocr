"""Compuerta de color legible: papel e tinta isoluminantes no reciben niveles, CLAHE ni gamma (sintético, sin documentos reales)."""

import cv2
import numpy as np
import pytest

from legereocr.pre import corregir, diagnosticar
from legereocr.pre import geometria, recetas
from legereocr.pre.recetas import color_legible


def _pagina(papel_bgr, tinta_bgr, alto=900, ancho=700):
    img = np.empty((alto, ancho, 3), np.uint8)
    img[:] = papel_bgr
    for y in range(80, alto - 80, 40):
        cv2.putText(img, "ALCALDIA MUNICIPAL DE VILLAEJEMPLO", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, tinta_bgr, 3, cv2.LINE_AA)
    return img


def test_isoluminante_enciende_y_no_se_estira(monkeypatch):
    monkeypatch.setenv("LEGERE_COLOR_LEGIBLE", "3")          # juez de la tercera vuelta, aqui fijo en «cruda»: la compuerta sola
    monkeypatch.setattr(recetas, "_juez_niveles", lambda cruda, niv, md=None: {"decision": "cruda"})
    # verde claro con tinta naranja de luminancia casi igual: en gris ~10 niveles, en color cientos
    img = _pagina((130, 200, 130), (40, 150, 230))
    d = diagnosticar(img)
    assert d["contraste_tinta"] < 20 and d["contraste_color"] >= 40
    assert color_legible(d)
    salida, _ = corregir(img, d, 1)
    assert salida.shape[:2] == img.shape[:2] or salida.shape[0] >= img.shape[0]       # puede ampliar letra menuda
    chico = cv2.resize(salida, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    # sin estirado por canal la tinta no se satura a colores puros (antes: verde y amarillo a 0/255)
    assert int((chico == 255).all(axis=2).mean() * 1000) == 0


def test_gris_de_poco_contraste_no_enciende():
    # tinta tenue en GRIS: el color no aporta nada (razón 1), los niveles por zona siguen siendo la receta
    img = _pagina((235, 235, 235), (222, 222, 222))
    d = diagnosticar(img)
    assert not color_legible(d)


def test_pagina_normal_no_calcula_color():
    img = _pagina((240, 240, 240), (20, 20, 20))
    d = diagnosticar(img)
    assert "contraste_color" not in d and not color_legible(d)


def test_interruptor_apaga(monkeypatch):
    img = _pagina((130, 200, 130), (40, 150, 230))
    monkeypatch.setenv("LEGERE_COLOR_LEGIBLE", "0")
    d = diagnosticar(img)
    assert "contraste_color" not in d and not color_legible(d)


def _lum(c):
    return 0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2]


def test_papel_amarillo_tinta_gris_no_enciende():
    # el color lo pone el papel: tinta GRIS 9 niveles bajo la luminancia de un papel amarillo saturado (cc sobre el umbral de 40, pero los
    # niveles por zona SÍ separan esa tinta: sin ellos la página empeora +0.100 S). La recta papel-tinta pasa por el eje gris más allá de la tinta
    papel = (120, 220, 240)
    g = int(round(_lum(papel) - 9))
    img = _pagina(papel, (g, g, g))
    d = diagnosticar(img)
    assert d["contraste_tinta"] < 20 and d["contraste_color"] >= 40       # sin la exclusión, dispararía
    assert d["tinta_gris_pos"] >= 1.0 and d["tinta_gris_dist"] < 8.0
    assert not color_legible(d)


def test_tinta_con_color_propio_sobre_papel_de_color_enciende():
    # naranja sobre azulado (la pareja de los bancos): el gris cae ENTRE papel y tinta, la tinta tiene color propio
    img = _pagina((200, 130, 60), (15, 80, 185))
    d = diagnosticar(img)
    assert d["tinta_gris_pos"] < 1.0 and color_legible(d)


def test_tinta_de_otro_matiz_sobre_papel_isoluminante_enciende():
    # verde claro con tinta naranja: la recta papel-tinta pasa lejos del eje gris
    img = _pagina((130, 200, 130), (40, 150, 230))
    d = diagnosticar(img)
    assert d["tinta_gris_dist"] >= 8.0 and color_legible(d)


def test_juez_deja_los_niveles_si_el_reconocedor_los_lee_mejor(monkeypatch):
    img = _pagina((130, 200, 130), (40, 150, 230))
    d = diagnosticar(img)
    monkeypatch.setenv("LEGERE_COLOR_LEGIBLE", "3")
    cruda, _ = corregir(img, dict(d), 1)
    monkeypatch.setattr(recetas, "_juez_niveles", lambda c, n, md=None: {"decision": "niveles"})
    con_niveles, _ = corregir(img, dict(d), 1)
    monkeypatch.setenv("LEGERE_COLOR_LEGIBLE", "2")          # modo 2 = la compuerta de la vuelta 2, sin juez
    sin_juez, _ = corregir(img, dict(d), 1)
    assert not np.array_equal(cruda, con_niveles)             # los niveles sí cambian esta página
    assert np.array_equal(cruda, sin_juez)


def test_juez_decide_por_la_confianza_media(monkeypatch):
    class Linea:
        def __init__(self, c):
            self.confianza = c

    class Det:
        def detectar(self, img, lado):
            return [np.array([[10, 10 + 40 * i], [200, 10 + 40 * i], [200, 40 + 40 * i], [10, 40 + 40 * i]], np.float32) for i in range(5)]

    class Rec:
        def reconocer(self, img, cajas):
            return [Linea(0.9 if img[0, 0, 0] == 7 else 0.5) for _ in cajas]

    monkeypatch.setattr(recetas, "_motores_juez", lambda md=None: (Det(), Rec()))
    a = np.zeros((60, 60, 3), np.uint8)
    b = np.full((60, 60, 3), 7, np.uint8)
    assert recetas._juez_niveles(a, b)["decision"] == "niveles"
    assert recetas._juez_niveles(b, a)["decision"] == "cruda"
    assert recetas._juez_niveles(a, a.copy())["motivo"] == "iguales"


def test_juez_sin_modelos_o_con_falla_cae_a_la_cruda(monkeypatch):
    a = np.zeros((60, 60, 3), np.uint8)
    b = np.full((60, 60, 3), 7, np.uint8)
    monkeypatch.setattr(recetas, "_motores_juez", lambda md=None: None)
    assert recetas._juez_niveles(a, b) == {"decision": "cruda", "motivo": "sin_modelos"}

    def falla(md=None):
        raise RuntimeError("x")
    monkeypatch.setattr(recetas, "_motores_juez", falla)
    assert recetas._juez_niveles(a, b)["decision"] == "cruda"


def _motores_falsos(conf_por_valor):
    class Linea:
        def __init__(self, c):
            self.confianza = c

    class Det:
        def detectar(self, img, lado):
            return [np.array([[10, 10 + 40 * i], [200, 10 + 40 * i], [200, 40 + 40 * i], [10, 40 + 40 * i]], np.float32) for i in range(5)]

    class Rec:
        def reconocer(self, img, cajas):
            return [Linea(conf_por_valor(img)) for _ in cajas]
    return Det(), Rec()


def test_cuarta_vuelta_hoy_es_el_candidato_por_omision(monkeypatch):
    img = _pagina((130, 200, 130), (40, 150, 230))
    d = diagnosticar(img)
    monkeypatch.setenv("LEGERE_COLOR_LEGIBLE", "0")
    hoy, _ = corregir(img, dict(d), 1)
    monkeypatch.setenv("LEGERE_COLOR_LEGIBLE", "1")
    # todas las candidatas con la misma confianza: gana hoy (una alternativa debe superarlo por el margen)
    monkeypatch.setattr(recetas, "_motores_juez", lambda md=None: _motores_falsos(lambda im: 0.8))
    dd = dict(d)
    salida, _ = corregir(img, dd, 1)
    assert np.array_equal(salida, hoy) and dd["color_legible_juez"]["decision"] == "hoy" and not dd.get("color_legible")
    # sin modelos: hoy
    monkeypatch.setattr(recetas, "_motores_juez", lambda md=None: None)
    assert np.array_equal(corregir(img, dict(d), 1)[0], hoy)


def test_cuarta_vuelta_una_alternativa_gana_solo_por_el_margen(monkeypatch):
    img = _pagina((130, 200, 130), (40, 150, 230))
    d = diagnosticar(img)
    monkeypatch.setenv("LEGERE_COLOR_LEGIBLE", "0")
    hoy, _ = corregir(img, dict(d), 1)
    monkeypatch.setenv("LEGERE_COLOR_LEGIBLE", "1")
    # la candidata en gris puro (la croma) se lee mejor que cualquier otra: la proyeccion de croma reemplaza a hoy
    monkeypatch.setattr(recetas, "_motores_juez",
                        lambda md=None: _motores_falsos(lambda im: 0.95 if (im[..., 0] == im[..., 1]).all() and (im[..., 1] == im[..., 2]).all() else 0.5))
    dd = dict(d)
    salida, _ = corregir(img, dd, 1)
    assert dd["color_legible_juez"]["decision"] == "croma" and dd["color_legible"] is True
    assert not np.array_equal(salida, hoy)


def test_proyeccion_croma_separa_tinta_isoluminante():
    img = _pagina((130, 200, 130), (40, 150, 230))
    h, w = img.shape[:2]
    cajas = [np.array([[30, y - 30], [w - 20, y - 30], [w - 20, y + 8], [30, y + 8]], np.float32) for y in range(80, h - 80, 40)]
    gris = recetas.proyeccion_croma(img, cajas)
    assert gris is not None and gris.shape == img.shape
    papel, tinta = int(gris[2, 2, 0]), int(gris[:, :, 0][gris[:, :, 0] < 128].mean())
    assert papel > 200 and tinta < 100
    assert recetas.proyeccion_croma(img, []) is None


# ---- quinta vuelta ----

def _pagina_con_banda():
    """Papel naranja con texto gris y una banda gris (del mismo gris que el texto) con texto claro: el agrupamiento toma la banda por tinta."""
    img = np.empty((900, 900, 3), np.uint8)
    img[:] = (120, 180, 240)
    img[300:620, :] = (150, 150, 150)
    for y in range(60, 860, 40):
        en_banda = 300 <= y - 20 <= 620
        cv2.putText(img, "OBLIGACIONES Y ACTIVIDADES", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (225, 225, 225) if en_banda else (150, 150, 150), 3, cv2.LINE_AA)
    cajas = [np.array([[30, y - 30], [880, y - 30], [880, y + 8], [30, y + 8]], np.float32) for y in range(60, 860, 40)]
    return img, cajas


def test_croma_no_ennegrece_una_banda_gris_con_texto_claro():
    img, cajas = _pagina_con_banda()
    gris = recetas.proyeccion_croma(img, cajas)[:, :, 0]
    luminancia = float(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[305:330, 5:25]))
    assert abs(float(np.median(gris[305:330, 5:25])) - luminancia) < 30, "la banda conserva un tono medio (su luminancia), no sale negra"
    assert int(gris[340:380, 40:500].max()) > float(np.median(gris[305:330, 5:25])) + 40, "el texto claro de la banda sigue separado de ella"
    assert float(np.median(gris[5:20, 5:25])) > 230, "el papel sigue blanco"


def test_croma_fuera_de_un_relleno_es_la_proyeccion_de_siempre():
    img = _pagina((130, 200, 130), (40, 150, 230))
    h, w = img.shape[:2]
    cajas = [np.array([[30, y - 30], [w - 20, y - 30], [w - 20, y + 8], [30, y + 8]], np.float32) for y in range(80, h - 80, 40)]
    gris = recetas.proyeccion_croma(img, cajas)[:, :, 0]
    assert float(np.median(gris[2:20, 2:20])) > 230 and float(gris[gris < 128].mean()) < 60


def test_vista_color_une_luminancia_candidata_y_color_original():
    img = _pagina((130, 200, 130), (40, 150, 230))
    gris = np.full(img.shape[:2], 180, np.uint8)
    vista = recetas.vista_color(img, gris)
    lab_v = cv2.cvtColor(vista, cv2.COLOR_BGR2LAB).astype(int)
    lab_o = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(int)
    assert vista.shape == img.shape and vista.dtype == np.uint8
    assert abs(float(lab_v[..., 0].mean()) - 180) < 3
    assert abs(float(np.mean(lab_v[..., 1] - lab_o[..., 1]))) < 3 and abs(float(np.mean(lab_v[..., 2] - lab_o[..., 2]))) < 3
    with pytest.raises(ValueError):
        recetas.vista_color(img, gris[:10])


def test_corregir_con_vista_da_color_solo_si_el_juez_elige_croma(monkeypatch):
    img = _pagina((130, 200, 130), (40, 150, 230))
    d = diagnosticar(img)
    monkeypatch.setenv("LEGERE_COLOR_LEGIBLE", "1")
    # el juez prefiere la candidata en gris puro: croma
    monkeypatch.setattr(recetas, "_motores_juez",
                        lambda md=None: _motores_falsos(lambda im: 0.95 if (im[..., 0] == im[..., 1]).all() and (im[..., 1] == im[..., 2]).all() else 0.5))
    dd = dict(d)
    salida, _, vista = recetas.corregir_con_vista(img, dd, 1)
    assert dd["color_legible_juez"]["decision"] == "croma"
    assert vista is not None and vista.shape == salida.shape
    assert not (vista[..., 0] == vista[..., 1]).all(), "la vista conserva el color del original"
    # misma decision y misma salida que corregir()
    d2 = dict(d)
    s2, _ = corregir(img, d2, 1)
    assert np.array_equal(s2, salida) and d2["color_legible_juez"]["decision"] == "croma"
    # hoy gana: sin vista
    monkeypatch.setattr(recetas, "_motores_juez", lambda md=None: _motores_falsos(lambda im: 0.8))
    d3 = dict(d)
    _, _, vista3 = recetas.corregir_con_vista(img, d3, 1)
    assert d3["color_legible_juez"]["decision"] == "hoy" and vista3 is None


def test_mejorar_muestra_la_vista_a_color_cuando_elige_croma(monkeypatch, tmp_path):
    from legereocr import mejora
    img = _pagina((130, 200, 130), (40, 150, 230))
    ruta = tmp_path / "p.png"
    cv2.imencode(".png", img)[1].tofile(str(ruta))
    monkeypatch.setenv("LEGERE_COLOR_LEGIBLE", "1")
    monkeypatch.setattr(recetas, "_motores_juez",
                        lambda md=None: _motores_falsos(lambda im: 0.95 if (im[..., 0] == im[..., 1]).all() and (im[..., 1] == im[..., 2]).all() else 0.5))
    pag = list(mejora.iterar_mejoradas(ruta))[0]
    assert pag.diagnostico["color_legible_juez"]["decision"] == "croma"
    assert pag.imagen.ndim == 3 and not (pag.imagen[..., 0] == pag.imagen[..., 1]).all()


def test_aplanar_fondo_por_franjas_igual_al_calculo_de_pagina_entera(monkeypatch):
    monkeypatch.setenv("LEGERE_APLANAR_BORDE", "0")     # la mitad oscura es un borde duro: el piso de borde (crudopre) actuaría
    rng = np.random.default_rng(1)
    img = (rng.random((700, 530, 3)) * 120 + 100).astype(np.uint8)
    img[:, :200] = (img[:, :200] * 0.5).astype(np.uint8)
    chico = cv2.dilate(geometria.reducir_lado(img, 256), np.ones((3, 3), np.uint8), iterations=2)
    fondo = cv2.GaussianBlur(chico, (0, 0), max(chico.shape[:2]) / 12.0)
    fondo = np.maximum(cv2.resize(fondo, (530, 700), interpolation=cv2.INTER_LINEAR).astype(np.float32), 1.0)
    esperado = np.clip(img.astype(np.float32) * (255.0 / fondo), 0, 255).astype(np.uint8)
    obtenido = recetas._aplanar_fondo(img)
    assert int(np.abs(obtenido.astype(int) - esperado.astype(int)).max()) <= 1


@pytest.mark.slow
def test_mejorar_y_el_ocr_registran_la_misma_decision_del_juez(monkeypatch, tmp_path):
    """El nivel 2 del OCR corre el juez otra vez y no debe sobreescribir la decisión de la imagen que SE USA (iso 041, quinta vuelta)."""
    import os
    from pathlib import Path

    from legereocr import Legere
    from legereocr.perfiles import candidatas_modelos
    if not any((Path(c) / "latin_PP-OCRv5_rec_mobile.onnx").is_file() for c in candidatas_modelos()):
        pytest.skip("sin modelos")
    monkeypatch.setenv("LEGERE_COLOR_LEGIBLE", "1")
    img = _pagina((130, 200, 130), (40, 150, 230))
    ruta = tmp_path / "iso.png"
    cv2.imencode(".png", img)[1].tofile(str(ruta))
    ocr = Legere(perfil="auto").analizar(str(ruta)).paginas[0].diagnostico
    mej = Legere.mejorar(str(ruta))[0].diagnostico
    if "color_legible_juez" in mej:
        assert ocr.get("color_legible_juez", {}).get("decision") == mej["color_legible_juez"]["decision"] or ocr.get("nivel2_gano")


def test_corregir_con_dict_de_vista_deja_el_color_para_vista_de(monkeypatch):
    # el PDF presentable y ``mejorar`` piden la vista por el dict de ``pre.corregir``: la imagen a color llega por ahí
    from legereocr.pre.vista import vista_de
    img = _pagina((130, 200, 130), (40, 150, 230))
    d = diagnosticar(img)
    monkeypatch.setenv("LEGERE_COLOR_LEGIBLE", "1")
    monkeypatch.setattr(recetas, "_motores_juez",
                        lambda md=None: _motores_falsos(lambda im: 0.95 if (im[..., 0] == im[..., 1]).all() and (im[..., 1] == im[..., 2]).all() else 0.5))
    datos: dict = {}
    salida, _ = recetas.corregir(img, dict(d), 1, vista=datos)
    _, _, esperada = recetas.corregir_con_vista(img, dict(d), 1, vista={})    # con el dict la vista pasa por la guarda (vista suave)
    assert "color" in datos and np.array_equal(datos["color"], esperada)
    assert vista_de(salida, datos) is datos["color"]
    monkeypatch.setenv("LEGERE_VISTA_FOTO", "0")
    assert vista_de(salida, datos) is datos["color"], "el interruptor de la vista de fotos no apaga la de color"
    assert vista_de(salida, {"color": datos["color"][:5]}) is salida, "otra forma: se muestra la corregida"

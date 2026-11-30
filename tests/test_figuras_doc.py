"""Figuras para Word (figuras_doc) con páginas sintéticas PIL, sin modelos de layout."""
from __future__ import annotations

import io
import math
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from legereocr.salidas.figuras_doc import FiguraDoc, figuras_de_pagina
from legereocr.tipos import Linea, Palabra

ANCHO, ALTO = 1200, 1600
PAPEL = (222, 224, 226)               # papel de escáner: gris claro, no blanco


def _fuente(tam: int):
    return ImageFont.load_default(size=tam)


def _pagina_vacia():
    img = Image.new("RGB", (ANCHO, ALTO), PAPEL)
    return img, ImageDraw.Draw(img)


def _linea(texto, caja, conf=1.0) -> Linea:
    p = Palabra(texto, tuple(map(float, caja)), conf)
    return Linea(texto=texto, caja=p.caja, confianza=conf, palabras=[p])


def _texto(draw, lineas, xy, texto, tam=34, conf=1.0):
    x, y = xy
    draw.text((x, y), texto, fill=(20, 20, 20), font=_fuente(tam))
    x0, y0, x1, y1 = draw.textbbox((x, y), texto, font=_fuente(tam))
    lineas.append(_linea(texto, (x0, y0, x1, y1), conf))


def _bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def _pagina(lineas):
    return SimpleNamespace(lineas=lineas, ancho=ANCHO, alto=ALTO, indice=0)


def _correr(img, lineas, excluir=()):
    return figuras_de_pagina(_pagina(lineas), _bgr(img), list(excluir),
                             modelos_dir="no/existe", perfil=None)


def _decodificar(fig: FiguraDoc) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(fig.png)).convert("RGB"))


def _dibujar_logo(draw, lineas, x0=120, y0=100):
    """Escudo (óvalo relleno + franja oscura) con letras de logotipo leídas con baja confianza."""
    draw.ellipse((x0, y0, x0 + 150, y0 + 190), fill=(30, 90, 160))
    draw.rectangle((x0 + 20, y0 + 80, x0 + 130, y0 + 110), fill=(230, 180, 40))
    draw.polygon([(x0 + 75, y0 + 20), (x0 + 110, y0 + 70), (x0 + 40, y0 + 70)], fill=(160, 30, 30))
    draw.text((x0 + 158, y0 + 60), "ACMEGOB", fill=(30, 90, 160), font=_fuente(70))
    cx0, cy0, cx1, cy1 = draw.textbbox((x0 + 158, y0 + 60), "ACMEGOB", font=_fuente(70))
    lineas.append(_linea("ACMEGOB", (cx0, cy0, cx1, cy1), 0.72))
    return (x0, y0, cx1, y0 + 190)


def test_logo_con_texto_y_cuerpo():
    img, draw = _pagina_vacia()
    lineas: list[Linea] = []
    caja_logo = _dibujar_logo(draw, lineas)
    for i in range(8):
        _texto(draw, lineas, (120, 420 + i * 60), f"Linea de cuerpo numero {i} del documento", conf=0.99)
    figs = _correr(img, lineas)
    assert len(figs) == 1
    f = figs[0]
    assert isinstance(f, FiguraDoc)
    # la caja cubre el escudo Y las letras del logotipo, y no el cuerpo
    assert f.caja[0] <= caja_logo[0] + 6 and f.caja[2] >= caja_logo[2] - 6
    assert f.caja[3] < 400
    assert [p.texto for p in f.palabras] == ["ACMEGOB"]
    assert f.clase == "logo"


def test_firma_a_mano_sin_texto():
    img, draw = _pagina_vacia()
    lineas: list[Linea] = []
    _texto(draw, lineas, (120, 200), "Documento de prueba", conf=0.99)
    pts = [(300 + t * 6, 900 + 55 * math.sin(t / 5.0) + 25 * math.sin(t / 1.7)) for t in range(0, 45)]
    draw.line(pts, fill=(20, 20, 90), width=6)
    pts2 = [(320 + t * 5, 960 + 40 * math.cos(t / 3.0)) for t in range(0, 40)]
    draw.line(pts2, fill=(20, 20, 90), width=5)
    figs = _correr(img, lineas)
    assert len(figs) == 1
    f = figs[0]
    assert f.clase == "firma"
    assert f.palabras == []
    assert 280 <= f.caja[0] <= 330 and f.caja[1] > 800


def test_rotulo_de_texto_no_es_figura():
    """Texto de baja confianza (escaneo sucio) sin gráfico propio: nunca se vuelve imagen."""
    img, draw = _pagina_vacia()
    lineas: list[Linea] = []
    _texto(draw, lineas, (150, 300), "ENTIDAD RECEPTORA", tam=44, conf=0.62)
    _texto(draw, lineas, (150, 380), "Direccion de correspondencia", tam=44, conf=0.7)
    draw.rectangle((120, 260, 700, 460), outline=(20, 20, 20), width=4)
    assert _correr(img, lineas) == []


def test_fondo_gris_a_blanco_puro():
    img, draw = _pagina_vacia()
    lineas: list[Linea] = []
    _dibujar_logo(draw, lineas)
    f = _correr(img, lineas)[0]
    rgb = _decodificar(f)
    esquinas = [rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]]
    # el papel (222-226) sale 255 exacto en los huecos del recorte
    assert (rgb == 255).all(axis=2).mean() > 0.2
    assert all((e >= 250).all() for e in esquinas)
    # y la tinta sigue siendo tinta
    assert (rgb.min(axis=2) < 120).mean() > 0.1


def test_figura_dentro_de_tabla_se_marca_y_la_tabla_se_excluye():
    img, draw = _pagina_vacia()
    lineas: list[Linea] = []
    x0, y0, x1, _ = _dibujar_logo(draw, lineas)
    tabla = (60, 60, 1140, 340)
    draw.rectangle(tabla, outline=(20, 20, 20), width=4)
    figs = _correr(img, lineas, excluir=[tabla])
    assert len(figs) == 1 and figs[0].en_tabla == 0


def test_pagina_sin_imagen_ni_fuente_devuelve_vacio():
    assert figuras_de_pagina(_pagina([]), None, [], modelos_dir="no/existe") == []


def _tabla_con_firma_sobre_texto():
    """Celda gris con texto firme debajo y una firma que la cruza; el OCR leyó basura sobre la firma."""
    img, draw = _pagina_vacia()
    lineas: list[Linea] = []
    tabla = (100, 400, 1100, 800)
    draw.rectangle(tabla, fill=(190, 192, 194), outline=(20, 20, 20), width=4)
    draw.line((600, 400, 600, 800), fill=(20, 20, 20), width=4)
    draw.line((100, 600, 1100, 600), fill=(20, 20, 20), width=4)
    for i, t in enumerate(["NOMBRE DE PRUEBA", "Cargo de prueba", "Supervisor general"]):
        _texto(draw, lineas, (140, 640 + 45 * i), t, tam=34, conf=0.99)
    _texto(draw, lineas, (700, 640), "Contratista de prueba", tam=34, conf=0.99)
    pts = [(160 + t * 8, 520 + 60 * math.sin(t / 4.0) + 25 * math.sin(t / 1.3)) for t in range(0, 50)]
    draw.line(pts, fill=(15, 15, 15), width=5)
    pts2 = [(180 + t * 7, 580 + 40 * math.cos(t / 3.0)) for t in range(0, 45)]
    draw.line(pts2, fill=(15, 15, 15), width=5)
    lineas.append(_linea("sf", (300, 470, 380, 590), 0.5))        # basura de la firma
    return img, lineas, tabla


def test_firma_en_tabla_no_invade_las_celdas_con_texto():
    img, lineas, tabla = _tabla_con_firma_sobre_texto()
    figs = _correr(img, lineas, excluir=[tabla])
    assert figs and all(f.clase == "firma" and f.en_tabla == 0 for f in figs)
    for f in figs:
        assert all(p.confianza < 0.9 for p in f.palabras)           # el texto firme nunca es de la firma
    assert any(p.texto == "sf" for f in figs for p in f.palabras)   # la basura sí queda tapada
    assert max(f.caja[3] for f in figs) < 640 + 10                  # no baja a las filas de texto


def test_celda_gris_con_texto_no_es_figura():
    img, draw = _pagina_vacia()
    lineas: list[Linea] = []
    tabla = (100, 400, 1100, 800)
    draw.rectangle(tabla, fill=(150, 152, 154), outline=(20, 20, 20), width=4)
    for i, t in enumerate(["Palabra uno", "Palabra dos", "Palabra tres"]):
        _texto(draw, lineas, (140, 440 + 45 * i), t, tam=34, conf=0.99)
    assert _correr(img, lineas, excluir=[tabla]) == []


def test_tablas_doc_quita_la_basura_de_la_firma_de_las_celdas():
    from legereocr.salidas.tablas_doc import CeldaDoc, TablaDoc, _quitar_basura_de_trazos

    img, lineas, tabla = _tabla_con_firma_sobre_texto()
    basura = lineas[-1]
    firme = lineas[0]
    celdas = [CeldaDoc(fila=0, columna=0, caja=(100, 400, 600, 600), lineas=[basura], texto="sf"),
              CeldaDoc(fila=1, columna=0, caja=(100, 600, 600, 800), lineas=[firme], texto=firme.texto)]
    t = TablaDoc(caja=tabla, n_filas=2, n_columnas=1, celdas=celdas)
    _quitar_basura_de_trazos([t], _bgr(img))
    assert celdas[0].lineas == [] and celdas[0].texto == ""
    assert celdas[1].texto == firme.texto


def _sello_rojo_sobre_texto(draw, lineas):
    """Texto negro de firmante y, encima, un sello de anillos rojos que lo cruza."""
    _texto(draw, lineas, (150, 900), "Nombre del firmante", tam=40, conf=0.95)
    for g, k in ((0, 8), (24, 6)):
        draw.ellipse((200 + g, 760 + g, 520 - g, 1080 - g), outline=(190, 30, 30), width=k)
    return (200, 760, 520, 1080)


def test_sello_de_color_sobre_texto_es_png_con_alfa_y_no_se_lleva_el_texto():
    img, draw = _pagina_vacia()
    lineas: list[Linea] = []
    _texto(draw, lineas, (120, 200), "Documento de prueba", conf=0.99)
    caja = _sello_rojo_sobre_texto(draw, lineas)
    figs = _correr(img, lineas)
    sellos = [f for f in figs if f.transparente]
    assert len(sellos) == 1
    f = sellos[0]
    assert f.clase == "sello"
    # la caja es la de la tinta del sello
    assert all(abs(a - b) <= 8 for a, b in zip(f.caja, caja))
    rgba = np.asarray(Image.open(io.BytesIO(f.png)).convert("RGBA"))
    assert rgba[..., 3].min() == 0 and rgba[..., 3].max() == 255      # fondo transparente, tinta opaca
    opacos = rgba[rgba[..., 3] > 200]
    assert opacos[:, 0].mean() > 150 and opacos[:, 2].mean() < 90       # la tinta es roja
    # el texto del firmante sigue siendo texto: la figura no lo tapa
    assert f.palabras == []


def test_tinta_de_color_sin_texto_debajo_sigue_el_camino_normal():
    img, draw = _pagina_vacia()
    lineas: list[Linea] = []
    _texto(draw, lineas, (120, 200), "Documento de prueba", conf=0.99)
    for g, k in ((0, 8), (24, 6)):
        draw.ellipse((600 + g, 900 + g, 920 - g, 1220 - g), outline=(190, 30, 30), width=k)
    assert not any(f.transparente for f in _correr(img, lineas))


def test_sello_y_firma_de_distinto_color_que_se_cruzan_son_dos_figuras():
    img, draw = _pagina_vacia()
    lineas: list[Linea] = []
    _sello_rojo_sobre_texto(draw, lineas)
    pts = [(120 + t * 7, 880 + 50 * math.sin(t / 4.0)) for t in range(0, 50)]
    draw.line(pts, fill=(20, 30, 150), width=7)
    figs = [f for f in _correr(img, lineas) if f.transparente]
    assert sorted(f.clase for f in figs) == ["firma", "sello"]

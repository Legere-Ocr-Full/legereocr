"""La monoespaciada se detecta por el paso de carácter medido en la imagen (tickets sin renglones de 4 palabras)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from legereocr.salidas.maqueta import _es_monoespaciada
from legereocr.tipos import Linea

PIL = pytest.importorskip("PIL.ImageFont")
mpl = pytest.importorskip("matplotlib")

_TEXTOS = ["Order Total 11.08 USD", "Sub Total 10.26 credit", "Sales Tax 00.82 amount", "Visit us at the store",
           "Gift Card 202600000926", "Thank you come again", "Cash tendered 20.00", "Change given 8.92 now"]


def _pagina(nombre_fuente: str):
    import os

    from PIL import Image, ImageDraw, ImageFont

    ruta = os.path.join(os.path.dirname(mpl.__file__), "mpl-data", "fonts", "ttf", nombre_fuente)
    f = ImageFont.truetype(ruta, 30)
    im = Image.new("RGB", (900, 60 + 50 * len(_TEXTOS)), (255, 255, 255))
    d = ImageDraw.Draw(im)
    lineas = []
    for i, t in enumerate(_TEXTOS):
        y = 40 + 50 * i
        d.text((40, y), t, font=f, fill=(20, 20, 20))
        x0, y0, x1, y1 = d.textbbox((40, y), t, font=f)
        lineas.append(Linea(texto=t, caja=(float(x0), float(y0), float(x1), float(y1)), confianza=1.0, palabras=[]))
    a = np.array(im)[:, :, ::-1].copy()
    return SimpleNamespace(lineas=lineas, alto=a.shape[0], ancho=a.shape[1]), a


def test_paso_detecta_mono_y_no_proporcional(monkeypatch):
    monkeypatch.setenv("LEGERE_MONO_PASO", "1")
    pm, im_m = _pagina("DejaVuSansMono.ttf")
    pp, im_p = _pagina("DejaVuSans.ttf")
    assert _es_monoespaciada(pm, im_m) is True
    assert _es_monoespaciada(pp, im_p) is False


def test_paso_apagado_por_defecto_y_con_la_variable(monkeypatch):
    pm, im_m = _pagina("DejaVuSansMono.ttf")
    monkeypatch.delenv("LEGERE_MONO_PASO", raising=False)
    assert _es_monoespaciada(pm, im_m) is False
    monkeypatch.setenv("LEGERE_MONO_PASO", "0")
    assert _es_monoespaciada(pm, im_m) is False


def test_sin_imagen_no_cambia(monkeypatch):
    monkeypatch.setenv("LEGERE_MONO_PASO", "1")
    pm, _ = _pagina("DejaVuSansMono.ttf")
    assert _es_monoespaciada(pm) is False


def test_renglones_cjk_no_votan(monkeypatch):
    """Una rejilla de ancho completo (prosa CJK) tiene paso constante pero no es letra monoespaciada."""
    from PIL import Image, ImageDraw, ImageFont
    monkeypatch.setenv("LEGERE_MONO_PASO", "1")
    ruta = [r for r in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simsun.ttc") if __import__("os").path.exists(r)]
    if not ruta:
        pytest.skip("sin fuente CJK")
    f = ImageFont.truetype(ruta[0], 30)
    im = Image.new("RGB", (900, 500), (255, 255, 255))
    d = ImageDraw.Draw(im)
    lineas = []
    for i in range(8):
        t = "文档识别测试内容" * 2 + str(i)
        y = 30 + 55 * i
        d.text((40, y), t, font=f, fill=(20, 20, 20))
        x0, y0, x1, y1 = d.textbbox((40, y), t, font=f)
        lineas.append(Linea(texto=t, caja=(float(x0), float(y0), float(x1), float(y1)), confianza=1.0, palabras=[]))
    a = np.array(im)[:, :, ::-1].copy()
    assert _es_monoespaciada(SimpleNamespace(lineas=lineas, alto=500, ancho=900), a) is False

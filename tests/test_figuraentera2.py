"""Figura entera, segunda vuelta (oct-24): banda sin ancho negativo y compuertas de la figura entera."""
from __future__ import annotations

import pytest

from legereocr.salidas import maqueta as mq
from legereocr.salidas import word as wd


def _it(tipo, x0, y0, x1, y1):
    return mq._It(tipo, object(), x0, y0, x1, y1)


def test_banda_con_columna_fuera_del_margen_no_se_arma():
    """Caso de OmniDocBench ...chap10.pdf_8: una columna angosta al borde (numeración en x=24..51) con el margen
    izquierdo en 183 daba un corte de 117 < 183 y un ancho de -15.8 pt."""
    ctx = mq._Ctx(esc=0.72, em=30.0)
    cols = [[_it("t", 24, 1728, 51, 1752)] * 5, [_it("t", 183, 1500, 1152, 1530)] * 5,
            [_it("t", 1263, 1500, 2156, 1530)] * 5, [_it("t", 2472, 1680, 2497, 1708)] * 5]
    assert mq._banda(cols, (183.0, 2438.0), ctx, 0) is None


def test_escribir_banda_con_ancho_negativo_no_revienta():
    docx = pytest.importorskip("docx")
    doc = docx.Document()
    dest = wd._Destino(doc, False)
    b = mq.Banda(columnas=[mq.Columna(ancho=-15.8), mq.Columna(ancho=200.0)])
    wd._escribir_banda(dest, b, False, 0.72)
    assert len(doc.tables) == 1


# ---------------------------------------------------------------- figura entera: compuertas de la segunda vuelta
import numpy as np  # noqa: E402

from tests.test_figura_entera import (  # noqa: E402,F401
    ALTO, ANCHO, _correr, _grafico, _lienzo, _pal, _restaurar)
from PIL import Image, ImageDraw  # noqa: E402
from legereocr.tablas.detector import RegionLayout  # noqa: E402


def _parrafo(draw, palabras, x, y, renglones=4, palabras_por=9, paso=105):
    for r in range(renglones):
        for k in range(palabras_por):
            _pal(draw, palabras, (x + k * paso, y + r * 44), f"palabra{k}", tam=24)


def test_parrafo_al_borde_de_la_figura_queda_tecleado(monkeypatch):
    """Patente: el párrafo [0086] bajo las estructuras caía dentro de la imagen (borroso y duplicado)."""
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img, draw = _lienzo()
    palabras: list = []
    _grafico(draw, palabras)
    n_grafico = len(palabras)
    _parrafo(draw, palabras, 150, 800)
    region = (130, 290, 1130, 1010)                              # el layout metió el párrafo en la región
    figs = _correr(img, palabras, [RegionLayout("image", 0, 0.9, tuple(map(float, region)))])
    enteras = [f for f in figs if f.entera]
    assert len(enteras) == 1
    assert enteras[0].caja[3] < 800                                 # la figura acaba antes del párrafo
    assert len(enteras[0].palabras) <= n_grafico                    # el párrafo no es texto alternativo


def test_parrafo_en_medio_de_la_region_no_deja_figura_entera(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img, draw = _lienzo()
    palabras: list = []
    _grafico(draw, palabras)
    _parrafo(draw, palabras, 150, 800)
    draw.rectangle((200, 1000, 900, 1300), outline=(20, 20, 20), width=3)      # otro gráfico DEBAJO del párrafo
    draw.line([(210, 1250), (500, 1100), (890, 1050)], fill=(180, 30, 30), width=5)
    region = (130, 290, 1130, 1340)
    figs = _correr(img, palabras, [RegionLayout("image", 0, 0.9, tuple(map(float, region)))])
    assert not any(f.entera for f in figs)


def test_tabla_de_texto_llamada_image_no_va_a_imagen(monkeypatch):
    """Rejilla de palabras confiables en filas y columnas (aunque el layout diga image): no es figura."""
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img, draw = _lienzo()
    palabras: list = []
    draw.rectangle((140, 290, 1000, 700), fill=(250, 220, 190))
    for r in range(7):
        for c in range(5):
            _pal(draw, palabras, (170 + c * 170, 310 + r * 55), f"{r * 11 + c}.{c}0", tam=26)
    figs = _correr(img, palabras, [RegionLayout("image", 0, 0.9, (130.0, 280.0, 1010.0, 710.0))])
    assert not any(f.entera for f in figs)


def test_rejilla_no_toma_un_grafico_con_rotulos_por_tabla(monkeypatch):
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img, draw = _lienzo()
    palabras: list = []
    region = _grafico(draw, palabras)
    figs = _correr(img, palabras, [RegionLayout("chart", 18, 0.71, tuple(map(float, region)))])
    assert len([f for f in figs if f.entera]) == 1


def test_compuertas_se_apagan_con_su_variable(monkeypatch):
    import legereocr.salidas.figuras_doc as fd
    llamadas = []
    monkeypatch.setattr(fd, "_hay_rejilla_de_tabla", lambda *a, **k: llamadas.append(1) or True)
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img, draw = _lienzo()
    palabras: list = []
    region = _grafico(draw, palabras)
    reg = [RegionLayout("chart", 18, 0.71, tuple(map(float, region)))]
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_REJILLA", "1")
    assert not any(f.entera for f in _correr(img, palabras, reg)) and llamadas       # la compuerta manda
    llamadas.clear()
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA_REJILLA", "0")
    assert any(f.entera for f in _correr(img, palabras, reg)) and not llamadas        # apagada: ni se consulta


def test_foto_a_sangre_no_se_blanquea(monkeypatch):
    """Fondo de color alrededor y dentro: dividir por el «papel» del anillo lavaba la foto (desvío >= 25)."""
    monkeypatch.setenv("LEGERE_FIGURA_ENTERA", "1")
    img = Image.new("RGB", (ANCHO, ALTO), (90, 120, 160))
    draw = ImageDraw.Draw(img)
    for k in range(12):
        draw.ellipse((200 + k * 40, 400 + k * 20, 520 + k * 40, 700 + k * 20), outline=(240, 200, 60), width=6)
    region = (150.0, 350.0, 1050.0, 900.0)
    figs = _correr(img, [], [RegionLayout("image", 0, 0.9, region)])
    ent = [f for f in figs if f.entera]
    if not ent:
        pytest.skip("la región no alcanzó a ser figura entera en el sintético")
    import cv2
    png = cv2.imdecode(np.frombuffer(ent[0].png, np.uint8), 1)
    x0, y0, x1, y1 = (int(v) for v in ent[0].caja)
    orig = np.asarray(img)[:, :, ::-1][y0:y1, x0:x1]
    assert float(np.abs(png.reshape(-1, 3).mean(0) - orig.reshape(-1, 3).mean(0)).max()) < 12


def test_papel_blanco_distingue_papel_de_fondo_de_color():
    from legereocr.salidas.figuras_doc import _papel_blanco
    assert _papel_blanco(np.array([245.0, 244.0, 246.0]))
    assert _papel_blanco(np.array([238.0, 240.0, 241.0]))             # escaneo algo gris
    assert not _papel_blanco(np.array([221.0, 221.0, 221.0]))         # fondo gris de diseño: no se aclara
    assert not _papel_blanco(np.array([90.0, 120.0, 160.0]))          # fondo de color
    assert not _papel_blanco(np.array([200.0, 205.0, 210.0]))         # demasiado oscuro para ser papel

"""Tests (sin modelos) de partir cajas en reglas verticales y del ajuste vertical a la tinta."""

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr.motores import recorte as rc_mod
from legereocr.motores.reconocimiento import recortar_caja


def _fuente(tam):
    try:
        return ImageFont.truetype("arialbd.ttf", tam)
    except OSError:
        return ImageFont.load_default(tam)


def _celdas(fondo=255, invertido=False):
    """Dos celdas de texto separadas por una regla vertical que atraviesa la caja entera."""
    papel, tinta = (fondo, 0) if not invertido else (0, 255)
    img = Image.new("L", (700, 120), papel)
    d = ImageDraw.Draw(img)
    d.text((20, 40), "VALOR TOTAL", fill=tinta, font=_fuente(34))
    d.rectangle((330, 0, 333, 119), fill=tinta)                    # regla de 4 px, alto completo
    d.text((360, 40), "PAGO MENSUAL", fill=tinta, font=_fuente(34))
    return np.asarray(img)


CAJA_COMPLETA = np.array([[5, 25], [695, 25], [695, 95], [5, 95]], np.float32)


def test_parte_la_caja_en_la_regla_vertical():
    img = _celdas()
    piezas = rc_mod.partir_en_reglas(img, [CAJA_COMPLETA], recortar_caja)
    assert len(piezas) == 2
    izq, der = sorted(piezas, key=lambda c: c[:, 0].min())
    assert izq[:, 0].max() < 330 and der[:, 0].min() > 333      # ninguna pieza contiene la regla
    assert izq[:, 0].max() <= 330 - rc_mod.MARGEN_CORTE + 6      # margen de 2 px al lado de la regla
    assert all(p.shape == (4, 2) for p in piezas)


def test_caja_sin_regla_pasa_intacta():
    img = Image.new("L", (700, 120), 255)
    ImageDraw.Draw(img).text((20, 40), "VALOR TOTAL PAGO MENSUAL", fill=0, font=_fuente(34))
    piezas = rc_mod.partir_en_reglas(np.asarray(img), [CAJA_COMPLETA], recortar_caja)
    assert len(piezas) == 1 and np.array_equal(piezas[0], CAJA_COMPLETA)


def test_fondo_oscuro_no_se_parte():
    """Texto invertido: los huecos entre letras no son reglas (condición de fondo claro)."""
    img = _celdas(invertido=True)
    piezas = rc_mod.partir_en_reglas(img, [CAJA_COMPLETA], recortar_caja)
    assert len(piezas) == 1


def test_caja_vertical_no_se_toca():
    vertical = np.array([[300, 5], [370, 5], [370, 110], [300, 110]], np.float32)
    piezas = rc_mod.partir_en_reglas(_celdas(), [vertical], recortar_caja)
    assert len(piezas) == 1


def test_kill_switches(monkeypatch):
    assert rc_mod.partir_reglas_activo() and rc_mod.ajuste_vertical_activo()
    monkeypatch.setenv("LEGERE_PARTIR_REGLAS", "0")
    monkeypatch.setenv("LEGERE_AJUSTE_VERTICAL", "0")
    assert not rc_mod.partir_reglas_activo() and not rc_mod.ajuste_vertical_activo()


def _linea_alta(alto_texto=24, alto_caja=120):
    img = np.full((alto_caja, 600, 3), 255, np.uint8)
    pil = Image.fromarray(img)
    ImageDraw.Draw(pil).text((20, (alto_caja - alto_texto) // 2 - 4), "$ ****9,999,999.99", fill=(0, 0, 0),
                             font=_fuente(alto_texto))
    return np.array(pil)


def test_ajuste_vertical_recorta_la_banda_de_tinta():
    alta = _linea_alta()
    ajustada = rc_mod.ajustar_vertical(alta)
    assert ajustada.shape[0] < 0.7 * alta.shape[0]
    assert ajustada.shape[1] == alta.shape[1]
    assert (ajustada < 128).sum() >= 0.98 * (alta < 128).sum()      # no pierde tinta


def test_ajuste_vertical_deja_igual_lo_cenido_y_lo_sin_tinta():
    cenida = _linea_alta(alto_texto=40, alto_caja=56)
    aj = rc_mod.ajustar_vertical(cenida)
    assert aj.shape[0] <= cenida.shape[0]
    assert (aj < 128).sum() == (cenida < 128).sum()                   # sin perder tinta
    blanco = np.full((100, 400, 3), 255, np.uint8)
    assert rc_mod.ajustar_vertical(blanco).shape == blanco.shape


def test_ajuste_vertical_ignora_la_regla_horizontal():
    alta = _linea_alta()
    alta[2:5, :, :] = 0                                             # regla horizontal de tabla pegada al borde
    ajustada = rc_mod.ajustar_vertical(alta)
    assert ajustada.shape[0] < alta.shape[0]
    assert (ajustada[:, :, 0] < 128).any(axis=1).sum() > 10        # sigue habiendo texto


# ------------------------------ lienzo propio por línea ------------------------------

def test_lotes_no_mezclan_lienzos_muy_distintos(monkeypatch):
    from types import SimpleNamespace

    from legereocr.motores.reconocimiento import FACTOR_LIENZO_MAX, Reconocedor, ancho_lote_bucket

    monkeypatch.setenv("LEGERE_REC_PX_LOTE", "0")                            # aquí se prueba la agrupación, no el tope
    rec = Reconocedor("no-existe.onnx", perfil=SimpleNamespace(rec_batch=4))
    ratios = [3.0, 25.0, 4.0, 3.5, 24.0, 3.2, 3.1, 26.0]
    lotes = rec._lotes(ratios)
    assert sorted(i for idx, _ in lotes for i in idx) == list(range(8))      # cada línea, una vez
    for idx, ancho in lotes:
        assert len(idx) <= 4
        assert ancho == max(ancho_lote_bucket(ratios[i]) for i in idx)
        propios = [ancho_lote_bucket(ratios[i]) for i in idx]
        assert max(propios) <= FACTOR_LIENZO_MAX * min(propios)              # sin relleno de lote ajeno
    # una línea corta ya no cae en el lienzo de las largas (antes: un solo lote ordenado por ratio)
    assert max(a for _, a in lotes) >= 3 * min(a for _, a in lotes)

    monkeypatch.setenv("LEGERE_LOTE_PROPIO", "0")                            # kill-switch: lote ordenado por ratio
    viejos = rec._lotes(ratios)
    assert [len(idx) for idx, _ in viejos] == [4, 4]
    assert any(ancho_lote_bucket(ratios[i]) * 2 < ancho for idx, ancho in viejos for i in idx)


def test_lotes_respetan_el_tope_de_pixeles(monkeypatch):
    from types import SimpleNamespace

    from legereocr.motores.reconocimiento import PX_LOTE_MAX, Reconocedor

    rec = Reconocedor("no-existe.onnx", perfil=SimpleNamespace(rec_batch=24))
    ratios = [33.0] * 8 + [4.0] * 20                       # 8 líneas de 1600 px y 20 cortas (lienzo 320)
    lotes = rec._lotes(ratios)
    assert sorted(i for idx, _ in lotes for i in idx) == list(range(28))     # cada línea, una vez
    for idx, ancho in lotes:
        assert len(idx) == 1 or len(idx) * ancho <= PX_LOTE_MAX              # lote ancho != 8x1600
    anchas = [idx for idx, ancho in lotes if ancho == 1600]
    assert anchas and max(len(i) for i in anchas) <= max(1, PX_LOTE_MAX // 1600)
    assert any(len(idx) >= 8 for idx, ancho in lotes if ancho == 320)        # las cortas siguen en lotes grandes
    assert {a for _, a in lotes} == {a for _, a in rec._partir_por_pixeles(lotes)}   # el lienzo no cambia

    monkeypatch.setenv("LEGERE_REC_PX_LOTE", "0")                            # kill-switch: sin tope
    assert max(len(idx) for idx, ancho in rec._lotes(ratios) if ancho == 1600) == 8


def test_tope_px_lote_invalido_se_ignora_con_aviso(monkeypatch, caplog):
    import logging
    from legereocr.motores.reconocimiento import PX_LOTE_MAX, _tope_px_lote

    monkeypatch.setenv("LEGERE_REC_PX_LOTE", "mucho")
    with caplog.at_level(logging.WARNING, logger="legereocr.motores.reconocimiento"):
        assert _tope_px_lote() == PX_LOTE_MAX
    assert any("LEGERE_REC_PX_LOTE" in r.getMessage() for r in caplog.records)


def test_tope_px_lote_escala_con_los_hilos_de_la_sesion(monkeypatch):
    from types import SimpleNamespace

    from legereocr.motores.reconocimiento import PX_LOTE_MAX, PX_POR_HILO, Reconocedor, _tope_px_lote

    monkeypatch.delenv("LEGERE_REC_PX_LOTE", raising=False)
    assert _tope_px_lote(None) == PX_LOTE_MAX                       # sin dato de hilos: el de siempre
    assert _tope_px_lote(8) == PX_LOTE_MAX == 8 * PX_POR_HILO       # 8 hilos: lo ya medido
    assert _tope_px_lote(32) == PX_LOTE_MAX                         # nunca sube del tope
    assert _tope_px_lote(1) == PX_POR_HILO < 640                    # 1 hilo: una línea de lienzo ancho por lote
    monkeypatch.setenv("LEGERE_REC_PX_LOTE", "1000")
    assert _tope_px_lote(1) == 1000                                 # la variable manda

    monkeypatch.delenv("LEGERE_REC_PX_LOTE")
    ratios = [4.0] * 12                                             # 12 líneas con lienzo 320
    uno = Reconocedor("no-existe.onnx", perfil=SimpleNamespace(rec_batch=8, intra_op=1))
    assert [len(i) for i, _ in uno._lotes(ratios)] == [1] * 12      # 1 hilo: una a una
    ocho = Reconocedor("no-existe.onnx", perfil=SimpleNamespace(rec_batch=8, intra_op=8))
    assert [len(i) for i, _ in ocho._lotes(ratios)] == [8, 4]       # 8 hilos: como antes

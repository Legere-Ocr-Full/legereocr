"""Tests (sin modelos) del texto justificado: partir cajas en huecos anchos y orden de columnas de palabras sueltas."""

import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from legereocr.motores import recorte as rc_mod
from legereocr.motores.reconocimiento import recortar_caja
from legereocr.post import orden
from legereocr.tipos import Linea


def _fuente(tam):
    try:
        return ImageFont.truetype("arial.ttf", tam)
    except OSError:
        return ImageFont.load_default(tam)


def _renglon(palabras, hueco, tam=28):
    img = Image.new("L", (900, 60), 255)
    d = ImageDraw.Draw(img)
    x = 10
    for p in palabras:
        d.text((x, 10), p, fill=0, font=_fuente(tam))
        x += d.textlength(p, font=_fuente(tam)) + hueco
    return np.asarray(img)


CAJA = np.array([[2, 2], [898, 2], [898, 58], [2, 58]], np.float32)


def test_hueco_ancho_parte_la_caja_en_palabras():
    img = _renglon(["contrato", "servicio", "entrega"], hueco=90)
    piezas, recortes = rc_mod.partir_en_huecos([CAJA], [recortar_caja(img, CAJA)])
    assert len(piezas) == len(recortes) == 3
    xs = [float(p[:, 0].min()) for p in piezas]
    assert xs == sorted(xs)


def test_espacio_normal_no_parte():
    img = _renglon(["contrato", "servicio", "entrega"], hueco=9)
    assert len(rc_mod.partir_en_huecos([CAJA], [recortar_caja(img, CAJA)])[0]) == 1


def test_caja_vertical_o_corta_pasan_intactas():
    img = _renglon(["a", "b"], hueco=90)
    vertical = np.array([[2, 2], [40, 2], [40, 58], [2, 58]], np.float32)
    assert len(rc_mod.partir_en_huecos([vertical], [recortar_caja(img, vertical)])[0]) == 1


def test_partir_huecos_es_opt_in(monkeypatch):
    monkeypatch.delenv("LEGERE_PARTIR_HUECOS", raising=False)
    assert not rc_mod.partir_huecos_activo()
    monkeypatch.setenv("LEGERE_PARTIR_HUECOS", "1")
    assert rc_mod.partir_huecos_activo()


def _palabra(texto, x0, y0, ancho=130, alto=30):
    return Linea(texto=texto, caja=(x0, y0, x0 + ancho, y0 + alto), confianza=0.99, palabras=[])


def _columna(rng, prefijo, x0, filas, ancho_col=510, alto=30):
    """Texto justificado: palabras de ancho variable, huecos de 30-90 px (hasta 3 alturas) que no se alinean."""
    out = []
    for fila in range(filas):
        y = 100 + fila * 45
        ws = [rng.randint(110, 150) for _ in range(3)]
        hueco = (ancho_col - sum(ws)) / 2
        x = x0
        for k, w in enumerate(ws):
            out.append(_palabra(f"{prefijo}{fila}{k}", x, y, w, alto))
            x += w + hueco
    return out


def test_columna_justificada_de_palabras_sueltas_cuenta_como_ancha(monkeypatch):
    """Una caja por palabra con huecos de hasta 3 alturas sigue siendo un renglon de ancho de columna.

    Con el hueco maximo de renglon en 1.5 alturas (el valle X) la columna no se reconocia y las columnas
    se intercalaban fila a fila.
    """
    monkeypatch.setenv("LEGERE_PARTIR_HUECOS", "1")
    rng = random.Random(3)
    col = _columna(rng, "i", 100, 8)
    filas, ancha = orden._filas_y_ancho(col)
    assert len(filas) == 8 and ancha


def test_formulario_con_hueco_etiqueta_valor_no_se_vuelve_columna():
    """Etiqueta y valor separados por >= 5 alturas siguen sin sumar como un renglon ancho."""
    lado = []
    for fila in range(6):
        y = 100 + fila * 45
        lado.append(_palabra(f"e{fila}", 100, y, 90))
        lado.append(_palabra(f"v{fila}", 100 + 90 + 200, y, 90))
    assert not orden._filas_y_ancho(lado)[1]


def test_reunir_piezas_une_los_huecos_chicos(monkeypatch):
    from legereocr.motores.reconocimiento import LineaRec
    from legereocr.tipos import Palabra

    monkeypatch.setenv("LEGERE_FACTOR_UNION", "5")   # los huecos de la prueba (~3 altos) cuentan como palabra
    img = _renglon(["contrato", "servicio", "entrega"], hueco=90)
    otra = np.array([[2, 100], [898, 100], [898, 158], [2, 158]], np.float32)
    piezas, recortes, grupos = rc_mod.partir_en_huecos(
        [CAJA, otra], [recortar_caja(img, CAJA), np.full((58, 400, 3), 255, np.uint8)], con_grupos=True)
    assert grupos[:3] == [0, 0, 0] and grupos[3] == 1
    textos = ["contrato", "servicio", "entrega", "suelta"]
    recs = []
    for t, p in zip(textos, piezas):
        x0, x1 = float(p[:, 0].min()), float(p[:, 0].max())
        recs.append(LineaRec(texto=t, confianza=0.9, caja=(x0, 2.0, x1, 58.0),
                             posiciones_x=[x0 + 1.0] * len(t),
                             palabras=[Palabra(texto=t, caja=(x0, 2.0, x1, 58.0), confianza=0.9)]))
    unidas = rc_mod.reunir_piezas(recs, grupos)
    assert [u.texto for u in unidas] == ["contrato servicio entrega", "suelta"]
    assert len(unidas[0].posiciones_x) == len(unidas[0].texto)
    assert [w.texto for w in unidas[0].palabras] == ["contrato", "servicio", "entrega"]
    assert unidas[1] is recs[3]


def test_reunir_es_el_defecto_con_el_partido_activo(monkeypatch):
    monkeypatch.delenv("LEGERE_REUNIR_HUECOS", raising=False)
    assert rc_mod.reunir_activo()
    monkeypatch.setenv("LEGERE_REUNIR_HUECOS", "0")
    assert not rc_mod.reunir_activo()


def test_huecos_grandes_quedan_como_lineas_propias(monkeypatch):
    monkeypatch.setenv("LEGERE_FACTOR_UNION", "1.0")
    img = _renglon(["contrato", "servicio", "entrega"], hueco=90)
    _, _, grupos = rc_mod.partir_en_huecos([CAJA], [recortar_caja(img, CAJA)], con_grupos=True)
    assert grupos == [0, 1, 2]

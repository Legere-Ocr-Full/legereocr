"""Casillas: detección y estado con imágenes SINTÉTICAS (PIL/numpy), sin modelos ni datos reales."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark" / "casillas"))

import sintetico  # noqa: E402

from legereocr import casillas  # noqa: E402


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def _emparejar(det, verdad):
    pares = []
    for v in verdad:
        mejor = max(det, key=lambda c: _iou(v["caja"], c.caja), default=None)
        if mejor is not None and _iou(v["caja"], mejor.caja) >= 0.5:
            pares.append((v, mejor))
    return pares


def test_pesos_empaquetados_cargan():
    red = casillas._red()
    assert red is not None
    assert red["W1"].shape[0] == casillas._N_VEC
    assert red["W2"].shape[1] == len(casillas._CLASES)


def test_pagina_en_blanco_sin_casillas():
    assert casillas.detectar_casillas(np.full((300, 400), 255, np.uint8)) == []
    assert casillas.detectar_casillas(np.zeros((0, 0), np.uint8)) == []


@pytest.mark.parametrize("dpi", [150, 300])
def test_estado_binario_y_recall(dpi):
    rng = random.Random(4242 + dpi)
    ok = tot = hit = n = 0
    for _ in range(4):
        img, verdad = sintetico.pagina(rng, dpi, "medio", formas=("cuadrada",))
        det = casillas.detectar_casillas(img)
        pares = _emparejar(det, verdad)
        n += len(verdad)
        hit += len(pares)
        for v, c in pares:
            tot += 1
            ok += (c.estado == "vacia") == (v["estado"] == "vacia") and c.estado != "dudosa"
    assert hit / n >= 0.9
    assert ok / tot >= 0.93


def test_marcas_distinguidas_a_300dpi_limpio():
    rng = random.Random(77)
    img, verdad = sintetico.pagina(rng, 300, "limpio", formas=("cuadrada",), estados=("vacia", "x", "visto"))
    det = casillas.detectar_casillas(img)
    pares = _emparejar(det, verdad)
    assert len(pares) >= 0.9 * len(verdad)
    buenos = sum(1 for v, c in pares
                 if (v["estado"] == "vacia" and c.estado == "vacia")
                 or (v["estado"] != "vacia" and c.estado == "marcada" and c.marca == v["estado"]))
    assert buenos / len(pares) >= 0.9


def test_a_dict_y_anotar_pagina():
    from legereocr.tipos import Pagina, Transformacion

    rng = random.Random(5)
    img, _ = sintetico.pagina(rng, 200, "limpio", formas=("cuadrada",))
    pag = Pagina(indice=0, ancho=img.shape[1], alto=img.shape[0], lineas=[], transformacion=Transformacion())
    casillas.anotar_pagina(pag, img)
    cs = pag.diagnostico["casillas"]
    assert cs and set(cs[0]) == {"caja", "forma", "estado", "marca", "confianza"}
    assert cs[0]["estado"] in {"vacia", "marcada", "tachada", "dudosa"}


def test_texto_sin_casillas_no_inventa():
    """Un renglón de texto corrido no debe producir casillas."""
    from PIL import Image, ImageDraw, ImageFont

    f = ImageFont.truetype("arial.ttf", 30)
    im = Image.new("L", (1200, 200), 255)
    d = ImageDraw.Draw(im)
    d.text((20, 20), "Observaciones Dirección Oficio Compra Doc OD", fill=0, font=f)
    d.text((20, 100), "Contrato Radicado Cédula Opción Ordinario", fill=0, font=f)
    assert len(casillas.detectar_casillas(np.asarray(im))) <= 1


def test_filtro_de_palabra_conserva_x_suelta_y_marca_aislada():
    caja = (100.0, 100.0, 130.0, 130.0)
    tinta = np.zeros((300, 600), dtype=bool)
    tinta[100:130, 100:130] = True                      # la marca
    tinta[100:130, 200:230] = True                      # el texto, tras un hueco de 70 px
    # una 'X' suelta leída con confianza es una casilla marcada, no una letra
    assert not casillas._parte_de_palabra(caja, [((95.0, 95.0, 135.0, 135.0), 0.95, 1, "X")], tinta)
    # una letra suelta cualquiera sí es texto
    assert casillas._parte_de_palabra(caja, [((95.0, 95.0, 135.0, 135.0), 0.95, 1, "L")], tinta)
    # la marca fundida con la palabra de al lado, con hueco, se conserva
    assert not casillas._parte_de_palabra(caja, [((95.0, 95.0, 240.0, 135.0), 0.95, 9, "Xabcdefgh")], tinta)
    # la letra pegada a otra dentro de la palabra es texto
    tinta[100:130, 132:160] = True
    assert casillas._parte_de_palabra(caja, [((95.0, 95.0, 240.0, 135.0), 0.95, 9, "Mabcdefgh")], tinta)


def test_o_suelta_pegada_al_texto_por_ambos_lados_es_letra():
    caja = (100.0, 100.0, 130.0, 130.0)
    pal = [((95.0, 95.0, 135.0, 135.0), 0.95, 1, "O")]
    tinta = np.zeros((300, 600), dtype=bool)
    tinta[100:130, 100:130] = True                      # la 'O'
    tinta[100:130, 70:90] = True                        # palabra a 10 px (0.33 del ancho)
    tinta[100:130, 142:170] = True                      # palabra a 12 px
    assert casillas._parte_de_palabra(caja, pal, tinta)
    # con un lado libre (margen o celda) es una casilla redonda
    tinta[100:130, 70:90] = False
    assert not casillas._parte_de_palabra(caja, pal, tinta)
    # con un hueco amplio a los dos lados también
    tinta[100:130, 142:170] = False
    tinta[100:130, 200:230] = True
    tinta[100:130, 20:50] = True
    assert not casillas._parte_de_palabra(caja, pal, tinta)
    # la regla solo afecta a O/0/o: una X suelta con vecinos pegados se conserva como antes
    tinta[100:130, 70:90] = True
    tinta[100:130, 142:170] = True
    assert not casillas._parte_de_palabra(caja, [((95.0, 95.0, 135.0, 135.0), 0.95, 1, "X")], tinta)


def _fila_con_marca(fondo_marca: int):
    """Marca de 30 px entre cuatro 'letras' de 14 px de alto apoyadas en la línea base y=126."""
    tinta = np.zeros((300, 600), dtype=bool)
    for x in (60, 82, 142, 156):
        tinta[112:126, x:x + 8] = True
    tinta[fondo_marca - 30:fondo_marca, 100:130] = True
    return (100.0, float(fondo_marca - 30), 130.0, float(fondo_marca)), tinta


def test_o_apoyada_en_la_linea_base_es_letra_y_la_que_asoma_es_casilla():
    pal = [((95.0, 95.0, 135.0, 135.0), 0.95, 1, "o")]
    caja, tinta = _fila_con_marca(126)                  # fondo a la altura de las letras vecinas
    assert casillas._parte_de_palabra(caja, pal, tinta)
    caja, tinta = _fila_con_marca(131)                  # asoma 5 px por debajo de la línea base
    assert not casillas._parte_de_palabra(caja, pal, tinta)
    # un píxel de diferencia cabe en la tolerancia (desenfoque, redondeo)
    caja, tinta = _fila_con_marca(127)
    assert casillas._parte_de_palabra(caja, pal, tinta)


def test_forma_o_apagada_vuelve_al_solo_hueco(monkeypatch):
    monkeypatch.setattr(casillas, "_FORMA_O", False)
    caja, tinta = _fila_con_marca(131)
    assert casillas._parte_de_palabra(caja, [((95.0, 95.0, 135.0, 135.0), 0.95, 1, "o")], tinta)


def test_linea_base_sin_vecinas_suficientes_no_decide():
    caja = (100.0, 100.0, 130.0, 130.0)
    tinta = np.zeros((300, 600), dtype=bool)
    tinta[100:130, 100:130] = True
    tinta[112:126, 82:90] = True                        # una sola vecina
    assert casillas._apoyada_en_la_linea(caja, tinta)


def test_rescates_apagados_por_defecto_y_ayudantes():
    from legereocr import casillas as c
    assert c._ALINEADAS is False and c._TEXTO_VECINO is False and c._PLANTILLAS is False
    assert c._CIERRE == 0 and c._INCLINACIONES == ()
    elegidas = [((100, 100, 120, 120), "cuadrada", "vacia", "", 0.9)]
    assert c._alineada((100, 150, 120, 170), elegidas)          # misma columna, mismo tamano
    assert not c._alineada((300, 400, 320, 420), elegidas)
    palabras = [((130, 98, 150, 122), 0.9, 2, "Si")]
    assert c._con_texto_vecino((100, 100, 120, 120), palabras)
    assert not c._con_texto_vecino((400, 100, 420, 120), palabras)

"""Ruta directa de tickets: compuerta por geometría de cajas, kill-switch y filas del Markdown de un ticket
(``benchmark/recibos/RESULTADOS-recibos3-oct23.md``). Datos sintéticos."""
from __future__ import annotations

import numpy as np

from legereocr import recibo_auto
from legereocr.salidas.layout_texto import filas_compactas
from legereocr.salidas.markdown import markdown_pagina
from legereocr.tipos import Linea, Pagina, Transformacion


def _caja(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def _ticket(n=14, ancho=864, alto=1296):
    """Columna de nombres cortos a la izquierda y de importes pegados al borde derecho."""
    cajas = []
    for i in range(n):
        y = 100 + i * 40
        cajas.append(_caja(120, y, 210, y + 26))
        cajas.append(_caja(560, y, 650, y + 26))
    return cajas, alto, ancho


def _documento(n=45, ancho=2480, alto=3508):
    """Párrafos de líneas largas a todo lo ancho."""
    cajas = [_caja(200, 200 + i * 60, 2200, 200 + i * 60 + 40) for i in range(n)]
    return cajas, alto, ancho


def test_el_ticket_dispara_y_el_documento_no():
    cajas, alto, ancho = _ticket()
    assert recibo_auto.es_ticket_geometria(recibo_auto.rasgos_geometria(cajas, alto, ancho))
    cajas, alto, ancho = _documento()
    assert not recibo_auto.es_ticket_geometria(recibo_auto.rasgos_geometria(cajas, alto, ancho))


def test_pocas_o_demasiadas_cajas_no_disparan():
    cajas, alto, ancho = _ticket(n=2)
    assert not recibo_auto.es_ticket_geometria(recibo_auto.rasgos_geometria(cajas, alto, ancho))
    cajas, alto, ancho = _ticket(n=40)                   # 80 cajas: más que un ticket
    assert not recibo_auto.es_ticket_geometria(recibo_auto.rasgos_geometria(cajas, alto, ancho))


def test_sin_cajas_no_falla():
    r = recibo_auto.rasgos_geometria([], 100, 100)
    assert r["cajas"] == 0 and not recibo_auto.es_ticket_geometria(r)


def test_kill_switch(monkeypatch):
    monkeypatch.delenv("LEGERE_RECIBO_DIRECTO", raising=False)
    assert recibo_auto.directo_activo()                  # por defecto ENCENDIDA
    monkeypatch.setenv("LEGERE_RECIBO_DIRECTO", "1")
    assert recibo_auto.directo_activo()
    monkeypatch.setenv("LEGERE_RECIBO_DIRECTO", "0")
    assert not recibo_auto.directo_activo()


def test_legere_por_defecto_lleva_la_ruta_directa_y_el_interruptor_la_quita(monkeypatch):
    from legereocr import Legere
    monkeypatch.delenv("LEGERE_RECIBO_DIRECTO", raising=False)
    ocr = Legere()
    try:
        assert ocr._auto_recibo_directo
    finally:
        ocr.cerrar()
    monkeypatch.setenv("LEGERE_RECIBO_DIRECTO", "0")
    ocr = Legere()
    try:
        assert not ocr._auto_recibo_directo
    finally:
        ocr.cerrar()
    ocr = Legere(rec_modelo="rec_latin")               # con un reconocedor pedido no aplica
    try:
        assert not ocr._auto_recibo_directo
    finally:
        ocr.cerrar()


def _pagina(diag):
    def ln(t, x0, y0, x1, y1):
        return Linea(t, (x0, y0, x1, y1), 0.99, [])
    lineas = [ln("1 CAFE", 100, 100, 300, 130), ln("15,000", 500, 103, 640, 133),
              ln("TE", 100, 150, 180, 180), ln("8,000", 520, 152, 640, 182)]
    return Pagina(indice=0, ancho=800, alto=400, lineas=lineas, transformacion=Transformacion(), diagnostico=diag)


def test_filas_compactas_juntan_nombre_e_importe():
    assert filas_compactas(_pagina({})) == ["1 CAFE  15,000", "TE  8,000"]


def test_markdown_de_ticket_sale_por_filas_solo_si_la_ruta_lo_marco():
    assert markdown_pagina(_pagina({"recibo_directo": {}})) == "1 CAFE  15,000  \nTE  8,000"
    assert markdown_pagina(_pagina({})) != "1 CAFE  15,000  \nTE  8,000"


# --- Verificación independiente (entrada degenerada: la compuerta nunca rompe la lectura) -------------------------

import pytest  # noqa: E402


@pytest.mark.parametrize("cajas", [
    [_caja(np.nan, 0, 10, 10)] * 8,                     # NaN
    [_caja(0, 0, np.inf, 10)] * 8,                      # infinito
    [_caja(5, 5, 5, 5)] * 8,                            # cajas de área cero
    [_caja(10, 10, 0, 0)] * 8,                          # invertidas
    [_caja(-50, -50, 20, 20)] * 8,                      # fuera de la imagen
    [_caja(0, 0, 10, 10)] * 3,                          # justo el mínimo de rasgos
])
def test_rasgos_con_cajas_degeneradas_no_fallan_ni_disparan(cajas):
    try:
        r = recibo_auto.rasgos_geometria(cajas, 1000, 700)
    except ValueError:
        return                                          # el llamador (api) lo atrapa: ver la prueba siguiente
    assert not recibo_auto.es_ticket_geometria(r)


def test_dimensiones_nulas_no_fallan():
    assert not recibo_auto.es_ticket_geometria(recibo_auto.rasgos_geometria(_ticket()[0], 0, 0))
    assert not recibo_auto.es_ticket_geometria(recibo_auto.rasgos_geometria(_ticket()[0], 1000, 0))


def test_un_detector_roto_deja_el_camino_normal():
    from legereocr import Legere

    class Roto:
        def detectar(self, *a, **k):
            raise RuntimeError("detector roto")

    ocr = Legere()
    img = np.full((900, 700, 3), 255, np.uint8)
    try:
        assert ocr._recibo_directo(object(), {}, None, Roto(), (img, 0, {}, 0.0, {})) is None
    finally:
        ocr.cerrar()


@pytest.mark.parametrize("alto,ancho", [(1000, 700), (700, 1000), (700, 700), (601, 3), (599, 400), (400, 599), (0, 0), (1, 5000)])
def test_filtros_baratos_coinciden_con_los_criterios_de_la_compuerta(alto, ancho, monkeypatch):
    """Si el filtro barato descarta, la compuerta completa jamás habría disparado (con cajas que cumplen todo lo demás)."""
    monkeypatch.setenv("LEGERE_COMPUERTA_PAPEL", "0")
    cajas, _, _ = _ticket()
    r = recibo_auto.rasgos_geometria(cajas, alto, ancho)
    if not recibo_auto.pasa_filtros_baratos(alto, ancho):
        assert not recibo_auto.es_ticket_geometria(r)
    if max(alto, ancho) >= recibo_auto.LADO_MINIMO:
        assert recibo_auto.pasa_filtros_baratos(alto, ancho) == (r["alto_ancho"] >= recibo_auto.DIR_MIN_ALTO_ANCHO)


@pytest.mark.parametrize("alto,ancho,hoja", [
    (3300, 2550, True),      # Carta a 300 dpi
    (3508, 2480, True),      # A4 a 300 dpi
    (3200, 2473, True),      # Carta al tope de trabajo
    (3200, 2263, True),      # A4 al tope de trabajo
    (3199, 2399, False),     # foto 4:3 de celular, mismo tamaño: sigue por la compuerta
    (4000, 3000, False),
    (1280, 907, False),      # forma de A4 pero 1.2 Mpx: un recorte de ticket
    (2000, 1000, False),
    (3000, 2000, False),     # 3:2
    (3300, 2550 * 3, False), # horizontal
])
def test_hoja_de_papel_se_salta_la_compuerta(alto, ancho, hoja):
    assert recibo_auto.es_hoja_de_papel(alto, ancho) is hoja
    assert (not recibo_auto.pasa_filtros_baratos(alto, ancho)) is (hoja or alto < ancho)


def test_hoja_de_papel_no_detecta_y_el_interruptor_la_devuelve(monkeypatch):
    from legereocr import Legere

    class Cuenta:
        n = 0

        def detectar(self, *a, **k):
            Cuenta.n += 1
            return []

    ocr = Legere()
    img = np.full((3300, 2550, 3), 255, np.uint8)
    try:
        assert ocr._recibo_directo(object(), {}, None, Cuenta(), (img, 0, {}, 0.0, {})) is None
        assert Cuenta.n == 0
        monkeypatch.setenv("LEGERE_COMPUERTA_PAPEL", "0")
        assert ocr._recibo_directo(object(), {}, None, Cuenta(), (img, 0, {}, 0.0, {})) is None
        assert Cuenta.n == 1
    finally:
        ocr.cerrar()

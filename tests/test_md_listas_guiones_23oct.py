"""Markdown: guion de compuesto entre renglones y continuación de un ítem de lista (revisión visual del 23-oct)."""
from __future__ import annotations

import importlib

from legereocr.post.parrafos import texto_parrafo, unir_renglones
from legereocr.tipos import Bloque, Linea

md = importlib.import_module("legereocr.salidas.markdown")


def _l(texto, x0, y0, x1, y1):
    return Linea(texto=texto, caja=(x0, y0, x1, y1), confianza=0.99, palabras=[])


def test_guion_de_compuesto_o_rango_se_pega_y_el_de_corte_se_quita():
    assert unir_renglones("Al-", "Haymann et al.") == "Al-Haymann et al."
    assert unir_renglones("páginas 153-", "160") == "páginas 153-160"
    assert unir_renglones("dere-", "cho") == "derecho"
    assert unir_renglones("guion suelto -", "Otra") == "guion suelto - Otra"
    assert unir_renglones("fin.", "Otra") == "fin. Otra"
    assert texto_parrafo([_l("según Al-", 0, 0, 100, 20), _l("Haymann y otros", 0, 24, 100, 44)]) == \
        "según Al-Haymann y otros"


def test_renglon_que_sigue_a_la_vineta_continua_el_item():
    lineas = [_l("• primer punto que no cabe en un solo", 100, 100, 560, 120),
              _l("renglón y sigue aquí", 122, 124, 400, 144),
              _l("• segundo punto", 100, 150, 400, 170)]
    salida = md._render_lista(Bloque(tipo="lista", caja=(100, 100, 560, 170), lineas=lineas))
    assert salida.splitlines() == ["- primer punto que no cabe en un solo renglón y sigue aquí", "- segundo punto"]


def test_lista_sin_vinetas_deja_un_item_por_fila():
    lineas = [_l("uno", 100, 100, 300, 120), _l("dos", 122, 124, 300, 144)]
    salida = md._render_lista(Bloque(tipo="lista", caja=(100, 100, 300, 144), lineas=lineas))
    assert salida.splitlines() == ["- uno", "- dos"]


def test_bloque_de_region_tambien_pega_el_compuesto():
    """Los párrafos que vienen de las regiones de la red usan ``Bloque.texto()``: la misma regla."""
    b = Bloque(tipo="parrafo", caja=(0, 0, 100, 44), lineas=[_l("for Om Al-", 0, 0, 100, 20), _l("Haymann). Sewage", 0, 24, 100, 44)])
    assert b.texto() == "for Om Al-Haymann). Sewage"

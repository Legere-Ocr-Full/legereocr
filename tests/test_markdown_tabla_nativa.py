"""Una tabla que perdería palabras de una página NATIVA no reemplaza a su texto."""

from __future__ import annotations

from legereocr.salidas.markdown import markdown_pagina
from legereocr.tipos import Linea, Pagina, Transformacion


def _pagina(tablas, origen="nativo"):
    textos = ["Item Cantidad", "Papel 10", "Tinta 20"]
    lineas = [Linea(texto=t, caja=(100.0, 100.0 + 40 * i, 400.0, 130.0 + 40 * i),
                    confianza=1.0, palabras=[], orden=i) for i, t in enumerate(textos)]
    p = Pagina(indice=0, ancho=600, alto=800, lineas=lineas,
               transformacion=Transformacion(), origen_texto=origen)
    p.tablas = tablas
    return p


_REGION = (50.0, 50.0, 450.0, 250.0)


def test_tabla_completa_reemplaza_al_texto():
    tabla = {"encabezados": ["Item", "Cantidad"],
             "registros": [{"Item": "Papel", "Cantidad": "10"},
                           {"Item": "Tinta", "Cantidad": "20"}],
             "region": _REGION, "dudosa": False}
    md = markdown_pagina(_pagina([tabla]))
    assert "| Papel | 10 |" in md and md.count("Tinta") == 1


def test_tabla_que_pierde_palabras_deja_el_texto():
    tabla = {"encabezados": ["Item", "Cantidad"],
             "registros": [{"Item": "Papel", "Cantidad": "10"}],   # falta la fila de Tinta
             "region": _REGION, "dudosa": False}
    md = markdown_pagina(_pagina([tabla]))
    assert "Tinta" in md and "20" in md
    assert "| Papel | 10 |" not in md


def test_en_pagina_ocr_la_regla_no_aplica():
    tabla = {"encabezados": ["Item", "Cantidad"],
             "registros": [{"Item": "Papel", "Cantidad": "10"}],
             "region": _REGION, "dudosa": False}
    md = markdown_pagina(_pagina([tabla], origen="ocr"))
    assert "| Papel | 10 |" in md

"""Frase de formulario («con domicilio en: ____, de la población ____») que el Markdown partía en campos (defecto G3).

Sin modelos: páginas sintéticas de geometría pura. Los datos son inventados.
"""

from __future__ import annotations

import re

from legereocr.salidas.markdown import OpcionesMd, _es_continuacion, markdown_pagina
from legereocr.tipos import Linea, Pagina, Transformacion


def L(texto, x0, y0, x1, y1):
    return Linea(texto=texto, caja=(float(x0), float(y0), float(x1), float(y1)), confianza=0.98, palabras=[])


def _pagina(lineas):
    return Pagina(indice=0, ancho=1000, alto=1400, lineas=lineas, transformacion=Transformacion())


def _frase(colon: str = ":"):
    return _pagina([
        L("SOLICITUD DE COPIA", 300, 40, 700, 92),
        L("D/Dª", 100, 200, 180, 240), L("Ana Prueba", 200, 200, 400, 240),
        L(", con DNI 11111111 , con domicilio", 430, 200, 900, 240),
        L(f"en{colon}", 100, 280, 160, 320), L("Calle falsa 12", 200, 280, 480, 320),
        L(", de la población Ciudad Uno", 100, 360, 600, 400),
        L(f"CP{colon}", 100, 440, 190, 480), L("11111", 230, 440, 330, 480),
        L(", con teléfono móvil 3000000", 100, 520, 600, 560),
    ])


def _parrafos(md):
    return [p.strip() for p in re.split(r"\n\s*\n", md) if p.strip()]


def test_frase_entera_sin_parrafos_huerfanos():
    for colon in (":", ""):
        md = markdown_pagina(_frase(colon), OpcionesMd())
        assert not [p for p in _parrafos(md) if p[0] == ","], md
        plano = " ".join(md.split())
        assert "con domicilio en" in plano and "Calle falsa 12 , de la población Ciudad Uno" in plano
        assert "**en:**" not in md
        assert "**CP:** 11111" in md                       # un campo de verdad sigue siendo campo


def test_sin_frases_conserva_el_comportamiento_anterior():
    md = markdown_pagina(_frase(":"), OpcionesMd(frases=False))
    assert "**en:**" in md


def test_tel_y_fax_tras_un_valor_siguen_siendo_campo():
    pag = _pagina([
        L("Nombre:", 100, 200, 260, 240), L("Ana Prueba", 400, 200, 650, 240),
        L("tel:", 100, 260, 200, 300), L("3000000", 400, 260, 600, 300),
        L("fax:", 100, 320, 200, 360), L("4000000", 400, 320, 600, 360),
        L("nº:", 100, 380, 200, 420), L("55", 400, 380, 500, 420),
    ])
    md = markdown_pagina(pag, OpcionesMd())
    for etiqueta, valor in (("Nombre", "Ana Prueba"), ("tel", "3000000"), ("fax", "4000000"), ("nº", "55")):
        assert f"**{etiqueta}:** {valor}" in md, md


def test_tel_tras_etiqueta_con_dos_puntos_y_valor_en_renglon_aparte():
    pag = _pagina([
        L("Nombre:", 100, 200, 260, 240), L("Ana Prueba", 400, 200, 650, 240),
        L("tel:", 100, 260, 200, 300), L("3000000", 400, 260, 600, 300),
    ])
    md = markdown_pagina(pag, OpcionesMd())
    assert "**tel:** 3000000" in md and "**Nombre:** Ana Prueba" in md


def test_par_en_medio_de_la_fila_sale_en_linea():
    pag = _pagina([
        L("Serie:", 100, 120, 260, 160), L("AB-77", 400, 120, 600, 160),
        L("Vivo en", 100, 200, 250, 240), L("ciudad:", 280, 200, 400, 240),
        L("Bogota", 420, 200, 560, 240), L("desde ayer", 590, 200, 800, 240),
    ])
    md = markdown_pagina(pag, OpcionesMd())
    assert "Vivo en **ciudad:** Bogota desde ayer" in md, md
    assert "**ciudad:** Bogota desde" in md and len(_parrafos(md)) <= 2


def test_es_continuacion():
    assert _es_continuacion(", de la población") and _es_continuacion("  en Calle")
    assert not _es_continuacion("En Calle") and not _es_continuacion("**CP:** 1") and not _es_continuacion("")


def test_etiqueta_vacia_antes_de_un_par_no_se_pega_en_linea():
    pag = _pagina([
        L("Principal course at the university", 100, 120, 600, 160),
        L("Full course title:", 100, 200, 300, 240), L("Campus:", 600, 200, 690, 240),
        L("Universitaet Uno", 710, 200, 900, 240),
    ])
    md = markdown_pagina(pag, OpcionesMd())
    assert "title: **Campus:**" not in md, md
    assert "**Campus:** Universitaet Uno" in md, md


def test_cada_campo_arranca_renglon_y_la_continuacion_sigue_al_valor():
    # con un solo salto entre pares, el Markdown renderizado los pegaba en un renglón («**Objeto:** … **Valor:** …»)
    pag = _pagina([
        L("Objeto:", 100, 200, 230, 240), L("Compra de elementos de oficina.", 250, 200, 800, 240),
        L("Valor en letras:", 100, 260, 330, 300), L("DIEZ MILLONES CIEN MIL", 350, 260, 800, 300),
        L("PESOS M/CTE ($ 10.100.000).", 100, 320, 620, 360),
    ])
    md = markdown_pagina(pag, OpcionesMd())
    assert "oficina.  \n**Valor en letras:**" in md, repr(md)        # salto duro de Markdown antes del par
    assert "CIEN MIL\nPESOS M/CTE" in md, repr(md)                     # la continuación sigue en la misma frase

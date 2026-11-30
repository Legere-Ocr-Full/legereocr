"""Párrafos por geometría, desguionado y márgenes (post/parrafos.py) dentro del Markdown."""
from legereocr.post.parrafos import es_margen, es_numero_pagina, partir_parrafos, texto_parrafo
from legereocr.salidas.markdown import OpcionesMd, markdown_pagina
from legereocr.tipos import Linea, Pagina, Transformacion


def _l(texto, x0, y0, x1=900, alto=30):
    return Linea(texto=texto, caja=(x0, y0, x1, y0 + alto), confianza=0.99, palabras=[], orden=-1)


def test_hueco_grande_abre_parrafo():
    lineas = [_l("uno dos tres", 100, 100), _l("cuatro cinco seis", 100, 134),
              _l("siete ocho nueve", 100, 168), _l("nuevo párrafo aquí", 100, 230)]
    assert [len(p) for p in partir_parrafos(lineas)] == [3, 1]


def test_sangria_de_primera_linea_abre_parrafo():
    lineas = [_l("uno dos tres cuatro", 100, 100), _l("cinco seis siete ocho", 100, 134),
              _l("nuevo con sangría", 160, 168), _l("sigue el nuevo", 100, 202)]
    assert [len(p) for p in partir_parrafos(lineas)] == [2, 2]


def test_linea_corta_con_punto_cierra_parrafo():
    lineas = [_l("uno dos tres cuatro", 100, 100), _l("cinco seis.", 100, 134, x1=400),
              _l("otro que empieza", 100, 168), _l("y termina bien", 100, 202)]
    assert [len(p) for p in partir_parrafos(lineas)] == [2, 2]


def test_texto_corrido_no_se_parte():
    lineas = [_l(f"renglón {i}", 100, 100 + 34 * i) for i in range(6)]
    assert len(partir_parrafos(lineas)) == 1


def test_desguionado():
    assert texto_parrafo([_l("la organi-", 0, 0), _l("zación dijo", 0, 40)]) == "la organización dijo"
    assert texto_parrafo([_l("ex-", 0, 0), _l("Presidente", 0, 40)]) == "ex-Presidente"   # compuesto: el guion se queda y pega


def test_margen_y_folio():
    assert es_margen(_l("Informe", 100, 20), 1400)
    assert es_margen(_l("12", 500, 1360), 1400)
    assert not es_margen(_l("cuerpo", 100, 600), 1400)
    assert es_numero_pagina("12") and es_numero_pagina("- 3 -") and es_numero_pagina("4 / 10")
    assert not es_numero_pagina("Tabla 3")


def test_markdown_parrafos_y_sin_margenes():
    lineas = [_l("Cabecera del informe", 100, 20),
              _l("uno dos tres cuatro cinco seis siete", 100, 200), _l("ocho nueve diez once doce.", 100, 234, x1=500),
              _l("segundo párrafo con otras ideas largas", 100, 268), _l("y su final de párrafo cierra.", 100, 302),
              _l("14", 500, 1360)]
    pagina = Pagina(indice=0, ancho=1000, alto=1400, lineas=lineas, transformacion=Transformacion())
    md = markdown_pagina(pagina, OpcionesMd(parrafos=True, sin_margenes=True))
    assert "Cabecera" not in md and "14" not in md
    assert md.count("\n\n") == 1
    assert markdown_pagina(pagina).count("\n\n") != 1 or "Cabecera" in markdown_pagina(pagina)

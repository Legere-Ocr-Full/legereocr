"""Tamaño de título por ancho de letra (post/titulos.py + Markdown): no depende de la altura de la caja."""
from legereocr.post.titulos import avance, tamano_relativo
from legereocr.salidas.markdown import OpcionesMd, markdown_pagina
from legereocr.tipos import Linea, Pagina, Transformacion


def _linea(texto, y0, cuerpo_px, alto=None):
    """Línea con el ancho que daría la letra de ``cuerpo_px`` píxeles; ``alto`` aparte (la caja de OCR lo desvía)."""
    ancho = avance(texto) * cuerpo_px / 1000
    alto = alto if alto is not None else cuerpo_px * 1.2
    return Linea(texto=texto, caja=(100, y0, 100 + ancho, y0 + alto), confianza=0.99, palabras=[], orden=-1)


def test_avance_letras_mayusculas_y_acentos():
    assert avance("W") > avance("i")
    assert avance("ó") == avance("o")
    assert avance("日本") == 2000
    assert avance("") == 0


def test_tamano_relativo_none_si_falta_dato():
    assert tamano_relativo(0, 100, 500, 1000) is None
    assert tamano_relativo(100, 0, 500, 1000) is None
    assert abs(tamano_relativo(1500, 1000, 1000, 1000) - 1.5 / 1.03) < 1e-9


def test_niveles_por_ancho_aunque_la_altura_de_la_caja_se_equivoque():
    cuerpo = ["Texto del cuerpo uno dos tres cuatro cinco.", "segunda linea del cuerpo seis siete ocho nueve.",
              "tercera linea del cuerpo diez once doce trece."]
    # alturas de caja desviadas a propósito (lo que hace la tinta): el nivel sale del ancho de la letra
    lineas = [_linea("Resumen ejecutivo del informe", 100, 24 * 1.7, alto=60),
              _linea(cuerpo[0], 200, 24), _linea(cuerpo[1], 240, 24), _linea(cuerpo[2], 280, 24),
              _linea("Contexto general del trabajo", 350, 24 * 1.3, alto=70),
              _linea(cuerpo[0], 450, 24), _linea(cuerpo[1], 490, 24),
              _linea("Otro capitulo del informe", 560, 24 * 1.7, alto=58),
              _linea(cuerpo[2], 660, 24), _linea(cuerpo[0], 700, 24),
              _linea("Detalle del contexto previo", 770, 24 * 1.3, alto=64)]
    pagina = Pagina(indice=0, ancho=1000, alto=1400, lineas=lineas, transformacion=Transformacion())
    md = markdown_pagina(pagina, OpcionesMd(titulos=True, regiones=None))
    marcas = {r.split(" ", 1)[1]: r.split(" ", 1)[0] for r in md.splitlines() if r.startswith("#")}
    assert marcas.get("Resumen ejecutivo del informe") == "#"
    assert marcas.get("Otro capitulo del informe") == "#"
    assert marcas.get("Contexto general del trabajo") == "##"
    assert marcas.get("Detalle del contexto previo") == "##"

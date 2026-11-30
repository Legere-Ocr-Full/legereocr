"""Tests de la salida layout-texto: proyección a cuadrícula de caracteres.

Páginas sintéticas fabricadas a mano con cajas de aritmética controlada:
ancho de carácter 10 px por línea (ancho_caja = 10 * len(texto)) salvo que el
test diga otra cosa, y alturas de línea de 30 px → alto de fila = 34.5 px.
"""

from legereocr.salidas.layout_texto import (MAX_COLUMNAS, layout_texto,
                                            layout_texto_pagina)
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion


def hacer_linea(texto, caja, palabras=None):
    return Linea(texto=texto, caja=caja, confianza=0.95,
                 palabras=palabras if palabras is not None else [])


def hacer_palabra(texto, x0, x1, y0=0.0, y1=30.0):
    return Palabra(texto=texto, caja=(x0, y0, x1, y1), confianza=0.95)


def hacer_pagina(lineas, ancho=1000, alto=1400, origen="ocr", indice=0):
    return Pagina(indice=indice, ancho=ancho, alto=alto, lineas=lineas,
                  transformacion=Transformacion(), origen_texto=origen)


# ----------------------------------------------------- tabla de 2 columnas ---


def test_tabla_dos_columnas_valores_alineados():
    # 3 filas etiqueta/valor: etiquetas de largo distinto en x0=100, valores
    # todos en x0=600. Las palabras llevan caja real → proyección por palabra:
    # la columna de valores debe empezar en la MISMA columna de texto en todas
    # las filas. La fila 3 llega con las palabras desordenadas adrede.
    fila1 = hacer_linea(
        "VALOR TOTAL $45.000.000", (100, 100, 710, 130),
        palabras=[hacer_palabra("VALOR", 100, 150, 100, 130),
                  hacer_palabra("TOTAL", 160, 210, 100, 130),
                  hacer_palabra("$45.000.000", 600, 710, 100, 130)])
    fila2 = hacer_linea(
        "PLAZO 8 meses", (100, 135, 670, 165),
        palabras=[hacer_palabra("PLAZO", 100, 150, 135, 165),
                  hacer_palabra("8", 600, 610, 135, 165),
                  hacer_palabra("meses", 620, 670, 135, 165)])
    desordenadas = [hacer_palabra("María", 600, 650, 170, 200),
                    hacer_palabra("SUPERVISOR", 100, 200, 170, 200),
                    hacer_palabra("Pérez", 660, 710, 170, 200)]
    fila3 = hacer_linea("SUPERVISOR María Pérez", (100, 170, 710, 200),
                        palabras=desordenadas)
    pagina = hacer_pagina([fila1, fila2, fila3])

    filas = layout_texto_pagina(pagina).splitlines()

    assert len(filas) == 3                       # interlineado normal: sin filas vacías
    columnas_valor = [filas[0].index("$45.000.000"),
                      filas[1].index("8"),
                      filas[2].index("María")]
    assert len(set(columnas_valor)) == 1         # valores alineados
    columnas_etiqueta = [filas[0].index("VALOR"),
                         filas[1].index("PLAZO"),
                         filas[2].index("SUPERVISOR")]
    assert len(set(columnas_etiqueta)) == 1      # etiquetas alineadas
    assert columnas_valor[0] > columnas_etiqueta[0]
    assert all(not fila.endswith(" ") for fila in filas)
    # el orden interno se respeta aunque las palabras llegaran desordenadas
    assert filas[2].index("SUPERVISOR") < filas[2].index("María") < filas[2].index("Pérez")
    # pureza: la lista de palabras de la entrada no se reordena
    assert [p.texto for p in pagina.lineas[2].palabras] == ["María", "SUPERVISOR", "Pérez"]


# ------------------------------------------------------- colisión en fila ---


def test_colision_en_misma_fila_desplaza_con_dos_espacios():
    # B se proyecta DENTRO de A (col 11 vs A ocupando 10..13): debe correrse
    # a la derecha dejando exactamente 2 espacios de separación.
    a = hacer_linea("AAAA", (100, 100, 140, 130))
    b = hacer_linea("BBBB", (110, 100, 150, 130))

    resultado = layout_texto_pagina(hacer_pagina([a, b]))

    assert resultado == " " * 10 + "AAAA  BBBB"


# ------------------------------------------- agrupación de filas visuales ---


def test_pareja_etiqueta_valor_con_jitter_comparte_fila():
    # regresión (caso observado en un acta; valores sintéticos): etiqueta y valor con centros a
    # media línea de distancia (50 vs 66 con alto de fila 34.5) caían a lados
    # opuestos de un borde de la rejilla con round(); deben compartir fila.
    etiqueta = hacer_linea("Contrato No.", (100, 35, 220, 65))
    valor = hacer_linea("202600000926", (600, 51, 720, 81))

    filas = layout_texto_pagina(hacer_pagina([etiqueta, valor])).splitlines()

    assert len(filas) == 1
    assert "Contrato No." in filas[0] and "202600000926" in filas[0]


def test_filas_visuales_distintas_no_se_funden():
    # regresión (caso observado en un acta; valores sintéticos): dos filas separadas 25 px (> alto_fila/2)
    # cuyos centros redondeaban al mismo múltiplo de la rejilla (95 y 120 →
    # fila 3) se fundían en un solo renglón; deben quedar separadas.
    arriba = hacer_linea("Clase de Contrato", (100, 80, 270, 110))
    abajo = hacer_linea("Modalidad", (100, 105, 190, 135))

    filas = layout_texto_pagina(hacer_pagina([arriba, abajo])).splitlines()

    assert filas == [" " * 10 + "Clase de Contrato",
                     " " * 10 + "Modalidad"]


# ------------------------------------------------ separación entre bloques ---


def test_bloques_de_parrafo_conservan_separacion_vertical():
    # dos bloques de 2 líneas con hueco vertical grande entre ellos: el hueco
    # se conserva como UNA línea vacía (colapso a máximo 1) y no aparecen
    # líneas vacías iniciales ni finales.
    lineas = [
        hacer_linea("uno uno", (100, 100, 170, 130)),
        hacer_linea("dos dos", (100, 135, 170, 165)),
        hacer_linea("tres tres", (100, 400, 190, 430)),
        hacer_linea("cuatro", (100, 435, 160, 465)),
    ]

    filas = layout_texto_pagina(hacer_pagina(lineas)).splitlines()

    assert filas == [
        " " * 10 + "uno uno",
        " " * 10 + "dos dos",
        "",
        " " * 10 + "tres tres",
        " " * 10 + "cuatro",
    ]


# ----------------------------------------------------------- página nativa ---


def test_pagina_nativa_pasa_tal_cual():
    # el texto nativo ya trae su layout: se devuelve sin proyección ni rstrip
    lineas = [hacer_linea("CONTRATO   No. 045-2026", (0, 0, 0, 0)),
              hacer_linea("   cláusula con sangría", (0, 0, 0, 0))]
    pagina = hacer_pagina(lineas, origen="nativo")

    assert layout_texto_pagina(pagina) == (
        "CONTRATO   No. 045-2026\n   cláusula con sangría")


# -------------------------------------------------------------- casos borde ---


def test_pagina_sin_lineas_devuelve_vacio():
    assert layout_texto_pagina(hacer_pagina([])) == ""


def test_lineas_con_texto_vacio_no_cuentan():
    pagina = hacer_pagina([hacer_linea("", (100, 100, 200, 130))])
    assert layout_texto_pagina(pagina) == ""


def test_una_sola_linea_respeta_su_columna():
    # x0=60 con celda de 10 px → columna 6; sin filas vacías arriba aunque la
    # línea no esté pegada al borde, y sin espacios colgantes.
    pagina = hacer_pagina([hacer_linea("TITULO", (60, 40, 120, 70))])
    assert layout_texto_pagina(pagina) == " " * 6 + "TITULO"


def test_cajas_degeneradas_caen_a_texto_plano():
    # sin ninguna caja real no hay geometría: texto en orden de lista
    lineas = [hacer_linea("primera", (0, 0, 0, 0)),
              hacer_linea("segunda", (0, 0, 0, 0))]
    assert layout_texto_pagina(hacer_pagina(lineas)) == "primera\nsegunda"


def test_palabras_sin_caja_real_usan_la_linea_entera():
    # palabras presentes pero con cajas (0,0,0,0): se proyecta linea.texto
    # tal cual (espaciado interno incluido) en la columna de la línea
    palabras = [Palabra("X", (0, 0, 0, 0), 0.9), Palabra("Y", (0, 0, 0, 0), 0.9)]
    pagina = hacer_pagina([hacer_linea("X    Y", (100, 100, 160, 130), palabras)])

    assert layout_texto_pagina(pagina) == " " * 10 + "X    Y"


def test_pagina_gigante_se_comprime_a_400_columnas():
    # contenido hasta x=9010 con celda mediana de 10 px pediría 901 columnas:
    # la celda se agranda proporcionalmente y nada empieza después de la 400
    lineas = [hacer_linea("A", (0, 100, 10, 130)),
              hacer_linea("B", (9000, 100, 9010, 130))]

    resultado = layout_texto_pagina(hacer_pagina(lineas, ancho=9100))

    assert "\n" not in resultado                  # misma fila visual
    assert resultado.startswith("A") and resultado.endswith("B")
    assert resultado.index("B") <= MAX_COLUMNAS
    assert len(resultado) <= MAX_COLUMNAS + len("B")


def test_palabras_pegadas_conservan_minimo_un_espacio():
    # CD se proyecta DENTRO de AB (columna relativa 1 con cursor en 2): el
    # mínimo de 1 espacio entre palabras evita que se fundan en "ABCD"
    palabras = [hacer_palabra("AB", 100, 118, 100, 130),
                hacer_palabra("CD", 110, 130, 100, 130)]
    pagina = hacer_pagina([hacer_linea("AB CD", (100, 100, 130, 130), palabras)])

    resultado = layout_texto_pagina(pagina)

    assert "AB CD" in resultado                   # 1 espacio, no "ABCD"


# ------------------------------------------------------- documento completo ---


def test_documento_separa_paginas_con_cabecera():
    nativa = hacer_pagina([hacer_linea("hola nativo", (0, 0, 0, 0))],
                          origen="nativo", indice=0)
    ocr = hacer_pagina([hacer_linea("TITULO", (60, 40, 120, 70))], indice=1)
    doc = Documento(paginas=[nativa, ocr], ruta="x.pdf", version_pipeline="test")

    assert layout_texto(doc) == ("=== Página 1 ===\n"
                                 "hola nativo\n"
                                 "\n"
                                 "=== Página 2 ===\n"
                                 "      TITULO")


def test_documento_pagina_vacia_conserva_cabecera():
    doc = Documento(paginas=[hacer_pagina([], indice=0)], ruta="x.pdf",
                    version_pipeline="test")
    assert layout_texto(doc) == "=== Página 1 ==="


def test_documento_sin_paginas_devuelve_vacio():
    assert layout_texto(Documento(paginas=[], ruta="x.pdf",
                                  version_pipeline="test")) == ""

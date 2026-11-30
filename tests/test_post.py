"""Tests del módulo post: orden de lectura XY-cut, filtro por confianza y fusión.

Las cajas están fabricadas a mano (sin imágenes): alturas de línea de 30 px,
de modo que los umbrales del XY-cut quedan en 18 px (valles en Y) y 45 px
(valles en X).
"""

import math

from legereocr.post import filtrar, fusionar, ordenar
from legereocr.tipos import Linea, Palabra


def hacer_linea(texto, caja, confianza=0.9, palabras=None, orden=-1):
    return Linea(
        texto=texto,
        caja=caja,
        confianza=confianza,
        palabras=palabras if palabras is not None else [],
        orden=orden,
    )


# ---------------------------------------------------------------- ordenar ---


def test_ordenar_dos_columnas_completa_izquierda_antes_que_derecha():
    # título a todo el ancho + dos columnas; interlineado de 10 px (< 18) para
    # que el corte en Y no rebane renglón a renglón, hueco entre columnas de
    # 120 px (> 45). La columna izquierda trae un salto de párrafo de 40 px
    # entre I2 e I3 (cubierto en Y por la derecha): obliga a la recursión
    # banda -> columna -> banda.
    titulo = hacer_linea("TITULO GENERAL", (100, 40, 900, 70))
    ys_izquierda = (120, 160, 200, 270, 310)
    izquierda = [
        hacer_linea(f"I{i}", (100, y, 440, y + 30)) for i, y in enumerate(ys_izquierda)
    ]
    derecha = [
        hacer_linea(f"D{i}", (560, 120 + 40 * i, 900, 150 + 40 * i)) for i in range(5)
    ]
    # entrada adrede intercalada: un sort ingenuo por (y, x) intercalaría columnas
    entrada = []
    for izq, der in zip(izquierda, derecha):
        entrada += [der, izq]
    entrada.append(titulo)

    resultado = ordenar(entrada, ancho=1000, alto=1000)

    esperado = ["TITULO GENERAL"] + [f"I{i}" for i in range(5)] + [f"D{i}" for i in range(5)]
    assert [linea.texto for linea in resultado] == esperado
    assert [linea.orden for linea in resultado] == list(range(11))
    # pureza: la entrada no se muta
    assert all(linea.orden == -1 for linea in entrada)


def test_ordenar_tabla_simple_por_filas():
    # 3 filas x 2 celdas alineadas; hueco entre filas 70 px (> 18) y entre
    # columnas 100 px (> 45): el corte en Y (filas) gana antes que el de X
    celdas = [
        hacer_linea(f"F{f}C{c}", (100 + 400 * c, 100 + 100 * f, 400 + 400 * c, 130 + 100 * f))
        for f in range(3)
        for c in range(2)
    ]
    entrada = list(reversed(celdas))

    resultado = ordenar(entrada, ancho=900, alto=500)

    esperado = ["F0C0", "F0C1", "F1C0", "F1C1", "F2C0", "F2C1"]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_bloque_final_tolerancia_de_media_linea():
    # B está 5 px más arriba que A pero a su derecha: misma fila visual
    # (diferencia de centros 5 <= 0.5 * 30); C va en la fila siguiente.
    # Los huecos (20 px en X, 10 px en Y) no permiten ningún corte.
    a = hacer_linea("A", (100, 100, 300, 130))
    b = hacer_linea("B", (320, 95, 500, 125))
    c = hacer_linea("C", (100, 140, 500, 170))

    resultado = ordenar([c, b, a], ancho=600, alto=300)

    assert [linea.texto for linea in resultado] == ["A", "B", "C"]


def test_ordenar_casos_borde_vacio_y_una_linea():
    assert ordenar([], ancho=100, alto=100) == []

    sola = hacer_linea("única", (10, 10, 90, 30))
    resultado = ordenar([sola], ancho=100, alto=100)
    assert len(resultado) == 1
    assert resultado[0].orden == 0
    assert resultado[0].texto == "única"
    assert sola.orden == -1  # pureza


def test_ordenar_degeneradas_al_final():
    rota = hacer_linea("rota", (50, 50, 50, 80))  # ancho 0
    plana = hacer_linea("plana", (10, 10, 90, 10))  # alto 0
    nan = hacer_linea("nan", (10.0, 10.0, math.nan, 40.0))
    normal = hacer_linea("normal", (10, 200, 200, 230))

    resultado = ordenar([rota, normal, plana, nan], ancho=300, alto=300)

    # las degeneradas van al final conservando su orden relativo de entrada
    assert [linea.texto for linea in resultado] == ["normal", "rota", "plana", "nan"]
    assert [linea.orden for linea in resultado] == [0, 1, 2, 3]


# --- frontera del criterio de columnas (fase 0): formularios fila a ---
# --- fila, columnas de texto corrido sí se parten                         ---


def test_ordenar_formulario_etiqueta_valor_por_filas():
    # 4 parejas etiqueta/valor con interlineado apretado (10 px < 18): una sola
    # banda con valle X limpio de 180 px (> 45). El lado de las etiquetas es
    # angosto (120 px = 4 alturas < 5): NO es columna de texto -> se lee por
    # filas etiqueta, valor, etiqueta, valor (la convención de un formulario).
    etiquetas = [hacer_linea(f"E{i}", (100, 100 + 40 * i, 220, 130 + 40 * i)) for i in range(4)]
    valores = [hacer_linea(f"V{i}", (400, 100 + 40 * i, 900, 130 + 40 * i)) for i in range(4)]
    # entrada adrede en bloques de columna: el orden de entrada no debe mandar
    entrada = etiquetas + valores

    resultado = ordenar(entrada, ancho=1000, alto=400)

    esperado = ["E0", "V0", "E1", "V1", "E2", "V2", "E3", "V3"]
    assert [linea.texto for linea in resultado] == esperado
    assert [linea.orden for linea in resultado] == list(range(8))


def test_ordenar_tabla_apretada_de_celdas_cortas_por_filas():
    # 3 filas x 3 celdas CORTAS (120 px = 4 alturas) sin hueco vertical entre
    # filas (10 px < 18): la banda no se parte en Y y los dos valles X (180 px)
    # son candidatos. Ningún lado parece columna de texto -> orden fila-mayor.
    celdas = [
        hacer_linea(f"F{f}C{c}", (100 + 300 * c, 100 + 40 * f, 220 + 300 * c, 130 + 40 * f))
        for f in range(3)
        for c in range(3)
    ]
    entrada = list(reversed(celdas))

    resultado = ordenar(entrada, ancho=1000, alto=400)

    esperado = [f"F{f}C{c}" for f in range(3) for c in range(3)]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_columnas_reales_desiguales_se_siguen_partiendo():
    # Dos columnas de texto corrido SIN título y de altura desigual (la
    # izquierda 6 líneas, la derecha 4): líneas anchas (360 px = 12 alturas),
    # >= 3 filas por lado y solape vertical = 100 % del lado corto -> el corte
    # en columnas se conserva: toda la izquierda antes que la derecha.
    izquierda = [hacer_linea(f"I{i}", (100, 100 + 40 * i, 460, 130 + 40 * i)) for i in range(6)]
    derecha = [hacer_linea(f"D{i}", (560, 100 + 40 * i, 920, 130 + 40 * i)) for i in range(4)]
    entrada = []
    for izq, der in zip(izquierda, derecha):
        entrada += [der, izq]
    entrada += izquierda[4:]

    resultado = ordenar(entrada, ancho=1000, alto=600)

    esperado = [f"I{i}" for i in range(6)] + [f"D{i}" for i in range(4)]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_fragmento_suelto_no_rompe_columnas_reales():
    # Dos columnas verdaderas + un fragmento de 1 línea más a la derecha (un
    # sello): la frontera entre columnas se conserva y el fragmento se fusiona
    # con la columna vecina (evaluación POR FRONTERA, no todo-o-nada), donde
    # cae en su fila visual.
    izquierda = [hacer_linea(f"I{i}", (100, 100 + 40 * i, 460, 130 + 40 * i)) for i in range(5)]
    derecha = [hacer_linea(f"D{i}", (560, 100 + 40 * i, 920, 130 + 40 * i)) for i in range(5)]
    sello = hacer_linea("SELLO", (1000, 180, 1140, 210))

    resultado = ordenar([sello] + derecha + izquierda, ancho=1200, alto=600)

    esperado = [f"I{i}" for i in range(5)] + ["D0", "D1", "D2", "SELLO", "D3", "D4"]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_bloques_diagonales_sin_solape_suficiente_van_por_filas():
    # Dos bloques anchos con valle X limpio pero desfasados en vertical
    # (solape 70 px = 30 % del lado corto < 70 %): el valle no es consistente
    # y el grupo se lee fila a fila — donde los bloques conviven en Y, la
    # fila intercala izquierda y derecha.
    izquierda = [hacer_linea(f"I{i}", (100, 100 + 40 * i, 460, 130 + 40 * i)) for i in range(6)]
    derecha = [hacer_linea(f"D{i}", (560, 260 + 40 * i, 920, 290 + 40 * i)) for i in range(6)]

    resultado = ordenar(derecha + izquierda, ancho=1000, alto=700)

    esperado = ["I0", "I1", "I2", "I3", "I4", "D0", "I5", "D1", "D2", "D3", "D4", "D5"]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_columna_que_termina_en_dos_lineas_se_sigue_partiendo():
    # Regresión (revisión, caso A): última página de un artículo a dos
    # columnas donde la derecha termina en 2 renglones ANCHOS (360 px = 12
    # alturas) contenidos en el rango vertical de la izquierda. Exigir >= 3
    # filas en AMBOS lados intercalaba D0/D1 dentro de la izquierda; la
    # frontera asimétrica (columna clara + final de columna contenido) corta.
    izquierda = [hacer_linea(f"I{i}", (100, 100 + 40 * i, 460, 130 + 40 * i)) for i in range(8)]
    derecha = [hacer_linea(f"D{i}", (560, 100 + 40 * i, 920, 130 + 40 * i)) for i in range(2)]

    resultado = ordenar(derecha + izquierda, ancho=1000, alto=900)

    esperado = [f"I{i}" for i in range(8)] + ["D0", "D1"]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_columnas_con_renglones_fragmentados_se_siguen_partiendo():
    # Regresión (revisión, caso B): dos columnas verdaderas cuyos
    # renglones el detector parte en 2 fragmentos de 140 px (4.7 alturas < 5)
    # — escaneo degradado; el score "slow" emite más fragmentos tenues. Con la
    # mediana de ANCHOS DE CAJA ningún lado parecía columna y las columnas se
    # intercalaban fila a fila; la extensión se mide sobre la fila visual
    # fusionada (290 px = 9.7 alturas) y el corte se conserva.
    izquierda, derecha = [], []
    for i in range(5):
        y = 100 + 40 * i
        izquierda += [hacer_linea(f"Ia{i}", (100, y, 240, y + 30)),
                      hacer_linea(f"Ib{i}", (250, y, 390, y + 30))]
        derecha += [hacer_linea(f"Da{i}", (560, y, 700, y + 30)),
                    hacer_linea(f"Db{i}", (710, y, 850, y + 30))]

    resultado = ordenar(derecha + izquierda, ancho=1000, alto=400)

    esperado = ([t for i in range(5) for t in (f"Ia{i}", f"Ib{i}")]
                + [t for i in range(5) for t in (f"Da{i}", f"Db{i}")])
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_lado_con_fila_corta_no_es_columna():
    # Pin del corpus GT (revisión posterior a la revisión): un bloque de formulario con
    # mediana de renglones ancha (3 filas de 240 px = 8 alturas) pero UNA fila
    # corta (70 px = 2.3 alturas < 3) NO es columna — con la mediana sola,
    # cabeceras y formularios degradados se partían en columnas (modo de
    # fallo medido en una página fuerte). El grupo va por filas.
    izquierda = [hacer_linea(f"I{i}", (100, 100 + 40 * i, 340, 130 + 40 * i)) for i in range(3)]
    izquierda.append(hacer_linea("I3", (100, 220, 170, 250)))
    derecha = [hacer_linea(f"D{i}", (560, 100 + 40 * i, 920, 130 + 40 * i)) for i in range(4)]

    resultado = ordenar(derecha + izquierda, ancho=1000, alto=400)

    esperado = ["I0", "D0", "I1", "D1", "I2", "D2", "I3", "D3"]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_bloque_de_codigos_no_dispara_frontera_asimetrica():
    # Pin del corpus GT (revisión posterior a la revisión): la frontera asimétrica exige
    # una columna ALTA (>= 6 filas). Un bloque de códigos de formulario (4
    # filas anchas de 300 px = 10 alturas) junto a 2 renglones anchos NO
    # corta: con 3-4 filas bastaba ese bloque para leer la cabecera por
    # columnas (medido en una página limpia del corpus).
    codigos = [hacer_linea(f"I{i}", (100, 100 + 40 * i, 400, 130 + 40 * i)) for i in range(4)]
    sueltas = [hacer_linea(f"D{i}", (620, 100 + 40 * i, 1100, 130 + 40 * i)) for i in range(2)]

    resultado = ordenar(codigos + sueltas, ancho=1200, alto=400)

    esperado = ["I0", "D0", "I1", "D1", "I2", "I3"]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_etiquetas_angostas_junto_a_columna_no_cortan():
    # Guardia de la frontera asimétrica: 2 etiquetas ANGOSTAS (120 px = 4
    # alturas) junto a una columna clara NO son un final de columna (sus
    # filas no son anchas) -> el grupo se lee por filas, como el formulario.
    etiquetas = [hacer_linea(f"E{i}", (100, 100 + 40 * i, 220, 130 + 40 * i)) for i in range(2)]
    valores = [hacer_linea(f"V{i}", (400, 100 + 40 * i, 900, 130 + 40 * i)) for i in range(5)]

    resultado = ordenar(etiquetas + valores, ancho=1000, alto=400)

    esperado = ["E0", "V0", "E1", "V1", "V2", "V3", "V4"]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_indice_de_columnas_angostas_a_pagina_entera_se_parte():
    # Regresión (revisión, caso D recreado a proporciones reales): tres
    # columnas de índice/directorio, la central ANGOSTA (120 px = 4 alturas
    # < 5). Con el criterio de anchura sola, la central no parecía columna,
    # se fundía con la izquierda y las dos primeras salían intercaladas. La
    # vía de columnas ALTAS corta: ambos lados con >= 6 filas y zona
    # compartida que atraviesa la página (470 px = 67 % del alto >= 50 %).
    col_a = [hacer_linea(f"A{i}", (60, 60 + 40 * i, 420, 90 + 40 * i)) for i in range(12)]
    col_m = [hacer_linea(f"M{i}", (500, 60 + 40 * i, 620, 90 + 40 * i)) for i in range(12)]
    col_c = [hacer_linea(f"C{i}", (700, 60 + 40 * i, 1060, 90 + 40 * i)) for i in range(12)]

    resultado = ordenar(col_c + col_m + col_a, ancho=1200, alto=700)

    esperado = ([f"A{i}" for i in range(12)] + [f"M{i}" for i in range(12)]
                + [f"C{i}" for i in range(12)])
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_bloque_angosto_local_va_por_filas_limite_conocido():
    # LÍMITE CONOCIDO (RESULTADOS-FASE0 §10 / docstring de orden.py): un
    # bloque de columnas angostas LOCAL — aquí 6 filas que cubren 260 px =
    # 29 % del alto de página (< 50 %) — es geométricamente indistinguible
    # de las parejas etiqueta/valor de un formulario (en el corpus GT TODAS
    # las fronteras rechazadas son así de locales: zona compartida <= 17.5 %
    # del alto) y sale intercalado fila a fila. Este test FIJA el límite: si
    # algún cambio lo resuelve, actualizar también la documentación.
    izquierda = [hacer_linea(f"I{i}", (100, 100 + 40 * i, 220, 130 + 40 * i)) for i in range(6)]
    derecha = [hacer_linea(f"D{i}", (400, 100 + 40 * i, 520, 130 + 40 * i)) for i in range(6)]

    resultado = ordenar(izquierda + derecha, ancho=600, alto=900)

    esperado = [t for i in range(6) for t in (f"I{i}", f"D{i}")]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_formulario_de_muchas_filas_local_no_corta():
    # Guardia de la vía de columnas altas: 8 parejas etiqueta/valor (ambos
    # lados con MUCHAS filas, solape 100 %) pero el bloque cubre 310 px =
    # 31 % del alto de página (< 50 %): sigue siendo un formulario local y
    # se lee por filas. La globalidad (atravesar la página) es lo que
    # distingue el índice real del formulario, no el número de filas solo.
    etiquetas = [hacer_linea(f"E{i}", (100, 100 + 40 * i, 220, 130 + 40 * i)) for i in range(8)]
    valores = [hacer_linea(f"V{i}", (400, 100 + 40 * i, 900, 130 + 40 * i)) for i in range(8)]

    resultado = ordenar(etiquetas + valores, ancho=1000, alto=1400)

    esperado = [t for i in range(8) for t in (f"E{i}", f"V{i}")]
    assert [linea.texto for linea in resultado] == esperado


def _formulario(n, ancho_etiqueta, x_valor, sufijo=""):
    etiquetas = [hacer_linea(f"E{i}{sufijo}", (150, 100 + 40 * i, 150 + ancho_etiqueta, 130 + 40 * i))
                 for i in range(n)]
    valores = [hacer_linea(f"V{i}", (x_valor, 100 + 40 * i, x_valor + 500, 130 + 40 * i))
               for i in range(n)]
    return etiquetas, valores


def test_ordenar_formulario_con_rotulos_anchos_y_hueco_grande_va_por_filas():
    # Auditoría R01: etiquetas en x=150 de 200 px (6.7 alturas: parecen
    # "columna") y valores en x=600; el hueco (250 px) es 1.25 veces el
    # renglón de la etiqueta. Antes salían todas las etiquetas y luego todos
    # los valores.
    etiquetas, valores = _formulario(8, 200, 600)

    resultado = ordenar(valores + etiquetas, ancho=1700, alto=2200)

    esperado = [t for i in range(8) for t in (f"E{i}", f"V{i}")]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_formulario_de_rotulos_con_dos_puntos_va_por_filas_aunque_el_hueco_sea_chico():
    # Rótulos de 300 px con hueco de 150 (0.5 del renglón): geométricamente
    # ambiguo; los ':' al final de las filas del lado izquierdo deciden.
    etiquetas, valores = _formulario(8, 300, 600, sufijo=":")

    resultado = ordenar(valores + etiquetas, ancho=1700, alto=2200)

    esperado = [t for i in range(8) for t in (f"E{i}:", f"V{i}")]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_dos_columnas_de_texto_con_canal_normal_se_siguen_partiendo():
    # La contraparte: texto a dos columnas de verdad (canal de 80 px = 0.16
    # del renglón de 500) debe seguir leyéndose columna por columna, con el
    # mismo número de filas y la misma posición que el formulario anterior.
    izquierda = [hacer_linea(f"I{i}", (100, 100 + 40 * i, 600, 130 + 40 * i)) for i in range(8)]
    derecha = [hacer_linea(f"D{i}", (680, 100 + 40 * i, 1180, 130 + 40 * i)) for i in range(8)]

    resultado = ordenar(derecha + izquierda, ancho=1700, alto=2200)

    esperado = [f"I{i}" for i in range(8)] + [f"D{i}" for i in range(8)]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_columnas_con_calle_estrecha_y_renglones_irregulares_se_parten():
    # Revistas y exámenes (OmniDocBench): calle de 25 px (0.8 alturas, menor que
    # el valle X de 1.5) y renglones cortos de ecuaciones; 12 filas por lado.
    izquierda = [hacer_linea(f"I{i}", (100, 100 + 40 * i, 100 + (500 if i % 3 else 60), 130 + 40 * i))
                 for i in range(12)]
    derecha = [hacer_linea(f"D{i}", (625, 100 + 40 * i, 625 + (500 if i % 4 else 70), 130 + 40 * i))
               for i in range(12)]

    resultado = ordenar(derecha + izquierda, ancho=1300, alto=1000)

    esperado = [f"I{i}" for i in range(12)] + [f"D{i}" for i in range(12)]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_calle_estrecha_con_pocas_filas_no_corta():
    # Guardia: con 6 filas por lado (formulario / bloque local) la calle angosta
    # no basta para decidir columnas y se lee por filas.
    izquierda = [hacer_linea(f"I{i}", (100, 100 + 40 * i, 600, 130 + 40 * i)) for i in range(6)]
    derecha = [hacer_linea(f"D{i}", (625, 100 + 40 * i, 1125, 130 + 40 * i)) for i in range(6)]

    resultado = ordenar(derecha + izquierda, ancho=1300, alto=1000)

    esperado = [t for i in range(6) for t in (f"I{i}", f"D{i}")]
    assert [linea.texto for linea in resultado] == esperado


def test_ordenar_formulario_alto_con_rotulos_y_calle_estrecha_va_por_filas():
    # Guardia R01 para la vía nueva: 12 parejas con rótulos terminados en ':'
    # (aunque haya muchas filas y la calle sea angosta) se leen por filas.
    etiquetas = [hacer_linea(f"E{i}:", (100, 100 + 40 * i, 400, 130 + 40 * i)) for i in range(12)]
    valores = [hacer_linea(f"V{i}", (425, 100 + 40 * i, 925, 130 + 40 * i)) for i in range(12)]

    resultado = ordenar(valores + etiquetas, ancho=1300, alto=1000)

    esperado = [t for i in range(12) for t in (f"E{i}:", f"V{i}")]
    assert [linea.texto for linea in resultado] == esperado


# ---------------------------------------------------------------- filtrar ---


def test_filtrar_separa_por_umbral():
    alta = hacer_linea("contrato firmado", (0, 0, 200, 20), confianza=0.93)
    en_umbral = hacer_linea("cláusula segunda", (0, 30, 200, 50), confianza=0.5)
    baja = hacer_linea("ilegible", (0, 60, 200, 80), confianza=0.31)

    buenas, dudosas = filtrar([alta, en_umbral, baja], umbral=0.5)

    # dudosa solo si confianza < umbral: el valor exacto del umbral es buena
    assert buenas == [alta, en_umbral]
    assert dudosas == [baja]
    # la dudosa conserva el objeto completo (caja, palabras, orden) para re-OCR
    assert dudosas[0] is baja


def test_filtrar_caracter_suelto_no_alfanumerico_es_dudoso():
    pleca = hacer_linea("|", (0, 0, 5, 20), confianza=0.99)
    pleca_con_espacios = hacer_linea(" · ", (0, 30, 5, 50), confianza=0.99)
    letra = hacer_linea("y", (0, 60, 10, 80), confianza=0.99)
    digito = hacer_linea("5", (0, 90, 10, 110), confianza=0.99)
    enie = hacer_linea("ñ", (0, 120, 10, 140), confianza=0.99)

    buenas, dudosas = filtrar([pleca, pleca_con_espacios, letra, digito, enie], umbral=0.5)

    assert buenas == [letra, digito, enie]
    assert dudosas == [pleca, pleca_con_espacios]


def test_filtrar_texto_vacio_y_confianza_nan_son_dudosos():
    vacia = hacer_linea("   ", (0, 0, 50, 20), confianza=0.99)
    sin_confianza = hacer_linea("texto normal", (0, 30, 100, 50), confianza=math.nan)

    buenas, dudosas = filtrar([vacia, sin_confianza], umbral=0.5)

    assert buenas == []
    assert dudosas == [vacia, sin_confianza]


# --------------------------------------------------------------- fusionar ---


def test_fusionar_desguionado_minuscula_si_une():
    a = hacer_linea(
        "una interpre-",
        (100, 100, 400, 130),
        confianza=0.9,
        palabras=[
            Palabra("una", (100, 100, 170, 130), 0.95),
            Palabra("interpre-", (190, 100, 400, 130), 0.9),
        ],
        orden=0,
    )
    b = hacer_linea(
        "tación amplia",
        (100, 140, 380, 170),
        confianza=0.8,
        palabras=[
            Palabra("tación", (100, 140, 240, 170), 0.8),
            Palabra("amplia", (260, 140, 380, 170), 0.85),
        ],
        orden=1,
    )
    suelta = hacer_linea("otro párrafo", (100, 300, 380, 330), confianza=0.95, orden=2)

    resultado = fusionar([a, b, suelta])

    assert len(resultado) == 2
    fusionada = resultado[0]
    assert fusionada.texto == "una interpretación amplia"
    assert fusionada.caja == (100, 100, 400, 170)
    assert fusionada.confianza == 0.8  # mínima del par
    assert [p.texto for p in fusionada.palabras] == ["una", "interpre-", "tación", "amplia"]
    assert fusionada.orden == 0
    # no renumera: el orden de la absorbida queda como hueco
    assert resultado[1].orden == 2
    # pureza: las entradas no se mutan
    assert a.texto == "una interpre-"
    assert b.texto == "tación amplia"


def test_fusionar_mayuscula_tras_guion_no_une():
    a = hacer_linea("la firma Pérez-", (100, 100, 400, 130))
    b = hacer_linea("Gómez S.A.S.", (100, 140, 380, 170))

    resultado = fusionar([a, b])

    assert [linea.texto for linea in resultado] == ["la firma Pérez-", "Gómez S.A.S."]


def test_fusionar_sin_solape_en_x_no_une():
    # termina en guion y la siguiente empieza en minúscula, pero está en otra
    # columna (solape X nulo): conservador, no se fusiona
    a = hacer_linea("texto cortado a mi-", (100, 100, 400, 130))
    b = hacer_linea("tad de palabra", (600, 100, 900, 130))

    resultado = fusionar([a, b])

    assert len(resultado) == 2


def test_fusionar_guion_tras_no_letra_no_une():
    # "2023-" es un rango, no una palabra partida
    a = hacer_linea("periodo 2023-", (100, 100, 400, 130))
    b = hacer_linea("vigente aún", (100, 140, 380, 170))

    resultado = fusionar([a, b])

    assert len(resultado) == 2


def test_fusionar_hueco_vertical_grande_no_une():
    # mismo X pero 270 px más abajo (> 1.5 * 30): es otro bloque
    a = hacer_linea("texto colga-", (100, 100, 400, 130))
    b = hacer_linea("do lejano", (100, 400, 380, 430))

    resultado = fusionar([a, b])

    assert len(resultado) == 2


def test_fusionar_encadena_varios_guiones():
    a = hacer_linea("inter-", (100, 100, 400, 130), confianza=0.9)
    b = hacer_linea("pre-", (100, 140, 400, 170), confianza=0.7)
    c = hacer_linea("tación", (100, 180, 400, 210), confianza=0.8)

    resultado = fusionar([a, b, c])

    assert len(resultado) == 1
    assert resultado[0].texto == "interpretación"
    assert resultado[0].confianza == 0.7
    assert resultado[0].caja == (100, 100, 400, 210)


def test_fusionar_respeta_orden_asignado_y_normaliza_espacios():
    # con .orden asignado, "siguiente" es la siguiente en orden de lectura,
    # no la siguiente en la lista
    b = hacer_linea("tación textual", (100, 140, 380, 170), orden=1)
    a = hacer_linea("interpre-", (100, 100, 400, 130), orden=0)
    sucia = hacer_linea("  doble  espacio   interno ", (100, 300, 400, 330), orden=2)

    resultado = fusionar([b, a, sucia])

    assert [linea.texto for linea in resultado] == [
        "interpretación textual",
        "doble espacio interno",
    ]
    assert sucia.texto == "  doble  espacio   interno "  # pureza


def test_fusionar_lista_vacia():
    assert fusionar([]) == []

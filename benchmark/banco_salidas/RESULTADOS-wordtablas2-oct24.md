# Word de tablas, segunda vuelta: cabeceras en negrita e índices a opt-in (oct-24)

Cubre: índices a opt-in, negrita por defecto con la vara cambiada y verificación con paneles. Los límites y una parte de la
compuerta que NO se cumple están abajo.

## Veredicto
- **Índices en celdas: OPT-IN.** `LEGERE_INDICES_CELDAS=1` los enciende; sin variable, apagados (`docs/CONFIGURACION.md`).
  Prueba `test_indices_de_celda_apagables` reemplazada por `test_indices_de_celda_apagados_por_omision` y
  `test_indices_de_celda_se_encienden_con_la_variable` (comprueban el mismo interruptor). Sintético 2419 con `=1`: 49/53
  exactos y 0 falsos en 1306 renglones planos, como antes.
- **Negrita por grosor: POR DEFECTO, con otra vara.** Las cabeceras perdidas contra A bajan de 46 a 12 (fila 0: de 23 a 3), con
  los mismos 9 falsos. Pero una parte de la compuerta visual no se cumple (ver «Qué NO se cumple»).

## Descomposición (H1, el experimento decisivo)
En las páginas que pierden cabeceras, la clase de fondo con relleno tiene mediana `tallo/tamaño` 0.143-0.173 contra 0.083-0.101
del cuerpo blanco (seis páginas reales, entre ellas las 3 y 4 de los paneles): la mediana de su propia clase YA es negrita. H1 confirmada.
Casi todas esas clases tienen 4-5 celdas, casi todas de la fila 0. Había además una causa mayor que H1: en tablas enteras en trazo
grueso, con o sin relleno, la mediana de las celdas tampoco sirve de vara (H3; tres de esas páginas no tienen clase de fondo).

## Variantes medidas (verdad = pesos de fuente de PDF nativo, celdas que SE escriben; fp = falsos; perdidas contra A)
Las filas con (500) son las 500 primeras páginas del volcado; las demás, las 185 páginas / 2112 celdas de la verificación
(reproducidas exactas: A F1 0.332 fp 46; variante verificada 0.481 fp 9).
| Variante | F1 | fp | perdidas vs A | ganadas |
|---|---|---|---|---|
| variante verificada (clases de fondo; vara = máx(mediana, cuerpo); razón 1.15) | 0.475 | 9 | 49 | 114 |
| H1 solo: fondo propio contra el cuerpo blanco, clase < 6-12 celdas (500) | 0.563-0.596 | 24 | 23-33 | 169-185 |
| H1 + H2 (cabecera completa si >= 50 % en negrita) (500) | 0.531 | 58 | 33 | 157 |
| H2 propagando a toda fila 0 con >= 2 de 3 celdas en negrita, sin exigir relleno | 0.726 | 30-33 | 12 | 258 |
| H3: la vara es el cuerpo impreso fuera de las tablas, razón 1.25 | 0.741-0.761 | 9 | 6-13 | 257-269 |
| F3: si > 80 % de una tabla pasa la vara, comparar con la mediana de esa tabla | 0.705 | 9 | 13 | 229 (refutada: no baja falsos y pierde recall) |
| **elegida: mediana de las celdas; con cuerpo (>= 8 renglones) la vara ES el cuerpo; razón 1.25; cabecera con relleno completada** | **0.746** (Word) | **9** | **12** | **246** |
H2 propagando a toda cabecera blanca metió 21 falsos más: por eso la cabecera solo se completa si TODAS sus celdas tienen relleno
(2 de >= 3 celdas en negrita). Razón sin cuerpo 1.15 frente a 1.25: F1 igual en real (0.743 contra 0.741), pero 80 contra 37 falsos
en PubTabNet: se dejó 1.25. Una vara más baja que el cuerpo (piso 0.8) da +0.02 de F1 sin falsos nuevos, pero deja marcar en
negrita etiquetas que pesan como el cuerpo en formularios de valores manuscritos (que la verdad nativa no cubre): se descartó.

## Compuerta de la medición (Word, bootstrap pareado por página 2000, semilla 42)
Conjunto de la verificación (185 págs, 2112 celdas):
| | F1 | P | R | fp | perdidas vs A (fila 0) | ganadas |
|---|---|---|---|---|---|---|
| A (`trazo`) | 0.332 | 0.737 | 0.215 | 46 | | |
| variante verificada | 0.481 | 0.955 | 0.321 | 9 | 46 (23) | 110 |
| **final** | **0.746** | 0.976 | 0.604 | **9** | **12 (3)** | 246 |
Final - A: F1 +0.414 IC95 [+0.315, +0.513]; fp -37 [-70, -9]. Final - variante verificada: F1 +0.265 [+0.181, +0.359]; fp 0 [-3, +3].

**Conjunto NUEVO** (100 páginas nativas con tablas, de las posiciones 400-682 de la misma muestra aleatoria que la verificación no
usó): A F1 0.363 (fp 21); variante verificada 0.647 (fp 16); final **0.704** (fp 17); perdidas vs A 10 (7 en fila 0), ganadas 167.
Final - A: F1 +0.341 [+0.245, +0.436]; final - verificada: +0.056 [+0.021, +0.101], fp +1 [0, +3]. Confirma.
- Sintético semilla 2419 (80 págs): negrita F1 A 0.321; final 0.850 (P 0.961, R 0.762, fp 8). Es MENOS que la variante verificada
  (0.919): sin cuerpo impreso la razón es 1.25 y se pierde recall en tablas limpias. Costo aceptado (lo falso pesa más).
- `banco_salidas` (Word, `generar.py`/`medir.py --tipos word --sin-omni`, A contra final): perdidas, inventadas, f1_palabras,
  cer_orden, paginas_de_mas: diferencia 0 exacta (IC95 [0, 0]); tinta_iou +0.0000 [-0.0001, +0.0002]. 0 renglones inventados.
- Costo (con carga; min de 3 repeticiones intercaladas; 20 págs con >= 15 celdas): A 65.6 s, final 66.8 s, razón 1.018 (cumple 1.10).
- Suite rápida: 4013 passed, 24 skipped, 113 deselected (4009 + 4 pruebas nuevas). `tests/test_tablas_estilo_celdas.py`: 25.
- Prueba `test_referencia_no_baja_del_cuerpo_impreso_de_la_pagina` reescrita para el mismo propósito con los valores de la nueva
  vara (etiquetas 0.18 en vez de 0.14); no se borró ninguna.

## Paneles (original | A | final), MIRADOS: 9 de los 20 generados
Se hicieron antes de añadir la cabecera de relleno completa, que solo suma celdas en negrita a filas ya mayoritarias.
Las páginas reales llevan etiquetas neutras (página real 1, 2…); de ellas solo se dice la forma.
- Página real 3 (cabecera con relleno de color): el original lleva TODA la fila en negrita; A deja casi toda; final: las 5 celdas en negrita. Bien.
- Página real 4: cabecera real en negrita; igual en A y final. Filas solapadas al pie: previas, iguales.
- Página real 5: final pone en negrita 2 de las 7 celdas de cabecera (el original las tiene todas, sin relleno): **cabecera a MEDIAS**; A no tenía ninguna.
- Página real 6 (letra angosta): el original tiene cabeceras en negrita; A marca algunas, final NINGUNA (6 perdidas, también las pierde la variante verificada). Todo o nada, no a medias.
- Página real 7: final recupera en negrita códigos y títulos de sección como el original; A los dejaba normales. Mejora.
- Página real 8: final marca solo la celda de título; las dos celdas de la fila siguiente (negrita en el original) quedan normales: **a medias**.
- Página real 9 (marca de agua, conjunto nuevo): **FALLA**. Final pone en negrita ~11 celdas del cuerpo de una tabla que en el original son normales (el cuerpo de la página es fino y la tabla va en otra letra). Los falsos totales del conjunto no suben (17 contra 21 de A), pero a la vista es formato inventado en una página; F3 no lo arregla.
- pub021 (PubTabNet borroso): final quita la negrita falsa de «Exon3-4» pero deja «Reverse Primer» normal (**a medias**). pub016: final y A ponen negrita falsa en celdas del cuerpo (final 11 falsas contra 7 de A).
  PubTabNet con verdad `<b>` (30 págs, 1080 celdas): A F1 0.23 (fp 41), variante verificada 0.35 (fp 76), final 0.30 (fp 37).
- No se miraron otras 9 páginas reales ni pub017 y pub025 (solo por conteo).

## Qué NO se cumple de la compuerta por defecto
«Ninguna fila de cabecera a medias en los paneles»: **no se cumple** en las páginas reales 5 y 8 y en pub021. Contando con la verdad, las filas 0
(>= 3 celdas, verdad toda en negrita) que salen a medias son 13 en A, 3 en la variante verificada, 3 con la vara nueva y 2 con la
cabecera de relleno completada: menos que antes, no cero. Propagar a las cabeceras sin relleno cuesta 21 falsos. Decide el equipo:
«menos cabeceras a medias que A y que la variante verificada; 246 ganadas contra 12 perdidas; 9 falsos» frente a esperar. La página real 9 es el
riesgo visible (formato falso en un cuerpo de tabla).
Límite: 2 páginas del corpus fallan al ESCRIBIR el Word con un valor negativo, antes y después del cambio (previo).

## Reproducir
`python benchmark/tablas/negrita_celdas_real.py cache|volcar|evaluar` (no publicado; rutas por argumento; el corpus real no se versiona); sintético:
`python benchmark/tablas/celdas_estilo.py --carpeta C --n 80 --semilla 2419`; banco: `generar.py` y `medir.py --tipos word --sin-omni`
con y sin `LEGERE_NEGRITA_CELDAS=trazo LEGERE_INDICES_CELDAS=0`. La verdad de PubTabNet sale de las etiquetas `<b>` de sus celdas.

## Tercera vuelta: guarda de cuerpo entero y cabecera coherente (oct-24)

H1 y H2 refinadas, con medidas; la compuerta por defecto se cumple SALVO dos puntos que se dicen abajo
(una cabecera a medias en el conjunto 3 y falsos <= 9 en las 2112 no medible). Código en `legereocr/salidas/tablas_doc.py`
(`_guarda_cuerpo_entero`, `_cabecera_con_contraste`).

**Salvedad de los conjuntos.** Los volcados de la vuelta 2 ya no existían: se RECONSTRUYERON tres conjuntos equivalentes del
mismo corpus (sin encabezados repetidos, `--dedup`): real 105 tablas, nuevo 112, tercero 99. Los números no son los de la
vuelta 2 (F1 v2 0.701 / 0.679 / 0.621, no 0.746 / 0.704) y las 2112 celdas exactas no se pudieron repetir; por eso «falsos <= 9
en las 2112» no es medible, y se comparan contra v2 sobre los mismos conjuntos.

### Experimento de H1 (tablas REALES con >= 60 % del cuerpo en negrita)
31 de 105, 38 de 112 y 24 de 99 (23-34 %, NO raras). La guarda tal como se planteó es insegura: F1 baja (dF1 -0.131 [-0.191,
-0.076], -0.158, -0.109 contra v2). Se refinó: la guarda solo actúa con >= 8 celdas de cuerpo, >= 60 % en negrita y la tabla
pesa MENOS de 1.35x la prosa impresa de la página (con >= 8 renglones de prosa; sin prosa, solo si la cabecera pesa >= 1.25x el
cuerpo). Entonces rehace la tabla (cuerpo y fila 0) contra su propia mediana, razón 1.25. Corte 1.35 entre las reales (1.40-1.60)
y las falsas (1.27, 1.32). Con 1.40 se perdía la cabecera de varias filas de una tabla real; con 1.35 no.

### H2 (cabecera coherente)
La planteada (completar toda fila 0 con >= 50 % en negrita) añade falsos; refutada. Refinada: fila 0 con >= 3 celdas, >= 50 %
en negrita y cuerpo medido; completa solo las celdas sin medida o con razón >= 1.1x la mediana del cuerpo.

### Resultado (regla final contra v2 y A; bootstrap pareado 2000, semilla 42)
| Conjunto | A F1 (fp) | v2 F1 (fp) | final F1 (fp) | perdidas vs A (fila 0) | ganadas | cuerpo falso v2 -> final | cabeceras a medias v2 -> final |
|---|---|---|---|---|---|---|---|
| real | 0.377 (45) | 0.701 (42) | **0.712** (28) | 16 (3) | 215 | 2 -> 1 | 1 -> 0 |
| nuevo | 0.282 (57) | 0.679 (12) | **0.681** (11) | 26 (5) | 272 | 0 -> 0 | 3 -> 2 |
| tercero | 0.344 (45) | 0.621 (15) | **0.621** (15) | 24 (5) | 206 | 0 -> 0 | 1 -> 1 |
Final - v2: real dF1 +0.011 [0.000, +0.034], fp -14 [-42, 0]; nuevo dF1 +0.002 [-0.002, +0.008], fp -1 [-3, 0]; tercero 0.
Final - A: real dF1 +0.324 [+0.24, +0.41]; nuevo +0.397 [+0.28, +0.52]; tercero +0.277 [+0.15, +0.41].
- Sintético 2419 (80 págs): negrita F1 0.853 (P 0.962, R 0.766, fp 8) contra 0.850 de la vuelta 2 y 0.321 de A. Cumple.
- Código y regla del evaluador son idénticos: 0 diferencias en 3579 celdas.
- `banco_salidas` (generar/medir Word, A contra final): diferencia 0 en palabras (perdidas, inventadas, f1_palabras, cer_orden).
- Costo: 1.02x (20 págs con >= 15 celdas, min de 3 repeticiones; cumple 1.10).
- Suite rápida: 4016 passed, 24 skipped, 113 deselected. 3 pruebas nuevas en `tests/test_tablas_estilo_celdas.py` (28 en el archivo); no se borró ninguna.

### Compuerta
- F1 >= vuelta 2 en los 3 conjuntos: SÍ (+0.011, +0.002, 0.000; ningún IC por debajo de cero salvo -0.002 en el nuevo).
- 0 tablas con cuerpo falso: NO en el conjunto real: queda 1 (contra 2 en v2); 0 en los otros dos.
- 0 cabeceras a medias en los paneles: casi. En el conjunto 3 queda 1 por conteo (una cabecera de varias filas) y 2 en el
  nuevo; en los paneles mirados no se ve ninguna.
- Falsos <= 9 en las 2112: no medible (conjuntos reconstruidos); en los equivalentes bajan (42 -> 28, 12 -> 11, 15 -> 15).
- Banco 0: SÍ. Costo: SÍ.

### Paneles (original | A | final), MIRADOS
- Página real 9 (la tabla que fallaba): el cuerpo de dos columnas ya no sale en negrita; solo la cabecera. Arreglado.
- Páginas reales 5, 8 y 3: cabecera entera en negrita; la 3 sigue entera.
- Página real 10 (conjunto 3, tabla de varias filas de cabecera): cabecera entera y cuerpo normal; la fila de título
  sale con su primera palabra en negrita y el resto no, igual que en A (renglón previo, no de esta vuelta).
- Página real 11 (cabecera sin relleno): dos celdas de cabecera en negrita, cuerpo normal; las cabeceras de letra chica quedan sin medir.
- Páginas reales 12 y 13 (conjunto 3): cabecera completa en la 12; la 13 conserva una cabecera de varias filas a medias (único caso).
- pub021 (PubTabNet borroso): no se midió en esta vuelta; sigue como en la vuelta 2.
- Página real 14: la cabecera «en negrita» que parecía fallar es un artefacto del recorte (el XML del docx no tiene negrita).

### Límites
La guarda no actúa en tablas de menos de 8 celdas de cuerpo ni cuando la tabla pesa >= 1.35x la prosa; sin prosa depende de
que la cabecera sea más gruesa. Los conjuntos son reconstruidos, no los de la vuelta 2.

### Reproducir
`python benchmark/tablas/negrita_celdas_real.py cache|volcar` (no publicado) y `evaluar3 --dedup --conjunto NOMBRE VOLCADO PDFS` (repetible; rutas
por argumento, el corpus real no se versiona). Sintético y banco, como en la vuelta 2.

## Cuarta vuelta: renglones girados, columna de rótulos y texto vertical (oct-24)

Los arreglos 1, 2 y 3 (el 3 se redujo a una salvaguarda: el arreglo de fondo cayó con el 1). Código en
`legereocr/salidas/tablas_doc.py` (`_tinta_de_linea`, `_columna_de_rotulos`) y `legereocr/salidas/word_tablas.py` (`_tam_pt`).
Conjuntos: real 151 págs, nuevo 146, tercero 138 y el
fresco de la verificación 135 (todos sin encabezados repetidos, los tres primeros reconstruidos como en la tercera vuelta).

### 1. Texto girado: causa y arreglo
Diagnóstico: en las páginas reales 15 y 14 las celdas que salían en negrita falsa eran las HORIZONTALES del cuerpo, no las giradas. Las celdas
giradas se medían con carreras horizontales de tinta (miden el largo del trazo, no su grosor) y daban un tallo bajo (0.06): bajaban
la mediana de la tabla y escondían de la guarda de cuerpo entero que el resto del cuerpo (> 60 % en negrita) era falso.
- Probado primero, **v1**: excluir las celdas giradas de las medidas (negrita = encabezado). Falsos 28 -> 8 en el real y el fresco,
  pero la F1 baja en nuevo y tercero (-0.006, -0.008) porque se pierden rótulos giratorios que sí van en negrita.
- **v2 (adoptado)**: enderezar el renglón (`np.rot90`) antes de medir tallo y tamaño cuando su caja es > 1.8x más alta que ancha.
  La medida es la misma que la de un renglón derecho (prueba `test_renglon_girado_mide_el_mismo_grosor_que_derecho`) y los rótulos
  giratorios en negrita se conservan.

### 2. Página real 16: por qué se perdía la columna
No era la guarda (0 de 16 rótulos en negrita antes de ella): la prosa de la página pesa 0.137 y los rótulos 0.151 (1.10x), bajo la
vara de 1.25x; al lado, la segunda columna pesa 0.10. La regla planteada (columna 0 con >= 50 % ya en negrita) no actúa (hay 0 %).
Regla adoptada, por contraste dentro de la tabla: >= 4 celdas en la columna 0, su mediana >= 1.35x la mediana del resto del
cuerpo y >= 80 % de ellas a >= 1.15x. Sin una celda falsa añadida en los cuatro conjuntos. El banco de salidas atrapó un caso (un
formulario XFUND cuyas etiquetas pesan 0.6x la prosa y contrastan con valores tecleados en serif fino): se añadió la condición
«con prosa en la página, la columna pesa >= 0.85x la prosa»; los rótulos reales medidos pesan >= 1.0x y los cuatro conjuntos no cambian.

### Resultado (regla final contra la tercera vuelta y A; bootstrap pareado 2000, semilla 42)
| Conjunto | A F1 (fp) | v3 F1 (fp) | final F1 (fp) | cuerpo falso v3 -> final | cabeceras a medias v3 -> final | final - v3 dF1 [IC95] | final - A dF1 [IC95] |
|---|---|---|---|---|---|---|---|
| real | 0.377 (45) | 0.712 (28) | **0.723** (9) | 1 -> 0 | 0 -> 0 | +0.011 [-0.014, +0.044] | +0.346 [+0.263, +0.435] |
| nuevo | 0.282 (57) | 0.681 (11) | **0.697** (11) | 0 -> 0 | 2 -> 1 | +0.017 [+0.004, +0.033] | +0.415 [+0.307, +0.533] |
| tercero | 0.344 (45) | 0.621 (15) | **0.632** (12) | 0 -> 0 | 1 -> 0 | +0.011 [-0.004, +0.030] | +0.289 [+0.168, +0.429] |
| fresco | 0.314 (54) | 0.647 (28) | **0.702** (8) | 1 -> 0 | 1 -> 0 | +0.056 [+0.016, +0.112] | +0.388 [+0.286, +0.489] |
Falsos finales contra A: real -36, nuevo -46, tercero -33, fresco -46 (todos con IC por debajo de 0). Página real 16: perdidas contra A en el fresco 23 -> 8
(la columna de 16 rótulos vuelve). Sintético 2419: negrita F1 0.853 (fp 8), igual que la tercera vuelta. Banco de salidas (Word, 74 págs,
vs A): 0 diferencias en palabras (f1_palabras, perdidas, inventadas, cer_orden). Costo del escritor, 20 págs con >= 15 celdas, mínimo de
5 repeticiones intercaladas contra A, con carga: 1.068x (una corrida de 3 repeticiones dio 1.158x: ruido de carga). Suite rápida: 4048 passed, 24 skipped, 113 deselected.

### 3. Texto vertical en el Word
`w:textDirection btLr` ya se escribía (`_escribir_celda`); lo que fallaba era el tamaño (`tam_px` de un renglón girado salía del largo).
Con el arreglo 1 el tamaño sale del grosor real: las páginas reales 9 y 15 salen con la letra de tamaño normal y la dirección correcta (btLr es la de
los rótulos del original). Salvaguarda añadida: sin tamaño medido, una celda girada usa el ancho de la caja (`_tam_pt`).
No se probó `tbRl`: ningún caso de los paneles lo necesita (el reconocedor tumba el renglón siempre igual y no guarda la dirección).

### Paneles (original | A | final), MIRADOS (fuera del repo)
- Página real 15: cuerpo normal como el original; rótulos giratorios en negrita como el original; letra girada de tamaño normal. A tenía 11 negritas falsas, v3 37. Sigue perdida
  la primera fila del cuerpo central (truncada), igual en A (previo).
- Página real 14: igual que la 15; cuerpo sin negrita falsa, rótulos giratorios en negrita.
- Página real 16: la columna de 16 rótulos en negrita, como el original y como A.
- Página real 9: la fila 19 (rótulos normales en el original) sale sin negrita falsa (A la ponía en negrita); la fila 20 conserva su negrita real.
  Falla vista: una celda con palabras revueltas sale con letra chica y en negrita; el texto revuelto es previo (A lo trae igual).
- Página real 3: cabecera con relleno entera en negrita, cuerpo normal, igual que el original.
- Páginas reales 17 y 18 (las que más ganaban): siguen ganando; columna de rótulos y fechas/nombres en negrita como el original. Una celda de cabecera pierde su texto
  en A y en la final por igual (previo).
- Texto inventado: 0 (el cambio no toca palabras; banco 0). Contenido perdido y desalineación: ninguno nuevo.

### Compuerta
F1 >= tercera vuelta: SÍ en los cuatro (el IC del real y el tercero toca 0). Falsos <= A: SÍ. 0 tablas de cuerpo falso: SÍ (cuatro conjuntos).
Página real 16 con su columna: SÍ. Banco 0: SÍ. Costo <= 1.10x: SÍ (1.068x). Suite rápida: SÍ (4048 passed).

### Reproducir
`bash` del volcado con `benchmark/tablas/negrita_celdas_real.py volcar --cache <caché> --salida <json>` (no publicado; ahora vuelca `v`, celda girada) y
`evaluar3 --dedup --conjunto NOMBRE VOLCADO PDFS`; A = `regla_trazo_antiguo`, final = `regla_vigente`.

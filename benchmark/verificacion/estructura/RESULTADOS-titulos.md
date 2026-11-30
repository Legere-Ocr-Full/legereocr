# Niveles de título: qué hacer con el cambio (19-oct-2026)

Pasos: medir opciones, confirmar una vez, OmniDocBench, código y prueba. Veredicto: se reemplaza la altura de la caja por el **ancho de letra** (opción d, surgida de los datos); gana a revertir y a la versión actual.

## Por qué falla la altura (datos del ajuste)
Con 419 títulos de 48 documentos (10 esquemas, 7 fuentes): la altura de caja / cuerpo da `0.74·tamaño + 0.17` con ruido 0.105 en unidades de tamaño real; los títulos sin descendentes miden 0.067 menos. Dividir entre 0.6 (`ratio_medido`) amplifica ese ruido. El **ancho de la línea / suma de avances de sus letras** (tabla sans genérica, milésimas de em), dividido entre el mismo cociente del cuerpo de la página, da ruido 0.05 y no depende de los descendentes ni de mayúsculas.

## Datos
* Ajuste: 48 documentos del generador de la verificación (`segunda/generar_titulos.py` (no publicado), semilla 32000, 419 títulos) y 36 del generador nuevo (`segunda/generar_titulos_conf.py` (no publicado), semilla 39000, 292 títulos, 1 a 3 palabras por título). OCR guardado en pickle, un solo OCR para todas las opciones.
* Confirmación: 60 documentos, **semillas 40000-40059**, fuentes Arial, Calibri, Times, Verdana, Tahoma y Cambria, 10 esquemas de 2 a 4 niveles (un tamaño y varios, numerado y no, negrita y no), 559 títulos. Medida una sola vez con los parámetros congelados en el ajuste (`CALIBRACION_ANCHO` 1.03, salto 1.08).
* Métrica: nivel de punta a punta en el Markdown (`segunda/niveles_json.py` (no publicado)): el nivel del encabezado igual al esperado.

## Resultado (ajuste, niveles correctos de punta a punta)
| Opción | 48 docs (419) | 36 docs (292) |
|---|---|---|
| (a) revertir el cambio | 260 | 158 |
| actual (el cambio) | 239 | 190 |
| (d) ancho de letra, salto 1.08 | 398 | 245 |

Sobre los datos recogidos (701 títulos), simulado sin el Markdown: (a) 384, actual 401, (c) híbrido 398, (b) altura sin descendentes calibrada (mejor salto 1.12) 429, (d) 544.

## Confirmación (UNA corrida, 559 títulos)
| Opción | Correctos | IC95 de (d) menos esa opción, pareado por documento |
|---|---|---|
| (a) revertir | 320 (57 %) | +0.211 [+0.117, +0.309] |
| actual el cambio | 348 (62 %) | +0.161 [+0.070, +0.253] |
| **(d) ancho de letra** | **438 (78 %)** | |

Por esquema, (d) gana en los de varios tamaños (C2, 3 niveles sin numerar: 24 a 68 de 87; C5, 4 niveles: 26 a 59 de 77) y en los de un tamaño con numeración empata o mejora (C3 12/12, C6 67/68). Pierde en C10 (dos niveles numerados del mismo tamaño y un tercero menor: 69 a 45 de 78). Causa: la versión actual acertaba por casualidad al fundir las clases; con las clases bien separadas `Escala.nivel` no contaba los niveles que la numeración ocupa en la clase de arriba.

Para eso se hizo `Escala.desplazamientos` (una clase con varias profundidades empuja a la siguiente). Se vio DESPUÉS de la confirmación, así que su efecto no es limpio: la misma banco da 470/559 (C10 77/78). En el ajuste (banco que no tiene C10) no cambia nada (398 y 245), y la sonda de títulos pasa de 21/24 a 22/24 (arregla `jerarquia_mixta_dos_clases`). Las dos que fallan (`romano_letra_numero`, `letra_luego_numero`) son el límite conocido de «I./A)/1.».

## OmniDocBench prueba (129 págs, evaluador propio aislado en `<tmp>`, caché `_ver`)
Antes y después, con el código final: texto 0.0746, orden 0.1899, TEDS 63.8, TEDS-estructura 75.5 (idénticos). 24 de 129 archivos cambian de nivel de encabezado (106 encabezados); el texto de las demás líneas no cambia.
Nota: el Markdown del árbol principal difiere de una copia limpia en 7 archivos por motivos ajenos al cambio (entorno); la comparación se hizo en el mismo árbol.

## Qué se hizo
* `post/titulos.py`: `avance`, `tamano_relativo`, `CALIBRACION_ANCHO`, `SALTO_CLASE_ANCHO` y `Escala.desplazamientos`. Se **conservan** `ratio_medido` y `SALTO_CLASE_MEDIDO` porque `indice_pdf.py` (otro trabajo) los importa.
* `salidas/markdown.py`: el tamaño del título sale del ancho; si falta texto, cae a la altura. Solo ese archivo y los tres de abajo.
* Pruebas: `tests/test_titulos_ancho.py` (3) y ajuste del fixture de `tests/test_titulos.py` (sus anchos eran arbitrarios).

## Límites
* Banco sintético con fuentes de Windows; no hay documentos escaneados con ruido en estos bancos (la verificación anterior sí tenía giro y desenfoque). La calibración 1.03 supone títulos en negrita; sin negrita el tamaño sale ~5 % bajo (C7 y C9 siguen perdiendo el nivel más pequeño, cercano al cuerpo).
* El índice del PDF (`indice_pdf.py`) sigue con la altura: aplicarle el ancho es trabajo de quien lo toca (`tamano_relativo`, `avance`).
* Parámetros fijados en un banco sintético; conviene repetir en documentos reales con niveles conocidos.

## Verificación independiente (20-oct-2026)

Pasos: banco propio con ataques, tres estados con IC95 pareado, páginas reales y límites.
Veredicto: **parcial**. El ancho de letra gana a los dos estados anteriores con diferencia significativa en el banco sintético, pero (a) la cifra del autor (78 %) no se reproduce, (b) en 9 páginas reales etiquetadas a ojo no mejora, (c) hay familias donde falla de forma sistemática.

**Método.** Generador propio (`tercera/generar_ataque.py` (no publicado), semillas 50000-50153): 11 categorías x 14 documentos, 154 documentos, 1468 títulos, verdad = profundidad. Categorías: base, títulos condensados (Impact), anchos (Verdana/Tahoma sobre cuerpo Times/Calibri/Georgia), monoespaciada (Consolas/Courier), mayúsculas, letras espaciadas (por pista y con espacios), sin negrita, de 1-2 palabras, numerados, dos columnas, degradado (100 dpi, desenfoque, ruido). Un OCR por documento (`tablas=True`, como el autor) y el MISMO pickle para tres raíces: el cambio (= la versión previa), el cambio (= la versión previa) y el cambio (versión final). Métrica: la del autor (nivel del encabezado del Markdown). En mi banco 59 documentos tienen escalones de tamaño < 15 % entre niveles (inseparables por cualquier medida de tamaño); por eso se reporta también el subconjunto separable.

| Estado | Todo (1468 títulos) | Separable (95 docs, 794 títulos) |
|---|---|---|
| la versión previa | 534 (36 %) | 338 (43 %) |
| la versión previa | 543 (37 %) | 350 (44 %) |
| versión final | **820 (56 %)** | **542 (68 %)** |

IC95 pareado por documento, versión final menos la versión previa: +0.189 [+0.144, +0.235] (todo), +0.242 [+0.174, +0.307] (separable); versión final menos la versión previa: +0.195 [+0.147, +0.244] y +0.257 [+0.187, +0.324]. Significativo.

Por categoría en el subconjunto separable (aciertos de versión final): anchos 70/90, 1-2 palabras 76/97, degradado 66/70, sin negrita 51/58, dos columnas 45/58, numerado 26/35, letras espaciadas 58/93, mayúsculas 58/104, condensada 50/90, **monoespaciada 24/63** (Consolas 10/32, Courier 14/31). En todo el banco, condensada, numerado y 1-2 palabras no tienen ganancia significativa sobre la versión previa (el IC95 incluye 0).

**Hallazgos.**
* Monoespaciada: la tabla de avances es de una sans proporcional; un título en Consolas/Courier mide más ancho por letra y sale más grande de lo que es (38 % de acierto). Límite estructural, no se arregla en local.
* Condensada (Impact) y mayúsculas: 56 %. Cuando título y cuerpo comparten fuente el sesgo se cancela (por eso Times, Georgia y Verdana salen bien); cuando difieren, no.
* Sin negrita: NO se reproduce el 5 % del autor; 51/58 (88 %) en el banco separable.
* Letras espaciadas: no engañan de forma masiva (88/140 frente a 47 y 32 de los estados anteriores), pero 33 títulos bajaron de nivel de más.
* Dos columnas: 24 de 161 títulos ni siquiera salen como encabezado (es detección, no nivel).
* Sin layout (`analizar` sin `tablas`): casi todo sale como nivel 1; versión final 129/1468 frente a 113/1468 (+0.011 [+0.003, +0.019]). El cambio sirve en la práctica solo con la red de layout.
* La cifra del 78 % no se reproduce: 56 % (68 % separable) con otro generador y más ataques.

**Páginas reales** (26 candidatas del corpus de pliegos, 12 vistas, 9 con >= 2 títulos etiquetadas a ojo: 32 títulos, 53 pares; etiquetas y mapa fuera del repo; `tercera/real_pares.py` (no publicado)). Se puntúa si el Markdown respeta la relación (<, =, >) entre pares de títulos de la misma página.

| Estado | Pares correctos |
|---|---|
| la versión previa | 28/53 |
| la versión previa | 33/53 |
| versión final | 28/53 |

Los títulos del mismo estilo salen iguales en los tres estados; donde la jerarquía se ve solo por numeración o centrado («CAPÍTULO I» sobre «1.1.») el versión final los deja al mismo nivel (una página pierde 5 pares frente a la versión previa). n = 9 páginas: sin significancia, pero sin evidencia de mejora real. En una página con logos, dos de ellos salen como títulos (falso positivo del layout, ajeno al cambio).

**Recomendación.** Conservar el cambio (mejora significativa y grande en sintético con layout), pero citar 56-68 % y no 78 %. Pendiente: monoespaciada (tabla de avances por fuente o detectar ancho constante) y un banco real mayor con jerarquía por numeración.

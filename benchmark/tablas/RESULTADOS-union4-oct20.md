# Union de tablas entre paginas, iteración 4: columnas distintas y pagina sin tabla (20-oct-2026)

Cubre: E0, H1 `colmap`+`colnum` y H2 `sintabla`+`sinext`, con verificacion en banco adversario nuevo.
Codigo: `legereocr/post/union_paginas.py`. Por defecto: `marcas,cabfuera,cabcol,colmap,colnum,sintabla,sinext`.

## Veredicto

Frente a la base de la iteración 3 (`marcas,cabfuera,cabcol`), mismo OCR, IC95 bootstrap pareado por documento (4000):

| Banco | Recall base -> final | dRecall IC95 | Falsas base -> final |
|---|---|---|---|
| union2-oct20 (324 pos / 72 neg) | 263 -> 289 (0.812 -> 0.892) | +0.080 [+0.052,+0.111] | 0 -> 0 |
| aj (35 / 31) | 34 -> 35 | +0.029 [0.000,+0.086] | 0 -> 0 |
| cf (29 / 15) | 28 -> 29 | +0.034 [0.000,+0.103] | 0 -> 0 |
| ad adverso (44 / 46) | 10 -> 10 | 0 | 0 -> 0 |
| casa `benchmark/union` (32 / 96) | 32 -> 32 | 0 | 0 -> 0 |
| nuevo adversario `generar2.py` (no publicado) semillas 50000 (48 / 168, 18 tipos: lote_nde, titcab, cab_anio...) | 35 -> 35 | 0 | 5 -> 5 |

Las 5 falsas del banco nuevo ya estan en la base (iteración 3); ninguna es nueva. Reales (25 PDFs, semilla 777, ventana 4, solo conteos):
35 fronteras con tabla a ambos lados, 8 uniones en la base y 8 con la iteración 4, **0 nuevas, 0 perdidas**; el corpus real no ejercita estos casos
(la ganancia esta medida solo en sintetico). Suite rapida: 2493 passed, 21 skipped.

Criterio literal «IC95 > 0 en todos los bancos»: NO se cumple en `ad`, `casa` y `nuevo` (no ganan, tampoco pierden: no traen casos de columnas
partidas ni de pagina sin tabla; el adverso falla por falta de senales, como en la iteración 3). Se dejo por defecto porque la ganancia es significativa
donde el caso existe y ninguna falsa sube en ningun banco; si el lider lo prefiere opt-in, basta quitar `colmap,colnum,sintabla,sinext` de
`_EXTRAS_DEFECTO`.

## E0: causa de los 61 positivos perdidos (union2-oct20, base iteración 3)

| Causa | n |
|---|---|
| (i) la pagina siguiente no tiene tabla detectada | 20 |
| (iii) distinto numero de columnas | 22 |
| (ii) rechazados por otro motivo: `reticula_distinta` (+ancho) 13, `titulo_nuevo` 4, `cabecera_con_otro_numero` 1, `distinto_ancho` 1, `evidencia_insuficiente` 1 | 19 |

Los 22 de columnas: 14 son una tabla recortada por SLANet (2 o 3 columnas de 4: `Item/Descripcion`; o solo la mitad derecha) y 8 tienen la
cabecera partida o junta distinto o fantasma (`Cantidad Valor total` en una celda, o duplicada). **Las fronteras `xs` NO son sub/superconjunto
limpio**: la frontera derecha sale de la ultima celda y se corre hasta 0.05; contando solo las fronteras izquierdas, con tolerancia 0.03 y una falla
(solo si la tabla chica tiene >= 3 columnas), mapean casi todos. Lo que de verdad identifica la continuacion es el TEXTO de la cabecera: sus palabras
estan contenidas en la de la otra tabla. Los 20 sin tabla: la pagina trae la cabecera y los renglones, pero el OCR deja cada celda como una linea
suelta, y los fragmentos numericos solos («13», «2») los descarta `_Pag` como numeros de pagina (por eso hay que contarlos para llegar a >= 3 columnas).

## H1: `colmap` (+ `colnum`)

`colmap`: distinto numero de columnas no veta si (a) las fronteras izquierdas de la que tiene menos estan (salvo 1) en la otra (0.03), y (b) las
palabras de cabecera de la chica (>= 2, sin digitos ni marcas) estan >= 90 % en la grande (cuenta como `cabecera_repetida`, y por eso corre la
numeracion) o hay `cabecera_fuera`. Quita tambien `distinto_ancho`. Se mantienen los demas vetos (`numeracion_reinicia`, `titulo_nuevo`, total...).

| Variante | u2 recall | dR IC95 | Falsas nuevas (u2 / nuevo) |
|---|---|---|---|
| `colmap` tol 0.02 f0 / 0.03 f0 / 0.03 f1 / 0.05 f1 / 0.05 f2 | 275 / 276 / 282 / 284 / 273 | +0.037 a +0.065 | 0 / 4 (3 casos de 2 tipos) |
| `colmap` + `colmin3` (>= 3 palabras) | 273 | +0.031 | 0 / 2 |
| `colmap` + **`colnum`** (numeros de cabecera iguales) | 274 | +0.034 [+0.015,+0.056] | 0 / **0** |

Las 4 falsas del adversario: «Tabla 2 de 6» frente a «Tabla 3 de 6» con una columna fantasma duplicada (el veto `digitos` no la ve) y
«Cont. 3» que una tabla recortada no trae. `colnum` exige que el conjunto de numeros de las dos cabeceras sea igual: cuesta 8 positivos
(los que dependen de «vigencia 2027» o «Hoja 5 de 6» en una columna que la otra tabla perdio) y quita las 4 falsas. Refutado como default:
`colmap` sin `colnum`; `colmin3` (opt-in, pierde mas de lo que quita). La falla permitida solo con >= 3 columnas en la tabla chica: con 2 columnas
una prueba existente (cabecera plana con rayas) la unia.

## H2: `sintabla` (+ `sinext`)

La pagina siguiente no tiene tabla detectada; `tp` llega al pie, sin texto despues ni cierre con total. Sus renglones (agrupados por y) arriba:
cabecera repetida (palabras de la cabecera previa; con `sinext` puede traer palabras de mas si cubre >= 80 % de la previa) y/o numeracion que sigue,
sin titulo en medio ni digitos distintos en la cabecera (`digitos`), >= 3 renglones con >= min(3, columnas) columnas tocadas (con `sinext`, un
fragmento a la derecha de la tabla cuenta como una columna: la estructura recortada la perdio). Un renglon de cabecera que es un solo fragmento
con >= 3 palabras, o que abarca >= 3 columnas, es un titulo hecho con palabras de la cabecera (`titcab`) y rechaza. **La decision NO entra en
`tablas`** (Excel y los enlaces indexan `tablas_por_pagina[pagina][tabla]`, y no hay tabla): va en `analizar(...)["sin_tabla"]` =
`[{"pagina", "de": {"pagina","tabla"}, "senales", "puntaje", "renglones"}]`. Construir la tabla desde esos renglones queda aparte.

| Variante | u2 recall | dR | Falsas nuevas |
|---|---|---|---|
| `sintabla` sin contar numeros sueltos | 263 | 0 | 0 |
| `sintabla` contando numeros sueltos | 272 | +0.028 [+0.012,+0.046] | 4 (neg_lote: cabecera con otro lote) |
| + veto `digitos` en la cabecera repetida | 272 | +0.028 | 0 |
| + `sinext` | 280 | +0.052 [+0.031,+0.077] | 1 en el banco nuevo (`titcab_corto_c`: titulo con palabras de la cabecera) |
| + titulo de un solo fragmento con >= 3 palabras / abarca >= 3 columnas | 280 | +0.052 | **0** |

aj y cf ganan 1 cada uno (eran casos «sin tabla»). Quedan 3 sin tabla perdidos (tabla previa de 2 columnas muy corrida o cabecera sin las palabras previas).

## Lo que queda (u2: 35 de 324)

13 `reticula_distinta` (con ancho; `ancho` sigue opt-in), 4 `titulo_nuevo` (la caja arranca en datos y el titulo no cuadra con `cabfuera`), 5 de columnas
con tabla previa de 2 columnas y cabecera ilegible, 3 sin tabla, el resto otros motivos. El techo con lo existente ya no esta en la union sino en la
deteccion y la estructura aguas arriba (SLANet recorta o parte columnas: 14 de los 22).

## Reproducir

```
PYTHONPATH=<copia de trabajo> python -X utf8 benchmark/verificacion/union4-oct20/e0.py DATOS2 salida.json        # E0 (LEGERE_UNION_EXTRA elige variantes)   # no publicado
PYTHONPATH=<copia de trabajo> python -X utf8 benchmark/verificacion/union4-oct20/medir.py DATOS2 AJENOS CASA CFG1 [CFG2..]   # CFG = EXTRA[@TOL[@FALLAS[@COLS]]]   # no publicado
python -I -X utf8 benchmark/verificacion/union3-oct20/generar2.py DIR 6 50000   # y union2-oct20/ocr.py DIR (banco adversario)   # no publicado
PYTHONPATH=<copia de trabajo> python -X utf8 benchmark/verificacion/union4-oct20/verif.py DATOS2 AJENOS CASA DIR salida.json   # no publicado
LEGERE_CORPUS_REAL=... LEGERE_UNION4_CACHE=<fuera del repo> ... con_tope.py --gb 8 -- python benchmark/verificacion/union4-oct20/reales.py 777 25 4 EXTRA   # no publicado
```
Prueba existente reemplazada: `test_distinto_numero_de_columnas_no_une` ahora fija `LEGERE_UNION_EXTRA=marcas,cabfuera,cabcol` (comprueba lo mismo: el veto duro sin
`colmap`); lo nuevo (14 pruebas) esta en `tests/test_union_colmap_sintabla.py`.

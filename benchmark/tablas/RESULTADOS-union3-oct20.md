# Union de tablas entre paginas, iteración 3: recall sin falsas nuevas (20-oct-2026)

Cubre: E0, H1, H2 (incluidos los casos de la verificación), H3 y H4; además `cabfuera`, `vocab` y `ancho`.
Codigo: `legereocr/post/union_paginas.py` (`_extra`, `LEGERE_UNION_EXTRA`, por defecto `marcas,cabfuera,secuencia`).

## Veredicto

| Variante | Efecto | Veredicto |
|---|---|---|
| `marcas` (H1): marca de continuacion con su numero y marca de pagina fuera de la comparacion de cabeceras | `cont_num` 16 a 29 de 36; recall union2 +0.043 [+0.022,+0.065] | **por defecto** |
| `cabfuera`: renglones sobre la 2.a tabla que repiten la cabecera previa (la caja arranca en datos) | +0.028 mas; `lote_igual`, `pag`, `sin_digitos`, `cont_num` | **por defecto** |
| `secuencia` (H2 + verificación): «Parte N a N+1», fecha dia-mes y «No.» no disparan `digitos` | sin efecto en los bancos (no hay esos casos); 3 de 3 casos de la verificación resueltos en pruebas; ano y lote distintos siguen vetando | **por defecto** |
| `vocab` (viene de, suite, continuacao en el texto entre tablas) | 0 en todos los bancos | opt-in |
| `ancho` (perdona `distinto_ancho`+`reticula_distinta` con evidencia >= 3.5 y cuenta) | +0.009 [0.000,+0.022] | opt-in: ancho distinto es el rasgo de «otra tabla», no hay banco con negativos de ese tipo |

Conjunto por defecto frente a `LEGERE_UNION_EXTRA=ninguno`, mismo OCR, IC95 bootstrap pareado por documento (4000):

| Banco | Recall antes -> despues | dRecall IC95 | Falsas antes -> despues |
|---|---|---|---|
| union2-oct20 (limpio+degradado, 324 pos) | 240 -> 263 (0.741 -> 0.812) | +0.071 [+0.043,+0.102] | 0/72 -> 0/72 |
| union2-oct20 prueba (impares) | 118 -> 130 | +0.074 [+0.037,+0.117] | 0 -> 0 |
| aj (35 pos / 31 neg) | 34 -> 34 | 0 | 0 -> 0 |
| cf (29 / 15) | 28 -> 28 | 0 | 0 -> 0 |
| ad adverso (44 / 46) | 10 -> 10 | 0 | 0 -> 0 |
| casa `benchmark/union` (32 / 96) | 32 -> 32 | 0 | 0 -> 0 |

Por tipo (de 36 = 18 limpios + 18 degradados): `cont_num` 16 -> 31, `lote_cont` 23 -> 25, `lote_igual` 30 -> 32, `pag` 28 -> 30,
`sin_digitos` 27 -> 29; `anio_igual` 28, `hoja` 27, `cuadro_cont` 31, `saldo` 30 sin cambio. Criterio «IC95 > 0 en el banco adverso»:
no se cumple (0 de ganancia) porque el adverso falla por falta de senales (continuaciones sin cabecera ni numeracion, E0), y la unica
palanca (`texto_sin_cabecera`) ya esta refutada. `benchmark/union` prueba: igual.

Reales (25 PDFs al azar de las dos carpetas de corpus, semilla 777, ventana de 4 paginas, pico 3.85 GB; solo conteos): 35 fronteras con tabla
a ambos lados, 8 uniones en la base y 8 con las variantes, **0 nuevas, 0 perdidas** (tampoco con `ancho`). El corpus real no ejercita estos casos;
la ganancia esta medida solo en sintetico. Suite rapida: 2394 passed, 15 skipped.

## E0: causa de cada positivo perdido (union2-oct20, 84 de 324 antes; 61 despues)

(i) sin par de tablas / tabla vacia (detección o estructura, aguas arriba); (ii) evaluado y rechazado; (iii) distinto numero de columnas (estructura).

| Tipo | (i) lim/deg | (ii) lim/deg | (iii) lim/deg | Despues de la iteración: (i) / (ii) / (iii) |
|---|---|---|---|---|
| `anio_igual` | 0/1 | 1/1 | 4/1 | 1 / 2 / 5 |
| `cont_num` | 1/0 | 13/4 | 0/2 | 1 / 4 / 2 |
| `cuadro_cont` | 0/1 | 1/0 | 1/2 | 1 / 1 / 3 |
| `hoja` | 0/0 | 3/0 | 4/2 | 0 / 3 / 6 |
| `lote_cont` | 4/4 | 1/2 | 1/1 | 8 / 2 / 2 |
| `lote_igual` | 0/0 | 3/3 | 0/0 | 0 / 4 / 0 |
| `pag` | 1/1 | 0/2 | 2/2 | 2 / 0 / 4 |
| `saldo` | 2/1 | 2/0 | 0/1 | 3 / 2 / 1 |
| `sin_digitos` | 2/2 | 2/1 | 1/1 | 4 / 1 / 2 |
| total | 10/10 | 26/13 | 13/12 | 20 / 19 / 22 |

Banco adverso `ad`: 34 perdidos, 100 % tipo (ii): `evidencia_insuficiente` (25, puntaje 0 o 1) y `reticula_distinta` (9); continuaciones
sin cabecera ni numeracion (glosarios, `pos_desp`). `aj`/`cf`: 1 perdido cada uno, ambos (i).

Motivos de (ii) antes: `cont_num` = cabecera NO reconocida como repetida (solo `columnas_compatibles`, puntaje 1.0): la celda
«Cuadro 14 (continuacion 2) Valor total» no se parece (< 0.80) a «Cuadro 14 Valor total», y el veto `reticula_distinta` o la falta de evidencia hacian el resto.
Las 18 de `cont_num` limpio perdidas eran asi; en degradado la cabecera sale partida por el OCR y se reconocia, de ahi la anomalia
degradado > limpio. Resto de (ii): renglones de la propia cabecera FUERA de la caja de la tabla (`titulo_nuevo`, 11 casos: la deteccion
arranca la caja en la primera fila de datos).

## H1-H4

* **H1 confirmada, por otro camino**: no era la regla `cabecera_propia_distinta` sino el parecido por celda. `marcas` quita marca y numero.
* **H2**: los numeros de pagina ya se quitaban en `_texto_cabecera`; los `hoja` perdidos son (iii) y cabecera fuera de caja. No hizo falta
  una senal de secuencia +1. Casos de la verificación (`Parte 1 a 2`, `31 de enero a 28 de febrero`, `No. 2 a 3`): resueltos con `secuencia`
  (solo palabras de parte: parte, tomo, volumen, segmento; fechas dia-mes; «No.»); `Lote 3 a 4`, `vigencia 2025 a 2026` y fechas con ano distinto siguen vetando (pruebas).
* **H3 domina el residuo**: 20 (i) + 22 (iii) = 42 de 61 perdidos son de deteccion/estructura (tabla ausente, columnas 2 o 3 frente a 4 con la celda de la cabecera fusionada o partida). No se parcho: a la cola de tablas.
* **H4**: tras `marcas,cabfuera` solo 1 positivo queda en `evidencia_insuficiente` (puntaje 1.0 frente a umbral 2.0); no hay nada que barrer.

## Reproducir

    PYTHONPATH=<wt> python -X utf8 benchmark/verificacion/union3-oct20/e0.py DATOS2 DATOSAJENOS salida.json   # no publicado
    PYTHONPATH=<wt> python -X utf8 benchmark/verificacion/union3-oct20/medir.py DATOS2 DATOSAJENOS CASA ninguno marcas,cabfuera,secuencia   # no publicado
    LEGERE_CORPUS_REAL=... LEGERE_UNION3_CACHE=... python benchmark/verificacion/union3-oct20/reales.py 777 25 4   # no publicado

# Vista de fotos del PDF presentable (y `mejorar`) — oct 26

H3 sin hallazgo (ver abajo).

## H1 — qué paso hace el defecto (D22_L2, recibo sobre mesa roja)
Ablación en `pre.corregir` (UVDoc ya aplicado; la foto se re-diagnostica con `iluminacion_desigual`, `bajo_contraste`, `borrosa`):

| Paso apagado | Resultado en la mesa |
|---|---|
| ninguno (hoy) | moteado rosa + halo oscuro |
| afilado | igual |
| CLAHE | halo, grano mucho menor |
| aplanado de fondo | sin halo, mesa lisa (roja) |
| los tres | mesa limpia |

El **halo** lo hace `aplanar_fondo` (flat-field con gaussiano de sigma = lado/12 sobre 256 px: el papel blanco sube el «fondo» estimado de la mesa vecina y la divide de más). El **moteado** lo amplifica el CLAHE (y el aplanado, que multiplica el grano). No hay interruptor `LEGERE_*` para estos pasos; se midió parcheando las funciones. H3: en las 51 fotos el texto de las cajas no cambia entre hoy y nuevo y no se vio halo sobre texto; no se arregla aquí.

## H2 — imagen de vista aparte
`pre.corregir(..., vista=dict)` deja `geo` (misma geometría final —UVDoc, reescala, giro— sin fotometría) y `valido`. `pre/vista.py` compone: papel = región sin bordes duros (gradiente a 400 px) alrededor de la caja de texto más grande, más píxeles del mismo croma del papel (sombras de reja/mano), más las cajas del OCR dilatadas; dentro, la corregida; fuera, `geo` con niveles globales por canal (blanco del papel a 255). Se descartó la máscara del núcleo (`foto_esquinas`): en estos recibos es la hoja roja entera, no el recibo. Si no hay mesa que conservar (papel > 98.5 % o < 2 %) sale la corregida intacta. `api.py` lo aplica solo en el presentable (contextvar fijado por `_procesar_pagina(vista=True)`, también cuando gana el nivel 2); `mejorar` usa la región central como semilla. Interruptor `LEGERE_VISTA_FOTO=0`.

## Compuerta (51 + 62 + 10 páginas, `benchmark/banco_salidas/presentablefoto.py`)
| Banco | n | Documento idéntico | Imagen idéntica | Cajas con píxeles cambiados |
|---|---|---|---|---|
| Fotos SmartDoc L1-L5 + CORD | 51 (33 con UVDoc) | 51/51 | 33/51; 18 cambian | 0.0 % en las 18 |
| GT limpias/degradadas (1 de cada 4), XFUND es/de | 62 | 62/62 | 62/62 | — |
| PDF nativos sintéticos | 10 | 10/10 | sin imagen | — |

(El `Documento` se compara sin tiempos ni `foto_esquinas/perspectiva/ocupacion`: esa detección no es determinista de una corrida a otra, con o sin vista, en décimas de px.) Las 15 fotos «idénticas» con UVDoc son páginas que llenan el cuadro: no hay mesa que preservar.

Tamaño y tiempo (PDF presentable, `presentablefoto_tamano.py`, máquina con carga):
| Grupo | KB sin / con vista | KB `--mrc` sin / con | tiempo sin / con |
|---|---|---|---|
| 21 no-foto (GT, XFUND, nativos) | idénticos | idénticos | 31.9 / 28.3 s; mrc 29.7 / 29.4 s (ratio 0.89, 0.99) |
| D22_L2 | 2407 / 546 | 791 / 80 | 8.2 / 7.8 s |
| D24_L4, D21_L4, D29_L4, D28_L5 | 2100-2360 / 830-930 | 640-770 / 115-135 | +0 a +1.6 s (con carga, +5 a +30 %) |
| D27_L3 Ob1 | 1070 / 528 | 197 / 86 | 10.8 / 11.4 s |
| resto (papel llena el cuadro, cord) | ± 0.2 % | ± 0.1 % | ruido |

## Paneles (original | hoy | nuevo), 18 que cambian, vistos uno a uno
Las 18 (D19_L2, D19_L4 Ob1, D21_L4, D24_L4, D27_L2, D27_L3 Ob1, D29_L4, D2_L2 Ob1, D30_L4, D7_L2, D23_L2 Ob3, D24_L2 Ob1, D28_L5, D22_L2, cord_072, cord_078 y dos más): en las de mesa roja sobre un recibo (D21, D24, D27, D29, D22, D23, D24_L2, D30, D28) el moteado y el halo desaparecen: la mesa sale lisa con sus sombras reales (mano, reja) y el recibo queda igual de blanco. Papel sin halo (D19_L2/L4, D2, D7, cord_072/078): cambio de 0.1-15 % de píxeles, solo el borde de la mesa; texto igual. Sin texto aclarado, perdido, inventado, corrido ni formato falso; los renglones inventados no aplican (el OCR no cambia). Defectos vistos: el borde inferior del papel de D27_L3 sale algo irregular (máscara con 2-3 px de más); en cord_078 (mesa clara de mármol) mesa y papel salen casi iguales a hoy (sin ganancia, sin daño). Una versión intermedia dejaba una franja de papel en sombra (reja) sin aplanar (S_D10_L5); el croma del papel la corrigió (hoy esa página sale idéntica a hoy).

## Reproducir
`python -I -X utf8 benchmark/banco_salidas/presentablefoto.py --lista L.txt --salida R.json --paneles DIR` y `presentablefoto_tamano.py` (bajo `benchmark/con_tope.py --gb 6`, `LEGERE_MODELOS` fijado).

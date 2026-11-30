# Sombras duras a defecto: compuerta v2 y la fila de Paddle (oct-2026)

**Sin medir: fotos con sombra dura real.** Resultado: **el aplanado de sombras duras (modo 1) queda ENCENDIDO por defecto**
(`LEGERE_SOMBRA_DURA=0` lo apaga; el modo 2 sigue opt-in). Tiempos «con carga» (máquina con carga ajena): costo relativo, no cifra publicable.

## Veredicto por hipótesis

| Hipótesis | Veredicto |
|---|---|
| H1 falsa alarma del margen / logos | **Confirmada y cerrada.** GT 172: la compuerta pasaba de 23 disparos a **0**; sombras duras sintéticas 69/70 sin contar los pliegues suaves (ver abajo); controles sin sombra 0/98. |
| H2 por qué gana Paddle en suaves | **Medida, parcial.** La lectura CRUDA gana a nuestro `pre` en sombras suaves (+0.043 CER global de `pre` frente a crudo, S), pero no por el aplanado duro: ver §H2. El modo 2 cierra parte y pierde en el GT, así que no es defecto. |
| H3 fotos con sombra dura real | **No medida.** Los bancos públicos (SD7K: OneDrive/OpenXLab, 9 GB; Kligler y Jung: Kaggle) no están en una fuente permitida por las reglas de descarga (solo repos de los autores, Hugging Face de los autores, página oficial, PyPI) ni caben en el tope de disco/tiempo. Las fotos siguen excluidas. |
| H4 costo | **Cumplida.** Compuerta 105 -> ~48 ms a 3500x2480 (imagen reducida a 1400 px y elemento de 10 px solo para la compuerta); pipeline en páginas sin sombra: **1.022x** mediana (1.036 media), 12 páginas x 4 iteraciones intercaladas. |

## Compuerta v2 (`pre/sombra_dura.py`)

Un escalón (ya continuo y largo) cuenta como sombra solo si, en una banda de 6 alturas x alrededor suyo: (a) el papel del lado oscuro es **>= 0.04 y < 0.45** del claro (ni negro ni suave), (b) el lado oscuro tiene **tinta** (>= 1 % de píxeles con letra: un logo, una franja de color o un margen son bloques sin letras), (c) el escalón no está **entero dentro del 12 % del borde** de la imagen (orilla de un margen de escáner o de la mesa). Se examinan los 4 escalones más largos.

Hallazgos que la guiaron: los 23 disparos del GT eran (i) márgenes de escáner (gris oscuro ~43/255, ruido que parece tinta: la medida «tinta» relativa no sirve ahí, por eso (c) es geométrica), (ii) logos y franjas de color (orange/azul) cuyo escalón es ~0.5, y (iii) un caso con sombra real suave. Los **pliegues de 30-55 %** (escalón ~0.5) no ganan nada con el aplanado (defecto 0.022 contra 0.018-0.021 con cualquier receta) y son justo el escalón de los logos: se dejan fuera.

Disparos de la compuerta (sin OCR; AJUSTE = GT172 + bancos de la serie anterior, FRESCA = banco nuevo, no se ajustó nada con ella):

| Banco | compuerta v1 | compuerta v2 |
|---|---|---|
| GT 172 (limpia/leve/media/fuerte) | 23 / 172 | **0 / 172** |
| duras previas (84) | 84 | 69 (`dplieg` 0/14, `dtenue` 13/14) |
| controles previos (98) | 7 | **0** |
| FRESCA duras (72) | - | 58 (`dplieg` 0/12, `dtenue` 10/12, las otras 4 familias 12/12) |
| FRESCA controles (84) | - | 0 |

## PRUEBA fresca (se miró UNA vez): 6 páginas del GT nuevas (gt_003, 007, 011, 015, 024, 036), semillas 91000+, 228 imágenes

CER micro por condición. `m0` = defecto anterior, `m1` = modo 1 con compuerta v2, `m2` = modo 2, `crudo` = sin `pre`, `paddle` = Paddle 3.7 ONNX Runtime (sin doc_ori/UVDoc). `m1` solo se lee donde la compuerta enciende (96 imágenes); en el resto la salida es idéntica a `m0` por construcción.

| Condición | m0 | m1 | m2 | crudo | Paddle |
|---|---|---|---|---|---|
| duras (6 familias, 72 img) | 0.186 | **0.086** | 0.084 | 0.184 | 0.107 |
| suaves + controles (156 img) | 0.114 | 0.106 | 0.083 | 0.178 | 0.065 |
| **GLOBAL (228)** | 0.1369 | **0.0998** | 0.0834 | 0.1800 | 0.0781 |

Pareado (IC95 bootstrap): `m1` vs `m0` global **-0.0371 [-0.0503, -0.0258] S**; duras -0.1001 [-0.1322, -0.0711] S; suaves+controles -0.0080 [-0.0156, -0.0031] S (pliegues y controles idénticos; la mejora es de las suaves que la compuerta v2 sí enciende, 38 de 72 con sombra suave). `m1` frente a Paddle en duras: -0.0207 [-0.0484, +0.0020] ns (sin `dplieg`: -0.0278 [-0.0613, -0.0004] S, gana Legere). En suaves + controles Paddle sigue ganando (+0.0413 [+0.0233, +0.0619] S).

Por condición (m0 / m1 / Paddle): dmano 0.096 / 0.047 / 0.049; dcel 0.219 / 0.097 / 0.146; dmulti 0.202 / 0.091 / 0.075; dcruza 0.350 / 0.135 / 0.251; dtenue 0.195 / 0.091 / 0.079; dplieg 0.054 / 0.054 / 0.040.

## Bancos de vigilancia

| Banco | Resultado |
|---|---|
| GT 172 | modo 1: **idéntico** (0/172 encienden; mismas lecturas por construcción). Modo 2 (52 págs con iluminación desigual): +0.0171 [+0.0031, +0.0334] **S, pierde** -> opt-in. |
| UVDoc prueba (25) | modo 0 y modo 1: 0.06276 y 0.06276 (**idéntico**). |
| SmartDoc (30; la compuerta enciende en 8 que no son foto) | 0.0289 -> 0.0282, -0.0007 [-0.0028, 0.0000] ns. |
| 13 casos reales | la compuerta no enciende en ninguno de los 47 recortes de casos (1 imagen de evidencia sí, no es un caso): salida idéntica. |
| Blancas con sombra dura (48) | caracteres inventados en las 3 familias en blanco: 12 -> 8; en las de 3 líneas el CER mejora. No inventa más. |
| Deformación (PRUEBA fresca duras, 60) | IoU de tinta 0.118 -> 0.569; topología cambiada 0.469 -> 0.134; cortes 0.163 -> 0.016; pérdidas 0.363 -> 0.016; uniones 0.002 -> **0.140** (tinta que se engrosa y se pega; igual que en la serie anterior: 0.100). Es una división por el papel: no mueve letras. |

## H2: por qué gana Paddle (qué se midió y qué no)

1. **La lectura cruda gana a `pre` en sombras suaves.** CER (fresca): shtenue 0.077 crudo contra 0.127 `pre`; shplieg 0.037 contra 0.057; v70 0.041 contra 0.061; kiso 0.245 contra 0.325. (Donde `pre` gana por mucho: r14, xb, xc, agua.)
2. **Atribución en shmano/shcel/shplieg/shtenue (48 img, recetas leídas sin `pre`):** `aplanar_fondo`+niveles solo: shtenue **0.102** (la peor; es el daño del camino gaussiano en tinta tenue), shplieg 0.038; afilar solo: shtenue 0.058, shmano/shcel ~0.041; `corregir` sin la bandera `iluminacion_desigual`: shtenue 0.061. Es decir, el daño de shtenue viene de aplanar con gaussiano + niveles. El modo 2 (mapa morfológico en vez del gaussiano) lo arregla: shtenue 0.127 -> 0.044, shplieg 0.057 -> 0.039, xc 0.464 -> 0.190 (Paddle 0.250), global fresca 0.0834.
3. **El modo 2 no puede ser defecto:** en las 52 páginas del GT con iluminación desigual pierde +0.0171 S (escaneos reales con sombra moderada; el gaussiano ahí es mejor). Una compuerta para el modo 2 (la mancha suave de verdad frente al escaneo con degradado) queda como trabajo siguiente.
4. **No se separó det de rec** (el det de Paddle sobre nuestro rec y al revés): no hizo falta para decidir el defecto; sigue pendiente para explicar `kiso` (papel isoluminante: Paddle 0.099, Legere 0.325, crudo 0.245; el `canal_principal` del rescate ya lo resolvió en el banco de color) y `v70`, que entra por el camino de foto.
5. Sin explicar: shplieg conserva 0.057 con las banderas de iluminación y afilado apagadas (0.058): hay otro paso de `corregir` (no aislado) que lo daña; el modo 2 también lo corrige.

## Costo (H4)

Compuerta sola, mediana (con carga): 105 ms (v2 a 15 px, imagen completa) -> 48 ms (reducida + 10 px). Pipeline completo `analizar`, 12 páginas del GT x 4 iteraciones, ABAB: 1.975 s contra 2.017 s = **1.022x** (media 1.036x), pico 1.07 GB. El aplanado en sí (solo si enciende) cuesta ~0.95 s a 3500x2480 (float32 a resolución completa): optimizable (mapa a tercio de escala, mediana solo donde hace falta), no hecho.

## Decisión de integración

Regla del brief: mejora significativa en la PRUEBA fresca (sí: -0.0371 S), ningún banco pierde (GT 172 idéntico, UVDoc idéntico, SmartDoc ns, 13 casos idénticos) y costo <= 1.10x (1.022x). **Cumple**: commit aparte que enciende el modo 1 por defecto, interruptor `LEGERE_SOMBRA_DURA=0`, pruebas y `docs/CONFIGURACION.md`. Ojo con lo que NO prueba: la evidencia de la mejora es sintética (sombras generadas sobre páginas reales del GT) y los bancos reales no la ejercitan (casi nunca enciende); la compuerta se ajustó con el GT 172 (por eso «0/172» no es independiente, sí lo son UVDoc, SmartDoc y la FRESCA). Las fotos siguen fuera.

## Reproducir (desde la raíz del repo; `LEGERE_MODELOS` y `LEGERE_CORPUS_GT` fijados; lo pesado bajo `benchmark/con_tope.py --gb 8`)

```
python -I -X utf8 benchmark/restauracion/sombras2/banco_fresco.py --salida DIR --reps 2
python -I -X utf8 benchmark/restauracion/sombras2/puerta_actual.py banco.json            # disparos de la compuerta
python -I -X utf8 benchmark/restauracion/sombras2/subbancos.py banco.json PREFIJO        # imagenes donde el modo 1 / 2 cambia algo
LEGERE_SOMBRA_DURA=1 python -I -X utf8 benchmark/restauracion/sombras/leer.py --banco B --salida S.jsonl --recetas defecto --texto   # no publicado
python -I -X utf8 benchmark/restauracion/sombras/leer.py ... --recetas id                # crudo (sin pre)   # no publicado
python -I -X utf8 benchmark/restauracion/sombras2/leer2.py ... --recetas "gauss_niv;afilar;corr_sin_afilar;corr_sin_fondo"   # atribucion H2
python -I -X utf8 benchmark/restauracion/sombras2/costo_pipeline.py banco.json --n 12 --iteraciones 4
python -I -X utf8 benchmark/restauracion/sombras/resumen.py --banco B --jsonl a.jsonl b.jsonl --ref m0   # no publicado
```
Cuidado al renombrar salidas: Windows no distingue mayúsculas (`fr_m0` y `fr_M0` son el mismo archivo; así se perdieron una vez tres JSONL y hubo que repetir la corrida).

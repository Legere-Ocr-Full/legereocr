# Verificación independiente: desbloqueo JPEG de borde, compuerta 3.0 (28-oct-2026)

Alcance: 4 medidas (rec medium H2 fuera por diseño). **Veredicto: DEFECTO** (`LEGERE_JPEG=0` lo apaga), con las reservas de abajo.
Código verificado: `LEGERE_JPEG=1` sin `LEGERE_JPEG_REC2`. CER micro de todo el texto (`texto_todo`); IC95 por bootstrap pareado por imagen (5000x).

## Incidente del autor (redondeo)
`pre/jpeg.py` conserva el `+0.5` del redondeo. Reproducción: las 66 páginas del fresco del autor que pasan la compuerta, corridas con el código verificado, dan texto idéntico (0 de 66 distintos) al de sus corridas `B` (borde) y distinto del modo `X` (otro modo). El código verificado es el que dio las cifras de borde.

## 1. Fresco que nadie usó
Fuente: XFUND TRAIN (6 páginas por idioma, 5 idiomas = 30 páginas; el corpus GT propio solo tiene gt_001..043 y todas las usó el autor); semilla 123000; `benchmark/restauracion/fotometria/banco_jpeg_verif.py`. 180 imágenes, 30 por condición.
| cond | pasan | apagado | encendido | delta | IC95 |
|---|---|---|---|---|---|
| j4 | 30 | .8459 | .7979 | -.0481 | [-.0743,-.0272] |
| j8 | 16 | .4895 | .4671 | -.0225 | [-.0379,-.0092] |
| j12 | 5 | .3067 | .2924 | -.0144 | [-.0362,+.0026] |
| j16 | 3 | .2218 | .2144 | -.0073 | [-.0167,+.0000] |
| j25 | 0 | .1567 | .1567 | 0 | - |
| xe | 30 | .7143 | .6550 | -.0593 | [-.0824,-.0398] |
| TODO | 84 | .4558 | .4306 | **-.0253** | **[-.0327,-.0184]** |
Con el campo `texto` (solo renglones confiables): TODO -.0234 [-.0304,-.0169]. Ninguna condición peor. Peor página: +0.093 de CER (`fr_train_3__j12`, blocosidad 3.18): el cambio está en letra gris diminuta del pie, no en texto legible.
**JPEG real** (PIL/libjpeg 4:2:0, q10/q15/q20 y doble JPEG 30 y luego 10, 10 páginas XFUND TRAIN cada una; más 10 fotos SmartDoc recomprimidas con PIL q15): **0 de 50 pasan**, salida idéntica (blocosidad 1.00-1.03). Los escaneos de alta resolución recomprimidos no pasan 3.0 ni en el archivo (el JPEG real de calidad 10 no marca la rejilla como el sintético). Hallazgo: las fotos de celular grandes SÍ pasan 3.0 en el archivo (4.2 a 7.9), pero la ingesta las reduce (4128x3096 a 3192x2394) ANTES de la medida y la rejilla se pierde (1.00): la compuerta nunca actúa sobre ellas.

## 2. No pierde en nada (blocosidad medida DENTRO de la ingesta; apagado contra encendido)
| banco | imágenes | pasan | textos distintos |
|---|---|---|---|
| GT 172 | 172 (medida) / 43 `fuerte` (OCR) | 0 | 0 |
| XFUND (250) | 250 / 50 `es` | 0 | 0 |
| SmartDoc + UVDoc + CORD (85) | 85 | 0 | 0 (CER .0782 = .0782) |
| banco de 132 | 132 | 0 (máx 2.87) | 0 (CER .0068 = .0068) |
| 13 casos | 13 | n/a | lecturas idénticas, 10 PASA y 3 FALLA en ambos |
| real recomprimido | 50 | 0 | 0 |
Sin diferencia en ningún banco. Los que no pasan salen con el mismo array, y las 4 corridas completas lo confirman.

## 3. Costo donde no actúa (A/B intercalado, con carga, mismo proceso)
220 páginas escaneadas del corpus real (solo lectura; se informa solo el conteo): razón ON/OFF **1.006x** IC95 [0.971, 1.042]. 150 de DocLayNet: **1.020x** [0.974, 1.072]. Juntas (370): **1.012x** [0.983, 1.042]. 0 pasan la compuerta (blocosidad máx 1.36 y 1.30), 0 textos distintos, 0 errores. Costo ≈ la medida (~5 ms).

## 4. A la vista (21 paneles, en una carpeta fuera del repo)
Elegidas por la peor diferencia, las que más inventan y las que más mejoran; original | desbloqueada | página corregida con cajas.
- Coordenadas: cajas en su lugar en todos los paneles vistos (fr_train_3__j12, it_train_5__xe, es_train_5__j4, it_train_1__xe).
- Peor página (fr_train_3__j12, +0.093): mismos renglones legibles; cambian el pie y las casillas diminutas; sin texto inventado en lo legible.
- es_train_5__j4: la página queda casi en blanco con ruido; ambos leen casi nada; renglones inventados 46 a 2, pero el detector sigue marcando decenas de cajas de ruido (no mejora ni empeora de forma significativa).
- it_train_1__xe: renglones inventados 38 a 47 por letra pequeña mal leída antes y después.
- Letra pequeña borrada: no se vio; el filtro de borde no toca el interior del bloque.
**Renglones inventados** (CER >= 0.5 contra la verdad, `inventados_jpeg.py`, antes a después): j4 1551 a 632; j8 486 a 445; j12 348 a 333; j16 291 a 273; j25 209 a 209; xe 557 a 529. Suben en 3 páginas xe (+9, +12, +8), pero el total baja en todas las condiciones.
Renglones de la verdad leídos (CER < 0.2): ganados 222, perdidos 40 (j4 22/5, j8 61/25, j12 10/2, j16 17/2, xe 112/6). De esos, **7** pasan de correctos a CER >= 0.5 (j4 2, j8 4, j12 1).

## Veredicto y reservas
Compuerta: fresco mejor con IC95 (-.0253), ninguna condición peor, ningún banco peor, costo 1.012x, inventados netos a la baja. **DEFECTO.**
Reservas: (a) estrictamente hay 7 renglones que pasan de correctos a mal en 180 páginas (contra 222 ganados); (b) en el fresco del autor j4 (1.167) sigue muy por encima de Paddle (.904) y xe queda cerca (.409 contra .395); aquí no se midió Paddle; (c) en producción actúa casi nunca: 0 de 370 páginas reales y 0 de 5 bancos vigilados; solo páginas con blocosidad > 3.0 (JPEG sintético muy duro); (d) las fotos grandes de celular quedan fuera por la reducción de la ingesta.

## Reproducir
`LEGERE_DESCARGAS=<descargas> python -I -X utf8 benchmark/restauracion/fotometria/banco_jpeg_verif.py --salida <dir>`; `medir_jpeg.py --banco <dir>/fresco.json --salida off.jsonl` y con `--env LEGERE_JPEG=1`; `puntuar_cond.py --banco ... --off ... --on ...`; `inventados_jpeg.py`; `paneles_jpeg_verif.py`; `verif_costo_jpeg.py --codigo <raiz> --raiz <paginas> --salida x.jsonl --n 220` y `ic_costo.py`.

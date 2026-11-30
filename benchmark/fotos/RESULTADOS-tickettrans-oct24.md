# PDF transcrito de tickets en foto: fondo, tamaños, superíndices, espacios (oct-24)

**Resultado: H1, H2 y H3 medidas; H4 (espacios), solo diagnosticada. Sin medir: CORD prueba,
SmartDoc, UVDoc, controles GT 172 / XFUND / banco_salidas Word, ni el Word con el casco nuevo.**

## Veredicto por pieza
| Pieza | Qué hace | Estado |
|---|---|---|
| H1 fondo fuera del papel (`LEGERE_PAPEL_FUERA=1`, con `LEGERE_PAPEL_CROMA=1`) | casco del papel (color y luz tomados de las cajas del OCR, apertura contra brillos); lo de fuera se blanquea y se descartan figuras y renglones de fuera | **OPT-IN**: quita la mesa pero se vieron regresiones (abajo) |
| H2 tope por interlineado ignora al vecino de la MISMA fila (`LEGERE_TOPE_MISMA_FILA=0` lo apaga) | un trozo suelto («;» por «1») ya no colapsa el renglón a 5 pt | defecto |
| H3 trozos sueltos alineados al vecino (`LEGERE_SUELTOS_ALINEAR=0` lo apaga) | el «1» de cantidad toma tamaño y línea base del renglón: no es superíndice | defecto |
| H4 espacios | diagnosticada, no implementada | pendiente |

## Resultados (WildReceipt, antes = las cuatro variables en 0; despues = H2+H3 por defecto y H1 encendida)
Delta pareado, IC95 bootstrap 2000 semilla 42. CER: delta 0 en todas las imágenes.

| AJUSTE (200, pares) | antes | despues | delta IC95 | mejor/peor/igual |
|---|---|---|---|---|
| area_img (fracción en imagen) | 0.0574 | 0.0383 | -0.0191 [-0.0369,-0.0034] sig | 20/35/145 |
| palabras < 0.6x mediana | 3.08 | 0.505 | -2.575 [-3.19,-2.02] sig | 81/0/119 |
| superíndices en dígitos | 0.135 | 0.020 | -0.115 [-0.175,-0.060] sig | 19/1/180 |
| renglones inventados | 0.99 | 0.995 | +0.005 n.s. | |
| segundos/pág (intercalado, con carga) | 2.92 | 3.00 | +0.08 n.s. | |

| PRUEBA (200, impares, una mirada) | antes | despues | delta IC95 | mejor/peor/igual |
|---|---|---|---|---|
| area_img | 0.0526 | 0.0471 | -0.0056 n.s. | |
| palabras < 0.6x mediana | 3.525 | 0.92 | -2.605 [-3.415,-1.82] sig | 86/2/112 |
| superíndices | 0.145 | 0.035 | -0.110 [-0.205,-0.040] sig | 15/3/182 |
| inventados | 0.805 | 0.820 | +0.015 [0.000,+0.04] n.s. | 0/2/198 |
| segundos/pág | 2.32 | 2.39 | +0.06 n.s. | |

Los dos bancos se corrieron con las tres piezas juntas; no se separó el efecto de H1 frente a H2+H3. Reproducir:
`medir_tickettrans.py` (banco `wr_ajuste` / `wr_prueba`) y `puntuar_tickettrans.py` sobre el JSONL.

## Paneles (original | antes | despues, render pypdfium2, mirados)
- wr_1258 (mejor): la mesa y los fragmentos desaparecen; queda un borde oscuro fino en el borde derecho del papel.
- wr_1580: el logo de cabecera queda entero como imagen (antes, fragmentos «nn tes», «9»); tamaños mejores; pero hay
  solape en una línea tecleada («BUNETTE1DES»).
- wr_0386 (PEOR, recibo sintético sobre gris): fondo gris e imagen se pierden, el texto se teclea con solapes
  («Address/Date»), una fila basura «eeesess…» donde estaba el código de barras y líneas de barras dibujadas.
- wr_0177 (PEOR, foto con borde negro): aparecen triángulos negros fuera del papel, una franja marrón a la izquierda y
  una marca rosa; el vacío del desabombado no se blanquea.
- wr_1328, wr_1389, wr_1655: paneles generados, NO mirados.
- Además: con la cabecera ya no embebida como imagen se ve texto tecleado con errores de OCR y algo de negrita falsa.
- 35 de 200 imágenes aumentan el área de imagen: sin explicar.

Por estos dos paneles H1 queda **opt-in**: lo inventado pesa más que lo perdido. Antes de volverla defecto: blanquear
el vacío del desabombado en bordes negros y no teclear sobre barras de código.

## H4 espacios (diagnóstico)
`motores/espacios.py` usa umbral 1.5 (hueco de tinta / paso). Huecos de espacios reales perdidos: 0.8 a 1.22
(«1LSprite» 1.01 y 0.83, «SUB|Mc» 1.0, «Take-Out|Total» 1.22). Huecos dentro de palabra <= 0.42. Espacios que sí emitió
el CTC: 0.71 a 0.92; el falso «McDona ld's» salió del CTC con 0.37. Candidatos: `LEGERE_ESPACIOS=0.7` global o una
puerta de monoespaciada. La verdad de WildReceipt casi no tiene espacios (10 de 19267): medir en CORD, SmartDoc y UVDoc
con `medir_espacios_umbral.py` (escrito, no corrido).

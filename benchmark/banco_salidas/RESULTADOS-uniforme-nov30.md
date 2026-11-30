# Tipografía regular en el PDF transcrito y el traducido (30-nov)

Cambio: las palabras de un renglón se componen con espacio natural y un solo Tz por tramo, acotado a una banda
alrededor del Tz mediano de la página. Además, anclas de columna, negrita por grupo y reparto parejo del ancho
sobrante entre los espacios. Se apaga con `LEGERE_PDF_UNIFORME=0`.

## Banco de salidas (74 páginas, fila legere)

| métrica | antes | después |
|---|---|---|
| `f1_palabras` | 0.8699 | 0.8693 |
| `tinta_iou` | 0.4833 | 0.4667 |
| `pos_med_pt` | 2.578 | 2.833 |
| `var_tam_renglon` | 0.0028 | 0.0029 |

## Regularidad (factura foto / acta degradada / acta traducida)

| métrica | antes | después |
|---|---|---|
| Dispersión del Tz | 0.114 / 0.047 / 0.010 | 0.034 / 0.026 / 0.003 |
| Borde izquierdo de columna (desviación, pt) | 1.12 / 0.73 / 1.09 | 0.80 / 0.34 / 0.38 |
| Hueco entre palabras (CV) | 0.258 / 0.281 / 0.002 | 0.010 / 0.003 / 0.002 |

## Decisión

La compuerta de `tinta_iou` (-0.005 como máximo) NO se cumple: cae 0.017. Se adopta igual, como intercambio
deliberado:

- La caída sale de separar las palabras de su caja de OCR. Esa caja tiembla en fotos y escaneos: el corrimiento
  mediano sube 0.26 pt, menos de una décima de milímetro, y no se ve.
- La regularidad sí se ve: espacios, cuerpos, bordes de columna y negritas parejos.
- La ablación (32 páginas) mostró que endurecer la re-ancla recupera 0.003 a 0.005 de `tinta_iou`, pero lleva el
  CV de huecos de la factura de 0.010 a 0.17-0.29. Por eso se descartó.

Quien necesite la posición exacta de cada palabra en su caja tiene `LEGERE_PDF_UNIFORME=0`.

# Unión entre páginas: Legere contra la regla de Paddle

Precisión (P) y recall (R) por salto de página. TP/FP/FN entre paréntesis; `n/a` = no hay positivos (R) o no hubo predicciones (P).

## Tablas - limpio

| Caso | Legere P | Legere R | Paddle P | Paddle R |
|---|---|---|---|---|
| `tabla_partida_con_cabecera` | 1.00 (6/0) | 1.00 (6/0) | 1.00 (6/0) | 1.00 (6/0) |
| `tabla_partida_sin_cabecera_numerada` | 1.00 (5/0) | 1.00 (5/0) | 1.00 (5/0) | 1.00 (5/0) |
| `tabla_partida_sin_cabecera_valores` | 1.00 (3/0) | 1.00 (3/0) | 1.00 (3/0) | 1.00 (3/0) |
| `tabla_partida_sin_cabecera_texto` | 1.00 (2/0) | 1.00 (2/0) | 1.00 (2/0) | 1.00 (2/0) |
| `distintas_con_titulo` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `distintas_sin_titulo_numeracion_reinicia` | n/a (0/0) | n/a (0/0) | 0.00 (0/3) | n/a (0/0) |
| `distintas_con_total` | n/a (0/0) | n/a (0/0) | 0.00 (0/3) | n/a (0/0) |
| `tabla_seguida_de_texto` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `tabla_y_texto_corrido` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `parrafo_partido` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `parrafo_acaba_en_fin_de_pagina` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `parrafo_corte_exacto` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `adv_distintas_sin_cabecera_tipos` | n/a (0/0) | n/a (0/0) | 0.00 (0/3) | n/a (0/0) |
| `adv_distintas_sin_cabecera_anchos` | n/a (0/0) | n/a (0/0) | 0.00 (0/3) | n/a (0/0) |
| `adv_distintas_cabecera_distinta` | n/a (0/0) | n/a (0/0) | 0.00 (0/3) | n/a (0/0) |
| `adv_parrafo_pie_sin_punto` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `adv_parrafo_ancho_fijo` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| **Total** | **1.00** (16/0) | **1.00** (16/0) | **0.52** (16/15) | **1.00** (16/0) |

## Párrafos - limpio

| Caso | Legere P | Legere R | Paddle P | Paddle R |
|---|---|---|---|---|
| `tabla_partida_con_cabecera` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `tabla_partida_sin_cabecera_numerada` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `tabla_partida_sin_cabecera_valores` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `tabla_partida_sin_cabecera_texto` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `distintas_con_titulo` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `distintas_sin_titulo_numeracion_reinicia` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `distintas_con_total` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `tabla_seguida_de_texto` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `tabla_y_texto_corrido` | 1.00 (2/0) | 1.00 (2/0) | 1.00 (1/0) | 0.50 (1/1) |
| `parrafo_partido` | 1.00 (7/0) | 0.88 (7/1) | 1.00 (8/0) | 1.00 (8/0) |
| `parrafo_acaba_en_fin_de_pagina` | 1.00 (2/0) | 1.00 (2/0) | 0.50 (2/2) | 1.00 (2/0) |
| `parrafo_corte_exacto` | 1.00 (4/0) | 1.00 (4/0) | 1.00 (4/0) | 1.00 (4/0) |
| `adv_distintas_sin_cabecera_tipos` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `adv_distintas_sin_cabecera_anchos` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `adv_distintas_cabecera_distinta` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `adv_parrafo_pie_sin_punto` | n/a (0/0) | n/a (0/0) | 0.00 (0/3) | n/a (0/0) |
| `adv_parrafo_ancho_fijo` | 1.00 (3/0) | 1.00 (3/0) | 1.00 (3/0) | 1.00 (3/0) |
| **Total** | **1.00** (18/0) | **0.95** (18/1) | **0.78** (18/5) | **0.95** (18/1) |

## Tablas - deg

| Caso | Legere P | Legere R | Paddle P | Paddle R |
|---|---|---|---|---|
| `tabla_partida_con_cabecera` | 1.00 (6/0) | 1.00 (6/0) | 1.00 (6/0) | 1.00 (6/0) |
| `tabla_partida_sin_cabecera_numerada` | 1.00 (5/0) | 1.00 (5/0) | 1.00 (5/0) | 1.00 (5/0) |
| `tabla_partida_sin_cabecera_valores` | 1.00 (3/0) | 1.00 (3/0) | 1.00 (3/0) | 1.00 (3/0) |
| `tabla_partida_sin_cabecera_texto` | 1.00 (2/0) | 1.00 (2/0) | 1.00 (2/0) | 1.00 (2/0) |
| `distintas_con_titulo` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `distintas_sin_titulo_numeracion_reinicia` | n/a (0/0) | n/a (0/0) | 0.00 (0/3) | n/a (0/0) |
| `distintas_con_total` | n/a (0/0) | n/a (0/0) | 0.00 (0/3) | n/a (0/0) |
| `tabla_seguida_de_texto` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `tabla_y_texto_corrido` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `parrafo_partido` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `parrafo_acaba_en_fin_de_pagina` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `parrafo_corte_exacto` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `adv_distintas_sin_cabecera_tipos` | n/a (0/0) | n/a (0/0) | 0.00 (0/3) | n/a (0/0) |
| `adv_distintas_sin_cabecera_anchos` | n/a (0/0) | n/a (0/0) | 0.00 (0/3) | n/a (0/0) |
| `adv_distintas_cabecera_distinta` | n/a (0/0) | n/a (0/0) | 0.00 (0/3) | n/a (0/0) |
| `adv_parrafo_pie_sin_punto` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `adv_parrafo_ancho_fijo` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| **Total** | **1.00** (16/0) | **1.00** (16/0) | **0.52** (16/15) | **1.00** (16/0) |

## Párrafos - deg

| Caso | Legere P | Legere R | Paddle P | Paddle R |
|---|---|---|---|---|
| `tabla_partida_con_cabecera` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `tabla_partida_sin_cabecera_numerada` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `tabla_partida_sin_cabecera_valores` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `tabla_partida_sin_cabecera_texto` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `distintas_con_titulo` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `distintas_sin_titulo_numeracion_reinicia` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `distintas_con_total` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `tabla_seguida_de_texto` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `tabla_y_texto_corrido` | 1.00 (2/0) | 1.00 (2/0) | 1.00 (2/0) | 1.00 (2/0) |
| `parrafo_partido` | 1.00 (7/0) | 0.88 (7/1) | 1.00 (8/0) | 1.00 (8/0) |
| `parrafo_acaba_en_fin_de_pagina` | 1.00 (2/0) | 1.00 (2/0) | 0.50 (2/2) | 1.00 (2/0) |
| `parrafo_corte_exacto` | 1.00 (4/0) | 1.00 (4/0) | 1.00 (4/0) | 1.00 (4/0) |
| `adv_distintas_sin_cabecera_tipos` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `adv_distintas_sin_cabecera_anchos` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `adv_distintas_cabecera_distinta` | n/a (0/0) | n/a (0/0) | n/a (0/0) | n/a (0/0) |
| `adv_parrafo_pie_sin_punto` | n/a (0/0) | n/a (0/0) | 0.00 (0/3) | n/a (0/0) |
| `adv_parrafo_ancho_fijo` | 1.00 (3/0) | 1.00 (3/0) | 1.00 (3/0) | 1.00 (3/0) |
| **Total** | **1.00** (18/0) | **0.95** (18/1) | **0.79** (19/5) | **1.00** (19/0) |

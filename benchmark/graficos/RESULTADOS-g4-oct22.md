# Modo híbrido de gráficos: lector clásico + PP-Chart2Table propio (22-oct-2026, opt-in)

**Hueco declarado.** Paddle pareado se midió SOLO en ChartQA val (36 gráficos). El
resto de Paddle no cupo: la máquina, cargada, daba 350-375 s por gráfico (ver «Incidente»). Suite rápida: 3263 passed, 34 skipped.

## Qué es
`Legere(graficos="hibrido")` / `LEGERE_GRAFICOS=hibrido` / `leer_grafico(img, modelo=True)`. F2 se queda si el gráfico está en su
alcance y pasa la puerta `(min_ok 1, min_conf 0.0, max_dudosos 0.5)`; si no (líneas, fuera de alcance, vacío), va el modelo
(PP-Chart2Table, Apache-2.0, 0.58 B, ONNX propio: vision + decoder 4 bits). Lo del modelo lleva `origen="modelo"` y confianza por celda.
Topes: 500 fichas, 120 s (`LEGERE_GRAFICOS_SEGUNDOS`), imagen reducida si pasa de 4096 px, corte por bucle. Modelo instalado con
`python -m legereocr.graficos.c2t_modelo` (sha256 fijado; extra `graficos-modelo` = torch/transformers solo al instalar, ~12 GB de RAM).
Leer no añade dependencias. RAM al leer: pico ~4.3 GB.

## Tabla Legere / Paddle / techo (RMS-F1)
| Banco | n | F2 | Modelo solo | Híbrido | Paddle nativo | Techo |
|---|---|---|---|---|---|---|
| ChartQA val (referencia; probable dato de entrenamiento) | 36 | 0.714 | 0.937 | 0.861 | **0.953** (pareado) | 0.948 (Legere) / 0.959 (con Paddle) |
| PlotQA barras `barras_h` | 86 | 0.856 | 0.832 | 0.856 (no llama al modelo) | sin medir | 0.918 |
| Sintético alcance F2 (AJUSTE+PRUEBA) | 233 | 0.826 | 0.679 | 0.894 | sin medir aquí | 0.915 |
| Sintético PRUEBA (impares) | 111 | 0.842 | - | 0.891 | sin medir aquí | - |
| Sintético líneas | 67 | 0.000 | 0.684 | 0.684 | sin medir aquí | - |
| PlotQA líneas | 100 | - | posicional 0.939; ESTRICTA 0.734 [0.66, 0.805] | idem | sin medir | - |

Pareado ChartQA: híbrido - Paddle = -0.092 [-0.157, -0.036]; modelo solo - Paddle = -0.016 [-0.056, +0.008] (empate).
Híbrido - F2: sintético PRUEBA +0.049 [0.017, 0.086]; todo el alcance +0.068 [0.041, 0.099]; ChartQA +0.147 [0.036, 0.278].
Nota: el cuarto de PRUEBA se midió antes de corregir el parser (cifras del alcance completo, ya corregido, 0.894).
Paddle citado de otra corrida (F0/F2): ChartQA 0.976, ~83 s por gráfico; sintético, F0 lo midió sobre 60 (RMS-F1 por tipo, líneas 0.62).
Inventado: modelo 13.5 % sintético y 15.3 % PlotQA barras; híbrido 2.8 %; Paddle ChartQA 2.4 %.

## Tiempo y RAM (con la máquina cargada)
| | p50 | p95 |
|---|---|---|
| F2 | 0.24 s | ~0.7 s |
| Modelo propio (ChartQA) | 27 s | 63 s |
| Modelo propio (sintético/PlotQA) | 9-12 s | 22-29 s |
| Híbrido sintético | media 1.8 s | 13 s |
| Híbrido ChartQA | 0.3 s | 27.5 s |
| Paddle nativo (ChartQA, esta corrida) | 50.9 s | 116 s |

El modelo propio es ~2x más rápido que Paddle con calidad empatada en ChartQA. Llama al modelo ~11 % (sintético) a 17 % (ChartQA).

## Afinado (solo AJUSTE)
La rejilla de puertas queda plana; gana el defecto. Umbral de confianza por celda: 0.0 es el mejor (subirlo baja RMS-F1 0.689 -> 0.617 a 0.5),
la probabilidad de ficha no discrimina celdas malas; queda solo informativa. «F2 solo si impreso o conf alta» no mejora. El techo (~0.915) no
se recoge: saber cuándo gana el modelo exige correrlo.

## Líneas: posicional vs ESTRICTA (PlotQA, n=100)
Posicional (ignora nombres de serie): 0.939, ok90 88 %. Estricta (fila = índice, serie por nombre, celdas al 5 %): RMS-F1 0.734,
ok90 61 %, celdas al 5 % 68.5 %, forma exacta 99 %. La cifra honesta es la estricta.

## Entrada hostil
`tests/test_graficos_modelo.py` (39 rápidas + 4 lentas): tope de fichas, de tiempo (RunOptions.terminate), bucle, ruido, imagen enorme,
blanca, verificación sha, ids del prompt contra el tokenizador HF.

## Decisión: sigue OPT-IN
No cumple la compuerta del defecto: en el alcance de F2 +0.068/+0.049 (< +0.10), PlotQA barras +0.000, p95 > 10 s, y pierde contra
Paddle en ChartQA (-0.092). Aporta capacidad nueva (líneas) y +0.147 en ChartQA frente a F2.

## Incidente (para no repetirlo)
Una primera corrida de Paddle usó la carpeta `PP-Chart2Table` (bf16, sale basura, ver F0) en vez de `PP-Chart2Table_safetensors`;
44 gráficos de PlotQA barras quedaron ilegibles y se descartaron (RMS-F1 0.0 sería falso). Paddle de PlotQA y sintético NO está medido.

## Reproducir
```
python -m legereocr.graficos.c2t_modelo                               # instalar (extra graficos-modelo)
python benchmark/graficos/g4_correr.py ...                            # modelo sobre un banco
python benchmark/graficos/paddle_chart2table.py --modelo <PP-Chart2Table_safetensors> --banco B --ids I --salida S   # bajo con_tope --gb 8
python benchmark/graficos/g4_medir.py tabla|afinar|todo --conjunto val|plotqa_b|plotqa_l|s50001
```

# Lector clásico de gráficos (21-oct-2026)

**Límites: líneas (fuera de alcance, tope 0.8 del banco sintético) y barras horizontales reales (0.58-0.64) y sin valores impresos (0.24-0.33).**

Código: `legereocr/graficos/` (opt-in `graficos=True` / `LEGERE_GRAFICOS`; `import legereocr` no lo carga).

## Compuerta: RMS-F1 >= 0.80 e inventado <= 2 %, alcance F2 (barras, barras_h, agrupadas, apiladas, sectores), tipo y ejes LEÍDOS
| Banco | n | RMS-F1 (IC95) | inventado |
|---|---|---|---|
| Sintético semilla 0 (ajuste) | 249 | 0.818 (0.778-0.855) | 1.5 % |
| Reserva semillas 2 + 3 (nuevas) | 406 | 0.803 (0.769-0.833) | 1.2 % |
| ChartQA test real (ajuste) | 398 | 0.789 (0.755-0.822) | 3.5 % |
| ChartQA val real (reserva) | 370 | 0.776 (0.740-0.810) | 2.8 % |

Sintético: compuerta CUMPLIDA. Real: NO cumplida (0.78 < 0.80; inventado 2.8-3.5 % > 2 %), sobre todo por barras horizontales y gráficos sin valores impresos.
Techo (oráculo, tipo/ejes dados): 0.977 (s2), 0.971 (s3); diferencia pareada f2 - oráculo -0.16 a -0.19.
Tiempo: mediana 0.23-0.33 s por gráfico (p95 0.5-0.7 s), solo CPU; Paddle 83 s de media.

## Real por tipo (val, n=370 / test n=398)
barras_v 0.883 / 0.868; barras_h 0.583 / 0.644; sectores 0.821 / 0.817. Con valores impresos 0.869 / 0.876; sin ellos 0.326 / 0.237. Sin salida (rechazados, no inventados): 31 / 28.

## Pareado con PP-Chart2Table (val, 60 gráficos)
Paddle 0.976 (0.959-0.990), inventado 0.5 %; Legere F2 - Paddle = -0.243 [-0.332, -0.148]. Paddle gana por mucho en calidad pero a ~83 s por gráfico (150x). Aviso: ChartQA es probablemente dato de entrenamiento de Paddle; la cifra está inflada y no es un techo limpio.

## Qué movió cada cosa (semilla 0 salvo indicación)
- OCR sobre recorte sin motas + enderezado + ampliado: 0.785 -> 0.809 (ruido 0.25 -> mejor); quitar motas por componentes de 1-2 px (la mediana global borraba el texto).
- Estilo de números con indicio débil de miles ("7.000"): inventado 5.0 -> 2.9 %.
- Píxel asignado al color de paleta MÁS cercano: inventado 2.9 -> 1.8 %.
- Real, de 0.428 a 0.789: barras apoyadas en la base común (iconos fuera), alineación ponderada por superficie, disco que gana a muestras de leyenda, texto impreso dentro de una barra no la rompe, rótulos "Nombre 41,2 %" asignados por valor, categorías de varias líneas, "10 000" no se parte.
- Falló: mediana 3x3 también en el lector (0.785, peor) -> reemplazada por quitar_motas.

## Reproducción
```
python -I benchmark/graficos/real_chartqa.py preparar --raiz CARPETA_split   # ChartQA test/val (HTTPS, Defender, descargas)
python benchmark/con_tope.py --gb 8 -- python -I benchmark/graficos/real_chartqa.py ocr --raiz CARPETA_split --ocr cache/ocr_x.json
python -I benchmark/graficos/real_chartqa.py medir --raiz CARPETA_split --ocr cache/ocr_x.json [--paddle cache/paddle.json]
python benchmark/con_tope.py --gb 8 -- python benchmark/graficos/ocr_banco_f2.py --banco benchmark/graficos/banco_s2 --salida cache/ocr_f2_s2.json
python benchmark/graficos/medir_f2.py --banco benchmark/graficos/banco_s2 --ocr cache/ocr_f2_s2.json
```

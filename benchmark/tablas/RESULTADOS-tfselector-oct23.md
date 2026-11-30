# TableFormer solo donde gana (tf-selector), 23-oct-2026

Medidas H1, H2 y H4 (H1 decide el uso, H2 decide si se corre); H3 (TableFormer como tercer votante del
consenso) NO probada. Veredicto: modo opt-in `LEGERE_TABLAS_ESTRUCTURA=tf_auto`, NO por defecto (el costo por página
digital supera 1.10x).

## Qué se construyó

`legereocr/tablas/seleccion.py` (regla de ajuste a las palabras OCR) y `_extraer_tf_auto` en `legereocr/tablas/__init__.py`.
Política final (`W0.06_u0.8` en `politicas_tfsel.py`, idéntica al código):

- Tabla digital (fondo >= 254): corre el defecto (barato). Corre TableFormer solo si hay <= 1 regla horizontal interna o
  si el ajuste del defecto es < 0.7. Entre las dos, gana la de mejor ajuste. Tablas de más de 120 filas: defecto.
- Escaneo/foto: corre TableFormer primero (cuesta menos que SLANeXt). Se acepta si su ajuste es >= 0.8 y deja fuera de
  toda celda <= 6 % de palabras; si no, corre el defecto y se compara.
- Veto de contenido perdido: TableFormer no gana si deja más palabras sin celda que el defecto + 0.06.
- Ajuste = huecos + partidas65 + filas_menos + filas_vacias (pesos 1). Variables: `LEGERE_TABLAS_TF_REGLAS`,
  `_ESCANEO` (defecto/tf/ajuste/perezoso), `_MARGEN`.

## Números (TEDS, bootstrap pareado IC95, 2000 remuestreos, semilla 42)

Bancos: fintabnet, pubtabnet, pubtabnet_escaneo, tabrecset.

| Conjunto | n | defecto | TF siempre | política | vs defecto | vs TF siempre |
|---|---|---|---|---|---|---|
| ajuste + fresca1 (desarrollo) | 864 | 0.752 | 0.790 | 0.790 | +0.037 [+0.029, +0.046]* | -0.000 [-0.008, +0.008] |
| fresca2 (prueba, índices 600+) | 480 | 0.740 | 0.775 | 0.778 | +0.038 [+0.027, +0.051]* | +0.004 [-0.007, +0.015] |

Estructura (TEDS-struct) fresca2: +0.021 [+0.009, +0.033]* vs defecto. Por banco en fresca2: fintabnet +0.117*,
pubtabnet -0.001, escaneo +0.017, tabrecset +0.021 (ns): ningún banco pierde significativamente. TF siempre sí pierde
en pubtabnet (-0.013* [-0.029, -0.000]), lo que reproduce la pérdida de la verificación anterior. Oráculo fresca2: 0.810.

Honestidad de la prueba: fresca1 (480-599) fue mirada, así que cuenta como desarrollo; fresca2 (600-719) es la prueba de
una sola mirada. El veto se añadió DESPUÉS de ver los paneles de fresca2 (post hoc). Sin veto: +0.047* [+0.034, +0.060]
vs defecto y +0.012* vs TF siempre, pero con 5 tablas de tabrecset que dejan más del 10 % de palabras sin celda.
Con veto, la ganancia sobre TF siempre deja de ser significativa: el valor está en no perder, no en ganar más.

## Ideas probadas

- H1, pesos aprendidos de rasgos (leave-one-bank-out): 0.779, peor que TF siempre (0.788). Refutada; la regla de ajuste
  con pesos 1 generaliza.
- `bandas` (filas contra bandas de texto) apunta al lado contrario en PubTabNet (celdas con texto en varias líneas):
  excluida.
- H2, compuerta de reglas horizontales: separa pubtabnet (3 reglas) de fintabnet (0-1), pero la ganancia de TF en
  fintabnet no depende del número de reglas. Sola no basta; sirve combinada con el ajuste del defecto.
- Si el ajuste del defecto es >= 0.9, TF gana ~0: se evita correrlo.
- Veto de huecos: elimina las pérdidas de contenido más graves.

## Costo (con carga, intercalado A/B alterno)

Costo de página = t_ocr + estructura y consenso de lo que cada política corre. Máquina compartida: indicativo.

| | página | tabla | digital | escaneo/foto |
|---|---|---|---|---|
| desarrollo | 1.09x | 1.26x | 1.28x | 0.95x |
| fresca2 | 1.13x | 1.37x | 1.30x | 1.01x |
| TF siempre (fresca2) | 1.03x | | 1.33x | 0.81x |

Supera 1.10x en digital: por eso opt-in. La variante `escaneo=defecto` mantiene +0.033* y no mide mejor en costo.

## No pérdida

- Integración: extremo a extremo `tf_auto` vs la política fuera de línea en 100 tablas de fresca2: 98 idénticas.
- 32 casos de riesgo de la verificación: `tf_auto` igual al defecto salvo 2 (`enorme_400_borde` 0.00 a 0.05;
  `enorme_200_borde` 0.58 vs 0.59). `combinada_5_sin` queda en 0.82 (TF solo daba 0.52). La guarda `MAX_FILAS=120` se
  añadió después y tiene prueba sintética; no se repitieron los 32 casos con ella.
- `benchmark/tablas/medir.py` (celda-F1 sintética): `tf_auto` no baja (con_borde_simple 1.0 y sin_borde_simple 0.9891
  idénticos; fusionadas 0.9908 a 1.0).
- Pliegos reales (65 PDF, 6 páginas c/u, solo conteos): defecto 199 tablas, 55 dudosas, 18 con discrepancia;
  TF siempre 61 y 21; `tf_auto` 201 tablas, 56 dudosas, 18 discrepancia (cambian 16 tablas; dudosa nueva 2, dudosa
  resuelta 1). No sube la discrepancia. Tiempos reales no comparables (no intercalados, arranque en frío).

## Revisión a la vista (paneles de fresca2, política final; coordenadas validadas: palabras sobre tinta 0.78-1.00)

TF solo reasigna el texto del OCR: no hay texto inventado en ningún panel.

- peor_1 (tabrecset, 2 columnas de texto): TF 12 filas vs 2 reales, estructura inventada; defecto 2x1 (0.968 a 0.158).
- peor_2 (tabrecset, franja horaria): TF 2x5 vs 1 real, celdas solapadas (0.986 a 0.333).
- peor_3 (tabrecset, cuestionario en foto): TF 6x3 vs 6x6, columnas perdidas (0.679 a 0.227).
- mejor_1 (tabrecset): defecto 2x1, TF 10x2 correcto (0.149 a 1.0).
- mejor_2 (fintabnet): defecto 30x4 con cajas solapadas, TF 18x4 limpio (0.303 a 0.942).
- mejor_3 (fintabnet): defecto 10x14, TF 10x9 limpio, caja del encabezado algo corrida (0.344 a 0.970).
- pierde_filas_1 (pubtabnet_escaneo): TF 11 filas vs 12; el atajo aceptó TF con ajuste 0.92 aunque el defecto tenía 1.00
  (0.961 a 0.645); texto conservado.
- pierde_filas_2 (pubtabnet): denso, 7 vs 8 filas, ambos desordenados (0.929 a 0.698).
- pierde_filas_3 (pubtabnet): 8 vs 11 filas, subfilas fusionadas, texto presente (0.893 a 0.677).

Líneas inventadas: 0. Desalineaciones de coordenadas: 0. Las peores son estructura inventada en fotos de tabrecset
(el ajuste de TF 0.69 superó al del defecto 0.48 aunque ambos eran malos).

## Reproducir

```
python -I benchmark/tablas/externos/preparar.py --n 720
python -I benchmark/tablas/tableformer/par_tf.py --muestras <carpeta> --desde 600 --hasta 720 --salida fresca2.jsonl
python -I benchmark/tablas/tableformer/politicas_tfsel.py fresca2.jsonl --ic-banco --politica defecto tf_siempre W0.06_u0.8
python -I benchmark/tablas/tableformer/paneles_tfsel.py fresca2.jsonl --muestras <carpeta> --salida <paneles> --politica W0.06_u0.8
```
Las corridas pesadas, bajo `benchmark/con_tope.py --gb 8` y con `LEGERE_MODELOS` apuntando a los modelos del repo
principal (`tableformer_fast.json` con sha256 verificado).

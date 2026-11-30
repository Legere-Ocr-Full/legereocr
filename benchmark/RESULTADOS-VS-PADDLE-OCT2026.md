# LegereOCR HEAD vs PaddleOCR — comparativo directo (oct 2026)

> **Superado** por [`docs/COMPARATIVA-PADDLEOCR.md`](../docs/COMPARATIVA-PADDLEOCR.md) (comparativa
> definitiva en igualdad de condiciones: calidad, XFUND, 13 casos, tiempos y RAM limpios). Este archivo
> se conserva como registro de la primera corrida.

Sin datos reales: solo cifras e ids anónimos. Método idéntico al de junio (`RESULTADOS-FASE0.md` §2/§10,
`RESULTADOS-v0.2.md` §2): GT fase 0 (43 bases x 4 variantes = 172 imágenes), `metricas.py` (CER micro, divisor =
largo del GT), bootstrap pareado por documento 1000x semilla 42. Delta = CER(Legere) - CER(Paddle); negativo = gana
Legere.

> **Asterisco heredado (§9.1 de junio):** el GT se filtró usando Legere como juez. Eso puede favorecer a Legere en
> CER absoluto; no se ha corregido aquí. Los deltas deben leerse con esa reserva.

## Qué se corrió

- **Legere**: código de desarrollo del 17-oct-2026, motor auto, defaults del producto (nivel 2 activo), `LEGERE_ARENA=0`.
  Perfiles `maximo` (default del equipo de medición, det_server) y `equilibrado`. Runner: `benchmark/fase0/correr_legere.py
  --perfil P --configs legere-nivel2` (opción `--perfil` nueva).
- **Paddle (reutilizado de junio, paddle 3.6.0)**: `espejo` (réplica de la configuración de referencia: mobile det + rec latin, sin
  orientación, cap 2200 px) y `mejor` (mobile + orientación doc/línea, resolución completa). Los 172 resultados.
- **Paddle v6 (nuevo, PaddleOCR 3.7.0 + paddlepaddle 3.3.1, venv `<venv-paddle-std>`)**: pipeline por DEFECTO
  (PP-OCRv6 medium det + rec, orientación de documento y de línea ON por defecto) con **unwarping (UVDoc) apagado** y
  oneDNN apagado. Con los defaults completos (UVDoc ON) una página tarda ~100 s en CPU (medido en 1 imagen: 103 s),
  172 imágenes serían ~5 h, así que se apagó UVDoc (el corpus es plano) y se corrió **un subconjunto sistemático de 36
  imágenes** (una de cada 5, más una extra; 43 bases, todas las variantes y ambas fuentes representadas). Por eso las
  comparaciones con v6 son sobre esas 36 y tienen IC más anchos. Config: `correr_paddle.py --config v6sinuv --paso 5`.
- No se corrió Paddle `PP-OCRv5_server_det` (opcional del brief): queda pendiente. El único rec latino de Paddle es el
  mobile, así que v6 medium es la configuración "más fuerte" real.

## 1. CER por estrato (172 imágenes, CER micro)

| config | global | limpia | leve | media | fuerte | nativo | sintético | WER global |
|---|---|---|---|---|---|---|---|---|
| **Legere maximo** | **0.0508** | 0.0260 | 0.0272 | 0.0273 | **0.1226** | 0.0565 | 0.0302 | 0.1064 |
| Legere equilibrado | 0.0572 | 0.0280 | 0.0276 | 0.0290 | 0.1443 | 0.0619 | 0.0403 | 0.1141 |
| Paddle espejo | 0.1218 | 0.0264 | 0.0477 | 0.0524 | 0.3609 | 0.1213 | 0.1239 | 0.1685 |
| Paddle mejor | 0.1474 | 0.0376 | 0.0542 | 0.0812 | 0.4168 | 0.1519 | 0.1314 | 0.1967 |

Junio (referencia): Legere 0.0674 (corrida en perfil `minimo`) vs espejo 0.1218. Hoy `maximo` baja a 0.0508
(-25 % relativo) y `equilibrado` a 0.0572.

### Subconjunto de 36 imágenes (incluye Paddle v6)

| config | global | limpia | leve | media | fuerte | nativo | sintético | WER |
|---|---|---|---|---|---|---|---|---|
| Legere maximo | 0.0392 | 0.0203 | 0.0152 | 0.0261 | 0.0981 | 0.0478 | 0.0053 | 0.0941 |
| Legere equilibrado | 0.0465 | 0.0208 | 0.0181 | 0.0274 | 0.1235 | 0.0561 | 0.0088 | 0.1072 |
| Paddle espejo | 0.0974 | 0.0189 | 0.0586 | 0.0601 | 0.2595 | 0.1029 | 0.0756 | 0.1420 |
| Paddle mejor | 0.1194 | 0.0200 | 0.0668 | 0.1069 | 0.2962 | 0.1313 | 0.0722 | 0.1697 |
| **Paddle v6 (3.7, sin UVDoc)** | 0.1050 | 0.0168 | 0.0609 | 0.0935 | 0.2596 | 0.1126 | 0.0750 | 0.1505 |

Paddle v6 es mejor que Paddle `mejor` en limpia y ligeramente mejor en media/fuerte, pero **no alcanza a Legere**:
solo gana en limpia (0.0168 vs 0.0203), diferencia no significativa.

## 2. Deltas pareados con IC95 (bootstrap por documento)

172 imágenes (S = significativo al 5 %, ns = no):

| par | global | limpia | leve | media | fuerte |
|---|---|---|---|---|---|
| maximo - espejo | -0.0711 [-0.094,-0.050] S | -0.0004 ns | -0.0205 S | -0.0250 S | -0.2382 S |
| maximo - mejor | -0.0967 [-0.119,-0.075] S | -0.0116 S | -0.0270 S | -0.0539 S | -0.2942 S |
| equilibrado - espejo | -0.0646 [-0.086,-0.044] S | +0.0015 ns | -0.0201 S | -0.0234 S | -0.2165 S |
| equilibrado - mejor | -0.0902 [-0.113,-0.068] S | -0.0096 ns | -0.0266 S | -0.0522 S | -0.2725 S |

36 imágenes, contra v6:

| par | global | limpia | leve | media | fuerte |
|---|---|---|---|---|---|
| maximo - v6 | -0.0659 [-0.113,-0.030] S | +0.0035 ns | -0.0457 S | -0.0673 S | -0.1615 S |
| equilibrado - v6 | -0.0585 [-0.100,-0.024] S | +0.0040 ns | -0.0429 ns | -0.0660 S | -0.1361 S |

Lectura: Legere gana de forma significativa en el global y en leve/media/fuerte contra todas las configs de Paddle;
en **limpia empatan** (diferencia dentro del ruido; en junio Paddle espejo ganaba por poco en limpia, hoy ya no).
Toda la ventaja viene de las páginas degradadas.

## 3. Los 13 casos reales (recortes)

Mismo criterio (`propiedades.cumple` sobre la lectura unida, `probar.py` (no publicado), plano: sin dominio ni LM).

| motor | pasan |
|---|---|
| Legere HEAD `maximo` | **10/13** (fallan c04b, c04d, c04e) |
| Legere HEAD `equilibrado` | **10/13** (los mismos) |
| Paddle v6 (3.7, defaults completos y sin UVDoc: igual) | 7/13 (fallan c01b, c01c, c02a, c04b, c04e, c05a) |

Paddle pasa c04d, que Legere no; Legere pasa c01b, c01c, c02a y c05a, que Paddle no. Runner:
`benchmark/fase0/correr_paddle_casos.py`.

## 4. Velocidad (misma máquina, con otros procesos usando CPU)

| motor | s/pág |
|---|---|
| Legere `maximo` (muestra de 20 págs, 2 calentamientos, 1 corrida) | 4.82 (mediana 4.91) |
| Legere `equilibrado` (misma muestra) | 2.97 (mediana 2.63) |
| Paddle v6 sin UVDoc (corrida de las 36 págs de la sección 1) | 82.7 |
| Paddle v6 con UVDoc (1 página) | 103 |
| Paddle mejor / espejo (jsonl de junio, 172 págs) | 31.8 / 36.6 |

Caveats de velocidad: (a) **hubo carga ajena** (otros procesos corriendo); los tiempos de Legere son de una corrida
sola y los de Paddle v6 salen de la misma corrida de calidad, no de la muestra de 20; los de Paddle de junio también
estuvieron contaminados. Es una cota, no una medida limpia. (b) **Paddle en Windows va sin oneDNN** (bug de paddlepaddle
3.3.1), lo que lo penaliza. (c) **Se intentó oneDNN en WSL** (Linux, 24 hilos, paddle 3.3.1 + paddleocr 3.7.0
instalados con una venv propia): falla igual en Linux con `ConvertPirAttribute2RuntimeAttribute not support
[pir::ArrayAttribute<pir::DoubleAttribute>]` (también con `FLAGS_enable_pir_api=0`); 3.3.1 es la última versión de
paddlepaddle en PyPI. Es un bug de Paddle, no de Windows. **Pendiente**: medir Paddle con oneDNN cuando salga una
versión que lo arregle (la venv de WSL está en `~/pp`).

## 5. Reproducir

```
correr_legere.py --perfil maximo|equilibrado --configs legere-nivel2 --sin-repeticiones --salida X.json --jsonl X.jsonl
correr_paddle.py --config v6sinuv --paso 5          (venv paddleocr>=3.7)
comparar_vs_paddle.py --legere maximo=a.json equilibrado=b.json --paddle espejo=e.jsonl mejor=m.jsonl v6=v.jsonl [--subconjunto-de v.jsonl] --salida s.json
velocidad_vs_paddle.py legere|paddle ...            correr_paddle_casos.py --config v6
```

## Resumen de limitaciones

1. GT filtrado con Legere como juez (§9.1). 2. v6 solo en 36 imágenes y sin UVDoc (por costo, ~100 s/pág).
3. Velocidad con carga ajena y Paddle sin oneDNN. 4. No se corrió `PP-OCRv5_server_det` de Paddle. 5. Legere:
una corrida por perfil (el pipeline es determinista; no se repitió).

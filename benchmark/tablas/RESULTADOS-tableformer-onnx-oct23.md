# TableFormer en ONNX (fase 2), 23-oct-2026

**No medido: voto como tercer votante del consenso (no se probo; el selector por tabla no ayudo), OpenVINO para `[rapido]` (no probado), medicion de la fase en un banco NUEVO (necesaria antes de pasarlo a default).**

Veredicto: **opt-in** (`Legere(tablas_estructura="tableformer")`, `LEGERE_TABLAS_ESTRUCTURA=tableformer`; con el CLI, la variable). Los numeros cumplen la regla de default (mejora significativa, ningun banco pierde, costo <= 1.10x), pero falta (a) validar en un banco nuevo y (b) alojar los ONNX (hoy se generan con `scripts/exportar_tableformer_onnx.py`, que necesita torch; la ruta de ejecucion no).

## Que se hizo
- Export a ONNX (`scripts/exportar_tableformer_onnx.py`, determinista): encoder, paso del decodificador con cache K/V, cajas. Ejecucion en `legereocr/tablas/tableformer.py` solo con numpy, cv2 y ORT (sin torch; hay prueba).
- Hipotesis 1 (beam 5 a greedy): **vacia**, el original ya es greedy (el beam de la configuracion nunca se implementa).
- 2 y 3 (cache K/V, cajas por lotes): hechas. K/V cruzado como una entrada por capa (un tensor apilado costaba 20 % en copias): paso de 5.3 a 3.4 ms.
- 4 (tope de pasos por tamano): `max(160, min(1024, 800 * Mpx))`; en las 202 tablas legitimas llegan a 450/Mpx (p99 350), la degenerada a 2100. Tope de tiempo `LEGERE_TF_MAX_SEGUNDOS` (60 s); una salida truncada se corta en la ultima fila completa.
- 6 (INT8 dinamico): solo el paso es aceptable (`LEGERE_TF_INT8=paso`); encoder y cajas en INT8 se descartan.
- 5 (OpenVINO): no probado.
- Hallazgo: con torch bajo carga de la máquina (8 hilos de spin) los tiempos de fase 1 estaban inflados (hasta 5.6x); el ONNX con 4 hilos mide 1.06 s mediana contra 5.97 s torch en la estructura sola, entrelazado.

## Paridad con torch (97 tablas balanceadas, secuencia OTSL)
| Variante | Secuencias identicas | Nota |
|---|---|---|
| fp32 | 96 de 97 | la otra es degenerada (1023 etiquetas, distancia 6); error maximo de caja 5.8e-6 |
| INT8 solo paso | 92 de 97 | error mediano de caja 0.001 |
| INT8 encoder | 73 | descartado |
| INT8 cajas | 96 | error de caja 0.015, descartado |
| INT8 las tres | 71 | descartado |

Con las 240 tablas, el TEDS del ONNX es **identico** al de torch de la fase 1 en cada banco (dif 0.000, IC [0, 0]).

## Calidad: TEDS en recortes (n=60 por banco), diferencia pareada contra el defecto, IC95
| Banco | Defecto | ONNX | Dif | Estructura (dif) |
|---|---|---|---|---|
| FinTabNet | 0.804 | 0.928 | +0.124 [0.087, 0.164]* | +0.089* |
| PubTabNet | 0.899 | 0.910 | +0.011 [-0.016, 0.036] | -0.003 |
| PubTabNet escaneo | 0.678 | 0.701 | +0.023 [-0.016, 0.064] | -0.010 |
| TabRecSet | 0.513 | 0.599 | +0.087 [0.025, 0.151]* | +0.089* |
| Todos | 0.723 | 0.784 | +0.061 [0.039, 0.085]* | +0.041* |

ONNX con INT8 en el paso: 0.785 (contra ONNX fp32 +0.000 [-0.0004, 0.001]).

## Pagina (OmniDocBench, particion prueba, 43 paginas con tabla)
| Variante | TEDS | Estructura | s/pag de tablas |
|---|---|---|---|
| Defecto | 67.1 | 79.6 | 0.97 |
| ONNX | 69.6 (+0.025 [-0.030, 0.082] ns) | 81.6 | 0.87 |
| ONNX INT8 paso | 69.8 (+0.027 [-0.027, 0.083] ns) | 81.5 | 0.74 |

Con torch la fase 1 dio 71.3 (otra configuracion de capas/consenso, no comparable uno a uno). Positivo, no significativo.

## Sintetico (`benchmark/tablas/medir.py`, 12 tablas): cell-F1 0.9955 ONNX contra 0.9939 defecto (no baja).

## Costo (con carga de la máquina, indicativo)
| Variante | s/tabla mediana | media | p90 | pico RAM |
|---|---|---|---|---|
| Defecto | 1.83 | 2.32 | 4.47 | 2.31 GB |
| ONNX | 1.49 | 2.10 | 4.33 | 2.06 GB |
| ONNX INT8 paso | 1.67 | 2.28 | 4.66 | 2.05 GB |
| Torch (fase 1) | 3.18 | 6.62 | 12.89 | n/m |

Media ONNX / defecto = 0.91 (<= 1.10). El INT8 gana 5-10 % en el paso, dentro del ruido: se deja como opcion.

## Selector por tabla (`selector_tf.py`)
Oraculo 0.809. Umbral por rasgo y regresion logistica L2 con validacion cruzada (un banco fuera / 10 pliegues): 0.768 / 0.784, no superan a TableFormer siempre (0.7845). Sin selector util; no se probo el tercer votante.

## Seguridad y licencias
Pesos fijados por sha256 y descarga HTTPS desde `docling-project/docling-models` (commit 2199320848bb9a8a519d22e4b528185a4f9a6f64, `fast`: 3119563a...f718); los ONNX convertidos se verifican al cargar (`SHA256_VARIANTES`, y el json con `SHA256_JSON`). Pesos CDLA-Permissive-2.0, codigo MIT: `LICENSES.md` y README. Entrada hostil: tope de pasos, de tiempo y `ANCHO_MAX`; pruebas en `tests/test_tableformer.py`.

Hashes ONNX: encoder 1a041875..59e1, paso 87f7e9a9..e678, cajas 7e95c03f..cbe5, paso_int8 81be6c41..fbfe, json 4956a8b5..2f90.

## Reproducir
`python scripts/exportar_tableformer_onnx.py --pesos <dir fast> --modo fast --salida <dir> [--int8]`; `benchmark/tablas/tableformer/{paridad_onnx,costo_onnx,medir_tableformer,pagina_tf,selector_tf}.py`; comparar con `benchmark/comparativa/tablas_rivales/comparar.py`. Todo bajo `benchmark/con_tope.py --gb 8`.

## Verificación independiente (23-oct-2026, otro proceso)

**Veredicto: NO pasa a default.** Fallan dos de las tres condiciones: un banco PIERDE con significancia en la PRUEBA fresca (PubTabNet) y el costo medido intercalado es 1.27x (> 1.10). Se mantiene opt-in. No se tocó el código de la librería.

Todo con ONNX regenerados por mí (ver «Build reproducible»), `LEGERE_TF_MODELOS`, bajo `con_tope.py --gb 8`; scripts en `benchmark/tablas/tableformer/verif/`.

### PRUEBA fresca (una sola mirada): 80 tablas por banco que NINGUNA fase vio
Muestra: `preparar.py --n 480` y se toman los índices 240+ (la fase 1 solo usó `prueba[:60]` de las 240 primeras). Perfil `maximo`, defecto = `auto`. IC95 pareado por tabla.
| Banco | Defecto | TableFormer | Dif TEDS [IC95] | Dif estructura |
|---|---|---|---|---|
| FinTabNet | 0.789 | 0.937 | +0.149 [0.116, 0.185]* | +0.115* |
| PubTabNet | 0.907 | 0.888 | **-0.019 [-0.038, -0.004]*** | -0.021* |
| PubTabNet escaneo | 0.693 | 0.696 | +0.003 [-0.031, 0.034] | -0.028 ns |
| TabRecSet | 0.592 | 0.585 | -0.007 [-0.055, 0.042] | -0.017 ns |
| Todos (n=320) | 0.745 | 0.776 | +0.031 [0.012, 0.050]* | +0.012 [-0.008, 0.032] ns |

La mejora de la fase 1 (+0.061) no se reproduce: baja a +0.031, TabRecSet (+0.087 antes) queda en -0.007, y PubTabNet pierde con significancia. La ganancia es casi toda FinTabNet (tablas digitales sin rejilla, en distribución del entrenamiento de IBM).

### Página (OmniDocBench, partición AJUSTE, 15 tablas)
TEDS 67.5 contra 63.5 (dif -0.041 [-0.115, +0.026], ns); estructura 72.7 contra 70.9; falsas tablas 1 contra 2 en 49 páginas sin tabla. n pequeña (la partición de ajuste tiene solo 15 tablas): no sirve para confirmar, pero tampoco apoya el default. No hay SciTSR, ICDAR, PubTables-1M ni WTW en el servidor (no se descargó nada).

### Costo (con carga, indicativo)
| Medida | Defecto | TableFormer | Razón |
|---|---|---|---|
| Intercalado por tabla, 100 recortes: media s | 1.05 | 1.33 | **1.27x** |
| Mediana / p90 s | 0.86 / 1.96 | 0.93 / 2.83 | |
| Por banco (razón de medias) | | FinTabNet 3.4x, PubTabNet 3.9x, escaneo 0.68x, TabRecSet 0.72x | |
| Corrida de 320 (no intercalada): media s | 1.94 | 2.37 | 1.22x |
| Pico RAM del proceso | 2.31 GB | 2.07 GB | -0.24 GB |

La cifra 0.91x de la fase 2 viene de un orden no intercalado. En tablas digitales (donde `auto` usa SLANet-plus, barato) TableFormer cuesta 3.4-3.9x; solo gana en escaneos/fotos, donde `auto` usa SLANeXt.

### Riesgos (32 casos sintéticos propios + hostiles)
- Tablas enormes: 60 y 200 filas iguales o peores que el defecto (200 con borde 0.56 contra 0.59); 400 filas fallan en AMBOS (defecto 1 fila / sin tabla; TF 72 filas, TEDS 0.05). El tope de 1024 etiquetas (≈200 filas x 4 columnas) corta tablas más grandes; las bandas lo mitigan hasta ~200 filas. Tiempo 1.7x en `enorme_200_sin` (52 s contra 30 s) y en `enorme_400_sin` (22 contra 8 s).
- Celdas combinadas (6 casos): empatan salvo `combinada_5_sin` (sin bordes): TEDS 0.52 contra 0.82 (pierde 3 filas).
- Giradas 90/180/270 e inclinadas ±5/±12 (14 casos): idénticas al defecto (TEDS 0.99-1.0).
- Páginas sin tabla (6 casos): 0 falsas tablas en ambos.
- Unión entre páginas, Excel y Word (PDF de 3 páginas con tabla continua): idénticos al defecto, sin error.
- Pliegos reales B (25 PDF, 6 páginas c/u, solo conteos): tablas 75 -> 72; dudosas 19 -> **26** (7 pasan a dudosa, 0 al revés); consenso «discrepancia» 4 -> **9**; 521 de 1587 celdas cambian (33 %) en 19 de 71 tablas pareadas; 10 con dimensiones distintas; aritmética: 0 relaciones en ambos (no discrimina); tiempo 234 s contra 379 s (el defecto usa SLANeXt en escaneos). Es decir, en real el consenso con las líneas empeora.
- Entrada hostil directa (blanco, negro, ruido 2000x3000, 1xN, Nx1, 1x1, 50x40000, tablero, rejilla densa): ningún cuelgue ni error; pico 1.2 GB; máx 17.5 s con el tope de pasos (1024) y el tiempo se respeta con `LEGERE_TF_MAX_SEGUNDOS=3` (rebasa ~1 s). Observación: sobre imágenes en blanco/ruido el modelo inventa 48-340 filas (el layout de la página evita llegar ahí, pero la API `rejilla` no lo filtra).

### Seguridad y build reproducible
- Descarga real de los pesos con `python -m legereocr.motores.descarga tableformer` a una carpeta local de datos: sha256 del safetensors = el OID LFS que publica Hugging Face para ese commit (comprobado con la API de HF, independiente del código); `tm_config.json` coincide con el blob git publicado (`git hash-object`). Defender (`Start-MpScan` personalizado): sin detecciones.
- Venv nuevo (`torch 2.14.1, torchvision 0.29.1, docling-ibm-models 4.0.4, safetensors 0.8.0, numpy 2.5.4, onnx 1.23.2, onnxscript 0.7.2, onnx-ir 1.1.0, onnxruntime 1.31.0, opencv-python-headless 5.0.0.93`): el script regenera los **cinco** archivos con sha256 idénticos a los fijados en `descarga.py` (encoder, paso, bbox, paso_int8, json). Build reproducible confirmado. Fallas de documentación del script: no declara `opencv` ni `onnxruntime` (este último solo con `--int8`).
- Hallazgo operativo: en la carpeta `modelos` del repo principal están los 4 ONNX (sha256 correctos) pero NO `tableformer_fast.json`, así que `LEGERE_TABLAS_ESTRUCTURA=tableformer` allí lanza `ModelosFaltantesError`. Los ONNX siguen sin alojar; cualquier default exigiría alojarlos y un modo «caer al camino de hoy con aviso» (hoy pedirlo y no tener los modelos es un error por diseño).
- `comparar.py` leía `gt.jsonl` con `splitlines()` y se rompe si el texto lleva U+2028; corregido a `split("\n")` (el mismo patrón existe en otros scripts de `benchmark/tablas`).

### Qué sí vale
Como opt-in para documentos de tablas sin rejilla (estilo FinTabNet) sigue siendo útil (+0.149* en el banco fresco). Un camino prometedor, no probado aquí: compuerta por diagnóstico (TableFormer solo en tablas digitales sin rejilla, defecto en el resto), que conservaría FinTabNet y evitaría la pérdida de PubTabNet y el costo en digitales con rejilla.

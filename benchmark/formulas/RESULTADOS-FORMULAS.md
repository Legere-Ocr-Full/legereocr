# Lectura de fórmulas matemáticas: resultados (oct 2026)

Módulo nuevo `legereocr/formulas/` (opt-in, sin tocar el OCR). Reconoce a LaTeX solo las regiones que el layout
marca como fórmula en bloque. Cifras medidas en esta máquina **cargado** (otros procesos corren benchmarks a la
vez: los tiempos son cotas superiores; se da también tiempo de CPU).

## 1. Investigación (fuentes oficiales)

| Candidato | Formato oficial | Licencia | Veredicto |
|---|---|---|---|
| PP-FormulaNet-S / L, plus-S / M / L (`PaddlePaddle/*` en HF) | Solo Paddle (`inference.json` + `.pdiparams`: 232 / 725 / 257 / 617 / 728 MB). **No hay ONNX oficial**: `PaddlePaddle/PP-FormulaNet_plus-L_onnx` existe pero está vacío (solo README). Hay ONNX de terceros (`ningpp/*`, `jinzhenj/*`) | Apache-2.0 | Descartado por ahora: exigiría convertir con `paddle2onnx` un decodificador autorregresivo (riesgo alto) o confiar en un ONNX de terceros (contra la regla de fuentes oficiales). Tarjeta oficial plus-S: En-BLEU 88.7, 192 ms/fórmula en GPU; costo en CPU no medido |
| **Pix2Text-MFR 1.5** (`breezedeus/pix2text-mfr-1.5`, ONNX del propio autor) | `encoder_model.onnx` 87 MB + `decoder_model.onnx` 32 MB (TrOCR: DeiT + decodificador de 6 capas, vocabulario 1868) | **MIT** | **Elegido**. Commit `1cef9f0b`, sha256 fijados en `formulas/modelo.py`. |
| TexTeller (`OleehyO/TexTeller`) | ONNX 0.9-1.2 GB | Apache-2.0 | Viable pero 10x más pesado |
| UniMERNet | PyTorch; sin ONNX | pesos Apache-2.0 (dataset de prueba sí) | Se usó solo su **UniMER-Test** como banco |
| pix2tex / LaTeX-OCR | PyTorch | MIT | Más débil y sin ONNX oficial |
| GPL / AGPL / OpenRAIL | | | Ninguno usado |

**Layout.** PP-DocLayout-S (el que ya usa Legere para tablas) tiene la clase `formula` (fórmula en bloque; no
marca las en línea). PP-DocLayoutV3 (`PaddlePaddle/PP-DocLayoutV3_onnx`, oficial, 130 MB) distingue
`display_formula` e `inline_formula`. Medido contra las `equation_isolated` de OmniDocBench (191 páginas,
338 fórmulas, IoU 0.5; `medir_layout.py`):

| Layout | Precisión | Recall | s/página |
|---|---|---|---|
| PP-DocLayout-S (umbral 0.5, el usado) | 0.54 | 0.48 | **0.05** (CPU 0.14) |
| PP-DocLayout-S (umbral 0.3) | 0.26 | 0.59 | 0.05 |
| PP-DocLayoutV3 (umbral 0.4) | 0.74 | 0.55 | 2.6 |

(El IoU estricto castiga las fórmulas de varias líneas que el layout parte en cajas; el resultado extremo a
extremo de abajo es la medida que importa.) V3 es 50x más lento por página: no compensa. Las fórmulas **en
línea** quedan fuera (V3 marca 1356 en 191 páginas, pero el reconocedor lee fórmulas en bloque).

## 2. Implementación

- `legereocr/formulas/`: `ExtractorFormulas(modelos_dir).adjuntar(pagina, imagen_corregida)` rellena
  `Pagina.formulas`; `extraer_formulas()` es la función pura. Sin regiones `formula` **el reconocedor ni se carga**.
- Decodificador con caché K/V: el ONNX publicado no la tiene (cada paso reevalúa prefijo y memoria). Se extraen
  sus pesos a un `.npz` y se genera un grafo ONNX de **un paso** (1 hilo) con caché; equivalente al original
  (diferencia máx. de logits < 3e-4, mismos tokens). Una versión numpy equivalente quedó 30x más lenta en un
  máquina cargada por el multihilo de OpenBLAS (7 ms/paso con ORT 1 hilo contra 130 ms). Esa generación
  necesita el paquete `onnx` una sola vez (`python -m legereocr.formulas.modelo`); en ejecución no.
- Preproceso: **estirar a 384x384 sin conservar proporción** (lo que hace el procesador de HF). Conservar la
  proporción con relleno blanco empeoraba mucho (tabla 3).
- `tipos.py`: `Formula(latex, caja, confianza, origen)` y `Pagina.formulas = []` (campos opcionales nuevos).
  El JSON canónico gana la clave `formulas` (vacía por defecto).
- Markdown: bloque `$$ ... $$` en el lugar de la región (calla las líneas de OCR que cubre, igual que las tablas).
  El LaTeX sale de un modelo que lee píxeles ajenos: `<`,`>` pasan a `\lt`,`\gt`, `](` se separa y `$` se escapa.
  `estructura` incluye `formulas: [{tipo:"formula", caja, latex, confianza}]`.
- Tests: `tests/test_formulas.py` (12: costo cero sin regiones, orden, topes, Markdown y neutralización,
  JSON, decodificación BPE por bytes, bucle degenerado, equivalencia grafo ONNX/numpy con pesos sintéticos).
- Modelo: `<modelos>/formulas/` (`encoder_model.onnx`, `decoder_model.onnx`, `tokenizer.json`, verificados por
  sha256 al cargar; más los derivados `decoder_pesos.npz`, `decoder_paso.onnx`).

## 3. Calidad

**Extremo a extremo, evaluador oficial de OmniDocBench** (`e2e_omnidoc.py`; 55 páginas: 40 con fórmulas en
bloque + 15 de control; una sola pasada de OCR rinde la predicción con y sin fórmulas; `quick_match`; CDM no
instalado, solo Edit_dist; menor es mejor):

| Métrica (Edit_dist) | Hoy (sin módulo) | Con fórmulas | Con fórmulas y confianza >= 0.9 |
|---|---|---|---|
| Fórmulas en bloque | 0.919 | **0.400** | 0.404 |
| Texto | 0.228 | **0.185** | 0.188 |
| Orden de lectura | 0.336 | **0.200** | 0.203 |

El filtro por confianza no ayuda (se pierden más aciertos que basura): no se aplica por defecto
(`ExtractorFormulas(conf_min=...)` queda disponible). Las fórmulas mal leídas dejan de ensuciar el texto y el orden.
(Con el preproceso "relleno" la primera corrida dio fórmula 0.447, texto 0.195, orden 0.214.)

**Recortes de OmniDocBench** (338 `equation_isolated`, caja del GT con margen 2 %, `medir_recorte.py`;
normalización propia simple, no la del evaluador): ED media **0.167** (mediana 0.120), BLEU-4 de tokens 0.779,
71 exactas. Por confianza del modelo: >= 0.97 -> ED 0.12 (191 fórmulas); 0.9-0.97 -> 0.36; < 0.9 -> 0.61 (31). Con
relleno: ED 0.250, BLEU 0.675.

**UniMER-Test** (`wanderkid/UniMER_Dataset`, Apache-2.0, zip sha256 `9bf370b8...`, en la carpeta local de datos; 40 imágenes
espaciadas por subconjunto, 160 en total; `medir_unimer.py`; mismas métricas propias):

| Subconjunto | ED media | BLEU-4 | s/fórmula (mediana) |
|---|---|---|---|
| spe (simples impresas) | 0.069 | 0.896 | 0.25 |
| cpe (complejas impresas) | 0.238 | 0.707 | 0.80 |
| sce (captura de pantalla) | 0.275 | 0.458 | 0.11 |
| hwe (manuscritas) | 0.154 | 0.705 | 0.14 |
| **Global** | **0.184** | **0.692** | 0.32 |

(Relleno: global 0.322 / 0.496.) Las cifras no son comparables con las del paper de UniMERNet (otro BLEU y otra
normalización); sirven para comparar variantes entre sí. Pix2Text-MFR 1.0 con este decodificador salió basura
(ED 0.97): solo está validado el 1.5.

## 4. Costo

Por página, `maximo`, con tablas (OCR ~10-15 s/pág en este máquina cargada):

| Caso | Costo añadido |
|---|---|
| Página sin fórmulas (13 de 15 controles) | solo el layout: **0.08 s** (CPU 0.14 s); Markdown byte a byte igual |
| Página con fórmulas | 0.8 s de reloj / 2.9 s de CPU por fórmula (cargado; mediana en recortes 0.76 s, p90 1.8 s); 5 s por página con fórmulas en promedio (6 fórmulas) |
| Carga del reconocedor (primera fórmula) | ~1-2 s, 120 MB de pesos |

Dos de las 15 páginas "sin fórmulas" del GT recibieron 3 y 5 regiones `formula` del layout (falsos positivos o
fórmulas que el GT no anota como `equation_isolated`): ahí el módulo sí cambia la salida. 4 de 40 páginas con
fórmulas no recibieron ninguna región.

## 5. Compuerta

El módulo no toca ninguna ruta del OCR, y apagado (default) la salida de texto/orden/tablas es idéntica
(`Pagina.formulas == []`, Markdown sin cambios; los 13 controles sin detección idénticos byte a byte). Suite rápida:
1051 passed (`-m "not slow"`, sin `tests/test_lote.py` de otro proceso). cell-F1 (`benchmark/tablas/medir.py`): **0.9939**, igual que la
referencia. CER fase0 y los 13 casos no se re-corrieron: ningún código del OCR cambió y con el módulo apagado la
salida es idéntica por construcción.

## 6. Propuesta

**Opt-in** (`formulas=False` por defecto), con interruptor `LEGERE_FORMULAS`. Razones: (1) cuesta ~1 s de reloj
por fórmula y exige 120 MB de modelo extra que hoy no se distribuye; (2) en documentos sin matemáticas añade
una pasada de layout (0.08 s) y puede producir falsos positivos (2 de 15 controles); (3) dependencia
puntual de `onnx` para generar el grafo (solo al instalar). Cuando se active, la ganancia es grande en documentos
técnicos: fórmula 0.92 -> 0.40, texto 0.23 -> 0.18, orden 0.34 -> 0.20 en OmniDocBench. Si se prefiere activo por
defecto, hacerlo solo cuando el modelo esté instalado y el layout S ya corra (tablas), para no sumar la pasada.

## 8. Cara a cara con PP-FormulaNet_plus de Paddle (oct 2026)

`paddle_unimer.py`. Venv NUEVO `<venv-paddle-formula>` (paddlepaddle 3.3.1 CPU de PyPI + paddlex 3.7.2); pesos
`PaddlePaddle/PP-FormulaNet_plus-{S,M,L}` (HF) bajados a `descargas\formulas_paddle\`
(`MpCmdRun -Scan -ScanType 3`: sin amenazas) ANTES de cargarlos; ningún binario descargado se ejecutó. Corrió al primer
intento. Misma muestra de UniMER-Test (40 por subconjunto, espaciada), misma normalización, ED y BLEU-4 de
`metricas.py`. Tiempos con el máquina al 100 % de CPU por otros procesos: son cotas altas y variables (L medió 9.5 s en
una corrida y 29 s en otra); sirven para el orden de magnitud, no para el decimal.

| Motor (mismas fórmulas) | n | ED media | BLEU-4 | s/fórmula (mediana) |
|---|---|---|---|---|
| Legere Pix2Text-MFR 1.5 (reproduce 0.184 / 0.692) | 160 | 0.184 | 0.692 | 0.13 |
| Paddle PP-FormulaNet_plus-S | 160 | **0.140** | 0.667 | 3.2 |
| Legere | 80 | 0.213 | 0.663 | 0.14 |
| Paddle plus-S | 80 | 0.135 | 0.648 | 3.9 |
| Paddle plus-L | 80 | **0.099** | **0.767** | 29 (9.5 en la corrida menos cargada) |
| Legere | 40 | 0.191 | 0.612 | 0.13 |
| Paddle plus-S | 40 | 0.171 | 0.588 | 3.2 |
| Paddle plus-M | 40 | **0.094** | **0.665** | 2.3 |
| Paddle plus-L | 40 | **0.094** | 0.650 | 9.5 |

Por subconjunto (n = 80, ED / BLEU): complejas impresas (cpe) Legere 0.255 / 0.687 frente a L 0.030 / 0.944; simples
(spe) 0.081 / 0.873 frente a 0.055 / 0.888; captura de pantalla (sce) 0.336 / 0.395 frente a 0.186 / 0.543;
manuscritas (hwe) 0.181 / 0.697 frente a 0.125 / 0.695.

- **Gana Paddle en calidad**, sobre todo en fórmulas complejas impresas (ED 8x menor con L); en manuscritas el BLEU es
  igual. plus-M iguala a L en ED con la cuarta parte del tiempo. Con el tamaño de muestra (80-160 fórmulas, ED con
  desviación grande) la diferencia S frente a Legere es modesta; la de M/L sobre cpe es clara.
- **Gana Legere en costo**: ~0.13 s por fórmula en ONNX Runtime (120 MB) frente a 2-30 s de Paddle en CPU con
  paddlepaddle (232-728 MB de pesos más el framework).
- **Por qué**: Pix2Text-MFR (TrOCR de 6 capas, 384x384 fijo) pierde en expresiones largas y complejas; PP-FormulaNet usa
  entrada de mayor resolución y un decodificador mayor, y se entrenó con UniMER y datos propios.
- **No se adopta aún**: la tesis es no depender de PaddlePaddle y Paddle no publica ONNX de FormulaNet. Opt-in sigue con
  Pix2Text. Pendiente barato de probar: exportar plus-M con `paddle2onnx` (`<venv-p2o>`) y medir paridad, ya que
  M con ED 0.094 a ~2 s sería el candidato; si el ONNX resultante conserva ED y corre bajo ~1 s, el opt-in cambiaría
  de modelo (mejora significativa en cpe/sce, que es donde está la ganancia).
- Cifras de muestra parcial: L y M no corrieron las 160 por tiempo (la máquina estaba saturada); se compara solo
  sobre las fórmulas comunes a cada tabla.

## Reproducir

```powershell
.venv\Scripts\python.exe -m legereocr.formulas.modelo                     # baja, verifica (sha256) e instala el modelo
.venv\Scripts\python.exe -I -X utf8 benchmark\formulas\medir_recorte.py --modelo modelos\formulas --salida r.json
.venv\Scripts\python.exe -I -X utf8 benchmark\formulas\medir_layout.py --v3 RUTA\inference.onnx --salida l.json
.venv\Scripts\python.exe -I -X utf8 benchmark\formulas\medir_unimer.py --zip ZIP --extraer CARPETA --modelo modelos\formulas --salida u.json
.venv\Scripts\python.exe -I -X utf8 benchmark\formulas\e2e_omnidoc.py --etiqueta f2 --max-con 40 --controles 15
```
Datasets (no se commitean): OmniDocBench `opendatalab/OmniDocBench` @ `aa1ee96d` (solo investigación);
UniMER-Test `wanderkid/UniMER_Dataset` @ `2343ddd9` (Apache-2.0).

# Resultados de fórmulas (índice)

Detalle del módulo y del cara a cara con Paddle: `RESULTADOS-FORMULAS.md`. Esta página recoge la exportación de
PP-FormulaNet_plus a ONNX (oct 2026).

## FormulaNet en ONNX

**Exportación.** `exportar_formulanet.py` (venv `<venv-p2o>`, `paddle2onnx` 2.1.0 de una rueda; pesos de `PaddlePaddle/PP-FormulaNet_plus-{S,M,L}`, Apache-2.0, en la carpeta local de datos). Sale UN grafo con toda la
generación (bucle `Loop`, 2 `If`), entrada `x` [N,1,L,L] (L = 384; 768 en plus-L) y los ids de los tokens. Tamaños:
S 334 MB, M 720 MB, L 831 MB (fp32).

**Defecto de paddle2onnx 2.1.0 (corregido en el script).** El `If` del bucle devuelve un escalar en la rama de trabajo y
un vector [1] en la `then`; ONNX Runtime (1.20 y 1.26) aborta con «OrtValue shape verification failed». El script
cambia el `Identity` de esa rama por un `Reshape` a [1] (`corregir_if`).

**Paridad con Paddle (plus-M).** `legereocr.formulas.formulanet` (preproceso y posproceso en numpy/PIL, sin Paddle ni
`tokenizers`) frente a PaddleX sobre 8 fórmulas de la muestra (2 por subconjunto, espaciadas): **8 de 8 LaTeX
idénticos**. La corrida de Paddle se cortó ahí: con la máquina saturada tardaba 6-150 s por fórmula. S y L no se
cotejaron fórmula a fórmula contra Paddle (comparten exportador y código); sus ED son coherentes con las de Paddle
de la §8 de `RESULTADOS-FORMULAS.md`, pero sobre otra submuestra. Diferencia conocida: no se aplica `ftfy.fix_text`
(mojibake; no altera LaTeX limpio).

**Medición.** Misma muestra de UniMER-Test (`paddle_unimer.py muestra`; una de cada 2: 20 por subconjunto, n = 80),
mismas `metricas.py`, ONNX Runtime CPU 4 hilos, bajo `con_tope.py --gb 8`. La máquina estaba al 100 % de CPU por
otros procesos en TODAS las corridas: los tiempos son cotas altas y solo sirven en relación (las 4 variantes corrieron
una tras otra en las mismas condiciones). `medir_formulanet.py`.

| Motor | ED media | BLEU-4 | ED cpe | ED sce | s/fórmula (mediana, cargado) | RAM pico | Modelo |
|---|---|---|---|---|---|---|---|
| Legere Pix2Text-MFR (actual) | 0.150 | 0.712 | 0.213 | 0.237 | 2.5 (1.6 en la corrida n=80) | 0.32 GB | 120 MB |
| FormulaNet plus-S ONNX | 0.123 | 0.694 | 0.075 | 0.195 | 0.74 (0.36) | 1.27 GB | 334 MB |
| FormulaNet plus-M ONNX | **0.084** | **0.779** | 0.045 | 0.153 | 3.4 (2.6) | 2.73 GB | 720 MB |
| FormulaNet plus-L ONNX | **0.080** | 0.772 | 0.040 | 0.154 | 8.6 (11.2) | 3.15 GB | 831 MB |

Diferencia de ED frente a Pix2Text (bootstrap pareado, 4000 remuestras, n = 80): S +0.027 (IC95 -0.031 a +0.086, no
significativa); **M +0.066 (IC95 +0.014 a +0.119)**; **L +0.070 (IC95 +0.017 a +0.124)**. M mejora 33 fórmulas y
empeora 16; la ganancia está en las complejas impresas (cpe: 0.213 -> 0.045). L no mejora a M de forma apreciable
(0.080 vs 0.084) y cuesta 2.5 veces más tiempo.

**Lectura.**

- plus-M es el punto de la curva que paga: ED casi a la mitad (0.150 -> 0.084), BLEU +0.07, a ~1.3x el tiempo de
  Pix2Text en la misma corrida cargada, a cambio de 2.7 GB de RAM (frente a 0.3) y 720 MB de modelo.
- plus-S es más rápida que Pix2Text en esta corrida pero su mejora de calidad no es significativa: no justifica una
  opción más.
- plus-L: sin ganancia sobre M y 2.5x más lenta.
- Los tiempos con la máquina tranquila NO se pudieron medir (CPU al 100 % todo el tiempo). Falta confirmarlos antes de
  decidir un cambio de defecto; la cifra de 0.13 s de Pix2Text de la §8 salió con menos carga.

**Integración.** Opción, no defecto: `ExtractorFormulas(modelo="formulanet_m")` o `LEGERE_FORMULAS_MODELO=formulanet_s|m|l`
(defecto `pix2text`). Paddle no publica ONNX, así que no hay descarga: se exporta con `exportar_formulanet.py` a
`modelos/formulas_formulanet_{s,m,l}/` (`model.onnx` + `vocab.json`). Los SHA-256 del artefacto exportado (y del
vocabulario) y el commit de los pesos de origen están fijados en `legereocr/formulas/modelo.py` (`FORMULANET`);
una reexportación con otra versión de `paddle2onnx` puede dar otros bytes y no cargaría. Licencia Apache-2.0
(`LICENCIA_FORMULANET`). Pruebas: `tests/test_formulanet.py`.

**No pasa a defecto** porque (1) 8x la RAM y 6x el modelo, (2) sin descarga alojada (el repo no publica el ONNX
exportado; la publicación está pendiente), (3) falta el tiempo en máquina sin carga. Si (3) confirma ~1 s por
fórmula y se aloja el ONNX, el cambio a M sería razonable para documentos técnicos.

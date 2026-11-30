# Banco de gráficos

Banco sintético de 300 gráficos (barras, barras horizontales, agrupadas, apiladas, líneas, sectores) con etiquetas en español, estilos y resoluciones variados, parte con valores impresos y parte sin ellos, y degradaciones (ruido con reducción, inclinación, JPEG). La verdad es la tabla generadora (`verdad.json`).

Requiere `matplotlib` en `.venv` (instalado ahí; NO está en pyproject: es solo herramienta de este banco).

| Archivo | Para qué |
|---|---|
| `generar.py` | genera `banco/` (semilla 0) o `banco_s1/` (semilla 1, reserva) |
| `puntuar.py` | RMS-F1, RNSS, % con >=90 % de celdas correctas, % inventado, bootstrap IC95 |
| `nivel0.py` | valores impresos emparejados con su marca por geometría (sobre OCR ya corrido) |
| `clasica.py` | oráculo de la tubería clásica (tipo, ejes y colores dados por la verdad) |
| `ocr_banco.py` | corre Legere sobre el banco y guarda `cache/ocr.json` |
| `medir.py` | todas las filas, por tipo, con comparación pareada |
| `conteo_reales.py` | cuenta cajas `chart` en OmniDocBench local o corpus real (variables `LEGERE_OMNI_BASE`, `LEGERE_CORPUS_REAL`, sin valor por defecto para el corpus; recortes FUERA del repo) |
| `paddle_chart2table.py` | PP-Chart2Table sobre 60 gráficos, en el venv de Paddle |
| `medir_f2.py` | lector clásico F2 (`legereocr.graficos`) sobre el banco sintético: tipo y ejes LEÍDOS, RMS-F1, inventado, tiempo |
| `ocr_banco_f2.py` | OCR de los rótulos con la misma pasada que `graficos=True` (sin motas, enderezado, ampliado); `--solo-motas` |
| `real_chartqa.py` | banco REAL: test/val de ChartQA (tablas de verdad); `preparar`, `ocr`, `medir`; admite la salida de Paddle |

`banco/`, `banco_s1/`, `banco_s2/`, `banco_s3/`, `cache/` y `real/` están en `.gitignore`. Corpus real: solo lectura y solo conteos; nunca se versionan recortes ni contenidos.

Receta de Paddle: bajar `PP-Chart2Table_safetensors` a una carpeta local de datos, correr con `python -I` bajo `benchmark/con_tope.py --gb 16` (el trabajo llegó a 7.45 GB). El script fuerza fp32; con bf16 sale ilegible. Resultados: `RESULTADOS-f0-oct21.md` (no publicado).

Pruebas: `tests/test_graficos_puntuar.py`, `test_graficos_generar.py`, `test_graficos_metodos.py`.

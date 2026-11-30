# Compuerta de calidad: cómo reproducirla desde un clon

La compuerta (suite verde + harness comparado) se apoya en dos carpetas de scripts que ahora SÍ están
versionadas. Lo que sigue fuera del repositorio (por privacidad, tamaño o licencia) son los DATOS: el corpus
real, los corpus construidos a partir de él y todos los resultados. Algunos `.py` que empiezan con `_` son
experimentos puntuales y no se publican (los que otro script importa, como `rendimiento/_comun.py`, sí).

Dependencias extra de los scripts (no son del paquete): `rapidfuzz`, `psutil`, `augraphy` (solo
`construir_corpus.py`, fase de degradación) y, para `correr_paddle.py`, un venv aparte con PaddleOCR.

## Corpus 1: GT fase 0 (`benchmark/fase0/`)

Lo usan `correr_legere.py`, `correr_wf7.py`, `sintetizar.py`, `evaluar_recall.py`, `comparar_*.py`,
`analisis_disparador.py`, `exp_*.py`, `medir_ram_arranque.py`. Se construye en `benchmark/fase0/corpus/`
(gitignorado) con `construir_corpus.py`, de forma determinista (semilla fija):

- **Parte sintética (15 bases):** páginas dibujadas con PIL, texto, nombres, montos y NIT ficticios, el GT es lo
  dibujado. Funciona en cualquier clon.
- **Parte nativa (28 bases):** páginas de PDF nativos del corpus real; el texto de su capa nativa, en orden
  visual, es el GT. Necesita `benchmark/validacion/inventario.json` (ver Corpus 2). Sin ese archivo el script
  construye solo la parte sintética (o con `--solo-sinteticas`).
- Cada base sale en 4 variantes (`limpia`, `leve`, `media`, `fuerte`).

```powershell
.venv\Scripts\python.exe -I -X utf8 benchmark\fase0\construir_corpus.py            # todo
.venv\Scripts\python.exe -I -X utf8 benchmark\fase0\construir_corpus.py --solo-sinteticas
.venv\Scripts\python.exe benchmark\fase0\correr_legere.py                           
```

Aviso: un corpus solo sintético NO reproduce las cifras de referencia (CER 0.02542 / 0.02668 / 0.12616 en
`maximo`); sirve para detectar regresiones relativas entre dos corridas con el mismo corpus. Las cifras de
referencia exigen la parte nativa. `exclusiones.json` (hashes de páginas con GT sucio, local) se respeta si existe.

## Corpus 2: muestra de validación (`benchmark/validacion/`)

`correr.py` mide ok/error, tiempos, RAM y evidencia sobre una muestra estratificada de documentos reales.
La muestra (`muestra.json`) y el inventario (`inventario.json`) contienen rutas reales y por eso nunca se
versionan. Se generan con `inventariar.py` desde la carpeta del corpus real, que se indica con `--raiz` o con la
variable de entorno `LEGERE_CORPUS_REAL` (sin ninguna de las dos el script se niega a correr):

```powershell
$env:LEGERE_CORPUS_REAL = "<carpeta del corpus real, solo lectura>"
.venv\Scripts\python.exe -I -X utf8 benchmark\validacion\inventariar.py
.venv\Scripts\python.exe -I -X utf8 benchmark\validacion\correr.py --salida r.json
```

Quien no tenga corpus real puede apuntar `LEGERE_CORPUS_REAL` a cualquier carpeta de PDF e imágenes propios:
la muestra se estratifica por lo que haya (escaneado, nativo, híbrido, imagen) y los números son de ESA carpeta,
no comparables con las cifras publicadas del proyecto (medidas sobre un corpus propio que no se distribuye).

## Los 13 casos reales (`benchmark/validacion/casos13/` (no publicado)): sigue fuera

Lleva recortes PNG de documentos reales (y su descripción), así que la carpeta entera queda gitignorada. Lo que
sí es público es su resumen de resultados (`docs/COMPARATIVA-PADDLEOCR.md`). Los 13 casos de la compuerta
solo se pueden correr donde esa carpeta existe.

## Otros corpus

- Tablas (`benchmark/tablas/generar.py`, `medir.py`) y tarea (`benchmark/tarea/`, ver su `LEEME.md`): se
  generan con sus propios scripts versionados.
- Seguridad (`benchmark/seguridad/generar_entrada.py`): genera todos los archivos hostiles (bombas, PDF rotos,
  imágenes gigantes embebidas) a una carpeta temporal; no necesita datos.

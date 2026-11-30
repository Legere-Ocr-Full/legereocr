# Arnés de Markdown contra PP-StructureV3 (OmniDocBench, evaluador oficial)

Páginas: las 191 en inglés que hay en local (`benchmark/externos/datos/`, solo investigación, no se redistribuye).
Partición por hash del nombre: `ajuste` (62, donde se afinó) y `prueba` (129, solo confirmar).

1. `analizar.py [--particion X]`: corre Legere una vez por página y guarda el análisis (caché gitignorado).
2. `medir.py legere --variante NOMBRE --particion X`: genera el .md con una función de `variantes.py` y lo mide.
3. `medir.py paddle --carpeta DIR --particion X`: mide los .md de `benchmark/comparativa/paddle_estructura.py`
   (venv `<venv-paddle>`, `--engine onnxruntime`; hacen falta ~14 GB de tope en las páginas grandes).

Salidas: `resultados/*.json` (solo cifras). Números y conclusiones: `RESULTADOS.md`.

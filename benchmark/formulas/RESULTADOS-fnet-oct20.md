# FormulaNet: costo de CPU por fórmula (20-oct-2026)

Alcance: E0, H1, H2, H3 y las tres pruebas previas a integrar por defecto (identidad en las 88 mayores, RAM por
separado, banco de página). Sin probar: INT8 de las MatMul del paso (no probada).
Todos los tiempos son «con carga» (máquina con carga ajena; 4 hilos de ORT). Solo valen las razones
intercaladas, no los segundos.

Banco: UniMER-Test (Apache-2.0), 150 imágenes por subconjunto (spe, cpe, sce, hwe) = 600, espaciadas; modelo plus-M,
720 MB. Reproducir: `medir_fnet_lotes.py` (muestra de `paddle_unimer.py muestra --por-subconjunto 150`).

## E0 (200 recortes, 50 por subconjunto)

| Medida | Resultado |
|---|---|
| (a) tiempo vs pasos | lineal: t = 0.060 s × pasos + 0.30 s (r = 0.986); 0.30 s fijos (codificador) y ~60 ms por paso con carga (~15 ms en una prueba sin carga). Casi sin término cuadrático. Tokens: p0 2, p25 23, mediana 68, p75 244, máx 2106 (lazos degenerados que no emiten EOS). |
| (a) por paso, por tramo | 0-40 pasos 129 ms/paso (el codificador pesa), 40-80: 80, 80-160: 61, 160-320: 59, >320: 57 |
| (b) N=4 / 8 / 16 por llamada, agrupadas por largo real | razón de tiempo 0.56 / **0.35** / 0.40; LaTeX idéntico a N=1 en las ~300 filas comparadas (0 distintas) |
| (c) perfil ORT de una fórmula (26 pasos) | tiempo de núcleos fuera del `Loop` y el codificador (~1480 ms de cuerpo): MatMul 40 %; Reshape+Concat+Slice+Squeeze+If+Identity+Shape+Cast 47 %. Se ejecutan ~1100 nodos por paso. Sobre el total de eventos: MatMul 17 %, Conv (codificador) 9 % |

Lectura: la predicción se cumple a medias. El costo por paso es casi constante y no depende del largo, y el 47 % del
cuerpo es despacho/manejo de formas, no cálculo; pero las MatMul son 40 % y con N=16 el cómputo ya pesa (0.40 > 0.35).

## H1: `reconocer_lote` (lote 8, agrupado por área del recorte)

PaddleX apila las imágenes en orden de llegada (`ToBatch`) y hace una sola llamada con el `batch_size` del pipeline
(1 por defecto): no agrupa por tamaño ni quita filas terminadas; el post-proceso corta por EOS.
Aquí: se ordenan por área del recorte (correlación de rango con los pasos: 0.80; aspecto 0.59; tinta 0.64) y se llama en
grupos de 8. Cada fila se corta en su primer EOS: LaTeX idéntico (filas independientes, sin atención entre filas).

Intercalado, bloques de 16 (`fnet_h1_bloques.jsonl`), 416 imágenes (las de menor área; se cortó la corrida por tiempo):
**0 LaTeX distintos**, razón de tiempo lote/una a una **0.69 [0.64, 0.76]** (con carga). Menos que el 0.35 de E0 porque
el área ordena peor que el largo real y las filas cortas esperan a la más larga del lote (pasos útiles 34 496 vs 80 904
con relleno a N=8). RAM: pico del proceso 4.7 GB con N=16 frente a 3.4 GB con N=1 (incluye los 720 MB del modelo).
Veredicto: adoptado (identidad + IC95 por debajo de 0.9).

## H2: quitar Identity y código muerto del grafo

`grafo_fnet.optimizar`: 6948 → 5170 nodos (1655 Identity, 123 muertos); primer intento con alias globales se rompió
(los subgrafos reusan nombres de afuera: hay que resolver alias por ámbito). Corregido: salida idéntica, razón 0.98 en
8 fórmulas intercaladas (ruido). **Refutado**: ORT ya despacha las Identity casi gratis; el costo está en los ~1100 nodos
de formas por paso, que dependen de formas dinámicas y no se pliegan.

## H3: generación fuera del grafo, lotes dinámicos

`grafo_fnet.dividir` corta el `.onnx` oficial en codificador + paso (el cuerpo del `Loop`, con sus pesos como
`Constant`; 166 variables libres: 165 pesos + la memoria del codificador). Se repite el paso desde Python y, cuando una
fila emite EOS, se sueltan sus filas de todas las variables con eje de lote. Caché `derivados/` junto al modelo (clave:
sha256 del `.onnx` fuente, que además ya está fijado); `LEGERE_FNET_BUCLE=1` vuelve al grafo original.
- Sin lotes (N=1) el paso dividido cuesta lo mismo que el `Loop` (razón 1.01): el `Loop` no era el problema.
- Prototipo, lote estático de 8 (orig.) vs dinámico, 104 fórmulas en 13 bloques: 0 distintas, razón total 0.59, media por
  bloque **0.77 [0.67, 0.90]** (con carga). Se suman al 0.69 de H1.
- IOBinding con búferes reservados: no se hizo (los K/V cambian de forma por `Concat` dentro del grafo; reservarlos exige
  reescribir la atención, es otro grafo).
- INT8 de las MatMul: no se probó (falta de turnos).

### H3 final (cambio por defecto vs el `Loop` original, una a una)
512 imágenes (las de menor área; las de mayor área son lazos de hasta 2106 pasos, demasiado lentas para repetir),
bloques de 16 intercalados, base = grafo original con el `Loop`, una a una; variante = grafo dividido + `reconocer_lote`
(lote 8 + soltar filas terminadas): **0 LaTeX distintos de 512**, razón de tiempo **0.545 [0.51, 0.58]** (media por
bloque; total 0.529; con carga). Pico del proceso 4.25 GB con los dos modelos cargados a la vez (la base y la variante).
Veredicto: **adoptado por defecto** (idéntico y IC95 muy por debajo de 0.9); `LEGERE_FNET_BUCLE=1` vuelve al original.
Reproducir: `medir_fnet_lotes.py --base-bucle --max-imagenes 512 ...`; bloques en `resultados/fnet_h3_bloques.jsonl`.
Pico del proceso: ver «Pruebas previas a integrar» (el 4.25 GB tenía los dos modelos a la vez y no sirve).

### Pruebas previas a integrar por defecto (21-oct, `fnet_proceso.py`, `e2e_fnet.py`)
Cada lado en su proceso, bajo `con_tope.py --gb 8`, plus-M, 4 hilos, con carga. Brutos en `resultados/fnet2_*.jsonl`.
1. **Identidad en las 88 de mayor área** (lazos de hasta 2106 pasos; el LaTeX más largo, 5102 caracteres): Loop original
   una a una contra grafo dividido + `reconocer_lote` (lote 8): **0 distintas de 88, byte a byte**. Tiempo 2595 s → 977 s
   (razón 0.376, con carga, un solo pase por lado: sin IC).
2. **RAM por separado**, mismas 128 imágenes intercaladas (una de cada 4 en orden de área), un proceso por variante:
   pico del trabajo (`con_tope`, memoria comprometida, incluye el modelo de 720 MB y las 600 imágenes decodificadas)
   Loop **3.38 GB**, variante **3.57 GB**: razón **1.056** (< 1.15). No hace falta medir el lote 4: **lote 8 por defecto**.
   Mismas 128: 0 distintas, tiempo 779 s → 450 s (0.577). En las 88 largas los picos fueron 3.38 y 3.57 GB.
3. **Banco de página** (OmniDocBench, 55 páginas = 40 con fórmula aisladas + 15 de control; V3 + plus-M, perfil
   `maximo`; una pasada de OCR por página y las fórmulas con cada variante sobre copias de la misma página; evaluador
   oficial, ED; CDM no está instalado aquí). 221 fórmulas leídas, **0 LaTeX distintos**; Markdown idéntico, por tanto
   métricas idénticas al último dígito: fórmula 0.1328, texto 0.1413, orden 0.1118 en ambas (no hay diferencia que
   probar: misma salida). Tiempo de fórmulas 1114 s → 860 s (0.77; páginas con pocas fórmulas por página, el lote rinde menos).
   Nota: la cifra 0.123 de la comparativa es otra selección de páginas (26 que Paddle terminó); aquí son las 55.
   Reproducir: `fnet_proceso.py --lado bucle|var --conjunto largas|ram128`, `e2e_fnet.py` y `e2e_fnet_evaluar.py`
   (con `--datos` = copia de OmniDocBench fuera del repo). Los campos `pico_*` de las líneas «resumen» de los jsonl
   salen en 0 (fallo del contador propio); vale el pico de `con_tope`.
Veredicto: las tres pruebas se cumplen; la variante queda lista para integrarse por defecto con lote 8.

## Qué cambió en el código
Llamador: `legereocr/formulas/__init__.py::extraer_formulas` (lee todas las regiones de la página con `reconocer_lote`
si el reconocedor lo tiene; Pix2Text sigue una a una). Resto: `formulanet.py`, `grafo_fnet.py`.

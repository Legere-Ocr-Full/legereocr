# Tablas contra bancos públicos (TEDS) — línea base de Legere

Medición de oct 2026 del módulo `legereocr/tablas/` contra conjuntos públicos con verdad de
estructura y contenido, con las métricas estándar de la literatura. Es la contrapartida
EXTERNA de `benchmark/tablas/medir.py` (cell-F1 sintético 0.9939), que no puede detectar el
sobreajuste a nuestras propias plantillas.

## Conjuntos

Todo se descargó a la carpeta local de datos (`<descargas>\`)
("found no threats") y solo se LEYÓ como datos (parquet/JSON/imágenes) con `python -I`. Los
datos NO se versionan.

| Banco | Fuente | Licencia | Contenido | sha256 / md5 del archivo usado |
|---|---|---|---|---|
| `fintabnet` | FinTabNet (IBM), partición test, vía `docling-project/FinTabNet_OTSL` | CDLA-Permissive-1.0 en el origen IBM; la copia OTSL declara su propia licencia: confirmar antes de redistribuir | informes anuales financieros en PDF, tablas ruled/unruled, texto nativo (sin escaneo) | `fa4e457e3abe55eb…9e734` (test-00000.parquet) |
| `pubtabnet` | PubTabNet (IBM), partición val, vía `docling-project/PubTabNet_OTSL` | CDLA-Permissive-1.0 (datos) | tablas de artículos científicos (PubMed), imágenes de baja resolución | `cfb5068112537e0f…bd4` (val.parquet) |
| `pubtabnet_escaneo` | las mismas tablas, degradadas por `preparar._degradar` | idem | escaneo SIMULADO: fondo gris, ruido, desenfoque, JPEG 60-85, giro ±1° | derivado determinista |
| `tabrecset` | TabRecSet (figshare, Sci. Data), `cropped.zip`, partición val | CC BY 4.0 (publicación) | FOTOS reales de tablas en exteriores/sedes, bilingüe; se usan solo las de texto latino | md5 `cropped.md5`; sha256 `750F8843…E3AF` |

**No hay un banco público en español** con estructura de tabla y contenido que pudiéramos
verificar (los conjuntos de tablas documentales son en inglés o chino). El texto latino de
TabRecSet y FinTabNet ejercita el alfabeto del reconocedor (que es multilingüe latino) pero no
la tipografía del español legal. Esa cobertura sigue dependiendo del corpus real (piloto
abajo).

## Protocolo

Script reproducible: `benchmark/tablas/externos/` (`preparar.py` → muestras; `medir_externos.py`
→ TEDS; `teds.py` → métrica propia, probada contra una referencia ingenua en
`tests/test_teds_externos.py`).

```powershell
python -I -X utf8 benchmark\tablas\externos\preparar.py todos --n 240
python -I -X utf8 benchmark\tablas\externos\medir_externos.py --bancos fintabnet pubtabnet pubtabnet_escaneo tabrecset `
    --particion prueba --modo region --escala auto --perfil maximo --salida r.jsonl
```

* Muestras de 240 por banco con semilla 20261017. Partición por `sha1(nombre)`: 1 de cada 4 =
  desarrollo (se mira para decidir cambios), el resto = prueba. **Se reporta solo prueba**
  (60 tablas por banco tras filtrar tablas triviales de menos de 4 celdas).
* `--modo region`: la imagen ES la tabla (se mide estructura + texto, no la detección del
  layout, que en recortes aislados falla por diseño). El modo `pipeline` (layout detecta la
  región) da TEDS 0 en FinTabNet por esa razón y no es una medida válida con recortes.
* `--escala auto`: x2 si el lado mayor es < 1100 px. Los recortes de 72 dpi dan OCR basura sin
  esto; con él la mejora fue de +0.33 TEDS en una muestra pequeña de FinTabNet.
* TEDS y TEDS-struct (Zhong et al. 2020): árbol `table>tbody>tr>td` con colspan/rowspan,
  distancia de edición de árboles Zhang-Shasha, coste de renombrado de hoja = distancia de
  Levenshtein normalizada. Desviaciones respecto de la implementación oficial: implementación
  propia (no `apted`), sin `<thead>` (todas las filas en `tbody`, igual para predicción y
  verdad), formato en línea (`b`, `i`, `sup`…) eliminado de la verdad. GriTS no se midió.

## Resultados de Legere (partición prueba, perfil `maximo`)

| Banco | n | TEDS | TEDS-struct | detectadas | dudosas |
|---|---|---|---|---|---|
| fintabnet | 60 | 0.817 | 0.906 | 100 % | 47 % |
| pubtabnet | 60 | 0.895 | 0.955 | 100 % | 25 % |
| pubtabnet_escaneo | 60 | 0.539 | 0.809 | 100 % | 45 % |
| tabrecset (fotos) | 60 | 0.584 | 0.704 | 98 % | 47 % |

Los números son la línea base de ANTES de los cambios de esta iteración a tablas: la corrección de
filas de título (T06) y el rescate de dígitos sueltos no se midieron aquí por separado (no
alteran estas muestras de forma apreciable: el rescate está en la detección, no en tablas).

## Comparación con lo publicado

| Fuente | Banco | TEDS | Nota |
|---|---|---|---|
| TableFormer (Nassar et al., arXiv 2203.01017) | PubTabNet val | 98.5 simple / 95.0 compleja / 96.75 total | modelo entrenado con PubTabNet, texto del GT incluido |
| EDD (Zhong et al., arXiv 1911.10683) | PubTabNet val | 91.1 / 88.7 / 89.9 | línea base original de PubTabNet |
| GTE (Zheng et al.) | PubTabNet | ~93.0 | cifra citada, no reverificada |
| TableFormer | FinTabNet | ~96.8 | cifra citada, no reverificada |
| **Legere (SLANet-plus + PP-OCRv5 + líneas + consenso)** | PubTabNet val (muestra 60) | **89.5** | sin entrenar con ese banco |

Lectura honesta: Legere queda en el nivel de EDD en PubTabNet y 5-7 puntos por debajo de
TableFormer, que sí se entrenó con ese banco. La comparación no es de manzanas con manzanas:
muestra pequeña (60 tablas, intervalo de confianza de varios puntos), TEDS propio, OCR propio
frente a texto de verdad inyectado en los modelos publicados.

## Fallos dominantes (partición desarrollo)

1. **Texto a 72 dpi** (FinTabNet, PubTabNet): recortes diminutos; el x2 de `--escala auto`
   arregla gran parte. Recomendación para otras áreas: reescalado automático de entradas de
   baja DPI en `pre/` o `api` (no es mío tocarlo aquí).
2. **SLANet cuenta columnas de más** en tablas sin rejillas (FinTabNet sin líneas): baja
   TEDS-struct y dispara `dudosa`.
3. **Fotos** (TabRecSet): perspectiva y curvatura rompen líneas y estructura; las tablas
   desbordan la geometría que SLANet espera. Se ataca con el preprocesado de fotos (otro proceso).
4. **Escaneo simulado**: la degradación pierde ~35 puntos de TEDS frente al original, casi todo
   por el OCR de texto pequeño y borroso, no por la estructura (TEDS-struct 0.81).
5. En el camino `pipeline` de fotos hubo un `ZeroDivisionError` en la primera llamada (no está
   en `tablas/`; el ejecutor reintenta una vez). Para quien mantiene `api.py`/`pre/`.

## Qué NO entró en esta iteración

Ninguna mejora dirigida a estos fallos (SLANet sobre-cuenta columnas, OCR a 72 dpi): requieren
reentreno o preprocesado de otra área, y no se encontró un ajuste local que subiera las
muestras externas sin riesgo para el cell-F1 sintético. Quedan medidos para la siguiente iteración.

## Piloto con documentos reales

Ver el informe de la iteración. Solo conteos, sin contenido: `benchmark/tablas/piloto_reales.py` (no publicado).

## Iteración de cierre de la brecha de estructura contra Paddle v2 (18-oct-2026)

Mismas 60 tablas por banco (primeras 60 de `prueba`), mismo `teds.py`, perfil `maximo`. Resultados por tabla en
`benchmark/validacion/tablas-v2/` (no publicado; gitignorado). Script de cada variante: `benchmark/tablas/externos/variante.sh`;
estructura sola (sin OCR): `benchmark/tablas/externos/estructura_cruda.py`.

### Causas (diagnóstico tabla por tabla)

1. **La estructura de Paddle v2 sale ENTERA de los tokens de SLANeXt** (`pipeline_v2.py`: `table_structure_result`
   = `pred["structure"]`); el RT-DETR de celdas y el KMeans solo reparten el TEXTO en las celdas
   (`table_recognition_post_processing_v2.py`). Por eso su TEDS-struct en escaneo (0.929) es el techo de SLANeXt, no del
   post-proceso.
2. **SLANet-plus es frágil al escaneo degradado.** Solo el modelo, sobre la imagen original: escaneo 0.834 contra 0.952 de
   SLANeXt wired (20 de 60 tablas donde SLANeXt gana por >0.1; SLANet-plus gana 4). En ellas SLANet-plus trunca o funde
   filas (p. ej. 29 filas verdaderas -> 1; 12 -> 3). En el resto de bancos son equivalentes (pubtabnet 0.971 vs 0.972) o
   SLANet-plus es mejor (FinTabNet 0.902 vs 0.848).
3. **Artefacto del arnés (corregido):** en `--modo region` la orientación de PÁGINA giraba recortes de tablas y descuadraba
   la caja (colapsos de 1 fila). Ahora `--modo region` no gira (`--con-giro` lo restituye): escaneo 0.778 -> 0.794.
4. **Reducción con aliasing:** `EstructuraSLANet._preprocesar` reducía con bilineal (recortes del preprocesado llegan a
   x3-x6 sobre 488). Con `INTER_AREA` al reducir: escaneo +0.013 struct, sin pérdidas medibles. ADOPTADO.
5. **El consenso de líneas pierde en fotos reales:** sin consenso, TabRecSet sube a 0.600/0.724 (de 0.544/0.669). Se
   mantiene (la ganancia del consenso es en pliegos ruleados reales, no medibles aquí; ver RESULTADOS-CONSENSO.md).

### Variantes (TEDS / TEDS-struct, 60 tablas por banco)

| Variante | fintabnet | pubtabnet | pubtabnet_escaneo | tabrecset |
|---|---|---|---|---|
| Legere base (sin giro falso) | 0.802 / 0.902 | 0.907 / 0.968 | 0.531 / 0.794 | 0.544 / 0.669 |
| **Legere con INTER_AREA (defecto nuevo)** | 0.804 / 0.903 | 0.907 / 0.965 | 0.540 / 0.807 | 0.550 / 0.669 |
| sin consenso (`LEGERE_TABLAS_CONSENSO=0`) | 0.802 / 0.902 | 0.907 / 0.968 | 0.531 / 0.794 | 0.600 / 0.724 |
| SLANet-plus sobre variantes del recorte si dudosa (x0.7, x1.5, fondo normalizado) | 0.787 / 0.891 | 0.888 / 0.955 | 0.518 / 0.793 | 0.533 / 0.668 |
| `xl` con las cajas de SLANeXt (descartado) | 0.239 / 0.437 | 0.275 / 0.561 | 0.235 / 0.527 | 0.374 / 0.526 |
| `xl` = SLANeXt + RT-DETR celdas, clasificador (opt-in) | 0.825 / 0.922 | 0.904 / 0.963 | 0.540 / 0.807 | 0.554 / 0.670 |
| Paddle v2 (SLANeXt + RT-DETR + KMeans) | 0.663 / 0.860 | 0.736 / 0.963 | 0.530 / 0.929 | 0.456 / 0.660 |
| Paddle StructureV3 | 0.621 / 0.744 | 0.896 / 0.975 | 0.577 / 0.933 | 0.315 / 0.395 |

Solo estructura, sin OCR (TEDS-struct): SLANet-plus 0.902 / 0.971 / 0.834 / 0.774; SLANeXt wired 0.848 / 0.972 / 0.952 /
0.754; SLANeXt wireless 0.859 / 0.973 / 0.928 / 0.776; oráculo de los tres 0.940 / 0.981 / 0.970 / 0.843. Un selector por
confianza de tokens de SLANet-plus (< 0.99 -> SLANeXt) da 0.872 / 0.975 / 0.928 / 0.800: sube escaneo y pierde en FinTabNet.

Tiempo y RAM por tabla (todo el pipeline, máquina compartida): defecto 1.2-1.9 s y 1.45 GB de pico; `xl` 2.0-4.0 s y 3.1 GB.
SLANeXt solo: 0.9-1.9 s por tabla contra 0.06-0.16 s de SLANet-plus. Cell-F1 sintético (`medir.py`): 0.9939, sin cambio.

### Por qué SLANeXt no entra por defecto

* **Sus cajas de celda no sirven para repartir texto** (el modelo no se entrenó para ubicar: TEDS con contenido cae a
  0.24-0.37). Paddle usa el RT-DETR de celdas por eso. Con RT-DETR el emparejado por orden exige igual número de cajas
  y celdas: coincide en 24/60 (pubtabnet), 16/60 (FinTabNet), 21/60 (TabRecSet) y **0/60 en el escaneo**, justo donde SLANeXt
  ganaba (el detector de celdas pierde ~19-45 celdas sobre el escaneo degradado; Paddle lo resuelve con el KMeans sobre
  cajas OCR, no portado). Cuando no cuadra, `xl` cae a SLANet-plus: por eso el escaneo queda idéntico.
* Ganancia medible solo en FinTabNet (+0.021 TEDS, +0.019 struct) a 2x el tiempo y 2x la RAM: no paga el costo.
* Clasificador wired/wireless (PP-LCNet, 7 MB): 20/20 `all-line` de TabRecSet -> wired, pero solo 14/24 `no-line` ->
  wireless y ruidoso en escaneos (36/60 wired en escaneo de tablas sin reglas): sirve de voto, no de decisión.

### Licencias y procedencia de los modelos nuevos (`motores/descarga.py`, todos opcionales y fuera de la descarga por defecto)

SLANeXt_wired / SLANeXt_wireless (367 743 373 B), PP-LCNet_x1_0_table_cls (6 777 817 B),
RT-DETR-L_wired / wireless_table_cell_det (129 353 461 B): ONNX oficiales de PaddlePaddle en Hugging Face
(`PaddlePaddle/<nombre>_onnx`), licencia **apache-2.0** declarada en cada model card, commit y sha256 (OID LFS) fijados en
código y verificados al cargar. Descarga: `python -m legereocr.motores.descarga tabla_slanext_wired tabla_celdas_wired`.

## Iteración 2: reparto del texto en las celdas de SLANeXt (18-oct-2026)

Código: `legereocr/tablas/conciliacion.py`. Mismas 60 tablas por banco, perfil `maximo`, pipeline completo
(`variante.sh xl_geo LEGERE_TABLAS_ESTRUCTURA=xl`). Cell-F1 sintético (`medir.py`): 0.9939, sin cambio.

### Hallazgos

1. **El RT-DETR de celdas casi no detecta en el escaneo**: devuelve 1-16 cajas (a veces UNA caja del tamaño de la tabla)
   donde SLANeXt emite 11-170 `td`. Por eso Paddle cae en su rama de último recurso (KMeans de todas las cajas de texto).
2. **Port de Paddle** (`cells_det_results_reprocessing` + KMeans en numpy; modo `LEGERE_TABLAS_XL_CELDAS=paddle`): cumple
   la estructura (struct 0.925 en escaneo) pero reparte mal el texto: TEDS 0.325-0.435 en escaneo, 0.52 en FinTabNet.
   KMeans sobre centros de palabra no reproduce una cuadrícula. Se conserva solo como opción medida.
3. **Mejora propia, `rejilla_por_geometria` (defecto de `xl`)**: la rejilla LÓGICA de SLANeXt (filas, columnas, spans) se
   ajusta al texto: canales entre columnas = huecos del perfil de cobertura de las cajas de palabra (tolerancia
   progresiva 0-20 % para encabezados con colspan); saltos entre filas = los mayores entre líneas de texto. La caja de
   cada celda es la unión de las bandas de su span. No usa el RT-DETR (no se carga: -129 MB y -0.4 GB de pico).
   Si el texto no muestra tantos canales, cae a SLANet-plus.

### Resultado (TEDS / TEDS-struct, pipeline completo)

| Banco | Legere defecto | Legere `xl` (geometría) | Paddle v2 | StructureV3 |
|---|---|---|---|---|
| fintabnet | 0.804 / 0.903 | 0.762 / 0.891 | 0.663 / 0.860 | 0.621 / 0.744 |
| pubtabnet | 0.907 / 0.965 | 0.898 / 0.973 | 0.736 / 0.963 | 0.896 / 0.975 |
| pubtabnet_escaneo | 0.540 / 0.807 | **0.688 / 0.948** | 0.530 / 0.929 | 0.577 / 0.933 |
| tabrecset | 0.550 / 0.669 | 0.520 / 0.638 | 0.456 / 0.660 | 0.315 / 0.395 |

Costo por tabla (pipeline entero): defecto 1.7-2.7 s y 1.66 GB de pico; `xl` 2.3-3.4 s y 2.02 GB (antes 3.1 GB con RT-DETR).

### Decisión

Defecto SIN cambio: `xl` pierde 0.03-0.04 TEDS en FinTabNet y TabRecSet. Gana +0.148 TEDS y +0.141 struct en escaneo
degradado y supera a Paddle v2 y StructureV3 en TEDS y struct. Selectores probados sin éxito (sobre 4 bancos): dudosa del
consenso, confianza de tokens de SLANet-plus (< 0.98/0.99), desacuerdo de filas/dimensiones con SLANeXt, nitidez del
recorte; ninguno sube el escaneo sin perder en los demás (mejor mezcla escaneo 0.669 con FinTabNet 0.774). Recomendación:
`LEGERE_TABLAS_ESTRUCTURA=xl` para lotes que se sabe son escaneos de baja calidad. Pendiente: selector por calidad de
imagen medida de verdad (el diagnóstico de `pre/`), o votación SLANet-plus/SLANeXt con el consenso de líneas.

## Tablas dentro de la página (OmniDocBench, 18-oct-2026)

Arnés: `benchmark/tablas_pagina/` (`correr_tp.py`, `evaluar.py`, `descomponer.py`, `oraculo.py`, `falsas_reales.py` (no publicado)); evaluador
oficial de OmniDocBench sobre las páginas en inglés de `benchmark/markdown` (ajuste 62 págs y 15 tablas; prueba 129 págs y
43 tablas). Perfil `maximo`. Solo se elige en ajuste y se confirma una vez en prueba.

### Descomposición de la brecha (prueba, TEDS / TEDS-estructura: Legere 38.1 / 43.0, PP-StructureV3 47.7 / 58.2)

Las 43 tablas de verdad por cómo las recorta el detector S (IoU de la caja de Legere con la de la verdad):

| Recorte de Legere (S) | tablas | TEDS Legere | TEDS Paddle | aporte a la brecha de 9.6 |
|---|---|---|---|---|
| bien recortada (IoU >= 0.7) | 19 | 82.2 | 66.5 | -6.9 (Legere gana) |
| mal recortada (0.1-0.7) | 7 | 9.7 | 27.9 | +3.0 |
| no detectada (< 0.1) | 17 | 0.6 | 34.8 | +13.5 |

Toda la brecha es de detección: donde S encuentra la tabla, Legere supera a Paddle. Oráculo (la caja de la verdad en lugar del
detector, mismo SLANet y mismo OCR): TEDS 68.6 / estructura 80.5, así que detectar y recortar cuestan 30.5 puntos; lo que queda
(100 - 68.6) son 19.5 de estructura y 11.9 de texto de celda. En ajuste la brecha (62.2 contra 69.0) es de 2 tablas mal recortadas
(+6.6); las 12 bien recortadas empatan (76.4 contra 76.7).

### Detector de región (ajuste: TEDS / estructura, falsas tablas en las 49 págs sin tabla, cell-F1 sintético de `medir.py`)

| Detector | TEDS / estr. | falsas (págs) | cell-F1 | tablas s/pág | total s/pág (OCR+tablas) | pico RAM |
|---|---|---|---|---|---|---|
| S (defecto anterior) | 62.2 / 67.7 | 4 (4) | 0.9939 | 0.3-0.5 | 1.34 | 1.15 GB |
| L (PP-DocLayout_plus-L) | 65.1 / 69.7 | 5 (4) | 0.9916 | 1.0 | 2.21 | 1.27 GB |
| **V3 (PP-DocLayoutV3)** | **67.2 / 72.5** | **1 (1)** | 0.9932 | 1.2-1.6 | 2.78 | 1.46 GB |
| S ∪ L | 65.1 / 69.7 | 7 (6) | 0.9916 | 1.2 | | |
| S ∪ V3 | 67.2 / 72.5 | 4 (4) | | 1.9 | | |

Con 15 tablas, ajuste discrimina poco (S ya encuentra casi todas); V3 gana en TEDS y es el que menos falsas mete. Las tablas de
la unión con S solo añaden falsas. Los 4 bancos (modo `region`, la imagen ES la tabla) no pasan por el detector: no se mueven.
Confirmación única en prueba: **V3 63.8 / 75.5** contra S 38.1 / 43.0 y PP-StructureV3 47.7 / 58.2; tablas de verdad no detectadas
17 -> 4, falsas 4 -> 1 en 108 págs sin tabla; la etapa de tablas pasa de 0.29 a 1.19 s/pág.
En documentos reales (75 págs de la muestra, solo conteos, sin verdad): S 98 tablas, V3 127 (28 que S no ve, 13 de ellas
dudosas), L 136, S ∪ L 137; sin etiquetas no se puede decir cuántas de las añadidas son verdaderas.

### Selector de estructura `xl` (`LEGERE_TABLAS_ESTRUCTURA=auto`)

Regla: `xl` (SLANeXt + rejilla ajustada al texto) si el fondo del papel del recorte no es blanco puro; `slanet` si lo es
(`tablas/fondo.py`: mediana por bloques de 24 px del percentil 90 del gris, umbral 254). Salió de buscar reglas sobre el
diagnóstico de `pre/` (brillo, contraste de tinta, nitidez, ruido, sombra, confianza del OCR) y la `dudosa` del consenso con los
4 bancos en desarrollo: la mejor regla de `pre/` (`brillo_medio < 245` y `contraste_tinta > 125`: 0.761) depende de cuánta tinta
tenga la tabla y se descartó por frágil; el fondo del papel no. Ningún selector por la `dudosa` del consenso entró entre las mejores.

TEDS / TEDS-estructura, media de los 4 bancos (60 tablas por banco en prueba):

| | defecto | xl siempre | **auto** | oráculo por tabla |
|---|---|---|---|---|
| desarrollo (229) | 0.704 / 0.848 | 0.737 / 0.893 | 0.754 / 0.897 | 0.791 |
| prueba (240) | 0.700 / 0.836 | 0.717 / 0.862 | 0.725 / 0.864 | 0.768 |

Por banco en prueba (defecto / xl / auto): fintabnet .804 / .761 / .804; pubtabnet .906 / .898 / .899; escaneo .540 / .688 / .678;
tabrecset .549 / .519 / .520. Auto contra defecto: +0.025 (IC95 bootstrap +0.005 a +0.045), +0.138 en escaneo, -0.007 en pubtabnet,
-0.029 en tabrecset (no significativo; en desarrollo fue +0.029). En OmniDocBench las páginas son blancas: `auto` no cambia nada
(V3 63.8 igual), mientras que `xl` forzado baja (ajuste: S 62.2 -> 62.1, V3 67.2 -> 58.2).

### Decisión

* **V3 es el detector de región por defecto de las tablas en `equilibrado` y `maximo`** (`LEGERE_TABLAS_LAYOUT`; `minimo` sigue con S;
  sin el ONNX de V3 se usa S). Mejora de 25.7 puntos de TEDS y 32.5 de estructura, menos falsas, a cambio de +0.9 s/pág y +0.3 GB
  solo cuando se piden tablas. Las figuras y el PDF transcrito siguen con S. La compuerta de OCR del 18-oct (CER GT, XFUND, 13 casos)
  no usa tablas; cell-F1 sintético 0.9939 -> 0.9932 (una tabla sin borde).
* **L** queda registrado como `layout_l` (catálogo, sha256 fijado, HTTPS, opcional): `LEGERE_TABLAS_LAYOUT=l` o `s+l`. No aporta sobre V3.
* **`auto`** queda como opción (`LEGERE_TABLAS_ESTRUCTURA=auto`, recomendada para lotes de escaneos): la ganancia es de escaneo
  SIMULADO y no hay tablas reales con verdad que la confirmen; cuesta SLANeXt (368 MB) y +0.4 GB solo en las tablas de fondo no blanco.

### V3 compartido y revisión (18-oct-2026)

* **Una sola pasada de V3 por página** (`motores/layout_v3.py`: sesión con candado, caché por contenido de la imagen y un solo vuelo entre hilos): orden, tablas y Markdown leen las mismas filas. Ruta de estructura (24 págs de ajuste, `benchmark/tablas_pagina/medir_v3_compartido.py` (no publicado)): inferencias de V3 36 -> 25 (una por página), pico 1.83 -> 1.70 GB, unos 0.7 s/pág menos con la máquina cargada (cada inferencia ~1.6 s ahí; los s/pág totales de esa corrida variaron 10-12 s por otros procesos). OCR plano igual (11 inferencias, 1.69 -> 1.68 GB).
* **Word/Excel (arnés `benchmark/word_excel/correr.py`, sin `--reutilizar`)**: con V3 el grupo real empeoró (CER 0.130 -> 0.135, tipadas 95.06 -> 94.81; por doc: un texto real 0.114 -> 0.166, un registro 0 -> 0.026 y pos p90 20 -> 63, una foto de tabla 100 -> 92.9 tipadas). Causa: V3 añade regiones de tabla que la maqueta pinta peor. Se revierte a S para Word/Excel/PDF (`layout="s"` en esa ruta); con S las corridas coinciden exactamente (0 métricas distintas). V3 sigue por defecto en `analizar`/estructura.
* **Revisión a ojo de las 28 tablas reales que V3 ve y S no (75 págs; recortes fuera del repo, solo conteos)**: 25 verdaderas, 2 falsas (formularios con casillas), 1 dudosa. De las 13 que el consenso marca `dudosa`, 11 son verdaderas: la marca no sirve como filtro de falsas.

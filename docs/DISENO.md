# Diseño de LegereOCR

Este documento describe cómo está construido LegereOCR y por qué se tomaron las decisiones técnicas que importan:
arquitectura, ejecución adaptativa, mejora de imagen, salidas estructuradas, capa relacional y decisiones verificadas
(modelos, ONNX Runtime, PDF, modelo de lenguaje, orden de lectura). Describe lo que el código hace hoy. Las variables
de entorno están en [CONFIGURACION.md](CONFIGURACION.md); la API en inglés, en [API-EN.md](API-EN.md); las
mediciones, en [COMPARATIVA-PADDLEOCR.md](COMPARATIVA-PADDLEOCR.md).

## 1. Principios

1. **Modelos ajenos, pipeline propio.** No se entrenan redes: se sirven las mejores abiertas (PP-OCRv5 y PP-OCRv6 de
   Baidu en ONNX, sin PaddlePaddle) y el valor diferencial está en el pipeline que las rodea.
2. **CPU primero.** Funciona bien sin GPU y con poca RAM. Los aceleradores (OpenVINO, GPU) son opcionales, nunca
   requisito.
3. **Cada etapa es medible.** Nada entra al pipeline por intuición: un cambio de comportamiento se valida con números
   (suite de pruebas más el harness de validación `benchmark/validacion/correr.py`) y, si la calidad baja, se revierte.
4. **Núcleo puro, dominio opt-in.** `Legere()` da el mismo resultado exista o no un paquete de dominio. Un modelo de
   lenguaje o un diccionario de dominio entra solo por `dominio=`, `lm_ruta=` o `LEGERE_LM`. `import legereocr` no
   carga `legereocr.dominios`.
5. **Una sola fuente de verdad.** El resultado canónico (`Documento` → `Pagina` → `Linea` → `Palabra`, en
   `legereocr/tipos.py`) alimenta todas las salidas. `tipos.py` es un contrato congelado: se añaden campos
   opcionales, no se rompen los existentes.
6. **Imagen limpia, intacta.** Una página limpia sale del preprocesado sin tocarse (excepción medida: la letra de
   menos de 18 px se amplía).
7. **Dependencias mínimas:** `onnxruntime`, `onnx`, `numpy`, `opencv-python-headless`, `pypdfium2`, `pikepdf`,
   `pillow`, `py-cpuinfo` y `rapidfuzz`. Nada de PyTorch, Paddle ni TensorFlow.

## 2. Arquitectura

```
 PDF / imagen
      |
      v
 1. INGESTA          legereocr/ingesta/      PDF (pypdfium2): capa de texto nativa si la hay, render por
                                             página al DPI que pide la letra; imágenes con tope de píxeles
      v
 2. PREPROCESADO     legereocr/pre/          diagnóstico por métricas -> receta de corrección -> orientación
                                             y deskew; solo actúa donde el diagnóstico lo pide
      v
 3. DETECCIÓN        legereocr/motores/      DBNet (PP-OCRv6 tiny por defecto) sobre ONNX Runtime
      v
 4. RECONOCIMIENTO   legereocr/motores/      CTC (rec latino por defecto), lotes por ancho; beam y modelo de
                                             lenguaje solo si se piden (dominio / hotwords)
      v
 5. POSTPROCESO      legereocr/post/         filtro de confianza calibrado, re-OCR selectivo de dudosas, orden
                                             de lectura, fusión de líneas y des-guionado, párrafos, títulos
      v
 6. RELACIONES       legereocr/relaciones/   bloques y pares etiqueta-valor; tablas en legereocr/tablas/
      v
 7. SALIDAS          legereocr/salidas/      texto, layout-texto, Markdown, JSON canónico y semántico, hOCR,
                                             ALTO, PDF buscable/transcrito, Word, Excel, SVG
```

Otros módulos: `api.py` (clase `Legere`, paralelismo por página, ciclo de vida con `cerrar()` / `with`),
`perfiles.py`, `hardware.py`, `paralelo.py` (ejecución adaptativa), `limites.py` (límites de entrada hostil),
`compat/paddle.py` (adaptador con la forma de salida de PaddleOCR), `dominios/` (paquetes enchufables, primero
`es-legal`) y `cli.py`.

### Ejemplo de uso

```python
from legereocr import Legere
from legereocr.salidas import markdown, layout_texto

ocr = Legere()                         # perfil "auto": se adapta al hardware
texto = ocr.texto("documento.pdf")     # texto plano en orden de lectura
doc = ocr.analizar("documento.pdf")    # Documento estructurado
for pagina in doc.paginas:
    for linea in pagina.lineas:        # ya en orden de lectura
        linea.texto, linea.confianza, linea.caja
md = markdown(doc)                     # las salidas son funciones sobre el Documento
```

### Runtime: ONNX Runtime como base, OpenVINO opcional

ONNX Runtime con el proveedor de CPU es el camino por defecto y el que se mide. OpenVINO existe como backend
opcional (extra `rapido`), con su adaptador en `motores/openvino_motor.py`. Los modelos server no fallan en Windows
bajo ONNX, que era la limitación de PaddlePaddle.

### Perfiles

`auto` es el valor por defecto y resuelve uno de los otros tres según el hardware. Los tres perfiles usan el detector
`det_v6_tiny` y el reconocedor latino `rec_latin` en FP32; lo que cambia es el paralelismo y las opciones de
resolución (valores de `perfiles._construir`):

| Perfil | Workers x hilos intra-op | Lote de rec | Límite de lado del detector | Notas |
|---|---|---|---|---|
| `minimo` | 1-2 x 2 | 6 | 960 | RAM total menor a 6 GB; contenedores y lotes masivos |
| `equilibrado` | hasta 3 x 3 | 8 | 960 | lo que elige `auto` desde 6 GB de RAM |
| `maximo` | 3 x 8 | 24 | 1600 | detector por mosaicos y escalada por regiones con compuerta de solape |

`auto` mira la RAM total (umbral de 6 GB): por debajo elige `minimo`, por encima `equilibrado`, y nunca `maximo`,
que se pide explícito. Con `det_v6_tiny`, `equilibrado` iguala la calidad del detector server a 1.8 veces la
velocidad y una cuarta parte de la RAM. El detector server sigue disponible con `det_modelo=`. Los nombres en inglés
(`light`, `balanced`, `accurate`) son equivalentes.

### Re-OCR selectivo

Las líneas con confianza bajo el umbral se recortan de la imagen original a mayor resolución y se reconocen de
nuevo (`_reocr_dudosas` en `api.py`). Solo pagan las líneas dudosas. Los volteos de 180 grados y los re-OCR no se
aplican a ciegas: exigen un margen de mejora (`MARGEN_VOLTEO` 0.05, más 0.08 en la relectura).

### Coordenadas y transformaciones

Las cajas del OCR están en píxeles de la imagen CORREGIDA (rotada, enderezada, redimensionada). El pipeline registra
en cada `Pagina` la cadena de transformaciones (`Transformacion`: rotación 0/90/180/270, `deskew_grados`, `escala`,
`invertible`), que es afín e invertible. Cualquier exportador que necesite el espacio de la imagen original
(por ejemplo el PDF buscable fiel) lleva las cajas de vuelta con esa cadena; ningún exportador recalcula geometría
por su cuenta. Los filtros de píxel (gamma, CLAHE, denoise) no mueven coordenadas.

## 3. Ejecución adaptativa

El mismo paquete debe correr bien en un portátil modesto y aprovechar un servidor grande sin configuración manual.

### Detección de hardware

`hardware.py` detecta al arrancar:

1. **Núcleos físicos y lógicos**, respetando la afinidad del proceso y los límites de cgroup en contenedores.
2. **RAM total y disponible**, con `GlobalMemoryStatusEx` en Windows (sin dependencias extra) y `/proc/meminfo` o
   cgroup en Linux.
3. **Flags de CPU** (AVX2, AVX-512, VNNI) con `py-cpuinfo`. La consulta cuesta del orden de 1.5 s, por lo que se
   resuelve bajo demanda y se cachea.
4. **Proveedores opcionales** de ONNX Runtime, que solo se usan si se piden.

`legere info` imprime el hardware detectado, el perfil que resolvió `auto` y las capacidades disponibles. La decisión
no es silenciosa: siempre se puede ver por qué se eligió un perfil.

### Paralelismo

El OCR de documentos es paralelo por página. La regla es no sobre-suscribir: `workers x hilos_intra_op <= hilos
lógicos`, y el código la impone al construir el perfil.

- **Hilos, no procesos.** `InferenceSession.run()` libera el GIL y las sesiones son seguras entre hilos, así que un
  pool de hilos comparte una sola copia de cada modelo en memoria. Es crítico donde la RAM es la restricción.
- **Hilos intra-op** por sesión: 2 a 8 según el perfil. En redes convolucionales pequeñas más hilos tienen retornos
  decrecientes; es mejor gastarlos en más páginas simultáneas.
- **Lotes de reconocimiento:** los recortes de línea se agrupan por ancho y se infieren en lote.
- **Protección por RAM libre:** si la RAM disponible es baja se reducen los workers (nunca el modelo), para evitar la
  paginación a disco, que destruye el rendimiento más que cualquier otra cosa.
- **OpenCV compite por los mismos núcleos:** cada perfil fija `cv2.setNumThreads` (1 a 4) para que ORT más OpenCV no
  excedan los núcleos físicos.

### Cuantización INT8

INT8 está apagado por defecto en todos los perfiles y solo se activa con `LEGERE_INT8=1`. Se midió: sin ganancia
suficiente frente a FP32 en el hardware de referencia y con un modo de fallo propio (el relleno de los lotes
corrompía líneas cortas). Se conserva como opción para quien quiera medirlo en su máquina.

### Reglas

1. `perfil="auto"` es el valor por defecto; los otros tres son overrides, y todo es forzable por variables
   `LEGERE_*` para depurar (ver [CONFIGURACION.md](CONFIGURACION.md)).
2. Ninguna decisión de auto-ajuste cambia el resultado del OCR: el mismo texto sale en el portátil y en el servidor
   con FP32.
3. La arena de memoria de ORT está apagada en todos los perfiles (`LEGERE_ARENA=1` la enciende; con formas variables
   en el reconocedor crece sin límite y en `maximo` costó 3.3 veces más RAM).

## 4. Mejora de imagen

Una imagen oscura, lavada, borrosa o con iluminación desigual puede pasar de ilegible a casi perfecta con filtros
baratos de OpenCV, pero **el mismo filtro que rescata una imagen mala daña una buena**. Por eso el diseño no es una
cadena fija de filtros sino **diagnóstico, corrección dirigida y verificación**.

### 4.1 Diagnóstico

`pre/diagnostico.py` calcula métricas baratas (milisegundos) sobre la imagen en gris:

| Métrica | Cómo se mide | Qué detecta |
|---|---|---|
| Brillo medio | media del histograma | imagen muy oscura o muy clara |
| Contraste | desviación estándar / contraste de tinta | texto gris sobre fondo gris |
| Nitidez | varianza del Laplaciano | desenfoque |
| Iluminación desigual | fondo estimado (blur grande) frente a fondo plano | sombras de foto, lomo de libro |
| Ruido | imagen frente a mediana 3x3, ruido de fondo | sal y pimienta, grano |
| Inclinación | Hough / proyección de perfiles | skew de fracciones de grado a decenas |
| Orientación | clasificador ONNX diminuto | páginas a 90/180/270 grados |

Cada métrica dispara (o no) su corrección. Una página limpia pasa directa al OCR sin tocarse: cero costo y cero
riesgo de regresión.

### 4.2 Correcciones

Las recetas (`pre/recetas.py`) son funciones puras imagen a imagen, condicionadas a su diagnóstico:

- **Iluminación y contraste:** gamma adaptativa (el valor sale del brillo medido, no es fijo), CLAHE para contraste
  pobre, división por el fondo estimado (flat-field) para sombras y vetas, y estiramiento de niveles por percentiles.
- **Ruido y nitidez:** mediana 3x3 para sal y pimienta sin difuminar bordes, denoise más fuerte solo si el
  diagnóstico lo pide, y un-sharp masking dosificado por la métrica de nitidez.
- **Geometría** (`pre/geometria.py`): rotación gruesa con el clasificador de orientación, deskew fino y rotación sin
  recorte. 2 a 3 grados de inclinación ya degradan el OCR.
- **Binarización (Sauvola):** existe como herramienta condicional. PP-OCR se entrenó con imágenes naturales y a veces
  prefiere gris, así que nunca es paso obligatorio.
- **Casos específicos:** fotos de documentos (`pre/foto.py`), sombra dura, desenfoque, artefactos JPEG, escalado de
  letra pequeña y recuperación de color legible.

### 4.3 Verificación en lazo cerrado

La mejora no se valida a ojo, se conecta con la confianza del propio OCR:

1. **Por línea:** una línea con confianza baja se recorta de la imagen original y se reintenta a mayor resolución
   (re-OCR selectivo).
2. **Por página:** si la confianza de la página queda bajo el umbral, se reintenta con la siguiente receta del
   escalafón.
3. **En el benchmark:** cada técnica entra al repertorio solo si mejora el CER en el subconjunto que le corresponde
   (oscuras, lavadas, sombreadas, ruidosas, giradas) sin regresión en las limpias.

### 4.4 Tamaño, resolución y compresión

Los reconocedores PP-OCR rinden mejor con alturas de línea de unos 32 a 48 px. Eso define la resolución óptima, que no
es "la más alta posible":

- **Imagen enorme:** se reduce (INTER_AREA) hasta que la línea quede en el rango óptimo: menos RAM, inferencia más
  rápida y misma o mejor precisión.
- **Texto diminuto:** se amplía hasta el rango óptimo; subir de ~20 a ~36 px de altura de línea rescata texto
  irreconocible a tamaño original.
- **PDF:** no se redimensiona después, se renderiza directamente al DPI objetivo según la letra de la página.

**Regla dura: el OCR siempre lee píxeles sin pérdida.** La compresión con pérdida crea artefactos de bloque alrededor
de los trazos. Dentro del pipeline se usan arrays en memoria (o PNG/WebP sin pérdida si hay que pasar por disco). La
compresión fuerte es para archivar el resultado, cuando la página ya no se va a re-leer; ahí vive el modo
presentable del PDF buscable (sección 6).

## 5. Salidas estructuradas

El motor produce un resultado canónico y todo lo demás son **vistas derivadas**: exportadores baratos de escribir y
probar que no tocan la inferencia. La imagen entra una sola vez por el pipeline; no hay un "OCR para XML" distinto del
"OCR normal".

| Salida | Función / CLI | Para qué |
|---|---|---|
| Texto plano | `Legere.texto()`, `legere text` | búsqueda, indexación |
| Layout-texto | `salidas.layout_texto()`, `legere layout` | pasarlo a LLM con la geometría preservada |
| Markdown semántico | `salidas.markdown()`, `legere markdown` | LLM: títulos, párrafos, tablas y campos explícitos |
| JSON canónico | `legere ocr` | lo programático; es el contrato |
| JSON semántico | `salidas.estructura()`, `legere structure` | bloques y campos |
| hOCR 1.2 / ALTO v4 | `salidas.hocr()`, `salidas.alto()` | interoperabilidad con visores y archivos |
| PDF buscable / transcrito | `Legere.pdf_buscable()`, `pdf_transcrito()` | PDF que se ve igual pero se busca y se copia |
| Word / Excel | `Legere.word()`, `Legere.excel()` | documento editable ([WORD-EXCEL.md](WORD-EXCEL.md)) |
| SVG / PDF vectorial | `Legere.svg()`, `pdf_vectorial()` | letras trazadas |

### 5.1 Layout-texto: la salida para LLM

Un LLM que recibe texto plano pierde las relaciones espaciales: qué valor está bajo qué encabezado, qué celda
pertenece a qué columna. Con el texto **y su geometría preservada** esas relaciones vuelven a ser visibles.

```
texto plano:                 layout_texto():

VALOR TOTAL                    VALOR TOTAL        $ 45.000.000
PLAZO                          PLAZO              8 meses
$ 45.000.000                   SUPERVISOR         Maria Perez
8 meses
SUPERVISOR
Maria Perez
```

Se construye proyectando las líneas sobre una cuadrícula de caracteres (la X de cada palabra decide su columna, la Y
su fila): columnas, tablas y sangrías quedan replicadas con espacios. Cuesta milisegundos y casi no suma tokens.

El instinto de "XML con todas las posiciones" es correcto en dirección pero caro: un hOCR completo puede pesar de 5 a
10 veces más tokens que su texto y los modelos no necesitan coordenadas exactas sino la estructura espacial. La
escalera es: (1) `layout_texto()` como valor por defecto para LLM; (2) Markdown o JSON compacto por regiones cuando
el modelo debe referirse a celdas; (3) hOCR/ALTO para interoperar, no para prompts.

### 5.2 PDF buscable

La forma correcta de rehacer un PDF no es regenerar el documento (se pierde fidelidad) sino la técnica de OCRmyPDF:
conservar la imagen original y superponer una **capa de texto invisible** con cada palabra en su caja
(`salidas/pdf_buscable.py`, con `pikepdf`, sin dependencias adicionales). Detalles de implementación que importan:

- Fuente *glyphless* (Type0 + CIDFontType2, `Encoding /Identity-H`, todos los CID al glifo vacío) con `ToUnicode`
  para que la extracción devuelva el texto real.
- Operador de render **`3 Tr`** (texto invisible); matriz por línea (escala px a pt, baseline, rotación) y **`Tz`
  por palabra** para que cada palabra mida exactamente su caja.
- **Una sola sección `BT..ET` por línea** con `Td` relativos: poppler (Evince, pdftotext) no conserva `Tz` entre
  bloques. Hay un espacio explícito tras cada palabra no final para que la selección continua funcione.
- `Tr` persiste entre bloques: el texto visible emite `0 Tr` explícito.

Modos: **fiel** (la capa de texto va sobre el escaneo intacto, con las cajas des-transformadas a las coordenadas
originales con la cadena registrada) y **presentable** (la página guardada ya es la mejorada y las cajas quedan en el
espacio corregido). Opciones del modo presentable:

- `mrc_lite=True`: MRC de dos capas. Máscara de tinta por umbral adaptativo como ImageMask CCITT G4 (vía Pillow) y
  fondo con la tinta rellenada por mediana local, en JPEG submuestreado. Medido en un escaneo sintético casi
  blanco y negro: 18.3 KB frente a 201.3 KB del presentable normal (razón 0.091), con el texto de 1 bit más nítido
  que en JPEG q85. Es una implementación propia y permisiva.
- `pdfa=True` (CLI `--pdfa`): marcado PDF/A-2B con `pikepdf` (OutputIntent con ICC sRGB, XMP `pdfaid:part=2` /
  `conformance=B`). Las pruebas verifican la estructura; la validación completa se hace con veraPDF, externo.

### 5.3 Mapa de licencias de la pila PDF

El proyecto es permisivo (Apache-2.0). Los componentes AGPL solo se admitirían como subproceso opcional, jamás
enlazados.

| Componente | Licencia | Uso |
|---|---|---|
| pikepdf | MPL-2.0 | dependencia |
| pypdfium2 | BSD-3 / Apache-2.0 | dependencia |
| Pillow | MIT-CMU | dependencia (CCITT G4, JPEG) |
| fuente glyphless de Tesseract | Apache-2.0 | empaquetada |
| jbig2enc | Apache-2.0 | binario externo opcional |
| archive-pdf-tools (MRC), Ghostscript | AGPL-3 | solo subproceso opcional, nunca importados |

JBIG2 sin pérdida es lo único razonable: el modo simbólico con pérdida sustituye glifos parecidos (el bug de
escáneres que cambiaba 6 por 8). Sin `jbig2enc` se usa CCITT G4 de Pillow.

## 6. Capa relacional

El resultado de línea y caja es correcto pero **plano**: quien lo consume (una persona, una regex o un LLM) debe
volver a deducir las relaciones que el documento expresaba visualmente. `Contrato No.` y su número son dos líneas
pero un campo; ocho líneas seguidas son un párrafo, no ocho registros; el importe de una celda es el valor de una
columna en una fila.

La capa es **determinista y geométrica** (sin LLM en el núcleo; el LLM es consumidor de esta capa, no su
implementación) y tiene tres niveles:

1. **Bloques** (`relaciones/bloques.py`): agrupa líneas por proximidad vertical, alineación de bordes y ancho, y tipa
   cada bloque (párrafo, título, lista, tabla, campo de formulario, entre otros). Un párrafo deja de ser N líneas:
   es un bloque con texto fluido (des-guionado ya aplicado) y sus líneas como detalle.
2. **Pares etiqueta-valor** (`relaciones/campos.py`): en los bloques de formulario detecta la pareja por señales
   geométricas y léxicas (la etiqueta termina en `:` o es corta y nominal; el valor está a la derecha en la misma
   fila visual o debajo alineado; las etiquetas de un formulario comparten X). Salida: `Campo` con `etiqueta`,
   `valor`, `caja_etiqueta`, `caja_valor` y `confianza`.
3. **Tablas como registros** (`legereocr/tablas/`): una tabla no es una rejilla de cadenas sino una lista de objetos
   en la que cada celda de datos está ligada a su encabezado de columna y su fila, con confianza por celda.

```json
{"encabezados": ["ITEM", "DESCRIPCION", "VALOR"],
 "registros": [{"ITEM": "3", "DESCRIPCION": "...", "VALOR": "$45.000.000"}]}
```

Las tablas combinan la geometría nativa del PDF (cuando hay), un detector de regiones de tabla (PP-DocLayout-S), un
modelo de estructura (SLANet-plus), un cruce con las palabras ya reconocidas (sin re-OCR) y una verificación que
recuenta filas y columnas solo con la geometría; si discrepa fuerte, la tabla sale marcada `dudosa`. Una verificación
aritmética (totales frente a suma de ítems) refuerza el consenso.

**Validación cruzada.** Con las relaciones detectadas son posibles chequeos que las líneas sueltas no permiten (valor
en letras frente a valor en cifras, total frente a suma). Los validadores de los paquetes de dominio operan sobre
esta capa, no sobre texto plano.

**Dónde se expone.** `Pagina.bloques` y `Pagina.campos` son campos opcionales (el contrato no se rompe). Las salidas
que la usan: `estructura()` (JSON semántico para programas), `markdown()` (títulos como `#`, párrafos fluidos, tablas
como tablas Markdown, campos como `**Etiqueta:** valor`) y hOCR/ALTO, que llevan los bloques. `layout_texto()` sigue
conservando la geometría cruda.

**Qué es distinto de PP-Structure.** PP-Structure entrega regiones y HTML de tablas; esta capa añade pares
clave-valor, registros con encabezado asociado y una serialización pensada para LLM. Es pipeline puro, que es donde
LegereOCR decidió competir. Se mide con la extracción de campos por LLM sobre `texto()`, `layout_texto()` y
`markdown()`/`estructura()` en las mismas páginas, con TEDS para tablas y precisión/recall de pares sobre formularios
sintéticos.

## 7. Decisiones técnicas verificadas

### 7.1 Modelos

La pila mínima completa (detección, reconocimiento y orientaciones) pesa del orden de 14 MB. Los modelos se descargan
con sha256 fijado en el código (`motores/catalogo.py`, `descarga.py`) y por HTTPS.

| Modelo | Rol | Tamaño ONNX |
|---|---|---|
| `PP-OCRv6_tiny_det` | detección por defecto en los tres perfiles | 1.7 MB |
| `ch_PP-OCRv5_det_mobile` | detección alternativa, agnóstica al idioma | 4.8 MB |
| `ch_PP-OCRv5_det_server` | detección opt-in (`det_modelo=`) | 88.1 MB |
| `latin_PP-OCRv5_mobile_rec` | reconocimiento: 47 lenguas latinas, español incluido | 7.9 MB |
| `ch_PP-LCNet_x0_25_textline_ori` | orientación de línea | 1.0 MB |
| `PP-LCNet_x1_0_doc_ori` | orientación de página 0/90/180/270 | 6.5 MB |
| `PP-DocLayout-S` | layout, 23 clases | 4.7 MB |
| `PP-DocLayoutV3` | layout y orden de lectura | 124 MB |

Los reconocedores de otras escrituras (cirílico, árabe, coreano, devanagari, griego...) están en el mismo catálogo
(unos 8 MB cada uno): el soporte de otro idioma es descargar otro archivo.

**PP-OCRv6.** Baidu publicó ONNX oficiales de PP-OCRv6. Medido contra el conjunto de verdad terreno propio, el
detector `det_v6_tiny` iguala al `det_server` (CER 0.0484 en `equilibrado` frente a 0.0508 de `maximo` con
det_server, sin diferencia significativa) a 1.34 frente a 2.41 s/pág, y es el detector por defecto. Los
reconocedores v6 no se adoptan: `rec_v6_tiny` y `rec_v6_medium` empeoran y `rec_v6_small` empata.

**SVTRv2/OpenOCR** se descartó como reconocedor alternativo: solo publica modelos de chino e inglés, sin latino.

### 7.2 ONNX Runtime

Verificado en el código de ONNX Runtime (MLAS) y medido:

- **VNNI en AMD:** MLAS selecciona los kernels por bits CPUID, sin chequeo de marca, así que un CPU AMD con
  AVX-512 VNNI usa los kernels INT8 de forma automática.
- **Cuantización:** la dinámica de ORT no cuantiza `Conv` (solo MatMul/LSTM), y un detector DBNet es casi todo
  convolución; la estática QDQ S8S8 por canal sí. Aun así, INT8 quedó como opción (sección 3).
- **Opciones de sesión** (`motores/sesiones.py`): `ORT_ENABLE_ALL`, `ORT_SEQUENTIAL` con `inter_op = 1` (DBNet y CRNN
  son grafos secuenciales), grafo optimizado cacheado por máquina (`optimized_model_filepath`) para arranque
  rápido, y arena de memoria apagada por defecto.
- **IOBinding en CPU no aporta** (su razón de ser es evitar copias host-device). **OpenVINO EP** no se recomienda
  como proveedor dentro de ORT; el backend OpenVINO propio es otra vía y opcional.
- **Lotes de reconocimiento** (técnica de PaddleOCR): ordenar los recortes por relación de aspecto, rellenar al ancho
  máximo del lote y des-ordenar al final. Un relleno mal manejado corrompe las líneas cortas, por lo que el
  relleno y la agrupación por ancho son parte del diseño y tienen pruebas.

### 7.3 Decodificación con modelo de lenguaje

`pyctcdecode` funciona con cualquier matriz CTC `(tiempo, vocabulario)`; acepta log-probabilidades explícitas, y
**siempre se le pasan log-probs** (si no, hace un doble softmax silencioso sobre la salida INT8). Los *hotwords* se
construyen por llamada, así que distintos por documento sin reconstruir nada, y funcionan incluso sin KenLM.

El modelo de lenguaje del paquete `es-legal` es un 4-gram de palabras con KenLM, podado y cuantizado (51 MB,
perplejidad 61.2 en 1000 frases reservadas, entrenado con 68.8 M de tokens de texto legal-administrativo en español
con licencia CC-BY-SA-4.0). `kenlm` compila en Windows dentro del entorno de Visual Studio y se entrena con Docker.

Resultado medido, que fija la política: en el pipeline propio el 10 a 30 % relativo de CER que sugiere la literatura
**no se materializa**. El beam selectivo con LM sobre líneas dudosas no empeora y solo tiende a mejorar el conjunto
más difícil (-0.0005 absoluto, no significativo); decodificar todo con LM empeora con significancia porque el LM
se come los espacios alrededor de palabras fuera de vocabulario. De ahí que sin LM el beam esté apagado, que con
LM suba a "dudosas", y que el valor real del mecanismo sean los *hotwords* de tarea (1 de 5 a 5 de 5 entidades).

### 7.4 Orden de lectura

`LEGERE_ORDEN=auto` es el valor por defecto: la red PP-DocLayoutV3 solo se paga donde la geometría de las líneas
insinúa columnas, y su orden solo se usa si ella confirma al menos dos parejas de regiones de texto lado a lado.
`red` (siempre) y `heuristica` (XY-cut propio) se eligen por variable. En OmniDocBench el error de orden
(distancia de edición, menor es mejor) baja de 0.370 a 0.216; la red siempre da 0.190 y `xycut_enhanced` de Paddle
0.301.

`red` no es el valor por defecto porque en formularios y cartas parte el texto en regiones y el CER sube de 0.0477 a
0.0565, y no paga su costo (~0.5 s/pág) donde no hay columnas. El orden geométrico puro (XY-cut) no llega al orden
aprendido de la red: lo que falla son las columnas escalonadas o sin valle limpio, imposibles de cortar con rectas.
La mejora gratuita fue relajar la alineación del borde izquierdo de la columna (de 0.7 a 0.5, por las sangrías de
párrafo).

## 8. Datos, seguridad y límites

El OCR es un servicio que puede recibir entrada hostil. `limites.py` fija topes de píxeles, páginas y bytes
(`LEGERE_MAX_PIXELS`, `LEGERE_MAX_PAGINAS`, `LEGERE_MAX_BYTES`); hOCR, ALTO, CSV y Markdown escapan su contenido; los
modelos se verifican por sha256; los PDF cifrados piden contraseña explícita. La política completa y el canal de
reporte están en [SEGURIDAD.md](../SEGURIDAD.md).

## 9. Convenciones del código

- Código, docstrings, logs y mensajes de error en español; comentarios solo para restricciones no obvias.
- **API pública bilingüe:** cada nombre público tiene su par inglés en `legereocr/_ingles.py` y los nombres
  españoles se mantienen. Un nombre público nuevo sin par inglés rompe `tests/test_api_ingles_completitud.py`.
  Referencia: [API-EN.md](API-EN.md).
- Gotchas de formato que más muerden: BGR en detección y reconocimiento, RGB en PP-DocLayout-S; CTC con blank=0,
  charset de 1 a N y espacio en N+1, salida del reconocedor sin softmax; coordenadas en píxeles de la imagen corregida
  y mapeo inverso solo con `Transformacion`; `cv2.imread` falla con rutas unicode en Windows (se usa
  `np.fromfile` más `cv2.imdecode`).

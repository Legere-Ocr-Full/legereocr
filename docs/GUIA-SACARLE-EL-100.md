# Guía para sacarle el 100 % a Legere

Guía práctica para quien use Legere en serio. Cada afirmación cita el archivo del repo de donde sale; lo que
no tiene medición en el repo va marcado **«sin medir»**. Las cifras no se redondean a favor: son las de los
documentos citados, con sus condiciones.

Documentos base: `docs/CONFIGURACION.md` (todas las variables `LEGERE_*` y los extras de pip),
`docs/COMPARATIVA-PADDLEOCR.md` §3 (tiempos y RAM), `legereocr/perfiles.py` (docstring),
`benchmark/catalogo/VALIDACION-DET-V6-TINY.md`, `benchmark/nativo/RESULTADOS-NATIVO.md`.

---

## 1. Elegir perfil

### 1.1 Qué elige `auto`

`auto` decide por la RAM TOTAL del equipo, nunca por la libre: con 6 GB o más da `equilibrado`; con menos,
`minimo`. `maximo` solo se usa si se pide (`legereocr/perfiles.py`, `docs/CONFIGURACION.md` «Defaults
vigentes»). La RAM libre solo protege con workers (con menos de 4 GB libres, máximo 2 workers).

| Perfil | Detector | Workers | Hilos por sesión (intra) | Lote del reconocedor | Lado de detección (piso) |
|---|---|---|---|---|---|
| `minimo` | `det_v6_tiny` | 2 (1 si hay menos de 4 hilos) | 2 | 6 | 960 |
| `equilibrado` | `det_v6_tiny` | min(3, físicos // 2) | 3 | 8 | 960 |
| `maximo` | `det_v6_tiny` | 3 | 8 | 24 | 1600, con tiling |

Fuente: tabla del docstring de `legereocr/perfiles.py`. El reconocedor es `rec_latin` en los tres.

### 1.2 Cuándo cada uno

- **`equilibrado` (el default):** casi siempre. Con `det_v6_tiny` pasó de CER 0.0572 a 0.0484 (diferencia
  significativa) y quedó sin diferencia con el `maximo` anterior (0.0508), a 1.34 frente a 2.41 s/pág y 0.45
  frente a 1.67 GB (`legereocr/perfiles.py`; tabla de CER en `benchmark/catalogo/VALIDACION-DET-V6-TINY.md` §1).
- **`maximo`:** con `det_v6_tiny` no cambia la calidad respecto a `equilibrado` en el GT (deltas no
  significativos: `benchmark/catalogo/VALIDACION-DET-V6-TINY.md` §1) y a igual detector queda a la par en tiempo y RAM
  (`docs/COMPARATIVA-PADDLEOCR.md` §3.1: 1.40 frente a 1.34 s/pág). Lo que aporta es el lado de detección
  1600 con tiling y un lote mayor. Su ventaja de calidad sobre `equilibrado` con el mismo detector: **sin
  medir como diferencia significativa** en la validación citada. Si necesita el detector grande
  (`det_server`), se pide por `det_modelo=` o `LEGERE_DET_MODELO`; la comparativa §3.1 lo mide en 2.41 s/pág y
  1665 MB con `maximo` (ORT).
- **`minimo`:** equipos con menos de 6 GB. Desde oct-2026 también usa `det_v6_tiny`: en el GT, con el perfil
  `minimo`, el CER baja de 0.0556 (det_mobile) a 0.0481 (diferencia significativa; `fuerte` 0.1381 → 0.1128) y
  el tiempo de 2.88 a 1.85 s/img. Medido en el servidor; en una laptop débil está **sin medir**
  (`legereocr/perfiles.py`).

```powershell
legere ocr doc.pdf --perfil equilibrado --json out.json --resumen
```

### 1.3 El extra `[rapido]` (OpenVINO)

`pip install "legereocr[rapido] @ git+https://github.com/legere-ocr-full/legereocr"` (o `pip install openvino`) instala OpenVINO (`pyproject.toml`; +85 MB de wheel según el propio
`pyproject.toml`, 479 MB instalado frente a 242 MB sin él según `COMPARATIVA` §3.4). Con `LEGERE_MOTOR=auto`
(default) lo usa si está instalado y el modelo compila; si no, ONNX Runtime en silencio (`LEGERE_MOTOR=openvino`
lo exige y avisa si cae). `LEGERE_MOTOR=ort` lo evita (`docs/CONFIGURACION.md` §2).

Medido (`COMPARATIVA` §3.1, 20 páginas, 8 núcleos físicos, ORT frente a `rapido`):

| Celda | s/pág | RAM pico MB |
|---|---|---|
| equilibrado + det_v6_tiny (ORT) | 1.34 | 454 |
| equilibrado + det_v6_tiny + `rapido` | 0.67 | 1563 |
| maximo + det_v6_tiny + `rapido` | 0.66 | 1551 |

Es decir: casi 2x de velocidad a cambio de unas 3.4x de RAM por proceso. Para un servicio con RAM justa o
muchas instancias, la RAM manda (ver 2.2). El texto con OpenVINO es idéntico al de ORT en la medición
citada por `pyproject.toml` (44/44 páginas, `benchmark/rendimiento`), y también en el GT completo: 172 de 172
imágenes con texto idéntico byte a byte en un contenedor Linux (oct-2026, §2.3; las confianzas sí varían).

### 1.4 Spinning (espera activa de los hilos de ORT)

Apagado en todos los perfiles (`LEGERE_SPINNING=0`). La única medición del repo es en `maximo` 3x8, A/B
intercalado de 12 páginas, texto idéntico: 2.70 frente a 2.56 s/pág con spinning (dentro del ruido del host,
unos 5 %), y 23.1 frente a 24.6 s de CPU por página (`legereocr/perfiles.py`). Se midió en el servidor
compartido. **En una máquina dedicada: sin medir.** Sin medición, la recomendación es dejarlo apagado; si
quiere probarlo en su máquina dedicada, mida con `LEGERE_SPINNING=1` frente a `0` sobre sus propios
documentos.

### 1.5 Arena de memoria apagado

El arena de ORT está apagado (`LEGERE_ARENA=0`) en todos los perfiles porque crece sin cota con formas
variables. Medido: en `maximo` cuesta 3.3x la RAM (12.0 frente a 3.6 GB) por ~12 % de velocidad; en
`equilibrado` apagarlo es gratis en tiempo (pico 1170 a 434 MB) (`legereocr/perfiles.py`,
`docs/CONFIGURACION.md` §1). Para servicios de larguísima vida déjelo en 0; `LEGERE_ARENA=1` o
`Legere(arena=True)` lo enciende.

### 1.6 GPU opcional

`pip uninstall onnxruntime && pip install onnxruntime-directml` (Windows) o `onnxruntime-gpu` (otros SO), que es lo que instala el extra `gpu` (DirectML en Windows, CUDA en otros SO). Estas
ruedas REEMPLAZAN al `onnxruntime` de CPU. `LEGERE_DISPOSITIVO=auto|cpu|cuda|directml`; una GPU pedida pero
ausente cae a CPU con aviso, y con GPU efectiva se omite OpenVINO (`pyproject.toml`, `docs/CONFIGURACION.md`
§2). Aceleración o calidad en GPU: **sin medir** en los documentos leídos.

### 1.7 Lo que ya está refutado: no lo active

- **INT8** (`LEGERE_INT8=1`): refutado en el servidor objetivo (degrada texto con lotes mayores a 1 y no
  acelera). Solo opt-in (`legereocr/perfiles.py`).
- **Beam `siempre`:** empeora con significancia (`legereocr/perfiles.py`).
- **Perspectiva clásica de fotos** (`LEGERE_FOTO_PERSPECTIVA=1`): peor que no hacer nada (CER 0.42 frente a
  0.23, `docs/CONFIGURACION.md` §3).

---

## 2. Desplegar

### 2.1 Regla de hilos

`workers × intra_op <= hilos lógicos` (`legereocr/perfiles.py`: se aplica como tope sobre la tabla). Los
workers reparten páginas en un pool de hilos que comparte las sesiones de ONNX Runtime
(`InferenceSession.run` es thread-safe: `legereocr/api.py`, docstring del módulo). Se fijan a mano con
`LEGERE_WORKERS`, `LEGERE_INTRA` y `LEGERE_BATCH`, o por kwarg `Legere(workers=, intra_op=, rec_batch=)`. Las
variables de entorno mandan sobre el perfil y sobre el tope (`docs/CONFIGURACION.md`).

Subir hilos por sesión no baja la latencia de una página y solo quema CPU
(medición puntual: una página en `maximo` con `intra`=4 tardó 7.0 s y
26 s de CPU; con `intra`=24, 14.5 s y 264 s de CPU; cifras de un solo caso). Para ganar throughput, más
procesos con menos hilos cada uno.

### 2.2 Varias instancias, un documento por instancia

La medición del repo de throughput con N procesos (`COMPARATIVA` §3.3; 8 núcleos físicos compartidos, hilos =
8/N por proceso, 6 páginas por proceso, páginas por minuto):

| Celda | N=1 | N=2 | N=4 |
|---|---|---|---|
| equilibrado + det_v6_tiny (ORT) | 32.2 | 46.0 | 48.6 |
| equilibrado + det_v6_tiny + `rapido` | 87.1 | 120.5 | 156.0 (incompleta) |

La RAM se suma con cada proceso (con N=4 en ORT, la suma de picos fue 1586 MB; con `rapido`, 4050 MB).
Las celdas de N=4 con `rapido` quedaron incompletas por el tope de memoria de la medición: son indicativas.
**Con ORT, 2 procesos dan 1.4x el throughput de 1 (46.0 frente a 32.2) y 4 procesos casi no añaden (48.6);
con `rapido`, 2 procesos dan 1.38x (120.5 frente a 87.1).** En esa medición, 2 procesos fue el punto dulce. En
contenedores con 12 vCPU, el mejor reparto fue 3 procesos de 4 CPU, tanto con ORT como con `rapido` (§2.3).

Patrón recomendado: cada instancia (`Legere(...)`) procesa un documento a la vez; escale con instancias, no
metiendo más hilos. Cierre cada instancia con `with Legere(...) as lg:` o `lg.cerrar()` (ciclo de vida:
`legereocr/api.py`). Con muchas imágenes sueltas de una página, `legere lote` reparte sus páginas en el pool
en vez de lanzar un proceso por archivo (`legereocr/cli.py`).

La salida del motor por defecto (greedy, sin LM) es una función pura del documento: procesar `[A,B,C]` o
`[C,B,A]`, o en una instancia fresca, da el mismo resultado byte a byte (`tests/test_robustez.py`). Eso permite reciclar instancias sin cambiar resultados.

### 2.3 Contenedores y cgroups

`detectar_hardware()` (`legereocr/hardware.py`) respeta los límites del contenedor: toma el mínimo entre los
hilos del host, la afinidad y la cuota de CPU de cgroup, y limita la RAM por el límite de memoria de cgroup
(Linux). El resultado queda en `limite_contenedor` (`None` o un dict con `hilos`, `ram_total_mb` y los
motivos `afinidad` / `cpus_cgroup` / `memoria_mb`). `legere info` lo imprime en la línea «Contenedor». Como
`auto` decide por la RAM total ya limitada por el cgroup, un contenedor con menos de 6 GB cae a `minimo`: fije
el perfil a mano si no es lo que quiere.

Receta para un contenedor: fijar `--perfil` (y, si hace falta, `LEGERE_WORKERS` y `LEGERE_INTRA`) y comprobar
con `legere info` dentro del contenedor lo que Legere cree tener. El arena de ORT ya viene apagado.

#### Contenedores: Dockerfile y throughput medido

`servicios/legere/Dockerfile` construye una imagen CPU: `python:3.12-slim` con los extras `[rapido]`, `[word]` y `[excel]`, usuario
sin privilegios y modelos montados en `/modelos` en solo lectura. Cómo construirla y usarla:
`servicios/legere/LEEME.md`.

Medición de oct-2026:

- **Entorno:** Docker en WSL2 (Ubuntu 24.04) sobre un Ryzen 9 9900X. Se repartieron 12 vCPU con
  `--cpuset-cpus` entre N contenedores, con `--memory=3g` cada uno.
- **Configuración de Legere:** perfil `equilibrado` (`det_v6_tiny`). Workers e hilos los pone `auto` según
  las CPU del contenedor: 1 × 3 con 3 a 6 CPU, 3 × 3 con 12.
- **Carga:** las 172 imágenes del GT repartidas en partes iguales. El tiempo incluye arrancar cada
  contenedor y, con OpenVINO, compilar los modelos.

Páginas por minuto:

| Motor | 1 × 12 CPU | 2 × 6 | 3 × 4 | 4 × 3 |
|---|---|---|---|---|
| ONNX Runtime (`LEGERE_MOTOR=ort`) | 46.6 | 62.0 | 66.0 | 62.2 |
| OpenVINO (default de la imagen) | 65.4 | 111.4 | **139.1** | 131.2 |

- **Punto dulce en 12 vCPU: 3 contenedores de 4 CPU.** Con OpenVINO dan 139 pág/min (0.43 s/pág
  efectivos), 2.1 veces lo de ORT en la misma partición. Un solo contenedor grande rinde menos que varios
  pequeños (§2.1).
- **RAM:** pico por contenedor de 4 CPU (`memory.peak` del cgroup, 43 imágenes): ORT 766 MB, OpenVINO
  1829 MB. `--memory=3g` alcanzó en todas las celdas. Ojo: con menos de 6 GB, `auto` elegiría `minimo`;
  por eso la medición fija `--perfil equilibrado`.
- **Texto:** idéntico byte a byte en las 8 celdas, ORT y OpenVINO por igual (las confianzas varían hasta
  0.036). Frente a la corrida en Windows: CER 0.0488 contra 0.0484, +0.0004, no significativo. Difieren 51
  de 172 textos, casi todos de imágenes degradadas: son diferencias numéricas de plataforma.

---

## 3. PDF nativos (con capa de texto)

Legere lee el texto nativo con `pypdfium2` (pdfium), con la geometría de cada palabra, y ordena la página con
XY-cut y reglas vectoriales: no necesita PyMuPDF. Medido contra PyMuPDF (`get_text(sort=True)` +
`find_tables()`) en 404 páginas nativas de 93 PDF, sin crashes (`benchmark/nativo/RESULTADOS-NATIVO.md`):

| Métrica | Legere texto | Legere markdown | PyMuPDF texto |
|---|---|---|---|
| completitud frente a la capa pdfium | 1.0000 | 1.0000 | 0.9678 |
| pares horizontales contiguos | 0.9869 | 0.9559 | 0.9894 |
| pares con «:» contiguos | 0.9815 | 0.9484 | 0.9775 |

Tablas densas (3 filas o más, 2 columnas o más, 60 % llena o más): 111 páginas de Legere y 62 de PyMuPDF.
Veredicto del documento: empate técnico en texto y pares, ventaja en tablas densas. Límites: tablas sin bordes
o solo con líneas horizontales (0 en ambos motores), y el orden de columnas lo decide el XY-cut. Dos PDF
cifrados fallan igual en ambos: pase `--password`.

**Licencias.** Las dependencias de ejecución de Legere en `pyproject.toml` son `onnxruntime`, `numpy`,
`opencv-python-headless`, `pypdfium2`, `pikepdf`, `pillow`, `py-cpuinfo` y `rapidfuzz`. **PyMuPDF no es dependencia**
(ni de ejecución ni como extra). PyMuPDF se distribuye bajo AGPL (o licencia comercial); por eso conviene
no añadirlo a un servicio propietario. LegereOCR es Apache-2.0 (`LICENSE`); las licencias de cada dependencia y modelo están en `LICENSES.md` y
`NOTICE`. Revíselas con su herramienta de cumplimiento antes de distribuir.

Un PDF nativo no pasa por OCR: no tiene el error de dígitos de un escaneo. El comando es el mismo:

```powershell
legere markdown contrato.pdf --tablas
legere estructura contrato.pdf --json estructura.json
```

---

## 4. Recetas por tipo de documento

Comandos reales de `legereocr/cli.py`. Opciones comunes del motor: `--perfil`, `--modelos`, `--vlm`,
`--idioma`, `--password`; selección con `--paginas`.

| Tipo | Receta |
|---|---|
| **Escaneo limpio** | `legere ocr doc.pdf --json out.json --resumen`. Perfil `auto`. No toque nada: una imagen limpia sale INTACTA del preprocesado. CER por estrato (limpia / leve / media / fuerte, equilibrado + tiny): 0.0261 / 0.0271 / 0.0264 / 0.1142 (`benchmark/catalogo/VALIDACION-DET-V6-TINY.md` §1). |
| **Escaneo degradado** | Mismo comando. El estrato «fuerte» es donde `det_v6_tiny` ganó con significancia (0.1443 a 0.1142). El re-OCR selectivo (`LEGERE_REOCR`) y el nivel 2 (`LEGERE_NIVEL2`) vienen encendidos. Si una página que se ve bien sale con basura, pruebe `LEGERE_PRE=0` antes de tocar el detector (`LEGERE_PRE` es una palanca de medición: `docs/CONFIGURACION.md` §3). El techo lo pone la imagen: un perfil más pesado no arregla dígitos ilegibles (ver sección 5). |
| **Foto de celular** | Detección y corrección automáticas (`LEGERE_FOTO`, encendido): desabombado con UVDoc (`LEGERE_FOTO_CURVATURA`, modelo `modelos/uvdoc.onnx` o `LEGERE_UVDOC`). Fotos de iPhone: extra `heic` (`pillow-heif`). No active `LEGERE_FOTO_PERSPECTIVA` ni `LEGERE_FOTO_SOMBRAS` (la primera es peor que nada; la segunda sin efecto sobre UVDoc, `docs/CONFIGURACION.md` §3). Costo en tiempo de UVDoc en Legere: **sin medir** en los documentos leídos. |
| **Tablas** | Una vez: `python -m legereocr.motores.descarga layout_s tabla_slanet`. Luego `legere tablas doc.pdf --md` (o `--csv` / `--json`, y `--pagina N`), o `legere ocr doc.pdf --tablas --json out.json`. El consenso de dos motores (SLANet + líneas reales) viene encendido (`LEGERE_TABLAS_CONSENSO`); cuando discrepan, la tabla sale con `dudosa`. Reglas: trate una tabla dudosa como señal, no como dato; el texto manda. Cell-F1 de tablas: 0.9939 (reejecute `benchmark\tablas\medir.py`). |
| **Formularios (campos)** | `legere estructura doc.pdf --json campos.json` da bloques tipados y campos etiqueta/valor con cajas y confianza. Un par que se sostiene solo en geometría sale con confianza rebajada. `legere markdown doc.pdf` los muestra como `**Etiqueta:** valor`. En API: `Pagina.bloques` y `Pagina.campos` (capa relacional, ver `docs/DISENO.md`). `LEGERE_RELACIONES=0` la apaga. |
| **Fórmulas (opt-in)** | `python -m legereocr.formulas.modelo` una vez; luego `--formulas` en `ocr`, `markdown` o `estructura` (o `LEGERE_FORMULAS=1`). Cuesta ~1 s por fórmula (ayuda del CLI). |
| **Otros idiomas** | `legere ocr doc.pdf --idioma ko`; en API `Legere(idioma="ko")`. Los idiomas latinos usan el mismo `rec_latin`; los demás (ko, ru, ar, hi, th, el, ta, te...) descargan su reconocedor oficial bajo demanda con SHA-256 fijado. Un idioma no soportado da `ValueError` con la lista (`legereocr.perfiles.IDIOMAS`). CER medido: `benchmark/RESULTADOS-IDIOMAS.md`. |
| **Dominio `es-legal`, LM y hotwords** | Opt-in: `Legere(dominio="es-legal")`. Aporta validadores (NIT, fechas, montos), hotwords base y las rutas del LM (`legereocr/dominios/es_legal.py`). Un LM solo entra por `dominio=`, `lm_ruta=` o `LEGERE_LM`; con LM, el beam sube a «dudosas» (requiere `pip install "legereocr[beam]"` y KenLM aparte). Hotwords por documento: `analizar(ruta, hotwords=[...])` o `Legere(hotwords=[...])`; solo actúan con el beam activo y no se filtran al documento siguiente. **Advertencia:** el beam con LM puede corromper montos (ver sección 5). En el conjunto GT general, el beam no mejora el OCR; su valor medido es en extracción dirigida con hotwords de tarea: 1/5 a 5/5 entidades (`docs/DISENO.md` §7.3, `tests/test_hotwords_extraccion.py`). |
| **VLM (opt-in)** | `--vlm URL` o `LEGERE_VLM=URL`: consenso con un modelo de visión local sobre los renglones con fechas, montos y códigos. Sin URL no hay red; solo localhost salvo `permitir_remoto=True`. Presupuesto: `LEGERE_VLM_MAX` (8 renglones por página). Discrepancias en `diagnostico["consenso_vlm"]`; no quita texto (`legereocr/api.py`). Ganancia de calidad medida: **sin medir** en los documentos leídos. |
| **PDF buscable / transcrito** | `legere pdf doc.pdf -o buscable.pdf` (capa invisible sobre el original; no sobrescribe). `--presentable` reconstruye desde la imagen corregida; `--mrc` (requiere `--presentable`) comprime con máscara 1-bit; `--pdfa` marca PDF/A-2B (conformidad plena: validar con veraPDF). `--transcrito` rehace la página solo con texto real visible; no se combina con `--presentable`, `--mrc` ni `--pdfa`, las tablas complejas van como imagen con su texto invisible y, con los modelos de layout, firmas, sellos, logos y fotos como imagen en su sitio (el texto que el OCR lea dentro de ellos se omite; para el escaneo íntegro, el modo fiel). |
| **Word / Excel** | `pip install python-docx` (extra `word`) y `legere word doc.pdf -o salida.docx` (tablas nativas de Word). `pip install openpyxl` (extra `excel`) y `legere excel doc.pdf -o salida.xlsx` (una hoja por tabla, celdas combinadas reales, tablas dudosas marcadas). Para tablas y figuras necesitan los modelos de layout/tablas. |

Otras salidas: `legere layout` (texto con cuadrícula espacial), `legere hocr`, `legere alto` y `legere mejorar`
(mejora de imagen).

---

## 5. Legere + LLM

Resumen de las notas del dueño sobre un despliegue en producción que lee documentos escaneados y nativos con
Legere y extrae campos con un LLM. Las cifras son de ese despliegue, sobre sus propios conjuntos de documentos
reservados, y **no están reproducidas en este repo**: tómelas como orden de magnitud, no como garantía
(sin medir aquí). Aquí no se nombran entidades ni documentos reales.

### 5.1 Una pasada, tres salidas

Pida la capa relacional en la misma pasada y no la tire: `analizar(tablas=True)` por página y recoja el
texto, el markdown y los campos/tablas. Antes se usaba solo el texto y el resto se tiraba.

| Salida | Qué es | Para quién |
|---|---|---|
| Texto con orden de lectura (`legere ocr`, `legere layout`) | líneas en orden | regex, RAG, candidato «OCR lineal» del LLM |
| Markdown (`legere markdown --tablas`) | títulos, párrafos, `**Etiqueta:** valor`, tablas | candidato «OCR con estructura» del LLM |
| Capa relacional (`legere estructura --tablas --json`) | campos (etiqueta, valor, confianza, cajas) y tablas como registros con bandera `dudosa` | extractor determinista |

### 5.2 Candidatos al LLM: varios, no uno

El LLM arbitra campo por campo entre varias lecturas del mismo documento, con cada una etiquetada: texto
nativo del PDF, OCR lineal, markdown con tablas y estructura nativa. Reglas que el dueño midió:

- El markdown ayuda como candidato EXTRA junto al texto lineal y estorba como reemplazo: en los tipos
  tabulares cortos (formularios presupuestales, cuentas de cobro, pólizas) el solo-markdown perdió campos
  cuando la rejilla salió malformada, y con el lineal más el markdown nunca empeoró. Solo un tipo de prosa
  larga estructurada (el contrato) se leyó mejor en markdown que en texto plano. Los tipos de prosa larga no
  necesitan markdown (su problema es la calidad del OCR).
- Una tabla dudosa no reemplaza al texto: el texto manda.
- Salida del LLM en JSON, temperatura 0, y `cita_textual` obligatoria (el fragmento de donde sale cada
  valor): es lo que después se le muestra al juez.
- El PDF nativo sale con el mismo trío de lecturas; en este repo no hace falta PyMuPDF para eso (sección 3).

### 5.3 El extractor relacional primero

Sobre la capa relacional corre un extractor determinista por capas (título, pares con diccionario de
sinónimos y validador de tipo, layout, total en números igual a total en letras, texto lineal, tablas). En
formatos tabulares acertó la cabecera en 20 de 20 casos contra 17 de 20 del LLM solo, en 1 a 5 ms frente a
1.2 a 1.9 s. Su regla: mejor ausente que erróneo; solo emite un valor si un validador de tipo lo acepta.
Lo que ancla con confianza 0.94 o más no se le pide al LLM (ahorra tokens y evita cruces típicos); lo más
débil sí va al LLM, y si el LLM da un valor válido, el débil se retira.

### 5.4 El LLM extractor

Un solo mensaje, temperatura 0, JSON `{"hechos":[{hecho_tipo, valor, cita_textual, confianza}]}`, con la guía
del tipo de documento, reglas cortas (no inventar; dinero en dígitos; fechas como aparecen) y la
descripción de cada campo. Aprendizajes del dueño:

- **Escalera de proveedores** con un transporte único: razonamiento apagado por proveedor, y un predicado de
  «respuesta usable» (algunos modelos devuelven `{}` con HTTP 200 en prompts grandes: se reintenta sin
  `response_format` y luego se baja al siguiente peldaño).
- **Cada modelo lee distinto:** un prompt bueno para uno hizo que otro copiara celdas enteras; una fórmula
  por proveedor, aplicada solo en su peldaño.
- **Nunca valores reales de ejemplo en una descripción:** se copian.
- **Guardas de forma por campo** (una fecha tiene que ser fecha; un código, tener los dígitos que corresponde)
  descartan lo que tiene forma de error.
- **LLM baratos recomendados por las pruebas del dueño:** **Qwen 3.7 Plus** y **MiMo V2.6 Pro** son los únicos
  baratos que rinden como los caros. El dueño reporta, en su despliegue, 97 % a 98 % de precisión de
  extracción por el camino real (PDF de punta a punta) con ellos más el extractor relacional, y que sin los
  LLM la extracción cae a ~7 %: Legere solo no basta, la mezcla es lo que funciona (cifras del documento del
  dueño; **sin medir en este repo**).
- Costo orientativo del dueño: ~6.8 mil tokens de entrada y ~0.8 mil de salida por extracción.

### 5.5 El LLM como juez

En llamadas aparte, el mismo LLM decide lo que las reglas no pueden; en los tres casos la salida mecánica es
el borrador y, si el juez no contesta, queda la mecánica:

1. **Veracidad:** una llamada por documento con el texto y la lista de datos extraídos. Veredictos:
   `correcto` (pasa), `campo_incorrecto`, `valor_incorrecto` y `no_en_documento` (no pasan), `no_seguro`
   (pasa, marcado para revisión). Calibrarlo contra un conjunto etiquetado a mano importó: el dueño reporta
   haber bajado las falsas alarmas del 69 % a ~10 % con ~95 % de recall. Reglas útiles: lo derivado se juzga
   por significado, en la duda `no_seguro` (nunca `no_en_documento`). El juez necesita el pasaje: en
   documentos largos se le manda el encabezado y una ventana alrededor de cada valor (buscada por valor,
   por cita, por dígitos sin separadores y tolerando tildes); sin ella decía «no está» de datos correctos.
2. **Segmentación:** si un PDF puede traer varios documentos (paquete escaneado), la mecánica propone cortes
   por tipo de página y el juez ve el OCR de todas las páginas y decide dónde empieza cada uno. Ventanas de 12
   páginas para paquetes largos. Guarda: si el nombre que dio contradice la etiqueta, se quita el tipo
   («mejor sin tipo que con uno falso»).
3. **Clasificación:** nombre del archivo frente a contenido; el juez entra solo cuando se contradicen.

### 5.6 La escalera de confianza

Cada valor sale con una confianza y, si dos fuentes dan valores distintos para el mismo campo, gana la mayor.
Los números están fijados a propósito para que lo anclado por geometría o aritmética le gane al LLM, y el LLM
le gane a una expresión regular suelta:

| Confianza | Fuente |
|---|---|
| 0.97 | total en números = valor en letras (dos lecturas independientes) |
| 0.96 | número en el título del documento |
| 0.94 | fecha por layout, identificador completo: desde aquí no se le pregunta al LLM |
| 0.93 | LLM, todos los campos del tipo |
| 0.90 a 0.92 | regex sobre texto, pares sin validación cruzada, columnas de tabla |
| 0.85 | columna de una tabla dudosa (los dos motores no coincidieron) |

Orden del flujo: OCR de las páginas imagen, regex determinista, extractor relacional, LLM sobre los campos no
anclados, ceder al LLM los débiles, fundir duplicados por (campo, valor), guardas de valor, juez de
veracidad. Nada se escribe solo en el sistema destino: cada dato se propone y una persona lo acepta.

### 5.7 Lecciones del lado de Legere

- **El modelo de lenguaje en el OCR corrompe números.** El dueño vio beam + KenLM convertir un monto de siete
  cifras en cuatro. Para documentos con montos: OCR plano (greedy, sin LM) y corrección DESPUÉS con
  validadores. En este repo el default ya es greedy sin LM; el LM solo entra si usted lo pide.
- **El preprocesado puede ser el agresor** (ver `LEGERE_PRE=0` en la sección 4).
- **Faltan modelos y no siempre se avisa:** `--tablas` (y `analizar(tablas=True)`) falla con
  `ModelosFaltantesError` si faltan los ONNX de layout/tablas, pero `legere pdf --transcrito` y `legere word`
  siguen en silencio con texto puro, sin tablas nivel 3 ni figuras. Compruebe con `legere info`.
- **El techo en escaneos lo pone la imagen.** Un perfil más pesado no arregla dígitos ilegibles: para eso
  están las validaciones cruzadas (total = letras, dígito de verificación) y el juez. En una revisión a
  ciegas del dueño, las páginas con texto propio salieron completas y las escaneadas tuvieron fallas graves
  de dígitos; el perfil `maximo` no las arregló (sin medir aquí).
- **Medir campos devueltos engaña:** mida precisión con verdad adjudicada, por el camino real, en un conjunto
  nuevo por ronda.

---

## 6. Qué no hacer

- No active INT8, beam `siempre`, perspectiva clásica ni normalización de sombras de fotos: están refutados
  (sección 1.7).
- No use beam con LM para leer documentos con montos; corrija después.
- No suba workers e hilos más allá de los hilos lógicos. Antes de pasar de los repartos medidos (§2.2, §2.3),
  mida.
- No active el arena de ORT en un servicio de larga vida si le importa la RAM.
- No tome una tabla `dudosa` como dato; ni reemplace el texto por markdown en formularios complejos.
- No ponga valores reales de ejemplo en los prompts, ni documentos reales en el repo o en fixtures.
- No dé por bueno un escaneo ilegible porque el OCR devolvió texto: valide con totales cruzados.
- No dependa de PyMuPDF para PDF nativos: no hace falta (sección 3).
- No tome las cifras de la sección 5 como medidas de este repo.

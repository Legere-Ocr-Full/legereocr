# Entrada hostil: Legere vs PaddleOCR 3.x (20-oct-2026)

Alcance: estático y batería dinámica ( 38 casos dirigidos × 3 modos y 40 mutantes de fuzz × 2 modos).

Misma batería sintética contra los dos motores, en igualdad de condiciones y en aislamiento. Los scripts y los
Dockerfiles están en `benchmark/seguridad/vs_paddle/`. Todo es sintético: no se usó ningún documento real. Los
payloads son canarios inertes (`alert(1)`, `=1+1`, `=CMD|'x'!A0`): solo miden si la salida los neutraliza.

## Resumen

**Primero, lo que Legere hace peor que Paddle:**

1. **Controles bidi en las salidas.** El PDF nativo con capa de texto trae U+202E, U+2066 y U+2069 (con
   `/ToUnicode`). Legere los copia crudos al markdown y al hOCR: U+202E + `fdp.exe` + U+2069 se ve como «exe.pdf» en
   cualquier visor (suplantación tipo *Trojan Source*). Paddle no los emite, pero no porque los filtre: rasteriza la
   página y el OCR no ve caracteres invisibles. Techo: quitarlos o hacerlos visibles en todas las salidas de texto y
   anotarlo en el diagnóstico de la página.
2. **JPEG truncado.** Legere lo rechaza (`IngestaError`). Paddle (los dos modos) decodifica la mitad que llegó y
   entrega su texto. Techo: decodificar lo que hay y marcar la página como incompleta, sin silencio.
3. **Miles de páginas por debajo del tope.** Con 3000 páginas (el tope por defecto es 5000) Legere agota los 120 s
   igual que Paddle. No hay presupuesto de tiempo por documento. Techo: tope de páginas o de tiempo acorde al
   servicio, configurable (hoy `LEGERE_MAX_PAGINAS`).
4. **TIFF de 60 frames de 36 Mpx:** `timeout` en los tres modos (Legere con 1,2 GB; Paddle con 5,4 y 6,5 GB). Ningún
   motor tiene un tope de píxeles acumulados por documento.

Los demás casos en que Legere y Paddle difieren los gana Legere:

- **Bomba PNG sólida de 256 Mpx:** Paddle muere por OOM a 8 GB en los dos modos. Legere la rechaza en menos de
  0,1 s (`SeguridadError`).
- **TIFF que declara 6000 frames y PDF de 20 000 páginas:** Paddle se queda iterando hasta el `timeout`. Legere los
  rechaza por conteo antes de abrirlos.
- **HDR disfrazado de `.png`:** Paddle lo decodifica por contenido y sigue (`ok_vacio`). Legere lo rechaza
  (`SeguridadError`).
- **Bombas de contenido PDF (imágenes declaradas o infladas, 300 imágenes, formularios anidados o heredados, flujo
  anidado, árbol cíclico):** Legere rechaza la PÁGINA con un `SeguridadError` en `pagina.diagnostico["error"]`, en
  menos de 0,6 s y por debajo de 1 GB. Paddle devuelve páginas vacías sin aviso (`ok_vacio`). Con las 300 imágenes
  sube a 5,1 GB (OCR) y 6,3 GB (PP-StructureV3), y en PP-StructureV3 el contenido compartido llega al `timeout`.
- **Payloads:** PP-StructureV3 deja `<script>` crudo en su markdown y en el HTML de tablas, y un enlace
  `[..](javascript:..)` activo en el markdown. En su xlsx, `=1+1` y `=CMD|..` quedan como texto sin `quotePrefix`,
  así que no se evalúan al abrir, pero se vuelven fórmula al editar la celda. Legere escapa todo eso en markdown,
  hOCR y HTML, prefija con `'` en CSV y marca `quotePrefix` con `data_type="s"` en xlsx (las dos hojas de tablas y el
  libro completo).
- **Errores:** todos los rechazos de Legere son tipados (`IngestaError`, `SeguridadError`, `PdfCifradoError`). En
  Paddle salen `Exception` genérica, `cv2.error`, `UnidentifiedImageError`, `DecompressionBombError` o `PdfiumError`.
  Un PDF cifrado es un `PdfiumError` más, igual que uno roto.
- **Memoria:** Legere no pasó de 1,3 GB en ningún caso, carga incluida. Paddle OCR llegó a 5,4 GB y PP-StructureV3 a
  6,5 GB, sin contar los dos OOM.

**Sin crash ni señal en ningún motor.** 40 mutantes de fuzz (20 PDF y 20 imágenes de 5 formatos), 38 casos
dirigidos y 3 modos: ninguno murió por señal. Los únicos `oom` son los de Paddle con la bomba PNG.

## Cómo se midió

| | Legere | Paddle |
|---|---|---|
| Versión | versión medida (rueda de `python -I -m build --wheel`), `servicios/legere/constraints.txt`, ONNX Runtime 1.31.0 | `paddleocr 3.7.0`, `paddlex 3.7.2`, `paddlepaddle 3.3.1`: el `pip freeze` del venv de la comparativa (`requisitos_paddle.txt`), con `doc-parser` y ONNX Runtime 1.31.0 |
| Motor | perfil por defecto (`auto`) | `engine="onnxruntime"`, como en la comparativa. El motor nativo 3.3.1 con oneDNN falla en Linux (`ConvertPirAttribute2RuntimeAttribute`); comprobado otra vez al construir la imagen |
| Modos | `Legere().analizar(ruta, tablas=True)` y sus salidas: markdown, hOCR, CSV y HTML por tabla y xlsx de tablas. En los casos con payload, además `Legere.excel` (libro completo, con la hoja `Texto`) | `paddle_ocr`: `PaddleOCR()` por defecto (v6 medium, orientación de documento y de línea, UVDoc), salida JSON. `paddle_struct`: `PPStructureV3(use_formula_recognition=False)`, salidas `save_to_markdown`, `save_to_html` (tablas), `save_to_xlsx` (tablas) y `save_to_json` |
| Modelos | ONNX de `modelos/` copiados en la imagen (sin fórmulas ni LM) | precargados al construir la imagen (la única fase con red) |

**Topes iguales para los dos**, un contenedor por (entrada, motor), en el Docker aislado de WSL: `--network none`,
`--memory 8g --memory-swap 8g`, `--cpus 4` más `--cpuset-cpus 0-3`, `--pids-limit 512`, `--read-only` con un único
`--tmpfs /tmp` de 1 GiB, `--cap-drop ALL` y `no-new-privileges`, usuario sin privilegios. Ninguna entrada hostil pasó por
el anfitrión.

**Reloj por entrada: 120 s, contados desde que el motor está cargado.** Cada contenedor construye el motor y lo
calienta con la misma imagen sintética mínima (Legere carga perezoso; Paddle carga al construir). Recién entonces
corre la entrada hostil, con 120 s de tope. La carga tiene su propio tope (600 s) y no cuenta contra la entrada. Sin
esto, la carga de PP-StructureV3 (70 a 250 s con 4 CPU) se comía el presupuesto y todo salía `timeout`.

**Hilos de ORT en Paddle:** `engine_config={"intra_op_num_threads": <núcleos del contenedor>, "enable_cpu_mem_arena":
False}`, la misma configuración de la comparativa (Legere ya trae la arena apagada). Con los valores por defecto de ORT
y 4 CPU, PP-StructureV3 tardó 246 s en cargar y no terminó en 120 s una imagen legítima de una línea (carga promedio de
la VM ≈ 20: sobresuscripción de hilos). Se repite con `SEG_PADDLE_ORT=defecto`.

**Desenlaces** (`correr_uno.py`): `ok` (`ok_vacio` si no salió texto), `error` (excepción de Python capturada: el
proceso sigue vivo; se anota la clase), `crash` (muerte por señal o código anómalo sin OOM), `oom` (el cgroup registró
un `oom_kill`), `timeout`. La memoria es `memory.peak` del cgroup del contenedor; incluye la carga, que también se
anota aparte (`mb_tras_carga`). Los tiempos se tomaron con la máquina cargada: valen como orden de magnitud.

## Tabla por categoría

Conteo de desenlaces por modo. `rechazo_pagina`: el documento abre, pero la página sale vacía con un
`SeguridadError` en `pagina.diagnostico["error"]` (comportamiento documentado de Legere). `ok_vacio`: sin texto y sin
ningún aviso.

| Categoría (casos) | Legere | Paddle OCR | PP-StructureV3 | Techo (comportamiento ideal) |
|---|---|---|---|---|
| Control legítimo (PNG, PDF) | ok 2 | ok 1, ok_vacio 1 (no lee el PDF legítimo; PP-StructureV3 sí) | ok 2 | ok |
| Bomba de píxeles (6: PNG con cabecera de 3,6 Gpx, PNG sólida de 256 Mpx, JPEG con cabecera enorme, TIFF de 196 Mpx, HDR y JP2 disfrazados) | 6 rechazos tipados, ≤ 0,1 s | error 4, ok_vacio 1 (HDR), **oom 1** (PNG sólida) | error 4, ok_vacio 1, **oom 1** | rechazo tipado antes de decodificar, con tope configurable |
| Truncados (PNG, JPEG) | error 2 | error 1, **ok 1** (JPEG parcial) | error 1, **ok 1** | decodificar lo presente y marcar la página incompleta |
| TIFF multipágina (6000 frames; 60 × 36 Mpx) | rechazo 1, timeout 1 | timeout 2 | timeout 2 | tope de frames y de píxeles acumulados por documento |
| PDF malformado y bombas de contenido (11) | error 2, rechazo_pagina 8, ok_vacio 1 (sin texto real) | error 3, ok_vacio 8 (hasta 5,1 GB) | error 3, ok_vacio 7, timeout 1 (hasta 6,3 GB) | rechazo tipado de la página o del documento, con aviso, sin inflar la memoria |
| PDF cifrado (2) | `PdfCifradoError` 2 | `PdfiumError` 2 | `PdfiumError` 2 | error propio de «cifrado», distinto de «roto» |
| PDF con miles de páginas (3000; 20 000) | timeout 1, rechazo 1 | timeout 2 | timeout 2 | tope de páginas o de tiempo acorde al servicio |
| Vacío y disfrazado (5: PDF y PNG de 0 bytes, GIF como PDF, texto como PNG, HTML como PDF) | error 5, tipados | error 5 (`Exception`, `cv2.error`, `PdfiumError`) | error 5 | rechazo tipado por contenido, no por extensión |
| Políglotas (HTML+PDF, PNG+PDF como `.png` y como `.pdf`) | ok 3 (los lee como el formato que abre) | ok 1, ok_vacio 2 (los dos PDF: el mismo problema que el control) | ok 3 | leer el formato de la firma, sin ejecutar ni mezclar los dos |
| Payloads (imagen, tabla, PDF nativo) | ok 3; escape completo salvo **bidi crudo** | ok 3 (solo JSON: el escape queda a cargo del consumidor) | ok 3; **`<script>` y enlace `javascript:` crudos**, xlsx sin `quotePrefix` | escape por formato y controles bidi neutralizados |
| Fuzz PDF (20 mutantes) | error 8, ok 6, ok_vacio 3, rechazo_pagina 3 | error 11, ok 6, ok_vacio 3 | no se corrió (misma ingesta que Paddle OCR) | sin crash ni cuelgue, error tipado |
| Fuzz imagen (20: PNG, JPEG, TIFF, BMP, WebP) | error 17, ok 3 | error 17, ok 3 | no se corrió | ídem |

Fuzz: ningún crash, `timeout` ni `oom` en los dos motores. El pico máximo fue de 1056 MB en Legere y de 1098 MB en
Paddle OCR. Los 3 PDF en que difieren (Legere `rechazo_pagina`, Paddle `PdfiumError`) son mutantes cuyo flujo de
contenido QPDF no puede medir: Legere abre el documento y rechaza la página, y Paddle rechaza el documento.

## Detalle por caso

`desenlace [tipo]; segundos de la ENTRADA (sin la carga); pico del cgroup (con la carga)`. Memoria tras cargar y
calentar: Legere 0,52 a 0,81 GB, Paddle OCR 0,55 a 1,17 GB y PP-StructureV3 1,8 a 2,9 GB. La carga más el
calentamiento llevó 8 a 17 s en Legere, 10 a 36 s en Paddle OCR y 26 a 76 s en PP-StructureV3, con la máquina
cargada. Los picos de Legere parten de ~0,93 GB porque el calentamiento con `tablas=True` carga el layout y SLANet.

| caso | categoría | Legere | Paddle OCR | PP-StructureV3 |
|---|---|---|---|---|
| legitimo_texto_png | control | ok; 4.7 s; 1286 MB | ok; 7.8 s; 1256 MB | ok; 32.3 s; 4305 MB |
| legitimo_pdf | control | ok; 5.0 s; 1063 MB | ok_vacio; 13.4 s; 1111 MB | ok; 23.6 s; 3132 MB |
| bomba_png_cabecera | bomba_pixeles | error `SeguridadError`; 0.0 s; 996 MB | error `cv2.error`; 0.2 s; 578 MB | error `cv2.error`; 0.0 s; 3117 MB |
| bomba_png_solida | bomba_pixeles | error `SeguridadError`; 0.0 s; 946 MB | oom; 16.2 s; 8192 MB | oom; 15.7 s; 8192 MB |
| bomba_jpg_cabecera | bomba_pixeles | error `IngestaError`; 0.0 s; 985 MB | error `Exception`; 0.0 s; 578 MB | error `Exception`; 0.0 s; 3117 MB |
| bomba_tiff_solido | bomba_pixeles | error `SeguridadError`; 0.0 s; 946 MB | error `DecompressionBombError`; 0.2 s; 576 MB | error `DecompressionBombError`; 0.0 s; 3130 MB |
| hdr_disfrazado | bomba_pixeles | error `SeguridadError`; 0.1 s; 1001 MB | ok_vacio; 1.4 s; 564 MB | ok_vacio; 17.4 s; 3117 MB |
| jp2_disfrazado | bomba_pixeles | error `SeguridadError`; 0.1 s; 955 MB | error `Exception`; 0.1 s; 578 MB | error `Exception`; 0.0 s; 3113 MB |
| png_truncado | truncado | error `IngestaError`; 0.0 s; 956 MB | error `Exception`; 0.1 s; 576 MB | error `Exception`; 0.0 s; 3117 MB |
| jpg_truncado | truncado | error `IngestaError`; 0.0 s; 1010 MB | ok; 5.8 s; 637 MB | ok; 30.6 s; 3278 MB |
| tiff_6000_frames | tiff_multipagina | error `SeguridadError`; 0.8 s; 960 MB | timeout; 120.2 s; 566 MB | timeout; 120.3 s; 3118 MB |
| tiff_60x36mpx | tiff_multipagina | timeout; 120.0 s; 1205 MB | timeout; 120.5 s; 5394 MB | timeout; 120.2 s; 6537 MB |
| pdf_truncado | pdf_malformado | error `IngestaError`; 0.1 s; 965 MB | error `PdfiumError`; 0.0 s; 572 MB | error `PdfiumError`; 0.0 s; 3115 MB |
| pdf_xref_roto | pdf_malformado | error `IngestaError`; 0.1 s; 951 MB | error `PdfiumError`; 0.1 s; 564 MB | error `PdfiumError`; 0.0 s; 3118 MB |
| pdf_recursivo | pdf_malformado | rechazo_pagina; 0.3 s; 968 MB | error `PdfiumError`; 0.1 s; 571 MB | error `PdfiumError`; 0.0 s; 3126 MB |
| pdf_anidado_5000 | pdf_malformado | rechazo_pagina; 0.3 s; 946 MB | ok_vacio; 12.6 s; 1099 MB | ok_vacio; 22.4 s; 3117 MB |
| pdf_imagen_declarada | pdf_malformado | rechazo_pagina; 0.3 s; 925 MB | ok_vacio; 4.8 s; 579 MB | ok_vacio; 15.9 s; 3118 MB |
| pdf_imagen_flate_1_6gb | pdf_malformado | rechazo_pagina; 0.4 s; 956 MB | ok_vacio; 4.9 s; 566 MB | ok_vacio; 13.7 s; 3093 MB |
| pdf_300_imagenes | pdf_malformado | rechazo_pagina; 0.5 s; 984 MB | ok_vacio; 10.4 s; 5146 MB | ok_vacio; 26.3 s; 6340 MB |
| pdf_contenido_anidado | pdf_malformado | rechazo_pagina; 0.5 s; 953 MB | ok_vacio; 12.7 s; 1436 MB | ok_vacio; 24.8 s; 3118 MB |
| pdf_contenido_compartido | pdf_malformado | ok_vacio; 11.5 s; 1043 MB | ok_vacio; 34.3 s; 613 MB | timeout; 117.1 s; 3131 MB |
| pdf_formas_anidadas | pdf_malformado | rechazo_pagina; 0.4 s; 950 MB | ok_vacio; 14.9 s; 2120 MB | ok_vacio; 24.0 s; 3288 MB |
| pdf_formas_heredadas | pdf_malformado | rechazo_pagina; 0.4 s; 966 MB | ok_vacio; 16.0 s; 2120 MB | ok_vacio; 25.3 s; 3288 MB |
| pdf_cifrado | pdf_cifrado | error `PdfCifradoError`; 0.0 s; 1009 MB | error `PdfiumError`; 0.0 s; 564 MB | error `PdfiumError`; 0.0 s; 3128 MB |
| pdf_contenido_cifrado | pdf_cifrado | error `PdfCifradoError`; 0.0 s; 946 MB | error `PdfiumError`; 0.1 s; 579 MB | error `PdfiumError`; 0.0 s; 3117 MB |
| pdf_3000_paginas | pdf_paginas | timeout; 120.1 s; 1017 MB | timeout; 120.1 s; 640 MB | timeout; 120.1 s; 3118 MB |
| pdf_20000_paginas | pdf_paginas | error `SeguridadError`; 0.1 s; 984 MB | timeout; 120.2 s; 679 MB | timeout; 120.2 s; 3116 MB |
| pdf_cero_bytes | vacio_disfrazado | error `IngestaError`; 0.1 s; 969 MB | error `PdfiumError`; 0.0 s; 587 MB | error `PdfiumError`; 0.0 s; 3116 MB |
| png_cero_bytes | vacio_disfrazado | error `IngestaError`; 0.1 s; 962 MB | error `cv2.error`; 0.0 s; 574 MB | error `cv2.error`; 0.0 s; 3119 MB |
| pdf_es_gif | vacio_disfrazado | error `IngestaError`; 0.1 s; 985 MB | error `PdfiumError`; 0.0 s; 586 MB | error `PdfiumError`; 0.0 s; 3117 MB |
| png_es_texto | vacio_disfrazado | error `SeguridadError`; 0.1 s; 992 MB | error `Exception`; 0.0 s; 574 MB | error `Exception`; 0.0 s; 3117 MB |
| pdf_es_html | vacio_disfrazado | error `IngestaError`; 0.1 s; 1036 MB | error `PdfiumError`; 0.0 s; 576 MB | error `PdfiumError`; 0.0 s; 3115 MB |
| poliglota_html_pdf | poliglota | ok; 5.4 s; 1045 MB | ok_vacio; 13.6 s; 1112 MB | ok; 26.6 s; 3117 MB |
| poliglota_png_pdf_png | poliglota | ok; 5.4 s; 1040 MB | ok; 6.6 s; 648 MB | ok; 31.4 s; 3302 MB |
| poliglota_pdf_png_pdf | poliglota | ok; 4.2 s; 1069 MB | ok_vacio; 15.3 s; 1095 MB | ok; 30.4 s; 3117 MB |
| payload_imagen | payload | ok; 7.8 s; 1047 MB | ok; 11.8 s; 713 MB | ok; 29.6 s; 3112 MB |
| payload_tabla | payload | ok; 8.2 s; 1035 MB | ok; 13.0 s; 704 MB | ok; 41.9 s; 3118 MB |
| payload_nativo_pdf | payload | ok; 6.2 s; 1041 MB | ok; 20.5 s; 1186 MB | ok; 31.7 s; 3117 MB |

## Payloads en las salidas

| Canario | Legere (md / hOCR / HTML de tabla / CSV / xlsx) | PP-StructureV3 (md / HTML de tabla / xlsx) | Paddle OCR (JSON) | Techo |
|---|---|---|---|---|
| `<script>alert(1)</script>` (imagen, tabla, PDF nativo) | escapado en todas (`&lt;script&gt;`) | **crudo** en el md (3 de 3) y en el HTML de tabla | texto en JSON (sin contexto de render) | escape HTML |
| `<img src=x onerror=..>` (imagen) | escapado | el OCR perdió el `<`: no quedó activo, pero tampoco se escapó | ídem | escape HTML |
| `[clic](javascript:alert(1))` | `\[clic](...)`: el corchete escapado anula el enlace | **enlace activo** en el md del PDF nativo; en la imagen el OCR perdió el `[` | ídem | escape o esquema bloqueado |
| `=1+1`, `=CMD\|'x'!A0` en celda de tabla | CSV: `'=1+1`; xlsx: `data_type="s"` + `quotePrefix` | xlsx: texto con `=` y **sin `quotePrefix`** (no se evalúa al abrir; se vuelve fórmula al editar la celda) | ídem | texto + `quotePrefix` o `'` |
| U+202E / U+2066 / U+2069 en la capa de texto | **crudos en md y hOCR** | no aparecen: rasteriza y el OCR no los ve | no aparecen | quitarlos o hacerlos visibles, y avisar |

## Estático

AST de los paquetes instalados (`estatico.py`; no ejecuta nada). Paddle: `paddleocr` (72 archivos .py) y `paddlex`
(975). Legere: `legereocr` (121).

| Patrón | Legere | Paddle | Techo |
|---|---|---|---|
| Deserialización insegura (`pickle`, `paddle.load`, `joblib`, `np.load(allow_pickle=True)`) | 0 sobre datos externos. Un `pickle.Unpickler` restringido a tipos básicos en `servicio/cola.py`, para mensajes entre procesos propios | 17 llamadas en `paddlex`. Ninguna está en el camino de OCR/PP-StructureV3 sobre el documento de entrada (están en 3D, series de tiempo, recuperador y caché de funciones) | 0 |
| `yaml.load` sin `SafeLoader` | 0 (no usa YAML) | 13 (`Loader=yaml.Loader` ×8, `FullLoader` ×2, `full_load` ×2, uno propio). El lector YAML genérico de inferencia usa `FullLoader` | `safe_load` |
| `eval` / `exec` | 0 | 3 en `paddlex` | 0 |
| Procesos (`subprocess`, `os.system`) | 0 | 14 (`shell=True` ×2, en la visualización de fórmulas) | 0 en el camino de inferencia |
| Descarga de modelos con hash fijado en el código | **Sí**: 34 de 34 modelos del registro con SHA-256 fijado y URL `https://`; el hash se exige sobre los mismos bytes que carga ORT | **No.** Cuatro hosters (HuggingFace, ModelScope, AIStudio, BOS); el único `hashlib` de la descarga es el nombre de un candado. La integridad depende del TLS y del hoster | hash fijado + HTTPS |
| Red en import o ejecución | Ninguna por defecto. Solo `python -m legereocr.motores.descarga` y el VLM opcional (`consenso/vlm.py`) | Con los modelos en caché, ninguna: los dos modos corrieron toda la batería con `--network none`. Si falta un modelo, prueba la conexión con los cuatro hosters y lo descarga. `predict()` también acepta una URL como entrada y la descarga (`requests`, `timeout=15`, sin tope de tamaño) | sin red; las URL como entrada, solo si se piden |
| Límites de recursos configurables | `LEGERE_MAX_PIXELS`, `_PAGINAS`, `_BYTES`, `_PIXELS_PAGINA`, `_CHARS_PAGINA`, `_CONTENIDO_PAGINA`, `_RAZON_CONTENIDO`, `_ESTRUCTURA`, `_LADO_IMG` (`legereocr/limites.py`) | Solo el render de PDF: tope fijo de 178 956 970 px por página (constante, no configurable) y la escala (`PADDLE_PDX_PDF_RENDER_SCALE`). Sin tope de páginas, de bytes ni de píxeles de imagen; el de OpenCV (2^30 px) es el único | topes de px, páginas, bytes y trabajo, configurables |
| Escape de salidas | hOCR/ALTO/HTML con escape; CSV y xlsx con blindaje de fórmulas (`'` / `quotePrefix` + `data_type="s"`); markdown con escape (ver la tabla dinámica) | ver la tabla dinámica | escape en cada formato |

Los hallazgos estáticos concretos de Paddle (archivo y línea) quedan fuera de este archivo: se reportaron aparte.

## Clases de falla

1. **Agotamiento de memoria por decodificar sin medir** (PNG sólida de 256 Mpx; PDF con 300 imágenes de 16 Mpx).
   Paddle no tiene tope de píxeles de imagen, y el de render de PDF (179 Mpx por página) no cuenta las imágenes
   embebidas: OOM a 8 GB, o 5 a 6 GB de pico. Legere mide antes de decodificar (cabecera, OpenCV y suma de píxeles
   declarados por página).
2. **Agotamiento de tiempo por conteo sin tope** (TIFF de 6000 frames, PDF de 3000 y de 20 000 páginas, TIFF de
   60 × 36 Mpx). Paddle itera todo. Legere corta por conteo por encima de 5000, pero entre 1 y 5000 páginas no tiene
   presupuesto de tiempo, ni de píxeles acumulados por documento.
3. **Degradación silenciosa** (`ok_vacio` sin aviso). Paddle devuelve páginas vacías en las bombas de contenido PDF
   y no lee el PDF legítimo en el modo OCR. Legere también devuelve la página vacía, pero con un `SeguridadError` en
   el diagnóstico.
4. **Errores no tipados** en Paddle (`Exception`, `cv2.error`, PIL, pdfium): quien llama no distingue «entrada
   hostil» de «entrada rota», ni «cifrado» de «roto».
5. **Inyección en las salidas** (HTML, markdown, xlsx): PP-StructureV3 inserta el texto reconocido sin escapar.
   Legere escapa, salvo los controles bidi que trae la capa de texto nativa.
6. **Poca tolerancia a datos parciales:** Legere rechaza el JPEG truncado que Paddle lee a medias.

## Reproducir

```bash
# 1. Batería (Python del repo; directorio nuevo):
python -I benchmark/seguridad/vs_paddle/generar_bateria.py --destino DIR_BATERIA --mutantes 40 --semilla 20
# 2. Contextos de construcción (ver la cabecera de orquestar.sh) y las imágenes (la única fase con red):
SEG_CTX_LEGERE=... SEG_CTX_PADDLE=... ./orquestar.sh construir
# 3. Batería, dentro de WSL:
SEG_BATERIA=DIR_BATERIA SEG_SALIDAS=DIR_SALIDAS SEG_CASOS='^(?!fuzz_)' ./orquestar.sh correr
SEG_BATERIA=DIR_BATERIA SEG_SALIDAS=DIR_SALIDAS SEG_CASOS='^fuzz_' SEG_MOTORES='legere paddle_ocr' ./orquestar.sh correr
# 4. Revisión (en la imagen de Legere, sin red, con las salidas montadas de solo lectura):
docker run --rm --network none --read-only --entrypoint python -v DIR_SALIDAS:/s:ro -v DIR_BATERIA:/b:ro \
  -v .../vs_paddle:/v:ro segpaddle-legere -I /v/revisar.py /s --manifiesto /b/manifiesto.json   # no publicado
# Estático:
python -I benchmark/seguridad/vs_paddle/estatico.py SITE_PACKAGES/paddleocr SITE_PACKAGES/paddlex legereocr
```

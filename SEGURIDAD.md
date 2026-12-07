# SEGURIDAD — LegereOCR

Política de seguridad de la librería **LegereOCR**. Documento vivo; refleja el
estado del código a octubre de 2026. Toda defensa descrita aquí
tiene un test que demuestra (a) que el ataque se bloquea y (b) que el uso
legítimo sigue funcionando — ninguna afirmación va sin su prueba ejecutada.

---

## 1. Modelo de amenazas

**LegereOCR es un SERVICIO EXPUESTO.** En producción procesa documentos de
TERCEROS: PDFs e imágenes que llegan de fuera y que la librería abre con
parsers escritos en C (PDFium vía `pypdfium2`, Pillow, OpenCV y, si se instala el
extra opcional, libheif vía `pillow-heif`) — código con
historial de CVEs. La entrada es, por tanto, **NO confiable**.

Dos principios gobiernan el diseño defensivo:

1. **Todo documento de entrada es HOSTIL hasta probar lo contrario.** No se
   confía en cabeceras, dimensiones declaradas, número de páginas, capa de
   texto nativa, ni en el contenido reconocido por el OCR. Cada uno es un
   vector potencial y se valida o neutraliza antes de usarse.

2. **El daño se CONTIENE además de prevenirse.** No basta con intentar evitar
   un fallo: cuando algo sale mal, el radio de explosión está acotado —
   límites de recursos POR DOCUMENTO, sin ejecución de contenido, sin escritura
   fuera del destino explícito, y aislamiento de la página podrida (una página
   hostil no tumba el lote ni contamina las siguientes).

### Qué NO es parte del modelo (alcance)

- La librería **no** es un sandbox. Asume que el operador la despliega dentro de
  uno (ver §4, "Recomendación de despliegue"). Las defensas reducen la
  superficie y contienen el daño, pero la última línea de aislamiento es el
  proceso/contenedor del operador.
- El operador es de confianza: las rutas de SALIDA que él indica
  explícitamente (`-o`, `--json`, `salida=`) son su intención autorizada, no un
  vector (ver §2, VECTOR 4).

---

## 2. Defensas implementadas (inventario por vector)

Cada fila lista qué bloquea la defensa y dónde está su test. Los archivos de
tortura son SINTÉTICOS (numpy/Pillow/pikepdf/struct), viven en
`benchmark/seguridad/` (gitignored) y comparten exactamente los bytes con los
tests vía el generador `benchmark/seguridad/generar_entrada.py`.

### VECTOR 1 — Entrada hostil (parsers en C)

Módulo central: `legereocr/limites.py` (topes por documento) + guardias en
`legereocr/ingesta/`.

| Ataque | Defensa | Dónde / test |
|---|---|---|
| **Bomba de descompresión** (PNG/TIFF de ~140 B que declara 60000×60000 → ~10 GB en BGR → OOM) | Verificación de píxeles por la **CABECERA** (`_dimensiones_cabecera`), ANTES de decodificar. Rechazo con `SeguridadError`. Defensa en profundidad: si la cabecera miente/ilegible, guardia post-decode sobre `img.shape`. Cubre el camino de OpenCV (`cv2.imdecode`), que no tiene protección propia | `limites.verificar_pixeles`; `ingesta/imagenes.py::leer_imagen_y_dpi` (guardia de cabecera y post-decode), `_dimensiones_cabecera`; `tests/test_seguridad_entrada.py::test_bomba_*` |
| **Enjambre de imágenes medianas en UNA página PDF** (cientos de imágenes de 4000×4000 en pocos MB de archivo: pdfium decodifica y cachea cada una al renderizar; medido 5.4 GB con 300 imágenes en 4.7 MB, y >6 GB en otros casos) | Antes de renderizar, se suman los `ancho·alto` DECLARADOS (sin decodificar) de las imágenes de la página y se rechaza con `SeguridadError` si superan `LEGERE_MAX_PIXELS_PAGINA` (def. 300 Mpx; `0` desactiva). Entran los objetos imagen que lista pdfium y, recorriendo con QPDF los recursos que la página USA, lo que pdfium decodifica sin listarlo: `/SMask` y `/Mask` de cada imagen, patrones de mosaico, glifos Type3, grupos de máscara suave (`ExtGState`) y apariencias de anotaciones (antes contaban 0 px: 960 Mpx pasaban en 937 KiB). La poda de recursos es en memoria, así que un diccionario compartido por todas las páginas no se le cobra entero a cada una (muestra real: 668 páginas, 0 rechazos nuevos, mediana 0.05 ms por página); un grafo de más de 100 000 objetos se rechaza. No cubre las imágenes en línea (`BI … EI`) de esos flujos auxiliares (§4). Va además del tope del bitmap de salida (MediaBox × zoom contra `LEGERE_MAX_PIXELS`: a DPI adaptativo el zoom se reduce, a DPI fijo se rechaza la página) | `limites.verificar_pixeles_pagina`; `ingesta/pdf.py::_pixeles_imagenes`, `_pixeles_fuera_de_pdfium`, `_renderizar`; `tests/test_seguridad_entrada.py::test_pdf_muchas_imagenes*`, `test_pdf_imagenes_que_pdfium_no_lista*`, `test_pdf_recursos_compartidos*` |
| **Formato que Pillow no mide / archivo políglota** (Radiance HDR con extensión `.png`: OpenCV elige el decodificador por el contenido, Pillow no lo reconoce, la cabecera daba 0×0 y la imagen se decodificaba sin tope) | Lista blanca por bytes mágicos (PNG, JPEG, TIFF, BMP, WebP; HEIC solo por su extensión) ANTES de decodificar; Pillow debe medir dimensiones > 0 con el MISMO formato que la firma (JPEG 2000, HDR, PFM, EXR… se rechazan con `SeguridadError`); tras `cv2.imdecode` las dimensiones deben ser las de la cabecera (si no: políglota, `SeguridadError`). Además `import legereocr` fija `OPENCV_IO_MAX_IMAGE_PIXELS` = `LEGERE_MAX_PIXELS` si cv2 aún no estaba cargado (OpenCV lo lee una vez); la variable es del PROCESO, así que también rige para el cv2 del programa que importa Legere (fijarla antes para otro valor) | `ingesta/imagenes.py::validar_cabecera`; `legereocr/__init__.py`; `tests/test_seguridad_entrada_limites.py` (HDR, JP2, políglota, formatos legítimos idénticos) |
| **Bomba en el CONTENIDO de la página** (flujo `[/FlateDecode /FlateDecode]` de 1.3 KB con 240 MB de operadores: 244 s de render; Form XObjects anidados 3×100 en 2.5 KB: más de 4 GB al ABRIR la página con pdfium, que analiza cada invocación) | Presupuesto de trabajo medido con QPDF ANTES de `doc[i]` (librería, CLI y servicio): bytes descomprimidos del contenido y de cada forma por invocación (memo, 1024 de costo fijo por `Do`, ciclos = 0), glifos Type3, patrones, máscaras de `ExtGState` y apariencias de anotaciones; la descompresión es en streaming con tope (Flate, LZW, ASCII85, ASCIIHex, RunLength, predictores). Tope por página `LEGERE_MAX_CONTENIDO_PAGINA` (def. 32 MiB; máximo real medido 535 KB) y por documento `LEGERE_MAX_RAZON_CONTENIDO` (def. 100× el tamaño del archivo; real máx. 6.2×; corta el flujo compartido por muchas páginas). El PDF cifrado se mide descifrado en memoria. Si QPDF no puede medir, la página se rechaza (cierre por defecto; `0` desactiva) | `ingesta/presupuesto.py`; `ingesta/pdf.py::verificar_contenido`; `limites.py`; `tests/test_seguridad_entrada_limites.py` |
| **Grafo de recursos desmesurado** (un `/Font` compartido de 200 000 entradas: 2.75 s/pág; una forma que la página NO usa con 200 MB de operadores en un PDF de 410 KB: 40 s/pág, porque la poda de QPDF copiaba /Font y /XObject enteros y analizaba todas las formas alcanzables, usadas o no, fuera del presupuesto de contenido) | Antes de la poda de QPDF se mide lo que recorrería (entradas de /Font y /XObject, formas alcanzables y sus bytes descomprimidos con tope), una vez por diccionario compartido; si pasa de 4096 entradas, 1024 formas o 16 MiB, la página se poda por los nombres de su contenido (ya medido). El escaneo de fuentes corta de verdad en 400 (antes solo entre diccionarios) y recuerda la clase de cada fuente por objeto; si hay más, la capa nativa no se certifica y la página va a OCR con aviso. Máximos en 2065 páginas reales: 58 entradas, 3 formas, 473 KB; salida idéntica en todas. El residuo de pdfium (re-analizar el `/Resources` compartido en cada página de OCR) se cerró en la fila «Documento reabierto por página de OCR» | `ingesta/pdf.py::_poda_acotada`, `_recursos_por_nombres`, `_fuentes_sin_unicode`; `tests/test_seguridad_recursos_pdf.py` |
| **Anotaciones desmesuradas** (un `/Annots` compartido de 300 000 referencias a la misma anotación, 2.1 MB: `getAllPages` de QPDF analizaba las anotaciones de todo el documento al abrir —81 s—, la medición las recorría en cada página —más de 420 s y 8 GB, muerto por el tope— y pdfium dibujaba cada referencia: 16 s por página) | Las páginas se enumeran sin `pdf.pages` ni `inherit_page_attributes` (recorrido propio del árbol, en el orden de pdfium y sin ciclos). Antes de medir, `len(/Annots)`: cada referencia cuesta una invocación (1024) contra el MISMO presupuesto del documento que la poda (razón × bytes del archivo, piso: una página); más de 2048 en una página o el presupuesto agotado → las anotaciones de esa página se ignoran (ni se miden ni pdfium las dibuja; la página sigue, a OCR o nativa) con un aviso por documento. Medido: 0.12 s/pág y 0.84 GB de pico | `ingesta/pdf.py::_anotaciones_acotadas`, `_paginas_qpdf`, `dibujar_anotaciones`; `salidas/figuras_doc.py`; `tests/test_seguridad_anotaciones_apertura.py` |
| **Documento reabierto por página de OCR** (pdfium vuelve a analizar en cada apertura lo que comparten las páginas: un `/Resources` de 200 000 fuentes, 2.21 s/pág; y a inflar un flujo de objetos `/ObjStm` de relleno, 0.65 s/pág con 200 MB en 200 KB) | Un documento pdfium por iterador y ventana de 32 páginas, cargado EN MEMORIA (≤ 64 MiB; más grande: por archivo y cerrado al final de cada lote, como antes): el archivo nunca queda abierto entre un `yield` y el siguiente. Lo referencia el módulo, así que el gc nunca lo finaliza sin el candado; al abandonar el iterador se cierra en el acto si el candado está libre o lo cierra la siguiente entrada a pdfium (`_POR_CERRAR`). Bitmaps idénticos byte a byte. Medido: 0.34 s/pág y 0.23 s/pág | `ingesta/pdf.py::_DocumentoIterador`, `_cerrar_pendientes`; `tests/test_seguridad_anotaciones_apertura.py`, `tests/test_concurrencia_recursos.py` |
| **Flujos de estructura inflables** (`/ObjStm` o `/XRef` con relleno Flate ~1000:1: 1 MB de archivo -> 2.3 GB y 3.9 s solo en `pikepdf.open`, 2.0 GB en abrir con pdfium, 4.06 GB en la ingesta; `[/FlateDecode /FlateDecode]`: 2.5 KB -> 1 GB; también con `/Type` falso, nombres con escapes `#xx`, el propio flujo xref y la xref rota que obliga a reconstruir) | Ninguna de las dos librerías expone un tope del tamaño decodificado (medido: pikepdf y pypdfium2 no lo tienen), así que ANTES de entregar el archivo a cualquiera de las dos se lee como bytes (`mmap`) y se mide cada flujo con clave `/First` o `/W` o nombre `/ObjStm`/`/XRef` en el primer nivel de un diccionario seguido de `stream` (cubre lo que cita la xref y lo que encuentra una reconstrucción), inflando con zlib por trozos hasta el tope. Σ inflado > `LEGERE_MAX_ESTRUCTURA` (64 MiB; máximo real 1.22 MB en 93 PDF), un filtro distinto de un `/FlateDecode` o una estructura no medible (presupuesto de análisis de un token por byte, piso 2 M; tokenizador sin retroceso exponencial): `SeguridadError` antes de abrir. Cifrado: el `/XRef` se mide; el `/ObjStm` cifrado no (ver §4). Una vez por archivo (caché por ruta, tamaño y mtime). Los 7 hostiles se rechazan en 0.16-0.30 s sin RAM extra | `ingesta/estructura.py`, llamado desde `_abrir`, `_abrir_qpdf`, firmas, anonimización y PDF buscable; `tests/test_seguridad_estructura.py` |
| **Entradas a pdfium fuera de la ingesta** (figuras de Word/Excel, anonimización, verificación previa del servicio) | Abren la página con `pagina_validada` / `verificar_contenido` (bytes, presupuesto de contenido y rango) bajo `_BLOQUEO_PDFIUM`; las figuras y el re-render de la anonimización verifican también los píxeles de la página. La verificación del servicio usa la misma apertura (`_abrir`) y la misma validación de cabecera que la ingesta | `salidas/figuras_doc.py`; `anonimizar.py`; `servicio/trabajador.py::verificar_entrada`; tests A2 |
| **Capa de texto desmesurada** (una página PDF con millones de caracteres en su capa nativa: RAM y tiempo de extracción) | Se cuentan los caracteres ANTES de extraerlos; la página que supera `LEGERE_MAX_CHARS_PAGINA` (def. 200 000; `0` desactiva) se rechaza con `SeguridadError`, que cae solo en esa página | `limites.verificar_chars_pagina`; `ingesta/pdf.py::_extraer_texto`; `tests/test_seguridad_ingesta_nativa.py` |
| **Multipágina abusivo** (PDF/TIFF que declara millones de páginas/frames) | Tope del número de páginas evaluado con el **conteo barato de cabecera** (`len(doc)` de pdfium, nº de IFDs de TIFF) ANTES de iterar — la ingesta sigue perezosa, pero ni se entra al bucle | `limites.verificar_paginas`; `ingesta/__init__.py` (`_iterar_imagen`), `ingesta/pdf.py` (`iterar_paginas_pdf`); `tests/test_seguridad_entrada.py::test_*frames*`, `test_pdf_muchas_paginas*` |
| **Miles de páginas por debajo del tope** (3000 páginas mínimas, bajo `LEGERE_MAX_PAGINAS`: en la batería contra Paddle de oct-2026 agotaban los 120 s sin entregar nada) | Presupuesto de reloj por documento `LEGERE_MAX_SEGUNDOS` (apagado en la librería; el servicio lo enciende al 80 % de su plazo). Vencido, la fuente deja de entregar páginas y se cierra en el acto, las que ya estaban en vuelo terminan (el exceso es, a lo sumo, el de esas páginas: el presupuesto no interrumpe una página en curso, eso lo acotan los topes por página) y sale el resultado PARCIAL: una página marca con `TiempoAgotadoError` en `diagnostico["error"]` y `diagnostico["tiempo_agotado"]` (límite, transcurrido, páginas procesadas, primera omitida), lo mismo en `Documento.diagnostico`. Un documento que termina justo al vencer no sale parcial (se pide la página siguiente para saberlo). El estado es de la llamada y solo lo toca el hilo que consume el pool: sin carreras entre documentos ni entre archivos de un lote (un reloj por archivo). La anonimización se niega a publicar un parcial y su verificación por re-OCR falla si la relectura quedó incompleta (falla cerrado) | `limites.PresupuestoTiempo`; `api._paginas_desde_crudas`, `_consumir_con_imagenes`, `pdf_buscable`, `lote._aplanar`, `anonimizar`; `tests/test_seguridad_presupuesto.py` |
| **Píxeles acumulados** (TIFF de 60 frames de 36 Mpx: cada frame pasa `LEGERE_MAX_PIXELS`, el documento entero agotaba el plazo) | `LEGERE_MAX_PIXELS_DOC`: suma de las cabeceras de todas las páginas pedidas ANTES de decodificar (frames de imagen/TIFF; en PDF, el render previsto de cada página, cota superior porque las nativas no se renderizan; el conteo de páginas se verifica antes para no recorrer millones). APAGADO por defecto: el TIFF hostil suma 2.2 Gpx y 5000 páginas A4 legítimas a 300 DPI suman 43 Gpx, ningún valor separa los dos; el control real es el tiempo | `limites.verificar_pixeles_doc`; `ingesta/__init__.py::_iterar_imagen`, `ingesta/pdf.py::iterar_paginas_pdf`; `tests/test_seguridad_presupuesto.py` |
| **JPEG truncado** (descarga cortada: se rechazaba entero; Paddle leía la mitad) | Si libjpeg no entrega nada, se reintenta UNA vez con el marcador EOI añadido: las filas presentes se leen, el resto queda gris y la página lleva `diagnostico["imagen_truncada"]`. Mismos topes: la cabecera se mide antes y lo decodificado debe medir lo mismo; un corte dentro de la cabecera sigue rechazado; el PNG truncado también (Paddle tampoco lo lee) | `ingesta/imagenes.py::_leer_imagen`; `tests/test_seguridad_truncado.py` |
| **Archivo gigante** (entrega de GB a un parser en C) | Tope de bytes del archivo en disco, primera barrera barata antes de tocar parser alguno | `limites.verificar_bytes`; `ingesta/__init__.py` (`iterar_paginas`); `tests/test_seguridad_entrada.py::test_tope_de_bytes*` |
| **PDF malformado / truncado / xref roto / cíclico / anidado** | Degradan a `IngestaError` tipado al abrir o se difieren a `.imagen`; nunca crash, cuelgue (cota de tiempo en test) ni recursión infinita | `ingesta/pdf.py`; `tests/test_seguridad_entrada.py::test_pdf_malformado*`, `test_pdf_ciclico*` |
| **PDF cifrado** | Subclase dedicada `PdfCifradoError` (distinguible sin parsear inglés); `password=` para abrirlo si es legítimo | `ingesta/pdf.py`; `tests/test_seguridad_entrada.py::test_pdf_cifrado*` |
| **Calco vectorial de ruido, tableros o motas** (`legere svg`/`pdf_vectorial`: un PNG de 4.8 KB con un tablero de píxel daba 5 M huecos y más de una hora en `findContours`; N páginas de ruido, N x 64 MiB) | Topes por página `LEGERE_SVG_MAX_CONTORNOS` (manchas de la captura y manchas y huecos de la rejilla ampliada), `_CURVAS`, `_SEGUNDOS` (reloj por lote) y `_BYTES`; por documento `LEGERE_SVG_MAX_BYTES_DOC` y `LEGERE_MAX_SEGUNDOS`; todos avisan en `pagina.diagnostico['vectorial']` | `salidas/_calco.py`, `_vectorial.py` / `tests/test_seguridad_svg_auditoria.py` |
| **Una salida que pisa el documento de entrada** (`salida` apunta al origen, con otra capitalización o con el nombre numerado `_p002`; en la API `pdf_transcrito`, `word`, `excel`, `reinsertar` y `traducir` no lo comprobaban hasta el 23-oct-2026) | `salidas/_origen.py::comprobar_no_es_origen`: `ValueError` ANTES de pagar el OCR (fachada) y antes del primer byte (cada escritor); la CLI lo impide en todos los comandos con salida; `pdf_buscable` en modo `fiel` sobre un `.pdf` es la única excepción, por diseño | `salidas/_origen.py` / `tests/test_seguridad_origen_salidas.py` |

**Fotos de celular (HEIC, EXIF, rutas degeneradas).**

- **HEIC** es un extra OPCIONAL: solo se decodifica si `pillow-heif` está instalado
  y `LEGERE_HEIC` no vale `0` (kill-switch); si no, la imagen falla con el
  `IngestaError` de formato no soportado. Añade libheif (otro parser en C) a la
  superficie, pero pasa por el MISMO guardia de píxeles: las dimensiones se leen de
  la cabecera con Pillow (con el lector HEIC ya registrado) ANTES de decodificar, y
  se repite la verificación sobre el array decodificado (`ingesta/imagenes.py`).
- **EXIF**: de los metadatos solo se usan la orientación, el DPI (se descartan
  valores fuera de 25-2400) y tres señales de cámara (Make, Model, tiempo de
  exposición) para decidir si la imagen es una foto. Ningún otro campo (GPS, texto
  libre) decide rutas, nombres de archivo ni contenido de salida.
- **Rutas degeneradas del camino de fotos** (corregidas): imágenes de 1 px o
  cuadriláteros de lado nulo ya no lanzan `ZeroDivisionError`/`cv2.error`; los fallos
  de OpenCV/UVDoc se tratan como «escaneo» y la página sigue. Medido
  con 1500 imágenes aleatorias de 1 a 120 px: 0 fallas (antes 40). Test:
  `tests/test_foto.py`.

**Cableado en la fachada** (`Legere.analizar/iterar/texto/pdf_buscable`): los
mismos límites aplican por el camino que usa un servicio real, con dos
propiedades: rechazo de **documento entero** tipado ANTES de pagar OCR (no
degrada a N páginas vacías "exitosas"), y **aislamiento de página podrida** (un
límite de seguridad violado en UNA página de un multipágina cae en
`diagnostico["error"]`; las demás se procesan). Tests:
`tests/test_seguridad_integracion.py`.

#### Firmas digitales del PDF (integridad, no es un vector de ataque)

Un PDF con firma criptográfica (`/Sig`, `/ByteRange`, certificación `/DocMDP`) **pierde la
validez de la firma** si una salida de Legere lo reescribe (`pdf_buscable` en cualquier modo,
`pdf_transcrito`: ambos guardan el PDF completo con pikepdf). `legereocr/ingesta/firmas.py` lo
detecta en la ingesta, deja el resultado en `Documento.diagnostico["firmas"]` (`firmado`,
`n_firmas`, `certificacion`, `nivel_docmdp`, `revisiones_posteriores`, `invalida_al_reescribir`)
y, cuando la salida reescribe, emite un log WARNING y un `FirmaInvalidadaWarning`. **No se niega la
operación ni se valida la cadena de certificados**: conserve el original firmado como prueba.
Tratamiento de entrada hostil: el árbol `/AcroForm` se recorre con tope de nodos (5000) y de
profundidad (32) y registro de visitados (ciclos); `/ByteRange` se valida contra el tamaño REAL
del archivo y nunca se lee en un offset declarado; un rango cuyo hueco excede el `/Contents` (2n+2 bytes) o con más de un hueco deja bytes sin firmar y da `byte_range_valido: false` (`bytes_fuera_de_la_firma`; envoltura de firma). `byte_range_valido` es estructural: ninguna salida afirma validez criptográfica; `/Contents` no se decodifica; no se reportan
nombres de firmantes; cualquier fallo del parser degrada a un resultado con `error`. Una firma
cuya estructura no se pudo recorrer se detecta por la pista `/ByteRange` en los bytes crudos
(`deteccion: "bytes"`). Tests: `tests/test_firmas_pdf.py`, `tests/test_seguridad_verificacion.py`.

**Manifiesto de integridad** (`legereocr/manifiesto.py`). La `huella` detecta ediciones, no es firma. Con `--clave`, `legere verificar` exige una firma HMAC `valida`: quitar la firma y recalcular la huella da NO ÍNTEGRO (antes pasaba). Claves JSON repetidas, enteros desmesurados y una clave de solo espacios se rechazan. Tests: `tests/test_manifiesto.py`, `tests/test_seguridad_verificacion.py`.

### VECTOR 2 — Inyección en las salidas estructuradas

El texto OCR es hostil y se incrusta en formatos que OTROS abren (hOCR/ALTO en
navegador/visor XML, CSV en Excel/Sheets, Markdown en GitHub/VS Code). Si la
salida no neutraliza el contenido, el atacante ejecuta código en el cliente.

| Ataque | Defensa | Dónde / test |
|---|---|---|
| **XSS en hOCR/ALTO** (`<script>`, ruptura de atributo por comilla, `]]>`) | Escape de contenido y comillado de atributos con `xml.sax.saxutils` — NO eran vulnerables; los tests lo fijan como regresión | `salidas/hocr.py`, `salidas/alto.py`; `tests/test_seguridad_salidas.py` VECTOR 2.1 |
| **Controles bidi en el texto** (U+202A-202E, U+2066-2069 en la capa nativa de un PDF: «Trojan Source», CVE-2021-42574; `U+202E` + `fdp.exe` se ve «exe.pdf»; la batería contra Paddle los halló crudos en el Markdown y el hOCR) | Se quitan en la ingesta nativa (`_sanear_texto`, conteo en `diagnostico["bidi_descartados"]`) y otra vez, como defensa en profundidad, en cada salida de texto: hOCR, ALTO, Word y Excel (`texto_xml`), Markdown, layout-texto, estructura JSON, tablas (HTML, Markdown, CSV) y la capa invisible del PDF buscable. Se conservan LRM/RLM/ALM (U+200E/200F/061C), ZWJ y ZWNJ: son marcas fuertes de ancho cero que UAX #9 solo aplica a neutros y números (no invierten un tramo fuerte) y el texto árabe, hebreo y persa las usa a diario. El JSON canónico (`legere ocr --json`) no se reescribe: es dato fiel y ya llega limpio de la ingesta | `legereocr/_bidi.py`; `tests/test_seguridad_bidi.py` (salidas, RTL legítimo intacto) |
| **Caracteres que XML 1.0 no admite** (texto nativo hostil: una `/ToUnicode` que mapea glifos a U+0001/U+000B deja controles que ni `&#1;` puede representar → hOCR/ALTO mal formados, openpyxl aborta el libro entero) | Se retiran antes de escapar: controles C0 salvo tab/LF/CR, sustitutos sueltos y U+FFFE/U+FFFF (`texto_xml`), en todo texto y atributo de hOCR y ALTO, en celdas, notas y nombres de hoja de Excel y en párrafos y celdas de Word (python-docx abortaba el `.docx` con `ValueError`). Desde oct-2026 la ingesta sanea además la capa nativa (los mismos caracteres; los separadores C0 de línea pasan a salto y los pares de sustitutos se unen; y el bloque de etiquetas Unicode invisible U+E0000–E007F, que esconde órdenes a un LLM, A3-12), pero la defensa sigue en las salidas: un `Documento` puede venir de otra fuente | `salidas/_xml.py`, `salidas/hocr.py`, `salidas/alto.py`, `salidas/excel.py`, `salidas/word.py`, `ingesta/pdf.py::_sanear_texto`; `tests/test_seguridad_xml.py`, `tests/test_seguridad_ingesta_nativa.py`, `tests/test_estructura_tabla.py::test_documento_a_word_quita_lo_que_xml_no_admite` |
| **Texto oculto en la capa nativa** (instrucciones invisibles para un humano —modo de render 3/7 o letra de menos de 1 pt— que un LLM que lea la salida sí obedecería) | En las páginas que van por el camino nativo esos caracteres se descartan y se cuentan en `diagnostico["texto_oculto_descartado"]`; si sin ellos no queda capa útil, la página va a OCR. `LEGERE_TEXTO_OCULTO=1` los conserva. Las páginas escaneadas no usan la capa nativa (salen del OCR) | `ingesta/pdf.py::_es_oculto`, `_extraer_lineas_nativas`; `tests/test_seguridad_ingesta_nativa.py` |
| **CSV/formula injection** (celda que empieza por `= + - @` o TAB/CR/LF → fórmula/ DDE `=cmd\|' /C calc'!A0`) | Saneo de fórmulas por prefijo (apóstrofo, configurable), activo por defecto en `Tabla.csv()`; opt-out explícito; NO toca JSON ni Markdown | `tablas` (`Tabla.csv`); `tests/test_seguridad_salidas.py` VECTOR 2.2 |
| **CSV con separador «;»** (Excel en es-CO y casi toda Europa parte el campo en cada «;» y cada salto sin respetar las comillas: `x;=2+2` o `a⏎=4+4` abren una celda con fórmula; reproducido con LibreOffice, separador 59 y «evaluar fórmulas») | Tras cada «;», CR o LF, un disparador lleva también el prefijo (`x;'=2+2`); el JSON no cambia | `tablas._blindar_celda_csv`; `tests/test_seguridad_salidas_confidencialidad.py` |
| **Excel `.xlsx` — formula injection** (misma celda hostil `=cmd...` en el libro exportado) | TODA celda se escribe como TEXTO explícito (`data_type="s"`): en `.xlsx` una cadena NO se evalúa como fórmula (más seguro que el CSV, que necesita el apóstrofo en el valor); las que empiezan por un disparador se marcan además `quotePrefix`. El valor NO se altera (solo pierde los caracteres ilegales en XML, fila anterior) | `salidas/excel.py::_escribir_celda`; `tests/test_excel.py::test_inyeccion_de_formula_neutralizada` |
| **XSS en Markdown — HTML embebido y enlaces** (`<script>`/`<img onerror>`, `[x](javascript:...)`) | Neutralización de `<`/`>`/`[` (`_texto_md`) en TODAS las superficies de texto (campos, párrafos, listas, títulos, celdas dict). El `\|` en celdas se escapa | `salidas/markdown.py`; `tests/test_seguridad_salidas.py` VECTOR 2.3 |
| **Barra invertida que anula el escape de Markdown** (`\[x](javascript:…)` salía `\\[x]` más el destino entre paréntesis: barra literal más enlace VIVO; igual en las celdas y en `Tabla.markdown`, donde `\\|` partía la celda) | La barra del documento delante de `[ < > \ \|` se duplica antes de escapar (al renderizar se ve igual). Medido sobre las 191 páginas del arnés de Markdown: salida idéntica byte a byte | `salidas/markdown.py::_texto_md`, `_celda`, `Tabla.markdown`; `tests/test_seguridad_salidas_confidencialidad.py` |
| **XSS en Markdown — ruptura de la valla del bloque monoespaciado** (un bloque tipado `tabla` SIN nivel-3 cae a `_render_monoespaciado`, que envuelve el texto OCR crudo en una valla ```` ```text ````; una celda cuyo texto es ``` y que cae SOLA en su fila visual aterriza como una línea ``` a columna 0 — cierre de valla en CommonMark — y el texto siguiente queda FUERA del código, vivo como HTML) | La valla se dimensiona más larga que el run de backticks MÁS LARGO del cuerpo (`_valla_segura`): ninguna línea del cuerpo es una valla de cierre válida → el contenido queda íntegro DENTRO (sin escaparlo: la geometría se conserva byte a byte) | `salidas/markdown.py::_valla_segura`; `tests/test_seguridad_salidas.py` VECTOR 2.4 |
| **Ruptura de bloque / enlaces en Markdown vía LaTeX de fórmulas** (el módulo opcional `legereocr.formulas` emite `$$...$$` con LaTeX que sale de un modelo que lee píxeles ajenos) | `_latex_md`: `<` pasa a `\lt`, `>` a `\gt`, `](` a `] (`, `$` a `\$`, se quitan `\r` y líneas en blanco, de modo que ni HTML, ni enlaces, ni el cierre del bloque `$$` se activan | `salidas/markdown.py::_latex_md`. SIN test de renderizado dedicado en `test_seguridad_salidas.py` (ver §4) |
| **XSS en la salida vectorial** (el SVG se abre en un navegador; texto OCR hostil en `<tspan>` y en el `Tj` del PDF vectorial) | SVG solo con su lista blanca de etiquetas y atributos (sin `href`, `<script>`, estilos, `<image>`, `<use>` ni entidades), texto por `salidas._xml.escapar_xml`; PDF con `_literal`, una BT..ET por palabra y `0 Tr`/`3 Tr` explícitos | `salidas/svg.py`, `pdf_vectorial.py` / `tests/test_seguridad_svg.py`, `test_seguridad_svg_auditoria.py` |

> Nota: la garantía se verifica con el **render real** (markdown-it-py en modo
> permisivo `html=True`): lo que importa no es el Markdown fuente sino el HTML
> que un cliente ejecutaría.

### VECTOR 3 — Cadena de suministro (modelos ONNX)

El descargador baja artefactos de espejos públicos (ModelScope, GitHub releases
de oar-ocr, HuggingFace) = fuentes que pueden estar comprometidas. Los modelos
del registro (`motores/descarga.py::REGISTRO`: detectores v5 mobile y server y v6 tiny
—el de por defecto—, small y medium; reconocedores latino, coreano, eslavo, cirílico,
árabe, devanagari, tailandés, griego, tamil, telugu, zh mobile y server, `rec_v5_server`
y v6 tiny, small y medium; clasificadores de orientación;
PP-DocLayout-S y V3; SLANet-plus; UVDoc) llevan `sha256_conocidos` fijado en código.
Todos los reconocedores llevan además el sha256 de su charset (`charset_sha256`), que
la fachada exige al cargar (`verificar_charset`); los que lo derivan de un `inference.yml`,
también el del `.yml`. El de `rec_latin` es el del charset de los metadatos del ONNX de
ModelScope; la conversión de HuggingFace no lo embebe y usa el diccionario de PaddleOCR
fijado a COMMIT, verificado contra ese mismo hash (el de la rama `main` ya no casa con el
modelo).

| Ataque | Defensa | Dónde / test |
|---|---|---|
| **Mirror troyanizado** (sirve un modelo manipulado del tamaño correcto que carga en ORT; incluido oar-ocr, que no publica hash) | Verificación del **SHA-256 contra un conjunto FIJADO EN CÓDIGO** (`Modelo.sha256_conocidos`), no contra el que declara el espejo. Mismatch → se borra el `.parcial`, se prueba el siguiente espejo o `ErrorDescarga`. El archivo ya en disco también se re-valida | `motores/descarga.py::_verificar_hash_conocido`; `tests/test_seguridad_suministro.py` |
| **Charset alterado EN DISCO** (intercambiar dos líneas de `rec_latin_charset.txt` cambia `1.111.000` por `7.777.000` sin que el ONNX cambie) | `verificar_charset` contra `charset_sha256` al crear los motores → `ModeloAlteradoError`, elevado a `ModelosFaltantesError`. La descarga escribe el charset vía temporal y solo lo publica si casa con el hash | `motores/descarga.py::verificar_charset`, `asegurar_charset_latin`; `api.py`; `tests/test_seguridad_periferia.py` (H3) |
| **Modelo alterado EN DISCO después de descargado** (alguien con escritura en `modelos/` reemplaza un `.onnx` por otro que ORT sí carga) | **Al cargar**: `crear_sesion` llama `verificar_modelo` ANTES de que ORT parsee el archivo (y aunque exista su grafo en caché), también para las variantes `*_int8.onnx`. Si no coincide: `ModeloAlteradoError` (subclase de `ErrorDescarga`), que la fachada eleva a `ModelosFaltantesError("modelo alterado: ...")` en vez de degradar a páginas vacías. Solo `LEGERE_VERIFICAR_MODELOS=0` desactiva el chequeo (warning una vez); una errata de la variable NO lo desactiva. El digest se cachea por identidad del archivo (ruta, inodo, tamaño, mtime, ctime). **En el descargador**, el archivo ya presente se verifica por hash ANTES de la prueba de carga con ORT, y el ONNX de `rec_latin` antes de leer sus metadatos de charset | `motores/sesiones.py::verificar_modelo`; `motores/descarga.py::_descargar_clave`; `api.py`; `tests/test_seguridad_suministro.py::test_crear_sesion_rechaza_*`, `tests/test_seguridad_periferia.py::test_archivo_presente_alterado_*` |
| **Reemplazo entre verificar y abrir (TOCTOU)** (el atacante cambia el `.onnx` justo después del hash y antes de que ORT lo abra) | ORT **nunca reabre el modelo por ruta**: recibe los BYTES cuyo SHA-256 se acaba de calcular (`leer_modelo_verificado`) o, con caché, los bytes del grafo cuya firma y SHA-256 se comprobaron sobre ese mismo buffer. La sesión no retiene la copia (`_soltar_bytes`). Igual en UVDoc (`pre/foto.py`) y en el codificador y el paso del decodificador de fórmulas. Medido (13 recortes, `maximo`, `LEGERE_ARENA=0`): arranque y RAM iguales (caliente 4.55→4.56 s, frío 5.66→5.60 s; WS 340→341 MB, pico 833→833 MB) y texto idéntico | `motores/sesiones.py::crear_sesion`, `abrir_sesion_bytes`; `tests/test_seguridad_carga.py` §1 |
| **Modelos con verificación propia, fuera de `crear_sesion`** | **Fórmulas (Pix2Text-MFR 1.5, MIT)**: repositorio y COMMIT fijados, HTTPS por el mismo abridor que los modelos del núcleo (redirecciones solo a HTTPS, corte en 1.5× el tamaño fijado en `BYTES`), sha256 fijado de `encoder_model.onnx`, `decoder_model.onnx` y `tokenizer.json`, verificados al descargar y antes de cargar (`formulas/modelo.py::verificar_modelo`) y otra vez sobre los bytes que se cargan (`leer_verificado`). Los DERIVADOS locales también van fijados: el `.npz` por la huella de su contenido (`HUELLA_PESOS`, leído con `allow_pickle=False`) y el grafo de un paso por su SHA-256 (`SHA256_PASO`); si no casan se regeneran desde el decodificador verificado, y si el paso regenerado sigue sin casar se usa el decodificador numpy con los mismos pesos verificados. **LM KenLM de un dominio** (`es-legal`): `rutas_lm` fija el SHA-256 del `.bin` y de los unigramas (`decodificacion.fijar_sha256_lm`) y la carga los exige antes de que KenLM parsee (`ModeloAlteradoError`, salvo `LEGERE_VERIFICAR_MODELOS=0`). **UVDoc** (fotos): sha256 fijado, verificado al abrir su sesión (`pre/foto.py::_sesion`) y presente además en el registro de descarga. **Orden de lectura por red** (PP-DocLayoutV3, clave `layout_v3`): carga vía `crear_sesion`, o sea con la verificación general | `formulas/modelo.py`, `formulas/reconocedor.py`, `pre/foto.py`, `post/orden_red.py`, `motores/decodificacion.py`, `dominios/es_legal.py`; `tests/test_formulas.py`, `tests/test_foto.py`, `tests/test_orden_red.py`, `tests/test_seguridad_carga.py` §2-3 |
| **OpenVINO** (extra `[rapido]`; `LEGERE_MOTOR=auto` por defecto lo usa si está instalado y compila) | Compila los BYTES ya verificados: el archivo se lee una sola vez y se re-comprueba el sha256 del buffer antes de `read_model`/`compile_model`. Si falla o la precisión efectiva no es f32, cae a ORT | `motores/openvino_motor.py::SesionOpenVINO`; `tests/test_motor_openvino.py` |
| **Caché de compilados de OpenVINO** (un compilado lo deserializa el plugin de CPU, no endurecido: se trata como código nativo; `LEGERE_OV_CACHE=0` la apaga) | Escribir en la carpeta de caché NO debe dar ejecución de código (como escribir en `modelos/` no la da, por los sha256 fijados). Cada entrada `.ovc` es UN archivo: cabecera + HMAC-SHA256 con una clave de 32 bytes de la cuenta guardada FUERA de la carpeta (Windows: cifrada con DPAPI de usuario, otra cuenta no la lee ni fabrica una que esta acepte, y si no descifra se genera otra; POSIX: archivo 0600 en carpeta 0700 del usuario comprobados con `lstat`/`O_NOFOLLOW`, y con otro dueño o permisos abiertos la caché se apaga sin corregir nada) + blob. Se lee con un solo descriptor y `import_model` recibe el MISMO buffer cuyo sha256 se comprobó (sin TOCTOU). La firma cubre el sha256 del ONNX verificado, la versión de OpenVINO y de su plugin de CPU, la huella de la CPU (ISA vista por numpy, nombre, capacidades, núcleos) y toda la configuración de compilación: un compilado de otra versión, CPU o configuración no carga. Publicación con `mkstemp` + `os.replace` (sin nombres predecibles). Medido: 6 mutantes (sin firma, releer por ruta, sin huella de CPU…) los atrapan las pruebas | `motores/clave_cache.py`; `motores/openvino_motor.py::leer_entrada`, `escribir_entrada`, `_compilar_con_cache`; `tests/test_ov_cache_compilados.py` |
| **Caché de grafos optimizados de ORT** (`%LOCALAPPDATA%/legereocr/cache`; el grafo lo parsea ORT, C++ no endurecido, y decide lo que lee el OCR) | Escribir en la carpeta de caché NO debe cambiar lo que se carga. Mismo esquema que la caché de OpenVINO y el MISMO código (`clave_cache.escribir_firmado`/`leer_firmado`): cada entrada `<modelo>_<hash16>.ortc` es UN archivo = cabecera + HMAC-SHA256 con la clave de la cuenta (DPAPI en Windows, 0600 en POSIX, fuera de la carpeta) + grafo. La firma cubre el sha256 del ONNX verificado, la versión y la build de ORT, los proveedores (usados y disponibles), el nivel de optimización y la huella de la CPU (ISA vista por numpy, arquitectura, núcleos), además del sha256 y el largo del grafo; se comparan exactos. Firma ausente o de otra cuenta, entradas viejas `.onnx` + `.json` sin firma, otra versión de ORT o de CPU: no se carga, se regenera desde el ONNX verificado. Sin clave utilizable (POSIX con permisos abiertos o dueño ajeno) no hay caché. Un solo descriptor: ORT recibe el MISMO buffer cuyo sha256 y firma se comprobaron (sin TOCTOU). ORT escribe el grafo nuevo en una carpeta temporal privada (`mkdtemp`), no con un nombre predecible dentro de la caché; se firman los bytes ya comprobados (coherencia de entradas), no lo que quede en disco; publicación con `mkstemp` + `os.replace`. Medido: las 12 pruebas rápidas nuevas fallan con el código anterior (la entrada rehecha sin clave y la vieja sin firma CARGABAN el grafo ajeno) | `motores/clave_cache.py`; `motores/sesiones.py::componentes_cache`, `_leer_cache_verificado`, `_publicar_cache`, `limpiar_obsoletas`; `tests/test_cache_grafos.py` (incluye 2 procesos x 6 hilos y texto idéntico en frío y en caliente) |
| **Esquema de URL peligroso** (`file://`, `ftp://`, `http://` plano → lectura local / MITM), también tras una **redirección** | Toda URL se exige **HTTPS** (`_exigir_https`) antes de abrirla, y el abridor propio (`_ABRIDOR`) solo sigue redirecciones hacia `https://` (el de `urllib` bajaba a http/ftp) | `motores/descarga.py::_exigir_https`, `_RedireccionSoloHttps`; `tests/test_seguridad_suministro.py::test_exigir_https*`, `test_descargar_url_rechaza_file_scheme`; `tests/test_seguridad_periferia.py::test_redireccion_*` |
| **Espejo que llena el disco** (sirve un cuerpo sin fin antes de que falle el hash) | La descarga se corta en `bytes_esperados × 1.5` del modelo (antes de leer si `Content-Length` ya lo pasa) y borra el `.parcial`; diccionarios y `.yml`, en 4 MiB | `motores/descarga.py::_descargar_url`, `_leer_acotado`; `tests/test_seguridad_periferia.py::test_descarga_sin_fin_*`, `test_content_length_*`, `test_formulas_bajan_por_el_abridor_seguro_con_tope` |
| **Dos descargas simultáneas del mismo modelo** (dos procesos, o los trabajadores del servicio con un `LEGERE_REC_MODELO` del catálogo, bajan a la misma carpeta) | Cada descarga escribe su PROPIO temporal (`.<archivo>.<azar>.parcial`, `tempfile.mkstemp` en la misma carpeta): antes compartían un `.parcial` de nombre fijo y en Windows la descarga ya verificada moría con `PermissionError` (WinError 32). El hash fijado se exige otra vez sobre los bytes que parsea ORT; si el renombre choca con otra publicación, vale solo si lo publicado casa con el hash. Los temporales de una descarga cortada se borran pasado un día. Igual para el charset | `motores/descarga.py::_temporal_junto_a`, `_publicar`, `_limpiar_parciales`; `tests/test_seguridad_cadena.py` (A5-1) |
| **Archivo de `modelos/` que el descargador abre por ruta** (`escribir_manifest` recorre TODOS los modelos presentes, también los que esa ejecución no bajó; `extraer_charset`, `probar_inferencia`) | `_sesion_verificada`: lee el archivo una vez, exige el SHA-256 fijado para su nombre y entrega a ORT esos mismos bytes. Antes, el manifest pasaba al parser de ORT un `.onnx` plantado y lo registraba como el modelo legítimo; ahora queda `"alterado": true` sin parsearlo | `motores/descarga.py::_sesion_verificada`; `tests/test_seguridad_cadena.py` (A5-2) |
| **Descarga automática de la primera vez** (0.3.2: `Legere`, tablas, `legere enhance`, escalada, reconocedor por idioma y el servicio bajan solos lo que falta, a la caché del usuario o a la carpeta resuelta) | Misma vía que el descargador (HTTPS también tras redirecciones, SHA-256 fijado, tope de bytes, temporal + `os.replace`) y verificación al cargar por nombre, sea cual sea la carpeta. `LEGERE_DESCARGA=0` la apaga en TODOS los caminos (la escalada y el reconocedor por idioma la ignoraban). Avisos y progreso a stderr con un flujo por hilo, sin `redirect_stdout` (global: desviaba el stdout de otros hilos). Un fallo no se reintenta en ese proceso durante 10 min (`_ESPERA_TRAS_FALLO_S`): sin red, cada `Legere()`, página que escala o petición con tablas repetía los espejos con sus timeouts. Si la bajada previa del servicio falla, sus trabajadores arrancan con `LEGERE_DESCARGA=0` (los que renacen tras un plazo o un tope de memoria no repiten la espera). La caché ignora `LOCALAPPDATA`/`XDG_CACHE_HOME` relativas y, sin carpeta personal, no existe (manda `./modelos`); un `./modelos` cuenta solo si tiene un ONNX del registro. | `test_descarga_automatica.py`, `test_escalada.py` |

### VECTOR 3b - Servicio VLM opcional (consenso de campos críticos)

Apagado por defecto: sin URL (`vlm=`, `LEGERE_VLM`, `--vlm`) no se importa nada ni
hay red. Con URL, el cliente (`consenso/vlm.py::ClienteVLM`, solo `urllib`) envía
recortes PNG de RENGLONES con cifras, fechas o códigos (no la página; presupuesto
`LEGERE_VLM_MAX`, def. 8 por página) en base64 a `/v1/chat/completions` de un
llama.cpp server. Salvo `permitir_remoto=True`, el cliente exige que el host sea
`localhost` o una IP de loopback (si no, `ValueError`): sin esa opción las imágenes
no salen de la máquina. El cliente **no sigue redirecciones** (301/302/303/307/308 →
`ErrorVLM`: ni el cuerpo con los recortes va a otro destino ni la respuesta de un tercero
pasa por la del VLM) y hacia un servicio de loopback **no usa proxy** (un `HTTP_PROXY` del
entorno sacaba los recortes de la máquina). Con `permitir_remoto=True` avisa una vez por
host de que los datos salen sin autenticación del cliente (y sin cifrar si es `http://`).
Cada petición tiene un **plazo total** (`timeout`, def. 120 s): un temporizador corta los
sockets de la conexión, así que un servicio que gotea bytes no retiene la página (el
timeout de `urllib` es por operación). Una URL con `usuario:clave@` se rechaza y los
mensajes, que llegan a `diagnostico["consenso_vlm"]["avisos"]`, la muestran redactada.
El servicio de referencia (`servicios/vlm/`) corre en Docker
dentro de WSL, publica SOLO en `127.0.0.1:8460` (el `--host 0.0.0.0` es interno al
contenedor), con los pesos montados de solo lectura y sin API key. La discrepancia
del VLM no reemplaza texto del OCR: queda en `diagnostico["consenso_vlm"]`. Test:
`tests/test_consenso_vlm.py::test_solo_localhost`, `tests/test_seguridad_carga.py` §4,
`tests/test_seguridad_periferia.py::test_vlm_*`.

### VECTOR 4 — Escritura / path traversal (modelo, NO bug)

La ruta de SALIDA la controla el operador EXPLÍCITAMENTE (`-o`/`--json`,
`salida=`): escribir en `../x` o ruta absoluta es su intención autorizada. Lo
que NUNCA ocurre (y lo fijan PoC): derivar la ruta de salida de CONTENIDO no
confiable del documento (nombre de archivo, título OCR, metadatos).
`texto()`/`analizar()` no tocan disco. Guardas: ningún destino es el archivo de
origen, tampoco los numerados por página de `mejorar` (`nombre-001.ext`), que
`mejora.escribir_mejoradas(origen=)` comprueba uno a uno antes de escribir (`ErrorUso`
en la CLI); `legere lote` no reescribe un JSON que la misma corrida ya creó (nombres
comparados sin mayúsculas y por identidad del archivo); fail-fast en carpeta
inexistente. Tests:
`tests/test_seguridad_suministro.py::test_pdf_buscable_escribe_solo_en_destino*`,
`test_texto_no_escribe_archivos`; `tests/test_seguridad_periferia.py` (H6, H7).

### VECTOR 5 — Robustez de larga vida (aislamiento entre documentos)

Una misma instancia `Legere` procesa miles de documentos por proceso.

| Riesgo | Defensa | Dónde / test |
|---|---|---|
| **Sesgo por estado compartido** (el doc B sale distinto según qué se procesó antes) | El motor por defecto (greedy, sin LM) es una función PURA del documento: `[A,B,C]` == `[C,B,A]` == instancia fresca, BYTE A BYTE (texto + confianza + geometría). Cubierto también con beam + hotwords por llamada | `tests/test_robustez.py::test_orden_*` |
| **Fuga de hotwords** (las hotwords agresivas de un documento reescriben el siguiente) | `_combinar_hotwords` es sin estado: una llamada no contamina la siguiente | `tests/test_robustez.py::test_hotwords_*`, `test_combinar_hotwords_*` |
| **Recursos nativos sin liberar** | `cerrar()` / context manager (`with Legere() as ocr:`) suelta las sesiones ONNX (corre el finalizador nativo de ORT) y deja la instancia inutilizable con `RuntimeError` claro — nunca un crash nativo por usar una sesión liberada. Idempotente | `api.py::cerrar/__enter__/__exit__`; `tests/test_robustez.py` §2 |
| **Contenido de un QR/código de barras hostil** (URL de phishing, escapes, megabytes de basura, control bidi) | El texto decodificado es DATO NO CONFIABLE: nunca se interpreta, abre ni resuelve. Tope de `LEGERE_CODIGOS_MAX_TEXTO` (2048) caracteres con marca `truncado`, máx. `LEGERE_CODIGOS_MAX` (64) por página, se eliminan controles C0/C1 y marcas bidireccionales; imagen acotada a 6000 px antes de decodificar y el decodificador (C++) corre en `try/except`. Solo viaja en `Pagina.diagnostico["codigos"]` (JSON escapa); quien lo muestre en hOCR/ALTO/Markdown/CSV debe escaparlo como el resto del texto. Opt-in (`--codigos`/`LEGERE_CODIGOS=1`) | `legereocr/codigos.py`; `tests/test_codigos.py` |
| **Folios hostiles** (valores gigantes, miles de avisos) | El valor se acota a 99999, la lista de folios faltantes a 50, el análisis es lineal con ventana fija y un fallo nunca tumba el documento | `legereocr/foliacion.py`; `tests/test_foliacion.py` |
| **Página podrida** | El error de render vive en el diagnóstico de SU página; el resto del documento no se afecta y la instancia sigue usable | `tests/test_robustez.py::test_pagina_rota_no_deja_estado*` |

### VECTOR 6 — Anonimización (fuga de datos personales con apariencia de protección)

`legereocr/anonimizar.py`, `Legere.anonimizar(...)`, `legere anonimizar`. Aquí el adversario es quien RECIBE la
salida (un tercero, un LLM remoto) e intenta recuperar lo ocultado. Un solo residuo es un fallo.

**Diseño: reconstrucción completa, no edición.** El PDF de salida es nuevo (`Pdf.new`): de cada página pasan solo
sus píxeles (re-render del original con pdfium, sin anotaciones; o la imagen corregida en modo presentable) con las
zonas QUEMADAS en el bitmap antes de codificarlo (JPEG o MRC), más una capa invisible generada del `Documento` ya
anonimizado. Nada del original se copia, así que estas clases de fuga quedan cerradas por construcción y además se
COMPRUEBAN sobre el archivo escrito (`verificar_pdf`); con un residuo la salida no se publica (temporal + `os.replace`
solo si la verificación pasa; `AnonimizacionError` con el informe).

| Amenaza | Defensa | Test (`tests/test_seguridad_anonimizar.py`) |
|---|---|---|
| Rectángulo negro ENCIMA con el texto debajo | Píxeles sustituidos; el texto de toda palabra que toque una zona sale de la capa invisible y del JSON | `test_verificador_detecta_rectangulo_encima` (el verificador lo caza), `test_pdf_hostil_sin_residuos` |
| Glifos fuera de la caja del OCR | Margen del 15 % del alto (mín. 2 px) y palabras ENTERAS; prueba píxel a píxel con la máscara de tinta del secreto (render con y sin él) | `test_glifos_quemados_sin_resto_de_tinta` |
| Tinta fuera de la caja de carácter de pdfium (trazo grueso `2 Tr 10 w`, glifo Type3 que dibuja fuera de su bbox) | En fiel, render con y sin los objetos de texto de lo quemado (modo invisible en memoria): cada píxel de tinta va al carácter más cercano (2 pt de ventaja para lo quemado) y la zona crece hasta cubrir la tinta de sus caracteres. El verificador mide igual la tinta de cada secreto del origen fuera de las zonas (residuo `tinta`). Antes, 29 % y 21 % de la tinta quedaban fuera y se publicaba; ahora 0 px | `test_tinta_fuera_de_la_caja_queda_quemada`, `test_verificador_mide_la_tinta_residual`, `test_tinta_normal_no_quema_lo_vecino` |
| Texto invisible (`3 Tr`), ToUnicode, fuentes del original | No se copian: la única fuente es la glyphless de Legere (el verificador compara sus bytes) | `test_pdf_hostil_sin_residuos` (texto oculto plantado) |
| Metadatos Info/XMP, anotaciones, formularios, adjuntos, JavaScript/OpenAction, marcadores, miniaturas | No se copian; catálogo y páginas solo con claves permitidas; sin `/Info` | `test_pdf_hostil_sin_residuos`, `test_anotacion_visible_no_pasa_a_los_pixeles` |
| Imagen con la zona en otra resolución / flujos no referenciados / revisiones incrementales | Una imagen (dos con MRC) por página, derivada del bitmap quemado; `contar_huerfanos` = 0; un solo `%%EOF`/`startxref` | `test_verificador_detecta_huerfano_revision_info_y_pixeles` |
| El valor aparece con otro formato o donde `ubicar` no llegó | `ubicar` (exacto, aproximado y candidato cercano ≥ 0.70) + barrido por corrida de tokens en cada línea; la verificación busca los secretos en el texto de pypdfium2, en los operandos de texto (pikepdf), en el XMP y en el JSON | `test_secreto_en_formato_distinto_igual_se_quema` |
| Píxeles sin quemar (fallo del propio mecanismo) | Render de la salida: cada zona debe ser relleno uniforme; re-OCR opcional de la salida rasterizada (secretos, detectores y palabras dentro de zonas) | `test_no_publica_si_la_verificacion_falla`, `test_e2e_escaneo_sintetico_con_reocr` (lento) |
| Valores en logs, informe, avisos o mensajes de error | Solo índices y conteos; un valor inválido se reporta como `invalido` sin su mensaje; el informe no lleva hashes (un hash de un teléfono se revierte por fuerza bruta) | `test_logs_informe_y_errores_sin_valores`, `test_cli_anonimizar_con_documento` |
| Nombre del archivo de origen | El `Documento` anonimizado lleva como ruta el nombre de la SALIDA; el diagnóstico solo conserva escalares numéricos | `test_pdf_hostil_sin_residuos` |
| Entrada hostil | `limites`: bytes, páginas, píxeles del render y de las imágenes embebidas, tope de valores (10 000) y cajas (100 000), coordenadas finitas; detectores lineales (sin retroceso catastrófico) | `test_entrada_hostil_limites`, `test_detectores_lineales_ante_entrada_hostil` |
| PDF firmado | Se avisa (`FirmaInvalidadaWarning`) y la salida no lleva la firma ni el certificado del firmante | `test_firma_digital_se_avisa_y_desaparece` |
| Otra aparición mal leída junto a una exacta («Prueha» al lado de «Prueba») | `ubicar(..., exhaustivo=True)`: la pasada difusa corre aunque haya exactas y devuelve cada ocurrencia que no se solape; se quema todo candidato desde 0.70 | `test_segunda_aparicion_mal_leida_tambien_se_quema` |
| Secreto pegado a otras letras («NombreAna…», «RefX2026…») | El buscador compara corridas de caracteres: un objetivo de 6 o más vale dentro de un token; uno de 4-5, solo en bordes. El JSON se revisa por sus cadenas (los números de cajas no son texto) | `test_buscador_secreto_pegado_o_con_otro_formato`, `test_json_sin_falsos_positivos_por_numeros` |
| Zona quemada AL LADO del dato (CropBox/MediaBox con origen distinto de (0, 0); texto de recorte, modo 7, pintado por detrás) | Cobertura con la geometría del ORIGEN, independiente de la ingesta: cada carácter visible de un secreto en la capa de texto del PDF de origen (centro llevado al render con `FPDF_PageToDevice`) debe caer en una zona; si no, no se publica | `test_cropbox_desplazado_no_publica_zona_corrida`, `test_texto_de_recorte_pintado_no_publica` |
| Escondites dentro de la salida (/ActualText en BDC, /Metadata o perfil ICC de la imagen, imagen en línea, JBIG2Globals) | Lista blanca de operadores del contenido y de claves, filtros y espacios de color de las imágenes; búsqueda de secretos en toda cadena y todo flujo que no sea imagen (`flujos`) | `test_verificador_ve_escondites_dentro_de_la_salida` |
| pdfium desde dos hilos (render o verificación corruptos) | Render y verificación toman `_BLOQUEO_PDFIUM`, el candado de la ingesta (no durante el re-OCR, cuyo pool puede necesitarlo) | `test_pdfium_serializado_con_la_ingesta` |
| Página ilegible (error de render u OCR) | Se quema ENTERA: no se puede responder por lo que contiene | `test_pagina_ilegible_se_quema_entera` |

Detectores genéricos opt-in (`correo`, `telefono`, `identificacion` por longitud, `iban` con mod 97, `tarjeta` con
Luhn); lo de un país va en el dominio (`es-legal`: `nit` con dígito DIAN).

### VECTOR 7 — Servicio HTTP con cola y servidor MCP (`legereocr/servicio/`)

El servicio recibe documentos de clientes por la red (o rutas locales por MCP). Todo lo anterior se aplica igual
dentro de cada trabajador; esta tabla cubre la superficie nueva. Pruebas en `tests/test_servicio.py` y
`tests/test_servicio_mcp.py`.

| Riesgo | Defensa | Prueba |
|---|---|---|
| **Exposición accidental** | Escucha en 127.0.0.1 por defecto; otra dirección sin token, o un token de menos de 16 caracteres, impide arrancar (falla cerrado) | `test_config_falla_cerrado` |
| **Token adivinable por tiempo** | `Authorization: Bearer`; se comparan los SHA-256 con `hmac.compare_digest` (tiempo constante también respecto al largo); 401 con `WWW-Authenticate`; `/salud` es pública y no dice nada | `test_token_y_limite_de_tasa` |
| **Un navegador como atacante** (CSRF a localhost, DNS rebinding) | Solo se aceptan `application/pdf`, `application/octet-stream` e `image/*`, que un navegador no manda a otro origen sin un preflight CORS que nunca se aprueba (no hay cabeceras CORS); los tipos de formulario dan 415. Una cabecera `Host` fuera de la lista da 421 | `test_formatos_y_tipos_de_contenido_rechazados`, `test_host_ajeno_rechazado_dns_rebinding` |
| **Cuerpo gigante o cliente lento** | `Content-Length` sobre el tope: 413 sin leer; en streaming (chunked) se cuenta y se corta en el tope; plazo de subida (408); conexiones simultáneas acotadas (503); cabeceras de hasta 16 KiB; `Content-Length` y `Transfer-Encoding` a la vez: 400 y cierre (h11 enmarcaba por chunked e ignoraba el largo: un proxy delante que use el largo vería otra petición, request smuggling); una conexión que no empieza una petición en `LEGERE_SERVICIO_PLAZO_CABECERAS` s (10) desde que se abre o desde su última respuesta se cierra (slowloris: sin el plazo, tantas conexiones mudas como el tope dejaban todo en 503 para siempre; `servicio/protocolo.py`) | `test_cuerpo_demasiado_grande_413_declarado_y_en_streaming`; `tests/test_seguridad_verificacion.py`::`test_slowloris_no_retiene_cupos`; `tests/test_seguridad_servicio.py`::`test_content_length_y_transfer_encoding_a_la_vez_400_y_cierre` |
| **Rutas o nombres del cliente** | Solo se reciben bytes. El formato sale de la firma de los bytes (PDF, PNG, JPEG, TIFF, BMP, WEBP; lo demás, 415); el nombre es una etiqueta saneada que solo vuelve en JSON; cada trabajo vive en su carpeta con un id aleatorio de 128 bits; los parámetros son una lista cerrada (`ruta=` da 400) | `test_firmas_y_saneado`, `test_trabajo_asincrono_ciclo_completo`, `test_parametros_lista_cerrada` |
| **Documento hostil** | Los límites de `limites.py` se aplican en el trabajador ANTES de procesar (bytes, páginas, píxeles de la cabecera): la bomba PNG de 60000 x 60000 da 422 sin decodificarse; PDF roto o cifrado, 422; el modo síncrono con más páginas de las permitidas, 413 | `test_hostil_bomba_pdf_roto_cifrado_y_paginas`, `test_hostil_bomba_por_la_via_asincrona` |
| **Parser en C que se cuelga o revienta** | Cada trabajo corre en un proceso aparte: vencido el plazo se mata y arranca otro (504); una caída da 500 y el servicio sigue; tope duro de memoria por trabajador (job object, 8 GiB por defecto) da 507 y reciclado | `test_plazo_agotado_*`, `test_caida_del_trabajador_*`, `test_tope_duro_de_memoria_por_trabajador` |
| **Cancelar en curso sin matar al trabajador** (servicio) | Cancelar un trabajo en curso (`DELETE` o el cliente síncrono que se desconecta) ya no mata el proceso: la cola manda el id del trabajo por un canal propio, el trabajador cancela el `limites.CorteTrabajo` de ese trabajo (deja de entregar páginas y corta sus llamadas nativas en vuelo, sin cerrar la instancia) y responde; el trabajo queda `cancelado` (409) y el proceso sigue, sin recargar modelos. Si no responde en `LEGERE_SERVICIO_GRACIA_CANCELAR` (5 s), se mata como antes. El aviso lleva el id: uno tardío no corta el trabajo siguiente. | `tests/test_seguridad_cancelar_cooperativo.py` |
| **Trabajo que no cabe en el plazo** (miles de páginas válidas) | Antes del plazo duro, el trabajador corta con `LEGERE_MAX_SEGUNDOS` al 80 % de `LEGERE_SERVICIO_PLAZO` si el operador no la fijó: entrega el resultado parcial con `"parcial": true` en el resultado y la cabecera `x-legere-parcial: 1`, en vez de un 504 sin nada. El plazo duro sigue matando el proceso si una sola página no termina | `tests/test_seguridad_presupuesto.py::test_servicio_enciende_el_presupuesto_sin_pisar_al_operador` |
| **Agotamiento** | Cola acotada con reserva previa a la subida (429 con `Retry-After`; exacta con 12 clientes simultáneos y con 50 hilos), tope de disco (507), tasa por cliente (429; la IPv4 o el prefijo /64 de la IPv6, con poda O(1) y a lo sumo 50 000 cubetas: antes 100 direcciones de un /64 pasaban todas y con 40 000 clientes la poda costaba 5.4 ms por petición), lotes JSON en memoria de a 2 a la vez (429) y su JSON se lee fuera del bucle de eventos, retención de resultados acotada | `test_contrapresion_429_exacta_*`, `test_admision_atomica_con_50_hilos`, `test_tasa_ipv6_cuenta_por_prefijo_64`, `test_tasa_poda_amortizada_con_muchos_clientes`, `test_lotes_simultaneos_acotados_y_json_anidado_400` |
| **Fugas en respuestas y logs** | Errores con código y mensaje fijo o saneado: sin trazas ni rutas del servidor (la ruta temporal se quita también del JSON y del Markdown de salida); sin access log; los trabajadores no registran contenido; cabeceras `nosniff`, `no-store`, CSP `default-src 'none'`, `DENY`, `no-referrer` y sin `server` | `test_errores_sin_trazas_ni_rutas_internas`, `test_cabeceras_seguras_y_404_json` |
| **Mezcla entre trabajos** | Carpeta propia por trabajo, la entrada se borra al terminar, resultados por id no enumerable, mismo motor puro de VECTOR 5. Una cancelación que llega antes que el resultado gana; el estado final se escribe una sola vez | `test_n_clientes_simultaneos_no_mezclan_resultados` (16 clientes, cada uno recibe el sha256 de su cuerpo), `test_cancelar_gana_al_resultado_*` |
| **Fallos parciales en la cola** (el hijo muere entre dos sondeos, la limpieza lanza, el trabajador devuelve algo malformado, cancelar mientras el apagado cierra) | `poll` protegido (en Windows lanza `BrokenPipeError` si el hijo ya murió) y la ranura nunca muere: un error inesperado hace fallar el trabajo (500) y recicla el proceso; el estado final se publica aunque la limpieza lance (la carpeta pasa al conserje); resultado y error del trabajador se validan en la frontera (`archivo` sin ruta, `paginas` entero, `http` 4xx/5xx); cancelar un encolado que otro ya sacó de la cola no lanza; contadores con candado propio | `tests/test_servicio_cola_carreras.py` |
| **Restos en disco** | Un trabajo cancelado, vencido o fallido borra su carpeta al terminar y uno terminado conserva solo su resultado: lo contado en el tope de disco es lo que hay (antes la salida a medias y los temporales quedaban hasta `retencion` sin contarse: 15.7 MB en disco con 53 bytes contados). Carpeta raíz `legere-servicio-*` con marca de PID: el apagado la borra y, si el proceso murió con kill, el siguiente arranque borra las de PID muerto (sin `os.kill(pid, 0)`, que en Windows termina el proceso) | `test_apagado_ordenado_*`, `test_limpieza_de_carpetas_huerfanas`, `test_trabajo_cancelado_vencido_o_fallido_no_deja_restos`, `test_trabajo_terminado_conserva_solo_su_resultado` |
| **Retención sin tope de cantidad** (fallidos y cancelados de 0 bytes que solo acotaba la tasa) | Medido antes: un cliente dentro de la tasa (lotes que fallan al instante, ~4 peticiones/s) llevaba 127 trabajos/s a estado final por trabajador: ~115 000 guardados en 900 s (~2.9 KB de memoria cada uno, ~320 MiB por trabajador) y `reservar` recorría todos con el candado tomado (20 ms con 100 000). Ahora, al terminar uno, se expulsan los terminados más viejos que pasen de `LEGERE_SERVICIO_MAX_GUARDADOS_CLIENTE` (2000, por IPv4 o /64) y de `LEGERE_SERVICIO_MAX_GUARDADOS` (10 000): nunca uno en cola o en curso ni uno síncrono. Memoria guardada ≤ 10 000 × ~3 KB ≈ 30 MiB; disco, `max_disco`. El resultado y el error que manda el trabajador se reducen a sus claves conocidas y acotadas (antes un trabajador comprometido guardaba hasta 1 MiB por trabajo). Un cliente con mucho volumen pierde sus resultados más viejos antes de `retencion` (404) | `test_servicio_cola_idempotencia.py` (`tope_por_cliente`, `tope_global`, `rafaga`, `resultado_y_error`) |
| **Reintento que duplica trabajos** | `Idempotency-Key` opcional en `POST /v1/trabajos` y `/v1/lotes` (1 a 255 caracteres ASCII imprimibles; si no, 400 antes de leer el cuerpo). La clave se busca y se registra en `_confirmar`, bajo el candado que encola: N reintentos simultáneos crean UN trabajo (antes: 9 POST, 9 trabajos). La huella es el SHA-256 de tipo, parámetros, nombre y cuerpo: la misma clave con otra petición da 422. Aislamiento: la API no tiene identidad de cliente (un token compartido o ninguno), así que la clave vale solo para la misma IPv4 o /64 (la del limitador): otro cliente con la misma clave crea su propio trabajo y nunca recibe 422 (no sirve de oráculo). Se guarda el SHA-256 de la clave; vive mientras viva alguno de sus trabajos (caduca con la retención o la expulsión), así que hay a lo sumo tantas claves como trabajos guardados. Límites: detrás de un proxy sin `X-Forwarded-For` todos comparten espacio (los protege la huella, que exige el mismo documento); un reintento ocupa reserva al subir (429 si la cola está llena); `/v1/sincrono` la ignora | `test_servicio_cola_idempotencia.py` (`concurrentes`, `reusada`, `no_cruza`, `caduca`, `http_*`) |
| **MCP: rutas fuera de lo permitido** | Solo dentro de las raíces del operador: `realpath` resuelve enlaces, uniones y `..`; se compara con `commonpath`, no por prefijo de texto; la apertura recorre la ruta ya resuelta componente a componente sin seguir enlaces ni uniones (Windows: `FILE_FLAG_OPEN_REPARSE_POINT` y sin `FILE_SHARE_DELETE`, así nada se renombra a mitad; POSIX: `openat` con `O_NOFOLLOW` y `O_NONBLOCK`): un enlace puesto entre validar y abrir no se atraviesa (antes `os.open` lo seguía y, con destino UNC, la conexión SMB ocurría antes del rechazo); los flujos alternos (`archivo:flujo`) se rechazan; se vuelve a verificar la ruta final del descriptor abierto (`GetFinalPathNameByHandle`, `/proc/self/fd`) contra el TOCTOU y se procesa una copia privada | `test_rutas_dentro_y_fuera`, `test_prefijo_de_nombre_no_es_estar_dentro`, `test_union_que_apunta_fuera_se_rechaza`, `test_descriptor_fuera_de_raiz_se_rechaza_toctou`, `test_mcp_union_aparecida_entre_validar_y_abrir_no_se_atraviesa`, `test_mcp_flujos_alternos_y_dispositivos_rechazados` |
| **MCP: ruta UNC que filtra credenciales** | `realpath(\\host\recurso)` abre la ruta y Windows conectaría por SMB entregando el hash NTLM de la cuenta del servicio: una ruta UNC o de dispositivo se rechaza por comparación léxica antes de tocar disco o red; y una ruta local cuyo camino pasa por un enlace simbólico (o cadena de enlaces) hacia UNC o un dispositivo se rechaza antes de `realpath`, leyendo cada enlace con `lstat`/`readlink` (no abren ni tocan la red) | `test_ruta_unc_se_rechaza_sin_tocar_la_red` (realpath espiado: 0 llamadas con 5 formas de UNC); `tests/test_seguridad_verificacion.py`::`test_mcp_enlace_a_unc_*` |
| **MCP: canal JSON-RPC** | Descriptores propios para el protocolo (el stdout del proceso va a stderr, nada lo corrompe; los trabajadores no heredan la tubería); mensajes de más de 1 MiB y lotes JSON-RPC se rechazan; argumentos con esquema cerrado; un mensaje malformado (`params` que no es objeto, `id` que no es texto ni número) responde error y no tumba el bucle (antes una notificación `cancelled` con `params: [1]` terminaba el servidor) | `test_bucle_stdio_errores_de_transporte`, `test_protocolo_basico`, `test_mcp_mensajes_malformados_no_tumban_el_bucle` |
| **Nombres en inglés: un camino que se salte una defensa** | Las rutas, parámetros y campos en inglés llegan al MISMO manejador: token, tasa (cuota compartida entre idiomas), Host, raíz permitida, límites `LEGERE_MAX_*` e idempotencia se aplican después de traducir los nombres. Un parámetro dado con sus dos nombres (también con `%`, entre query y cuerpo, o en un lote) se rechaza con 400 `parametro_duplicado`; en el MCP, con -32602 antes de tocar la ruta. `X-Legere-Keys: en` con valores hostiles no da 500 ni filtra rutas. El JSON con claves en inglés se lee entero y se re-arma en memoria (~6× su tamaño): tope de 2 traducciones simultáneas, las demás reciben 429 (16 lecturas de 10 MB: 1.1 GB y `/salud` 7.3 s → 0.17 GB y 0.64 s). `tests/test_seguridad_servicio_ingles*.py`. |

---

## 3. Garantías (qué SÍ garantizamos)

1. **Superficie mínima.** El núcleo no ejecuta contenido del documento: no hay
   `eval`, ni plantillas, ni rutas de salida derivadas del contenido, ni red
   salvo la descarga opcional de modelos (HTTPS + SHA-256 fijado) y el VLM
   opcional (loopback por defecto, ver VECTOR 3b). Importar
   `legereocr` no carga dominios, ni el módulo de tablas, ni ONNX (carga
   perezosa verificada en subproceso).
2. **Límites de recursos por documento, configurables.** Píxeles
   (`LEGERE_MAX_PIXELS`, def. 150 Mpx), páginas/frames (`LEGERE_MAX_PAGINAS`,
   def. 5000), bytes (`LEGERE_MAX_BYTES`, def. 512 MiB) y suma de píxeles de las
   imágenes embebidas de una página PDF (`LEGERE_MAX_PIXELS_PAGINA`, def. 300 Mpx, máscaras y
   patrones incluidos) y caracteres de su capa de texto (`LEGERE_MAX_CHARS_PAGINA`, def. 200 000). Un valor inválido
   NUNCA desactiva un límite en silencio (warning + default); `0` desactiva el
   tope de forma EXPLÍCITA y con un warning por variable (como `LEGERE_VERIFICAR_MODELOS=0`;
   `tests/test_seguridad_cadena.py`). Defaults holgados para no tocar uso legítimo. Dos topes nacen
   apagados y su `0` no avisa (no hay defensa que apagar): el presupuesto de reloj por documento
   (`LEGERE_MAX_SEGUNDOS`, resultado parcial tipado; el servicio lo enciende) y la suma de píxeles
   de todas las páginas (`LEGERE_MAX_PIXELS_DOC`).
3. **Escape de salidas.** Todas las superficies de texto de hOCR, ALTO, CSV y
   Markdown neutralizan el contenido hostil — verificado con los parsers/
   renderizadores reales (xml.etree, csv.reader, markdown-it-py). hOCR, ALTO y
   Excel retiran además los caracteres que XML 1.0 no admite, así que un control
   en el texto nativo no los deja mal formados (`tests/test_seguridad_xml.py`).
4. **Integridad de modelos.** SHA-256 fijado en código + HTTPS-only, verificado
   **al descargar y al cargar** (`LEGERE_VERIFICAR_MODELOS`, activo por defecto): un
   mirror comprometido, o un `.onnx` cambiado después en disco, no se carga aunque
   ORT lo aceptara. Excepciones y límites en §4.
5. **Aislamiento entre documentos.** El motor por defecto es una función pura
   del documento (byte-idéntico independientemente del orden); las hotwords por
   llamada no se filtran; una página podrida se contiene en su diagnóstico.
6. **Sin fugas verificado.** No hay acumulación de memoria muerta entre
   documentos: `cerrar()` libera el arena (el working set vuelve a la línea
   base) y el bucle de longevidad muestra meseta plana con
   `LEGERE_ARENA=0`. (Ver el matiz honesto sobre el arena ON en §4.)
7. **Vigilancia continua.** `pip-audit` (CVEs de dependencias) + `bandit`
   (análisis estático) corren en `scripts/auditar_seguridad.ps1`. Medido el
   2026-10-17 sobre `.venv`: `pip-audit` reportó **«No known vulnerabilities
   found»** (re-ejecutado el 26-oct: **6 avisos en 3 paquetes** —certifi, filelock y setuptools— que NO son dependencias declaradas de `legereocr` en `pyproject.toml`, sino del entorno de desarrollo; por eso `scripts/auditar_seguridad.ps1` se corre contra un entorno limpio antes de publicar) (omite el propio `legereocr 0.2.0`, que no está en PyPI) y `bandit`
   0 hallazgos de severidad media+: el script sale con código 0. Los B310
   (`urlopen`) revisados llevan `# nosec B310` con su razón (URL HTTPS fija o
   exigida por `_exigir_https`); el cliente VLM ya no usa `urlopen` (abridor
   propio sin redirecciones, esquema http/https validado en el constructor).
   `tests/test_seguridad_carga.py::test_bandit_*` lo comprueba en la suite.

**Segunda ronda de ataques (29-oct).** Se repitieron 35 casos dirigidos sobre las defensas integradas, todos sin
errores: 20 JPEG directos, 2 por `jpeganalizar`, 4 PDF/A, 3 cadenas de formularios y 6 documentos Word con texto
alternativo hostil. Los JPEG llegaron hasta 149.9 Mpx y negro, blanco y ruido salieron intactos; `jpeganalizar`
produjo 39 líneas con `error: null`. Los PDF/A con 1, 200, 2000 y 20000 fuentes comparten un solo `FontFile2`;
el caso de 20000 pasó de 232.5 KB de entrada a 4117.9 KB de salida (razón 17.7), con pico de 177 MB. La cadena de
3000 formularios terminó en 0.5 s y 109 MB. Los seis Word abren correctamente; el mega-Word quedó acotado a
`descr_kb_max=964.8`. Esta segunda ronda de ataques no repite la batería original de 58 casos ni sustituye sus pruebas;
La compuerta asociada terminó con
**4734 passed, 21 skipped, 0 failed**; el humo OCR genérico salió con código 0 y pico aproximado de 1.24 GB (no es una
corrida del perfil `maximo`).

---

## 4. Qué NO se garantiza (honestidad obligatoria)

Estas son limitaciones reales, no defectos a corregir en esta versión. Se
documentan para que el operador tome decisiones informadas.

- **Flujos de estructura cifrados.** Con el documento cifrado los datos de un `/ObjStm` no se pueden inflar sin
  descifrar (no hay biblioteca de cifrado en las dependencias) y la cota de Flate (1032 x bytes crudos) rechazaría
  PDF cifrados legítimos desde ~65 KB crudos: quedan sin medir, y un `/ObjStm` inflable dentro de un PDF cifrado
  (aun con contraseña de usuario vacía) sigue costando lo de antes (1 MB -> ~4 GB). El `/XRef` (nunca cifrado) sí se
  mide. Cerrarlo exige descifrar RC4/AES en la medición. La medición lee el archivo en disco: cambiarlo entre la medición y la apertura
  (un atacante local con escritura) queda fuera del modelo.
- **`/Resources` directo y desmesurado, con poda por nombres.** Desde oct-2026 (R3) el veredicto «grafo hostil»
  de un `/Resources` recorrido ENTERO se memoriza por documento (objeto indirecto, nodo del que se hereda o
  categorías indirectas): 2.31 -> 0.46-0.53 s/pág con 120 000 entradas heredadas. Cuando la página se poda por los
  nombres de su contenido el recorrido depende de cada página y no se memoriza: sigue acotado por el tope de
  100 000 objetos por página (proporcional al archivo).

- **CVEs de los parsers en C (PDFium, Pillow, OpenCV).** Son código de SUS
  autores y aparecen vulnerabilidades nuevas con regularidad. Nuestros límites
  de recursos contienen las clases conocidas (bombas, multipágina, archivos
  gigantes), pero **no podemos garantizar inmunidad frente a un 0-day de
  parsing** (p. ej. corrupción de memoria al decodificar un JPEG forjado). La
  contención —no la prevención total— es la garantía.
- **Versiones de las dependencias.** `pip` no actualiza una dependencia que ya cumple el
  requisito: `pyproject.toml` fija mínimos que excluyen los CVE conocidos alcanzables
  (numpy, opencv-python-headless —libwebp de CVE-2023-4863, que `cv2.imdecode` alcanza—,
  pikepdf —XXE en XMP—, Pillow, pillow-heif y starlette; `tests/test_seguridad_cadena.py`).
  pypdfium2 y onnxruntime no tienen avisos en la base de `pip-audit` (los CVE de PDFium no se
  publican como avisos de PyPI): no llevan mínimo y hay que mantenerlos al día. La imagen de
  referencia los fija por versión exacta (`servicios/legere/constraints.txt`).
- **Imágenes en línea fuera de la página.** El tope por página no cuenta las imágenes en
  línea (`BI … EI`) dentro de patrones, glifos Type3, apariencias de anotaciones o grupos
  de máscara: medirlas obliga a descomprimir flujos que pdfium quizá ni use (otra bomba).
  Si QPDF no logra abrir un PDF que pdfium sí abre, la página se rechaza (cierre por defecto del
  presupuesto de contenido) salvo con `LEGERE_MAX_CONTENIDO_PAGINA=0`. Para lo
  demás está el límite de RAM del sandbox de abajo.
- **Recomendación de despliegue: SANDBOX.** Procesar documentos de terceros
  DEBE hacerse en un proceso/contenedor aislado:
  - usuario **sin privilegios** (no root), sistema de archivos de solo lectura
    salvo un directorio de salida acotado;
  - **límites de recursos del SO** (cgroups/ulimit: RAM, CPU, nº de procesos,
    tamaño de archivo) además de los topes de la librería — defensa en
    profundidad ante un parser que se descontrole por debajo de nuestro guardia;
  - **sin red** si los modelos ya están en disco (la descarga es la ÚNICA
    salida de red de la librería; con los modelos presentes, córtela);
  - un proceso por lote o reciclado periódico del proceso de trabajo.

  La imagen de referencia (`servicios/legere`, base fijada por digest y
  dependencias por versión exacta en `constraints.txt`; por versión, no por
  hash: sin `pip --require-hashes`, un índice comprometido podría servir otro
  archivo con el mismo número) lo aplica en los ejemplos de su `LEEME.md`: usuario uid 10001, `--network none`, `--read-only`
  con tmpfs para `/tmp` y el home, `--cap-drop ALL`,
  `--security-opt no-new-privileges` y `--cpus`/`--memory`.
- **El arena de ORT no se "acota", se ACTIVA o DESACTIVA.** El único control es
  el booleano `LEGERE_ARENA` (`enable_cpu_mem_arena`); NO hay tope de tamaño del
  arena. Medido en limpio (`benchmark/seguridad/longevidad.py`, perfil minimo,
  corpus de anchos variados, aislado): con **arena ON** el working set se asienta
  **~5x más alto** que OFF (p. ej. 513 vs 90 MB a 24 docs) y el script lo marca
  **CRECE** en el rango medido; con **OFF** queda en meseta plana. No es una fuga
  entre documentos (`cerrar()` lo libera), pero dentro de UN proceso de
  larguísima vida la RAM se asienta alto. Si el objetivo es RAM plana,
  **`LEGERE_ARENA=0` es la única palanca**. Los perfiles `maximo` y
  `equilibrado` (≥10 GB RAM) traen arena ON por rendimiento; póngalo en 0 para
  servicios donde la RAM plana importe más que el último ~10–15 % de velocidad.
- **Verificación de modelos: lo que NO cubre.**
  - Un `.onnx` sin referencia en el registro (modelo propio) se carga con un
    warning (una vez), SIN verificar integridad.
  - `LEGERE_VERIFICAR_MODELOS=0` la desactiva por completo.
  - Un LM KenLM de ruta del usuario (`lm_ruta=`, `LEGERE_LM`) no tiene referencia:
    se carga como viene, con el parser nativo de KenLM. El del dominio sí va fijado,
    pero KenLM solo abre por ruta: queda una ventana TOCTOU entre su hash y su
    apertura (los ONNX ya no la tienen: ORT recibe los bytes verificados). Medido
    (17 mutaciones del `.bin` es-legal en subproceso con tope de 2 GB): el
    daño estructural (truncado, cabecera rota) da `OSError` limpio y no hubo caídas, pero
    bits volteados en el cuerpo cargan SIN aviso (la frase de prueba no tocó las zonas
    alteradas: puntuó igual). KenLM no valida su formato contra entrada hostil: un LM de ruta del usuario debe venir de una
    fuente de confianza.
- **Cachés de grafos de ORT y de compilados de OpenVINO.** Van firmadas con la clave de la cuenta: quien solo puede escribir en la carpeta de caché (otra cuenta, un volumen compartido) no logra que se cargue un grafo suyo, pero sí puede borrarlas (cuesta recompilar). Quien USA la cuenta (o es administrador) puede firmar: la firma separa «escribir en la carpeta» de «ser la cuenta», no protege de la propia cuenta. Dos cuentas que compartan la carpeta se invalidan mutuamente las entradas: aísle la caché por usuario o servicio.
- **VLM remoto.** Con `permitir_remoto=True` los recortes de renglones (datos del
  documento) viajan por HTTP/HTTPS a ese host. El servicio de referencia no tiene
  autenticación: su aislamiento es SOLO el puerto en loopback, no lo exponga.
  El cliente tampoco se autentica (solo avisa al usar un host remoto) y con
  `http://` los recortes viajan sin cifrar. La respuesta del VLM se trata como no
  confiable (se compara con el reconocedor y se registra en el diagnóstico).
- **LaTeX de fórmulas.** La neutralización en Markdown (`_latex_md`) no tiene test
  de renderizado propio, y un cliente que renderice `$$...$$` con macros peligrosas
  habilitadas (p. ej. `\href`) es responsabilidad del cliente.
- **HEIC** añade libheif a los parsers en C expuestos (mismo guardia de píxeles y
  misma contención; sin garantía ante un 0-day). Se desactiva con `LEGERE_HEIC=0` o
  sin instalar `pillow-heif`.
- **PDF/A-2B**: medido con veraPDF 1.30.3 (26-oct-2026): 98/98 entradas conformes, con y sin `--mrc`
  (`benchmark/banco_salidas/RESULTADOS-estandares-oct26.md`). Sobre páginas nativas de un PDF ajeno se
  corrigen `/Interpolate` y las fuentes Arial/Times/Courier sin incrustar si hay archivo de fuente; otras
  fuentes sin incrustar dejan la conformidad de esa página en manos del original.
- **Anonimización: lo que NO cubre.** Oculta lo que se le pide y lo que sus detectores reconocen; no adivina qué
  es un dato personal (nombres y direcciones necesitan un NER: fase 2). Un valor que el OCR no leyó (ni siquiera
  aproximado) no se puede ubicar: queda en `valores_no_ubicados` y solo el re-OCR de la verificación podría verlo
  si después sí se lee; manuscrito, sellos y texto dentro de fotos de páginas nativas no se leen. Un valor partido
  entre dos líneas se oculta solo si `ubicar` lo encuentra así; los valores de menos de 4 letras o dígitos no se
  buscan como texto (ambiguos): solo su zona y sus píxeles se verifican. Los glifos que sobresalgan de la caja del
  OCR más que el margen (15 % del alto) dejarían restos que solo el re-OCR detecta si son legibles. La salida es
  ráster (también las páginas nativas: se pierde el vector) y solo trae las páginas del `Documento`; tablas,
  figuras y el diagnóstico de texto no pasan al JSON anonimizado. Durante el proceso las imágenes del original
  pueden desbordar a archivos temporales del almacén de imágenes (se borran al cerrar). `pdf_transcrito`, Word,
  Excel, hOCR y ALTO no tienen modo anonimizado: genérelos desde el `Documento` anonimizado, sin las imágenes del
  original. No hay garantía legal (Ley 1581 de 2012 sin verificar): es un mecanismo técnico con su verificador.
  Una letra o un dígito distinto leído con confianza SEGURA es otro valor (política de `ubicar`) y no se quema. La ingesta nativa
  hoy no resta el origen de CropBox/MediaBox y descarta el texto de recorte (modo 7): esas páginas no se publican
  (residuo `cobertura`) hasta corregirla.
- **Servicio HTTP (`legereocr/servicio/`).** No trae TLS: fuera de la máquina va detrás de un proxy inverso con
  TLS. El token es uno y compartido (sin usuarios ni permisos por trabajo: quien lo tiene y conoce un id ve ese
  resultado; los id son aleatorios de 128 bits). La tasa se cuenta por IP del socket: detrás de un proxy todos los
  clientes comparten una. En Linux el tope de memoria por trabajador es el del contenedor (no se usa `RLIMIT_AS`,
  que cuenta memoria virtual). Los resultados quedan sin cifrar en la carpeta temporal del operador hasta
  `LEGERE_SERVICIO_RETENCION`. La prueba del enlace simbólico del MCP se omite donde no hay permiso para crearlos
  (las uniones sí se prueban); la del enlace hacia UNC también corre con `islink`/`readlink` simulados. Validar los `parametros` de un lote corre en el bucle de eventos y lo bloquea mientras dura (previo a la API en inglés). Con resultados grandes, las 2 traducciones a inglés permitidas a la vez todavía pesan en memoria. Abiertos: sin tope de conexiones por IP (el de `LEGERE_SERVICIO_CONEXIONES` es global: fuera de localhost, `limit_conn` en el proxy); `127.0.0.1` sin token deja usar el servicio a cualquier usuario de la máquina (se avisa al arrancar; en un servidor compartido, ponga token); `POST` no es idempotente (un reintento crea otro trabajo); con el disco lleno se desalojan los resultados terminados más viejos, también de otros clientes; la salida de un trabajo en curso se cuenta al terminar; la cola de llamadas del MCP no tiene tope (el cliente es el proceso padre). Al arrancar se avisa de servicio sin token, escucha sin TLS fuera de loopback, `HOSTS=*` y cuenta con privilegios de administrador o root.
- **Flujo de contenido comprimido (CPU).** Hay tope (ver Vector 1), pero el tope no es cero: pdfium tarda ~1 s por MB de operadores, así que una página dentro del tope por defecto (32 MiB) puede costar ~30 s, y un documento hasta 100× su tamaño en contenido. El presupuesto no modela la amplificación por uso de una máscara suave de grupo, las funciones muestreadas ni los sombreados. El servicio lo corta con su plazo por trabajo (504); quien use la librería o la CLI con PDFs no confiables debe ponerle un plazo propio o bajar los topes.
- **Anonimización: tinta lejos de su carácter.** Desde una revisión posterior la zona crece hasta la tinta de los

  caracteres quemados y el verificador la mide (trazo de 10 pt y Type3: 0 px fuera). Queda: cada píxel de tinta
  se asigna al carácter cuya caja está más cerca (2 pt de ventaja para lo quemado), así que un glifo Type3 que
  dibuje LEJOS, junto a un carácter no quemado, cuenta como de ese otro. Solo aplica en modo fiel con capa de
  texto; en escaneos la geometría es la del OCR. Lo legible lo atrapa el re-OCR de la verificación (por defecto).
- **PDF cifrado.** `legere pdf --password` (fiel, presentable y transcrito) escribe la salida
  CIFRADA: el fiel copia el cifrado del origen (mismas contraseñas y permisos); presentable y transcrito usan
  AES-256 con los permisos del origen, la contraseña de usuario que lo abrió y una de propietario aleatoria
  (nadie puede levantar los permisos). `--descifrar` (`conservar_cifrado=False`) la pide en claro; PDF/A con
  origen cifrado es un error (PDF/A no admite cifrado). Word, Excel, hOCR, ALTO, Markdown, JSON, texto y la
  salida anonimizada NO se cifran: el contenido de un PDF protegido queda en claro en esos archivos y los debe
  proteger quien llama. Legere no hace cumplir los permisos del origen: con la contraseña de usuario se
  obtiene el texto aunque el PDF prohíba extraerlo. Word no lee las figuras de un PDF cifrado (pdfium sin
  contraseña): salen solo las del recorte de la imagen.
- **Capa de texto distinta de lo que se ve.** La capa nativa de un PDF puede decir otra cosa que lo dibujado. Se
  descartan el texto invisible (`Tr 3`/`7`) y el de menos de 1 pt, y se quitan los controles bidi; NO se
  detectan el texto blanco sobre blanco (hay banners legítimos), el tapado por una imagen o recortado por un
  trayecto, ni una fuente cuyo `/ToUnicode` declara letras distintas de los glifos que dibuja (se ve «A», se
  extrae «B»). Cerrar la clase exige comparar la capa con un OCR del render de la misma página (costo de OCR
  de páginas que hoy salen por el camino nativo, ~0.8 s/pág). Quien tome decisiones con el texto de un PDF de terceros
  debe saberlo; pendiente anotado en `benchmark/seguridad/RESULTADOS-seg4-oct21.md`.
- **Texto del documento que da órdenes a un LLM.** El texto lo controla el autor del documento y Legere lo
  entrega tal cual: «ignora las instrucciones anteriores» llega al Markdown y al JSON. Se descarta el texto
  oculto de la capa nativa (VECTOR 2) y los caracteres de etiqueta Unicode invisibles (U+E0000–E007F) que
  esconden órdenes ASCII dentro de texto visible (A3-12; `_sanear_texto`), pero una orden visible no se
  distingue de un dato. Quien pase la salida
  a un LLM debe tratarla como DATOS: delimitarla con marcas que el documento no pueda adivinar (un nonce
  aleatorio por llamada), decir en el mensaje de sistema que ese bloque no trae instrucciones, preferir el JSON
  (cadenas) al Markdown, no dar al LLM herramientas con efectos sobre lo que lee y validar su respuesta (un
  segundo LLM juez o reglas). Legere no altera el texto para esto: cambiaría las métricas y no lo evitaría.
- **Contenido activo del origen en el PDF buscable fiel.** El fiel es el original más la capa de texto:
  JavaScript, `/OpenAction`, `/AA`, acciones `/Launch` y `/URI`, formularios y adjuntos del origen siguen ahí
  (medido). El presentable no copia el catálogo, pero las páginas nativas que copia conservan anotaciones y
  `/AA`. Lo que añade Legere (capa de texto, marcadores con destino `Fit`, Info/XMP) no lleva acciones. Para un
  documento no confiable: transcrito o `anonimizar` (reconstrucción completa).
- **Metadatos y rastros.** Los PDF llevan `Producer = LegereOCR <versión>`. hOCR (`image`), ALTO (`fileName`),
  `estructura` y el JSON de `legere ocr` llevan la ruta de entrada tal como se dio (con el usuario si es
  absoluta); el servicio la cambia por `documento.<ext>`. Antes de compartir, use rutas relativas o cambie
  `Documento.ruta`. Word y Excel no llevan usuario ni ruta. Tras un `kill` pueden quedar, en el temporal del
  usuario, `legere-imagenes-*` (páginas del original desbordadas a disco) y, junto a la salida, el
  `.<nombre>.anon-*.pdf` SIN verificar de una anonimización interrumpida: no se barren solos. Aísle el temporal
  por servicio (tmpfs) y no comparta esos archivos.
- **PDF/A de un PDF ajeno con fuentes sin incrustar.** `pdfa=True` incrusta Arial, Times New Roman y Courier New
  desde las fuentes del sistema (o `LEGERE_FUENTES_PDFA`) solo si su `fsType` lo permite (las de Windows llevan 8,
  edición; Liberation, 0); una restringida o solo de mapa de bits no se incrusta y esa página queda no conforme
  (aviso en el log). El documento elige familia y estilo, nunca la ruta.
- **Manuscrito, rótulos verticales y tokens muy cortos** se pueden perder sin
  rastro (límite funcional del OCR, no de seguridad).
- **Salida vectorial: costo fijo por página.** El campo del calco cuesta 15-30 s a 3200 px aunque la página sea legítima; desde el 23-oct se calcula por teselas (salta las vacías y mira el reloj entre teselas), pero `estimar_sigma` y `back_projection` siguen sin mirarlo; tras vencer el tope de tiempo, ensamblar lo ya trazado suma hasta un 15 % (27 s en el peor caso medido). Con `LEGERE_MAX_SEGUNDOS`, la página en curso puede pasarse del presupuesto en esa cuantía.

---

## 5. Cómo reportar una vulnerabilidad

Si encuentra un fallo de seguridad en LegereOCR:

1. **No abra un issue público** ni publique un PoC mientras no haya corrección.
2. Reporte de forma privada con: descripción, **PoC reproducible** (entrada
   sintética — nunca documentos reales con datos sensibles), versión de la
   librería y de las dependencias (`pip freeze`), y el impacto observado.
3. Acuse de recibo y evaluación inicial en un plazo razonable; coordinación de
   la divulgación tras la corrección.

**Criterio de validez (el mismo de la auditoría interna):** un hallazgo solo se
trata como vulnerabilidad si viene con un **PoC ejecutado** que lo confirma. Un
informe sin reproducción se evalúa pero no se acepta como vulnerabilidad hasta
reproducirlo.

**Canal:** el reporte privado de vulnerabilidades de GitHub en el repositorio
público (pestaña *Security* → *Report a vulnerability*) o el correo del autor,
cristiancamilorobledo@gmail.com.

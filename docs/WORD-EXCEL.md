# Word y Excel

Diseño, reparto y métricas de la reconstrucción de `legere word` / `legere excel`. El detalle de cada módulo vive en su docstring.

## 1. Qué se prometió y qué había (diagnóstico de partida)

La promesa: **igual al original**, **tablas correctas**, **texto limpio y
editable**, **Excel listo para datos** y **las imágenes (logos de encabezado, sellos, firmas) extraídas y
puestas donde y del tamaño en que se ven en el documento**.

Lo que salía (muestra variada de 18 páginas: escaneos reales con tabla, texto corrido, formularios,
fotos, sintéticos y pliegos nativos; evidencia no publicada,
gitignorado):

- **Un solo tamaño de fuente para todo el documento** (mediana de alto de línea × 0.62, mínimo 6 pt):
  texto diminuto, títulos iguales al cuerpo, sin negritas reales.
- **La página como un chorro de párrafos**: sin espacio vertical, sin sangrías, sin centrado ni
  justificado; renglones de formulario (`etiqueta ____ , etiqueta ____`) fundidos en un párrafo.
- **Logos perdidos o mal puestos**: logos con texto se descartan (se leen como texto); los que entran,
  apilados en línea, sin su posición ni su tamaño; dos logos lado a lado salen uno debajo del otro.
- **Tablas**: tablas regladas limpias no detectadas (pliego nativo de 39 filas salió como texto);
  rejillas vacías con el texto volcado debajo; tabla sin reglas con anchos que se salen de la página
  (solo se ve la 1.ª columna); bordes en todas las celdas aunque el original no los tenga.
- **Excel**: números guardados como texto; sin tablas, todo el texto en `A1`; anchos que reparten
  una columna por hoja impresa; `Legere.excel()` no existía (solo la CLI).

Paddle (PP-StructureV3, mismo corpus) también falla en fidelidad (Times 12 fijo, página entera como una
tabla gigante, sin logos), así que el listón es **el original**, no Paddle.

## 2. Arquitectura

```
Pagina + imagen corregida
   │
   ├─ tablas_doc.tablas_de_pagina()   → [TablaDoc]   (rejilla por reglas + nivel 3, una sola fuente
   │                                                   para Word y Excel; bordes reales por arista)
   ├─ figuras_doc.figuras_de_pagina() → [FiguraDoc]  (logos/sellos/firmas/fotos: caja exacta, PNG
   │                                                   limpio, palabras que tapa)
   └─ maqueta.maquetar()              → Maqueta      (geometría pura, SIN docx: márgenes, bandas,
                                                       párrafos con atributos, columnas)
            │
            ├─ word.py  (render docx de la Maqueta; tablas con word_tablas.py)
            └─ excel.py (datos tipados desde TablaDoc + texto + campos)
```

Módulos e interfaces:

| Módulo | Interfaz que publica |
|---|---|
| `benchmark/word_excel/` (arnés) | `generar.py`, `medir.py`, `correr.py` (§4) |
| `legereocr/salidas/excel.py`, `api.py` (`excel`), `cli.py` (`_cmd_excel`) | `Legere.excel(ruta, salida, ...)` |
| `legereocr/salidas/figuras_doc.py` | `figuras_de_pagina(pagina, imagen, cajas_excluir, *, modelos_dir, perfil) -> list[FiguraDoc]` |
| `legereocr/salidas/tablas_doc.py`, `word_tablas.py`, `estructura_tabla.py` | `tablas_de_pagina(pagina, imagen) -> list[TablaDoc]`; `agregar_tabla(contenedor, tabla, *, esc, ancho_max_pt, sangria_pt=0)` |
| `legereocr/salidas/maqueta.py`, `word.py` | `maquetar(pagina, tablas, figuras, *, esc) -> Maqueta`; `documento_a_word(...)` (firma actual) |

Contratos de datos (dataclasses en su módulo; px de la imagen CORREGIDA salvo que diga pt):

- `FiguraDoc(caja, png: bytes, clase: str, palabras: list[Palabra])` — `caja` ajustada a la tinta
  (sin el margen de papel), `png` con el fondo de papel llevado a blanco puro, `palabras` = las palabras
  OCR que caen dentro (la maqueta las saca del flujo de texto). `clase`: `logo|foto|sello|firma|grafico`.
- `TablaDoc(caja, n_filas, n_columnas, celdas: list[CeldaDoc], fronteras_x, fronteras_y, origen, dudosa)`;
  `CeldaDoc(fila, columna, rowspan, colspan, caja, texto, lineas: list[Linea], bordes: dict[str,bool],
  vertical: bool, encabezado: bool)`. `bordes` por arista (`arriba/abajo/izq/der`) según las reglas
  reales de la imagen; `vertical` = texto girado 90°.

## 3. Reglas de maquetación

- **Una sección por página** con el tamaño y la orientación del original; márgenes = caja del contenido
  (acotados a 0.3–5 cm). Nada de saltos de página manuales.
- **Bandas por XY-cut** sobre líneas, tablas y figuras: lo apilado va al flujo; lo que va LADO A LADO
  (logo | título | logo, pie en tres bloques, dos columnas) va en una **tabla de maquetación sin
  bordes** con los anchos reales. Un renglón suelto partido en fragmentos (formulario) NO es tabla:
  es UN párrafo con **tabuladores** en las x originales.
- **Párrafos** por geometría (no por bloque relacional): misma columna, sangría y tamaño compatibles,
  hueco ≤ ~0.6× interlineado. Guiones de fin de línea se unen.
- **Atributos por párrafo**: alineación (izq/centro/der/justificado, medida con los bordes de las
  líneas), sangría izquierda/derecha y de primera línea, `space_before` = hueco real, interlineado
  EXACTO = paso real entre líneas base, tamaño de fuente y negrita por línea/palabra.
- **Tamaño de fuente**: de la tinta (alto de mayúsculas/x-height medido en la imagen, no la caja
  inflada de DBNet) y del ancho (métrica Helvetica de `pdf_transcrito._ancho_milesimas`); se agrupan
  los tamaños del documento y se redondean a 0.5 pt (un Word de verdad usa 3–5 tamaños, no 40). Cuál
  estimador manda lo deciden los números del arnés.
- **Negrita** por grosor de trazo relativo (transformada de distancia) frente a la mediana del documento.
- **Familia**: Arial por defecto (Liberation Sans en LibreOffice, métrica idéntica); detector
  serif/mono solo si el arnés mide ≥ 90 % de acierto.
- **Figuras** en línea con su tamaño exacto en pt, dentro de la banda que les toca; las que se solapan
  con texto (sello sobre firma) flotan ancladas a la página en su posición.
- Opción `saltos_originales=False`: con `True`, cada renglón termina en salto de línea (copia exacta,
  menos editable).

## 4. Métricas — todo cambio se acepta con números

`benchmark/word_excel/`:

- `generar.py`: corpus SINTÉTICO con verdad: documentos variados (oficio con logo arriba-izq y
  arriba-der, acta con títulos/negritas/justificado, formulario con renglones de tabuladores y casillas,
  tabla reglada con combinadas, tabla sin reglas con totales, dos columnas, texto girado en celda) →
  PDF (LibreOffice en WSL) → PNG 200 dpi limpio y degradado (ruido, blur, giro ±0.7°, JPEG). La verdad
  sale del PDF fuente: palabras con caja/tamaño/negrita (pypdfium2), imágenes con caja, estructura de
  tablas.
- `medir.py <original> <docx>`: renderiza el docx (LibreOffice WSL) y mide contra la verdad:
  `paginas_ok`, error de posición de palabra (mediana y p90, pt, emparejando por texto), error de
  tamaño de fuente (pt), F1 de negrita, IoU y conteo de imágenes, TEDS de tablas, CER del texto. Sin
  verdad (escaneo real) usa como referencia las cajas OCR de Legere sobre el original y las figuras del
  layout.
- `correr.py`: corre Legere (y Paddle si hay salida en `paddle/`) sobre el sintético y la muestra real
  de referencia y escribe un JSON + tabla markdown comparable entre corridas.

Metas (sintético limpio; el degradado se reporta aparte): páginas 100 %; posición mediana ≤ 3 pt y
p90 ≤ 8 pt; tamaño mediano ≤ 0.5 pt; negrita F1 ≥ 0.9; imágenes 100 % presentes con IoU ≥ 0.9; TEDS
de tablas regladas ≥ 0.95. Excel: 100 % de números tipados como número y celdas F1 ≥ 0.95.

## 5. Excel listo para datos

- `Legere.excel(ruta, salida, password=None, hotwords=None) -> Documento` (la CLI la usa).
- Una hoja por tabla (`TablaDoc`), aplanada para datos: encabezado detectado (negrita, inmovilizado,
  autofiltro), combinadas del encabezado repartidas, números/moneda/porcentajes/fechas TIPADOS (formato
  es y en detectado por columna; con cero a la izquierda o > 15 dígitos queda texto), anchos por
  contenido, ajuste de texto, impresión a una página de ancho y horizontal si es ancha.
- Hoja `Índice` (tabla → página, tamaño, dudosa, verificación aritmética), hoja `Texto` (renglones en
  orden de lectura con página) y hoja `Campos` (etiqueta/valor de la capa relacional). Nunca todo en `A1`.

## 6. Legere contra Paddle con la verdad como juez (medición de referencia)

Mismo arnés (`medir.py`), mismas 24 páginas sintéticas (12 documentos, limpio y degradado). Legere:
Word de la corrida `e2_20`, Excel de `f2_3` (solo limpio). Paddle: PP-StructureV3 3.7 (ONNX Runtime,
tablas activadas; sellos, fórmulas, gráficos y enderezado apagados), sus `.docx` y `.xlsx` tal cual
(6.43 s/pág, 3.9 GB de pico). Medias por página.

| Métrica | Legere limpio | Paddle limpio | Legere degradado | Paddle degradado |
|---|---|---|---|---|
| Páginas iguales al original | 1.00 | 0.92 | 1.00 | 0.92 |
| Error de posición (mediana del doc, pt) | 1.9 | 123 | 4.3 | 139 |
| Error de tamaño de letra (pt) | 0.13 | 1.63 | 0.29 | 1.88 |
| Negrita F1 | 0.83 | 0.45 | 0.72 | — (*) |
| Imágenes presentes / IoU | 1.00 / 0.80 | 0 / 0 | 1.00 / 0.75 | 0 / 0 |
| TEDS de tablas / solo estructura | 0.99 / 1.00 | 0.83 / 0.87 | 0.99 / 1.00 | 0.25 / 0.85 |
| CER del texto del Word | 0.057 | 0.075 | 0.057 | 0.58 |
| Excel: números tipados | 99 % | 0 % | — | — |
| Excel: celdas F1 (sin posición) | 0.99 (0.99) | 0.66 (0.85) | — | 0.00 |

(*) Con el degradado Paddle pega las palabras («FORMULARIODEREGISTRO») y deja vacías las celdas de las
tablas (la estructura sale, el texto no): casi no hay palabras que emparejar, así que su F1 de negrita no
es comparable. El CER de 0.58 lo infla ese pegado; la mediana por documento es 0.76.

Cautela: este sintético es el corpus contra el que se afinó la maqueta, así que el margen de Legere aquí
es optimista. La muestra real (sin verdad, referencia = OCR de Legere) apunta en la misma dirección en
páginas (0.94 contra 0.31) e imágenes (0.62 contra 0), pero falta un corpus real con verdad.

## 7. Seguimiento: regresión de `real_texto_3`, imágenes reales, xl y títulos

Corridas: `h_632a2fb` (HEAD, referencia), `i1` (mismo Word, referencia de imágenes nueva), `x1`
(`LEGERE_TABLAS_ESTRUCTURA=xl`). Resultados: evidencia no publicada.

| Grupo | pos med / p90 (pt) | tamaño | negrita | imágenes pres./IoU | TEDS | CER | Excel tipados / F1 |
|---|---|---|---|---|---|---|---|
| sintético limpio (h) | 0.80 / 5.5 | 0.00 | 0.83 | 1.00 / 0.80 | 0.99 | 0.054 | 96.3 % / 0.99 |
| sintético limpio (xl) | 0.80 / 5.5 | 0.00 | 0.83 | 1.00 / 0.80 | 0.95 | 0.060 | 96.2 % / 0.91 |
| degradado (h) | 3.6 / 10.0 | 0.00 | 0.72 | 1.00 / 0.75 | 0.99 | 0.054 | 96.9 % / 0.98 |
| degradado (xl) | 3.6 / 10.5 | 0.00 | 0.71 | 1.00 / 0.75 | 0.96 | 0.059 | 96.8 % / 0.94 |
| real (h) | 6.3 / 34.2 | - | - | 0.73 / 0.25 | - | 0.130 | 95.1 % |
| real (i1, referencia nueva) | 6.3 / 34.2 | - | - | 0.75 / 0.34 | - | 0.130 | 95.1 % |
| real (xl) | 6.6 / 41.4 | - | - | 0.75 / 0.34 | - | 0.116 | 95.1 % |

- **`real_texto_3`** (p90 5.35 a 10.49): no viene de `legereocr/tablas/`. Con `tablas/` de 06165e8 sobre el árbol actual
  las tablas de la página salen idénticas, y `h_632a2fb` es igual a `e3_6`. La mejora de CER (0.168 a 0.114) no es por
  emparejar más palabras (se emparejan las mismas 193). Lo que cambió: la tabla de cabecera era una de 9 filas y hoy son dos,
  y la segunda (4x3) sale dudosa y se escribe como texto con recuadros. No se logró reproducir el estado viejo con ningún
  commit; queda abierto (sospecha: salidas `e2_8` a `e2_20` reutilizaron un docx viejo con `--reutilizar`). Dejar las
  tablas de reglas dudosas como tabla empeoró (p90 12.45, CER 0.21): se descartó.
- **IoU de imágenes reales**: la referencia es ahora la región del layout intersecada con la tinta sin palabras OCR
  (`imagenes_tinta` en el cache; 0.25 a 0.34). Lo que queda es un defecto real de `figuras_doc` en escaneos (logo de
  cabecera fundido en una sola figura ancha, o figuras sueltas dentro de tablas).
- **`oficio_sello`**: en el corpus sintético no hay sello ni firma (solo el logo); el p90 14.5 son palabras mal emparejadas
  por otro corte de renglones del justificado, no posición. Falta un caso sintético de sello sobre firma.
- **Excel**: degradado 96.9 % tipados, F1 0.98; real 18/18, 95.1 % tipados (sin verdad de celdas en real).
- **xl**: empeora el sintético (TEDS 0.99 a 0.95, celdas F1 0.99 a 0.91) y las páginas reales (0.94 a 0.89) aunque baja
  el CER real (0.130 a 0.116). No es mejor para estos documentos; el selector debe limitarlo a escaneos degradados.
- **Títulos con estilo**: `Heading 1..n` por la escala de `post/titulos` sobre los párrafos de la maqueta (suelto, 1-2
  renglones, corto, mayor que el cuerpo o todo en negrita); el estilo hereda Arial, sin color ni espaciado, así la apariencia no
  cambia (arnés idéntico en acta, acta_tamanos y formulario_tabla).
- Límites conocidos: `foto_tabla_1` (la página mide 225x109 pt y el texto de la 2.a celda desborda unos puntos a la 2.a página),
  `real_texto_2` (posiciones), figuras de cabecera en escaneos.

## 8. Seguimiento: foto de tabla, sellos de color, referencia de imágenes

Corridas (evidencia no publicada): `b0` (HEAD, SIN `--reutilizar`: reproduce `h_632a2fb` e
`i1` al decimal, así que no había docx viejo), `b0n` (los docx de `b0` medidos con la referencia nueva), `s1` (el caso nuevo
antes del arreglo), `f1`/`f1b`/`f1m` (código final; `f1m` es la medición completa de los docx de `f1`; dos conversiones a PDF
de LibreOffice fallaron con `sin_render` y se midieron de nuevo sin regenerar).

| Grupo | pos med / p90 (pt) | páginas | tamaño | negrita | imágenes pres. / IoU | TEDS | CER | Excel tipados / F1 |
|---|---|---|---|---|---|---|---|---|
| sintético limpio, antes (12) | 0.80 / 5.5 | 1.00 | 0.00 | 0.83 | 1.00 / 0.80 | 0.99 | 0.054 | 96.3 % / 0.99 |
| sintético limpio, después (13) | 0.70 / 5.5 | 1.00 | 0.00 | 0.84 | 1.00 / 0.80 | 0.99 | 0.050 | 96.6 % / 0.99 |
| degradado, antes (12) | 3.6 / 10.0 | 1.00 | 0.00 | 0.72 | 1.00 / 0.75 | 1.00 | 0.053 | 96.9 % / 1.00 |
| degradado, después (13) | 3.5 / 8.9 | 1.00 | 0.00 | 0.74 | 1.00 / 0.76 | 1.00 | 0.049 | 97.2 % / 1.00 |
| real, antes (`b0n`) | 6.3 / 34.3 | 0.94 | - | - | 0.69 / 0.41 | - | 0.130 | 95.1 % |
| real, después (`f1m`) | 6.3 / 34.0 | 1.00 | - | - | 0.69 / 0.41 | - | 0.130 | 95.1 % |

«Después» lleva el documento nuevo `oficio_sello_firma` (13 en vez de 12); los 12 de siempre no cambian en ninguna métrica
(comparación documento a documento: solo cambia `foto_tabla_1`). Caso nuevo, antes (`s1`) y después: limpio imágenes IoU 0.43 a
0.77, pos p90 5.7 a 5.2, CER 0.015 a 0.004; degradado IoU 0.50 a 0.81, pos p90 23.5 a 15.5, CER 0.029 a 0.004.

- **`foto_tabla_1` (2 páginas a 1)**: la causa no era el tamaño de la segunda celda. El último trozo de un renglón con tabuladores
  («Monda» al borde de la foto) pasaba unos puntos del ancho de la celda en Arial y Word abría un renglón de más que empujaba dos
  párrafos a la página 2. `_holgura_tabs` (`word.py`) mide el exceso del último tabulador más su texto contra el ancho de la celda
  y abre solo ese exceso como sangría derecha negativa (tope 12 pt). Solo en celdas y solo si hay exceso: una versión que lo
  aplicaba a todo renglón con tabuladores empeoró `dos_columnas` degradado (pos 3.43 a 3.93) y `real_escaneo_tabla_2`, y se descartó.
  Posición del documento 3.0 / 11.8 a 2.4 / 3.9.
- **Referencia de imágenes reales (v2, `medir.py`)**: la tinta de la región del layout incluía las reglas de los marcos de celda
  y restos de letras, y el IoU de 0.25 a 0.34 castigaba figuras bien detectadas (el escudo salía recortado a 0.28 contra un
  recuadro que era la celda entera). Ahora se quitan las reglas rectas finas (apertura 60 px, sin tocar rellenos anchos) y los
  grupos de tinta de masa < 20 % del mayor. Con la referencia nueva el mismo Word da presentes 0.69 y IoU 0.41. La caché guarda
  `version_tinta`, así que se recalcula sola. Al cambiar la referencia las cifras reales de §7 y de §8 no son comparables.
- **Figuras de cabecera en escaneos**: con la referencia v2, escudo y logos de `real_escaneo_tabla_4`, `real_texto_1` y `_2`
  coinciden con la tinta de la referencia (el defecto atribuido en §7 era sobre todo de la referencia). Quedan dos defectos
  reales, sin arreglar: (1) `real_escaneo_tabla_5`: el escudo toca la cinta decorativa y la dilatación los funde en una figura
  de página entera que además se traga la primera línea del cuerpo (palabras de baja confianza pegadas); repartir con una
  dilatación menor separa la cinta en dos pedazos, peor; (2) `real_escaneo_tabla_1`: el trazo («traza») de la celda de cabecera
  ensancha el logo de la derecha 130 px; unir sin ensanchar rompe `test_firma_en_tabla_no_invade_las_celdas_con_texto` (el trazo
  es la caja que tapa la basura del OCR), así que se dejó.
- **Sello y firma de color sobre texto (nuevo)**: el generador tiene `oficio_sello_firma` (sello rojo de anillos sobre la firma
  azul y sobre el nombre del firmante, imágenes flotantes con alfa; la verdad sale del PDF). Antes el Word recortaba el sello,
  se llevaba el texto del firmante dentro de la imagen y descolocaba renglones. Ahora `_figuras_de_color` (`figuras_doc.py`)
  separa la tinta de color por matiz (rojo y azul que se cruzan son dos objetos), solo si pasa sobre texto de tinta oscura y es
  de línea (relleno < 45 %: un logo macizo o letras de color no entran), une los anillos de un mismo sello, caja ajustada a
  la tinta y PNG con alfa (tinta pura sobre transparente). Las palabras que se lleva son solo las de tinta cromática (las
  letras del sello); el texto negro debajo sigue siendo texto. La maqueta lo ancla siempre como flotante (`transparente`), en
  su posición exacta de página, detrás del texto: ni lo tapa ni lo desplaza. Límite: sellos y firmas de tinta negra no se
  separan del texto por color (siguen el camino anterior). El OCR sigue leyendo mal el texto que el sello cruza («Inventado»
  con las letras del sello), eso no es del Word.
- **`real_texto_2` (p90 26.8)**: no es del Word. (a) Una línea OCR cubre dos renglones del original (caja de 104 px contra 50) con
  el texto de ambos; la maqueta la comprime a 5 pt y salen unas 15 palabras en un solo renglón diminuto. (b) Pares falsos del
  emparejamiento del arnés: palabras repetidas cortas («de», «el») emparejadas entre columnas o párrafos, con errores de 380 a
  410 pt que inflan el p90. Límite conocido del OCR (corte de líneas en páginas inclinadas) y del arnés (el emparejamiento debería usar ventana).
- Límites conocidos: `real_escaneo_tabla_5` (figura fundida); `foto_1` y `foto_2` (fotos de documento, posición 22 y 254 pt, no se
  tocaron); falta un corpus real con verdad de sellos de color.

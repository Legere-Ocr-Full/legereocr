# Galería de LegereOCR

Un ejemplo por salida, cada uno sobre la muestra que mejor la luce. Cada imagen es la salida real del comando `legere`
que aparece en su cabecera, corrido sobre las muestras sintéticas de [`ejemplos/`](ejemplos/). Los nombres, números de
identificación y montos de esas muestras son ficticios, y los scripts de esa carpeta las reconstruyen. Nada se retocó:
las imágenes solo se recortaron y escalaron, y los recuadros de color salen de las coordenadas del JSON. Son muestras,
no mediciones: las cifras medidas están en [Cifras clave](README.es.md#cifras-clave).
Las cabeceras de las imágenes usan los nombres en inglés de los subcomandos; los nombres en español (`texto`,
`word`, `excel`, `traducir`, `comparar`, `ubicar`, `cortes`, `anonimizar`…) hacen exactamente lo mismo.

[Texto](#texto-plano) · [PDF buscable](#pdf-buscable) · [PDF presentable](#pdf-presentable-mrc--pdfa) ·
[PDF transcrito](#pdf-transcrito) · [Word](#word) · [Excel](#excel) · [Markdown](#markdown) ·
[Traducción](#traducción) · [SVG](#svg) · [Comparar](#comparar-dos-versiones) · [Ubicar](#ubicar-un-valor) ·
[Partir](#partir-un-lote) · [Anonimizar](#anonimizar) · [Más salidas](#más-salidas)

English version: [GALLERY.md](GALLERY.md)

## Texto plano

`legere texto` sobre un escaneo degradado (página torcida, ruido y poco contraste). Frente al texto que dibujó el
generador, la salida tiene **0 caracteres mal leídos de 660**. Etiquetas y valores salen en orden de lectura.

<img src=".github/assets/gallery/gallery-text.jpg" alt="Escaneo degradado de un acta de inicio junto al texto plano que leyó LegereOCR" width="100%">

## PDF buscable

`legere pdf` deja el escaneo exactamente como estaba y le añade debajo una capa de texto invisible. Así cualquier visor
de PDF puede buscar, seleccionar y copiar el texto. La imagen muestra la búsqueda de `78.450.000` en el visor, que cae
sobre el monto. El archivo pasa de 876 KB a 880 KB.

<img src=".github/assets/gallery/gallery-searchable.jpg" alt="El escaneo antes y después; en el PDF buscable la búsqueda de 78.450.000 resalta el monto" width="100%">

## PDF presentable (MRC + PDF/A)

`--presentable` endereza la página y limpia el fondo. `--mrc` la separa en capas: la tinta va a una capa nítida en
blanco y negro (CCITT G4) y el papel a un JPEG liviano. `--pdfa` escribe un PDF/A-2B de archivo. El mismo escaneo
degradado baja de **876 KB a 68 KB** y conserva su capa de texto: la búsqueda de `78.450.000` sigue encontrando el
monto.

<img src=".github/assets/gallery/gallery-presentable.jpg" alt="El escaneo degradado y torcido junto al PDF/A enderezado y limpio; el archivo pasa de 876 KB a 68 KB" width="100%">

## PDF transcrito

`--transcrito` no conserva la imagen: reescribe la página con texto de verdad en su lugar, con el tamaño, la negrita y
el color que midió el OCR. Aquí la entrada es una foto de celular, torcida y con sombras. La salida es un PDF liviano y
nítido, cuyo texto se copia y se busca como el de cualquier documento digital.

<img src=".github/assets/gallery/gallery-transcribed.jpg" alt="Foto de celular de una factura junto al PDF limpio que escribió LegereOCR con el texto en su lugar" width="100%">

## Word

`legere word` sobre la foto de celular de la factura. La página se rehace como documento editable: el texto, la tabla
como tabla de Word de verdad, y las negritas y los colores del original donde los tiene (el nombre de la empresa, los
totales).

<img src=".github/assets/gallery/gallery-docx.jpg" alt="Foto de celular de una factura junto al documento de Word que LegereOCR rehízo a partir de ella" width="100%">

## Excel

`legere excel` pone cada tabla en su propia hoja, aquí leída de la foto torcida con sus seis filas y su pie de totales. Los montos se guardan como números con formato de moneda: `E5` vale
`1860000` y las fórmulas funcionan sobre él. La hoja `Índice` lista las tablas, `Texto` guarda el resto del texto y
`Campos` los pares etiqueta → valor, con las fechas guardadas como fechas.

<img src=".github/assets/gallery/gallery-xlsx.jpg" alt="La tabla de la factura en la foto junto a la hoja de Excel que escribió LegereOCR, con celdas numéricas" width="100%">

## Markdown

`legere markdown` es la salida pensada para un LLM: el nombre de la empresa como título, cada par etiqueta → valor en
negrita y en su propio renglón, la tabla como tabla Markdown con sus filas de totales y las observaciones como
párrafos. El mismo texto, en el orden en que lo leería una persona y sin el ruido de las coordenadas.

<img src=".github/assets/gallery/gallery-markdown.jpg" alt="Foto de celular de una factura junto al Markdown que escribió LegereOCR: título, campos en negrita y tabla" width="100%">

## Traducción

`legere traducir` traduce el documento en tu propia máquina y escribe un PDF nuevo con cada renglón traducido donde
estaba el original. Usa modelos Opus-MT (español ↔ inglés) sobre ONNX Runtime, sin conexión a internet. Los números,
las fechas y los códigos se protegen antes de traducir y se restauran después: `ACME-2026-0457`, `15/03/2026` y
`$ 78.450.000` salen intactos. Es un extra opcional (`pip install "legereocr[traducir]"`).

<img src=".github/assets/gallery/gallery-translate.jpg" alt="El acta de inicio en español junto a su traducción al inglés con la misma disposición" width="100%">

## SVG

`legere svg --modo calco_buscable` calca el escaneo en formas vectoriales y le pone debajo el texto que leyó el OCR,
así que el SVG se puede buscar y seleccionar. El zoom muestra una palabra a la misma escala: en el escaneo los bordes
son píxeles borrosos; en el SVG son curvas que siguen nítidas a cualquier tamaño.

<img src=".github/assets/gallery/gallery-svg.jpg" alt="Una palabra del escaneo ampliada, con píxeles borrosos, junto a la misma palabra calcada en curvas vectoriales en el SVG" width="100%">

## Comparar dos versiones

`legere comparar` lee dos versiones de un documento, aquí una foto de celular de la versión 1 y un escaneo plano de la
versión 2. Informa lo que cambió en el contenido, no en los píxeles, y ubica cada cambio en las dos páginas. Encuentra
los **6 cambios reales y nada más**: la luz distinta, la inclinación y las variaciones propias del OCR (`N.º` frente a
`N.°`) no se reportan como cambios.

<img src=".github/assets/gallery/gallery-compare.jpg" alt="Versión 1 y versión 2 de la factura con los seis valores que cambiaron enmarcados en ambas páginas" width="100%">

## Ubicar un valor

`legere ubicar` encuentra dónde aparece en la página un valor que extrajiste tú o un LLM, para dejar trazabilidad. El
certificado escribe el monto en letras y lo repite en cifras entre paréntesis. La búsqueda lo encuentra como `exacto` y
devuelve su página, línea, caja y confianza del OCR.

<img src=".github/assets/gallery/gallery-locate-es.jpg" alt="El certificado con el monto 78.450.000 enmarcado, junto al JSON que devuelve ubicar" width="100%">

## Partir un lote

Un escáner suele entregar varios documentos en un solo PDF. `legere cortes` encuentra dónde empieza cada uno. Aquí
`lote.pdf` junta cuatro muestras distintas y el comando marca **los 3 cortes y ninguno más**. Cada corte lleva su
puntaje y las señales que lo sostienen: `pagina_corta` (la página anterior termina antes del pie) y `arranque` (la
página abre como un documento nuevo, con un título grande arriba).

<img src=".github/assets/gallery/gallery-split.jpg" alt="Cuatro páginas de un PDF por lotes con los tres cortes que encontró el comando, cada uno con su puntaje y sus señales" width="100%">

## Anonimizar

`legere anonimizar` tapa los datos personales con recuadros negros quemados en la imagen y los retira de la capa de
texto, para que no se puedan leer ni copiar. `--detector todos` enciende los detectores incluidos (correos, teléfonos,
números de identificación, IBAN y tarjetas), que aquí atrapan los dos NIT y el número de contrato, y `--valor` añade un
nombre que le das tú. Después la salida se revisa a sí misma de **11 maneras**, desde la capa de texto y los metadatos
hasta un OCR nuevo sobre el resultado, e informa que no quedan residuos.

<img src=".github/assets/gallery/gallery-anonymize.jpg" alt="La foto de la factura junto al PDF anonimizado con los NIT, el nombre del cliente y el número de contrato tapados, y las 11 verificaciones superadas" width="100%">

## Más salidas

| Salida | Comando | Ejemplo |
|---|---|---|
| Página limpia a partir de una foto | `legere mejorar` | [README: Míralo en acción](README.es.md#míralo-en-acción) |
| Tablas como registros, comprobadas con aritmética | `legere tablas` | [README: Míralo en acción](README.es.md#míralo-en-acción) |
| Campos etiqueta → valor en JSON | `legere estructura` | [README: Míralo en acción](README.es.md#míralo-en-acción) |
| hOCR y ALTO XML para archivos y bibliotecas digitales | `legere hocr`, `legere alto` | formatos de texto, sin imagen |

## Reproducir

```powershell
.venv\Scripts\legere.exe texto ejemplos\acta_inicio_escaneada_degradada.pdf
.venv\Scripts\legere.exe pdf ejemplos\acta_inicio_escaneada_degradada.pdf -o acta.pdf
.venv\Scripts\legere.exe pdf ejemplos\acta_inicio_escaneada_degradada.pdf --presentable --mrc --pdfa -o acta_pdfa.pdf
.venv\Scripts\legere.exe pdf ejemplos\factura_foto.jpg --transcrito -o factura.pdf
.venv\Scripts\legere.exe word ejemplos\factura_foto.jpg -o factura.docx
.venv\Scripts\legere.exe excel ejemplos\factura_foto.jpg -o factura.xlsx
.venv\Scripts\legere.exe markdown ejemplos\factura_foto.jpg --tablas
.venv\Scripts\legere.exe traducir ejemplos\acta_inicio_escaneada.pdf --a en -o acta_en.pdf
.venv\Scripts\legere.exe svg ejemplos\acta_inicio_escaneada.pdf --modo calco_buscable -o acta.svg
.venv\Scripts\legere.exe comparar ejemplos\factura_foto.jpg ejemplos\factura_v2_escaneada.jpg --html cambios.html
.venv\Scripts\legere.exe ubicar ejemplos\certificado_presupuestal_escaneado.pdf --valor 78.450.000 --json -
.venv\Scripts\legere.exe cortes lote.pdf --json cortes.json
.venv\Scripts\legere.exe anonimizar ejemplos\factura_foto.jpg --detector todos --valor "Comercializadora Muestra Ltda." -o anon.pdf
```

`lote.pdf` son las tres muestras PDF más `factura_v2_escaneada.jpg` unidas en un solo archivo, en ese orden.

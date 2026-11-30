# Las salidas contra sus estándares, con validadores reales (26-oct-2026)

Cubre: PDF/A-2B, PDF buscable/transcrito, ALTO v4, hOCR, Word, Excel. No medido: Word/Excel con LibreOffice
(no estaba instalado).

## Banco: 98 entradas
69 imágenes públicas del banco de salidas (sintético limpio y degradado, XFUND es/pt/fr/it/de, CORD, fotos SmartDoc y UVDoc,
OmniDocBench con páginas a color), 6 CJK (XFUND zh/ja), 6 PDF nativos, 1 PDF nativo girado (`/Rotate 90`), 1 PDF nativo
multipágina, 1 PDF escaneado multipágina (3 páginas), 3 imágenes giradas (90/180/270), 2 páginas vacías (PNG y PDF) y 10
páginas del corpus real (solo lectura; aquí solo conteos). Por entrada: `fiel`, `pdfa` (presentable + PDF/A-2B), `pdfa_mrc`
(presentable + MRC-lite + PDF/A-2B), `transcrito`, `hocr`, `alto`, `word`, `excel`. Reproducir: `estandares.py` y
`validar_estandares.py` (esta carpeta).

## Validadores (versiones)
veraPDF 1.30.3 (flavour 2b) con Temurin JRE 21.0.12.1; pikepdf 10.17.0 (`check_pdf_syntax`, la comprobación de `qpdf --check`);
ALTO v4.4 XSD de la Biblioteca del Congreso (`alto-4-4.xsd` + `xlink.xsd` oficial de la LoC) con lxml 6.1.3; hocr-tools 1.1.1
(`hocr-check`); python-docx 1.2.0; openpyxl 3.1.5.

Instalación (sin tocar `Program Files`): bajar el JRE portable de adoptium.net y el instalador de veraPDF de verapdf.org a una
carpeta local de datos, extraer el JRE comprobando que ningún nombre salga de la carpeta, y correr el instalador de
veraPDF en modo automático (`java -jar verapdf-izpack-installer-*.jar auto.xml`, con la ruta de destino bajo `tools`); el CLI se
invoca con `java -cp <tools>/verapdf/bin/* org.verapdf.apps.GreenfieldCliWrapper --flavour 2b`. En un venv aparte:
`pip install pikepdf lxml python-docx openpyxl hocr-tools`. Variables del validador: `VERAPDF_JAVA`, `VERAPDF_CP`, `ALTO_XSD_DIR`,
`HOCR_CHECK`. `hocr-check` necesita `python -X utf8` (con cp1252 se cae al leer un hOCR en UTF-8).

## Resultados
| Estándar | Antes del arreglo | Después |
|---|---|---|
| PDF/A-2B `--presentable --pdfa` | 94/97 conformes | **98/98** |
| PDF/A-2B `--presentable --mrc --pdfa` | 94/97 | **98/98** |
| PDF buscable (fiel), solo informar, veraPDF 2b | 0/97 (no marca PDF/A: 6.6.4, 6.2.4.3; esperado) | igual |
| PDF transcrito, solo informar, veraPDF 2b | 0/97 (sin marca PDF/A, DeviceRGB, fuente base-14 sin incrustar: 6.2.11.4.1) | igual |
| `qpdf --check` (pikepdf), los 4 modos | 0 avisos | 0 avisos (98/98 en cada modo) |
| ALTO v4.4 XSD | 0 errores | 0 errores (98/98) |
| hOCR, `hocr-check -o` (estructura) | 0 fallos | 0 fallos (98/98) |
| hOCR, comprobaciones propias (XML bien formado, escape, bbox dentro de la página, propiedades) | 0 fallos | 0 fallos (98/98) |
| Word (zip, partes XML, python-docx) y Excel (zip, partes XML, openpyxl) | 98/98 | 98/98 |

Hallazgo sobre las hipótesis: ninguna de H1 a H6 falló. La capa invisible, XMP, OutputIntent, fuentes propias, MRC y nombres con
unicode salieron conformes. Las 3 no conformidades eran de páginas NATIVAS de PDF ajenos (corpus real), que `presentable` copia tal
cual: fuentes TrueType Arial/Times New Roman sin incrustar (6.2.11.4.1: 3, 3 y 5 fuentes) e imágenes con `/Interpolate true` (6.2.8:
2 y 2 imágenes).

## Arreglo
`legereocr/salidas/pdfa_fuentes.py` (llamado desde `_aplicar_pdfa`): pone `/Interpolate false` en las imágenes e incrusta las fuentes
TrueType simples sin incrustar de Arial, Times New Roman y Courier New desde un archivo del sistema (Windows o Liberation; recortada a
WinAnsi con fontTools si está). Sin archivo, la fuente queda y se avisa en el log. Variable nueva `LEGERE_FUENTES_PDFA` (carpetas
extra). Límite que queda: una fuente ajena de otra familia, o un equipo sin esos archivos, deja la conformidad de esa página en manos
del original; tampoco se toca un `/I true` de imagen en línea (ninguna en el banco).
Pruebas nuevas: `tests/test_pdfa_fuentes.py` (17; la de veraPDF va `slow` y se salta sin `VERAPDF_JAVA`/`VERAPDF_CP`; falla sin el
arreglo y pasa con él).

## Compuerta
- Texto idéntico (`pdftotext -layout`) y píxeles idénticos (pdfium, diferencia 0) antes/después en los 4 PDF de las 97 entradas
  comparables.
- ALTO y hOCR idénticos bit a bit; Word y Excel idénticos parte a parte (sin `docProps`, que lleva fechas). Los PDF no son idénticos
  byte a byte por fechas e ID del trailer, pero sí en texto y píxeles.
- 10 PDF/A vistos renderizados (3 reales arreglados, foto SmartDoc con fondo rojo, página a color de OmniDocBench, formulario en
  español, japonés, página girada, degradada, escaneo multipágina): legibles, sin tintes, sin texto perdido ni desalineado.
- Suite rápida: 4454 passed, 24 skipped, 116 deselected.

## hOCR: la heurística de solapes (no es un defecto de formato)
`hocr-check` sin `-o` marca 38 de 98 hOCR por `mostly_nonoverlapping` (cajas de línea, párrafo o área que se solapan más del 20 % de
la mayor). Uno es falso positivo de la herramienta: busca con `//` y en un documento de varias páginas compara cajas de páginas
distintas (`multi_nativo`: 0 solapes por página). Los otros 37 tienen solapes reales de la geometría detectada (236 pares de línea, 51
de párrafo y 51 de área en todo el banco): fotos con perspectiva, logos y texto curvo, celdas contiguas. No se tocó: recortar cajas
falsearía la geometría. La compuerta «0 de hocr-check» se cumple en las comprobaciones de la especificación (`-o`); la heurística queda
como aviso medido. Nota: el atributo `image` del `ocr_page` lleva la ruta de entrada tal cual.

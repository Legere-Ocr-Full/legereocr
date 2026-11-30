# Banco de techo de las salidas

Mide qué tan lejos está cada SALIDA de Legere de su ideal (no solo de la competencia). Separa dos errores:

- **Legere**: el Documento de Legere (OCR real) pasado a los escritores.
- **Legere con verdad**: un Documento construido desde la VERDAD (texto y cajas de la verdad) pasado a los MISMOS
  escritores. Su distancia al ideal es el error PROPIO del escritor (OCR perfecto); Legere menos Legere con verdad es lo
  que pone el OCR. Se hace sustituyendo, en la ingesta, las líneas del OCR por las de la verdad (`generar.py`,
  `instalar_verdad`), así que nada del escritor cambia.

La carpeta se llama `banco_salidas` y no `salidas` porque `benchmark/salidas/` está en `.gitignore` (evidencia con datos reales).

## Páginas (74; solo públicas o sintéticas)

| Banco | n | Verdad que trae |
|---|---|---|
| `sint_*` (12 documentos × limpio/degradado) | 24 | palabras con caja exacta (PDF fuente), tablas, imágenes. Los dos entran a las dos filas: el degradado usa las cajas de su gemelo limpio (misma página del PDF, mismas dimensiones; solo añade ruido, desenfoque, giro ≤0.7° y JPEG) |
| `xfund_*` (XFUND val, 5 idiomas) | 10 | caja de palabra y de segmento |
| `cord_*` (CORD v2 test) | 5 | caja de palabra, filas |
| `foto_*` (SmartDoc-QA, UVDoc) | 5 | texto (SmartDoc); UVDoc sin verdad de texto (solo métricas sin verdad) |
| `omni_*` (OmniDocBench, `muestra.json`) | 30 | bloques con caja, texto y tablas; sin cajas de palabra |

Partición ajuste/prueba por hash del nombre (la misma regla de `benchmark/markdown`; el sintético por documento).

## Salidas y métricas (ideal entre paréntesis)

Render común: PDF con pdfium; Word y Excel por LibreOffice en WSL (por lotes); Markdown con markdown-it-py a HTML con CSS
neutro y Chrome headless; SVG con Chrome (las palabras salen del DOM con `getExtentOfChar`). Marco de trabajo: lado largo
de la página original reducido a 1800 px; los errores en pt se normalizan a 792 pt de alto de página.

| Salida | Métricas |
|---|---|
| `pdf_fiel` | `iou_palabras` (1), `pos_med_pt` (0), `cer_orden` (0), `f1_palabras` (1), `duplicados_pct` (0) |
| `pdf_presentable` | `ssim` (1) contra el original, `kb_pagina`, más las de texto del fiel |
| `pdf_transcrito`, `word`, `svg_mixto` | `pos_med_pt`/`pos_p90_pt` (0), `pct_media_altura` (100), `perdidas` e `inventadas` (0), `solapes_x100` (0), `var_tam_renglon` (0), `paginas_de_mas` (0), `renglones_distintos_pct` (0), `tinta_iou` (techo = la fila con verdad) |
| `excel` | `celdas_f1` (1) y `num_tipadas_pct` (100), con `benchmark/word_excel/medir.py`, en las páginas con tablas de verdad |
| `markdown` | evaluador oficial de OmniDocBench (`texto_ed`, `orden_ed`, `teds`) en las 30 páginas `omni_*`; `roturas` del HTML (tablas o listas del fuente que no salen como `<table>`/`<ul>`, 0) |
| `hocr`, `alto` | `valido` (hOCR: XML bien formado + `ocr_page`/`ocr_line`/`ocrx_word` con bbox dentro de la página; ALTO: XSD v4.4 de la LoC), `iou_lineas`, `iou_palabras` |
| `layout` | `ed_orden`: edición de la secuencia de palabras contra la verdad en orden (páginas de orden fiable) |

Definiciones: `perdidas` = fracción de la verdad que falta; `inventadas` = fracción de lo emitido que sobra (bolsa de
palabras). `pct_media_altura` = % de las palabras de la verdad cuyo centro cae a menos de media altura de la suya (las
perdidas cuentan como fallas). `renglones_distintos_pct` = renglones visuales de la verdad cuyo conjunto de palabras no es
exactamente un renglón de la salida. Los renglones visuales de la verdad se agrupan con `banco.agrupar_lineas` (misma fila y
hueco < 2 alturas): es una aproximación; en XFUND/CORD el renglón del banco puede diferir del humano.

## Uso

Variables de entorno (sin valor por defecto): `LEGERE_DESCARGAS` (descargas públicas: `xfund`,
`xfund_x`, `cord_v2`, `smartdoc_qa`, `uvdoc_benchmark`), `LEGERE_REPO_PRINCIPAL` (repo con los datos gitignorados),
`LEGERE_BANCO_IMAGENES`, `LEGERE_MODELOS`, `LEGERE_CHROME`, `LEGERE_WSL`, `LEGERE_EXT_ENTORNOS` (evaluador de OmniDocBench),
`LEGERE_ALTO_XSD` (`alto-4-4.xsd` de https://www.loc.gov/standards/alto/v4/alto-4-4.xsd).

```
python -I -X utf8 benchmark/banco_salidas/banco.py --salida B                       # verdad normalizada + manifiesto
python -I -X utf8 benchmark/con_tope.py --gb 8 -- python -I -X utf8 benchmark/banco_salidas/generar.py \
       --banco B --salida G [--rama NOMBRE | --repo RUTA] [--solo id,id] [--particion ajuste|prueba] [--reutilizar]
python -I -X utf8 benchmark/banco_salidas/medir.py --banco B --gen G [--comp C] --trabajo T --resultados R.json
python -I -X utf8 benchmark/banco_salidas/paneles.py --banco B --gen G [--comp C] --trabajo T --resultados R.json --salida V
python -I -X utf8 benchmark/banco_salidas/informe.py --resultados R.json --salida RESULTADOS.md --paneles V/indice_paneles.json
```

`generar.py` escribe `G/<fila>/<pagina>/<tipo>.<ext>`: `pdf_fiel.pdf pdf_presentable.pdf pdf_transcrito.pdf word.docx
svg_mixto.svg excel.xlsx markdown.md hocr.html alto.xml layout.txt`. La competencia entra con el mismo formato en
`C/<motor>/<pagina>/<tipo>.<ext>` (los ids de página son los de `B/manifiesto.json`) y `medir.py` la lee como filas más.
Re-medir tras una integración: `generar.py --rama <rama>` (o `--repo`) con otra `--salida`, y `medir.py` sobre ella.
Las salidas, los renders y los paneles llevan texto de las páginas: viven FUERA del repo.

## Competencia (`--comp`)

Cada motor es una carpeta `<motor>/<pagina>/`; `medir.py` lee los nombres propios de cada uno (`pdf_buscable.pdf` cuenta como
`pdf_fiel`, `hocr.hocr` como `hocr`; Docling entra en `markdown` y `html`; PP-StructureV3 en `markdown`, `word` y `excel`). Cada
motor se mide solo en las salidas que produce. Las páginas que un motor procesó reducidas (`entrada_reducida_lado_largo_px` de
su `meta.json`) se listan en el informe; sus cajas se normalizan a la página original al medir. `informe.py` añade, por salida,
Legere − competidor con IC95 pareado (bootstrap de páginas) y la lista «dónde Legere pierde». La fila con verdad no existe en
OmniDocBench (solo cajas de bloque) ni en las fotos (sin cajas): sus paneles lo dicen en vez de quedar en blanco.
El XSD de ALTO importa el `xlink.xsd` de la LoC por red (responde 429): `validar_alto` lo resuelve con un esquema local.
Tesseract emite ALTO v3, por eso no valida contra el XSD v4.4.

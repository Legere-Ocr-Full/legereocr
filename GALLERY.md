# LegereOCR gallery

One example per output, each on the sample that shows it best. Every image is real output of the `legere` command
shown in its header, run on the synthetic samples in [`ejemplos/`](ejemplos/). The names, ID numbers and amounts in
those samples are fictitious, and the scripts in that folder rebuild them. Nothing was retouched. The images were only
cropped and scaled, and the colored boxes were drawn from the coordinates in the JSON output. These are samples, not
benchmarks: the measured numbers are in [Key numbers](README.md#key-numbers).

[Text](#plain-text) · [Searchable PDF](#searchable-pdf) · [Presentable PDF](#presentable-pdf-mrc--pdfa) ·
[Transcribed PDF](#transcribed-pdf) · [Word](#word) · [Excel](#excel) · [Markdown](#markdown) ·
[Translation](#translation) · [SVG](#svg) · [Compare](#compare-two-versions) · [Locate](#locate-a-value) ·
[Split](#split-a-batch) · [Anonymize](#anonymize) · [More outputs](#more-outputs)

Versión en español: [GALERIA.md](GALERIA.md)

## Plain text

`legere text` on a degraded scan (tilted page, noise, low contrast). Compared with the text the generator drew, the
output has **0 wrong characters out of 660**. Labels and values come out in reading order.

<img src=".github/assets/gallery/gallery-text.jpg" alt="A degraded scan of a contract start record next to the plain text LegereOCR read from it" width="100%">

## Searchable PDF

`legere pdf` keeps the scan exactly as it was and adds an invisible text layer under it. Any PDF viewer can then search,
select and copy the text. The image shows the viewer's search for `78.450.000` landing on the amount. The file grows
from 876 KB to 880 KB.

<img src=".github/assets/gallery/gallery-searchable.jpg" alt="The scan before and after; in the searchable PDF a search for 78.450.000 highlights the amount" width="100%">

## Presentable PDF (MRC + PDF/A)

`--presentable` straightens the page and cleans the background. `--mrc` splits it into layers: the ink goes to a sharp
black-and-white layer (CCITT G4) and the paper to a light JPEG. `--pdfa` writes an archival PDF/A-2B. The same
degraded scan drops from **876 KB to 68 KB** and keeps its text layer: the search for `78.450.000` still finds the
amount.

<img src=".github/assets/gallery/gallery-presentable.jpg" alt="The tilted degraded scan next to the straightened, cleaned PDF/A, with the file size going from 876 KB to 68 KB" width="100%">

## Transcribed PDF

`--transcribed` does not keep the image: it rewrites the page as real text in its place, with the size, bold and color
the OCR measured. Here the input is a phone photo, tilted and with shadows. The output is a light, sharp PDF whose
text copies and searches like that of any digital document.

<img src=".github/assets/gallery/gallery-transcribed.jpg" alt="A phone photo of an invoice next to the clean PDF that LegereOCR wrote with the text in place" width="100%">

## Word

`legere docx` on the phone photo of the invoice. The page is rebuilt as an editable document: text, the table as a real
Word table, and the bold and colors of the original where it has them (the company name, the totals).

<img src=".github/assets/gallery/gallery-docx.jpg" alt="A phone photo of an invoice next to the Word document LegereOCR rebuilt from it" width="100%">

## Excel

`legere xlsx` turns each table into its own sheet, here read from the tilted photo with its six rows and its totals. Amounts are stored as numbers with a currency format, so `E5` holds
`1860000` and formulas work on it. The `Índice` sheet lists the tables, `Texto` holds the rest of the text, and `Campos`
holds the label → value pairs, with dates stored as dates.

<img src=".github/assets/gallery/gallery-xlsx.jpg" alt="The invoice table in the photo next to the Excel sheet LegereOCR wrote, with numeric cells" width="100%">

## Markdown

`legere markdown` is the output meant for an LLM: the company name as a heading, each label → value pair in bold on
its own line, the table as a Markdown table with its totals rows, and the notes as paragraphs. The same text in the
same order a person would read it, without the noise of coordinates.

<img src=".github/assets/gallery/gallery-markdown.jpg" alt="A phone photo of an invoice next to the Markdown LegereOCR wrote: heading, bold fields and a pipe table" width="100%">

## Translation

`legere translate` translates the document on your own machine and writes a new PDF with each translated line where
the original line was. It runs Opus-MT models (Spanish ↔ English) on ONNX Runtime, with no internet connection. The
numbers, dates and codes are protected before translating and restored afterwards: `ACME-2026-0457`, `15/03/2026` and
`$ 78.450.000` come out unchanged. It is an opt-in extra (`pip install "legereocr[traducir]"`).

<img src=".github/assets/gallery/gallery-translate.jpg" alt="The Spanish contract start record next to its English translation with the same layout" width="100%">

## SVG

`legere svg --mode calco_buscable` traces the scan into vector shapes and puts the text read by the OCR underneath, so
the SVG can be searched and selected. The zoom shows a word at the same scale: in the scan the edges are blurred
pixels; in the SVG they are curves that stay sharp at any size.

<img src=".github/assets/gallery/gallery-svg.jpg" alt="A zoomed word from the scan, with blurred pixels, next to the same word traced as vector curves in the SVG" width="100%">

## Compare two versions

`legere compare` reads two versions of a document, here a phone photo of version 1 and a flat scan of version 2. It
reports what changed in the content, not in the pixels, and gives the position of each change on both pages. It finds
the **6 real changes and nothing else**. The different lighting, tilt and the OCR's own variations (`N.º` against
`N.°`) are not reported as changes.

<img src=".github/assets/gallery/gallery-compare.jpg" alt="Version 1 and version 2 of the invoice with the six changed values boxed on both pages" width="100%">

## Locate a value

`legere locate` finds where a value extracted by you or by an LLM appears on the page, for traceability. The certificate
writes the amount in words and repeats it in figures between parentheses. The search finds it as `exacto` (exact) and
returns its page, line, box and OCR confidence. `--json-keys en` translates the keys; values such as statuses stay in
Spanish.

<img src=".github/assets/gallery/gallery-locate-en.jpg" alt="The certificate with the amount 78.450.000 boxed, next to the JSON that locate returns" width="100%">

## Split a batch

A scanner often delivers several documents in one PDF. `legere split` finds where each one starts. Here `lote.pdf`
joins four different samples and the command marks **the 3 boundaries and no others**. Each cut carries its score and
the signals behind it: `pagina_corta` (the previous page ends early) and `arranque` (the page opens like a new
document, with a large title at the top).

<img src=".github/assets/gallery/gallery-split.jpg" alt="Four pages of a batch PDF with the three cuts the split command found, each with its score and signals" width="100%">

## Anonymize

`legere anonymize` covers personal data with black boxes burned into the image and removes it from the text layer,
so it cannot be read or copied. `--detector all` turns on the built-in detectors (emails, phone numbers, ID numbers,
IBANs and card numbers), which here catch the two tax IDs and the contract number, and `--value` adds a name you give it. The output then checks itself **11 ways**, from the text layer and the metadata to a new OCR pass over
the result, and reports no traces left.

<img src=".github/assets/gallery/gallery-anonymize.jpg" alt="The invoice photo next to the anonymized PDF with the ID numbers, client name and contract number covered, and the 11 passed checks" width="100%">

## More outputs

| Output | Command | Example |
|---|---|---|
| Clean page from a photo | `legere enhance` | [README: See it in action](README.md#see-it-in-action) |
| Tables as records, checked arithmetically | `legere tables` | [README: See it in action](README.md#see-it-in-action) |
| Label → value fields as JSON | `legere structure` | [README: See it in action](README.md#see-it-in-action) |
| hOCR and ALTO XML for archives and digital libraries | `legere hocr`, `legere alto` | text formats, no image |

## Reproduce

```powershell
.venv\Scripts\legere.exe text ejemplos\acta_inicio_escaneada_degradada.pdf
.venv\Scripts\legere.exe pdf ejemplos\acta_inicio_escaneada_degradada.pdf -o acta.pdf
.venv\Scripts\legere.exe pdf ejemplos\acta_inicio_escaneada_degradada.pdf --presentable --mrc --pdfa -o acta_pdfa.pdf
.venv\Scripts\legere.exe pdf ejemplos\factura_foto.jpg --transcribed -o factura.pdf
.venv\Scripts\legere.exe docx ejemplos\factura_foto.jpg -o factura.docx
.venv\Scripts\legere.exe xlsx ejemplos\factura_foto.jpg -o factura.xlsx
.venv\Scripts\legere.exe markdown ejemplos\factura_foto.jpg --tables
.venv\Scripts\legere.exe translate ejemplos\acta_inicio_escaneada.pdf --target-lang en -o acta_en.pdf
.venv\Scripts\legere.exe svg ejemplos\acta_inicio_escaneada.pdf --mode calco_buscable -o acta.svg
.venv\Scripts\legere.exe compare ejemplos\factura_foto.jpg ejemplos\factura_v2_escaneada.jpg --html cambios.html
.venv\Scripts\legere.exe locate ejemplos\certificado_presupuestal_escaneado.pdf --value 78.450.000 --json - --json-keys en
.venv\Scripts\legere.exe split lote.pdf --json cortes.json
.venv\Scripts\legere.exe anonymize ejemplos\factura_foto.jpg --detector all --value "Comercializadora Muestra Ltda." -o anon.pdf
```

`lote.pdf` is the three PDF samples plus `factura_v2_escaneada.jpg` joined in one file, in that order.

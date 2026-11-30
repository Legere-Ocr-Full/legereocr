# Benchmarks

> **Note.** The `RESULTADOS-*` write-ups are lab notes in Spanish, with internal experiment codes; the current figures
> are in [`docs/COMPARATIVA-PADDLEOCR.md`](../docs/COMPARATIVA-PADDLEOCR.md). In them, *autor* is whoever implemented a change and
> *verificador* whoever re-measured it independently on fresh samples, before it was accepted.
>
> **Nota.** Los informes `RESULTADOS-*` son notas de laboratorio en español, con códigos internos de experimento; las
> cifras vigentes están en [`docs/COMPARATIVA-PADDLEOCR.md`](../docs/COMPARATIVA-PADDLEOCR.md). En ellos, *autor* es quien implementó un cambio y
> *verificador* quien lo volvió a medir por separado, con muestras nuevas, antes de aceptarlo.

Reproducible banks behind the numbers in [`docs/COMPARATIVA-PADDLEOCR.md`](../docs/COMPARATIVA-PADDLEOCR.md) and the
[README](../README.md). Scripts, prompts and per-bank write-ups are in Spanish, like the rest of the code base.

## What is and is not in this folder

- **Included:** the scripts that build synthetic banks, run LegereOCR (and the competitors) and compute the metrics, plus
  the write-ups (`RESULTADOS-*.md`) that the documentation cites.
- **Not included:** third-party datasets (they are downloaded on demand from their official sources and are git-ignored),
  model weights (`modelos/`), generated outputs, and any real-document corpus. Figures that came from a private corpus are
  reported only as aggregates; to reproduce them, point the harness at your own documents (see `fase0` and `validacion`).
- Timings depend on the machine and on background load. Write-ups say when they were measured under load, in which case
  only ratios between interleaved runs are meaningful. For heavy runs use `con_tope.py` (below).

## Index

| Folder | What it measures | How to run | External data |
|---|---|---|---|
| `fase0/` | Quality gate: CER/WER against ground truth, head-to-head against PaddleOCR, calibration, profile ablations. [`LEEME-COMPUERTA.md`](LEEME-COMPUERTA.md) explains how to rebuild it from a clone. | `construir_corpus.py --solo-sinteticas`, then `correr_legere.py` | None for the synthetic part; the native-PDF part needs your own PDFs |
| `validacion/` | Robustness and timing harness over a stratified sample of your own documents (ok/error, time, RAM). | `inventariar.py`, then `correr.py` (set `LEGERE_CORPUS_REAL`) | Your own documents |
| `externos/` | Official evaluators of **OmniDocBench** (text, tables, formulas with CDM) and **olmOCR-bench**. See its `LEEME.md` for versions and licences. | `entornos.py`, `descargar.py`, then `correr.py omnidocbench` or `correr.py olmocr` (needs `LEGERE_EXT_ENTORNOS`) | Hugging Face datasets, downloaded over HTTPS into the git-ignored `externos/datos/` |
| `comparativa/` | Head-to-head against Paddle, RapidOCR, Tesseract and others: quality, cost per page, memory, per-function timings. `vlm_api/` compares against vision-language models through an API (simulated mode needs no network). | `comparar_rivales.py`, `medir_proceso.py`, `medir_funciones.py` | Competitors are installed by you; the public banks come from `publico/` and `externos/` |
| `catalogo/` | Detector and recognizer model catalogue (speed and quality per model). | `comparar_v6tiny.py`, `probar_modelo.py` | Models from `legereocr.motores.descarga` |
| `idiomas/` | Recognition across 113 languages and CJK variants. | `medir.py` | Rendered text from `textos.json` (excerpts of the Universal Declaration of Human Rights, see LICENSES.md) |
| `tablas/`, `tablas_pagina/` | Table structure and cell content: synthetic tables (`generar.py`, `medir.py`, cell-F1) and TEDS on FinTabNet/PubTabNet (`tablas/externos/`). | `python -I benchmark/tablas/generar.py`, `medir.py` | FinTabNet and PubTabNet (OTSL versions on Hugging Face) for `tablas/externos/` |
| `markdown/`, `formulas/`, `graficos/`, `word_excel/`, `banco_salidas/`, `calco/` | Output quality: Markdown and reading order, formulas, charts, Word/Excel export, vector tracing. | each folder's `medir*.py` / `correr*.py` | OmniDocBench, UniMER and similar public banks, downloaded by the scripts |
| `seguridad/` | Hostile input: `generar_entrada.py` writes decompression bombs, truncated PDFs, giant embedded images and similar files (no data needed); fuzzers; a comparison battery run against a third-party engine. | `python -I benchmark/seguridad/generar_entrada.py` | None |
| `rendimiento/`, `velocidad/` | Speed: ONNX Runtime versus OpenVINO, stage costs, memory, arena and thread settings. | `ab_e2e.py`, `etapas.py` and the scripts cited in each write-up | None |
| `orientacion/`, `resolucion/`, `fotos/`, `restauracion/`, `sellos/`, `casillas/`, `union/`, `recibos/`, `relaciones/`, `selector/`, `nativo/`, `traduccion/`, `tarea/`, and the small ones | Focused studies: page orientation, DPI and super-resolution, photographed documents, restoration, stamps, checkboxes, tables spanning pages, receipts, field relations, engine selection, native-PDF reading order, local translation, task-level extraction. | see the write-up of each study | Mostly synthetic generators |
| `con_tope.py` | Wrapper that runs any command under a hard memory cap (Windows job object). | `python -I benchmark/con_tope.py --gb 8 -- <command>` | None |

## Where the results are

- Summary figures and the comparison tables: [`docs/COMPARATIVA-PADDLEOCR.md`](../docs/COMPARATIVA-PADDLEOCR.md).
- Per-study write-ups: `benchmark/<folder>/RESULTADOS-*.md` (method, numbers, limits). Raw measurement files, when kept,
  are in `resultados/` inside the same folder.
- Phase-0 report with the full head-to-head history: [`RESULTADOS-FASE0.md`](RESULTADOS-FASE0.md); vision-language
  model comparison: [`RESULTADOS-VLM.md`](RESULTADOS-VLM.md).

## Running tests that use these banks

Some unit tests load the generators and metric code from this folder (`seguridad`, `graficos`, `word_excel`, `tablas/externos`,
`sellos`, `casillas`, `union`, `nativo`, `banco_salidas`, `fase0`). They need no datasets:

```
python -m pytest -q -m "not slow"
```

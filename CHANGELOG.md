# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.3.1] - 2026-12-02

### Added

- `legere info` and the INFO log now say why the `auto` profile was chosen (RAM and cores detected).
- `.webp`, `.heic` and `.heif` images are accepted by extension (HEIC still needs the `heic` extra; without it the error says so).
- Python 3.13 and 3.14 classifiers.

### Changed

- The `auto` profile RAM threshold for `balanced` drops from 6 GB to 5 GB: machines reporting about 5.7 GB no longer fall back to `light`.
- Clearer errors from the CLI and the Python API: usage mistakes give a short message in Spanish instead of a traceback, odd inputs (non-finite boxes, folders as output, `analizar` on a folder, `hotwords` as a string) are handled or explained, and `legere-mcp` without allowed roots shows an example of `--raiz` and `LEGERE_MCP_RAICES`.
- Output paths are validated before the OCR runs, so a bad destination fails early instead of after the work.
- Requesting the LM or `beam` without `pyctcdecode` now gives a clear notice with the Python in use and what to do; the missing SLANeXt notice is INFO instead of a warning.
- Excel output without `openpyxl` explains how to install the extra.
- Compatibility with OpenCV 5.
- Importing `legereocr` no longer adds a process-wide warning filter for Pillow; the filter applies only while Legere opens images.

### Fixed

- The `codigos` and `beam` extras install on every supported Python (`zxing-cpp<3.2` on Python 3.10; `beam` is skipped on Python 3.13+, where `pyctcdecode` pins an old NumPy).

### Documentation

- README (English and Spanish): the quick start runs as written (it downloads a real sample from the public repository
  instead of using files that do not exist), documents the chart reader's real attribute names (`tipo`, `valores`,
  `tabla()`; there is no `chart.kind`), states which commands need the `excel` / `word` extras, adds a Windows note
  about short venv paths (`WinError 206` from the `onnx` dependency) and about where the models are looked up
  (`.\modelos` or `LEGERE_MODELOS`), and adds a short head-to-head table against PaddleOCR at the top.
- Hidden `mcp-name` line in the README so the MCP Registry can verify ownership of the PyPI package.

## [0.3.0] - 2026-11-28

First public release.

### Added

- **OCR** on PP-OCRv5/v6 models running on ONNX Runtime, with no PaddlePaddle dependency. Optional OpenVINO engine
  (`rapido` extra), optional GPU (`gpu` extra) and optional [Tesela](https://github.com/tesela-engine/tesela) engine
  (`LEGERE_MOTOR=pagina`, built from source; Legere works the same without it). Hardware-aware profiles (`light`, `balanced`, `accurate`) chosen
  automatically (`Legere()`), with `LEGERE_*` environment overrides.
- **Languages:** `lang=` accepts 113 codes; the measured ones are reported in `benchmark/RESULTADOS-IDIOMAS.md`.
- **PDF ingestion** that uses the native text layer and its geometry when there is one, and renders otherwise; limits
  for hostile input (`LEGERE_MAX_PIXELS`, `LEGERE_MAX_PAGINAS`, `LEGERE_MAX_BYTES`); HEIC photos with the `heic` extra.
- **Image enhancement:** diagnosis and recipes for dark, skewed or dirty scans; a clean image is returned untouched.
- **Structured outputs:** spatial layout text for LLMs, semantic Markdown, JSON with blocks and fields, tables as
  records (Markdown, CSV, JSON), Excel (`excel` extra), editable Word with native tables (`word` extra), hOCR 1.2,
  ALTO v4, SVG with traced letters.
- **Searchable PDF** in three modes: faithful (original scan plus an invisible text layer), presentable (corrected image,
  optional MRC-lite and PDF/A-2B) and transcribed (rebuilt from the recognised text).
- **Tables** from layout detection, SLANet structure, ruling lines and arithmetic consensus.
- **Charts:** bar and pie charts to a table, with a confidence per value (`graficos`).
- **Barcodes and QR codes** (`codigos` extra).
- **Local translation** with Opus-MT on ONNX Runtime (`traducir` extra).
- **Beam search and hotwords** decoding with optional language models (`beam` extra).
- **Domain packages:** pluggable vocabularies and validators; the first one is `es-legal`. The core behaves the same
  with or without a domain installed.
- **Command line** (`legere`), **HTTP service** with a queue (`legere-servicio`, `servicio` extra) and **MCP server**
  (`legere-mcp`).
- **PaddleOCR compatibility layer** (`legereocr.compat.paddle`).
- **Bilingual public API:** every name of the main API has an English twin (`docs/API-EN.md`; the exceptions are listed there).
- **Security:** limits on input size, pixels and pages; escaping in hOCR, ALTO, CSV and Markdown; sha256 verification of
  downloaded models over HTTPS; minimum dependency versions that fix known CVEs. See `SEGURIDAD.md`.

[0.3.0]: https://github.com/legere-ocr-full/legereocr/releases/tag/v0.3.0

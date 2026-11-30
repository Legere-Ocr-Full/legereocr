# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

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

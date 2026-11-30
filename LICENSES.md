# Licenses and third-party attributions

LegereOCR's code is **Apache-2.0** (`LICENSE`), (c) 2026 Cristian Camilo Robledo Cuellar. The notices that must travel
with every copy are in `NOTICE`; the full texts of the third-party licenses that require one are in `licencias/`. This
file details what LegereOCR uses from third parties and under which license.

## 1. Third-party code and resources in the repository

| File | Origin | License |
|---|---|---|
| `legereocr/tablas/conciliacion.py` | Ported and adapted from PaddleX (`pipeline_v2.py`, `table_recognition_post_processing_v2.py`) | Apache-2.0, (c) 2024 PaddlePaddle Authors |
| `legereocr/motores/deteccion.py`, `legereocr/motores/reconocimiento.py` | DB post-processing (box score, vertex order, unclip distance, contour flow) and perspective crop adapted from PaddleOCR / PaddleX (`DBPostProcess`, `get_rotate_crop_image`); rewritten without pyclipper, with extra filters and a rescue step | Apache-2.0, (c) PaddlePaddle Authors |
| `legereocr/tablas/tableformer.py`, `scripts/exportar_tableformer_onnx.py` | Inference logic of `docling-ibm-models` ported to numpy (see section 3) | MIT, (c) 2024 International Business Machines (`licencias/MIT-docling-ibm-models.txt`) |
| `legereocr/formulas/formulanet.py` | Byte-to-unicode table of the GPT-2 byte-level BPE (PaddleX uses it the same way) | MIT, (c) OpenAI (`licencias/MIT-GPT2.txt`) |
| `legereocr/recursos/pdf.ttf` | GlyphLessFont from Tesseract OCR | Apache-2.0 (`legereocr/recursos/LEEME.txt`) |
| `legereocr/recursos/sRGB.icc` | sRGB2014 profile of the International Color Consortium, unmodified | ICC terms: copying, distribution and use without restriction if not altered (`legereocr/recursos/LEEME-sRGB.txt`) |
| `legereocr/salidas/_afm_times.py` | Glyph widths of the Adobe Core 14 AFM metrics (Times), taken from matplotlib | Adobe terms for the Core 14 AFM files: use, copy and distribution allowed keeping the copyright notice and noting modifications (`licencias/Adobe-AFM.txt`) |
| `legereocr/recursos/casillas_mlp*.npz` | Own work: trained on synthetic data (`benchmark/casillas/entrenar*.py`) | Apache-2.0 |
| `benchmark/restauracion/docres_torch.py` | Rewrites the "prompt" functions of `inference.py` from DocRes (experiments only; the product does not use it) | MIT, (c) 2024 Jiaxin Zhang (`licencias/MIT-DocRes.txt`) |
| `benchmark/idiomas/textos.json` | Excerpts of the Universal Declaration of Human Rights in 88 languages, from `unicode-org/udhr` (test text for the language benchmark) | The `unicode-org/udhr` collection (UDHR in Unicode project) declares no license of its own; its texts are the translations gathered by the translation project of the UN Office of the High Commissioner for Human Rights (OHCHR). Only short excerpts are used, as test input; each is cut at a paragraph and not otherwise modified |

The image preprocessing and post-processing steps follow the documented behavior of PaddleOCR / PaddleX and RapidOCR
(Apache-2.0), so that the same models give the same results.

## 2. Models downloaded at run time

LegereOCR ships no weights in the package. `legereocr.motores.descarga` (and the modules of each extra) download them
over HTTPS from their source, pinned by commit or version and verified by sha256. Each model keeps its authors' license.

| Models | Source | License |
|---|---|---|
| PP-OCRv5 / PP-OCRv6 (detection, recognition, orientation) | `huggingface.co/PaddlePaddle`; mirrors `RapidAI/RapidOCR` (ModelScope, v3.8.0), `monkt/paddleocr-onnx` (Hugging Face), `GreatV/oar-ocr` (GitHub, v0.3.0) | Apache-2.0 (PaddleOCR) |
| PP-DocLayout (S, plus-L, V3), UVDoc, SLANeXt, RT-DETR-L for cells, PP-LCNet for tables | `huggingface.co/PaddlePaddle` | Apache-2.0 |
| SLANet-plus | `RapidAI/RapidTable` (ModelScope, v2.0.0) | Apache-2.0 |
| PP-FormulaNet_plus (S, M, L) | `huggingface.co/PaddlePaddle` | Apache-2.0 |
| pix2text-mfr-1.5 (formulas) | `huggingface.co/breezedeus` | MIT |
| PP-Chart2Table (charts, extra) | `huggingface.co/PaddlePaddle/PP-Chart2Table_safetensors` | Apache-2.0 |
| Opus-MT tc-big es<->en (translation, extra) | `huggingface.co/Helsinki-NLP` | CC-BY-4.0 (attribution in `legereocr/recursos/AVISOS-TRADUCCION.txt`) |
| TableFormer (tables, opt-in) | `huggingface.co/docling-project/docling-models` | CDLA-Permissive-2.0 (see section 3) |

The ONNX files that LegereOCR generates from these weights (conversion, quantization, graph fusion) are derivative works
and keep the license and attribution of the original.

## 3. TableFormer (table structure, opt-in)

* **Weights**: IBM Research, published in `docling-project/docling-models` (Hugging Face), commit
  `2199320848bb9a8a519d22e4b528185a4f9a6f64`, files `model_artifacts/tableformer/fast/tableformer_fast.safetensors` and
  `tm_config.json`. License **CDLA-Permissive-2.0** (<https://cdla.dev/permissive-2-0/>). LegereOCR does not redistribute
  the original weights: it downloads them from the official source with a pinned sha256
  (`python -m legereocr.motores.descarga tableformer`) and `scripts/exportar_tableformer_onnx.py` converts them to ONNX
  (a derivative work of the weights: the ONNX keeps the CDLA-Permissive-2.0 license and this attribution).
* **Reference code**: `docling-ibm-models` (IBM, **MIT**, <https://github.com/docling-project/docling-ibm-models>).
  `legereocr/tablas/tableformer.py` ports to numpy the inference logic of `tablemodel04_rs.py`, `tf_predictor.py` and
  `otsl.py` (structure correction, span box merging, box and cell synchrony); `scripts/exportar_tableformer_onnx.py`
  rewrites the decoder step on top of the modules of that package. Copyright (c) 2024 International Business Machines;
  full license text in `licencias/MIT-docling-ibm-models.txt`.
* **Paper**: Nassar, Livathinos, Lysak, Staar. *TableFormer: Table Structure Understanding with Transformers.* CVPR 2022.

## 4. Fonts (Word, transcribed and presentable PDF outputs)

They are not in the package. They are downloaded on demand according to `legereocr/recursos/fuentes_manifiesto.json`,
which pins, for each file, its family, source URL, sha256 and license. Today that is 645 files: OFL-1.1 (582: Google
Fonts, Liberation and Microsoft), GUST Font License (33, TeX Gyre), free derivatives of Bitstream Vera (21, DejaVu),
Ubuntu Font License 1.0 (8) and Apache-2.0 (1). When fonts are embedded in a PDF, each font's `fsType` field is respected
(`legereocr/salidas/pdfa_fuentes.py`).

## 5. Dependencies

All required dependencies are permissive: onnxruntime (MIT), onnx (Apache-2.0), numpy (BSD-3-Clause),
opencv-python-headless (Apache-2.0), pypdfium2 (Apache-2.0 / BSD-3-Clause), pikepdf (MPL-2.0, per-file copyleft: used
unmodified), pillow (MIT-CMU), py-cpuinfo (MIT), rapidfuzz (MIT). Extras: pyctcdecode and sentencepiece (Apache-2.0),
openpyxl and python-docx (MIT), zxing-cpp and openvino (Apache-2.0), starlette and uvicorn (BSD-3-Clause). Two notices
about extras that the user installs on their own and LegereOCR does not redistribute: `kenlm` (for the beam language
model) is LGPL-2.1, and the binary wheels of `pillow-heif` (`heic` extra) include codecs under LGPL/GPL licenses.

The optional [Tesela](https://github.com/tesela-engine/tesela) engine is a separate project with its own license; it is
not part of this package and LegereOCR does not redistribute it.

## 6. What is not published

Not part of the published code: the KenLM language model of the `es-legal` domain (trained on documents that are not
public), the private validation corpus and any data derived from it, except aggregate metrics (the result files in
`benchmark/` and `docs/` hold only error rates, counts and timings, never text or images of those documents), and the
data of third-party benchmarks with their own license (OmniDocBench, olmOCR-bench, XFUND): the scripts in `benchmark/`
download them from their source.

The SPDX expression in `pyproject.toml` (`Apache-2.0 AND MIT`) covers the code and the MIT-licensed third-party pieces;
the ICC profile and the Adobe metrics have their own terms, listed in section 1: the ICC terms travel in `legereocr/recursos/LEEME-sRGB.txt` (inside the wheel) and the Adobe terms in `licencias/Adobe-AFM.txt`.

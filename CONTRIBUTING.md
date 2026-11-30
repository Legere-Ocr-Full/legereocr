# Contributing to LegereOCR

Thanks for your interest. Bug reports, fixes, benchmarks and documentation improvements are all welcome.

## Set up

Python 3.10 or newer (development and measurements use 3.12).

```bash
git clone https://github.com/legere-ocr-full/legereocr.git
cd legereocr
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

Optional features are extras. Install the ones your change touches, for example
`pip install -e ".[dev,excel,word,codigos,servicio,beam]"`. The full list is in `pyproject.toml`.

## Models

The ONNX models are not in the repository. Download them (sha256 is verified) with:

```bash
python -m legereocr.motores.descarga
```

Tests marked `slow` need the models; the fast suite does not. The tests look for them in `modelos/` or in the folder named by the `LEGERE_MODELOS` environment variable.

## Tests

```bash
pytest -q -m "not slow"     # fast suite, no models
pytest -q                   # full suite (needs the models; takes minutes)
```

Run the fast suite before every pull request. A change that alters recognition behaviour must also be checked against
the public and synthetic benchmarks in `benchmark/` that touch it (for example `benchmark/fase0/` for the synthetic
ground truth, `benchmark/externos/` for the public datasets, `benchmark/tablas/medir.py` for tables); if quality drops,
the change is reverted. `benchmark/validacion/correr.py` is optional: it needs your own folder of documents
(`LEGERE_CORPUS_REAL`). The benchmark folders have their own `README`; see [benchmark/README.md](benchmark/README.md).

## Conventions

- **Language.** Code, docstrings, logs and error messages are in Spanish. Entry-point files (README, this file,
  CHANGELOG, issue templates) are in English.
- **Bilingual public API.** Every name of the main API has an English twin in `legereocr/_ingles.py`; the Spanish names stay
  valid for good. A new public name without its twin fails `tests/test_api_ingles_completitud.py`. Reference:
  [docs/API-EN.md](docs/API-EN.md).
- **Frozen contract.** `legereocr/tipos.py` may gain optional fields but must not break existing ones.
- **Pure core.** `Legere()` must behave the same whether or not a domain package is installed; domain-specific
  vocabulary belongs in `legereocr/dominios/`.
- **Commits.** `type: summary` (`feat:`, `fix:`, `docs:`, `test:`, `chore:`), small and focused.
- **Never real documents.** Use only synthetic fixtures. Do not add scans, names, ID numbers or any personal data to
  the repository, tests or issues.

## Pull requests

1. Open an issue first for anything larger than a small fix.
2. Add or adjust tests and keep the fast suite green.
3. Describe what changed and how you checked it (the pull request template helps).

By contributing you agree that your work is released under the project's license (Apache-2.0).

Security problems: do not use public issues; see [SECURITY.md](SECURITY.md).

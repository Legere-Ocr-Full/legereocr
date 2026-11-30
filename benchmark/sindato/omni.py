"""Utilidades comunes del banco «sin dato»: evaluador oficial de OmniDocBench en carpeta propia y bootstrap pareado.

Variables de entorno (sin valor por defecto con rutas internas):
  LEGERE_OMNI_DATOS    carpeta de OmniDocBench (images/, OmniDocBench.json, cache_md*/)
  (el evaluador oficial lo aporta externos/evaluador_aislado.py: LEGERE_OMNI_SRC / LEGERE_OMNIEVAL_PY)
  LEGERE_SINDATO_TRABAJO  carpeta de trabajo (configs, predicciones, resultados)
"""
from __future__ import annotations

import json
import os
import random
import shutil
import sys
from pathlib import Path


def _env(nombre: str) -> Path:
    v = os.environ.get(nombre)
    if not v:
        raise SystemExit(f"falta la variable de entorno {nombre} (ver benchmark/sindato/omni.py)")
    return Path(v)


def trabajo() -> Path:
    d = _env("LEGERE_SINDATO_TRABAJO")
    d.mkdir(parents=True, exist_ok=True)
    return d


def evaluar(etiqueta: str, pred: Path, nombres: list[str]) -> dict:
    """Evaluador oficial sobre los .md de ``pred`` en una copia propia (``evaluador_aislado``): cifras agregadas y ED por página.

    ``pred`` debe ser única por corrida (``evaluador_aislado.carpeta_pred_unica``)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "externos"))
    import evaluador_aislado
    datos, tr = _env("LEGERE_OMNI_DATOS"), trabajo()
    gt = json.loads((datos / "OmniDocBench.json").read_text(encoding="utf8"))
    conj = set(nombres)
    cfg = """end2end_eval:
  metrics:
    text_block:
      metric:
      - Edit_dist
    reading_order:
      metric:
      - Edit_dist
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: {GT}
    prediction:
      data_path: {PRED}
    match_method: quick_match
    match_workers: 4
    quick_match_truncated_timeout_sec: 300
    match_timeout_sec: 420
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
"""
    sal = tr / f"res_{etiqueta}"
    m = evaluador_aislado.correr(cfg, pred, [p for p in gt if p["page_info"]["image_path"] in conj], destino=sal,
                                 extras=("text_block_per_page_edit.json", "reading_order_per_page_edit.json"))
    pp, po = m["__extras__"]["text_block_per_page_edit.json"], m["__extras__"]["reading_order_per_page_edit.json"]
    r = {"etiqueta": etiqueta, "paginas": len(nombres),
         "texto": m["text_block"]["all"]["Edit_dist"]["ALL_page_avg"],
         "orden": m["reading_order"]["all"]["Edit_dist"]["ALL_page_avg"],
         "texto_pagina": pp, "orden_pagina": po}
    (tr / f"{etiqueta}.json").write_text(json.dumps(r), encoding="utf8")
    return r


def bootstrap_pareado(a: dict, b: dict, n: int = 5000, semilla: int = 11) -> tuple[float, float, float]:
    """Media de (b - a) por página y su IC95; páginas comunes. Negativo = b mejor (ED menor)."""
    claves = sorted(set(a) & set(b))
    d = [b[k] - a[k] for k in claves]
    rng = random.Random(semilla)
    medias = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), medias[int(0.025 * n)], medias[int(0.975 * n)]

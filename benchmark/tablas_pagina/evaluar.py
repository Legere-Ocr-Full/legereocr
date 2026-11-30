r"""Paso 2: Markdown de las páginas de una variante, TEDS con el evaluador oficial y falsas tablas.

    .venv\Scripts\python.exe -I -X utf8 benchmark\tablas_pagina\evaluar.py --etiqueta l --particion ajuste
Cada evaluacion corre en una copia temporal propia de ``omnieval_src`` (``LEGERE_OMNIEVAL_SRC``, y ``LEGERE_OMNIEVAL_PY``; las
predicciones van a ``LEGERE_TP_ENV/pm/<etiqueta>_<pid>``) y lee solo su archivo de metricas: ver ``externos/evaluador_aislado.py``. Solo se evalúan las páginas con tabla de verdad (el TEDS depende solo de ellas); las falsas tablas
se cuentan en las páginas SIN tabla de verdad. Salida: ``resultados/<etiqueta>_<particion>.json`` (solo cifras).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(RAIZ / "benchmark" / "markdown"))
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
sys.path.insert(0, str(AQUI))
import analizar  # noqa: E402
import correr_tp as correr  # noqa: E402
import evaluador_aislado  # noqa: E402
import descomponer  # noqa: E402

BASE = analizar.BASE
ENTORNO = Path(os.environ["LEGERE_TP_ENV"]) if os.environ.get("LEGERE_TP_ENV") else None   # carpeta de trabajo del evaluador (obligatoria)
FUENTE_EVAL = os.environ.get("LEGERE_OMNIEVAL_SRC")      # copia limpia de omnieval_src (obligatoria)
PY_EVAL = os.environ.get("LEGERE_OMNIEVAL_PY")           # python del entorno del evaluador (obligatoria)


def pred_unica(etiqueta: str, particion: str) -> Path:
    """Carpeta de predicciones propia de esta corrida (etiqueta + pid)."""
    return evaluador_aislado.carpeta_pred_unica(ENTORNO / "pm", f"{etiqueta}_{particion[:2]}")


def evaluar(etiqueta: str, pred: Path, nombres: list[str]) -> dict:
    gt = json.loads((BASE / "OmniDocBench.json").read_text(encoding="utf8"))
    ns = set(nombres)
    paginas = [p for p in gt if p["page_info"]["image_path"] in ns]
    cfg = """end2end_eval:
  metrics:
    table:
      metric:
      - TEDS
      teds_workers: 4
      timeout_sec: 0
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: {GT}
    prediction:
      data_path: {PRED}
    match_method: quick_match
    match_workers: 4
    quick_match_truncated_timeout_sec: 7200
    match_timeout_sec: 14400
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
"""
    m = evaluador_aislado.correr(cfg, pred, paginas, extras=("table_per_table_TEDS.json",),
                                 fuente=Path(FUENTE_EVAL), python=Path(PY_EVAL))
    por_tabla = m.pop("__extras__")["table_per_table_TEDS.json"]
    return {"teds": m["table"]["all"]["TEDS"]["all"], "teds_estructura": m["table"]["all"]["TEDS_structure_only"]["all"],
            "por_tabla": por_tabla}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiqueta", required=True)
    ap.add_argument("--particion", choices=["ajuste", "prueba"], required=True)
    a = ap.parse_args()
    import variantes
    nombres = analizar.paginas_locales(a.particion)
    gt = {p["page_info"]["image_path"]: p for p in json.loads((BASE / "OmniDocBench.json").read_text(encoding="utf8"))}
    con_tabla = [n for n in nombres if any(t["category_type"] == "table" and not t.get("ignore") for t in gt[n]["layout_dets"])]
    pred = pred_unica(a.etiqueta, a.particion)
    if pred.exists():
        shutil.rmtree(pred)
    pred.mkdir(parents=True)
    falsas = seg = paginas_falsas = 0
    for n in nombres:
        with open(correr.carpeta(a.etiqueta) / analizar.ruta_cache(n).name, "rb") as f:
            c = pickle.load(f)
        seg += c.get("segundos_tablas", 0)
        if n in con_tabla:
            (pred / (Path(n).stem + ".md")).write_text(variantes.p_prosa(c["pagina"], n), encoding="utf8")
        else:
            k = len(c["pagina"].tablas or [])
            falsas += k
            paginas_falsas += bool(k)
    r = {"etiqueta": a.etiqueta, "particion": a.particion, "paginas": len(nombres), "paginas_con_tabla": len(con_tabla),
         "falsas_tablas": falsas, "paginas_sin_tabla_con_tabla_detectada": paginas_falsas,
         "paginas_sin_tabla": len(nombres) - len(con_tabla), "s_tablas_por_pagina": round(seg / len(nombres), 2)}
    try:
        r.update(evaluar(f"{a.etiqueta}_{a.particion}", pred, con_tabla))
    finally:
        shutil.rmtree(pred, ignore_errors=True)
    cat: dict[str, int] = {}
    for n, k, caja, info in descomponer.gt_tablas(a.particion):
        with open(correr.carpeta(a.etiqueta) / analizar.ruta_cache(n).name, "rb") as f:
            c = pickle.load(f)
        e = c["pagina"].ancho / info["width"]
        caja = tuple(v * e for v in caja)
        i = max((descomponer.iou(caja, t.region) for t in (c["pagina"].tablas or [])), default=0.0)
        cat[descomponer.categoria(i)] = cat.get(descomponer.categoria(i), 0) + 1
    r["tablas_de_verdad_por_recorte"] = cat
    (AQUI / "resultados").mkdir(exist_ok=True)
    (AQUI / "resultados" / f"{a.etiqueta}_{a.particion}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf8")
    print(f"{a.etiqueta:<14} {a.particion:<7} TEDS {100*r['teds']:.1f} estr {100*r['teds_estructura']:.1f} "
          f"falsas {falsas} en {paginas_falsas}/{r['paginas_sin_tabla']} págs sin tabla; recortes {cat}; {r['s_tablas_por_pagina']} s/pág de tablas")


if __name__ == "__main__":
    main()

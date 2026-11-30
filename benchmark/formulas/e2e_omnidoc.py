r"""Extremo a extremo en OmniDocBench: la MISMA corrida de OCR rinde la predicción sin y con fórmulas.

Páginas: todas las presentes con ``equation_isolated`` (hasta ``--max-con``) más ``--controles`` páginas sin
fórmulas (para comprobar que no cuestan nada ni cambian). Por página: una pasada de OCR (perfil ``maximo``, con
tablas); Markdown "base" (hoy) y Markdown "con fórmulas" tras ``ExtractorFormulas`` sobre la misma imagen
corregida. Luego corre el evaluador OFICIAL (``omnidocbench-eval`` en ``<venv-omnidoc>``) sobre ambas
carpetas: ``display_formula`` Edit_dist (CDM no está instalado), ``text_block`` y orden de lectura.

    .venv\Scripts\python.exe -I -X utf8 benchmark\formulas\e2e_omnidoc.py --etiqueta f1 --max-con 40 --controles 15
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
BASE = RAIZ / "benchmark" / "externos" / "datos" / "omnidocbench"
ENTORNOS = Path((os.environ.get("LEGERE_EXT_ENTORNOS") or sys.exit("Falta la variable de entorno LEGERE_EXT_ENTORNOS (carpeta con los venvs de los motores externos).")))


def _config(gt: Path, pred: Path) -> str:
    return f"""end2end_eval:
  metrics:
    text_block:
      metric:
      - Edit_dist
    display_formula:
      metric:
      - Edit_dist
    reading_order:
      metric:
      - Edit_dist
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: {gt.as_posix()}
    prediction:
      data_path: {pred.as_posix()}
    match_method: quick_match
    match_workers: 4
    quick_match_truncated_timeout_sec: 300
    match_timeout_sec: 420
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
"""


def _evaluar(etiqueta: str, gt: Path, pred: Path) -> dict:
    import evaluador_aislado   # copia propia del evaluador por corrida: no comparte result/ con otras

    m = evaluador_aislado.correr(_config(gt, pred), pred, destino=BASE / "resultados" / etiqueta, mostrar_salida=True)
    return {"formula_edit": m["display_formula"]["all"]["Edit_dist"]["ALL_page_avg"],
            "texto_edit": m["text_block"]["all"]["Edit_dist"]["ALL_page_avg"],
            "orden_edit": m["reading_order"]["all"]["Edit_dist"]["ALL_page_avg"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--etiqueta", required=True)
    ap.add_argument("--max-con", type=int, default=40)
    ap.add_argument("--controles", type=int, default=15)
    ap.add_argument("--conf", type=float, default=0.9, help="umbral de la variante filtrada")
    ap.add_argument("--modelos", default=str(RAIZ / "modelos"))
    ap.add_argument("--salida", default=str(RAIZ / "benchmark" / "formulas" / "resultados"))
    a = ap.parse_args()

    import adaptador

    from legereocr import ingesta
    from legereocr.formulas import ExtractorFormulas

    gt = json.loads((BASE / "OmniDocBench.json").read_text(encoding="utf8"))
    tengo = set(os.listdir(BASE / "images"))
    pres = [p for p in gt if os.path.basename(p["page_info"]["image_path"]) in tengo]
    con = [p for p in pres if any(e["category_type"] == "equation_isolated" for e in p["layout_dets"])]
    sin = [p for p in pres if p not in con]
    paginas = sorted(con, key=lambda p: p["page_info"]["image_path"])[:a.max_con] \
        + sorted(sin, key=lambda p: p["page_info"]["image_path"])[:a.controles]
    gt_ruta = BASE / f"gt_{a.etiqueta}.json"
    gt_ruta.write_text(json.dumps(paginas, ensure_ascii=False), encoding="utf8")
    pred_base, pred_on = BASE / "pred" / f"{a.etiqueta}_base", BASE / "pred" / f"{a.etiqueta}_formulas"
    pred_c90 = BASE / "pred" / f"{a.etiqueta}_formulas_c90"
    for d in (pred_base, pred_on, pred_c90):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    lg = adaptador.abrir_legere("maximo")
    ext = ExtractorFormulas(a.modelos)
    tiempos = []
    try:
        for i, p in enumerate(paginas, 1):
            img = p["page_info"]["image_path"]
            tiene = p in con
            t0 = time.perf_counter()
            (cruda,) = list(ingesta.iterar_paginas(BASE / "images" / img))
            pagina, imagen = lg._procesar_pagina(cruda, devolver_imagen=True)
            t_ocr = time.perf_counter() - t0
            md_base = adaptador.pagina_a_markdown(pagina)
            c0, w0 = time.process_time(), time.perf_counter()
            ext.adjuntar(pagina, imagen)
            t_f, cpu_f = time.perf_counter() - w0, time.process_time() - c0
            md_on = adaptador.pagina_a_markdown(pagina)
            todas = pagina.formulas
            pagina.formulas = [f for f in todas if f.confianza >= a.conf]   # variante con umbral de confianza
            md_c90 = adaptador.pagina_a_markdown(pagina)
            pagina.formulas = todas
            nombre = Path(img).with_suffix(".md").name
            (pred_base / nombre).write_text(md_base, encoding="utf8")
            (pred_on / nombre).write_text(md_on, encoding="utf8")
            (pred_c90 / nombre).write_text(md_c90, encoding="utf8")
            tiempos.append({"pagina": img, "con_formulas_gt": tiene, "n_formulas_leidas": len(pagina.formulas),
                            "confianzas": [f.confianza for f in pagina.formulas],
                            "seg_ocr": round(t_ocr, 2), "seg_formulas": round(t_f, 3),
                            "cpu_formulas": round(cpu_f, 3), "diagnostico": pagina.diagnostico.get("formulas_error")})
            print(f"{i}/{len(paginas)} {len(pagina.formulas)} fórmulas, ocr {t_ocr:.1f}s, fórmulas {t_f:.2f}s", flush=True)
    finally:
        lg.cerrar()
    res = {"paginas": len(paginas), "con_formulas": len(con[:a.max_con]), "controles": a.controles,
           "tiempos": tiempos}
    res["base"] = _evaluar(f"{a.etiqueta}_base", gt_ruta, pred_base)
    res["formulas"] = _evaluar(f"{a.etiqueta}_formulas", gt_ruta, pred_on)
    res["formulas_conf"] = {"umbral": a.conf, **_evaluar(f"{a.etiqueta}_formulas_c90", gt_ruta, pred_c90)}
    Path(a.salida, f"e2e_{a.etiqueta}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps({k: v for k, v in res.items() if k != "tiempos"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

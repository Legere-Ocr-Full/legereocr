"""Se ejecuta DENTRO del contenedor legere-cdm:v1: corre el evaluador oficial de OmniDocBench y copia result/ a /salida.

Montajes (los pone correr_cdm.py): /datos (solo lectura: ground truth y predicciones), /salida (escritura).
Copia el evaluador a una carpeta propia por corrida, igual que evaluador_aislado.py en Windows.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True, help="carpeta de predicciones relativa a /datos")
ap.add_argument("--gt", required=True, help="ground truth relativo a /datos")
ap.add_argument("--cdm", action="store_true")
ap.add_argument("--cdm-workers", type=int, default=8)
ap.add_argument("--solo-formulas", action="store_true", help="solo display_formula (compuertas del entorno)")
ap.add_argument("--teds-workers", type=int, default=8)
a = ap.parse_args()

pred = Path("/datos") / a.pred
gt = Path("/datos") / a.gt
metricas_formula = "      - Edit_dist\n" + (f"      - CDM\n      cdm_workers: {a.cdm_workers}\n" if a.cdm else "")
resto = "" if a.solo_formulas else f"""    text_block:
      metric:
      - Edit_dist
    table:
      metric:
      - TEDS
      - Edit_dist
      teds_workers: {a.teds_workers}
      timeout_sec: 0
    reading_order:
      metric:
      - Edit_dist
"""
cfg = f"""end2end_eval:
  metrics:
{resto}    display_formula:
      metric:
{metricas_formula}  dataset:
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
src = Path("/tmp/omnieval_run")
shutil.copytree("/opt/omnieval", src, ignore=shutil.ignore_patterns("result", "logs", "__pycache__", ".git"))
(src / "config.yaml").write_text(cfg, encoding="utf8")
env = {**os.environ, "CDM_SAVE_VIS": "0"}
r = subprocess.run([sys.executable, "pdf_validation.py", "--config", "config.yaml"], cwd=src, env=env)
res = src / "result"
if res.exists():
    shutil.copytree(res, "/salida", dirs_exist_ok=True)
if (src / "logs").exists():
    shutil.copytree(src / "logs", "/salida/_logs", dirs_exist_ok=True)
print(f"codigo {r.returncode}", flush=True)
sys.exit(r.returncode)

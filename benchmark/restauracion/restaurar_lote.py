r"""Restaura en lote (venv de torch) y deja PNG + tiempos.json en la caché que lee ``medir.py``.

  <venv-rest>\Scripts\python.exe benchmark\restauracion\restaurar_lote.py --cand docres_app --tarea appearance --variantes fuerte
"""
import argparse, json, os, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import docres_torch as D

RAIZ = Path(__file__).resolve().parents[2]
DIR_CORPUS = RAIZ / "benchmark" / "fase0" / "corpus"
ap = argparse.ArgumentParser()
ap.add_argument("--cand", required=True); ap.add_argument("--tarea", required=True)
ap.add_argument("--variantes", default="fuerte"); ap.add_argument("--dir", type=Path, default=None)
ap.add_argument("--ids", default="")
a = ap.parse_args()
cache = Path(os.environ["TEMP"]) / "restauracion_cache" / a.cand
cache.mkdir(parents=True, exist_ok=True)
tj = cache / "tiempos.json"
tiempos = json.loads(tj.read_text()) if tj.exists() else {}
man = json.loads((DIR_CORPUS / "manifest.json").read_text(encoding="utf-8"))
m = D.cargar_modelo()
ids = set(filter(None, a.ids.split(",")))
for it in man["items"]:
    if ids and it["id"] not in ids: continue
    for v in a.variantes.split(","):
        k = f"{it['id']}__{v}"
        dest = cache / f"{k}.png"
        if dest.exists(): continue
        ruta = (a.dir / f"{k}.png") if a.dir else DIR_CORPUS / it["variantes"][v]["archivo"]
        im = cv2.imdecode(np.fromfile(str(ruta), np.uint8), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        out = D.restaurar(m, im, a.tarea)
        tiempos[k] = round(time.perf_counter() - t0, 2)
        cv2.imencode(".png", out)[1].tofile(str(dest))
        tj.write_text(json.dumps(tiempos))
        print(k, tiempos[k], flush=True)

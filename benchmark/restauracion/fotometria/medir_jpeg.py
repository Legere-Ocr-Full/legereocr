r"""Mide Legere sobre un banco (``banco.json``) con una configuración = variables ``LEGERE_*`` + ``--det``/``--rec``.

Salida JSONL reanudable: texto confiable, nº de renglones (todos y confiables) y el diagnóstico completo (qué recetas
se activaron). Se puntúa aparte con ``puntuar.py``. Es la pieza del intercambio det/rec/preprocesado de la medición JPEG.

Uso: .venv\Scripts\python.exe -I -X utf8 benchmark\restauracion\fotometria\medir_jpeg.py --banco b.json --salida m.jsonl
        [--env K=V ...] [--det det_v6_medium] [--rec rec_v6_medium] [--conds j4,j8]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_PAQUETE") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(RAIZ))

for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_PAQUETE")]:
    del os.environ[k]
os.environ["LEGERE_ARENA"] = "0"


def _simple(v):
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): _simple(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_simple(x) for x in v][:50]
    return str(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--det", default="")
    ap.add_argument("--rec", default="")
    ap.add_argument("--conds", default="")
    ap.add_argument("--transform", default="")
    ap.add_argument("--perfil", default="auto")
    ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    from legereocr import Legere
    from legereocr.post import lineas_confiables
    items = json.loads(a.banco.read_text(encoding="utf-8"))
    if a.conds:
        cs = set(a.conds.split(","))
        items = [i for i in items if i["cond"] in cs]
    if a.max:
        items = items[: a.max]
    hechos = set()
    if a.salida.exists():
        hechos = {json.loads(l)["id"] for l in a.salida.read_text(encoding="utf-8").splitlines() if l.strip()}
    kw = {}
    if a.det:
        kw["det_modelo"] = a.det
    if a.rec:
        kw["rec_modelo"] = a.rec
    f = None
    if a.transform:
        import cv2
        import numpy as np
        import tempfile
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import desbloqueo_exp
        f = desbloqueo_exp.obtener(a.transform)
        tmp = Path(tempfile.mkdtemp(prefix="jpeg_"))
    legere = Legere(perfil=a.perfil, modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos", **kw)
    with a.salida.open("a", encoding="utf-8") as fh:
        for it in items:
            if it["id"] in hechos:
                continue
            ruta = it["img"]
            t_tr = 0.0
            if f is not None:
                img = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_UNCHANGED)
                t1 = time.perf_counter()
                out = f(img)
                t_tr = time.perf_counter() - t1
                ruta = str(tmp / "x.png")
                cv2.imencode(".png", out)[1].tofile(ruta)
            t0 = time.perf_counter()
            try:
                doc = legere.analizar(ruta)
            except Exception as e:                                     # noqa: BLE001
                fh.write(json.dumps({"id": it["id"], "cond": it["cond"], "error": type(e).__name__}) + "\n")
                continue
            t = time.perf_counter() - t0
            p = doc.paginas[0]
            conf = [l for l in lineas_confiables(p) if l.texto]
            reg = {"id": it["id"], "cond": it["cond"], "seg": round(t, 2), "seg_tr": round(t_tr, 3), "n_lineas": len(p.lineas),
                   "n_conf": len(conf), "texto": "\n".join(l.texto for l in conf),
                   "texto_todo": "\n".join(l.texto for l in p.lineas if l.texto), "diag": _simple(p.diagnostico)}
            fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
            fh.flush()
            print(it["id"], reg["seg"], reg["n_lineas"], reg["n_conf"], flush=True)


if __name__ == "__main__":
    main()

r"""Corre Legere sobre un banco (``banco.json``: lista de {id, cond, img, gt}) con un método = variables LEGERE_* + transformación opcional.

Salida JSONL reanudable (texto, tiempo, banderas del diagnóstico); el CER se puntúa aparte con ``puntuar.py``.
Uso: .venv\Scripts\python.exe -I benchmark\restauracion\fotometria\medir_banco.py --banco b.json --salida m.jsonl
        [--env K=V ...] [--transform retinex|...] [--max N] [--conds c30,g50]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

for k in [k for k in os.environ if k.startswith("LEGERE_") and k != "LEGERE_MODELOS"]:
    del os.environ[k]
os.environ.update({"LEGERE_ARENA": "0"})

import cv2                                   # noqa: E402
import numpy as np                           # noqa: E402


def _toca_zona(d: dict) -> bool:
    """¿Puede la receta por zona (o el aplanado + niveles) cambiar esta página? Solo con alguna bandera de contraste/
    brillo/iluminación o sombra sobre el umbral moderado (el nivel 2 aplana)."""
    return any(d.get(b) for b in ("oscura", "lavada", "bajo_contraste", "tinta_tenue", "iluminacion_desigual")) or         float(d.get("sombra") or 0) > 15.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--transform", default="")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--conds", default="")
    ap.add_argument("--perfil", default="auto")
    ap.add_argument("--copiar-de", type=Path, default=None,
                    help="JSONL de una corrida previa: las imágenes cuyo diagnóstico no enciende banderas de contraste/"
                         "sombra se copian de ahí (la receta por zona no las toca: salida idéntica) y solo se leen las demás")
    a = ap.parse_args()
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    from legereocr import Legere
    from legereocr.post import lineas_confiables
    import transformaciones
    f = transformaciones.obtener(a.transform) if a.transform else None
    items = json.loads(a.banco.read_text(encoding="utf-8"))
    if a.conds:
        cs = set(a.conds.split(","))
        items = [i for i in items if i["cond"] in cs]
    if a.max:
        items = items[: a.max]
    hechos = set()
    if a.salida.exists():
        hechos = {json.loads(l)["id"] for l in a.salida.read_text(encoding="utf-8").splitlines() if l.strip()}
    previas = {}
    if a.copiar_de:
        for l in a.copiar_de.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                previas[r["id"]] = r
    legere = Legere(perfil=a.perfil, modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
    tmp = Path(tempfile.mkdtemp(prefix="fotom_"))
    with a.salida.open("a", encoding="utf-8") as fh:
        for it in items:
            if it["id"] in hechos:
                continue
            pr = previas.get(it["id"])
            if pr is not None and "error" not in pr and not _toca_zona(pr.get("diag") or {}):
                fh.write(json.dumps({**pr, "copiado": True}, ensure_ascii=False) + "\n")
                continue
            ruta = it["img"]
            t_r = 0.0
            if f is not None:
                img = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_COLOR)
                t0 = time.perf_counter()
                out = f(img)
                t_r = time.perf_counter() - t0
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
            d = p.diagnostico
            reg = {"id": it["id"], "cond": it["cond"], "seg": round(t, 2), "seg_rest": round(t_r, 3),
                   "texto": "\n".join(l.texto for l in lineas_confiables(p) if l.texto),
                   "diag": {k: d.get(k) for k in ("brillo_medio", "contraste_tinta", "sombra", "oscura", "lavada",
                                                  "bajo_contraste", "iluminacion_desigual", "nivel2_gano",
                                                  "prop_conf_baja", "rescate_intentado", "rescate_receta", "tinta_tenue", "rescate_lecturas", "rescate_sondeadas", "rescate_masa_base")}}
            fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
            fh.flush()
            print(it["id"], reg["seg"], flush=True)


if __name__ == "__main__":
    main()

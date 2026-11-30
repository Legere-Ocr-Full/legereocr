"""Corre PP-Chart2Table (ORT) sobre un banco y guarda texto, segundos por fase y fichas. Se reanuda.

    python -I benchmark/graficos/f3b_correr.py --modelo SAFETENSORS --onnx CARPETA_ONNX --banco CARPETA \
        --salida cache/x.json [--ids ids.txt | --cada 1 --n 150] [--max-tokens 500] [--sin-corte]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from f3_chart2table import entrada  # noqa: E402
from f3b_gen import GenOrt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--banco", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--ids", default=None, help="archivo con un id por línea (si no, --cada/--n)")
    ap.add_argument("--cada", type=int, default=1)
    ap.add_argument("--n", type=int, default=10 ** 6)
    ap.add_argument("--tipos", default=None, help="coma-separado: solo esos tipos")
    ap.add_argument("--vision", default=None, help="vision.onnx alternativo (cuantizado)")
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=500)
    ap.add_argument("--sin-corte", action="store_true")
    a = ap.parse_args()
    from PIL import Image
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.modelo)
    g = GenOrt(a.onnx, a.hilos, a.vision)
    banco = json.loads((Path(a.banco) / "verdad.json").read_text(encoding="utf8"))
    if a.ids:
        quiero = set(Path(a.ids).read_text(encoding="utf8").split())
        sel = [e for e in banco if e["id"] in quiero]
    else:
        sel = [e for i, e in enumerate(banco) if i % a.cada == 0]
        if a.tipos:
            sel = [e for e in sel if e["tipo"] in a.tipos.split(",")]
        sel = sel[: a.n]
    sal = Path(a.salida)
    sal.parent.mkdir(parents=True, exist_ok=True)
    out = json.loads(sal.read_text(encoding="utf8")) if sal.exists() else {}
    for k, e in enumerate(sel):
        if e["id"] in out:
            continue
        img = Image.open(Path(a.banco) / e["archivo"]).convert("RGB")
        t0 = time.perf_counter()
        pv, ids = entrada(img, tok)
        txt, info = g.generar(pv, ids, tok, a.max_tokens, not a.sin_corte)
        out[e["id"]] = {"texto": txt, "segundos": round(time.perf_counter() - t0, 2), **info}
        if k % 5 == 0 or k == len(sel) - 1:
            sal.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
        print(k, e["id"], out[e["id"]]["segundos"], info["fichas"], info["motivo"], flush=True)
    sal.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()

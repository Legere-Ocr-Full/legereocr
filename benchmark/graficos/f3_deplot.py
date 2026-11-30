"""DePlot (Pix2Struct, Apache-2.0) exportado a ONNX y corrido en ONNX Runtime CPU: salida cruda por gráfico (F3, H1).

Se corre con el python del venv de exportación (torch + transformers + optimum-onnx; NO es del paquete), con -I,
bajo con_tope.py:

    python -I benchmark/graficos/f3_deplot.py --modelo CARPETA_ONNX --procesador CARPETA_DEPLOT \
        --banco CARPETA_CON_verdad.json --n 100 --salida cache/deplot_x.json

La exportación: ``python -I -m optimum.exporters.onnx --model CARPETA_DEPLOT --task image-to-text-with-past SALIDA``.
Submuestra determinista: los índices múltiplos de ``--cada``. Se reanuda. Salida: id -> {texto, segundos}.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

PROMPT = "Generate underlying data table of the figure below:"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--procesador", required=True)
    ap.add_argument("--banco", required=True)
    ap.add_argument("--cada", type=int, default=1)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--max-patches", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=512)
    a = ap.parse_args()
    import onnxruntime as ort
    from optimum.onnxruntime import ORTModelForPix2Struct
    from PIL import Image
    from transformers import Pix2StructProcessor
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.hilos
    proc = Pix2StructProcessor.from_pretrained(a.procesador)
    modelo = ORTModelForPix2Struct.from_pretrained(a.modelo, session_options=so, provider="CPUExecutionProvider")
    banco = json.loads((Path(a.banco) / "verdad.json").read_text(encoding="utf8"))
    ids = [e for i, e in enumerate(banco) if i % a.cada == 0][: a.n]
    sal = Path(a.salida)
    sal.parent.mkdir(parents=True, exist_ok=True)
    out = json.loads(sal.read_text(encoding="utf8")) if sal.exists() else {}
    for e in ids:
        if e["id"] in out:
            continue
        img = Image.open(Path(a.banco) / e["archivo"]).convert("RGB")
        t0 = time.perf_counter()
        ent = proc(images=img, text=PROMPT, return_tensors="pt", max_patches=a.max_patches)
        gen = modelo.generate(**ent, max_new_tokens=a.max_tokens, do_sample=False)
        txt = proc.decode(gen[0], skip_special_tokens=True)
        out[e["id"]] = {"texto": txt, "segundos": round(time.perf_counter() - t0, 2)}
        sal.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
        print(e["id"], out[e["id"]]["segundos"], flush=True)


if __name__ == "__main__":
    main()

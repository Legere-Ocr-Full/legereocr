"""Corre Legere sobre un banco de recibos (CORD) con la configuración que den las variables LEGERE_* y guarda la salida.

    # SIEMPRE bajo el tope, en segundo plano (el tope de 8 GB no se sube):
    python -I benchmark/con_tope.py --gb 8 -- <python> -X utf8 benchmark/recibos/medir.py \
        --banco CARPETA_TRABAJO/aj --salida CARPETA_TRABAJO/res/base_aj [--n 100] [--perfil equilibrado]

Guarda ``<salida>/cordNNN.json`` con ``plano`` (texto en orden), ``lineas`` (texto, caja, confianza), diagnóstico
y segundos. Reanudable. La puntuación va aparte (``puntuar.py``), para re-puntuar sin re-correr el modelo.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--perfil", default="auto")
    a = ap.parse_args()
    import legereocr
    from legereocr import Legere

    print("legereocr desde", Path(legereocr.__file__).resolve().parents[1].name, flush=True)
    banco, dest = Path(a.banco), Path(a.salida)
    dest.mkdir(parents=True, exist_ok=True)
    imgs = sorted((banco / "img").glob("cord*"))[: a.n]
    with Legere(perfil=a.perfil) as ocr:
        for i, f in enumerate(imgs, 1):
            d = dest / f"{f.stem}.json"
            if d.exists():
                continue
            t0 = time.perf_counter()
            doc = ocr.analizar(f)
            seg = time.perf_counter() - t0
            p = doc.paginas[0]
            ls = [{"t": l.texto, "c": [round(float(x), 1) for x in l.caja], "conf": round(float(l.confianza), 3)}
                  for l in p.lineas]
            diag = {k: v for k, v in (p.diagnostico or {}).items() if isinstance(v, (int, float, str, bool))}
            diag["recibo_auto"] = "recibo_auto" in (p.diagnostico or {})
            d.write_text(json.dumps({"plano": "\n".join(l["t"] for l in ls), "lineas": ls, "diag": diag,
                                     "ancho": p.ancho, "alto": p.alto, "seg": seg}, ensure_ascii=False),
                         encoding="utf8")
            print(f"[{i}/{len(imgs)}] {f.stem} {seg:.1f}s", flush=True)


if __name__ == "__main__":
    main()

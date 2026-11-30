r"""Legere sobre la lista de ``armar_banco.py`` (mismo banco que ``medir_paddle_fotos.py``): CER y s/pág.

Variantes: ``nada`` (``LEGERE_FOTO=0``) y ``defecto`` (camino de fotos tal como sale). JSONL reanudable con el texto.
Uso: .venv\Scripts\python.exe -I -X utf8 benchmark\fotos\medir_legere_banco.py --banco b.json --salida r.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--perfil", default="auto")
    ap.add_argument("--plana", action="store_true")
    ap.add_argument("--variantes", default="nada,defecto", help="subconjunto de nada,defecto")
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    from legereocr import Legere
    from legereocr.api import _texto_pagina
    leg = Legere(perfil=a.perfil, modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
    items = json.loads(Path(a.banco).read_text(encoding="utf-8"))
    if a.plana:
        items = [i for i in items if i.get("plana")]
    sal = Path(a.salida)
    hechos = {(r["id"], r["variante"]) for r in map(json.loads, sal.read_text(encoding="utf-8").splitlines())} \
        if sal.exists() else set()
    leg.analizar(items[0]["img"])        # calentamiento
    with sal.open("a", encoding="utf-8") as fh:
        for it in items:
            for var in (("defecto",) if a.plana else tuple(a.variantes.split(","))):
                if (it["id"], var) in hechos:
                    continue
                if var == "nada":
                    os.environ["LEGERE_FOTO"] = "0"
                else:
                    os.environ.pop("LEGERE_FOTO", None)
                t = time.perf_counter()
                pag = next(iter(leg.iterar(it["plana"] if a.plana else it["img"])))
                seg = time.perf_counter() - t
                reg = {"id": it["id"], "banco": it["banco"], "variante": var, "seg": round(seg, 2),
                       "foto": bool(pag.diagnostico.get("foto")), "recibo": "recibo_auto" in pag.diagnostico, "texto": _texto_pagina(pag)}
                fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                fh.flush()
                print(it["id"], var, reg["seg"], reg["foto"], flush=True)


if __name__ == "__main__":
    main()

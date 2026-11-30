"""CER por imagen sobre el corpus GT de fase 0 (172 imágenes: 43 bases x limpia/leve/media/fuerte) con el texto del producto.

Uso: LEGERE_REPO_PRINCIPAL=<repo con corpus> python benchmark/invertido/gt_cer.py SALIDA.json [--solo limpia,media]
La variante (LEGERE_INVERTIDO, LEGERE_REGLA_CONTINUA...) sale del entorno. Compara con ``comparar_gt.py``.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from rapidfuzz.distance import Levenshtein

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
CORPUS = RAIZ / "benchmark" / "fase0" / "corpus"


def norm(t: str) -> str:
    return " ".join(t.split())


def main() -> None:
    salida = Path(sys.argv[1])
    solo = None
    if "--solo" in sys.argv:
        solo = set(sys.argv[sys.argv.index("--solo") + 1].split(","))
    from legereocr import Legere
    from legereocr.motores.recorte import ESTADISTICA_POLARIDAD
    m = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    L = Legere()
    filas = []
    for it in m["items"]:
        gt = norm((CORPUS / it["gt"]).read_text(encoding="utf-8"))
        for nivel, v in it["variantes"].items():
            if solo and nivel not in solo:
                continue
            t0 = time.perf_counter()
            texto = norm(L.texto(CORPUS / v["archivo"]))
            filas.append({"id": it["id"], "nivel": nivel, "cer": Levenshtein.distance(texto, gt) / max(1, len(gt)),
                          "n_gt": len(gt), "t": time.perf_counter() - t0})
        print(it["id"], flush=True)
    L.cerrar()
    salida.write_text(json.dumps({"filas": filas, "polaridad": dict(ESTADISTICA_POLARIDAD)}), encoding="utf-8")
    for nivel in ("limpia", "leve", "media", "fuerte"):
        c = [f["cer"] for f in filas if f["nivel"] == nivel]
        if c:
            print(nivel, len(c), round(sum(c) / len(c), 5))


if __name__ == "__main__":
    main()

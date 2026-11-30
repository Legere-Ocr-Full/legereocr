r"""Extremo a extremo con el código vigente: analizar(formulas=True) sobre las páginas con fórmula de OmniDocBench.

    python -I -X utf8 benchmark/formulas/textofor2_e2e.py --nombre HEAD [--perfil equilibrado] [--sin-formulas]
Variables: LEGERE_OMNIDOC (gt_f1.json + images/), LEGERE_FORM_TMP (pred/<nombre>, pagina_<nombre>/*.pkl), LEGERE_MODELOS.
Después: forlinea.py evaluar <nombre> ; pareado.py A B --metrica text_block --paginas paddle_formula
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
BASE = Path(os.environ["LEGERE_OMNIDOC"])
TMP = Path(os.environ["LEGERE_FORM_TMP"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--perfil", default="equilibrado")
    ap.add_argument("--sin-formulas", action="store_true")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--idioma", default="")
    ap.add_argument("--tablas", action="store_true")
    ap.add_argument("--solo", default="", help="subcadena del nombre de la página (solo esas)")
    a = ap.parse_args()
    import adaptador
    import legereocr
    print("legereocr:", legereocr.__file__, flush=True)
    gt = json.loads((BASE / "gt_f1.json").read_text(encoding="utf8"))
    if a.solo:
        gt = [p for p in gt if a.solo in p["page_info"]["image_path"]]
    if a.max:
        gt = gt[:a.max]
    pred = TMP / "pred" / a.nombre
    pk = TMP / f"pagina_{a.nombre}"
    pred.mkdir(parents=True, exist_ok=True)
    pk.mkdir(parents=True, exist_ok=True)
    if a.idioma:
        os.environ.setdefault("LEGERE_ARENA", "0")
        lg = legereocr.Legere(a.perfil, idioma=a.idioma)
    else:
        lg = adaptador.abrir_legere(a.perfil)
    tiempos = {}
    try:
        for i, p in enumerate(gt, 1):
            img = os.path.basename(p["page_info"]["image_path"])
            t0 = time.perf_counter()
            doc = lg.analizar(BASE / "images" / img, formulas=not a.sin_formulas, tablas=a.tablas)
            tiempos[img] = round(time.perf_counter() - t0, 2)
            pag = doc.paginas[0]
            (pred / Path(img).with_suffix(".md").name).write_text(adaptador.pagina_a_markdown(pag), encoding="utf8")
            (pk / (img + ".pkl")).write_bytes(pickle.dumps(pag))
            print(i, len(gt), img[:40], tiempos[img], flush=True)
    finally:
        lg.cerrar()
    (TMP / f"tiempos_{a.nombre}.json").write_text(json.dumps(tiempos), encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

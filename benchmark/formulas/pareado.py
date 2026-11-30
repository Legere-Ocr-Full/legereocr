r"""IC95 pareado (bootstrap por página) de dos corridas del evaluador de ``descomponer.py`` sobre un subconjunto.

    python -I -X utf8 benchmark/formulas/pareado.py A B [--metrica text_block|reading_order] [--paginas paddle|formula|todas]
Variables: LEGERE_FORM_TMP (resultados y pred), LEGERE_OMNIDOC. A y B son nombres de ``resultados/``; la carpeta de
Paddle se toma de ``LEGERE_PADDLE_PRED`` (Markdown de Paddle) para el subconjunto «paddle»."""
import argparse, glob, json, os
from pathlib import Path
import numpy as np

TMP = Path(os.environ["LEGERE_FORM_TMP"]); BASE = Path(os.environ["LEGERE_OMNIDOC"])


def por_pagina(nom, metrica):
    for d in (TMP / "resultados", Path(os.environ.get("LEGERE_RES_EXTRA", "."))):
        g = glob.glob(str(d / nom / f"*{metrica}_per_page_edit.json"))
        if g:
            return json.load(open(g[0], encoding="utf8"))
    raise SystemExit("no hay " + nom)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--metrica", default="text_block"); ap.add_argument("--paginas", default="todas")
    x = ap.parse_args()
    A, B = por_pagina(x.a, x.metrica), por_pagina(x.b, x.metrica)
    ks = [k for k in A if k in B]
    gt = json.load(open(BASE / "gt_f1.json", encoding="utf8"))
    conf = {os.path.basename(p["page_info"]["image_path"]) for p in gt if any(e["category_type"] == "equation_isolated" for e in p["layout_dets"])}
    if x.paginas in ("paddle", "paddle_formula"):
        # por raíz: las páginas .jpg de OmniDocBench se perdían al comparar con nombre + ".png"
        hechas = {Path(f).stem for f in glob.glob(os.environ["LEGERE_PADDLE_PRED"] + "/*.md")}
        ks = [k for k in ks if Path(k).stem in hechas]
    if x.paginas in ("formula", "paddle_formula"):
        ks = [k for k in ks if k in conf]
    d = np.array([B[k] - A[k] for k in ks])
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    print(f"{x.a}->{x.b} {x.metrica} {x.paginas} n={len(ks)} A={np.mean([A[k] for k in ks]):.4f} B={np.mean([B[k] for k in ks]):.4f} "
          f"B-A={d.mean():+.4f} [{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}]")


main()

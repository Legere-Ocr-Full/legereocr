r"""IC95 pareado de dos corridas en las paginas con formula que Paddle termino, SIN las paginas de causa ajena a las
formulas en linea (idioma, pagina girada, tabla): se dan por prefijo de nombre.

    python -I -X utf8 benchmark/formulas/forlinea_resto.py A B [--metrica text_block] [--sin PREFIJO ...]
Variables: LEGERE_FORM_TMP, LEGERE_OMNIDOC, LEGERE_PADDLE_PRED (como pareado.py)."""
import argparse, glob, json, os
from pathlib import Path
import numpy as np

TMP = Path(os.environ["LEGERE_FORM_TMP"]); BASE = Path(os.environ["LEGERE_OMNIDOC"])


def por_pagina(nom, metrica):
    g = glob.glob(str(TMP / "resultados" / nom / f"*{metrica}_per_page_edit.json"))
    return json.load(open(g[0], encoding="utf8"))


ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--metrica", default="text_block")
ap.add_argument("--sin", nargs="*", default=["book_zh_CNASGL", "book_en_A.Concise", "docstructbench_llm-raw-scihub"])
x = ap.parse_args()
A, B = por_pagina(x.a, x.metrica), por_pagina(x.b, x.metrica)
gt = json.load(open(BASE / "gt_f1.json", encoding="utf8"))
conf = {os.path.basename(p["page_info"]["image_path"]) for p in gt if any(e["category_type"] == "equation_isolated" for e in p["layout_dets"])}
hechas = {Path(f).stem for f in glob.glob(os.environ["LEGERE_PADDLE_PRED"] + "/*.md")}
todas = [k for k in A if k in B and k in conf and Path(k).stem in hechas]
for etiqueta, ks in (("28 con Paddle", todas), ("sin paginas ajenas", [k for k in todas if not any(k.startswith(s) for s in x.sin)])):
    d = np.array([B[k] - A[k] for k in ks]); rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    print(f"{x.a}->{x.b} {x.metrica} {etiqueta} n={len(ks)} A={np.mean([A[k] for k in ks]):.4f} B={np.mean([B[k] for k in ks]):.4f} "
          f"B-A={d.mean():+.4f} [{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}]")

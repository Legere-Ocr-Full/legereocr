r"""Banco de página (OmniDocBench, ED de fórmula/texto/orden): FormulaNet con el Loop original frente a la variante final.

Una pasada de OCR por página; luego las fórmulas con cada variante sobre la MISMA página (copia), mismo evaluador que
``e2e_omnidoc.py``. Compara además el LaTeX leído, fórmula a fórmula.

    python -I -X utf8 benchmark\formulas\e2e_fnet.py --etiqueta fnet --datos RUTA\omnidocbench [--max-con 40 --controles 15]
(``--datos`` = carpeta con ``OmniDocBench.json`` e ``images/``; por defecto, la de ``e2e_omnidoc.BASE``.)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
sys.path.insert(0, str(RAIZ / "benchmark" / "formulas"))
import e2e_omnidoc as E   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--etiqueta", required=True)
    ap.add_argument("--datos", default=str(E.BASE))
    ap.add_argument("--max-con", type=int, default=40)
    ap.add_argument("--controles", type=int, default=15)
    ap.add_argument("--modelos", default=str(RAIZ / "modelos"))
    ap.add_argument("--salida", default=str(RAIZ / "benchmark" / "formulas" / "resultados"))
    a = ap.parse_args()
    E.BASE = BASE = Path(a.datos)
    os.environ.setdefault("LEGERE_FORMULAS_MODELO", "formulanet_m")
    import adaptador
    from legereocr import ingesta
    from legereocr.formulas import ExtractorFormulas

    gt = json.loads((BASE / "OmniDocBench.json").read_text(encoding="utf8"))
    tengo = set(os.listdir(BASE / "images"))
    pres = [p for p in gt if os.path.basename(p["page_info"]["image_path"]) in tengo]
    con = [p for p in pres if any(e["category_type"] == "equation_isolated" for e in p["layout_dets"])]
    sin = [p for p in pres if p not in con]
    paginas = sorted(con, key=lambda p: p["page_info"]["image_path"])[:a.max_con] \
        + sorted(sin, key=lambda p: p["page_info"]["image_path"])[:a.controles]
    gt_ruta = BASE / f"gt_{a.etiqueta}.json"
    gt_ruta.write_text(json.dumps(paginas, ensure_ascii=False), encoding="utf8")
    lados = ("bucle", "var")
    dest = {}
    for l in lados:
        dest[l] = BASE / "pred" / f"{a.etiqueta}_{l}"
        if dest[l].exists():
            shutil.rmtree(dest[l])
        dest[l].mkdir(parents=True)
    ext = {l: ExtractorFormulas(a.modelos) for l in lados}   # el reconocedor se carga perezoso, en el primer adjuntar
    lg = adaptador.abrir_legere("maximo")
    filas, tiempos = [], []
    try:
        for i, p in enumerate(paginas, 1):
            img = p["page_info"]["image_path"]
            (cruda,) = list(ingesta.iterar_paginas(BASE / "images" / img))
            pagina, imagen = lg._procesar_pagina(cruda, devolver_imagen=True)
            latex, t = {}, {}
            for l in lados:
                pg = copy.deepcopy(pagina)
                if l == "bucle":
                    os.environ["LEGERE_FNET_BUCLE"] = "1"
                else:
                    os.environ.pop("LEGERE_FNET_BUCLE", None)
                t0 = time.perf_counter()
                ext[l].adjuntar(pg, imagen)
                t[l] = time.perf_counter() - t0
                (dest[l] / Path(img).with_suffix(".md").name).write_text(adaptador.pagina_a_markdown(pg), encoding="utf8")
                latex[l] = [f.latex for f in pg.formulas]
            os.environ.pop("LEGERE_FNET_BUCLE", None)
            filas.append({"pagina": img, "n": len(latex["var"]),
                          "distintas": sum(x != y for x, y in zip(latex["bucle"], latex["var"])) + abs(len(latex["bucle"]) - len(latex["var"]))})
            tiempos.append({"pagina": img, **{f"seg_{l}": round(t[l], 2) for l in lados}})
            print(f"{i}/{len(paginas)} {filas[-1]['n']} fórmulas, distintas {filas[-1]['distintas']}, "
                  f"bucle {t['bucle']:.1f}s var {t['var']:.1f}s", flush=True)
    finally:
        lg.cerrar()
    res = {"paginas": len(paginas), "filas": filas, "tiempos": tiempos}
    for l in lados:
        res[l] = E._evaluar(f"{a.etiqueta}_{l}", gt_ruta, dest[l])
    Path(a.salida, f"e2e_{a.etiqueta}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("filas", "tiempos")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

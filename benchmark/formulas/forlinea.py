r"""Formulas EN LINEA (``inline_formula`` de PP-DocLayoutV3) en las 55 paginas de formulas de OmniDocBench.

Reutiliza las caches de ``descomponer.py``/``textofor.py`` (``ocr`` y ``regiones``). La evaluacion va por
``benchmark/externos/evaluador_aislado.py`` (copia propia del evaluador por corrida).

  leer     LaTeX de cada recuadro inline_formula        -> cache/latexinl_<nombre>.json (caja, latex, conf, seg)
  oraculo  LaTeX de la verdad pegado en cada recuadro   -> cache/latexinl_oraculo.json (alineado con el LaTeX leido)
  armar    Markdown (formulas en bloque + --inline <nombre|ninguno>) -> pred/<nombre>/*.md
  evaluar  evaluador aislado sobre pred/<nombre>        -> resultados/<nombre>/

    .venv\Scripts\python.exe -I -X utf8 benchmark\formulas\forlinea.py leer --modelo formulanet_m --nombre fnm
Variables: LEGERE_OMNIDOC, LEGERE_FORM_TMP, LEGERE_MODELOS, LEGERE_OMNI_EVAL, LEGERE_PY_OMNI (las de descomponer.py),
LEGERE_OMNI_SRC / LEGERE_OMNIEVAL_PY (las de evaluador_aislado.py).
"""
from __future__ import annotations

import argparse
import difflib
import json
import pickle
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import descomponer as D  # noqa: E402

import evaluador_aislado as EA  # noqa: E402  (benchmark/externos, ya en sys.path por descomponer)

INL = re.compile(r"\$([^$\n]+?)\$")


def cajas_inline(regs) -> list[tuple]:
    return sorted((r.caja for r in regs if r.clase == "inline_formula"), key=lambda c: (round(c[1] / 20), c[0]))


def etapa_leer(a):
    regs = pickle.loads((D.CACHE / "regiones.pkl").read_bytes())
    rec = D.abrir_reconocedor(a.modelo)
    salida, seg_tot, n_tot = {}, 0.0, 0
    for p in D.paginas():
        n = D.nombre(p)
        img = D.imagen(p)
        filas = []
        for c in cajas_inline(regs[n]):
            if c[2] - c[0] < 6 or c[3] - c[1] < 6:
                continue
            t = time.perf_counter()
            latex, conf = rec.reconocer(D.recortar(img, c, a.margen, a.margen_px))
            s = time.perf_counter() - t
            seg_tot += s
            n_tot += 1
            filas.append({"caja": [float(v) for v in c], "latex": latex, "conf": round(conf, 4), "seg": round(s, 3)})
        salida[n] = filas
        print(n[:30], len(filas), flush=True)
    (D.CACHE / f"latexinl_{a.nombre}.json").write_text(json.dumps(salida, ensure_ascii=False), encoding="utf8")
    print(f"cajas {n_tot}  segundos {seg_tot:.1f}  ({seg_tot / max(n_tot, 1):.3f} s/caja, con carga)")


def _costo(leido: str, gt: str) -> float:
    a = re.sub(r"[\s\\{}]", "", leido)
    b = re.sub(r"[\s\\{}]", "", gt)
    if not a and not b:
        return 0.0
    return 1.0 - difflib.SequenceMatcher(None, a, b).ratio()


def alinear(leidos: list[str], verdad: list[str], salto: float = 0.85) -> list[int | None]:
    """Alineacion monotona (DP) de recuadros con tramos ``$..$`` de la verdad; None = recuadro sin tramo."""
    n, m = len(leidos), len(verdad)
    inf = 1e18
    c = [[inf] * (m + 1) for _ in range(n + 1)]
    h = [[None] * (m + 1) for _ in range(n + 1)]
    c[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if c[i][j] >= inf:
                continue
            if i < n and c[i][j] + salto < c[i + 1][j]:
                c[i + 1][j], h[i + 1][j] = c[i][j] + salto, (i, j, None)
            if j < m and c[i][j] + salto < c[i][j + 1]:
                c[i][j + 1], h[i][j + 1] = c[i][j] + salto, (i, j, "sv")
            if i < n and j < m:
                v = c[i][j] + _costo(leidos[i], verdad[j])
                if v < c[i + 1][j + 1]:
                    c[i + 1][j + 1], h[i + 1][j + 1] = v, (i, j, j)
    res: list[int | None] = [None] * n
    i, j = n, m
    while (i, j) != (0, 0):
        pi, pj, tag = h[i][j]
        if tag is not None and tag != "sv":
            res[pi] = tag
        i, j = pi, pj
    return res


def etapa_oraculo(a):
    regs = pickle.loads((D.CACHE / "regiones.pkl").read_bytes())
    leido = json.loads((D.CACHE / f"latexinl_{a.latex}.json").read_text(encoding="utf8"))
    salida, n_caja, n_asig, n_span = {}, 0, 0, 0
    for p in D.paginas():
        n = D.nombre(p)
        filas = leido[n]
        bloques = [(D._a_corregida(p, D.caja_poly(e)), e["text"]) for e in p["layout_dets"]
                   if e["category_type"] in ("text_block", "title", "footnote", "abstract", "reference")
                   and "$" in (e.get("text") or "")]
        for _, t in bloques:
            n_span += len(INL.findall(t))
        por_bloque: dict[int, list[int]] = {}
        for k, f in enumerate(filas):
            c = f["caja"]
            cx, cy = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
            mejor = None
            for b, (caja, _) in enumerate(bloques):
                if caja[0] <= cx <= caja[2] and caja[1] <= cy <= caja[3]:
                    ar = (caja[2] - caja[0]) * (caja[3] - caja[1])
                    if mejor is None or ar < mejor[0]:
                        mejor = (ar, b)
            if mejor:
                por_bloque.setdefault(mejor[1], []).append(k)
        nuevas = [dict(f, latex="") for f in filas]
        for b, ks in por_bloque.items():
            ks.sort(key=lambda k: (round((filas[k]["caja"][1] + filas[k]["caja"][3]) / 2 / 25), filas[k]["caja"][0]))
            spans = INL.findall(bloques[b][1])
            for k, s in zip(ks, alinear([filas[k]["latex"] for k in ks], spans)):
                if s is not None:
                    nuevas[k]["latex"] = spans[s]
                    n_asig += 1
        n_caja += len(filas)
        salida[n] = nuevas
    (D.CACHE / "latexinl_oraculo.json").write_text(json.dumps(salida, ensure_ascii=False), encoding="utf8")
    print(f"recuadros {n_caja}, tramos $..$ en la verdad {n_span}, recuadros con tramo asignado {n_asig}")


def etapa_armar(a):
    from adaptador import _desescapar
    from legereocr.salidas.markdown import OpcionesMd, markdown_pagina
    from legereocr.salidas.md_regiones import ConfigRegiones
    from legereocr.tipos import Formula
    det = json.loads((D.CACHE / "detecciones.json").read_text(encoding="utf8"))
    regs = pickle.loads((D.CACHE / "regiones.pkl").read_bytes())
    inl = (json.loads((D.CACHE / f"latexinl_{a.inline}.json").read_text(encoding="utf8"))
           if a.inline != "ninguno" else {})
    destino = D.TMP / "pred" / a.nombre
    if destino.exists():
        shutil.rmtree(destino)
    destino.mkdir(parents=True)
    op = OpcionesMd(regiones=ConfigRegiones())
    for p in D.paginas():
        n = D.nombre(p)
        pagina = pickle.loads((D.CACHE / "pagina" / (n + ".pkl")).read_bytes())
        fs = D.latex_de(a.latex, p, det)
        pagina.formulas = [Formula(latex=f["latex"], caja=tuple(f["caja"]), confianza=f["conf"])
                           for f in fs if f["latex"]]
        pagina.regiones = regs[n]
        pagina.formulas_linea = [Formula(latex=f["latex"], caja=tuple(f["caja"]), confianza=f["conf"],
                                         origen="inline_formula")
                                 for f in inl.get(n, []) if f["latex"] and f["conf"] >= a.conf_min]
        md = _desescapar(markdown_pagina(pagina, op)).strip() + "\n"
        (destino / (Path(n).with_suffix(".md").name)).write_text(md, encoding="utf8")
    print("armado", destino)


def evaluar(nom: str, pred: Path | None = None) -> dict:
    """Evaluador aislado (copia propia por corrida); deja ``resultados/<nom>``."""
    pred = pred or (D.TMP / "pred" / nom)
    unica = EA.carpeta_pred_unica(D.TMP / "pred_eval", nom)
    if unica.exists():
        shutil.rmtree(unica)
    shutil.copytree(pred, unica)
    cfg = D._config(Path("{GT}"), Path("{PRED}"), False)
    gt = json.loads((D.BASE / "gt_f1.json").read_text(encoding="utf8"))
    try:
        return EA.correr(cfg, unica, gt, destino=D.TMP / "resultados" / nom)
    finally:
        shutil.rmtree(unica, ignore_errors=True)


def etapa_evaluar(a):
    for nom in a.nombres:
        m = evaluar(nom, Path(a.pred) / nom if a.pred else None)
        print(nom, "texto", round(m["text_block"]["all"]["Edit_dist"]["ALL_page_avg"], 4),
              "orden", round(m["reading_order"]["all"]["Edit_dist"]["ALL_page_avg"], 4),
              "formula", round(m["display_formula"]["all"]["Edit_dist"]["ALL_page_avg"], 4), flush=True)


def main():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("leer")
    r.add_argument("--modelo", default="formulanet_m")
    r.add_argument("--margen", type=float, default=0.03)
    r.add_argument("--margen-px", type=int, default=0)
    r.add_argument("--nombre", required=True)
    r.set_defaults(f=etapa_leer)
    r = s.add_parser("oraculo")
    r.add_argument("--latex", default="fnm", help="lectura usada para alinear recuadros con la verdad")
    r.set_defaults(f=etapa_oraculo)
    r = s.add_parser("armar")
    r.add_argument("--nombre", required=True)
    r.add_argument("--latex", default="V304_p2t", help="formulas en bloque (cache de descomponer.py)")
    r.add_argument("--inline", default="ninguno")
    r.add_argument("--conf-min", type=float, default=0.0)
    r.set_defaults(f=etapa_armar)
    r = s.add_parser("evaluar")
    r.add_argument("nombres", nargs="+")
    r.add_argument("--pred", default="", help="carpeta que contiene pred/<nombre> (defecto: la propia)")
    r.set_defaults(f=etapa_evaluar)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()

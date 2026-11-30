"""B.4: párrafos y desguionado en OmniDocBench, Legere y Paddle en el mismo arnés.

    python -I -X utf8 benchmark/sindato/parrafos.py f1 --particion prueba
    python -I -X utf8 benchmark/sindato/parrafos.py desguion --particion prueba
    python -I -X utf8 benchmark/sindato/parrafos.py oraculo --particion ajuste

Entorno: ver ``omni.py`` (+ ``LEGERE_MD_CACHE=_v3``; ``LEGERE_PADDLE_MD`` = carpeta con los .md de Paddle).
Solo cifras agregadas; sin texto de documentos.

Métrica de párrafos: un párrafo predicho «acierta» a un bloque de texto de la verdad si el coeficiente de Dice de sus
multiconjuntos de palabras es >= 0.8 (asignación voraz uno a uno). Los errores de corte se clasifican por bloque:
``partido`` (sus palabras caen en 2+ párrafos predichos: corte de más), ``unido`` (cae en un párrafo con palabras de
otros bloques: corte de menos), ``perdido``.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "benchmark" / "markdown"))
import omni  # noqa: E402
import analizar  # noqa: E402

TEXTO_VERDAD = {"text_block", "title", "reference", "code_txt"}
TEXTO_TODO = TEXTO_VERDAD | {"figure_caption", "table_caption", "figure_footnote", "table_footnote", "equation_caption",
                             "page_footnote", "header", "footer", "page_number", "code_txt_caption"}
_PALABRA = re.compile(r"[a-z0-9]+")


def palabras(t: str) -> list[str]:
    t = re.sub(r"\$\$.*?\$\$", " ", t, flags=re.S)
    t = re.sub(r"\$[^$]*\$", " ", t)
    return _PALABRA.findall(t.lower())


def parrafos_md(md: str) -> list[list[str]]:
    md = re.sub(r"<table.*?</table>", "\n\n", md, flags=re.S | re.I)
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "\n\n", md)
    md = re.sub(r"<[^>]+>", " ", md)
    salida = []
    for p in re.split(r"\n\s*\n", md):
        w = palabras(re.sub(r"^[#>*\-\s]+", "", p))
        if w:
            salida.append(w)
    return salida


def bloques_verdad(pagina_gt: dict, categorias) -> list[list[str]]:
    dets = sorted((d for d in pagina_gt["layout_dets"] if d["category_type"] in categorias and d.get("text")),
                  key=lambda d: (d.get("order") is None, d.get("order") or 0))
    return [w for w in (palabras(d["text"]) for d in dets) if w]


def _dice(a: Counter, b: Counter) -> float:
    s = sum((a & b).values())
    return 2 * s / max(1, sum(a.values()) + sum(b.values()))


def evaluar_pagina(pred: list[list[str]], gt_texto: list[list[str]], gt_todo: list[list[str]]) -> dict:
    """Aciertos exactos y clasificación de errores de corte de los bloques de texto de la verdad."""
    cp = [Counter(p) for p in pred]
    cg = [Counter(g) for g in gt_texto]
    ct = [Counter(g) for g in gt_todo]
    pares = sorted(((_dice(cg[i], cp[j]), i, j) for i in range(len(cg)) for j in range(len(cp))), reverse=True)
    usado_g, usado_p, acierto = set(), set(), 0
    for s, i, j in pares:
        if s < 0.8:
            break
        if i in usado_g or j in usado_p:
            continue
        usado_g.add(i); usado_p.add(j); acierto += 1
    # precisión contra TODO lo textual de la verdad (pies, leyendas...)
    usado_t, usado_pp, acierto_p = set(), set(), 0
    for s, i, j in sorted(((_dice(ct[i], cp[j]), i, j) for i in range(len(ct)) for j in range(len(cp))), reverse=True):
        if s < 0.8:
            break
        if i in usado_t or j in usado_pp:
            continue
        usado_t.add(i); usado_pp.add(j); acierto_p += 1
    clases = Counter()
    for i, g in enumerate(cg):
        if i in usado_g:
            clases["exacto"] += 1
            continue
        n = sum(g.values())
        if n < 4:
            clases["corto"] += 1
            continue
        cubren = [(sum((g & p).values()) / n, sum((g & p).values()) / max(1, sum(p.values()))) for p in cp]
        S = [(c, pu) for c, pu in cubren if c >= 0.2]
        if sum(c for c, _ in S) < 0.5:
            clases["perdido"] += 1
        elif len(S) >= 2:
            clases["partido"] += 1
        elif S[0][1] < 0.8:
            clases["unido"] += 1
        else:
            clases["otro"] += 1
    return {"pred": len(pred), "gt": len(cg), "gt_todo": len(ct), "acierto_r": acierto, "acierto_p": acierto_p,
            **{f"c_{k}": v for k, v in clases.items()}}


def _f1(a: dict) -> float:
    p = a["acierto_p"] / max(1, a["pred"])
    r = a["acierto_r"] / max(1, a["gt"])
    return 2 * p * r / max(1e-9, p + r)


def _agregar(filas: list[dict]) -> dict:
    t = Counter()
    for f in filas:
        t.update(f)
    p = t["acierto_p"] / max(1, t["pred"])
    r = t["acierto_r"] / max(1, t["gt"])
    return {"paginas": len(filas), "parrafos_pred": t["pred"], "bloques_gt": t["gt"], "P": round(p, 3), "R": round(r, 3),
            "F1": round(2 * p * r / max(1e-9, p + r), 3),
            "partido": t["c_partido"], "unido": t["c_unido"], "perdido": t["c_perdido"], "otro": t["c_otro"]}


def _boot(a: list[float], b: list[float], n: int = 5000) -> tuple[float, float, float]:
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(5)
    m = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), m[int(0.025 * n)], m[int(0.975 * n)]


def motores_md(particion: str, nombres: list[str]) -> dict[str, dict[str, str]]:
    """Markdown por motor y página: Legere (regiones V3, defecto) y Paddle (PP-StructureV3)."""
    import variantes as var
    carpeta = Path(os.environ.get("LEGERE_PADDLE_MD") or analizar.BASE / "pred" / "paddle_md")
    leg, pad = {}, {}
    for n in nombres:
        leg[n] = var.reg_base(analizar.cargar(n)["pagina"], n)
        f = carpeta / (Path(n).stem + ".md")
        pad[n] = f.read_text(encoding="utf8") if f.exists() else ""
    return {"legere": leg, "paddle": pad}


def f1(particion: str) -> dict:
    datos = Path(os.environ["LEGERE_OMNI_DATOS"])
    gt = {p["page_info"]["image_path"]: p for p in json.loads((datos / "OmniDocBench.json").read_text(encoding="utf8"))}
    nombres = analizar.paginas_locales(particion)
    md = motores_md(particion, nombres)
    out, por_pagina = {}, {}
    for motor, mds in md.items():
        filas = [evaluar_pagina(parrafos_md(mds[n]), bloques_verdad(gt[n], TEXTO_VERDAD), bloques_verdad(gt[n], TEXTO_TODO))
                 for n in nombres]
        out[motor] = _agregar(filas)
        por_pagina[motor] = [_f1(f) for f in filas]
    m, lo, hi = _boot(por_pagina["paddle"], por_pagina["legere"])
    out["legere_menos_paddle_F1_por_pagina"] = [round(m, 4), round(lo, 4), round(hi, 4)]
    return out


# ---------------------------------------------------------------- desguionado
_FIN_GUION = re.compile(r"([A-Za-z]{2,})[-­‐‑]$")
_INI_PAL = re.compile(r"^([A-Za-z]+)")


def candidatos(pagina, gt_p) -> list[tuple[str, str, str]]:
    """(a, b, verdad) de cada salto de línea con guion en un MISMO bloque de la verdad; verdad = unir | guion | None."""
    from sindato_util import smallest_block
    pi = gt_p["page_info"]
    fx, fy = pi["width"] / pagina.ancho, pi["height"] / pagina.alto
    cajas = []
    for d in gt_p["layout_dets"]:
        if d.get("poly") and d["category_type"] in TEXTO_VERDAD:
            xs, ys = d["poly"][0::2], d["poly"][1::2]
            cajas.append((id(d), (min(xs), min(ys), max(xs), max(ys)), d))
    ls = pagina.lineas
    res = []
    for l1, l2 in zip(ls, ls[1:]):
        m1 = _FIN_GUION.search(l1.texto.strip())
        m2 = _INI_PAL.match(l2.texto.strip())
        if not (m1 and m2):
            continue
        c1 = smallest_block(((l1.caja[0] + l1.caja[2]) / 2 * fx, (l1.caja[1] + l1.caja[3]) / 2 * fy), cajas)
        c2 = smallest_block(((l2.caja[0] + l2.caja[2]) / 2 * fx, (l2.caja[1] + l2.caja[3]) / 2 * fy), cajas)
        if c1 is None or c1 is not c2:
            continue
        a, b = m1.group(1).lower(), m2.group(1).lower()
        txt = re.sub(r"\s+", " ", c1["text"].lower())
        if re.search(rf"\b{re.escape(a + b)}\b", txt):
            res.append((a, b, "unir"))
        elif re.search(rf"\b{re.escape(a)}-\s?{re.escape(b)}", txt):
            res.append((a, b, "guion"))
    return res


def desguion(particion: str) -> dict:
    datos = Path(os.environ["LEGERE_OMNI_DATOS"])
    gt = {p["page_info"]["image_path"]: p for p in json.loads((datos / "OmniDocBench.json").read_text(encoding="utf8"))}
    nombres = analizar.paginas_locales(particion)
    md = motores_md(particion, nombres)
    cuenta = {m: Counter() for m in md}
    total = Counter()
    for n in nombres:
        pg = analizar.cargar(n)["pagina"]
        cs = candidatos(pg, gt[n])
        for a, b, v in cs:
            total[v] += 1
            for motor, mds in md.items():
                t = re.sub(r"\s+", " ", mds[n].lower())
                unido = re.search(rf"\b{re.escape(a + b)}\b", t)
                guion = re.search(rf"\b{re.escape(a)}[-­‐‑]\s?{re.escape(b)}", t)
                suelto = re.search(rf"\b{re.escape(a)} {re.escape(b)}\b", t)
                estado = "unido" if unido else ("guion" if guion else ("suelto" if suelto else "ausente"))
                cuenta[motor][(v, estado)] += 1
    out = {"candidatos": dict(total)}
    for motor, c in cuenta.items():
        out[motor] = {f"{v}->{e}": k for (v, e), k in sorted(c.items())}
    return out


# ---------------------------------------------------------------- oráculo
def oraculo_md(pagina, gt_p, completo: bool) -> str:
    """Un párrafo por región de texto de la verdad (orden de la verdad) con las líneas de Legere dentro.

    ``completo``: además emite como párrafos lo que cae en regiones NO textuales de la verdad (fórmula, figura, tabla,
    máscara) y las líneas huérfanas, como hace el Markdown por regiones de V3 (que conserva ese texto).
    """
    from sindato_util import smallest_block
    pi = gt_p["page_info"]
    fx, fy = pi["width"] / pagina.ancho, pi["height"] / pagina.alto
    dets = [d for d in gt_p["layout_dets"] if d.get("poly")]
    dets.sort(key=lambda d: (d.get("order") is None, d.get("order") or 0))
    cajas = []
    for d in dets:
        xs, ys = d["poly"][0::2], d["poly"][1::2]
        cajas.append((id(d), (min(xs), min(ys), max(xs), max(ys)), d))
    cubos: dict[int, list[str]] = {}
    huerfanas = []
    for l in pagina.lineas:
        c = smallest_block(((l.caja[0] + l.caja[2]) / 2 * fx, (l.caja[1] + l.caja[3]) / 2 * fy), cajas)
        if c is None:
            huerfanas.append(l.texto)
            continue
        cat = c["category_type"]
        if not completo and cat not in TEXTO_TODO | {"text_mask"}:
            continue
        cubos.setdefault(id(c), []).append(l.texto)
    partes = ["\n".join([" ".join(cubos[i])]) for i, _, _ in cajas if i in cubos]
    if completo:
        partes += [" ".join(huerfanas)] if huerfanas else []
    return "\n\n".join(partes) + "\n"


def oraculo(particion: str) -> dict:
    import variantes as var
    datos = Path(os.environ["LEGERE_OMNI_DATOS"])
    gt = {p["page_info"]["image_path"]: p for p in json.loads((datos / "OmniDocBench.json").read_text(encoding="utf8"))}
    nombres = analizar.paginas_locales(particion)
    tr = omni.trabajo()
    res = {}
    for etiqueta in ("v3_base", "or_estricto", "or_completo"):
        d = tr / "pred" / f"{etiqueta}_{particion[:2]}"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for n in nombres:
            pg = analizar.cargar(n)["pagina"]
            if etiqueta == "v3_base":
                md = var.reg_base(pg, n)
            else:
                md = oraculo_md(pg, gt[n], etiqueta == "or_completo")
            (d / (Path(n).stem + ".md")).write_text(md, encoding="utf8")
        r = omni.evaluar(f"par_{etiqueta}_{particion}", d, nombres)
        res[etiqueta] = r
        print(f"{etiqueta:<12} {particion} texto={r['texto']:.4f} orden={r['orden']:.4f}", flush=True)
    for e in ("or_estricto", "or_completo"):
        m, lo, hi = omni.bootstrap_pareado(res["v3_base"]["texto_pagina"], res[e]["texto_pagina"])
        print(f"  {e} - v3_base (texto): {m:+.4f} IC95 [{lo:+.4f}, {hi:+.4f}]")
    return {k: {"texto": v["texto"], "orden": v["orden"]} for k, v in res.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["f1", "desguion", "oraculo"])
    ap.add_argument("--particion", choices=["ajuste", "prueba"], required=True)
    a = ap.parse_args()
    r = {"f1": f1, "desguion": desguion, "oraculo": oraculo}[a.modo](a.particion)
    print(json.dumps(r, indent=1, ensure_ascii=False))
    (AQUI / "resultados").mkdir(exist_ok=True)
    (AQUI / "resultados" / f"parrafos_{a.modo}_{a.particion}.json").write_text(json.dumps(r, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()

"""Brecha de texto frente a Paddle en OmniDocBench: descompone, por causa y con número, la diferencia de texto.

Dos pasos (dos venvs, porque el evaluador y Legere no comparten dependencias):

    # 1) con el venv del repo: vuelca las líneas de Legere (cajas y texto) del caché de analizar.py
    .venv\\Scripts\\python.exe -I -X utf8 benchmark\\markdown\\brecha.py exportar --particion prueba
    # 2) con el venv del evaluador: une los resultados por bloque del evaluador con el GT y las líneas
    <venv-omnidoc>\\Scripts\\python.exe -X utf8 benchmark\\markdown\\brecha.py descomponer ^
        --legere md_legere_p_prosa_tit_prueba --paddle md_paddle_prueba --particion prueba

Solo imprime y guarda cifras agregadas (``resultados/brecha_*.json``); nunca texto de documentos.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import re
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
BASE = RAIZ / "benchmark" / "externos" / "datos" / "omnidocbench"
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uff00-\uffef]")


def _lineas_json(particion: str) -> Path:
    return BASE / "cache_md" / f"lineas_{particion}.json"


def exportar(particion: str) -> None:
    sys.path.insert(0, str(AQUI))
    import analizar
    salida = {}
    for n in analizar.paginas_locales(particion):
        pg = analizar.cargar(n)["pagina"]
        t = pg.transformacion
        salida[n] = {
            "ancho": pg.ancho, "alto": pg.alto, "rot": t.rotacion, "esc": t.escala, "deskew": t.deskew_grados,
            "lineas": [[l.texto, *map(float, l.caja), float(l.confianza)] for l in pg.lineas],
        }
    _lineas_json(particion).write_text(json.dumps(salida, ensure_ascii=False), encoding="utf8")
    print("páginas", len(salida))


# ---------------------------------------------------------------- descomposición (venv del evaluador)
def _cargar(carpeta: str, que: str = "text_block"):
    d = BASE / "resultados" / carpeta
    return json.loads(next(d.glob(f"*{que}_result.json")).read_text(encoding="utf8"))


def descomponer(a) -> None:
    import Levenshtein
    sys.path.insert(0, str(Path(os.environ.get("LEGERE_OMNI_SRC") or Path((os.environ.get("LEGERE_EXT_ENTORNOS") or sys.exit("Falta la variable de entorno LEGERE_EXT_ENTORNOS (carpeta con omnieval_src)."))) / "omnieval_src") / "src"))   # solo lectura (importa normalized_text)
    from core.preprocess.data_preprocess import normalized_text

    gt = {p["page_info"]["image_path"]: p for p in json.loads((BASE / "OmniDocBench.json").read_text(encoding="utf8"))}
    lin = json.loads(_lineas_json(a.particion).read_text(encoding="utf8"))
    L, P = _cargar(a.legere), _cargar(a.paddle)

    def bloques(img):
        return {d["order"]: d for d in gt[img]["layout_dets"] if d.get("order") is not None}

    def region_texto(img, d):
        """Texto que Legere leyó dentro de la caja del bloque GT (sin pasar por el ensamblado del Markdown)."""
        pol = d["poly"]
        x0, x1, y0, y1 = min(pol[0::2]), max(pol[0::2]), min(pol[1::2]), max(pol[1::2])
        e = lin.get(img)
        if not e:
            return "", 0.0
        dentro, area_cub = [], 0.0
        pi = gt[img]["page_info"]
        fx, fy = pi["width"] / max(1, e["ancho"]), pi["height"] / max(1, e["alto"])   # corregida -> coordenadas del GT
        for t, lx0, ly0, lx1, ly1, _c in e["lineas"]:
            lx0, lx1, ly0, ly1 = lx0 * fx, lx1 * fx, ly0 * fy, ly1 * fy
            ix = max(0.0, min(x1, lx1) - max(x0, lx0))
            iy = max(0.0, min(y1, ly1) - max(y0, ly0))
            al = max(1.0, (lx1 - lx0) * (ly1 - ly0))
            if ix * iy / al >= 0.5:
                dentro.append(((ly0 + ly1) / 2, lx0, t))
                area_cub += ix * iy
        dentro.sort()
        return " ".join(t for *_, t in dentro), area_cub / max(1.0, (x1 - x0) * (y1 - y0))

    def clasificar(img, idxs):
        """Causa estructural del bloque, por prioridad; ``None`` si es texto latino normal."""
        bs = bloques(img)
        ds = [bs[i] for i in idxs if i in bs]
        txt = " ".join(d.get("text", "") for d in ds)
        e = lin.get(img, {})
        if CJK.search(txt):
            return "chino", ds
        if e.get("rot") or abs(e.get("deskew", 0)) > 2:
            return "pagina_girada", ds
        for d in ds:
            pol = d["poly"]
            w, h = max(pol[0::2]) - min(pol[0::2]), max(pol[1::2]) - min(pol[1::2])
            if len(d.get("text", "")) > 12 and h > 1.5 * w:
                return "texto_vertical", ds
        if "$" in txt or "\\(" in txt:
            return "formula_en_linea", ds
        return None, ds

    def por_causa(res, motor):
        pag, out, det = {}, {}, {}
        for r in res:
            img = r["img_id"]
            pag.setdefault(img, {"U": 0, "E": 0})
            pag[img]["U"] += r["upper_len"]
            pag[img]["E"] += r["Edit_num"]
        for r in res:
            img = r["img_id"]
            causa, ds = clasificar(img, r["gt_idx"])
            e = r["Edit_num"]
            extra = {}
            if causa is None and motor == "legere":
                partes = [region_texto(img, d) for d in ds]
                reg = " ".join(p[0] for p in partes)
                ng = r["norm_gt"] or r["gt"]
                e_reg = Levenshtein.distance(normalized_text(reg), ng)
                altura = 0.0
                if ds:
                    pol = ds[0]["poly"]
                    nl = max(1, round(len(ds[0].get("text", "")) / 70))
                    altura = (max(pol[1::2]) - min(pol[1::2])) / nl
                extra = {"cob": min((p[1] for p in partes), default=0.0), "e_reg": e_reg,
                         "len_gt": len(ng), "altura": altura}
            det.setdefault(img, []).append((causa, e, extra))
            out.setdefault(img, {})
            out[img][causa or "latino"] = out[img].get(causa or "latino", 0) + e
        return pag, out, det

    pL, cL, dL = por_causa(L, "legere")
    pP, cP, _ = por_causa(P, "paddle")
    imgs = sorted(set(pL) & set(pP))
    n = len(imgs)
    gapL = sum(pL[i]["E"] / pL[i]["U"] for i in imgs) / n
    gapP = sum(pP[i]["E"] / pP[i]["U"] for i in imgs) / n
    causas = sorted({c for i in imgs for c in list(cL.get(i, {})) + list(cP.get(i, {}))})
    tabla = {}
    for c in causas:
        l = sum(cL.get(i, {}).get(c, 0) / pL[i]["U"] for i in imgs) / n
        p = sum(cP.get(i, {}).get(c, 0) / pP[i]["U"] for i in imgs) / n
        tabla[c] = {"legere": round(l, 4), "paddle": round(p, 4), "brecha": round(l - p, 4)}
    print(f"páginas comunes {n}; texto Legere {gapL:.4f} Paddle {gapP:.4f} brecha {gapL - gapP:.4f}")
    for c, v in tabla.items():
        print(f"  {c:<18} L {v['legere']:.4f} P {v['paddle']:.4f} brecha {v['brecha']:+.4f}")

    # tipos de error de caracter (aporte a la brecha, mismas unidades que arriba), por clase del caracter del GT
    def tipos(res, pag):
        t = {}
        for r in res:
            if r["img_id"] not in imgs or CJK.search(r["norm_gt"] or ""):
                continue
            U = pag[r["img_id"]]["U"]
            g, pr = r["norm_gt"] or "", r["norm_pred"] or ""
            cz = clasificar(r["img_id"], r["gt_idx"])[0] or "latino"
            for op, i1, i2, j1, j2 in Levenshtein.opcodes(g, pr):
                if op == "equal":
                    continue
                if op == "insert":
                    clase, n_ = "sobra", j2 - j1
                else:
                    seg = g[i1:i2]
                    cl = "no_ascii" if any(ord(c) > 127 for c in seg) else ("alnum" if any(c.isalnum() for c in seg) else "simbolo")
                    clase = ("falta_" if op == "delete" else "cambia_") + cl
                    n_ = max(i2 - i1, j2 - j1)
                t[cz + ":" + clase] = t.get(cz + ":" + clase, 0.0) + n_ / U / n
        return t
    tL, tP = tipos(L, pL), tipos(P, pP)
    print("tipos de error [Legere, Paddle, brecha]:")
    tip = {}
    for k in sorted(set(tL) | set(tP)):
        tip[k] = [round(tL.get(k, 0), 4), round(tP.get(k, 0), 4), round(tL.get(k, 0) - tP.get(k, 0), 4)]
        print(f"  {k:<18} {tip[k]}")

    cat = {"sin_detectar": 0.0, "reconocimiento": 0.0, "ensamblado": 0.0}
    dens = {}
    for i in imgs:
        U = pL[i]["U"]
        for causa, e, x in dL[i]:
            if causa is not None or not x:
                continue
            if x["cob"] < a.umbral_cob:
                cat["sin_detectar"] += e / U / n
                continue
            e_rec = min(e, x["e_reg"])
            cat["reconocimiento"] += e_rec / U / n
            cat["ensamblado"] += (e - e_rec) / U / n
            b = "<14px" if 0 < x["altura"] < 14 else ("14-20px" if x["altura"] < 20 else ">=20px")
            dens.setdefault(b, [0.0, 0.0])
            dens[b][0] += e_rec / U / n
            dens[b][1] += x["len_gt"]
    cat = {k: round(v, 4) for k, v in cat.items()}
    dens = {k: [round(v[0], 4), int(v[1])] for k, v in dens.items()}
    print("latino de Legere desglosado (fracción del texto total):", cat)
    print("reconocimiento por altura de línea [aporte, caracteres GT]:", dens)
    salida = {"particion": a.particion, "paginas": n, "legere": round(gapL, 4), "paddle": round(gapP, 4),
              "por_causa": tabla, "tipos_error": tip, "latino_legere": cat, "reconocimiento_por_altura": dens}
    (AQUI / "resultados" / f"brecha_{a.particion}.json").write_text(json.dumps(salida, indent=1), encoding="utf8")


def lineas(a) -> None:
    """Caracteres que cada motor emite por clase de región del GT (¿lee texto donde el GT no espera texto?)."""
    gt = {p["page_info"]["image_path"]: p for p in json.loads((BASE / "OmniDocBench.json").read_text(encoding="utf8"))}
    lin = json.loads(_lineas_json(a.particion).read_text(encoding="utf8"))
    pad = json.loads((BASE / "cache_md" / f"paddle_lineas_{a.particion}.json").read_text(encoding="utf8"))
    texto = {"text_block", "title", "code_txt", "code_txt_caption", "reference", "code_algorithm",
             "code_algorithm_caption"}
    ignora = {"figure_caption", "figure_footnote", "table_caption", "table_footnote", "equation_caption", "header",
              "footer", "page_footnote", "page_number"}

    def clase(img, cx, cy):
        mejor, area_m = "fuera", 1e18
        for d in gt[img]["layout_dets"]:
            pol = d["poly"]
            x0, x1, y0, y1 = min(pol[0::2]), max(pol[0::2]), min(pol[1::2]), max(pol[1::2])
            if x0 <= cx <= x1 and y0 <= cy <= y1 and (x1 - x0) * (y1 - y0) < area_m:
                c = d["category_type"]
                mejor = ("texto" if c in texto else "ignorada(pie/leyenda)" if c in ignora else
                         "tabla" if c == "table" else "figura" if c == "figure" else
                         "formula" if c.startswith("equation") else "abandon" if c == "abandon" else c)
                area_m = (x1 - x0) * (y1 - y0)
        return mejor

    def toks(t):
        return re.findall(r"[A-Za-z0-9]+", re.sub(r"\$[^$]*\$", " ", t).lower())

    def vocab(img):
        v = set()
        for d in gt[img]["layout_dets"]:
            v.update(toks(" ".join(str(d.get(k) or "") for k in ("text", "html", "latex"))))
        return v

    res = {"legere": {}, "paddle": {}}
    fuera_vocab = {"legere": {}, "paddle": {}}   # palabras que no aparecen en ningún texto del GT de la página
    imgs = [i for i in lin if i in pad]
    for img in imgs:
        pi = gt[img]["page_info"]
        e = lin[img]
        voc = vocab(img)
        fx, fy = pi["width"] / max(1, e["ancho"]), pi["height"] / max(1, e["alto"])
        for t, x0, y0, x1, y1, _c in e["lineas"]:
            k = clase(img, (x0 + x1) / 2 * fx, (y0 + y1) / 2 * fy)
            res["legere"][k] = res["legere"].get(k, 0) + len(t)
            fuera_vocab["legere"][k] = fuera_vocab["legere"].get(k, 0) + sum(w not in voc for w in toks(t))
        q = pad[img]
        for t, (x0, y0, x1, y1) in zip(q["textos"], q["cajas"]):
            k = clase(img, (x0 + x1) / 2, (y0 + y1) / 2)
            res["paddle"][k] = res["paddle"].get(k, 0) + len(t)
            fuera_vocab["paddle"][k] = fuera_vocab["paddle"].get(k, 0) + sum(w not in voc for w in toks(t))
    gtc = {}
    for img in imgs:
        for d in gt[img]["layout_dets"]:
            if d["category_type"] in texto:
                gtc["texto"] = gtc.get("texto", 0) + len(d.get("text", ""))
    print("páginas", len(imgs), "| caracteres GT de texto", gtc.get("texto"))
    for k in sorted(set(res["legere"]) | set(res["paddle"])):
        print(f"  {k:<24} chars L {res['legere'].get(k, 0):>7} P {res['paddle'].get(k, 0):>7} | palabras fuera de vocabulario GT"
              f" L {fuera_vocab['legere'].get(k, 0):>6} P {fuera_vocab['paddle'].get(k, 0):>6}")
    (AQUI / "resultados" / f"brecha_lineas_{a.particion}.json").write_text(
        json.dumps({"paginas": len(imgs), "gt_texto": gtc.get("texto"), "chars": res, "palabras_fuera_vocab": fuera_vocab}, indent=1), encoding="utf8")


def _ligera(t: str) -> str:
    """Normalización rápida para el oráculo: sin fórmulas en línea ni marcas, solo letras y cifras en minúscula."""
    return re.sub(r"[\W_]+", "", re.sub(r"\$[^$]*\$", " ", t)).lower()


def oraculo(a) -> None:
    """Texto por bloque del GT con SEGMENTACIÓN IDEAL: cada bloque se busca (recall de 4-gramas de caracteres) en el texto de la página.

    Separa el error de lectura (OCR) del de ensamblado (párrafos, orden, qué texto cae en qué bloque): el
    puntaje del evaluador mezcla los dos; este solo mide si el texto del bloque aparece en la salida.
    """
    nucleo = {"text_block", "title", "code_txt", "reference"}
    gt = {p["page_info"]["image_path"]: p for p in json.loads((BASE / "OmniDocBench.json").read_text(encoding="utf8"))}
    carpetas = {"legere": Path(a.md_legere), "paddle": Path(a.md_paddle)}
    medias = {}
    por_pagina = {}
    paginas_particion = lin_paginas(a.particion)
    for motor, carpeta in carpetas.items():
        vals = {}
        for img in gt:
            f = carpeta / (Path(img).stem + ".md")
            if not f.exists() or not (carpetas["legere"] / (Path(img).stem + ".md")).exists():
                continue
            if a.particion and img not in paginas_particion:
                continue
            md = re.sub(r"<[^>]+>", " ", f.read_text(encoding="utf8"))
            pagina_txt = _ligera(md)
            pagina_gramas = Counter(pagina_txt[k:k + 4] for k in range(max(1, len(pagina_txt) - 3)))
            tot = err = 0.0
            for d in gt[img]["layout_dets"]:
                if d["category_type"] not in nucleo:
                    continue
                g = _ligera(d.get("text", "") or "")
                if len(g) < 10 or CJK.search(g):
                    continue
                tot += len(g)
                gram = Counter(g[k:k + 4] for k in range(max(1, len(g) - 3)))
                halla = sum((gram & pagina_gramas).values())
                err += len(g) * (1.0 - halla / max(1, sum(gram.values())))
            if tot:
                vals[img] = err / tot
        por_pagina[motor] = vals
        medias[motor] = None
    comunes = sorted(set(por_pagina["legere"]) & set(por_pagina["paddle"]))
    for m in medias:
        medias[m] = sum(por_pagina[m][i] for i in comunes) / len(comunes)
    print(f"oráculo de segmentación, {len(comunes)} páginas sin CJK: Legere {medias['legere']:.4f} Paddle {medias['paddle']:.4f} "
          f"brecha {medias['legere'] - medias['paddle']:+.4f}")
    (AQUI / "resultados" / f"brecha_oraculo_{a.particion}.json").write_text(
        json.dumps({"paginas": len(comunes), **{k: round(v, 4) for k, v in medias.items()}}, indent=1), encoding="utf8")


def lin_paginas(particion: str) -> set:
    return set(json.loads(_lineas_json(particion).read_text(encoding="utf8")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paso", choices=["exportar", "descomponer", "lineas", "oraculo"])
    ap.add_argument("--particion", default="prueba")
    ap.add_argument("--legere", default="md_legere_p_prosa_tit_prueba")
    ap.add_argument("--paddle", default="md_paddle_prueba")
    ap.add_argument("--md-legere", default=None, help="carpeta con los .md de Legere (los que escribe medir.py en LEGERE_PM); obligatoria en los pasos que la usan")
    ap.add_argument("--md-paddle", default=str(BASE / "pred" / "paddle_md"))
    ap.add_argument("--umbral-cob", dest="umbral_cob", type=float, default=0.25)
    a = ap.parse_args()
    if a.paso == "descomponer" and not a.md_legere:
        ap.error("descomponer necesita --md-legere")
    {"exportar": lambda: exportar(a.particion), "descomponer": lambda: descomponer(a), "lineas": lambda: lineas(a), "oraculo": lambda: oraculo(a)}[a.paso]()


if __name__ == "__main__":
    main()

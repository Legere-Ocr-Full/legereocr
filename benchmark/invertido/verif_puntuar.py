"""Puntua el A/B de verif_correr.py: CER pareado (IC95 bootstrap 2000, semilla 42), renglones que cambian, inventados/recuperados.

  python -I benchmark/invertido/verif_puntuar.py TRABAJO.json RESULTADOS.jsonl SALIDA.json [--cjk]

CER de pagina = libre de orden (benchmark/publico/puntuar_xfund.contar): palabras (o caracteres con --cjk). Renglon:
verdad = elementos de verdad cuyo centro cae en la caja del renglon (en px de la imagen corregida: se escala por
ancho_corregido/ancho_original); en omnidoc la verdad son bloques de texto y se usa la mejor ventana del bloque
(aproximacion). Inventado = CER de renglon >= 0.5 despues y < 0.5 antes; recuperado = lo inverso.
"""
import argparse
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "publico"))
from puntuar_xfund import contar  # noqa: E402


def toks(t: str, cjk: bool) -> list[str]:
    t = unicodedata.normalize("NFC", t)
    return [c for c in t if not c.isspace()] if cjk else t.split()


def boot(dif: np.ndarray, den: np.ndarray, n=2000, semilla=42):
    """IC95 de sum(dif)/sum(den) (dif = antes - despues; positivo = mejora) remuestreando paginas."""
    rng = np.random.default_rng(semilla)
    k = len(dif)
    idx = rng.integers(0, k, (n, k))
    est = dif[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def emparejar(la, ld):
    """Empareja renglones de dos corridas por caja (IoU >= 0.8). Devuelve pares y sobrantes de cada lado."""
    usados, pares, solo_a = set(), [], []
    for a in la:
        mejor, mj = 0.0, -1
        for j, d in enumerate(ld):
            if j in usados:
                continue
            ix = max(0.0, min(a["b"][2], d["b"][2]) - max(a["b"][0], d["b"][0]))
            iy = max(0.0, min(a["b"][3], d["b"][3]) - max(a["b"][1], d["b"][1]))
            u = ((a["b"][2] - a["b"][0]) * (a["b"][3] - a["b"][1]) + (d["b"][2] - d["b"][0]) * (d["b"][3] - d["b"][1]) - ix * iy)
            v = ix * iy / u if u > 0 else 0.0
            if v > mejor:
                mejor, mj = v, j
        if mejor >= 0.8:
            usados.add(mj)
            pares.append((a, ld[mj]))
        else:
            solo_a.append(a)
    solo_d = [d for j, d in enumerate(ld) if j not in usados]
    return pares, solo_a, solo_d


def gt_renglon(caja, gt, banco):
    x0, y0, x1, y1 = caja
    m = 3
    if banco == "omnidoc":
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        for g in gt:
            gx0, gy0, gx1, gy1 = g["caja"]
            if gx0 - m <= cx <= gx1 + m and gy0 - m <= cy <= gy1 + m:
                return g["texto"]
        return None
    dentro = [g for g in gt if x0 - m <= (g["caja"][0] + g["caja"][2]) / 2 <= x1 + m
              and y0 - m <= (g["caja"][1] + g["caja"][3]) / 2 <= y1 + m]
    if not dentro:
        return None
    dentro.sort(key=lambda g: g["caja"][0])
    return " ".join(g["texto"] for g in dentro)


def cer_renglon(pred, gt, banco):
    pred, gt = unicodedata.normalize("NFC", pred).strip(), unicodedata.normalize("NFC", gt).strip()
    if banco in ("wildreceipt", "xfund_cjk"):          # verdad sin espacios entre palabras: se comparan sin ellos
        pred, gt = "".join(pred.split()).casefold(), "".join(gt.split()).casefold()
    if not gt:
        return None
    if banco == "omnidoc" and len(gt) > len(pred) * 1.3:
        al = fuzz.partial_ratio_alignment(pred, gt)
        gt = gt[al.dest_start:al.dest_end]
        if not gt:
            return None
    return Levenshtein.distance(pred, gt) / len(gt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trabajo", type=Path)
    ap.add_argument("resultados", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--cjk", action="store_true")
    a = ap.parse_args()
    trab = {t["clave"]: t for t in json.loads(a.trabajo.read_text(encoding="utf-8"))}
    filas, casos = [], []
    cambia = inv = rec = peor = mejor_n = n_lin = n_cmp = sin_pareja = 0
    conf_a, conf_d, t_a, t_d, aj_a, aj_d = [], [], [], [], [], []
    for ln in a.resultados.read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        t = trab[r["clave"]]
        if "error" in r["antes"] or "error" in r["despues"]:
            continue
        banco = t["banco"]
        gtt = t.get("gt_texto") or " ".join(g["texto"] for g in t["gt"])
        gtk = toks(gtt, a.cjk)
        row = {"clave": r["clave"], "den": max(1, sum(map(len, gtk)))}
        for v in ("antes", "despues"):
            row[v] = contar(gtk, toks(" ".join(l["t"] for l in r[v]["lineas"]), a.cjk))["dist"]
        filas.append(row)
        t_a.append(r["antes"]["ms"]); t_d.append(r["despues"]["ms"])
        aj_a.append(r["antes"]["ms_ajuste"]); aj_d.append(r["despues"]["ms_ajuste"])
        conf_a += [l["c"] for l in r["antes"]["lineas"]]
        conf_d += [l["c"] for l in r["despues"]["lineas"]]
        pares, sa, sd = emparejar(r["antes"]["lineas"], r["despues"]["lineas"])
        n_lin += len(r["antes"]["lineas"])
        sin_pareja += len(sa) + len(sd)
        gt_esc = None
        if "gt" in t:
            ow, oh = Image.open(t["ruta"]).size
            sx, sy = r["antes"]["ancho"] / ow, r["antes"]["alto"] / oh
            gt_esc = [{"texto": g["texto"], "caja": [g["caja"][0] * sx, g["caja"][1] * sy, g["caja"][2] * sx, g["caja"][3] * sy]}
                      for g in t["gt"]]
        for la, ld in pares:
            if la["t"] == ld["t"]:
                continue
            cambia += 1
            if gt_esc is None:
                continue
            g = gt_renglon(la["b"], gt_esc, banco)
            if g is None:
                continue
            ca, cd = cer_renglon(la["t"], g, banco), cer_renglon(ld["t"], g, banco)
            if ca is None:
                continue
            n_cmp += 1
            inv += cd >= 0.5 > ca
            rec += ca >= 0.5 > cd
            peor += cd > ca + 1e-9
            mejor_n += cd < ca - 1e-9
            casos.append({"clave": r["clave"], "banco": banco, "ruta": t["ruta"], "caja": la["b"], "antes": la["t"],
                          "despues": ld["t"], "gt": g, "cer_antes": round(ca, 3), "cer_despues": round(cd, 3),
                          "conf_antes": la["c"], "conf_despues": ld["c"], "dim": [r["antes"]["ancho"], r["antes"]["alto"]]})
    da = np.array([f["antes"] for f in filas], float)
    dd = np.array([f["despues"] for f in filas], float)
    den = np.array([f["den"] for f in filas], float)
    dif = da - dd
    lo, hi = boot(dif, den)
    peores = sorted(({"clave": f["clave"], "dif_dist": float(f["antes"] - f["despues"]), "antes": f["antes"], "despues": f["despues"]}
                     for f in filas), key=lambda x: x["dif_dist"])[:8]
    mejores = sorted(({"clave": f["clave"], "dif_dist": float(f["antes"] - f["despues"])} for f in filas),
                     key=lambda x: -x["dif_dist"])[:5]
    out = {"paginas": len(filas), "cer_antes": float(da.sum() / den.sum()), "cer_despues": float(dd.sum() / den.sum()),
           "dif": float(-dif.sum() / den.sum()), "ic95": [-hi, -lo], "sig": bool(lo > 0 or hi < 0),
           "paginas_cambian": int((dif != 0).sum()), "paginas_mejoran": int((dif > 0).sum()),
           "paginas_empeoran": int((dif < 0).sum()), "renglones": n_lin, "renglones_cambian": cambia,
           "renglones_sin_pareja": sin_pareja, "renglones_con_verdad": n_cmp, "renglones_peor": int(peor),
           "renglones_mejor": int(mejor_n), "inventados": int(inv), "recuperados": int(rec),
           "conf_media": [float(np.mean(conf_a)), float(np.mean(conf_d))],
           "ms_pagina_media": [float(np.mean(t_a)), float(np.mean(t_d))],
           "ms_ajuste_media": [float(np.mean(aj_a)), float(np.mean(aj_d))],
           "peores_paginas": peores, "mejores_paginas": mejores}
    a.salida.write_text(json.dumps({"resumen": out, "casos": casos}, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

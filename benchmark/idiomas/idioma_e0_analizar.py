"""Puntúa los rasgos de la compuerta y del verificador del idioma automático sobre la caché de ``idioma_e0.py``.

    python benchmark/idiomas/idioma_e0_analizar.py E0.jsonl [--json salida.json]

Grupos: positivos (``cjk_banco_*``, ``xfund_zh``, ``xfund_ja``, ``omni_cjk``), mixtos (``omni_mixto``, solo se informan) y
negativos (el resto: latinos). Por rasgo: AUC positivos-vs-negativos, umbral que deja 0 negativos disparados y
cuántos positivos recoge. El verificador se evalúa aparte: puntaje CJK / puntaje latino sobre las ``N`` cajas más anchas.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

POS_PREFIJOS = ("cjk_banco_", "xfund_zh", "xfund_ja", "omni_cjk")
MIXTOS = ("omni_mixto",)


def clase(grupo: str) -> str:
    if grupo.startswith(POS_PREFIJOS):
        return "pos"
    return "mixto" if grupo in MIXTOS else "neg"


def rasgos(r: dict) -> dict:
    L = [l for l in r["lineas"] if l["caja"][2] - l["caja"][0] > 4]
    if not L:
        return {}
    pesos = [max(len(l["t"].strip()), 1) for l in L]
    g1 = sum(l["c"] * p for l, p in zip(L, pesos)) / sum(pesos)
    g1s = st.mean(l["c"] for l in L)
    g2 = sum(1 for l in L if l["c"] < 0.5) / len(L)
    ancho_rel = sum((l["caja"][2] - l["caja"][0]) / max(l["caja"][3] - l["caja"][1], 1) for l in L)
    g3 = sum(len(l["t"].strip()) for l in L) / max(ancho_rel, 1e-9)       # caracteres por unidad de proporción
    g4 = sum(l["cruces"] for l in L) / len(L)
    return {"G1_conf_media": g1, "G1s_conf_simple": g1s, "G2_frac_baja": g2, "G3_car_por_ratio": g3,
            "G4_cruces": g4, "G4t_tinta": st.mean(l["tinta"] for l in L), "n": len(L)}


def verificador(r: dict, n: int = 8) -> dict:
    """Puntaje Σ(conf × largo) del rec CJK y del latino sobre las ``n`` cajas más anchas leídas por ambos."""
    L = [l for l in r["lineas"] if "zt" in l]
    L = sorted(L, key=lambda l: -(l["caja"][2] - l["caja"][0]))[:n]
    if not L:
        return {}
    lat = sum(l["c"] * len(l["t"].strip()) for l in L)
    zh = sum(l["zc"] * len(l["zt"].strip()) for l in L)
    return {"V_lat": lat, "V_zh": zh, "V_dif": zh - lat, "V_ratio": zh / max(lat, 1e-9),
            "V_conf_zh": st.mean(l["zc"] for l in L), "V_n": len(L)}


def auc(pos: list[float], neg: list[float], mayor_es_pos: bool) -> float:
    if not pos or not neg:
        return float("nan")
    gan = 0.0
    for p in pos:
        for q in neg:
            gan += (p > q) if mayor_es_pos else (p < q)
            gan += 0.5 * (p == q)
    return gan / (len(pos) * len(neg))


def umbral_cero(pos: list[float], neg: list[float], mayor_es_pos: bool):
    """Umbral más holgado con 0 negativos disparados (el negativo más extremo) y positivos recogidos."""
    if not neg:
        return None, None
    if mayor_es_pos:
        u = max(neg)
        rec = sum(1 for p in pos if p > u)
    else:
        u = min(neg)
        rec = sum(1 for p in pos if p < u)
    return u, rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("e0", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    filas = [json.loads(x) for x in a.e0.read_text(encoding="utf-8").splitlines() if x.strip()]
    tabla = []
    for r in filas:
        f = rasgos(r)
        if not f:
            continue
        tabla.append({"clave": r["clave"], "grupo": r["grupo"], "clase": clase(r["grupo"]), **f, **verificador(r)})
    por = {c: [t for t in tabla if t["clase"] == c] for c in ("pos", "mixto", "neg")}
    print("páginas:", {c: len(v) for c, v in por.items()}, " (sin líneas:", len(filas) - len(tabla), ")")
    grupos: dict[str, int] = {}
    for t in tabla:
        grupos[t["grupo"]] = grupos.get(t["grupo"], 0) + 1
    print("por grupo:", grupos)
    sentidos = {"G1_conf_media": False, "G1s_conf_simple": False, "G2_frac_baja": True, "G3_car_por_ratio": None,
                "G4_cruces": True, "G4t_tinta": True, "V_ratio": True, "V_dif": True, "V_conf_zh": True}
    resumen = {}
    for k, mayor in sentidos.items():
        pos = [t[k] for t in por["pos"] if k in t]
        neg = [t[k] for t in por["neg"] if k in t]
        if mayor is None:                                   # sentido a decidir por la mediana
            mayor = st.median(pos) > st.median(neg) if pos and neg else True
        au = auc(pos, neg, mayor)
        u, rec = umbral_cero(pos, neg, mayor)
        mx = [t[k] for t in por["mixto"] if k in t]
        dentro = (sum(1 for x in mx if (x > u if mayor else x < u)) if u is not None else None)
        med = lambda v: round(st.median(v), 3) if v else None  # noqa: E731
        print(f"{k:18s} AUC {au:.3f}  mediana pos {med(pos)} neg {med(neg)}  umbral 0-neg {None if u is None else round(u, 3)}"
              f" recoge {rec}/{len(pos)} pos, {dentro}/{len(mx)} mixtos")
        resumen[k] = {"auc": au, "umbral": u, "recoge": rec, "pos": len(pos), "mayor_es_pos": mayor}
    # por grupo: dónde falla la mejor compuerta
    if a.json:
        a.json.write_text(json.dumps({"resumen": resumen, "tabla": tabla}, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

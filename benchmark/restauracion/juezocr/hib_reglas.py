r"""Simula reglas del modo híbrido sobre la tabla de ``hib_tabla.py`` (sin volver a correr modelos) y las compara por familia con IC95 pareado.
Salidas disponibles por imagen: crudo, l0 (``aplicar``), l0k6, l0k8 (núcleo L0 sin su compuerta), jwin8 (ganador del juez a 8 its), jsec8.
Uso: python -I -X utf8 hib_reglas.py t.jsonl [t2.jsonl] [--reglas a;b] [--peores 3] [--json salida.json]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deconv_calco"))
from resumen import boot, micro  # noqa: E402

FAMILIAS = ["sac", "mov", "g", "disco", "comb", "var"]


def l0_abre(r):
    return (r.get("l0_info") or {}).get("tipo") in ("mov", "gauss")


def dispone(r, k):
    return k in r["cer"]


def salida(r, k):
    """Resultado de la salida ``k`` o, si no existe (el juez no eligió núcleo, no hay candidato L0), el crudo."""
    return r["cer"].get(k, r["cer"]["crudo"])


# ------------------------------------------------------------------------------------------------ reglas: registro -> nombre de salida
def r_crudo(r):
    return "crudo"


def r_l0(r):
    return "l0"


def r_juez(r):
    """El juez de hoy: compuerta propia (con veto de la calibrada) y ganador a 8 its, o crudo."""
    if not r["compuerta"]["abre"] or r.get("ganador") is None:
        return "crudo"
    return "jwin8"


def hib(base="l0", gate="or", margen=1.0, p="p4", exige_crudo=0.0, ruta=None):
    """Híbrido: parte de ``base`` (l0k8 = L0 8 its con el núcleo del juez / crudo), y el ganador del juez la reemplaza si su puntaje supera al
    de la base por ``margen``. ``gate``: ``juez`` (compuerta del juez), ``l0`` (la de aplicar) o ``or``. ``exige_crudo``: el L0 solo
    se adopta si su puntaje (a ``p``) supera al crudo por ese factor (0 = no se exige)."""
    def f(r):
        c = r["compuerta"]
        g_j = bool(c["abre"])
        g_l = l0_abre(r)
        abre = {"juez": g_j, "l0": g_l, "or": g_j or g_l, "and": g_j and g_l}[gate]
        if not abre:
            return "crudo"
        pp = r[p]
        if ruta is not None and ruta(r) == "l0":
            return "l0k8" if dispone(r, "l0k8") else "crudo"
        tiene_l0 = dispone(r, "l0k8")
        pl, pc = pp.get("l0"), pp.get("crudo")
        if tiene_l0 and exige_crudo and pl is not None and pl <= pc * exige_crudo:
            sel = "crudo"
        else:
            sel = "l0k8" if tiene_l0 else "crudo"
        pb = pl if sel == "l0k8" else pc
        gan = r.get("ganador")
        if gan is not None and dispone(r, "jwin8"):
            pg = pp.get("w", pp.get("l0")) if p == "p8" else r["p4"].get(gan)
            if pg is not None and pb is not None and pg > pb * margen:
                return "jwin8"
        return sel
    return f


def con_veto(base_regla, umbral=0.9):
    """Veto de seguridad: si la salida elegida puntua a 8 its menos de ``umbral`` x el crudo (el juez ve la pagina PEOR), sale el crudo."""
    def f(r):
        k = base_regla(r)
        if k == "crudo":
            return k
        p = r["p8"]
        pk = p.get("w") if (k == "jwin8" and "w" in p) else p.get("l0")
        if pk is None or not p.get("crudo"):
            return k
        return "crudo" if pk < umbral * p["crudo"] else k
    return f


def evaluar(regs, regla):
    return [salida(r, regla(r)) for r in regs]


def oraculo(regs, claves):
    return [min((salida(r, k) for k in claves if k in r["cer"] or k == "crudo"), key=lambda x: x["dist"]) for r in regs]


def cargar(rutas):
    out = []
    for ruta in rutas:
        for l in Path(ruta).read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                if "error" not in r:
                    out.append(r)
    return out


def informe(regs, reglas, ref=("l0", "juez"), peores=3):
    res = {n: evaluar(regs, f) for n, f in reglas.items()}
    res["oraculo"] = oraculo(regs, ["crudo", "l0", "l0k8", "jwin8", "jsec8"])
    fams = [f for f in FAMILIAS if any(r["cond"] == f for r in regs)]
    print("n =", len(regs))
    print("%-34s" % "regla", " ".join("%6s" % f for f in fams), "%7s" % "global")
    for n, rs in res.items():
        cols = []
        for f in fams:
            sub = [x for x, r in zip(rs, regs) if r["cond"] == f]
            cols.append("%6.3f" % micro(sub))
        print("%-34s" % n, " ".join(cols), "%7.4f" % micro(rs))
    for n, rs in res.items():
        if n in ref or n == "oraculo":
            continue
        for rf in ref:
            if rf not in res:
                continue
            lo, hi = boot(rs, res[rf])
            ganan = sum(a["dist"] < b["dist"] for a, b in zip(rs, res[rf]))
            pierde = sum(a["dist"] > b["dist"] for a, b in zip(rs, res[rf]))
            print(f"  {n} vs {rf}: {micro(rs) - micro(res[rf]):+.4f} [{lo:+.4f},{hi:+.4f}] gana {ganan} pierde {pierde}")
    return res


REGLAS = {
    "crudo": r_crudo, "l0": r_l0, "juez": r_juez,
    "h1_or_m1.0": hib(gate="or", margen=1.0),
    "h1_or_m1.1": hib(gate="or", margen=1.1),
    "h1_or_m1.2": hib(gate="or", margen=1.2),
    "h1_l0g_m1.1": hib(gate="l0", margen=1.1),
    "h1_juezg_m1.1": hib(gate="juez", margen=1.1),
    "h1_and_m1.1": hib(gate="and", margen=1.1),
    "h1_veto0.8": con_veto(hib(gate="or", margen=1.0), 0.8),
    "h1_veto0.9": con_veto(hib(gate="or", margen=1.0), 0.9),
    "h1_veto0.95": con_veto(hib(gate="or", margen=1.0), 0.95),
    "h1_veto1.0": con_veto(hib(gate="or", margen=1.0), 1.0),
    "h2_or_m1.0": hib(gate="or", margen=1.0, p="p8"),
    "h2_or_m1.1": hib(gate="or", margen=1.1, p="p8"),
    "h2_or_m1.1_c1.03": hib(gate="or", margen=1.1, p="p8", exige_crudo=1.03),
    "h2_or_m1.1_c1.1": hib(gate="or", margen=1.1, p="p8", exige_crudo=1.1),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+")
    ap.add_argument("--reglas", default="")
    a = ap.parse_args()
    regs = cargar(a.jsonl)
    reglas = REGLAS if not a.reglas else {k: REGLAS[k] for k in a.reglas.split(";")}
    informe(regs, reglas)


if __name__ == "__main__":
    main()

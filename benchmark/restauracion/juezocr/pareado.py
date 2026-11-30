r"""Comparación pareada de un método contra otros (CER micro con IC95 bootstrap, semilla 42), tiempos medios por método y
las N imágenes que más EMPEORAN. Uso: python -I -X utf8 pareado.py a.jsonl [b.jsonl] --m juez --contra l0;l0i8;crudo [--peores 3]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deconv_calco"))
from resumen import boot, cargar, micro  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+")
    ap.add_argument("--m", default="juez")
    ap.add_argument("--contra", default="l0;l0i8;crudo")
    ap.add_argument("--peores", type=int, default=3)
    a = ap.parse_args()
    d = cargar(a.jsonl)
    ids = sorted({i for (i, m) in d if m == a.m})
    for c in a.contra.split(";"):
        com = [i for i in ids if (i, c) in d]
        A = [d[(i, a.m)] for i in com]
        B = [d[(i, c)] for i in com]
        lo, hi = boot(A, B)
        g = sum(x["dist"] < y["dist"] for x, y in zip(A, B))
        p = sum(x["dist"] > y["dist"] for x, y in zip(A, B))
        ta = sum(x["seg"] for x in A) / len(A)
        tb = sum(x["seg"] for x in B) / len(B)
        print(f"{a.m} vs {c}: {micro(A):.4f} vs {micro(B):.4f}  dif {micro(A)-micro(B):+.4f} [{lo:+.4f},{hi:+.4f}] "
              f"gana {g} pierde {p} de {len(com)}  seg {ta:.1f} vs {tb:.1f} ({ta/max(tb,1e-9):.2f}x)")
    ref = a.contra.split(";")[-1]
    print(f"peores {a.m} contra {ref}:")
    pe = sorted(ids, key=lambda i: d[(i, a.m)]["cer"] - d[(i, ref)]["cer"], reverse=True)[:a.peores]
    for i in pe:
        print("  ", i, f"{d[(i, ref)]['cer']:.3f} -> {d[(i, a.m)]['cer']:.3f}")
    print("familias juez cambio:", sum(d[(i, a.m)].get("cambio", False) for i in ids), "de", len(ids))


main()

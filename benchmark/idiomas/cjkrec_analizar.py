"""Tabla de CER medio por variante (global y por idioma) con diferencia pareada e IC95 (bootstrap) contra una referencia.

    python benchmark/idiomas/cjkrec_analizar.py SALIDA.jsonl [MAS.jsonl ...] --cond fuerte --ref v5s:gt_p4_4 [--paddle-cajas J --trabajo DIR]
Con --paddle-cajas añade la fila `paddle` (CER de página completa de Paddle sobre sus propias cajas y textos).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cjkruido_e0 import cer


def boot(d, n=4000, seed=1):
    rng = np.random.default_rng(seed)
    d = np.asarray(d); m = rng.integers(0, len(d), (n, len(d))); mm = d[m].mean(1)
    return d.mean(), np.percentile(mm, 2.5), np.percentile(mm, 97.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+", type=Path); ap.add_argument("--cond", default="fuerte"); ap.add_argument("--ref", required=True)
    ap.add_argument("--paddle-cajas", type=Path); ap.add_argument("--trabajo", type=Path)
    a = ap.parse_args()
    f = {}
    for p in a.jsonl:
        for l in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            if r["cond"] == a.cond:
                f.setdefault(r["var"], {})[r["id"]] = (r["cer"], r["iso"])
    if a.paddle_cajas:
        banco = {b["id"]: b for b in json.loads((a.trabajo / "banco_ruido.json").read_text(encoding="utf-8"))}
        for i, d in json.loads(a.paddle_cajas.read_text(encoding="utf-8")).items():
            b = banco[i]
            if b["cond"] == a.cond:
                f.setdefault("paddle:pagina", {})[i] = (cer("".join(b["lineas"]), "".join(d["textos"])), b["iso"])
    ref = f[a.ref]; ids = sorted(ref)
    print(f"cond={a.cond} n={len(ids)} ref={a.ref}")
    print(f"{'variante':24} {'todos':>7} {'zh':>7} {'zh-tw':>7} {'ja':>7}  dif pareada vs ref [IC95]")
    for v, d in sorted(f.items(), key=lambda kv: np.mean([x[0] for x in kv[1].values()])):
        com = [i for i in ids if i in d]
        if not com:
            continue
        def m(iso=None):
            x = [d[i][0] for i in com if iso is None or ref[i][1] == iso]
            return f"{np.mean(x):7.3f}" if x else "      -"
        dif = boot([d[i][0] - ref[i][0] for i in com])
        sig = "*" if dif[1] > 0 or dif[2] < 0 else " "
        print(f"{v:24} {m()} {m('zh')} {m('zh-tw')} {m('ja')}  {dif[0]:+.3f} [{dif[1]:+.3f}, {dif[2]:+.3f}]{sig} n={len(com)}")

if __name__ == "__main__":
    main()

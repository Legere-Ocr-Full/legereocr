"""R2: sobre las MISMAS cajas (salidas de ``d_leer.py`` con distintos lectores) arma lecturas hibridas por linea y las puntua.

    python -I -X utf8 benchmark/recibos/r2_voto.py --raiz CARPETA --res CARPETA/res3 --bancos aj,pr

Variantes: ``solo_digitos`` (relee con v6_small solo las lineas del lector base con un digito), ``voto`` (por linea gana
la mayor confianza), ``voto_dig`` (voto solo en lineas con digito en alguno de los dos). ``puntuar.py`` aporta la
metrica; aqui se escribe cada hibrido en una carpeta compatible y se imprime alf pareado contra el lector base.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "comparativa" / "vlm_api"))
import comun  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import puntuar  # noqa: E402


def _dig(t: str) -> bool:
    return any(c.isdigit() for c in t)


def hibrido(a: list[dict], b: list[dict], modo: str) -> list[dict]:
    if len(a) != len(b):
        return a
    out = []
    for x, y in zip(a, b):
        if modo == "solo_digitos":
            out.append(y if _dig(x["t"]) else x)
        elif modo == "voto":
            out.append(y if y["conf"] > x["conf"] else x)
        else:   # voto_dig
            out.append((y if y["conf"] > x["conf"] else x) if (_dig(x["t"]) or _dig(y["t"])) else x)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--bancos", default="aj,pr")
    ap.add_argument("--otro", default="base+rec_v6_small")
    a = ap.parse_args()
    res = Path(a.res)
    for b in a.bancos.split(","):
        base = res / f"base_{b}"
        otro = res / f"{a.otro}_{b}"
        carpetas = [base, otro]
        for modo in ("solo_digitos", "voto", "voto_dig"):
            d = res / f"hib_{modo}_{a.otro.split('+')[-1]}_{b}"
            d.mkdir(exist_ok=True)
            frac = n = 0
            for f in sorted(base.glob("cord*.json")):
                x, y = json.loads(f.read_text(encoding="utf8")), json.loads((otro / f.name).read_text(encoding="utf8"))
                h = hibrido(x["lineas"], y["lineas"], modo)
                n += len(h)
                frac += sum(1 for p, q in zip(h, x["lineas"]) if p is not q)
                (d / f.name).write_text(json.dumps({"plano": "\n".join(l["t"] for l in h), "lineas": h, "seg": 0},
                                                   ensure_ascii=False), encoding="utf8")
            carpetas.append(d)
            print(f"{b} {modo}: {frac}/{n} lineas releidas ({frac / max(1, n):.1%})", flush=True)
        print(f"-> puntuar.py --banco {Path(a.raiz) / b} --base {base} " + " ".join(map(str, carpetas[1:])), flush=True)


if __name__ == "__main__":
    main()

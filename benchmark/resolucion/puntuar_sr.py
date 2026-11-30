r"""Puntúa JSONL de ``medir_sr.py``: CER micro por grupo, delta pareado con IC95 (bootstrap por base) y errores de DÍGITOS.

Dígitos (riesgo de la SR: un 3 que pasa a 8): alineación Levenshtein a nivel de carácter sobre el texto normalizado.
  cambia   = dígito del GT leído como OTRO dígito;   pierde = dígito del GT leído como no-dígito o borrado;
  inventa  = dígito del OCR que no existe en el GT (insertado o en lugar de un no-dígito).
Números (secuencias de dígitos con . , / -): ``num_ok`` = números del GT presentes en la lectura (multiconjunto),
``num_falso`` = números de la lectura que no están en el GT.
Uso: puntuar_sr.py base.jsonl otra.jsonl [...] [--grupos limpia,fuerte]   (la primera es la referencia)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
from rapidfuzz.distance import Levenshtein  # noqa: E402
import metricas  # noqa: E402

NUM = re.compile(r"\d[\d.,/\-]*\d|\d")


def _plano(t: str) -> str:
    return " ".join(metricas.normalizar_lineas(t))


_gt_cache: dict = {}


def gt_plano(ruta: str) -> str:
    if ruta not in _gt_cache:
        _gt_cache[ruta] = _plano(Path(ruta).read_text(encoding="utf-8"))
    return _gt_cache[ruta]


def evaluar(reg: dict) -> dict:
    gt = gt_plano(reg["gt"])
    oc = _plano(reg["texto"])
    ops = Levenshtein.editops(gt, oc)
    cam = per = inv = 0
    for op in ops:
        if op.tag == "replace":
            g, o = gt[op.src_pos], oc[op.dest_pos]
            if g.isdigit() and o.isdigit():
                cam += 1
            elif g.isdigit():
                per += 1
            elif o.isdigit():
                inv += 1
        elif op.tag == "delete" and gt[op.src_pos].isdigit():
            per += 1
        elif op.tag == "insert" and oc[op.dest_pos].isdigit():
            inv += 1
    ng, no = Counter(NUM.findall(gt)), Counter(NUM.findall(oc))
    return {"dist": len(ops), "n": len(gt), "dig": sum(c.isdigit() for c in gt), "cam": cam, "per": per, "inv": inv,
            "num_gt": sum(ng.values()), "num_ok": sum((ng & no).values()), "num_falso": sum((no - ng).values())}


def cargar(ruta: str) -> dict:
    out = {}
    for l in Path(ruta).read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            if "texto" in r:
                out[r["id"]] = r
    return out


def bootstrap(difs: dict, it: int = 2000, semilla: int = 42):
    """difs: base -> (suma de dist, suma de n) pareadas; IC95 de la diferencia de CER micro."""
    bases = list(difs)
    rnd = random.Random(semilla)
    muestras = []
    for _ in range(it):
        s = [difs[rnd.choice(bases)] for _ in bases]
        n = sum(x[1] for x in s)
        muestras.append(sum(x[0] for x in s) / max(n, 1))
    muestras.sort()
    return muestras[int(0.025 * it)], muestras[int(0.975 * it)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("archivos", nargs="+")
    ap.add_argument("--grupos", default="")
    a = ap.parse_args()
    datos = [cargar(f) for f in a.archivos]
    comunes = set(datos[0])
    for d in datos[1:]:
        comunes &= set(d)
    grupos = defaultdict(list)
    for i in sorted(comunes):
        grupos[datos[0][i]["grupo"]].append(i)
    sel = a.grupos.split(",") if a.grupos else list(grupos) + ["TODO"]
    for g in sel:
        ids = sorted(comunes) if g == "TODO" else grupos.get(g, [])
        if not ids:
            continue
        print(f"\n== {g} ({len(ids)} imágenes)")
        ev = [{i: evaluar(d[i]) for i in ids} for d in datos]
        for k, (f, e) in enumerate(zip(a.archivos, ev)):
            sd = sum(x["dist"] for x in e.values())
            sn = sum(x["n"] for x in e.values())
            cer = sd / max(sn, 1)
            tr = {c: sum(x[c] for x in e.values()) for c in ("dig", "cam", "per", "inv", "num_gt", "num_ok", "num_falso")}
            seg = sum(datos[k][i]["seg"] for i in ids) / len(ids)
            extra = ""
            if k:
                por_base = defaultdict(lambda: [0, 0])
                for i in ids:
                    b = datos[0][i]["base"]
                    por_base[b][0] += e[i]["dist"] - ev[0][i]["dist"]
                    por_base[b][1] += e[i]["n"]
                lo, hi = bootstrap({b: tuple(v) for b, v in por_base.items()})
                dlt = cer - sum(x["dist"] for x in ev[0].values()) / max(sum(x["n"] for x in ev[0].values()), 1)
                extra = f" | d={dlt:+.4f} IC95[{lo:+.4f},{hi:+.4f}]{' S' if lo > 0 or hi < 0 else ''}"
            print(f"{Path(f).stem[:34]:34s} CER={cer:.4f} s/img={seg:.2f} dig:{tr['dig']} cambia={tr['cam']} pierde={tr['per']} "
                  f"inventa={tr['inv']} nums:{tr['num_ok']}/{tr['num_gt']} falsos={tr['num_falso']}{extra}")


if __name__ == "__main__":
    main()

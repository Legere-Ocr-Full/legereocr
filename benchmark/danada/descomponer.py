"""Descomposición del error por tipo de operación sobre el texto plano (editops de Levenshtein).

 borrado largo (run >= 12 caracteres)   : texto perdido (línea/trozo no detectado, descartado o leído como basura)
 borrado corto                          : letras perdidas en una línea leída
 inserción larga (run >= 12)            : líneas fantasma / duplicadas / fuera de orden
 inserción corta, sustitución           : errores de reconocimiento
Además: CER usando TODAS las líneas (dudosas incluidas) -> cuánto cuestan las dudosas descartadas.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun
from rapidfuzz.distance import Levenshtein as Lv

def runs(ops, tipo):
    out, cur, last = [], 0, None
    for o in ops:
        if o.tag != tipo:
            continue
        pos = o.src_pos if tipo == "delete" else o.dest_pos
        if last is not None and pos == last + 1:
            cur += 1
        else:
            if cur: out.append(cur)
            cur = 1
        last = pos
    if cur: out.append(cur)
    return out

def main(nombre="base", var="fuerte", corte=12):
    d = json.loads((comun.SALIDAS / f"{nombre}.json").read_text(encoding="utf-8"))
    T = dict(len=0, dist=0, del_largo=0, del_corto=0, ins_largo=0, ins_corto=0, sust=0, dist_todas=0)
    for k in sorted(d):
        if not k.endswith("__" + var):
            continue
        id_ = k.split("__")[0]
        g = comun.plano(comun.gt(id_)); o = comun.plano(d[k]["texto"])
        ops = Lv.editops(g, o)
        T["len"] += len(g); T["dist"] += len(ops)
        for r in runs(ops, "delete"):
            T["del_largo" if r >= corte else "del_corto"] += r
        for r in runs(ops, "insert"):
            T["ins_largo" if r >= corte else "ins_corto"] += r
        T["sust"] += sum(1 for x in ops if x.tag == "replace")
        todas = "\n".join(l["t"] for l in d[k]["lineas"] if l["t"])
        T["dist_todas"] += Lv.distance(g, comun.plano(todas))
    n = T["len"]
    print(f"{nombre}/{var}: CER {T['dist']/n:.4f}  (con dudosas incluidas {T['dist_todas']/n:.4f})")
    for c in ("del_largo", "del_corto", "ins_largo", "ins_corto", "sust"):
        print(f"  {c:10s} {T[c]/n:.4f}  ({T[c]/max(1,T['dist']):.0%})")

if __name__ == "__main__":
    main(*sys.argv[1:])

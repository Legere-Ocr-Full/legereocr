"""Compara dos volcados de ``real_volcar.py`` (antes/después) y imprime SOLO conteos.

    python -I -X utf8 benchmark/sindato/real_comparar.py ANTES.json DESPUES.json

Por página: bolsa de palabras (multiconjunto) y orden (LCS de palabras / palabras comunes).
«Peor» = al DESPUÉS le faltan palabras que ANTES tenía (una palabra partida deja «xxx-» y «yyy» en vez de «xxxyyy»).
También cuenta las páginas con /Rotate y las que solo cambian de orden (misma bolsa).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def lcs(a: list, b: list) -> int:
    if not a or not b:
        return 0
    previa = [0] * (len(b) + 1)
    for x in a:
        act = [0]
        for j, y in enumerate(b):
            act.append(previa[j] + 1 if x == y else max(previa[j + 1], act[j]))
        previa = act
    return previa[-1]


def palabras(p: dict) -> list[str]:
    return " ".join(p["lineas"]).split()


def saltos_arriba(p: dict) -> int:
    """Veces que la lectura sube de una línea a otra (> media altura): una columna tras otra da ncols-1."""
    c = [b for t, b in zip(p["lineas"], p["cajas"]) if t.strip() and b[3] > b[1]]
    return sum(1 for x, y in zip(c, c[1:]) if y[1] < x[1] - (x[3] - x[1]) * 0.5)


def rupturas(p: dict) -> int:
    """Transiciones de línea sin continuidad de frase: sigue mayúscula a una línea sin punto final, o minúscula a un punto."""
    t = [x.strip() for x in p["lineas"] if x.strip()]
    n = 0
    for a, b in zip(t, t[1:]):
        if (b[0].isupper() and a[-1].isalpha()) or (b[0].islower() and a[-1] in ".?!"):
            n += 1
    return n


def main() -> None:
    antes = {(p["doc"], p["pag"]): p for p in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))}
    desp = {(p["doc"], p["pag"]): p for p in json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))}
    comunes = sorted(set(antes) & set(desp))
    peor = mejor = cambia_bolsa = solo_orden = igual = 0
    faltan = sobran = 0
    por_rot: dict[int, list] = {}
    for k in comunes:
        a, d = palabras(antes[k]), palabras(desp[k])
        ca, cd = Counter(a), Counter(d)
        f = sum((ca - cd).values())
        s = sum((cd - ca).values())
        faltan += f
        sobran += s
        if f:
            peor += 1
        elif s:
            mejor += 1          # no le falta nada y tiene palabras de más (no es una pérdida)
        if ca != cd:
            cambia_bolsa += 1
        elif a != d:
            solo_orden += 1
        else:
            igual += 1
        rot = antes[k]["rot"]
        if rot:
            por_rot.setdefault(rot, []).append((k, f, s, lcs(a, d) / max(1, len(a)) if a != d else 1.0))
    if len(sys.argv) > 3 and sys.argv[3] == "--detalle":
        for k in comunes:
            a, d = palabras(antes[k]), palabras(desp[k])
            if a != d and Counter(a) == Counter(d):
                print(f"orden-solo pag={k} rot={antes[k]['rot']} lineas={len(antes[k]['lineas'])}->{len(desp[k]['lineas'])} "
                      f"lcs={lcs(a, d) / len(a):.3f} saltos_arriba={saltos_arriba(antes[k])}->{saltos_arriba(desp[k])} "
                      f"rupturas={rupturas(antes[k])}->{rupturas(desp[k])}")
    print(f"paginas_comunes={len(comunes)} identicas={igual} solo_orden={solo_orden} cambia_bolsa={cambia_bolsa}")
    print(f"paginas_peores_(faltan_palabras)={peor} sin_faltantes_pero_sobran={mejor} palabras_faltan={faltan} sobran={sobran}")
    for rot, v in sorted(por_rot.items()):
        print(f"rot={rot}: paginas={len(v)} faltan={sum(x[1] for x in v)} sobran={sum(x[2] for x in v)} "
              f"orden_lcs_medio={sum(x[3] for x in v) / len(v):.3f}")


if __name__ == "__main__":
    main()

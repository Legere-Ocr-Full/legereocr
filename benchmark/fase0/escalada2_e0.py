"""E0: de donde sale la ganancia de la escalada. Reparte (B base -> E escalada) en cuatro partes por ablacion:
  a) misma linea mejor leida (IoU >= 0.5 con una de B): se revierte su texto al de B;
  b1) linea NUEVA en E (cubierta < 30 % por cajas de B): se quita de E;
  b2) linea RECORTADA distinto (sin pareja, cubierta >= 30 %): se quita de E;
  c) linea PERDIDA (de B cubierta < 30 % por E): se anade a E en su posicion vertical.
Cada parte = d(E ablacionada) - d(E), en caracteres de distancia (positiva = esa parte AYUDA a E).
Uso: escalada2_e0.py LISTA.json DIR [esc|reg]   (DIR con e0_sin.json y e0_esc.json de escalada2_volcar.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmark" / "fase0"))
import metricas  # noqa: E402
from rapidfuzz.distance.Levenshtein import distance  # noqa: E402


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def cubierta(a, otras):
    """Fraccion del area de a cubierta por las cajas `otras` (suma capada a 1)."""
    ar = (a[2] - a[0]) * (a[3] - a[1])
    if ar <= 0:
        return 0.0
    s = 0.0
    for b in otras:
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        s += ix * iy
    return min(1.0, s / ar)


def dist(gt, lineas):
    g = " ".join(metricas.normalizar_lineas(gt))
    t = " ".join(metricas.normalizar_lineas("\n".join(l["t"] for l in lineas if l["t"])))
    return distance(g, t), max(1, len(g))


def pagina(gt, B, E):
    Bo = [l for l in B["lineas"] if l["ok"]]
    Eo = [l for l in E["lineas"] if l["ok"]]
    # emparejado voraz por IoU
    pares, usadaB = {}, set()
    cand = sorted(((iou(e["c"], b["c"]), ie, ib) for ie, e in enumerate(Eo) for ib, b in enumerate(Bo)), reverse=True)
    for v, ie, ib in cand:
        if v < 0.5:
            break
        if ie in pares or ib in usadaB:
            continue
        pares[ie] = ib
        usadaB.add(ib)
    cajasB = [b["c"] for b in Bo]
    cajasE = [e["c"] for e in Eo]
    clase = {}
    for ie, e in enumerate(Eo):
        if ie in pares:
            clase[ie] = "M"
        else:
            clase[ie] = "nueva" if cubierta(e["c"], cajasB) < 0.3 else "recorte"
    perdidas = [ib for ib, b in enumerate(Bo) if cubierta(b["c"], cajasE) < 0.3]
    dB, n = dist(gt, Bo)
    dE, _ = dist(gt, Eo)
    # a) revertir texto de las emparejadas al de B
    Ea = [dict(e, t=Bo[pares[ie]]["t"]) if ie in pares else e for ie, e in enumerate(Eo)]
    d_a = dist(gt, Ea)[0] - dE
    d_n = dist(gt, [e for ie, e in enumerate(Eo) if clase[ie] != "nueva"])[0] - dE
    d_r = dist(gt, [e for ie, e in enumerate(Eo) if clase[ie] != "recorte"])[0] - dE
    # c) anadir las perdidas de B segun su y
    mezcla = sorted(Eo + [Bo[ib] for ib in perdidas], key=lambda l: ((l["c"][1] + l["c"][3]) / 2, l["c"][0]))
    d_c = dE - dist(gt, mezcla)[0]
    cuenta = {"M": sum(1 for v in clase.values() if v == "M"), "nueva": sum(1 for v in clase.values() if v == "nueva"),
              "recorte": sum(1 for v in clase.values() if v == "recorte"), "perdida": len(perdidas),
              "nB": len(Bo), "nE": len(Eo)}
    return {"dB": dB, "dE": dE, "n": n, "a": d_a, "b_nueva": d_n, "b_recorte": d_r, "c_perdida_ayudaria": d_c, **cuenta}


def main() -> None:
    lista = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    D = Path(sys.argv[2])
    Bs = json.loads((D / "e0_sin.json").read_text(encoding="utf-8"))
    Es = json.loads((D / f"e0_{sys.argv[3] if len(sys.argv) > 3 else 'esc'}.json").read_text(encoding="utf-8"))
    gts = {it["id"]: it["gt"] for it in lista}
    res = {i: pagina(gts[i], Bs[i], Es[i]) for i in Bs if i in Es}
    (D / "e0_reparto.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{'id':18} {'pcb':>5} {'dB':>5} {'dE':>5} {'gan':>5} | {'a':>4} {'nueva':>5} {'recor':>5} {'perd':>5} | M nueva rec perd nB nE")
    tot = {"gan": 0, "a": 0, "b_nueva": 0, "b_recorte": 0, "c": 0}
    for i, r in sorted(res.items(), key=lambda kv: -(kv[1]["dB"] - kv[1]["dE"])):
        g = r["dB"] - r["dE"]
        print(f"{i:18} {Bs[i]['pcb']:5.2f} {r['dB']:5d} {r['dE']:5d} {g:5d} | {r['a']:4d} {r['b_nueva']:5d} {r['b_recorte']:5d} "
              f"{r['c_perdida_ayudaria']:5d} | {r['M']} {r['nueva']} {r['recorte']} {r['perdida']} {r['nB']} {r['nE']}")
        if g > 0:
            tot["gan"] += g
            tot["a"] += r["a"]; tot["b_nueva"] += r["b_nueva"]; tot["b_recorte"] += r["b_recorte"]; tot["c"] += r["c_perdida_ayudaria"]
    print("paginas con ganancia (suma):", tot)


if __name__ == "__main__":
    main()

"""H0: ¿los espacios que el reconocedor omite son reales (dos cajas de la verdad separadas) o convención?

CORD trae una caja por palabra. Para cada espacio de la verdad que la lectura omitió medimos el hueco entre las dos
cajas (px normalizados, en pasos de la línea y en px de tinta vacía) y lo comparamos con los espacios que sí leyó.
Uso: ESPACIOS_DATOS=... python -I -X utf8 h0.py aj|te [gt|det]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import datos  # noqa: E402
import nucleo_esp as ne  # noqa: E402

banco = sys.argv[1]
modo = sys.argv[2] if len(sys.argv) > 2 else "gt"
tab = datos.tabla()
sp = tab.index(" ")
docs = datos.cord(banco, modo)
om, ok_, tot_om_otras, tot_ins_esp, lin_n, lin_skip = [], [], 0, 0, 0, 0
for doc in docs:
    for ln in doc["lineas"]:
        gt = ln["gt"]
        e = ln["ext"]
        lin_n += 1
        if e is None or len(e) != gt.count(" ") + 1 or not gt.strip():
            lin_skip += 1
            continue
        r = ne.pares_de_linea(ln, tab, sp)
        pred = r["pred"]
        m = ne.alinear(pred, gt)
        cubierto = set(j for j in m if j >= 0)
        col, _ = ne.huecos_tinta(ln["gris"])
        vac = ne.corridas_vacias(col)
        pitch = max(r["pitch"], 1.0)
        # posiciones de los espacios en gt
        pos = [i for i, c in enumerate(gt) if c == " "]
        for j, p in enumerate(pos):
            gap = float(e[j + 1][0] - e[j][1])
            ink = max([min(b, e[j + 1][0]) - max(a, e[j][1]) for a, b in vac if b > e[j][1] and a < e[j + 1][0]] + [0])
            # un espacio de gt está "leído" si algún carácter de pred se alinea con él
            leido = p in cubierto
            (ok_ if leido else om).append((gap / pitch, gap, ink, ink / pitch))
        # otras omisiones y espacios insertados de más
        for op in ne.Levenshtein.opcodes(pred, gt):
            if op.tag == "insert":
                tot_om_otras += sum(1 for c in gt[op.dest_start:op.dest_end] if c != " ")
            elif op.tag == "delete":
                tot_ins_esp += sum(1 for c in pred[op.src_start:op.src_end] if c == " ")
om, ok_ = np.array(om), np.array(ok_)
print(f"banco {banco}: lineas {lin_n}, usadas {lin_n - lin_skip}")
print(f"espacios GT leidos {len(ok_)}, omitidos {len(om)}; otras omisiones (no espacio) {tot_om_otras}; espacios de MAS leidos {tot_ins_esp}")
def q(a, c):
    return np.percentile(a[:, c], [10, 25, 50, 75, 90]).round(2).tolist()
for nombre, a in (("omitidos", om), ("leidos", ok_)):
    print(nombre, "gap/pitch pct10-90:", q(a, 0), " gap px:", q(a, 1), " tinta vacia px:", q(a, 2))
for umbral in (0.0, 0.25, 0.5, 0.75):
    print(f"omitidos con gap/pitch>{umbral}: {np.mean(om[:,0] > umbral):.3f}  (leidos {np.mean(ok_[:,0] > umbral):.3f})")
for u in (1, 2, 3, 4):
    print(f"omitidos con tinta vacia>={u}px: {np.mean(om[:,2] >= u):.3f}  (leidos {np.mean(ok_[:,2] >= u):.3f})")

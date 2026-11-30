"""Bootstrap pareado (por documento) del error de ancho de ``word_medir3.py``: diferencia brazo - hoy con IC95.
Uso: ``python -I word_boot3.py <banco> <brazo>...`` (variable ``LEGERE_FUE2_TRABAJO``)."""
import json, os, sys, random, statistics as st
from pathlib import Path
med = json.load(open(Path(os.environ["LEGERE_FUE2_TRABAJO"]) / "medidas.json"))
banco, brazos = sys.argv[1], sys.argv[2:]
ks = [k for k in med if k.startswith(banco + "/") and all(med[k].get(b) for b in ["hoy"] + brazos)]
def err(k, b):
    d = dict(zip(med[k][b]["claves"], med[k][b]["anchos"]))
    h = dict(zip(med[k]["hoy"]["claves"], med[k]["hoy"]["anchos"]))
    c = set(d) & set(h)
    return [abs(d[x][0] - d[x][1]) / d[x][1] for x in c], [abs(h[x][0] - h[x][1]) / h[x][1] for x in c]
r = random.Random(1)
for b in brazos:
    dif = []
    for k in ks:
        a, h = err(k, b)
        if a:
            dif.append(st.mean(a) - st.mean(h))
    bs = sorted(st.mean(r.choices(dif, k=len(dif))) for _ in range(4000))
    print(f"{banco} {b} - hoy: {100*st.mean(dif):+.2f} pts (IC95 {100*bs[100]:+.2f} .. {100*bs[3899]:+.2f}) n={len(dif)} docs; empeoran {sum(x>0.005 for x in dif)}, mejoran {sum(x<-0.005 for x in dif)}")

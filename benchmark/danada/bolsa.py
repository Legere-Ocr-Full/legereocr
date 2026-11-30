"""Error por bolsa de palabras (sin orden) vs WER ordenado: la diferencia es lo que cuesta el orden/segmentación."""
import sys, json
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun
from rapidfuzz.distance import Levenshtein as Lv
for n in sys.argv[1:-1]:
    var = sys.argv[-1]
    R = json.loads((comun.SALIDAS / f"{n}.json").read_text(encoding="utf-8"))
    E = W = B = 0
    for k in sorted(R):
        if not k.endswith("__" + var): continue
        g = comun.plano(comun.gt(k.split("__")[0])).split(); o = comun.plano(R[k]["texto"]).split()
        W += len(g); E += Lv.distance(g, o)
        common = sum((Counter(g) & Counter(o)).values())
        B += len(g) - common
    print(f"{n}/{var}: WER ordenado {E/W:.4f}  falta-de-palabras (bolsa) {B/W:.4f}  -> orden/fragmentación {(E-B)/W:.4f}")

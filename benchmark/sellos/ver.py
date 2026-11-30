r"""Imprime verdad y lectura de cada sello (solo sintético): ver.py VIA [desde hasta] [forma]."""
import json, sys
from pathlib import Path
A = Path(__file__).resolve().parent
m = json.loads((A / "corpus/verdad.json").read_text(encoding="utf-8"))
P = {f["id"]: f for f in json.loads((A / f"salidas/{sys.argv[1]}.json").read_text(encoding="utf-8"))}
d, h = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, len(m))
forma = sys.argv[4] if len(sys.argv) > 4 else ""
def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); hh = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or hh <= 0: return 0
    i = w * hh
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
for p in m[d:h]:
    for v in p["sellos"]:
        if forma and not v["forma"].startswith(forma): continue
        pr = [s for s in P[p["id"]]["sellos"] if iou(v["caja"], s["caja"]) > .3]
        print(p["id"], p["dpi"], p["nivel"][:3], v["forma"][:4], v["tinta"], v["giro"], "|", v["texto"][:80], "=>", pr[0]["texto"][:100] if pr else None)

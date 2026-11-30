"""Compara los textos por página de dos corridas de ab_e2e.py (identidad exacta y líneas que difieren)."""
import json, sys
a = json.load(open(sys.argv[1], encoding="utf-8")); b = json.load(open(sys.argv[2], encoding="utf-8"))
ta, tb = a["rondas"][-1]["texto"], b["rondas"][-1]["texto"]
dif = [i for i, (x, y) in enumerate(zip(ta, tb)) if x != y]
nl = sum(abs(len(ta[i].split("\n")) - len(tb[i].split("\n"))) for i in dif)
print(f"páginas {len(ta)}/{len(tb)}: idénticas {len(ta)-len(dif)}, distintas {len(dif)} {dif}; "
      f"pared {a['rondas'][-1]['pared_s']}s vs {b['rondas'][-1]['pared_s']}s; cpu {a['rondas'][-1]['cpu_s']}s vs {b['rondas'][-1]['cpu_s']}s; "
      f"pico {a['pico_ws_mb']:.0f} vs {b['pico_ws_mb']:.0f} MB")

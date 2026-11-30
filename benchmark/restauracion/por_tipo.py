r"""CER por tipo de daño (efecto aislado, p=1, sobre las 43 bases) y cota superior (OCR de la limpia)."""
import json, sys, statistics
from pathlib import Path
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "fase0")); sys.path.insert(0, str(AQUI))
import comparar, sintetizar as S
filas = comparar.cargar("tipos") + [f for f in comparar.cargar("base") if f["variante"] in ("limpia", "fuerte")]
por = {}
for f in filas:
    por.setdefault(f["variante"], []).append(f)
ref = S._resumen(por["limpia"])["cer_micro"]
print(f"{'tipo':16s} {'n':>3s} {'CER':>7s} {'exceso vs limpia':>17s} {'s/pag':>6s}")
for t, fs in sorted(por.items(), key=lambda kv: -S._resumen(kv[1]).get("cer_micro", 0)):
    r = S._resumen(fs)
    print(f"{t:16s} {r['n']:3d} {r['cer_micro']:7.4f} {r['cer_micro']-ref:+17.4f} {r['tiempo_medio_ms']/1000:6.2f}")

"""Oraculo por documento en XFUND (150 docs): re-puntua los jsonl ya guardados.
Uso: python -I benchmark/techos/oraculo_xfund.py REPO TRABAJO.json [salida.json]
"""
import json, sys, unicodedata
from pathlib import Path
repo = Path(sys.argv[1]); sys.path.insert(0, str(repo / "benchmark" / "publico"))
import puntuar_xfund as X
trabajo = {t["clave"]: t for t in json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))}
V = repo / "benchmark/validacion/crudos-oct2026"
C = V / "comparativa/datos"
LEG = {"L-eq-tiny(vigente)": repo/"benchmark/validacion/compuerta-2026-10-18/xfund_eq.jsonl",
       "L-max-tiny": V/"v6tiny/x/xfund_maximo_tiny.jsonl",
       "L-eq-ant": C/"xfund_legere_equilibrado.jsonl", "L-max-ant": C/"xfund_legere_maximo.jsonl"}
PAD = {"P-v5mobile": C/"resultados_paddle_mejor_xfund_mejor.jsonl", "P-v5mobile1600": C/"resultados_paddle_mejor_xfund_mejor1600.jsonl",
       "P-v5server1600": C/"resultados_paddle_servidor_xfund_servidor1600.jsonl", "P-v61600": C/"resultados_paddle_v6sinuv_xfund_v61600.jsonl"}
filas = {}
for n, p in {**LEG, **PAD}.items():
    regs = {}
    for ln in Path(p).read_text(encoding="utf-8").splitlines():
        try: r = json.loads(ln); regs[r["clave"]] = r
        except Exception: pass
    filas[n] = {c: X.contar([unicodedata.normalize("NFC", w) for w in trabajo[c]["palabras"]], X.toks(regs[c].get("texto", ""))) for c in trabajo if c in regs}
com = sorted(set.intersection(*[set(f) for f in filas.values()]))
print("docs comunes", len(com))
out = {"docs": len(com), "motores": {n: X.agregar([f[c] for c in com]) for n, f in filas.items()}, "oraculo": {}}
def orc(grupo, m):  # por doc, la configuracion con menor dist (CER) o mayor F1 laxo del doc
    sel = []
    for c in com:
        if m == "cer":
            sel.append(min((filas[g][c] for g in grupo), key=lambda r: r["dist"]))
        else:
            def f1(r):
                p = r["tp_laxo"] / max(1, r["np_laxo"]); q = r["tp_laxo"] / max(1, r["ng_laxo"]); return 2*p*q/max(1e-9, p+q)
            sel.append(max((filas[g][c] for g in grupo), key=f1))
    return X.agregar(sel)
L, P = list(LEG), list(PAD)
for nom, g in {"Legere": L, "Paddle": P, "Legere+Paddle": L + P}.items():
    out["oraculo"][nom] = {"por_cer": orc(g, "cer"), "por_f1": orc(g, "f1")}
# techo de referencia independiente de la eleccion: ceros de error
Path(sys.argv[3] if len(sys.argv) > 3 else "oraculo_xfund.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for n, a in out["motores"].items(): print(n, a["f1_laxo"], a["cer_libre"])
for n, a in out["oraculo"].items(): print("ORACULO", n, "cer:", a["por_cer"]["cer_libre"], "f1:", a["por_f1"]["f1_laxo"])

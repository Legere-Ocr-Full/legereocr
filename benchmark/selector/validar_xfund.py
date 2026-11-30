"""Validacion independiente en XFUND (150 docs): corre con --lineas el defecto (equilibrado) y la variante
(maximo + det_server) en los docs de menor confianza; aplica la compuerta prop_conf_baja y las reglas de eleccion.
Uso: python -I benchmark/selector/validar_xfund.py REPO_DATOS TRABAJO.json EQ.jsonl VAR.jsonl [salida.json]"""
import json, sys, unicodedata, random
from pathlib import Path
repo = Path(sys.argv[1]); sys.path.insert(0, str(repo / "benchmark" / "publico"))
import puntuar_xfund as X
tr = {t["clave"]: t for t in json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))}
def cargar(p):
    return {json.loads(l)["clave"]: json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()}
E_, V_ = cargar(sys.argv[3]), cargar(sys.argv[4])
claves = sorted(c for c in E_ if "error" not in E_[c])
cnt = lambda c, r: X.contar([unicodedata.normalize("NFC", w) for w in tr[c]["palabras"]], X.toks(r.get("texto", "")))
pe = {c: cnt(c, E_[c]) for c in claves}; pv = {c: cnt(c, V_[c]) for c in claves if c in V_}
pcb = {c: E_[c]["diagnostico"].get("prop_conf_baja") or 0 for c in claves}
nch = lambda r: len(" ".join(r.get("texto", "").split()))
def nb(r): return sum(1 for l in r["lineas"] if not l["dudosa"])
REG = {"reemplaza": lambda c: True, "mas_texto": lambda c: nch(V_[c]) > nch(E_[c]), "mas_lineas": lambda c: nb(V_[c]) > nb(E_[c])}
out = {"docs": len(claves), "con_variante": len(pv), "defecto": [X.agregar([pe[c] for c in claves])[k] for k in ("f1_laxo", "cer_libre")]}
sin_var = [c for c in claves if c not in pv and pcb[c] > 0.07]
out["gated_sin_variante(>0.07)"] = len(sin_var)
tE = sum(E_[c]["tiempo_ms"] for c in pv); tV = sum(V_[c]["tiempo_ms"] for c in pv)
out["costo_variante_vs_defecto_mismos_docs_con_carga"] = round(tV / tE, 2)
for um in (0.0, 0.03, 0.07, 0.15):
    fila = {}
    gate = [c for c in claves if c in pv and pcb[c] > um]
    fila["n_gated"] = len(gate)
    for n, r in REG.items():
        sel = [(pv[c] if (c in gate and r(c)) else pe[c]) for c in claves]
        a = X.agregar(sel); rnd = random.Random(5); d = []
        b0 = [pe[c] for c in claves]
        for _ in range(1000):
            ix = [rnd.randrange(len(claves)) for _ in claves]
            d.append(X.agregar([sel[i] for i in ix])["cer_libre"] - X.agregar([b0[i] for i in ix])["cer_libre"])
        d.sort(); fila[n] = {"f1": a["f1_laxo"], "cer": a["cer_libre"], "delta_cer_ic95": [round(d[25], 4), round(d[974], 4)]}
    out[f"umbral>{um}"] = fila
Path(sys.argv[5] if len(sys.argv) > 5 else "validar_xfund.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))

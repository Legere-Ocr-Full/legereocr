r"""Resume ``verif_costo_real.py`` en CONTEOS y razones de tiempo (nunca textos). Uso: python -I -X utf8 verif_resumen_costo.py <jsonl>"""
import json
import statistics as st
import sys
from pathlib import Path

from rapidfuzz.distance import Levenshtein

filas = [json.loads(l) for l in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if l.strip()]
filas = [f for f in filas if not f["d_on"].get("error") and not f["d_off"].get("error")]
N = len(filas)
dis = [f for f in filas if f["d_on"].get("rescate_intentado")]
ado = [f for f in dis if f["d_on"].get("rescate_receta") not in (None, "defecto")]
print("paginas validas:", N, "| errores:", sum(1 for _ in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()) - N)
print(f"disparan el rescate: {len(dis)} ({100*len(dis)/N:.1f} %)  | adoptan receta: {len(ado)} ({100*len(ado)/N:.1f} % de todas; {100*len(ado)/max(len(dis),1):.0f} % de las disparadas)")
lect = [f["d_on"].get("rescate_lecturas") or 0 for f in dis]
print("lecturas extra: total", sum(lect), "| media por disparada", round(st.mean(lect), 2) if lect else 0, "| por pagina (todas)", round(sum(lect)/N, 2))
print("distribucion de lecturas (disparadas):", {k: lect.count(k) for k in sorted(set(lect))})
rec = {}
for f in ado:
    rec[f["d_on"]["rescate_receta"]] = rec.get(f["d_on"]["rescate_receta"], 0) + 1
print("recetas adoptadas:", rec)
ton, toff = sum(f["seg_on"] for f in filas), sum(f["seg_off"] for f in filas)
print(f"tiempo total on/off: {ton:.0f} s / {toff:.0f} s = {ton/toff:.3f}x   (con carga; solo relativo)")
nd = [f for f in filas if f not in dis]
print(f"  paginas NO disparadas ({len(nd)}): on/off = {sum(f['seg_on'] for f in nd)/sum(f['seg_off'] for f in nd):.3f}x (ruido de la medicion)")
if dis:
    print(f"  paginas disparadas ({len(dis)}): on/off = {sum(f['seg_on'] for f in dis)/sum(f['seg_off'] for f in dis):.3f}x; extra medio {st.mean(f['seg_on']-f['seg_off'] for f in dis):.2f} s, max {max(f['seg_on']-f['seg_off'] for f in dis):.2f} s")
def nch(t): return sum(1 for c in t if c.isalnum())
blancas = [f for f in filas if nch(f["txt_off"]) < 20]
print(f"casi en blanco (OFF lee < 20 alfanumericos): {len(blancas)}; de ellas disparan {sum(1 for f in blancas if f['d_on'].get('rescate_intentado'))}, adoptan {sum(1 for f in blancas if f in ado)}")
for f in blancas:
    if f["d_on"].get("rescate_intentado"):
        pass
if any(f in blancas and f in dis for f in filas):
    b = [f for f in blancas if f in dis]
    print(f"  blancas disparadas: extra medio {st.mean(f['seg_on']-f['seg_off'] for f in b):.2f} s (max {max(f['seg_on']-f['seg_off'] for f in b):.2f}); chars ON vs OFF: {sum(nch(f['txt_on']) for f in b)} vs {sum(nch(f['txt_off']) for f in b)}")
# razones del disparo
def razones(d):
    r = []
    if (d.get("contraste_tinta") or 255) < 100: r.append("contraste")
    if d.get("oscura"): r.append("oscura")
    if d.get("tinta_tenue"): r.append("tenue")
    if d.get("iluminacion_desigual"): r.append("sombra")
    if (d.get("prop_conf_baja") or 0) > 0.35: r.append("conf_baja")
    return r
cnt = {}
for f in dis:
    for r in razones(f["d_off"]):
        cnt[r] = cnt.get(r, 0) + 1
print("razones (puede haber varias por pagina):", cnt, "| sin ninguna razon legible:", sum(1 for f in dis if not razones(f["d_off"])))
# determinismo / pérdida
iguales = sum(1 for f in filas if f["txt_on"] == f["txt_off"])
print("texto ON == OFF:", iguales, "de", N, "| distinto en", N - iguales, "(disparadas distintas:", sum(1 for f in dis if f["txt_on"] != f["txt_off"]), ")")
nodis_dist = [f for f in nd if f["txt_on"] != f["txt_off"]]
print("NO disparadas con texto distinto (no deberia):", len(nodis_dist))
perd = ganan = 0
dels = ins = 0
for f in filas:
    if f["txt_on"] == f["txt_off"]:
        continue
    a, b = nch(f["txt_off"]), nch(f["txt_on"])
    if b < a: perd += 1
    if b > a: ganan += 1
    for op in Levenshtein.editops(f["txt_off"], f["txt_on"]):
        if op.tag == "delete": dels += 1
        elif op.tag == "insert": ins += 1
print(f"paginas con texto distinto: ON con MENOS alfanumericos {perd}, con MAS {ganan}; caracteres borrados {dels}, insertados {ins} (OFF->ON)")
print("perdida >5 % de alfanumericos:", sum(1 for f in filas if nch(f['txt_off']) >= 50 and nch(f['txt_on']) < 0.95 * nch(f['txt_off'])))
print("perdida >20 % :", sum(1 for f in filas if nch(f['txt_off']) >= 50 and nch(f['txt_on']) < 0.8 * nch(f['txt_off'])))

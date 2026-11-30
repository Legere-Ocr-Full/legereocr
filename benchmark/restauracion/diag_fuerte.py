"""Paso 1: dónde se concentra el error del estrato fuerte (por página, tipo de daño y operación de edición)."""
import json, sys, statistics
from pathlib import Path
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "fase0")); sys.path.insert(0, str(AQUI))
import comparar, sintetizar as S, metricas
from rapidfuzz.distance import Levenshtein

corpus = S.cargar_corpus()
datos = json.loads((AQUI/"resultados"/"base.json").read_text(encoding="utf-8"))
R = {(r["id"], r["variante"]): r for r in datos["resultados"]}
filas = comparar.cargar("base")
F = {(f["id"], f["variante"]): f for f in filas}
out = []
for i in corpus:
    f, l = F[(i, "fuerte")], F[(i, "limpia")]
    gt = " ".join(metricas.normalizar_lineas(corpus[i]["gt"]))
    oc = " ".join(metricas.normalizar_lineas(R[(i, "fuerte")]["texto"]))
    ops = Levenshtein.editops(gt, oc)
    n = {"delete": 0, "insert": 0, "replace": 0}
    for o in ops: n[o.tag] += 1
    d = R[(i, "fuerte")]["diag"]
    out.append(dict(id=i, fuente=corpus[i]["fuente"], len=f["len_c"], cer_f=f["cer"], cer_l=l["cer"], dist_f=f["dist_c"], dist_l=l["dist_c"],
                    **n, n2=R[(i,"fuerte")]["n2"], n2g=R[(i,"fuerte")]["n2g"], **{k: d[k] for k in ("sombra","ruido","nitidez","contraste_tinta","brillo_medio","prop_conf_baja")}))
out.sort(key=lambda r: -(r["dist_f"]-r["dist_l"]))
tot = sum(r["dist_f"] for r in out); totl = sum(r["dist_l"] for r in out); L = sum(r["len"] for r in out)
print("CER micro fuerte", tot/L, "limpia", totl/L)
print("ops fuerte: del", sum(r["delete"] for r in out), "ins", sum(r["insert"] for r in out), "rep", sum(r["replace"] for r in out))
acum = 0
for r in out[:15]:
    acum += r["dist_f"]-r["dist_l"]
    print(r["id"], r["fuente"][:3], f"cer_f={r['cer_f']:.3f} cer_l={r['cer_l']:.3f} del={r['delete']} ins={r['insert']} rep={r['replace']} n2={int(r['n2'])}{int(r['n2g'])} som={r['sombra']:.0f} ruid={r['ruido']:.1f} nit={r['nitidez']:.1f} ct={r['contraste_tinta']:.0f} pcb={r['prop_conf_baja']:.2f} exceso_acum={acum/(tot-totl):.2f}")
cf = sorted(r["cer_f"] for r in out); print("cer fuerte por pagina: mediana", statistics.median(cf), "p75", cf[int(.75*len(cf))], "max", cf[-1])
for fu in ("nativo","sintetico"):
    s=[r for r in out if r["fuente"]==fu]; print(fu, len(s), sum(r["dist_f"] for r in s)/sum(r["len"] for r in s), "limpia", sum(r["dist_l"] for r in s)/sum(r["len"] for r in s))
json.dump(out, open(AQUI/"resultados"/"diag_fuerte.json","w"))

"""Resume el JSON de medir.py: acierto por tipo/condicion y error de ancho de renglon."""
import json, sys
import numpy as np
filas = json.load(open(sys.argv[1]))
def tasa(fs, k):
    v = [f[k] for f in fs if k in f]
    return f"{np.mean(v):.3f}" if v else "-"
def err(fs, k):
    e = np.concatenate([np.abs(f[k]) for f in fs if f.get(k)] or [np.array([np.nan])])
    ov = np.concatenate([np.array(f[k]) > 0.02 for f in fs if f.get(k)] or [np.array([np.nan])])
    return f"|err| medio {100*np.nanmean(e):.2f}%  p90 {100*np.nanpercentile(e,90):.2f}%  >+2% {100*np.nanmean(ov):.1f}%"
def bloque(titulo, fs):
    print(f"\n== {titulo} ({len(fs)} paginas)")
    for h in ("h1", "h2", "fin"):
        print(f" {h}: top1 {tasa(fs,h+'_ok1')} top3 {tasa(fs,h+'_ok3')} | equiv top1 {tasa(fs,h+'_eq1')} top3 {tasa(fs,h+'_eq3')} | familia top1 {tasa(fs,h+'_fam1')} top3 {tasa(fs,h+'_fam3')} | clase {tasa(fs,h+'_clase')} | estilo {tasa(fs,h+'_estilo')}")
    print(" ancho identificada:", err(fs, "err_ident"))
    print(" ancho hoy (clase real):", err(fs, "err_hoy"), "| clase identificada:", err(fs, "err_hoy_clase_ident"))
    print(f" costo: H1 {1000*np.mean([f['t_h1'] for f in fs]):.1f} ms, H1+H2 {np.mean([f['t_h1h2'] for f in fs]):.2f} s/pag")
bloque("TODO", filas)
for t in ("paquete", "sistema"):
    bloque(t, [f for f in filas if f["tipo"] == t])
bloque("tickets", [f for f in filas if f["ticket"]])
for c in sorted({f["cond"] for f in filas}):
    bloque("cond " + c, [f for f in filas if f["cond"] == c])
for c in ("serif", "sans", "mono"):
    bloque("clase " + c, [f for f in filas if f["clase"] == c])

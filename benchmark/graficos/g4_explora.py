"""Explora en AJUSTE qué rasgos de F2 predicen que el modelo lo supera (sintético, alcance de F2)."""
import sys, json, collections
sys.path.insert(0, '.')
import g4_medir as G, puntuar as P
fs = [f for f in G.cargar_conjunto('s50001', 'ajuste') if f['tipo'] != 'lineas']
rows = []
for f in fs:
    m = G.puntuar_modelo(f, 0.0)['rms_f1']; a = f['f2']['rms_f1']; fa = f['fa']
    rows.append((a, m, fa))
print('n', len(rows), 'F2', sum(r[0] for r in rows)/len(rows), 'modelo', sum(r[1] for r in rows)/len(rows))
def rep(nombre, clave):
    g = collections.defaultdict(list)
    for a, m, fa in rows: g[clave(fa)].append((a, m))
    for k, v in sorted(g.items(), key=lambda x: str(x[0])):
        print(f'{nombre}={k}: n={len(v)} f2={sum(x[0] for x in v)/len(v):.3f} modelo={sum(x[1] for x in v)/len(v):.3f} techo={sum(max(x) for x in v)/len(v):.3f}')
rep('tipo_leido', lambda fa: fa['tipo_leido'])
rep('escala', lambda fa: fa['escala'])
rep('impreso', lambda fa: 'impreso' in fa['origenes_ok'])
rep('conf', lambda fa: round(min(fa['conf'], 0.99) * 10) / 10)
rep('dud', lambda fa: 0 if fa['n_todo'] == fa['n_ok'] else 1)
rep('deg', lambda fa: fa.get('deg'))
rep('tipo', lambda fa: fa['tipo'])

print('--- reglas extra: F2 se queda solo si basta Y (impreso O conf>=c)')
import numpy as np
for c in (0.0, 0.8, 0.9, 0.95, 0.99, 1.01):
    res, seg = [], []
    for f in fs:
        fa = f['fa']
        ok = G.f2_basta(fa['n_ok'], fa['n_todo'], fa['conf'], (1, 0, .5)) and fa['tipo_leido'] != 'desconocido' and ('impreso' in fa['origenes_ok'] or fa['conf'] >= c)
        if ok: res.append(f['f2']); seg.append(f['seg_f2'])
        else: res.append(G.puntuar_modelo(f, 0.0)); seg.append(f['seg_f2'] + f['seg_m'])
    r = P.agregar(res)
    print(c, round(r['rms_f1'], 3), 'inv', round(r['pct_inventado'], 1), 'seg', round(float(np.mean(seg)), 1))

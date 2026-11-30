"""H4: coma contra punto por geometría (H3 de glifos) evaluada a nivel de PÁGINA con umbral estricto.

Reusa benchmark/glifos (features_doc, modelo logístico de coma/punto). El modelo se entrena SOLO con cachés de CORD
y sintético (features ya calculados), nunca con las páginas evaluadas. Mide CER de página pareado (IC95 bootstrap por
página) y cambios buenos/malos. Uso:
  h4_paginas.py --cache P.pkl --tabla T.json --entrena fb_cord_aj.pkl,fb_cord_te.pkl,... [--taus 0.5,0.7,0.8,0.9]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

GL = Path(__file__).resolve().parents[1] / "glifos"
sys.path.insert(0, str(GL))
import comun  # noqa: E402
import fusion_h1 as fu  # noqa: E402
import h1b  # noqa: E402
import h3  # noqa: E402
import nucleo  # noqa: E402
import paginas_eval as pe  # noqa: E402

import metricas  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
ap.add_argument("--tabla", required=True)
ap.add_argument("--entrena", required=True)
ap.add_argument("--taus", default="0.5,0.7,0.8,0.9")
ap.add_argument("--palabras", action="store_true", help="banco sin orden de lectura: solo cuenta cambios (sin CER de página)")
a = ap.parse_args()
tab = nucleo.tabla(a.tabla)
h3.PAR = (tab.index(","), tab.index("."))
docs = [d for d in comun.cargar(Path(a.cache)) if d["lineas"]]
for d in docs:
    pe.asignar_gt_lineas(d) if d.get("gt_pagina") else None
feats = [h1b.features_doc(d, tab) for d in docs]
tr = [d for f in a.entrena.split(",") if f for d in comun.cargar(Path(f))]
X, y = h3.dataset3(tr)
print("pares entrenamiento", len(y), "positivos", int(y.sum()), "páginas", len(docs))
mod = fu.ajustar(X, y, 3.0)
base = []
for d in docs:
    base.append(metricas.cer(d["gt_pagina"], pe.texto_pagina(d, [l["texto"] for l in d["lineas"]])) if d.get("gt_pagina") and not a.palabras else 0.0)
base = np.array(base)
for tau in [float(t) for t in a.taus.split(",")]:
    dec = h3.decisor3(mod, tau)
    desp, cm, n_cambiadas = [], dict(mal_bien=0, bien_mal=0, mal_mal=0), 0
    for d, f in zip(docs, feats):
        nuevos, c = pe.textos_corregidos(d, f, tab, dec)
        for k in cm:
            cm[k] += c[k]
        n_cambiadas += sum(1 for l, t in zip(d["lineas"], nuevos) if t != "".join(nucleo.texto_de(nucleo.decodificar(l["probs"], l["ancho_lote"]), tab)))
        desp.append(metricas.cer(d["gt_pagina"], pe.texto_pagina(d, nuevos)) if d.get("gt_pagina") and not a.palabras else 0.0)
    desp = np.array(desp)
    if a.palabras:
        print(f"tau={tau}: líneas cambiadas {n_cambiadas} ; bien {cm['mal_bien']} mal {cm['bien_mal']} (sin anclas fiables en banco sin orden)")
        continue
    m, lo, hi = comun.bootstrap_pareado(base, desp)
    print(f"tau={tau}: CER {base.mean():.4f}->{desp.mean():.4f} d={m*100:+.3f}pp [{lo*100:+.3f},{hi*100:+.3f}] líneas cambiadas {n_cambiadas} "
          f"mal->bien {cm['mal_bien']} bien->mal {cm['bien_mal']} mal->mal {cm['mal_mal']} mejoran {(desp<base-1e-9).sum()} empeoran {(desp>base+1e-9).sum()}")

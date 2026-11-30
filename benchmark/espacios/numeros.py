"""Cuenta qué pasa con los NÚMEROS cuando se enciende LEGERE_ESPACIOS (corridas de ``pareado.py``).

  python -X utf8 numeros.py TRABAJO.json OFF.jsonl ON.jsonl [CORPUS_FASE0]

Por banco: fichas con algún dígito (separadas por espacio) que desaparecen / aparecen; fichas numéricas de la
verdad leídas exactas (bolsa por imagen) con la opción apagada y encendida, con IC95 pareado por imagen;
y cuántas de las fichas cambiadas eran «fichas numéricas de la verdad». Solo conteos.
GT 172: la verdad es el archivo ``gt`` de cada elemento (ruta relativa a CORPUS_FASE0); XFUND: ``palabras``.
"""
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np


def leer(p):
    out = {}
    for ln in Path(p).read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        if "error" not in r:
            out[r["clave"]] = r.get("texto", "")
    return out


def num(tokens):
    return [t for t in tokens if any(c.isdigit() for c in t)]


def toks(s):
    return unicodedata.normalize("NFC", s).split()


def main():
    trabajo = {t["clave"]: t for t in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))}
    A, B = leer(sys.argv[2]), leer(sys.argv[3])
    corpus = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    claves = [k for k in trabajo if k in A and k in B]
    perd, gan = Counter(), Counter()
    filas = []
    for k in claves:
        t = trabajo[k]
        if "palabras" in t:
            gt = toks(" ".join(t["palabras"]))
        elif corpus is not None:
            gt = toks((corpus / t["gt"]).read_text(encoding="utf-8"))
        else:
            gt = []
        gn = Counter(num(gt))
        na, nb = Counter(num(toks(A[k]))), Counter(num(toks(B[k])))
        perd.update(na - nb)
        gan.update(nb - na)
        ha, hb = sum((gn & na).values()), sum((gn & nb).values())
        filas.append((ha, hb, sum(gn.values()), sum(na.values()), sum(nb.values())))
    f = np.array(filas, float)
    n_perd, n_gan = sum(perd.values()), sum(gan.values())
    print(f"{len(claves)} imágenes; fichas con dígitos que desaparecen {n_perd}, que aparecen {n_gan}")
    if f[:, 2].sum():
        ha, hb, g = f[:, 0].sum(), f[:, 1].sum(), f[:, 2].sum()
        print(f"fichas numéricas de la verdad leídas exactas: apagada {int(ha)}/{int(g)} ({100*ha/g:.2f} %), "
              f"encendida {int(hb)}/{int(g)} ({100*hb/g:.2f} %), neto {int(hb-ha):+d}")
        rng = np.random.default_rng(11)
        d = []
        for _ in range(3000):
            ix = rng.integers(0, len(f), len(f))
            s = f[ix]
            d.append(100 * (s[:, 1].sum() - s[:, 0].sum()) / max(s[:, 2].sum(), 1))
        print(f"delta recall de fichas numéricas {100*(hb-ha)/g:+.3f} pp IC95 [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
        # precisión: fichas numéricas emitidas que están en la verdad
        pa, pb = f[:, 3].sum(), f[:, 4].sum()
        print(f"fichas numéricas emitidas: apagada {int(pa)}, encendida {int(pb)} (precisión {100*ha/max(pa,1):.2f} -> {100*hb/max(pb,1):.2f} %)")


if __name__ == "__main__":
    main()

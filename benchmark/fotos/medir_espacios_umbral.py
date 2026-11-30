r"""Barrido del umbral de espacios (``LEGERE_ESPACIOS``) contra la verdad: espacios omitidos y sobrantes.

    LEGERE_DESCARGAS=<descargas> LEGERE_MODELOS=<modelos> .venv\Scripts\python.exe -I -X utf8 \
        benchmark\fotos\medir_espacios_umbral.py --banco cord_train --n 100 --umbrales 1.5,1.0,0.8,0.7,0.6 --salida e.json

Solo OCR (sin PDF). Una fila por (imagen, umbral): omitidos, sobrantes, espacios de la verdad y CER. Con ``--mono U``
fija ademas ``LEGERE_ESPACIOS_MONO=U`` (si la variable existe en la rama) en cada umbral.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--umbrales", default="1.5,1.0,0.8,0.7,0.6")
    ap.add_argument("--mono", default="")
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    import metricas
    from medir_tickettrans import banco, espacios_vs_verdad
    from legereocr import Legere
    leg = Legere(modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
    items = banco(a.banco, a.n)
    umbrales = a.umbrales.split(",")
    filas = []
    for k, it in enumerate(items):
        for u in umbrales:
            os.environ["LEGERE_ESPACIOS"] = u
            if a.mono:
                os.environ["LEGERE_ESPACIOS_MONO"] = a.mono
            doc = leg.analizar(it["img"])
            texto = " ".join(ln.texto for ln in doc.paginas[0].lineas)
            om, ex, tot = espacios_vs_verdad(it["gt"], texto)
            filas.append({"id": it["id"], "u": u, "om": om, "ex": ex, "tot": tot,
                          "cer": metricas.cer(it["gt"], texto)})
        print(k, it["id"], flush=True)
    Path(a.salida).write_text(json.dumps(filas), encoding="utf-8")
    leg.cerrar()


if __name__ == "__main__":
    main()

r"""Cuenta, SOLO como cifras, cuántas páginas del corpus real (solo lectura) enciende cada bandera fotométrica.

No imprime ni guarda nombres, rutas ni texto. Uso:
  .venv\Scripts\python.exe -I benchmark\restauracion\fotometria\contar_banderas_reales.py --raiz <corpus-real-a> --salida r.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("LEGERE_ARENA", "0")

BANDERAS = ("lavada", "oscura", "iluminacion_desigual", "bajo_contraste")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--max-paginas", type=int, default=60)
    a = ap.parse_args()
    from legereocr import pre
    from legereocr.ingesta.imagenes import leer_imagen
    from legereocr.ingesta.pdf import iterar_paginas_pdf
    filas = []
    for f in sorted(a.raiz.rglob("*")):
        if not f.is_file():
            continue
        suf = f.suffix.lower()
        try:
            if suf == ".pdf":
                it = ((p.texto_nativo is not None, p.cargar_imagen) for p in iterar_paginas_pdf(f))
            elif suf in (".jpg", ".jpeg", ".png"):
                it = iter([(False, lambda f=f: leer_imagen(f))])
            else:
                continue
            n = 0
            for nativa, carga in it:
                n += 1
                if n > a.max_paginas:
                    break
                if nativa:                                    # las nativas no pasan por OCR ni por pre
                    filas.append({"nativa": True})
                    continue
                try:
                    d = pre.diagnosticar(carga())
                except Exception:                              # noqa: BLE001
                    continue
                filas.append({"nativa": False, **{b: bool(d[b]) for b in BANDERAS},
                              "sombra_moderada": float(d["sombra"]) > pre.diagnostico.UMBRAL_SOMBRA_MODERADA,
                              "foto": bool(d.get("foto")), "contraste_tinta": float(d["contraste_tinta"]),
                              "brillo": float(d["brillo_medio"])})
        except Exception:                                      # noqa: BLE001
            continue
        print(len(filas), flush=True)
    esc = [x for x in filas if not x["nativa"]]
    res = {"paginas": len(filas), "escaneadas": len(esc)}
    for b in BANDERAS + ("sombra_moderada", "foto"):
        res[b] = sum(x[b] for x in esc)
    res["alguna_de_las_4"] = sum(any(x[b] for b in BANDERAS) for x in esc)
    res["contraste_tinta_<60"] = sum(x["contraste_tinta"] < 60 for x in esc)
    res["brillo_<60"] = sum(x["brillo"] < 60 for x in esc)
    for u in (10, 20, 30, 40, 50):
        res[f"contraste_tinta_<{u}"] = sum(x["contraste_tinta"] < u for x in esc)
    res["contraste_tinta_<100"] = sum(x["contraste_tinta"] < 100 for x in esc)
    res["rescate_actual(ct<60|oscura|tenue)"] = sum(x["contraste_tinta"] < 60 or x["brillo"] < 90 for x in esc)
    res["rescate_ampliado(ct<100|brillo<90)"] = sum(x["contraste_tinta"] < 100 or x["brillo"] < 90 for x in esc)
    res["rescate_ampliado+sombra"] = sum(x["contraste_tinta"] < 100 or x["brillo"] < 90 or x["iluminacion_desigual"] for x in esc)
    a.salida.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    main()

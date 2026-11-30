"""Negativos para la puerta de anclaje: recortes Picture / Table / Text de DocLayNet (muestra de 300 páginas).

    python -I negativos_doclaynet.py CARPETA_DOCLAYNET SALIDA [--semilla 70001]

Particiona por COLECCION (documentos de una misma colección nunca caen en AJUSTE y PRUEBA a la vez). Escribe
``png/*.png`` y ``verdad.json`` (``tipo`` = neg_picture | neg_table | neg_text, ``particion``, ``coleccion``).
Los recortes son datos públicos y quedan fuera del repo.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

CLASES = {7: ("neg_picture", 18), 9: ("neg_table", 15), 10: ("neg_text", 15)}   # por partición
MIN_ANCHO, MIN_ALTO = 60, 30


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("doclaynet")
    ap.add_argument("salida")
    ap.add_argument("--semilla", type=int, default=70001)
    a = ap.parse_args()
    raiz = Path(a.doclaynet)
    paginas = json.loads((raiz / "muestra300" / "gt.json").read_text(encoding="utf8"))["paginas"]
    colecciones = sorted({p["coleccion"] for p in paginas})
    part = {c: ("ajuste" if i % 2 == 0 else "prueba") for i, c in enumerate(colecciones)}
    cand: dict[tuple, list] = {}
    for p in paginas:
        for cl, caja in zip(p["clases"], p["cajas"]):
            if cl in CLASES and caja[2] - caja[0] >= MIN_ANCHO and caja[3] - caja[1] >= MIN_ALTO:
                cand.setdefault((cl, part[p["coleccion"]]), []).append((p, caja))
    r = random.Random(a.semilla)
    sal = Path(a.salida)
    (sal / "png").mkdir(parents=True, exist_ok=True)
    banco = []
    for (cl, pt), lst in sorted(cand.items()):
        nombre, n = CLASES[cl]
        for k, (p, caja) in enumerate(r.sample(lst, min(n, len(lst)))):
            img = cv2.imdecode(np.fromfile(str(raiz / "muestra300" / p["archivo"]), np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            x0, y0, x1, y1 = (int(round(c)) for c in caja)
            rec = img[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
            idn = f"{nombre}_{pt}_{k:02d}"
            ok, buf = cv2.imencode(".png", rec)
            (sal / "png" / f"{idn}.png").write_bytes(buf.tobytes())
            banco.append({"id": idn, "archivo": f"png/{idn}.png", "tipo": nombre, "particion": pt,
                          "coleccion": p["coleccion"], "tabla": []})
    (sal / "verdad.json").write_text(json.dumps(banco, ensure_ascii=False), encoding="utf8")
    from collections import Counter
    print(Counter((e["tipo"], e["particion"]) for e in banco))


if __name__ == "__main__":
    main()

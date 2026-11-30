"""Paneles a la vista de los renglones que cambian: recorte original | tras ajustar_vertical ANTES | tras DESPUES, con textos.

  python -I benchmark/invertido/verif_panel.py PUNTUACION.json SALIDA.png [--n 8] [--orden peor|inventados|mejor] [--clave K]

Lee los ``casos`` de verif_puntuar.py. El recorte se rehace como rectangulo de la caja del renglon (con 25 % de alto de aire
arriba y abajo, parecido al que da el detector) y se le aplica ``ajustar_vertical`` con LEGERE_REGLA_CONTINUA=0 y por defecto
(PAQUETE por --paquete). La imagen se lleva al ancho corregido de la pagina antes de recortar.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("puntuacion", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--orden", default="peor")
    ap.add_argument("--clave", default="")
    ap.add_argument("--paquete", default="")
    a = ap.parse_args()
    if a.paquete:
        sys.path.insert(0, a.paquete)
    from legereocr.motores.recorte import ajustar_vertical
    casos = json.loads(a.puntuacion.read_text(encoding="utf-8"))["casos"]
    if a.clave:
        casos = [c for c in casos if c["clave"] == a.clave]
    if a.orden == "inventados":
        casos = [c for c in casos if c["cer_despues"] >= 0.5 > c["cer_antes"]]
    key = (lambda c: -(c["cer_despues"] - c["cer_antes"])) if a.orden != "mejor" else (lambda c: c["cer_despues"] - c["cer_antes"])
    casos = sorted(casos, key=key)[: a.n]
    filas = []
    for c in casos:
        im = Image.open(c["ruta"]).convert("RGB").resize(tuple(c["dim"]))
        x0, y0, x1, y1 = (int(v) for v in c["caja"])
        m = max(2, int((y1 - y0) * 0.25))
        rc = np.asarray(im)[max(0, y0 - m):y1 + m, max(0, x0 - 4):x1 + 4][:, :, ::-1].copy()      # BGR como el motor
        os.environ["LEGERE_REGLA_CONTINUA"] = "0"
        r0 = ajustar_vertical(rc)
        os.environ.pop("LEGERE_REGLA_CONTINUA", None)
        r1 = ajustar_vertical(rc)
        crops = [Image.fromarray(x[:, :, ::-1]) for x in (rc, r0, r1)]
        f = max(1, min(6, 700 // max(1, rc.shape[1])))
        crops = [x.resize((x.width * f, x.height * f)) for x in crops]
        w = max(x.width for x in crops)
        alto = sum(x.height + 4 for x in crops) + 54
        fila = Image.new("RGB", (max(w, 760), alto), "white")
        d = ImageDraw.Draw(fila)
        y = 0
        for etiqueta, x in zip(("orig", "antes", "despues"), crops):
            fila.paste(x, (40, y))
            d.text((0, y + 2), etiqueta, fill=(160, 0, 0))
            y += x.height + 4
        d.text((0, y), f"{c['clave']} cer {c['cer_antes']}->{c['cer_despues']} alto {rc.shape[0]}/{r0.shape[0]}/{r1.shape[0]}", fill=(0, 0, 0))
        d.text((0, y + 14), f"GT: {c['gt'][:90]}", fill=(0, 100, 0))
        d.text((0, y + 28), f"antes: {c['antes'][:90]} | despues: {c['despues'][:90]}", fill=(0, 0, 160))
        filas.append(fila)
    if not filas:
        print("sin casos")
        return 0
    W = max(f.width for f in filas)
    H = sum(f.height + 8 for f in filas)
    lienzo = Image.new("RGB", (W, H), (235, 235, 235))
    y = 0
    for f in filas:
        lienzo.paste(f, (0, y))
        y += f.height + 8
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    lienzo.save(a.salida)
    print(len(filas), "paneles")
    return 0


if __name__ == "__main__":
    sys.exit(main())

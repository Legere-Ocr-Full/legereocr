"""Recortes REALES antes/despues de ajustar_vertical en las paginas indicadas (envoltura sobre el pipeline, mismo codigo).

  python -I benchmark/invertido/verif_recortes.py TRABAJO.json DIR_SALIDA CLAVE [CLAVE ...] [--paquete DIR] [--todos]

Por pagina corre ``analizar`` y, en cada llamada a ``ajustar_vertical``, guarda el recorte de entrada y lo que sale con
LEGERE_REGLA_CONTINUA=0 y con el defecto; solo los que CAMBIAN de alto (o todos con --todos). Un PNG por pagina:
cada fila = entrada | antes | despues, con las alturas. Ademas lee cada version con el reconocedor de la sesion si se
pide --leer (texto antes/despues bajo cada fila). DIR_SALIDA va FUERA del repo.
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
    ap.add_argument("trabajo")
    ap.add_argument("salida", type=Path)
    ap.add_argument("claves", nargs="+")
    ap.add_argument("--paquete", default="")
    ap.add_argument("--todos", action="store_true")
    ap.add_argument("--leer", action="store_true")
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_MODELOS_DIR")]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    if a.paquete:
        sys.path.insert(0, a.paquete)
    import legereocr.api as api
    from legereocr import Legere
    trab = {t["clave"]: t for t in json.loads(Path(a.trabajo).read_text(encoding="utf-8"))}
    lg = Legere(**({"modelos_dir": os.environ["LEGERE_MODELOS"]} if os.environ.get("LEGERE_MODELOS") else {}))
    orig = api.ajustar_vertical
    capt = []

    def envoltura(rc, *args, **kw):
        os.environ["LEGERE_REGLA_CONTINUA"] = "0"
        r0 = orig(rc, *args, **kw)
        os.environ.pop("LEGERE_REGLA_CONTINUA", None)
        r1 = orig(rc, *args, **kw)
        if a.todos or r0.shape != r1.shape:
            capt.append((rc.copy(), r0.copy(), r1.copy()))
        return r1
    api.ajustar_vertical = envoltura
    a.salida.mkdir(parents=True, exist_ok=True)
    for clave in a.claves:
        capt.clear()
        lg.analizar(trab[clave]["ruta"], **({"paginas": slice(trab[clave]["pagina"], trab[clave]["pagina"] + 1)} if "pagina" in trab[clave] else {}))
        filas = []
        for rc, r0, r1 in capt:
            f = max(1, min(6, 700 // max(1, rc.shape[1])))
            ims = [Image.fromarray(x[:, :, ::-1] if x.ndim == 3 else x).convert("RGB") for x in (rc, r0, r1)]
            ims = [i.resize((i.width * f, i.height * f)) for i in ims]
            w = max(i.width for i in ims)
            fila = Image.new("RGB", (w + 80, sum(i.height + 4 for i in ims) + 16), "white")
            d = ImageDraw.Draw(fila)
            y = 0
            for et, i, x in zip(("ent", "antes", "desp"), ims, (rc, r0, r1)):
                fila.paste(i, (60, y))
                d.text((0, y + 2), f"{et} {x.shape[0]}", fill=(160, 0, 0))
                y += i.height + 4
            filas.append(fila)
        if not filas:
            print(clave, "ningun recorte cambia")
            continue
        H = sum(f.height + 6 for f in filas)
        lienzo = Image.new("RGB", (max(f.width for f in filas), H), (225, 225, 225))
        y = 0
        for f in filas:
            lienzo.paste(f, (0, y))
            y += f.height + 6
        lienzo.save(a.salida / f"recortes_{clave}.png")
        print(clave, len(filas), "recortes cambian")
    return 0


if __name__ == "__main__":
    sys.exit(main())

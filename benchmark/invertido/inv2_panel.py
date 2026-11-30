"""Panel FIEL de recortes: la entrada de ``ajustar_vertical`` en el pipeline real y lo que sale con cada variante.

  python -I benchmark/invertido/inv2_panel.py TRABAJO.json DIR_SALIDA "base=K=V" "v0=" "h2=LEGERE_EXP_RC=h2" -- CLAVE [CLAVE...]
         [--paquete DIR] [--todos] [--max N]

Por pagina, cada recorte cuyo alto cambia entre variantes se dibuja como filas (entrada, variante...) con su alto y el texto
que lee el reconocedor de la sesion sobre ese recorte (misma lectura que el pipeline). DIR_SALIDA va FUERA del repo.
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
    ap.add_argument("variantes", nargs="+")
    ap.add_argument("--claves", nargs="+", required=True)
    ap.add_argument("--paquete", default="")
    ap.add_argument("--todos", action="store_true")
    ap.add_argument("--max", type=int, default=12)
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_MODELOS_DIR")]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    var = {}
    for v in a.variantes:
        n, _, r = v.partition("=")
        var[n] = dict(p.split("=", 1) for p in r.split(";") if p)
    todas = {k for v in var.values() for k in v}
    if a.paquete:
        sys.path.insert(0, a.paquete)
    import legereocr.api as api
    from legereocr import Legere
    trab = {t["clave"]: t for t in json.loads(Path(a.trabajo).read_text(encoding="utf-8"))}
    lg = Legere(**({"modelos_dir": os.environ["LEGERE_MODELOS"]} if os.environ.get("LEGERE_MODELOS") else {}))
    _, rec, _ = lg._asegurar_motores()
    orig = api.ajustar_vertical
    capt = []

    def aplicar(nombre, rc):
        for k in todas:
            os.environ.pop(k, None)
        os.environ.update(var[nombre])
        try:
            return orig(rc)
        finally:
            for k in todas:
                os.environ.pop(k, None)

    def envoltura(rc, *args, **kw):
        salidas = {n: aplicar(n, rc) for n in var}
        if a.todos or len({s.shape for s in salidas.values()}) > 1:
            capt.append((rc.copy(), salidas))
        return salidas[list(var)[1] if len(var) > 1 else list(var)[0]]
    api.ajustar_vertical = envoltura

    def leer(x):
        dummy = np.full((40, 200, 3), 255, np.uint8)
        caja = np.array([[0, 0], [x.shape[1], 0], [x.shape[1], x.shape[0]], [0, x.shape[0]]], np.float32)
        r = rec.reconocer(dummy, [caja], recortes=[np.ascontiguousarray(x)])
        return f"{r[0].texto} ({r[0].confianza:.2f})" if r else ""

    a.salida.mkdir(parents=True, exist_ok=True)
    for clave in a.claves:
        capt.clear()
        t = trab[clave]
        lg.analizar(t["ruta"], **({"paginas": slice(t["pagina"], t["pagina"] + 1)} if "pagina" in t else {}))
        filas = []
        for rc, sal in capt[: a.max]:
            f = max(1, min(6, 700 // max(1, rc.shape[1])))
            partes = [("ent", rc, "")] + [(n, s, leer(s)) for n, s in sal.items()]
            ims = [Image.fromarray(x[:, :, ::-1] if x.ndim == 3 else x).convert("RGB") for _, x, _ in partes]
            ims = [i.resize((i.width * f, i.height * f)) for i in ims]
            w = max(i.width for i in ims)
            fila = Image.new("RGB", (w + 70, sum(i.height + 14 for i in ims) + 4), "white")
            d = ImageDraw.Draw(fila)
            y = 0
            for (et, x, txt), i in zip(partes, ims):
                d.text((0, y + 2), f"{et} {x.shape[0]}", fill=(160, 0, 0))
                fila.paste(i, (66, y))
                d.text((70, y + i.height + 1), txt[:110], fill=(0, 0, 160))
                y += i.height + 14
            filas.append(fila)
        if not filas:
            print(clave, "ningun recorte cambia")
            continue
        lienzo = Image.new("RGB", (max(f.width for f in filas), sum(f.height + 6 for f in filas)), (225, 225, 225))
        y = 0
        for f in filas:
            lienzo.paste(f, (0, y))
            y += f.height + 6
        lienzo.save(a.salida / f"panel_{clave.replace('/', '_')}.png")
        print(clave, len(capt), "recortes cambian")
    return 0


if __name__ == "__main__":
    sys.exit(main())

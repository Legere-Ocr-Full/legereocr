"""Corpus real (SOLO LECTURA, SOLO CONTEOS): renglones cuyo recorte cambia con la regla continua y su confianza.

  python -I benchmark/invertido/verif_real.py lista SALIDA.json [--n 300]      (LEGERE_CORPUS_REAL = carpeta del corpus)
  python -I benchmark/invertido/verif_real.py puntuar LISTA.json RESULTADOS.jsonl [--vis DIR] [--top 20]

``lista``: muestra determinista (semilla 42) de paginas de PDF/imagenes, claves anonimas. ``puntuar``: conteos; con --vis
guarda en DIR los recortes (antes | despues, ampliados) de los renglones con mayor caida de confianza para MIRARLOS a
mano (DIR queda FUERA del repo). Nada de nombres ni contenido sale por la consola ni va a archivos versionables.
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path


def lista(a) -> int:
    import pypdfium2 as pdfium
    raiz = Path(os.environ["LEGERE_CORPUS_REAL"])
    paginas = []
    for p in sorted(raiz.rglob("*")):
        if p.suffix.lower() == ".pdf":
            try:
                n = len(pdfium.PdfDocument(str(p)))
            except Exception:  # noqa: BLE001
                continue
            paginas += [{"ruta": str(p), "pagina": i} for i in range(n)]
        elif p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            paginas.append({"ruta": str(p), "pagina": 0})
    random.Random(42).shuffle(paginas)
    sel = sorted(paginas[: a.n], key=lambda t: (t["ruta"], t["pagina"]))
    for i, t in enumerate(sel):
        t["clave"], t["banco"] = f"real_{i:03d}", "real"
    Path(a.salida).write_text(json.dumps(sel), encoding="utf-8")
    print(len(paginas), "paginas en el corpus;", len(sel), "en la muestra")
    return 0


def _pagina_a_imagen(t, ancho):
    import numpy as np
    import pypdfium2 as pdfium
    from PIL import Image
    if t["ruta"].lower().endswith(".pdf"):
        pg = pdfium.PdfDocument(t["ruta"])[t["pagina"]]
        return pg.render(scale=ancho / pg.get_width()).to_pil().convert("RGB")
    return Image.open(t["ruta"]).convert("RGB")


def puntuar(a) -> int:
    import numpy as np
    from PIL import Image, ImageDraw
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from verif_puntuar import emparejar
    trab = {t["clave"]: t for t in json.loads(Path(a.lista).read_text(encoding="utf-8"))}
    n_pag = n_lin = cambia = sin_pareja = pag_cambia = 0
    conf_a, conf_d, caidas = [], [], []
    ms_a, ms_d = [], []
    for ln in Path(a.resultados).read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        if "error" in r["antes"] or "error" in r["despues"]:
            continue
        n_pag += 1
        pares, sa, sd = emparejar(r["antes"]["lineas"], r["despues"]["lineas"])
        n_lin += len(r["antes"]["lineas"])
        sin_pareja += len(sa) + len(sd)
        conf_a += [l["c"] for l in r["antes"]["lineas"]]
        conf_d += [l["c"] for l in r["despues"]["lineas"]]
        ms_a.append(r["antes"]["ms_ajuste"]); ms_d.append(r["despues"]["ms_ajuste"])
        k = 0
        for la, ld in pares:
            if la["t"] != ld["t"] or abs(la["c"] - ld["c"]) > 1e-6:
                k += 1
                caidas.append((ld["c"] - la["c"], r["clave"], la, ld, [r["antes"]["ancho"], r["antes"]["alto"]]))
        cambia += k
        pag_cambia += k > 0
    caidas.sort(key=lambda x: x[0])
    res = {"paginas": n_pag, "paginas_con_cambio": pag_cambia, "renglones": n_lin, "renglones_cambian": cambia,
           "renglones_sin_pareja": sin_pareja, "conf_media": [float(np.mean(conf_a)), float(np.mean(conf_d))],
           "renglones_conf_baja": sum(c[0] < -0.05 for c in caidas), "renglones_conf_sube": sum(c[0] > 0.05 for c in caidas),
           "ms_ajuste_pagina": [float(np.mean(ms_a)), float(np.mean(ms_d))]}
    print(json.dumps(res, indent=1))
    if a.vis:
        vis = Path(a.vis)
        vis.mkdir(parents=True, exist_ok=True)
        cache = {}
        for i, (dc, clave, la, ld, dim) in enumerate(caidas[: a.top]):
            t = trab[clave]
            if clave not in cache:
                cache = {clave: _pagina_a_imagen(t, dim[0])}
            im = cache[clave]
            sx = im.width / dim[0]
            x0, y0, x1, y1 = (int(v * sx) for v in la["b"])
            m = int((y1 - y0) * 0.6)
            rc = im.crop((max(0, x0 - 6), max(0, y0 - m), min(im.width, x1 + 6), min(im.height, y1 + m)))
            f = max(1, int(900 / max(1, rc.width)))
            rc = rc.resize((rc.width * f, rc.height * f))
            Image.fromarray(np.asarray(rc)).save(vis / f"caida_{i:02d}.png")
            (vis / f"caida_{i:02d}.json").write_text(json.dumps({"clave": clave, "d_conf": round(dc, 3), "antes": la["t"],
                                                                 "despues": ld["t"], "conf": [la["c"], ld["c"]]},
                                                                ensure_ascii=False), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("lista")
    a1.add_argument("salida")
    a1.add_argument("--n", type=int, default=300)
    a2 = sub.add_parser("puntuar")
    a2.add_argument("lista")
    a2.add_argument("resultados")
    a2.add_argument("--vis", default="")
    a2.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    return lista(a) if a.cmd == "lista" else puntuar(a)


if __name__ == "__main__":
    sys.exit(main())

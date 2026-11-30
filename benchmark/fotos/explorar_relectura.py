r"""Exploracion de la senal de relectura: muchas variantes del recorte de cada renglon de confianza < 0.95 de una foto,
con su texto y confianza, para ver CUAL separa «CER >= 0.3» mejor que la confianza. Vuelca un JSON; el AUC se calcula aparte.

    LEGERE_DESCARGAS=<descargas> LEGERE_MODELOS=<modelos> .venv\Scripts\python.exe -I -X utf8 \
        benchmark\fotos\explorar_relectura.py --banco wr_ajuste --n 100 --salida expl.json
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


def variantes():
    import cv2
    import numpy as np

    def esc(f, interp=cv2.INTER_AREA):
        return lambda r: cv2.resize(r, None, fx=f, fy=f, interpolation=interp if f < 1 else cv2.INTER_CUBIC)

    def estira(fx):
        return lambda r: cv2.resize(r, None, fx=fx, fy=1.0, interpolation=cv2.INTER_AREA if fx < 1 else cv2.INTER_CUBIC)

    def blur(s):
        return lambda r: cv2.GaussianBlur(r, (0, 0), s)

    def otsu(r):
        g = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
        _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)

    def jpeg(q):
        def f(r):
            ok, buf = cv2.imencode(".jpg", r, [cv2.IMWRITE_JPEG_QUALITY, q])
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return f

    def gira(g):
        def f(r):
            h, w = r.shape[:2]
            m = cv2.getRotationMatrix2D((w / 2, h / 2), g, 1.0)
            return cv2.warpAffine(r, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        return f

    def clahe(r):
        lab = cv2.cvtColor(r, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(2.0, (4, 4)).apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return {"e50": esc(0.5), "e70": esc(0.7), "e85": esc(0.85), "e120": esc(1.2), "e150": esc(1.5),
            "x85": estira(0.85), "x115": estira(1.15), "x70": estira(0.7), "x140": estira(1.4),
            "b10": blur(1.0), "b20": blur(2.0), "otsu": otsu, "j25": jpeg(25), "g+2": gira(2.0), "g-2": gira(-2.0),
            "clahe": clahe}


def main() -> None:
    import numpy as np
    from rapidfuzz import fuzz
    from rapidfuzz.distance import Levenshtein
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", default="wr_ajuste")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--ids", default="", help="solo estos ids (separados por coma), p. ej. wr_1655")
    a = ap.parse_args()
    from medir_tickettrans import banco
    from legereocr import Legere
    from legereocr.motores.reconocimiento import recortar_caja
    os.environ.update({"LEGERE_PAPEL_FUERA": "1", "LEGERE_PAPEL_CROMA": "1"})
    leg = Legere(modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
    rec = leg._asegurar_motores()[1]
    V = variantes()
    filas = []
    items = banco(a.banco, a.n)
    if a.ids:
        items = [it for it in items if it["id"] in a.ids.split(",")]
    for k, it in enumerate(items):
        doc, imagenes = leg._doc_e_imagenes(it["img"], None, None, con_figuras=False)
        pag = doc.paginas[0]
        if not ((pag.diagnostico or {}).get("foto") or (pag.diagnostico or {}).get("foto_correccion")):
            imagenes.__exit__(None, None, None)
            continue
        img = imagenes[pag.indice]
        verdad = ["".join(x.split()).lower() for x in it["gt_lineas"] if x.strip()]
        sel = [ln for ln in pag.lineas if ln.texto.strip() and ln.confianza < 0.95
               and (ln.caja[3] - ln.caja[1]) >= 4 and (ln.caja[2] - ln.caja[0]) >= 4
               and (ln.caja[3] - ln.caja[1]) <= 1.5 * (ln.caja[2] - ln.caja[0])]
        res = [{} for _ in sel]
        for nombre, fn in V.items():
            recs, cajas, idx = [], [], []
            for i, ln in enumerate(sel):
                x0, y0, x1, y1 = ln.caja
                c4 = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
                try:
                    r = fn(recortar_caja(img, c4))
                except Exception:      # noqa: BLE001
                    continue
                if r is None or r.size == 0 or min(r.shape[:2]) < 2:
                    continue
                recs.append(r); cajas.append(c4); idx.append(i)
            if not recs:
                continue
            for i, lr in zip(idx, rec.reconocer(img, cajas, recortes=recs)):
                res[i][nombre] = [Levenshtein.normalized_distance(sel[i].texto, lr.texto), float(lr.confianza), lr.texto]
        for ln, r in zip(sel, res):
            t = "".join(ln.texto.split()).lower()
            mejor = max((fuzz.partial_ratio(t, g) for g in verdad), default=0) / 100.0
            filas.append({"id": it["id"], "t": ln.texto[:30], "conf": float(ln.confianza), "n": len(t),
                          "ancho": ln.caja[2] - ln.caja[0], "alto": ln.caja[3] - ln.caja[1],
                          "cer": round(1 - mejor, 3), "v": {kk: vv[:2] for kk, vv in r.items()}})
        imagenes.__exit__(None, None, None)
        print(k, it["id"], len(sel), flush=True)
    Path(a.salida).write_text(json.dumps(filas), encoding="utf-8")
    leg.cerrar()


if __name__ == "__main__":
    main()

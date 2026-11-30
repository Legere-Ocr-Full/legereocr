"""Paneles original | Word antes | Word despues (con recorte ampliado de lo apartado). Los PNG van FUERA del repo.
Uso: python basura_paneles.py MANIFIESTO.json OCR.jsonl WORD.jsonl CARPETA_DOCX IDS.json SALIDA_DIR
IDS.json: lista de ids de pagina. Variables: LEGERE_WSL, LEGERE_WSL_DISTRO."""
import json, sys
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from render import a_pdf_libreoffice_lote, render_pdf  # noqa: E402
from basura_lib import clasificar  # noqa: E402

ALTO = 900


def _fit(im, alto):
    return cv2.resize(im, (max(1, int(im.shape[1] * alto / im.shape[0])), alto), interpolation=cv2.INTER_AREA)


def main():
    man = {m["id"]: m for m in json.loads(Path(sys.argv[1]).read_text("utf8"))}
    ocr = {r["id"]: r for r in (json.loads(l) for l in Path(sys.argv[2]).read_text("utf8").splitlines() if l.strip())}
    wd = {r["id"]: r for r in (json.loads(l) for l in Path(sys.argv[3]).read_text("utf8").splitlines() if l.strip())}
    car = Path(sys.argv[4]); ids = json.loads(Path(sys.argv[5]).read_text("utf8")); sal = Path(sys.argv[6])
    sal.mkdir(parents=True, exist_ok=True)
    items = [(f"{i}_{m}", car / f"{i}_{m}.docx") for i in ids for m in "01"]
    pdfs = a_pdf_libreoffice_lote(items, sal / "pdf", tam=10)
    for i in ids:
        m, oc, w = man[i], ocr[i], wd[i]
        orig = cv2.imdecode(np.fromfile(m["ruta"], np.uint8), cv2.IMREAD_COLOR)
        cl = {c["i"]: c for c in clasificar(m, oc)}
        for k in w["mov"]:
            if k in cl:
                x0, y0, x1, y1 = [int(v) for v in cl[k]["caja"]]
                cv2.rectangle(orig, (x0, y0), (x1, y1), (0, 0, 255), 2)
        cols = [_fit(orig, ALTO)]
        rend = {}
        for mod in "01":
            p = pdfs.get(f"{i}_{mod}")
            im = render_pdf(p, ancho_objetivo=int(ALTO * m["w"] / m["h"]))[0] if p else np.full((ALTO, 300, 3), 200, np.uint8)
            rend[mod] = _fit(im, ALTO)
            cols.append(rend[mod])
        sep = np.full((ALTO, 6, 3), 90, np.uint8)
        fila = np.hstack([cols[0], sep, cols[1], sep, cols[2]])
        if w["mov"]:
            xs = [cl[k]["caja"] for k in w["mov"] if k in cl]
            if xs:
                s = ALTO / m["h"]
                bx0 = max(0, int(min(b[0] for b in xs) * s) - 30); bx1 = int(max(b[2] for b in xs) * s) + 30
                by0 = max(0, int(min(b[1] for b in xs) * s) - 30); by1 = int(max(b[3] for b in xs) * s) + 30
                tr = [t[by0:by1, bx0:bx1] for t in (cols[0], rend["0"], rend["1"])]
                if all(t.size for t in tr):
                    h = min(300, max(t.shape[0] for t in tr))
                    zoom = [cv2.resize(t, (max(1, int(t.shape[1] * h / t.shape[0])), h)) for t in tr]
                    z = np.hstack([zoom[0], sep[:h], zoom[1], sep[:h], zoom[2]])
                    ancho = max(fila.shape[1], z.shape[1])
                    fila = np.vstack([np.pad(fila, ((0, 0), (0, ancho - fila.shape[1]), (0, 0)), constant_values=255),
                                      np.pad(z, ((0, 0), (0, ancho - z.shape[1]), (0, 0)), constant_values=255)])
        cv2.putText(fila, f"{i[-6:]} apartadas {len(w['mov'])}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imwrite(str(sal / f"{i}.png"), fila)
    print("paneles", len(ids))


if __name__ == "__main__":
    main()

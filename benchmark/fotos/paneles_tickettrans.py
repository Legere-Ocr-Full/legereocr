r"""Paneles original | antes | despues del PDF transcrito (render con pypdfium2, sin mezclar BGR/RGB).

    LEGERE_DESCARGAS=... LEGERE_MODELOS=... .venv\Scripts\python.exe -I -X utf8 \
        benchmark\fotos\paneles_tickettrans.py --banco wr_ajuste --ids wr_0152,wr_0360 --dir SALIDA [--n 200]
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--variantes", default="antes,despues")
    ap.add_argument("--alto", type=int, default=1000)
    a = ap.parse_args()
    import cv2
    import numpy as np
    import pypdfium2 as pdfium
    from medir_tickettrans import banco, fijar_variante

    from legereocr import Legere
    from legereocr.salidas.pdf_transcrito import pdf_transcrito
    leg = Legere(modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
    ids = set(a.ids.split(","))
    salida = Path(a.dir)
    salida.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="pan_"))
    for it in banco(a.banco, a.n):
        if it["id"] not in ids:
            continue
        orig = cv2.imdecode(np.fromfile(it["img"], np.uint8), 1)
        trozos = [orig]
        for variante_c in a.variantes.split(","):
            fijar_variante(variante_c)
            os.environ["LEGERE_FOTO_RELECTURA"] = "0.01"      # la senal se calcula siempre; el umbral se aplica al escribir
            doc, imagenes = leg._doc_e_imagenes(it["img"], None, None, con_figuras=True)
            fijar_variante(variante_c)
            pdf = tmp / f"{it['id']}_{variante_c}.pdf"
            with imagenes:
                pdf_transcrito(doc, pdf, imagenes=imagenes or None, idioma=leg._idioma, dominio=leg._dominio)
            d = pdfium.PdfDocument(str(pdf))
            im = np.array(d[0].render(scale=2.5).to_pil().convert("RGB"))[:, :, ::-1]
            d.close()
            trozos.append(np.ascontiguousarray(im))
        rz = [cv2.resize(t, (int(t.shape[1] * a.alto / t.shape[0]), a.alto)) for t in trozos]
        cv2.imwrite(str(salida / f"{it['id']}.png"), np.hstack(rz))
        print("ok", it["id"], flush=True)
    leg.cerrar()


if __name__ == "__main__":
    main()

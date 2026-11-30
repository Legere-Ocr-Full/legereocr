"""OCR de los rótulos del banco con la MISMA pasada que usa ``graficos=True`` (recorte sin motas y ampliado).

    python benchmark/graficos/ocr_banco_f2.py [--banco DIR] [--salida cache/ocr_f2.json] [--perfil auto]

Pesado: bajo ``benchmark/con_tope.py --gb 8``. Las cajas quedan en píxeles de la imagen del banco (sin escalar).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))


def main() -> None:
    from legereocr import Legere
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", default=str(AQUI / "banco"))
    ap.add_argument("--salida", default=str(AQUI / "cache" / "ocr_f2.json"))
    ap.add_argument("--perfil", default="auto")
    ap.add_argument("--solo-motas", action="store_true",
                    help="reutiliza la salida existente y rehace solo las imágenes con motas")
    a = ap.parse_args()
    banco = json.loads((Path(a.banco) / "verdad.json").read_text(encoding="utf8"))
    sal = Path(a.salida)
    out = json.loads(sal.read_text(encoding="utf8")) if a.solo_motas and sal.exists() else {}
    from legereocr.graficos.prep import tasa_de_motas
    with Legere(perfil=a.perfil) as leg:
        for i, e in enumerate(banco):
            img = cv2.imdecode(np.fromfile(str(Path(a.banco) / e["archivo"]), np.uint8), cv2.IMREAD_COLOR)
            if a.solo_motas and e["id"] in out and tasa_de_motas(img) <= 0.008:
                continue
            lineas = leg._ocr_recorte_grafico(img)
            out[e["id"]] = {"ancho": img.shape[1], "alto": img.shape[0], "lineas": [
                {"texto": ln.texto, "caja": [float(c) for c in ln.caja], "conf": float(ln.confianza),
                 "palabras": [{"texto": w.texto, "caja": [float(c) for c in w.caja]} for w in (ln.palabras or [])]}
                for ln in lineas]}
            if i % 25 == 0:
                print(i, flush=True)
    sal.parent.mkdir(parents=True, exist_ok=True)
    sal.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
    print("listo", len(out))


if __name__ == "__main__":
    main()

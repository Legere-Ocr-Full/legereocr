"""Compara reconocedores sobre las cajas VERDADERAS del banco CJK con ruido (``fuerte0``), con y sin mediana 3x3.

El rec de ``idioma=`` (``rec_v5_server``) frente a los PP-OCRv6 multilingües (tiny/small/medium) SIN el filtro latino.
    LEGERE_MODELOS=<modelos> python benchmark/idiomas/cjkruido_rec.py TRABAJO SALIDA.jsonl [--conds fuerte0]
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import cv2, numpy as np
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from cjkruido_e0 import cer

MODELOS = {"v5_server": "ch_PP-OCRv5_rec_server.onnx", "v5_mobile": "ch_PP-OCRv5_rec_mobile.onnx", "v6_medium": "PP-OCRv6_medium_rec.onnx",
           "v6_small": "PP-OCRv6_small_rec.onnx", "v6_tiny": "PP-OCRv6_tiny_rec.onnx"}
PRE = {"crudo": lambda i: i, "med3": lambda i: cv2.medianBlur(i, 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trabajo", type=Path); ap.add_argument("salida", type=Path); ap.add_argument("--conds", default="fuerte0")
    ap.add_argument("--modelos", default=",".join(MODELOS))
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k != "LEGERE_MODELOS"]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    from legereocr import Legere
    from legereocr.motores.reconocimiento import Reconocedor
    carpeta = Path(os.environ["LEGERE_MODELOS"])
    banco = [b for b in json.loads((a.trabajo / "banco_ruido.json").read_text(encoding="utf-8")) if b["cond"] in a.conds.split(",")]
    base = Legere(idioma="zh"); perfil = base._perfil
    recs = {k: Reconocedor(carpeta / MODELOS[k], None, perfil) for k in a.modelos.split(",")}
    with a.salida.open("w", encoding="utf-8") as out:
        for b in banco:
            img0 = cv2.imdecode(np.fromfile(b["png"], dtype=np.uint8), cv2.IMREAD_COLOR)
            cajas = [np.array([[x0 - 4, y0 - 4], [x1 + 4, y0 - 4], [x1 + 4, y1 + 4], [x0 - 4, y1 + 4]], dtype=np.float32) for x0, y0, x1, y1 in b["cajas"]]
            for np_, f in PRE.items():
                img = f(img0)
                for nm, rec in recs.items():
                    lin = rec.reconocer(img, cajas)
                    out.write(json.dumps({"var": f"{nm}_{np_}", "id": b["id"], "iso": b["iso"], "cond": b["cond"], "base": b["base"],
                                          "cer": round(cer("".join(b["lineas"]), "".join(l.texto for l in lin)), 5),
                                          "n": len(lin), "ngt": len(b["lineas"])}, ensure_ascii=False) + "\n")
            out.flush()
    base.cerrar()
    return 0

if __name__ == "__main__":
    sys.exit(main())

"""Techo del reconocedor con ruido: lee las cajas VERDADERAS (banco sin giro, ``fuerte0``) con variantes de preprocesado.

Separa detección de reconocimiento: la diferencia entre este CER y el de página completa (``cjkruido_e0``) es lo que
cuesta detectar/partir líneas.

    LEGERE_MODELOS=<modelos> python benchmark/idiomas/cjkruido_techo.py TRABAJO SALIDA.jsonl [--conds fuerte0,media]
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import cv2, numpy as np
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from cjkruido_e0 import cer, _afilar, _pos_nlm, _enc, _bil, _med, _gauss, _otsu

VAR = {
    "crudo": lambda i: i, "med3": _med(3), "bil": _bil(5, 35, 5), "bil9": _bil(9, 60, 9), "gauss07": _gauss(0.7),
    "nlm8": _pos_nlm(8), "nlm15": _pos_nlm(15), "afilar15": _afilar(1.5), "afilar25": _afilar(2.5, 2.0),
    "nlm8_afilar": _enc(_pos_nlm(8), _afilar(1.5)), "nlm15_afilar": _enc(_pos_nlm(15), _afilar(1.5)),
    "otsu": _otsu,
}
ESC = {"x1": 1.0, "x15": 1.5, "x2": 2.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trabajo", type=Path); ap.add_argument("salida", type=Path); ap.add_argument("--conds", default="fuerte0")
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k != "LEGERE_MODELOS"]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    from legereocr import Legere
    banco = [b for b in json.loads((a.trabajo / "banco_ruido.json").read_text(encoding="utf-8")) if b["cond"] in a.conds.split(",")]
    motores = {}
    with a.salida.open("w", encoding="utf-8") as out:
        for b in banco:
            if b["iso"] not in motores:
                m = Legere(idioma=b["iso"]); motores[b["iso"]] = (m, m._asegurar_motores()[1])
            rec = motores[b["iso"]][1]
            img0 = cv2.imdecode(np.fromfile(b["png"], dtype=np.uint8), cv2.IMREAD_COLOR)
            for nv, f in VAR.items():
                img1 = f(img0)
                for ne, e in ESC.items():
                    img = img1 if e == 1.0 else cv2.resize(img1, None, fx=e, fy=e, interpolation=cv2.INTER_CUBIC)
                    cajas = []
                    for (x0, y0, x1, y1) in b["cajas"]:
                        x0, y0, x1, y1 = (x0 - 4) * e, (y0 - 4) * e, (x1 + 4) * e, (y1 + 4) * e
                        cajas.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32))
                    lin = rec.reconocer(img, cajas)
                    out.write(json.dumps({"var": f"{nv}_{ne}", "id": b["id"], "iso": b["iso"], "cond": b["cond"], "base": b["base"],
                                          "cer": round(cer("".join(b["lineas"]), "".join(l.texto for l in lin)), 5),
                                          "n": len(lin), "ngt": len(b["lineas"])}, ensure_ascii=False) + "\n")
            out.flush()
    for m, _ in motores.values():
        m.cerrar()
    return 0

if __name__ == "__main__":
    sys.exit(main())

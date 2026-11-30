"""Que imagenes enciende la compuerta actual (sin OCR). Uso: puerta_actual.py banco.json [banco2.json...]"""
import json, sys
from pathlib import Path
import cv2, numpy as np
RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
from legereocr.pre import sombra_dura as SD
for p in sys.argv[1:]:
    b = json.loads(Path(p).read_text(encoding="utf-8"))
    res = {}
    for it in b:
        im = cv2.imdecode(np.fromfile(it["img"], np.uint8), cv2.IMREAD_COLOR)
        d = bool(SD.hay_borde_duro(im)); res.setdefault(it["cond"], []).append(d)
        if d and it["cond"] in ("fuerte","v70"): print(it["id"])
    print(Path(p).parent.name, {k: f"{sum(v)}/{len(v)}" for k, v in res.items()})

"""Parte un banco en los subconjuntos donde el modo 1 / el modo 2 de LEGERE_SOMBRA_DURA cambian algo (sin OCR). Fuera de ellos la
salida es IDENTICA a la del modo 0 (la tuberia es determinista y la rama no se toca), asi que no hace falta leerlas de nuevo.
Uso: subbancos.py banco.json SALIDA_PREFIJO     -> PREFIJO_m1.json, PREFIJO_m2.json"""
import json, sys
from pathlib import Path
import cv2, numpy as np
RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
from legereocr.pre import diagnostico, sombra_dura as SD
b = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
m1, m2 = [], []
for it in b:
    im = cv2.imdecode(np.fromfile(it["img"], np.uint8), cv2.IMREAD_COLOR)
    d = diagnostico.diagnosticar(im)
    if d.get("foto"):
        continue
    g = SD.hay_borde_duro(im)
    if g:
        m1.append(it)
    if g or d.get("iluminacion_desigual"):
        m2.append(it)
for n, s in (("m1", m1), ("m2", m2)):
    Path(f"{sys.argv[2]}_{n}.json").write_text(json.dumps(s), encoding="utf-8")
print(len(b), "m1", len(m1), "m2", len(m2))

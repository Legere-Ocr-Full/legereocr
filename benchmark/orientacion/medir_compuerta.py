"""Rasgos para elegir la compuerta de giro lateral: páginas derechas y giradas (90/180/270) de OmniDocBench y del GT.

    python -I -X utf8 benchmark/orientacion/medir_compuerta.py omni|gt salida.jsonl
Por (página, giro): probabilidades, candidato, confianzas directa/girada de la verificación y la masa de texto
(suma de anchos de cajas alargadas) en la orientación 0 y en la del candidato. Sin texto de documentos.
"""
import hashlib, json, os, sys
from pathlib import Path
import cv2, numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ)); os.environ.setdefault("LEGERE_ARENA", "0")
from legereocr import Legere  # noqa: E402
from legereocr.motores import giro  # noqa: E402

banco, salida = sys.argv[1], sys.argv[2]
if banco == "omni":
    base = Path(os.environ.get("LEGERE_OMNI_BASE") or RAIZ / "benchmark/externos/datos/omnidocbench")
    gt = {p["page_info"]["image_path"]: p["page_info"]["page_attribute"]
          for p in json.loads((base / "OmniDocBench.json").read_text(encoding="utf8"))}
    rutas = sorted(p for p in (base / "images").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
else:
    gt = {}
    base = Path(os.environ.get("LEGERE_GT_IMAGENES") or RAIZ / "benchmark/fase0/corpus/imagenes")
    rutas = sorted(base.glob("*.png"))
ROT = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
ocr = Legere(perfil="equilibrado"); d, r, o = ocr._asegurar_motores()
det = lambda im: giro.detectar_reducido(d, im)  # noqa: E731
with open(salida, "w", encoding="utf8") as f:
    for p in rutas:
        img0 = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        if img0 is None: continue
        at = gt.get(p.name, {})
        nid = hashlib.sha1(p.name.encode("utf8")).digest()
        for g, code in ROT.items():
            img = img0 if code is None else cv2.rotate(img0, code)
            probs = o.pagina_probs(img); cand = giro.candidato_giro(probs)
            fila = {"id": hashlib.sha1(p.name.encode("utf8")).hexdigest()[:10], "imp": bool(nid[-1] & 1),
                    "fuente": at.get("data_source") or p.stem.split("__")[-1], "giro": g,
                    "probs": [round(float(x), 4) for x in probs], "cand": cand}
            if cand in (90, 270):
                v = giro.verificar_giro_lateral(img, cand, det, r, prob=float(probs[cand // 90]))
                fila.update(angulo=v["angulo"], cd=v["conf_directa"], cg=v["conf_girada"], n=v["lineas"],
                            m0=round(giro.masa_texto(det(img)), 1),
                            mc=round(giro.masa_texto(det(np.ascontiguousarray(np.rot90(img, k=cand // 90)))), 1))
            elif cand == 180:
                v = giro.verificar_giro_180(img, det(img), r)
                fila.update(angulo=180 if v["girar"] else 0, cd=v["conf_directa"], cg=v["conf_girada"], n=v["lineas"])
            else:
                fila["angulo"] = 0
            f.write(json.dumps(fila) + "\n"); f.flush()

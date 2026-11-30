"""Falsas alarmas de orientación sobre OmniDocBench local (derechas salvo prueba en contrario) y bancos externos.

    python -I -X utf8 benchmark/orientacion/medir_omni.py omni  salida.jsonl      # todas las páginas locales
    python -I -X utf8 benchmark/orientacion/medir_omni.py dir RUTA salida.jsonl   # cualquier carpeta de imágenes
Variables: LEGERE_OMNI_BASE (opcional), LEGERE_MODELOS. Por página: probabilidades del clasificador, candidato,
ángulo decidido y confianzas de la verificación. Sin texto de documentos.
"""
import hashlib, json, os, sys, time
from pathlib import Path
import cv2, numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ)); os.environ.setdefault("LEGERE_ARENA", "0")
from legereocr import Legere  # noqa: E402
from legereocr.motores import giro  # noqa: E402

modo = sys.argv[1]
if modo == "omni":
    base = Path(os.environ.get("LEGERE_OMNI_BASE") or RAIZ / "benchmark/externos/datos/omnidocbench")
    rutas = sorted((base / "images").iterdir()); salida = sys.argv[2]
    gt = {p["page_info"]["image_path"]: p["page_info"]["page_attribute"]
          for p in json.loads((base / "OmniDocBench.json").read_text(encoding="utf8"))}
else:
    rutas = sorted(p for p in Path(sys.argv[2]).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    salida = sys.argv[3]; gt = {}
rutas = [p for p in rutas if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
ocr = Legere(perfil="equilibrado"); d, r, o = ocr._asegurar_motores()
with open(salida, "w", encoding="utf8") as f:
    for p in rutas:
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        if img is None: continue
        t = time.perf_counter()
        probs = o.pagina_probs(img)
        a, diag = giro.decidir_orientacion(img, o, lambda im: giro.detectar_reducido(d, im), r)
        at = gt.get(p.name, {})
        fila = {"id": hashlib.sha1(p.name.encode("utf8")).hexdigest()[:10], "imp": bool(hashlib.sha1(p.name.encode("utf8")).digest()[-1] & 1),
                "fuente": at.get("data_source"), "subset": at.get("subset"), "probs": [round(float(x), 4) for x in probs],
                "angulo": a, "ms": round((time.perf_counter() - t) * 1000), **diag}
        f.write(json.dumps(fila) + "\n"); f.flush()

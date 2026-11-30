"""Costo en páginas gigantes/hostiles degradadas: ``nuevo`` (compuerta por trabajo) frente a ``sinplazo``.

  python benchmark/fase0/nivel2det_hostil.py nuevo|sinplazo SALIDA.json     (correr bajo benchmark/con_tope.py para la RAM)
"""
import json, os, sys, tempfile, time
from pathlib import Path
import cv2, numpy as np
if sys.argv[1] == "sinplazo":
    os.environ.update({"LEGERE_NIVEL2_TIEMPO_MAX_S": "0", "LEGERE_NIVEL2_LINEAS_MAX": "0"})
from legereocr import Legere
PAL = "contrato numero 202600000926 valor total pesos plazo entrega obra suministro acta pago anticipo".split()


def hostil(alto, ancho, paso, k):
    rng = np.random.default_rng(40100 + k)
    img = np.full((alto, ancho), 245, np.uint8)
    for y in range(80, alto - 60, paso):
        for x0 in range(60, ancho - 900, 1200):
            cv2.putText(img, " ".join(rng.choice(PAL, 7)), (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 30, 2)
    img = cv2.GaussianBlur(img, (0, 0), 1.4)
    return np.clip(img * 0.7 + rng.normal(0, 22, img.shape) + 30, 0, 255).astype(np.uint8)


ocr = Legere()
d0 = Path(tempfile.mkdtemp())
filas = []
for k, (a, w, p) in enumerate([(3300, 2550, 38), (5000, 3800, 38), (7000, 5000, 38), (9000, 6500, 40)]):
    r = d0 / f"h{k}.png"
    cv2.imencode(".png", hostil(a, w, p, k))[1].tofile(str(r))
    t0, c0 = time.perf_counter(), time.process_time()
    pag = ocr.analizar(r).paginas[0]
    d = pag.diagnostico
    filas.append({"pagina": f"{a}x{w}_p{p}", "arm": sys.argv[1], "reloj": round(time.perf_counter() - t0, 1),
                  "cpu": round(time.process_time() - c0, 1), "lineas": len(pag.lineas), "prop_conf_baja": d.get("prop_conf_baja"),
                  "n2": d.get("nivel2_intentado"), "omit_trabajo": d.get("nivel2_omitido_por_trabajo", False)})
    print(filas[-1], flush=True)
Path(sys.argv[2]).write_text(json.dumps(filas), encoding="utf-8")
ocr.cerrar()

"""Mide el costo de la primera pasada (CPU del proceso) frente al TRABAJO hecho, para fijar la compuerta de nivel 2.

  python benchmark/fase0/nivel2det_medir.py SALIDA.json [gt|gigantes|ambos]

Cada página se lee con LEGERE_NIVEL2=0 (solo la primera pasada) y se registra: segundos de CPU del proceso
(poco sensibles a la carga de la máquina) y de reloj, MPx de entrada, MPx del detector, nº de líneas y suma de anchos.
Páginas gigantes: sintéticas (texto cv2 sin datos reales), semillas 40000+.
"""
import json, os, sys, tempfile, time
from pathlib import Path
os.environ["LEGERE_NIVEL2"] = "0"
RAIZ = Path(os.environ.get("LEGERE_DATOS_RAIZ") or Path(__file__).resolve().parents[2])
import cv2, numpy as np
from legereocr import Legere
from legereocr import api

PAL = "contrato numero 202600000926 valor total pesos plazo entrega obra suministro acta pago anticipo".split()


def sintetica(alto, ancho, semilla, paso=38, escala=0.85):
    rng = np.random.default_rng(semilla)
    img = np.full((alto, ancho), 245, np.uint8)
    for y in range(80, alto - 60, paso):
        for x0 in range(60, ancho - 900, 1200):
            cv2.putText(img, " ".join(rng.choice(PAL, 7)), (x0, y), cv2.FONT_HERSHEY_SIMPLEX, escala, 30, 2)
    return img


def medir(ocr, img):
    ruta = Path(tempfile.mkdtemp()) / "p.png"
    cv2.imencode(".png", img)[1].tofile(str(ruta))
    t0, c0 = time.perf_counter(), time.process_time()
    pag = ocr.analizar(ruta).paginas[0]
    return pag, time.perf_counter() - t0, time.process_time() - c0


def main():
    salida, modo = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "ambos")
    ocr = Legere()
    items = []
    if modo in ("gt", "ambos"):
        for r in sorted((RAIZ / "benchmark/fase0/corpus/imagenes").glob("*.png")):
            items.append((r.name, lambda r=r: cv2.imdecode(np.fromfile(str(r), np.uint8), cv2.IMREAD_COLOR)))
    if modo in ("gigantes", "ambos"):
        for k, (a, w, p, e) in enumerate([(1650, 1275, 38, .85), (1650, 1275, 14, .35), (3300, 2550, 38, .85), (3300, 2550, 20, .5),
                                          (5000, 3800, 38, .85), (5000, 3800, 16, .45), (7000, 5000, 38, .85),
                                          (7000, 5000, 18, .5), (9000, 6500, 40, .9), (9000, 6500, 18, .5)]):
            items.append((f"sint_{a}x{w}_p{p}", lambda a=a, w=w, p=p, e=e, k=k: sintetica(a, w, 40000 + k, p, e)))
    # calentamiento
    medir(ocr, cv2.cvtColor(sintetica(800, 1000, 1), cv2.COLOR_GRAY2BGR))
    filas = []
    for nombre, cargar in items:
        img = cargar()
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        pag, reloj, cpu = medir(ocr, img)
        d = pag.diagnostico
        alto, ancho = pag.alto, pag.ancho
        lado = max(alto, ancho)
        dpi_det = d.get("dpi_deteccion")
        filas.append({"n": nombre, "alto": alto, "ancho": ancho, "mpx": alto * ancho / 1e6, "lineas": len(pag.lineas),
                      "anchos": float(sum(l.caja[2] - l.caja[0] for l in pag.lineas)), "dpi_det": dpi_det,
                      "reloj": reloj, "cpu": cpu, "tiempos_ms": d.get("tiempos_ms"), "prop_conf_baja": d.get("prop_conf_baja")})
        print(nombre, round(reloj, 2), round(cpu, 2), len(pag.lineas), flush=True)
        salida.write_text(json.dumps(filas), encoding="utf-8")
    ocr.cerrar()


if __name__ == "__main__":
    main()

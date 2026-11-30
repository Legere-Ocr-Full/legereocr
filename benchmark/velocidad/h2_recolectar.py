"""H2 (compuerta de V3 por el layout barato): recolecta por pagina las filas de V3, las regiones de S, el tiempo de cada
red y rasgos de rejilla de lineas. El analisis (recall perdido por compuerta) es offline: ``h2_analizar.py``.

    LEGERE_MODELOS=<modelos> python benchmark/velocidad/h2_recolectar.py SALIDA.pkl banco [banco ...]
    bancos: omni (OmniDocBench 191), tablas (benchmark/tablas/datos), gt (GT 172, variante limpia), carpeta:<ruta>
"""
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from legereocr.motores import layout_v3  # noqa: E402
from legereocr.motores.descarga import ruta_modelo  # noqa: E402
from legereocr.tablas.detector import DetectorLayout  # noqa: E402

MODELOS = Path(os.environ["LEGERE_MODELOS"])
PRINCIPAL = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or RAIZ)


def leer(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def rasgos_rejilla(img):
    """Cuenta segmentos largos horizontales/verticales (regla de tabla con lineas) en una vista reducida."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    al, an = g.shape
    esc = 1000.0 / max(al, an)
    if esc < 1:
        g = cv2.resize(g, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
        al, an = g.shape
    b = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, an // 12), 1))
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, al // 12)))
    h = cv2.morphologyEx(b, cv2.MORPH_OPEN, kh)
    v = cv2.morphologyEx(b, cv2.MORPH_OPEN, kv)
    nh = cv2.connectedComponents(h)[0] - 1
    nv = cv2.connectedComponents(v)[0] - 1
    return {"nh": int(nh), "nv": int(nv), "frac_h": float((h > 0).mean()), "frac_v": float((v > 0).mean())}


def paginas(banco):
    if banco == "omni":
        base = Path(os.environ.get("LEGERE_OMNI_BASE") or PRINCIPAL / "benchmark/externos/datos/omnidocbench") / "images"
        return sorted(p for p in base.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if banco == "tablas":
        return sorted((PRINCIPAL / "benchmark/tablas/datos").glob("tabla_*.png"))
    if banco == "gt":
        return sorted((PRINCIPAL / "benchmark/fase0/corpus/imagenes").glob("gt_*__limpia.png"))
    if banco.startswith("carpeta:"):
        return sorted(p for p in Path(banco[8:]).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    raise SystemExit("banco desconocido: " + banco)


def main():
    salida = Path(sys.argv[1])
    v3 = layout_v3.obtener(MODELOS)
    s = DetectorLayout(ruta_modelo("layout_s", MODELOS))
    img0 = leer(paginas(sys.argv[2])[0])
    v3.filas(img0)
    s.regiones(img0, 0.05)                       # calentamiento
    v3.cerrar(); v3 = layout_v3.LayoutV3(MODELOS)
    res = {}
    if salida.exists():
        res = pickle.load(open(salida, "rb"))
    for banco in sys.argv[2:]:
        for i, p in enumerate(paginas(banco)):
            clave = f"{banco}/{p.name}"
            if clave in res:
                continue
            img = leer(p)
            if img is None:
                continue
            t = time.perf_counter(); rg = rasgos_rejilla(img); t_rej = time.perf_counter() - t
            t = time.perf_counter(); regs = s.regiones(img, 0.05); t_s = time.perf_counter() - t
            t = time.perf_counter(); filas = np.array(v3._correr(img)); t_v3 = time.perf_counter() - t
            res[clave] = {"banco": banco, "alto": img.shape[0], "ancho": img.shape[1],
                          "v3": filas[:, :7].copy(), "s": [(r.clase, r.confianza, r.caja) for r in regs],
                          "rejilla": rg, "t_s": t_s, "t_v3": t_v3, "t_rej": t_rej}
            if (i + 1) % 20 == 0:
                pickle.dump(res, open(salida, "wb"))
                print(banco, i + 1, flush=True)
    pickle.dump(res, open(salida, "wb"))
    print("listo", len(res))


if __name__ == "__main__":
    main()

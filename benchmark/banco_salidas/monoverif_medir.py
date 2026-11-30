"""Decision de monoespaciada por pagina, con y sin el paso de caracter, sobre la cache de OCR de `monoverif_cache.py`.
Uso: python monoverif_medir.py <cache> <prefijo> <salida.json> [--tiempo N]
Por pagina: por_cajas (apagada), por_paso, mediana del score y renglones, familia con LEGERE_MONO_PASO=0|1 en `preparar`.
--tiempo N: ademas, mediana de N repeticiones de `preparar` con y sin (intercaladas) sobre las paginas elegidas."""
import glob, json, os, pickle, sys, time
from pathlib import Path
from statistics import median
RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, os.environ.get("LEGERE_PAQUETE") or str(RAIZ))
import cv2
from legereocr.salidas import maqueta as M
from legereocr.salidas.maqueta import renglones_de

CA, pref, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
rep = int(sys.argv[sys.argv.index("--tiempo") + 1]) if "--tiempo" in sys.argv else 0
res = json.load(open(out)) if out.exists() else {}
tiempos = {}


def scores(p, im):
    gris = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
    if tuple(gris.shape[:2]) != (p.alto, p.ancho) and p.alto and p.ancho:
        gris = cv2.resize(gris, (p.ancho, p.alto), interpolation=cv2.INTER_AREA)
    sc = []
    for ln in renglones_de(p.lineas):
        t = ln.texto.strip(); al = sum(c.isalnum() for c in t)
        if len(t) < M._PASO_CARS_MIN or al < 8 or al < 0.7 * len(t.replace(" ", "")) or sum(c.isalpha() for c in t) < M._PASO_LETRAS_MIN:
            continue
        v = M._score_paso_linea(gris, ln.caja, len(t))
        if v is not None:
            sc.append(v)
    return sc


_neg = tuple(x[1:] for x in pref.split(",") if x.startswith("!"))
_pos = tuple(x for x in pref.split(",") if x and not x.startswith("!"))
for f in sorted(glob.glob(str(CA / "*.pkl"))):
    _s = Path(f).stem
    if (_neg and _s.startswith(_neg)) or (_pos and not _s.startswith(_pos)):
        continue
    k = Path(f).stem
    d = pickle.load(open(f, "rb"))
    for p in d["doc"].paginas:
        kk = f"{k}#{p.indice}"
        if kk in res or p.indice not in d["ims"]:
            continue
        im = cv2.imdecode(__import__("numpy").fromfile(str(CA / d["ims"][p.indice]), "uint8"), 1)
        r = {"cajas": bool(M._es_monoespaciada_por_cajas(p)), "lineas": len(p.lineas)}
        sc = scores(p, im)
        r["n_sc"] = len(sc); r["med_sc"] = round(median(sc), 4) if sc else None
        r["paso"] = bool(M._es_monoespaciada_por_paso(p, im))
        fam = {}
        for v in ("0", "1"):
            os.environ["LEGERE_MONO_PASO"] = v
            try:
                fam[v] = M.preparar(p, [], [], esc=1.0, imagen=im).familia
            except Exception as e:
                fam[v] = "ERR"
        r["fam0"], r["fam1"] = fam["0"], fam["1"]
        if rep:
            t = {"0": [], "1": []}
            for _ in range(rep):
                for v in ("0", "1"):
                    os.environ["LEGERE_MONO_PASO"] = v
                    t0 = time.perf_counter(); M.preparar(p, [], [], esc=1.0, imagen=im); t[v].append(time.perf_counter() - t0)
            r["t0"], r["t1"] = median(t["0"]), median(t["1"])
        res[kk] = r
json.dump(res, open(out, "w"))
print(len(res), "paginas", sum(1 for r in res.values() if r["fam0"] != r["fam1"]), "cambian")

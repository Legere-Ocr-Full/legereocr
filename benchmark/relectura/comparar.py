"""A/B de las relecturas volteadas: mismo conjunto de líneas volteadas y mismo texto, y cuántas relecturas.

    python -I -X utf8 benchmark/relectura/comparar.py SALIDA.jsonl RUTA|@lista [...] [--max-paginas N] [--girar180]

Por documento escribe: huella del resultado (texto, confianza y caja de cada línea), nº de relecturas volteadas
(líneas pasadas al rec dentro de ``_aplicar_volteo_verificado``), volteadas que ganaron y tiempos (total y rec). Sin
contenido. Se corre con PYTHONPATH apuntando a cada versión y se comparan los JSONL con ``diff.py A B``.
"""
import hashlib, json, os, sys, tempfile, time
from pathlib import Path
import cv2, numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("RELECTURA_RAIZ", str(RAIZ)))
os.environ.setdefault("LEGERE_WORKERS", "1")
os.environ.setdefault("LEGERE_ARENA", "0")
from legereocr import Legere, api  # noqa: E402
from legereocr.motores import reconocimiento as rec_mod  # noqa: E402

E = {"dentro": False, "lineas": 0, "t_rel": 0.0, "t_rec": 0.0, "volt": 0, "pasadas": 0, "ncalls": 0}
_rec0 = rec_mod.Reconocedor.reconocer
def _rec(self, img, cajas, *a, **k):
    t = time.perf_counter(); r = _rec0(self, img, cajas, *a, **k); dt = time.perf_counter() - t
    E["t_rec"] += dt
    if E["dentro"]:
        E["lineas"] += len(cajas); E["t_rel"] += dt
    return r
rec_mod.Reconocedor.reconocer = _rec
_c0 = api._candidatas_volteo
def _c(*a, **k):
    E["pasadas"] += 1
    return _c0(*a, **k)
api._candidatas_volteo = _c
_a0 = api._aplicar_volteo_verificado
def _a(*a, **k):
    E["dentro"] = True
    try:
        n = _a0(*a, **k)
    finally:
        E["dentro"] = False
    E["volt"] += n
    return n
api._aplicar_volteo_verificado = _a


def huella(doc):
    h = hashlib.sha1()
    for p in doc.paginas:
        for ln in p.lineas:
            h.update(repr((ln.texto, round(float(ln.confianza), 6), [round(float(v), 1) for v in np.asarray(ln.caja).ravel()])).encode())
    return h.hexdigest()[:12]


def main():
    args = sys.argv[1:]
    maxp = 3; girar = False
    if "--max-paginas" in args:
        i = args.index("--max-paginas"); maxp = int(args[i + 1]); del args[i:i + 2]
    if "--girar180" in args:
        args.remove("--girar180"); girar = True
    salida, rutas = args[0], args[1:]
    if rutas and rutas[0].startswith("@"):
        rutas = [l for l in Path(rutas[0][1:]).read_text(encoding="utf8").splitlines() if l]
    motor = Legere()
    with open(salida, "w", encoding="utf8") as f:
        for r in rutas:
            ruta = r; tmp = None
            if girar:
                im = cv2.imdecode(np.fromfile(r, np.uint8), cv2.IMREAD_COLOR)
                tmp = Path(tempfile.mkdtemp(prefix="o9h_")) / "g.png"
                cv2.imencode(".png", cv2.rotate(im, cv2.ROTATE_180))[1].tofile(str(tmp)); ruta = str(tmp)
            for k in ("lineas", "t_rel", "t_rec", "volt", "pasadas"):
                E[k] = 0
            t0 = time.perf_counter(); err = None; hu = None
            try:
                hu = huella(motor.analizar(ruta, paginas=slice(0, maxp)))
            except Exception as e:  # noqa
                err = type(e).__name__
            f.write(json.dumps({"doc": hashlib.sha1(r.encode()).hexdigest()[:8], "huella": hu, "err": err, "relecturas": E["lineas"],
                                "volt": E["volt"], "pasadas": E["pasadas"], "t_rel": round(E["t_rel"], 4), "t_rec": round(E["t_rec"], 3),
                                "t_doc": round(time.perf_counter() - t0, 3)}) + "\n"); f.flush()
            if tmp:
                tmp.unlink(); tmp.parent.rmdir()


main()

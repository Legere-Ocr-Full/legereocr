"""Mide las relecturas volteadas 180: candidatas por clase, tiempo y cuántas terminan volteadas.

    python -I -X utf8 benchmark/relectura/medir.py SALIDA.jsonl RUTA [RUTA ...]  [--max-paginas N] [--girar180]

Una línea JSONL por pasada de página: conteos y tiempos, y por candidata (sin texto) la clase, la probabilidad 180 de
textline_ori, el rasgo de tinta, las confianzas directa y volteada y si ganó. Sin contenido de documentos.
``--girar180`` gira 180 las imágenes antes de leerlas (bancos sintéticos). Con LEGERE_WORKERS=1.
"""
import json, os, sys, time
from pathlib import Path
import cv2, numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("LEGERE_WORKERS", "1")
os.environ.setdefault("LEGERE_ARENA", "0")
from legereocr import Legere, api  # noqa: E402
from legereocr.motores import reconocimiento as rec_mod  # noqa: E402

PASADAS: list[dict] = []
EST = {"rel": False, "ori": None, "t_rec": 0.0, "t_rel": 0.0, "ultimo_v": None}


def tinta(rc):
    g = cv2.cvtColor(rc, cv2.COLOR_BGR2GRAY) if rc.ndim == 3 else rc
    _, b = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    f = b.sum(axis=1).astype(float)
    n = len(f)
    if f.sum() <= 0 or n < 3:
        return None
    t = f[: n // 3].sum() / f.sum(); a = f[-(n // 3):].sum() / f.sum()
    return round(float(t - a), 4)


def p180(rc):
    ang, p = EST["ori"].linea_confianza(rc)
    return round(float(p if ang == 180 else 1 - p), 5)


_rec_orig = rec_mod.Reconocedor.reconocer
def _rec(self, *a, **k):
    t = time.perf_counter()
    r = _rec_orig(self, *a, **k)
    dt = time.perf_counter() - t
    EST["t_rec"] += dt
    if EST["rel"]:
        EST["t_rel"] += dt
        EST["ultimo_v"] = r
    return r
rec_mod.Reconocedor.reconocer = _rec

_cand_orig = api._candidatas_volteo
def _cand(recortes, orientacion, p180=None):
    EST["ori"] = orientacion
    PASADAS.append({"n_lineas": len(recortes), "t_rec_antes": EST["t_rec"], "t_rel_antes": EST["t_rel"], "cands": []})
    return _cand_orig(recortes, orientacion, p180) if p180 is not None else _cand_orig(recortes, orientacion)
api._candidatas_volteo = _cand

_apl_orig = api._aplicar_volteo_verificado
def _apl(indices, cajas, recortes, lineas, reconocedor, img, devolver_logits=False, piso=0.0):
    clase = "rescate" if piso > 0 else "ori"
    if not indices:
        return _apl_orig(indices, cajas, recortes, lineas, reconocedor, img, devolver_logits, piso)
    antes = [(lineas[i].confianza, len(lineas[i].texto)) for i in indices]
    feats = [(p180(recortes[i]), tinta(recortes[i]), recortes[i].shape[1] / max(1, recortes[i].shape[0])) for i in indices]
    EST["rel"] = True
    try:
        n = _apl_orig(indices, cajas, recortes, lineas, reconocedor, img, devolver_logits, piso)
    finally:
        EST["rel"] = False
    vs = EST["ultimo_v"]
    P = PASADAS[-1]
    for (cd, nc), (p, ti, ra), lv in zip(antes, feats, vs):
        gano = lv.confianza > cd + api.MARGEN_VOLTEO and lv.confianza >= piso
        P["cands"].append({"c": clase, "p180": p, "tinta": ti, "ratio": round(ra, 2), "cd": round(cd, 4),
                           "cv": round(lv.confianza, 4), "nc": nc, "gano": bool(gano)})
    return n
api._aplicar_volteo_verificado = _apl


def main():
    args = sys.argv[1:]
    maxp = 3; girar = False
    if "--max-paginas" in args:
        i = args.index("--max-paginas"); maxp = int(args[i + 1]); del args[i:i + 2]
    if "--girar180" in args:
        args.remove("--girar180"); girar = True
    salida, rutas = args[0], args[1:]
    if rutas and rutas[0].startswith('@'):
        rutas = [l for l in Path(rutas[0][1:]).read_text(encoding='utf8').splitlines() if l]
    motor = Legere()
    import tempfile
    with open(salida, "a", encoding="utf8") as f:
        for r in rutas:
            ruta = r
            tmp = None
            if girar:
                im = cv2.imdecode(np.fromfile(r, np.uint8), cv2.IMREAD_COLOR)
                tmp = Path(tempfile.mkdtemp(prefix="o9h_")) / "g.png"
                cv2.imencode(".png", cv2.rotate(im, cv2.ROTATE_180))[1].tofile(str(tmp)); ruta = str(tmp)
            ini = len(PASADAS)
            t0 = time.perf_counter(); err = None
            try:
                motor.analizar(ruta, paginas=slice(0, maxp))
            except Exception as e:  # noqa
                err = type(e).__name__
            dt = time.perf_counter() - t0
            for k, P in enumerate(PASADAS[ini:]):
                nxt = PASADAS[ini + k + 1] if ini + k + 1 < len(PASADAS) else None
                t_rec = (nxt["t_rec_antes"] if nxt else EST["t_rec"]) - P["t_rec_antes"]
                t_rel = (nxt["t_rel_antes"] if nxt else EST["t_rel"]) - P["t_rel_antes"]
                f.write(json.dumps({"doc": hashlib_id(r), "banco": Path(salida).stem, "n_lineas": P["n_lineas"], "t_rec": round(t_rec, 4),
                                    "t_rel": round(t_rel, 4), "cands": P["cands"], "err": err}) + "\n")
            f.flush()
            print(hashlib_id(r), len(PASADAS) - ini, "pasadas", round(dt, 1), "s", err or "", flush=True)
            if tmp:
                tmp.unlink(); tmp.parent.rmdir()


def hashlib_id(r):
    import hashlib
    return hashlib.sha1(str(r).encode()).hexdigest()[:8]


main()

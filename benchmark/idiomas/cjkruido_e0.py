"""E0/ablaciones del ruido fuerte en CJK: lee cada imagen del banco con variantes del preprocesado y del detector.

Las variantes parchean en memoria el módulo de recetas (quitar_ruido, reescalado) o los parámetros del detector;
no cambian el repo. Cada resultado va a SALIDA.jsonl (reanudable) con el CER de página y el número de líneas.

    LEGERE_MODELOS=<modelos> python benchmark/idiomas/cjkruido_e0.py TRABAJO SALIDA.jsonl [--vars a,b] [--conds fuerte,fuerte0]
Corridas pesadas, bajo ``benchmark/con_tope.py``.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import cv2, numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
IDIOMA = {"zh": "zh", "zh-tw": "zh-tw", "ja": "ja"}


def _nlm(h):
    def f(img, nivel=1):
        return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21) if img.ndim == 3 else cv2.fastNlMeansDenoising(img, None, h, 7, 21)
    return f

def _bil(d, sc, ss):
    return lambda img, nivel=1: cv2.bilateralFilter(img, d, sc, ss)

def _gauss(s):
    return lambda img, nivel=1: cv2.GaussianBlur(img, (0, 0), s)

def _med(k):
    return lambda img, nivel=1: cv2.medianBlur(img, k)

def _ident(img, nivel=1):
    return img.copy()

def _sauvola(img, nivel=1):
    from legereocr.pre import recetas
    return recetas.sauvola(cv2.GaussianBlur(img, (0, 0), 1.0))

def _otsu(img, nivel=1):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)

def _escalar(f):
    def r(img, diag=None):
        n = (round(img.shape[1] * f), round(img.shape[0] * f))
        s = cv2.resize(img, n, interpolation=cv2.INTER_CUBIC)
        return s, n[0] / img.shape[1]
    return r

def _afilar(c, s=1.2):
    return lambda img: cv2.addWeighted(img, 1.0 + c, cv2.GaussianBlur(img, (0, 0), s), -c, 0.0)

def _pos_nlm(h):
    return lambda img: cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)

def _enc(*fs):
    def f(img):
        for g in fs:
            img = g(img)
        return img
    return f

# nombre -> (quitar_ruido|None, reescalar|None, umbral_alto|None, det {umbral_caja, umbral_binario, ratio_unclip}, forzar_ruidosa)
V = {
    "base": {},
    "rec_v6m": {"rec": "rec_v6_medium_cjk"},      # PP-OCRv6 medium en vez de ch_PP-OCRv5_rec_server (el que usa Paddle 3.x por defecto)
        "sin_ruido": {"ruido": _ident},
    "nlm8": {"ruido": _nlm(8), "forzar": True}, "nlm15": {"ruido": _nlm(15), "forzar": True},
    "bil": {"ruido": _bil(5, 35, 5), "forzar": True}, "bil9": {"ruido": _bil(9, 60, 9), "forzar": True},
    "gauss07": {"ruido": _gauss(0.7), "forzar": True}, "gauss12": {"ruido": _gauss(1.2), "forzar": True},
    "med3": {"ruido": _med(3), "forzar": True},
    "med5": {"ruido": _med(5), "forzar": True},
    "sauvola": {"ruido": _sauvola, "forzar": True}, "otsu": {"ruido": _otsu, "forzar": True},
    "x15": {"ruido": _ident, "esc": _escalar(1.5)}, "x2": {"ruido": _ident, "esc": _escalar(2.0)},
    "base_x15": {"esc": _escalar(1.5)}, "base_x2": {"esc": _escalar(2.0)},
    "nlm8_x15": {"ruido": _nlm(8), "forzar": True, "esc": _escalar(1.5)},
    "nlm15_x15": {"ruido": _nlm(15), "forzar": True, "esc": _escalar(1.5)},
    "base_antes": {"env": {"LEGERE_CJK_CLAHE_CT": "100"}},     # comportamiento anterior (CLAHE con la bandera)
    "fondo_off": {"env": {"LEGERE_CJK_RUIDO_FONDO": "0"}},     # sin la compuerta de ruido de fondo (CLAHE sigue apagado)
    "ct45": {"env": {"LEGERE_CJK_CLAHE_CT": "45"}}, "ct60": {"env": {"LEGERE_CJK_CLAHE_CT": "60"}},
    "sin_clahe": {"clahe": lambda img, clip=2.0: img.copy()},
    "sin_clahe_afilar15": {"clahe": lambda img, clip=2.0: img.copy(), "pos": _afilar(1.5)},
    "sin_clahe_nlm8": {"clahe": lambda img, clip=2.0: img.copy(), "pos": _pos_nlm(8)},
    "sin_clahe_x15": {"clahe": lambda img, clip=2.0: img.copy(), "esc": _escalar(1.5)},
    "sin_niveles": {"env": {"LEGERE_NIVELES_ZONA": "0"}},
    "pos_afilar08": {"pos": _afilar(0.8)}, "pos_afilar15": {"pos": _afilar(1.5)}, "pos_afilar25": {"pos": _afilar(2.5, 2.0)},
    "pos_nlm8": {"pos": _pos_nlm(8)}, "pos_nlm8_afilar": {"pos": _enc(_pos_nlm(8), _afilar(1.5))},
    "pos_nlm15_afilar": {"pos": _enc(_pos_nlm(15), _afilar(1.5))},
    "pos_x15_afilar": {"esc": _escalar(1.5), "pos": _afilar(1.5)},
    "umbral24": {"umbral": 24.0}, "umbral32": {"umbral": 32.0},
    "caja03": {"det": {"umbral_caja": 0.3}}, "caja06": {"det": {"umbral_caja": 0.6}},
    "unclip18": {"det": {"ratio_unclip": 1.8}}, "unclip22": {"det": {"ratio_unclip": 2.2}},
    "bin02": {"det": {"umbral_binario": 0.2}}, "bin04": {"det": {"umbral_binario": 0.4}},
}


def cer(g, h):
    from rapidfuzz.distance import Levenshtein
    import unicodedata
    n = lambda t: "".join(unicodedata.normalize("NFC", t).split())
    g, h = n(g), n(h)
    return Levenshtein.distance(g, h) / max(1, len(g))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trabajo", type=Path); ap.add_argument("salida", type=Path)
    ap.add_argument("--vars", default=",".join(V)); ap.add_argument("--conds", default="fuerte,fuerte0")
    ap.add_argument("--idiomas", default="zh,zh-tw,ja"); ap.add_argument("--banco", default="banco_ruido.json")
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k != "LEGERE_MODELOS"]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    import legereocr
    from legereocr import Legere
    from legereocr.motores import deteccion
    from legereocr import pre
    from legereocr.pre import recetas, reescalado, diagnostico
    print("paquete:", Path(legereocr.__file__).parent.parent.name, flush=True)
    banco = [b for b in json.loads((a.trabajo / a.banco).read_text(encoding="utf-8"))
             if b["cond"] in a.conds.split(",") and b["iso"] in a.idiomas.split(",")]
    hechos = set()
    if a.salida.exists():
        for l in a.salida.read_text(encoding="utf-8").splitlines():
            d = json.loads(l); hechos.add((d["var"], d["id"]))
    orig = (recetas.quitar_ruido, reescalado.reescalar, reescalado.UMBRAL_ALTO_PX, dict(deteccion.PARAMETROS_DET),
            diagnostico.diagnosticar, None, recetas.corregir, recetas.clahe)
    out = a.salida.open("a", encoding="utf-8")
    try:
        for nombre in a.vars.split(","):
            cfg = V[nombre] if not nombre.startswith("sc_") else dict(V[nombre[3:]], clahe=lambda img, clip=2.0: img.copy())
            pend = [b for b in banco if (nombre, b["id"]) not in hechos]
            if not pend:
                continue
            recetas.quitar_ruido = cfg.get("ruido", orig[0])
            recetas.clahe = cfg.get("clahe", orig[7])
            reescalado.reescalar = cfg.get("esc", orig[1])
            reescalado.UMBRAL_ALTO_PX = cfg.get("umbral", orig[2])
            for k in deteccion.PARAMETROS_DET:
                deteccion.PARAMETROS_DET[k] = dict(orig[3][k], **cfg.get("det", {}))
            for k, v in cfg.get("env", {}).items():
                os.environ[k] = v
            if "pos" in cfg:
                def corr(img, diag, nivel=1, modelos_dir=None, _o=orig[6], _p=cfg["pos"]):
                    r, t = _o(img, diag, nivel=nivel, modelos_dir=modelos_dir)
                    return _p(r), t
                recetas.corregir = corr
                pre.corregir = corr
            else:
                recetas.corregir = orig[6]
                pre.corregir = orig[6]
            forzar = bool(cfg.get("forzar"))
            # forzar: la bandera ruidosa se enciende siempre (para aplicar la receta alternativa a toda la página)
            def diag_f(img, *ar, _o=orig[4], **kw):
                d = _o(img, *ar, **kw)
                if forzar:
                    d["ruidosa"] = True
                return d
            from legereocr import api as _api
            _api.pre.diagnosticar = diag_f
            motores = {}
            t0 = time.perf_counter()
            for b in pend:
                m = motores.get(b["iso"]) or motores.setdefault(b["iso"], Legere(idioma=b["iso"], **({"rec_modelo": cfg["rec"]} if cfg.get("rec") else {})))
                doc = m.analizar(b["png"])
                lin = [l.texto for p in doc.paginas for l in p.lineas]
                d = {"var": nombre, "id": b["id"], "iso": b["iso"], "cond": b["cond"], "base": b["base"],
                     "cer": round(cer("".join(b["lineas"]), "".join(lin)), 5), "n": len(lin), "ngt": len(b["lineas"])}
                out.write(json.dumps(d, ensure_ascii=False) + "\n"); out.flush()
            for m in motores.values():
                m.cerrar()
            for k in cfg.get("env", {}):
                os.environ.pop(k, None)
            print(nombre, "listo", round(time.perf_counter() - t0), "s", flush=True)
    finally:
        out.close()
        recetas.quitar_ruido, reescalado.reescalar, reescalado.UMBRAL_ALTO_PX = orig[:3]
        recetas.corregir = pre.corregir = orig[6]
        recetas.clahe = orig[7]
    return 0

if __name__ == "__main__":
    sys.exit(main())

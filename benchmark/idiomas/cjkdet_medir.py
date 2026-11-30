"""Mide el pipeline completo CJK con variantes del detector (modelo, unclip, umbrales, margen de caja).

Cada variante es una cadena ``nombre=clave:valor,clave:valor`` con claves: ``det`` (clave del registro), ``unclip``, ``bin``
(umbral_binario), ``caja`` (umbral_caja), ``pad`` (px extra por lado a cada caja detectada, tras el detector), ``skew`` (fuerza el sesgo estimado en grados; 0 = sin deskew), ``rec`` (rec_modelo explícito), ``padr``
(px extra proporcional al alto de la caja, fracción). Guarda por página CER, líneas (texto y caja) y tiempo en SALIDA.jsonl
(reanudable).

    LEGERE_MODELOS=<modelos> python benchmark/idiomas/cjkdet_medir.py BANCO.json SALIDA.jsonl --vars 'tiny=det:det_v6_tiny;m=det:det_v6_medium'
        [--conds fuerte,fuerte0] [--parte ajuste|prueba|todo] [--idiomas zh,zh-tw,ja]
Corridas pesadas, bajo ``benchmark/con_tope.py``.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def cer(g, h):
    from rapidfuzz.distance import Levenshtein
    import unicodedata
    n = lambda t: "".join(unicodedata.normalize("NFC", t).split())
    g, h = n(g), n(h)
    return Levenshtein.distance(g, h) / max(1, len(g))


def parsear(spec: str) -> tuple[str, dict]:
    nombre, _, resto = spec.partition("=")
    cfg = {}
    for kv in filter(None, resto.split(",")):
        k, v = kv.split(":")
        cfg[k] = v if k in ("det", "rec") else float(v)
    return nombre, cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("banco", type=Path); ap.add_argument("salida", type=Path)
    ap.add_argument("--vars", required=True); ap.add_argument("--conds", default="fuerte")
    ap.add_argument("--parte", default="todo"); ap.add_argument("--idiomas", default="zh,zh-tw,ja")
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_REPO_PRINCIPAL")]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    import legereocr
    from legereocr import Legere
    from legereocr.motores import deteccion
    print("paquete:", legereocr.__file__, flush=True)
    banco = [b for b in json.loads(a.banco.read_text(encoding="utf-8"))
             if b["cond"] in a.conds.split(",") and b["iso"] in a.idiomas.split(",")
             and (a.parte == "todo" or b["parte"] == a.parte)]
    hechos = set()
    if a.salida.exists():
        for l in a.salida.read_text(encoding="utf-8").splitlines():
            d = json.loads(l); hechos.add((d["var"], d["id"]))
    orig_params = {k: dict(v) for k, v in deteccion.PARAMETROS_DET.items()}
    orig_detectar = deteccion.Detector.detectar
    pad_actual = {"px": 0.0, "r": 0.0}
    actual: dict = {}

    def detectar(self, *ar, **kw):
        if not hasattr(self, "_orig_cfg"):
            self._orig_cfg = (self._umbral_binario, self._ratio_unclip, self._umbral_caja)
        c = actual
        self._umbral_binario = c.get("bin", self._orig_cfg[0])
        self._ratio_unclip = c.get("unclip", self._orig_cfg[1])
        self._umbral_caja = c.get("caja", self._orig_cfg[2])
        cajas = orig_detectar(self, *ar, **kw)
        if not (pad_actual["px"] or pad_actual["r"]):
            return cajas
        res = []
        for c in cajas:
            c = np.asarray(c, dtype=np.float32)
            (cx, cy), (w, h), ang = __import__("cv2").minAreaRect(c)
            d = pad_actual["px"] + pad_actual["r"] * min(w, h)
            res.append(deteccion._ordenar_puntos(__import__("cv2").boxPoints(((cx, cy), (w + 2 * d, h + 2 * d), ang))))
        return res
    deteccion.Detector.detectar = detectar
    from legereocr import api as _api
    orig_diag = _api.pre.diagnosticar

    def diag_f(img, *ar, **kw):
        d = orig_diag(img, *ar, **kw)
        if "skew" in actual:           # fuerza el sesgo estimado (0 = sin deskew; otro valor = enderezar esos grados)
            d["skew_estimado_grados"] = actual["skew"]
        return d
    _api.pre.diagnosticar = diag_f
    out = a.salida.open("a", encoding="utf-8")
    try:
        # intercalado: para cada idioma, todas las variantes sobre cada página antes de pasar a la siguiente
        variantes = [parsear(s) for s in a.vars.split(";")]
        motores: dict = {}
        for b in banco:
            for nombre, cfg in variantes:
                if (nombre, b["id"]) in hechos:
                    continue
                det = cfg.get("det", "det_v6_tiny")
                rec = cfg.get("rec")
                clave = (b["iso"], det, rec)
                if clave not in motores:
                    motores[clave] = Legere(idioma=b["iso"], **({} if det == "defecto" else {"det_modelo": det}), **({"rec_modelo": rec} if rec else {}))
                m = motores[clave]
                actual.clear(); actual.update(cfg)
                pad_actual["px"], pad_actual["r"] = cfg.get("pad", 0.0), cfg.get("padr", 0.0)
                t0 = time.perf_counter()
                doc = m.analizar(b["png"])
                dt = time.perf_counter() - t0
                lin = [(l.texto, [round(float(x), 1) for x in l.caja]) for p in doc.paginas for l in p.lineas]
                d = {"var": nombre, "id": b["id"], "iso": b["iso"], "cond": b["cond"], "base": b["base"], "parte": b.get("parte"),
                     "cer": round(cer("".join(b["lineas"]), "".join(t for t, _ in lin)), 5), "n": len(lin), "ngt": len(b["lineas"]),
                     "t": round(dt, 3), "skew": doc.paginas[0].diagnostico.get("skew_estimado_grados"), "lin": lin}
                out.write(json.dumps(d, ensure_ascii=False) + "\n"); out.flush()
        for m in motores.values():
            m.cerrar()
    finally:
        out.close()
        deteccion.Detector.detectar = orig_detectar
    return 0

if __name__ == "__main__":
    sys.exit(main())

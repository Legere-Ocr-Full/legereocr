"""Corre Legere sobre variantes del GT y guarda texto + líneas (caja, conf, texto) por imagen.

Requiere LEGERE_CORPUS_GT (y LEGERE_MODELOS si no es el del repo). Uso: .venv python benchmark/danada/correr.py NOMBRE [--var fuerte] [--env K=V ...] [--perfil auto] [--ids a,b]
Salida: benchmark/danada/resultados/NOMBRE.json  {clave: {texto, lineas:[{t,c,caja}], diag, ms}}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
_CONSERVAR = {k: os.environ[k] for k in ("LEGERE_MODELOS", "LEGERE_CORPUS_GT") if k in os.environ}
for k in [k for k in os.environ if k.startswith("LEGERE_")]:
    del os.environ[k]
os.environ.update(_CONSERVAR)
os.environ.update({"LEGERE_NIVEL2": "1", "LEGERE_ARENA": "0"})
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import comun  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("nombre")
    ap.add_argument("--var", default="fuerte")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--perfil", default="auto")
    ap.add_argument("--ids", default="")
    ap.add_argument("--dir", default="", help="DIR/<id>__<var>.png en vez del corpus")
    ap.add_argument("--forzar", action="store_true", help="el despliegue de pliegues siempre gana (sin compuerta de confianza)")
    ap.add_argument("--uvdoc2", action="store_true", help="aplica UVDoc dos veces")
    ap.add_argument("--uvdoc_pad", type=float, default=0.0, help="margen (fracción del lado) de papel añadido antes de UVDoc")
    ap.add_argument("--minimo", type=int, default=0, help="líneas no rectas mínimas para intentar el despliegue")
    a = ap.parse_args()
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    from legereocr import Legere
    import legereocr
    print("legereocr:", legereocr.__file__, flush=True)
    from legereocr.post import lineas_confiables
    from legereocr.motores import lineas_curvas as lc
    if a.forzar:
        lc.gana_despliegue = lambda *x, **k: True
    if a.minimo:
        _orig = lc.desplegar_pagina
        lc.desplegar_pagina = lambda img, det, lim, md=None, minimo=a.minimo: _orig(img, det, lim, md, minimo)
    if a.uvdoc2:
        from legereocr.pre import foto as _foto
        _d = _foto.desabombar
        _foto.desabombar = lambda img, md=None: _d(_d(img, md), md)
    if a.uvdoc_pad:
        import cv2, numpy as np
        from legereocr.pre import foto as _foto2
        _d2 = _foto2.desabombar
        def _pad(img, md=None, f=a.uvdoc_pad):
            h, w = img.shape[:2]
            m = int(max(h, w) * f)
            borde = np.concatenate([img[:20].reshape(-1, img.shape[-1]), img[-20:].reshape(-1, img.shape[-1])])
            col = tuple(int(v) for v in np.percentile(img.reshape(-1, img.shape[-1])[::97], 90, axis=0))
            g = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=col)
            return _d2(g, md)
        _foto2.desabombar = _pad
    L = Legere(perfil=a.perfil)
    sel = set(filter(None, a.ids.split(",")))
    out = {}
    for id_ in sorted(comun.ids()):
        if sel and id_ not in sel:
            continue
        for v in a.var.split(","):
            r = (Path(a.dir) / f"{id_}__{v}.png") if a.dir else comun.ruta(id_, v)
            t0 = time.perf_counter()
            doc = L.analizar(r)
            ms = (time.perf_counter() - t0) * 1000
            p = doc.paginas[0]
            conf = set(map(id, lineas_confiables(p)))
            d = p.diagnostico
            out[f"{id_}__{v}"] = {
                "texto": "\n".join(l.texto for l in lineas_confiables(p) if l.texto),
                "lineas": [{"t": l.texto, "c": round(l.confianza, 4), "caja": [round(x, 1) for x in l.caja],
                            "ok": id(l) in conf} for l in p.lineas],
                "diag": {k: d.get(k) for k in ("pliegue_intentado", "pliegue_gano", "nivel2_intentado", "nivel2_gano",
                                               "n_dudosas", "n_volteadas", "orientacion_grados", "reescalado",
                                               "alto_texto_px", "foto", "prop_conf_baja")},
                "ms": round(ms), "ancho": p.ancho, "alto": p.alto}
            print(id_, v, f"{ms/1000:.1f}s", flush=True)
    comun.SALIDAS.mkdir(exist_ok=True)
    (comun.SALIDAS / f"{a.nombre}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

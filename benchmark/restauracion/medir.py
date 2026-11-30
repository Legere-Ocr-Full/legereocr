"""Mide el CER del corpus fase 0 (GT) con un candidato de restauración ANTES del pipeline.

El candidato (``candidatos.py``) transforma la imagen y la guarda como PNG en una caché fuera del repo;
Legere (perfil auto, nivel 2 activo = default real) la analiza con todo su preprocesado normal encima.
``base`` = sin candidato (imagen original). Salida: JSONL incremental + JSON con texto por imagen.

Uso: .venv\Scripts\python.exe -I benchmark\restauracion\medir.py --cand base [--variantes fuerte] [--env K=V]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

for k in [k for k in os.environ if k.startswith("LEGERE_")]:
    del os.environ[k]
os.environ.update({"LEGERE_NIVEL2": "1", "LEGERE_ARENA": "0"})

import cv2                                   # noqa: E402
import numpy as np                           # noqa: E402

from legereocr import Legere                 # noqa: E402
from legereocr.post import lineas_confiables  # noqa: E402

DIR_CORPUS = RAIZ / "benchmark" / "fase0" / "corpus"


def leer(ruta: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(ruta), np.uint8), cv2.IMREAD_COLOR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default="base")
    ap.add_argument("--variantes", default="limpia,leve,media,fuerte")
    ap.add_argument("--ids", default="")
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--salida", type=Path, default=None)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--perfil", default="auto")
    ap.add_argument("--dir", type=Path, default=None, help="imágenes DIR/<id>__<variante>.png en vez del corpus")
    a = ap.parse_args()
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    import candidatos
    f = candidatos.obtener(a.cand) if a.cand in candidatos._REG else None
    cache = a.cache or Path(os.environ["TEMP"]) / "restauracion_cache" / a.cand
    cache.mkdir(parents=True, exist_ok=True)
    salida = a.salida or RAIZ / "benchmark" / "restauracion" / "resultados" / f"{a.cand}.json"
    salida.parent.mkdir(exist_ok=True)
    man = json.loads((DIR_CORPUS / "manifest.json").read_text(encoding="utf-8"))
    ids = set(filter(None, a.ids.split(",")))
    vs = a.variantes.split(",")
    legere = Legere(perfil=a.perfil, modelos_dir=RAIZ / "modelos")
    legere.analizar(DIR_CORPUS / man["items"][0]["variantes"]["limpia"]["archivo"])
    regs = []
    jl = open(salida.with_suffix(".jsonl"), "w", encoding="utf-8")
    for item in man["items"]:
        if ids and item["id"] not in ids:
            continue
        for v in vs:
            ruta = (a.dir / f"{item['id']}__{v}.png") if a.dir else DIR_CORPUS / item["variantes"][v]["archivo"]
            t_r = 0.0
            if f is None and a.cand != "base" and not a.dir:          # restaurado fuera de proceso (venv de torch): solo caché
                ruta_ocr = cache / f"{item['id']}__{v}.png"
                tj = cache / "tiempos.json"
                t_r = json.loads(tj.read_text())[f"{item['id']}__{v}"] if tj.exists() else 0.0
            elif f is not None:
                dest = cache / f"{item['id']}__{v}.png"
                t0 = time.perf_counter()
                if not dest.exists():
                    img = leer(ruta)
                    out = f(img)
                    cv2.imencode(".png", out)[1].tofile(str(dest))
                    t_r = time.perf_counter() - t0
                ruta_ocr = dest
            else:
                ruta_ocr = ruta
            t0 = time.perf_counter()
            doc = legere.analizar(ruta_ocr)
            t = time.perf_counter() - t0
            p = doc.paginas[0]
            texto = "\n".join(l.texto for l in lineas_confiables(p) if l.texto)
            d = p.diagnostico
            reg = {"id": item["id"], "variante": v, "fuente": item["fuente"], "texto": texto,
                   "tiempo_ms": round(t * 1000, 1), "tiempo_rest_ms": round(t_r * 1000, 1),
                   "n2": bool(d.get("nivel2_intentado")), "n2g": bool(d.get("nivel2_gano")),
                   "diag": {k: d.get(k) for k in ("brillo_medio", "contraste_tinta", "nitidez", "ruido",
                            "sombra", "oscura", "lavada", "bajo_contraste", "borrosa", "ruidosa",
                            "iluminacion_desigual", "alto_texto_px", "reescalado", "prop_conf_baja",
                            "skew_estimado_grados", "foto")}}
            regs.append(reg)
            jl.write(json.dumps(reg, ensure_ascii=False) + "\n"); jl.flush()
            print(item["id"], v, f"{t:.1f}s", flush=True)
    salida.write_text(json.dumps({"cand": a.cand, "env": a.env, "resultados": regs}, ensure_ascii=False),
                      encoding="utf-8")


if __name__ == "__main__":
    main()

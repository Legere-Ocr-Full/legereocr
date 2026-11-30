r"""Mide Legere sobre un banco de desenfoque con un método (transformación previa) y un modo.

Modos: ``full`` = Legere.analizar completo; ``min`` = detector + reconocedor directos (sin pre ni post) con
``--cajas img|limpia`` (de dónde salen las cajas: de la imagen medida o de la página limpia = ORÁCULO de cajas) y
``--lado N`` (lado del detector). Salida JSONL reanudable, puntuable con ``fotometria/puntuar.py``.

Uso: python -I benchmark\restauracion\desenfoque\medir.py --banco b.json --salida m.jsonl --metodo ninguno
        [--modo full|min] [--cajas img|limpia] [--lado 1754] [--env K=V ...] [--conds d30,d40]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[3])
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(AQUI))
for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_CORPUS_GT")]:
    del os.environ[k]
os.environ.update({"LEGERE_ARENA": "0"})

import cv2      # noqa: E402
import numpy as np  # noqa: E402


def leer_gris(ruta):
    return cv2.imdecode(np.fromfile(str(ruta), np.uint8), cv2.IMREAD_GRAYSCALE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--metodo", default="ninguno")
    ap.add_argument("--modo", default="full", choices=["full", "min"])
    ap.add_argument("--cajas", default="img", choices=["img", "limpia"])
    ap.add_argument("--lado", type=int, default=0)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--conds", default="")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--paginas", type=int, default=0, help="solo las N primeras páginas base (orden por id)")
    ap.add_argument("--guardar", type=Path, default=None, help="guarda la imagen transformada en este directorio")
    a = ap.parse_args()
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    import metodos
    from legereocr import Legere
    from legereocr.post import lineas_confiables
    f = metodos.obtener(a.metodo)
    items = json.loads(a.banco.read_text(encoding="utf-8"))
    if a.conds:
        cs = set(a.conds.split(","))
        items = [i for i in items if i["cond"] in cs]
    if a.paginas:
        bases = sorted({i["base"] for i in items})[: a.paginas]
        items = [i for i in items if i["base"] in bases]
    if a.max:
        items = items[: a.max]
    hechos = set()
    if a.salida.exists():
        hechos = {json.loads(l)["id"] for l in a.salida.read_text(encoding="utf-8").splitlines() if l.strip()}
    legere = Legere(perfil="auto", modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
    tmp = Path(tempfile.mkdtemp(prefix="desenf_"))
    if a.guardar:
        a.guardar.mkdir(parents=True, exist_ok=True)
    with a.salida.open("a", encoding="utf-8") as fh:
        for it in items:
            if it["id"] in hechos:
                continue
            img = leer_gris(it["img"])
            t0 = time.perf_counter()
            out, info = f(img, it)
            t_r = time.perf_counter() - t0
            if a.guardar:
                cv2.imencode(".png", out)[1].tofile(str(a.guardar / (it["id"] + ".png")))
            t0 = time.perf_counter()
            try:
                if a.modo == "full":
                    ruta = tmp / "x.png"
                    cv2.imencode(".png", out)[1].tofile(str(ruta))
                    p = legere.analizar(str(ruta)).paginas[0]
                    texto = "\n".join(l.texto for l in lineas_confiables(p) if l.texto)
                    ncaj = len(p.lineas)
                    diag = {k: p.diagnostico.get(k) for k in ("rescate_intentado", "prop_conf_baja")}
                else:
                    from legereocr.motores.reconocimiento import recortar_caja
                    det, rec, _ = legere._asegurar_motores()
                    bgr = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
                    fuente = bgr if a.cajas == "img" else cv2.cvtColor(leer_gris(it["limpia"]), cv2.COLOR_GRAY2BGR)
                    cajas = det.detectar(fuente, limite_lado=a.lado or None)
                    lin = rec.reconocer(bgr, cajas, recortes=[recortar_caja(bgr, c) for c in cajas])
                    texto = "\n".join(l.texto for l in lin if l.texto)
                    ncaj = len(cajas)
                    diag = {}
            except Exception as e:                                     # noqa: BLE001
                fh.write(json.dumps({"id": it["id"], "cond": it["cond"], "error": type(e).__name__ + str(e)[:80]}) + "\n")
                continue
            t = time.perf_counter() - t0
            fh.write(json.dumps({"id": it["id"], "cond": it["cond"], "seg": round(t, 2), "seg_rest": round(t_r, 3),
                                 "ncajas": ncaj, "texto": texto, "info": info, "diag": diag}, ensure_ascii=False) + "\n")
            fh.flush()
            print(it["id"], round(t, 2), flush=True)


if __name__ == "__main__":
    main()

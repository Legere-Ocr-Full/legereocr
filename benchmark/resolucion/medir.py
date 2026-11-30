"""CER por resolución: degrada las bases GT fase 0 (300 dpi) a 72/100/150 dpi equivalentes.

Cada base (variante ``limpia`` por defecto) se reduce con INTER_AREA por el factor dpi/300 y se
pasa por ``Legere.analizar``; se mide CER micro contra el GT (misma normalización que
``benchmark/fase0/metricas.py``) y el alto mediano de línea detectada.

Uso (corpus fase 0 gitignorado; ``--corpus`` si no está en este clon):
  .venv\\Scripts\\python.exe -X utf8 benchmark\\resolucion\\medir.py --perfil maximo --salida r.json
  ... --dpis 72,100,150,300 --variante limpia --n 0  (n=0: todas las bases)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))

from rapidfuzz.distance import Levenshtein  # noqa: E402
import metricas  # noqa: E402

from legereocr import Legere  # noqa: E402
from legereocr.post import lineas_confiables  # noqa: E402

DPI_BASE = 300


def _cargar(ruta: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(ruta), dtype=np.uint8), cv2.IMREAD_COLOR)


def _guardar(ruta: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(str(ruta))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(RAIZ / "benchmark" / "fase0" / "corpus"))
    ap.add_argument("--modelos", default=str(RAIZ / "modelos"))
    ap.add_argument("--perfil", default="maximo")
    ap.add_argument("--dpis", default="72,100,150,300")
    ap.add_argument("--variante", default="limpia")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--paso", type=int, default=1, help="1 de cada N bases")
    ap.add_argument("--umbral", type=float, default=0.0)
    ap.add_argument("--objetivo", type=float, default=0.0)
    ap.add_argument("--salida", default="")
    a = ap.parse_args()

    from legereocr.pre import reescalado
    if a.umbral:
        reescalado.UMBRAL_ALTO_PX = a.umbral
    if a.objetivo:
        reescalado.OBJETIVO_ALTO_PX = a.objetivo
    corpus = Path(a.corpus)
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    items = [i for i in manifest["items"] if a.variante in i["variantes"]]
    items = items[:: a.paso]
    if a.n:
        items = items[: a.n]
    dpis = [int(d) for d in a.dpis.split(",")]
    legere = Legere(perfil=a.perfil, modelos_dir=Path(a.modelos))
    print("legereocr:", sys.modules["legereocr"].__file__, "| reescalar:",
          os.environ.get("LEGERE_REESCALAR", "(defecto)"), flush=True)

    tmp = Path(tempfile.mkdtemp(prefix="res_"))
    filas = []
    for it in items:
        gt = (corpus / it["gt"]).read_text(encoding="utf-8")
        gt_plano = " ".join(metricas.normalizar_lineas(gt))
        img0 = _cargar(corpus / it["variantes"][a.variante]["archivo"])
        for dpi in dpis:
            img = img0
            if dpi != DPI_BASE:
                f = dpi / DPI_BASE
                img = cv2.resize(img0, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            ruta = tmp / f"{it['id']}_{dpi}.png"
            _guardar(ruta, img)
            t0 = time.perf_counter()
            doc = legere.analizar(ruta)
            ms = (time.perf_counter() - t0) * 1000
            pag = doc.paginas[0]
            texto = "\n".join(l.texto for l in lineas_confiables(pag) if l.texto)
            ocr_plano = " ".join(metricas.normalizar_lineas(texto))
            alturas = [l.caja[3] - l.caja[1] for l in pag.lineas if l.texto]
            filas.append({
                "id": it["id"], "dpi": dpi, "dist": Levenshtein.distance(gt_plano, ocr_plano),
                "n_gt": len(gt_plano), "n_lineas": len(pag.lineas),
                "alto_med": round(statistics.median(alturas), 1) if alturas else 0.0,
                "escala": pag.transformacion.escala, "ms": round(ms),
                "reescalado": pag.diagnostico.get("reescalado"),
            })
            ruta.unlink()
        print(it["id"], [(f["dpi"], round(f["dist"] / max(f["n_gt"], 1), 3))
                         for f in filas if f["id"] == it["id"]], flush=True)
    resumen = {}
    for dpi in dpis:
        fs = [f for f in filas if f["dpi"] == dpi]
        resumen[dpi] = {
            "cer_micro": round(sum(f["dist"] for f in fs) / max(sum(f["n_gt"] for f in fs), 1), 5),
            "lineas": sum(f["n_lineas"] for f in fs),
            "alto_med": round(statistics.median([f["alto_med"] for f in fs]), 1),
            "ms_med": round(statistics.median([f["ms"] for f in fs])),
        }
    print(json.dumps(resumen, indent=1))
    if a.salida:
        Path(a.salida).write_text(json.dumps({"perfil": a.perfil, "resumen": resumen, "filas": filas},
                                             indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

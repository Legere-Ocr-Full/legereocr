r"""Lee los bancos del experimento SR/redetección/DPI con una variante y guarda el texto por imagen (JSONL reanudable).

Fuentes (``--fuente``):
  gt172    las 172 imágenes del corpus fase 0 tal cual (43 bases x limpia/leve/media/fuerte)
  bajares  limpia y fuerte reducidas con INTER_AREA a 100 y 120 dpi (de 300)
  banco    ``--banco b.json`` (banco.py de fotometría: tinta tenue c225/x5/x6, poca luz ll18/ll30)
Variantes (``--var``, composición con '+'):  sr=lanczos|unsharp|esrgan|swin  (ampliador del re-OCR de dudosas)
  redet=<lado>|medium  (volver a detectar si hay pocas cajas; ver ``redeteccion.py``)  env:K=V (variable LEGERE_*)
Uso: .venv\Scripts\python.exe -I -X utf8 benchmark\resolucion\medir_sr.py --fuente gt172 --var sr=esrgan --salida x.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

for k in [k for k in os.environ if k.startswith("LEGERE_")]:
    del os.environ[k]
os.environ["LEGERE_ARENA"] = "0"

import cv2  # noqa: E402
import numpy as np  # noqa: E402

CORPUS = RAIZ / "benchmark" / "fase0" / "corpus"


def _leer(ruta) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(ruta), dtype=np.uint8), cv2.IMREAD_COLOR)


def elementos(fuente: str, banco: str):
    """Genera ``(id, base, grupo, ruta_gt, ruta_img, dpi_reducir)``."""
    if fuente == "xfund":     # ``banco`` = lista de trabajo de preparar_xfund.py
        for t in json.loads(Path(banco).read_text(encoding="utf-8")):
            yield t["clave"], t["clave"], str(t.get("nivel", "xfund")), "", t["ruta"], 0
        return
    if fuente == "banco":
        for i in json.loads(Path(banco).read_text(encoding="utf-8")):
            yield i["id"], i["base"], i["cond"], i["gt"], i["img"], 0
        return
    man = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    for it in man["items"]:
        gt = str(CORPUS / it["gt"])
        if fuente == "gt172":
            for v, d in it["variantes"].items():
                yield f"{it['id']}__{v}", it["id"], v, gt, str(CORPUS / d["archivo"]), 0
        else:
            for v in ("limpia", "fuerte"):
                for dpi in (100, 120):
                    yield (f"{it['id']}__{v}__{dpi}", it["id"], f"{v}{dpi}", gt,
                           str(CORPUS / it["variantes"][v]["archivo"]), dpi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuente", required=True, choices=["gt172", "bajares", "banco", "xfund"])
    ap.add_argument("--banco", default="")
    ap.add_argument("--var", default="base")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--perfil", default="equilibrado")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--grupos", default="")
    ap.add_argument("--paso", type=int, default=1)
    a = ap.parse_args()
    sr = "lanczos"
    redet = None
    for parte in a.var.split("+"):
        if parte.startswith("sr="):
            sr = parte[3:]
        elif parte.startswith("redet="):
            redet = parte[6:]
        elif parte.startswith("env:"):
            k, v = parte[4:].split("=", 1)
            os.environ[k] = v
    from legereocr import Legere
    from legereocr.post import lineas_confiables
    import sr_linea
    sr_linea.instalar(sr)
    import redeteccion
    if redet:
        redeteccion.instalar(redet)
    items = list(elementos(a.fuente, a.banco))[:: a.paso]
    if a.grupos:
        g = set(a.grupos.split(","))
        items = [i for i in items if i[2] in g]
    if a.max:
        items = items[: a.max]
    hechos = set()
    if a.salida.exists():
        hechos = {json.loads(l)["id"] for l in a.salida.read_text(encoding="utf-8").splitlines() if l.strip()}
    legere = Legere(perfil=a.perfil, modelos_dir=RAIZ / "modelos")
    tmp = Path(tempfile.mkdtemp(prefix="sr_"))
    with a.salida.open("a", encoding="utf-8") as fh:
        for id_, base, grupo, gt, img, dpi in items:
            if id_ in hechos:
                continue
            ruta = img
            if dpi:
                im = _leer(img)
                f = dpi / 300.0
                im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
                ruta = str(tmp / "x.png")
                cv2.imencode(".png", im)[1].tofile(ruta)
            redeteccion.ESTADO.clear()
            n0, t_sr0 = sr_linea.SEGUNDOS["n"], sr_linea.SEGUNDOS["t"]
            t0 = time.perf_counter()
            try:
                doc = legere.analizar(ruta)
            except Exception as e:  # noqa: BLE001
                fh.write(json.dumps({"id": id_, "error": type(e).__name__}) + "\n")
                continue
            seg = time.perf_counter() - t0
            p = doc.paginas[0]
            d = p.diagnostico
            reg = {"id": id_, "clave": id_, "tiempo_ms": round(seg * 1000), "base": base, "grupo": grupo, "gt": gt, "seg": round(seg, 3),
                   "texto": "\n".join(l.texto for l in lineas_confiables(p) if l.texto),
                   "n_lineas": len(p.lineas), "sr_n": sr_linea.SEGUNDOS["n"] - n0,
                   "sr_seg": round(sr_linea.SEGUNDOS["t"] - t_sr0, 3),
                   "reocr": [d.get(k) for k in ("n_reocr_intentadas", "n_reocr_mejoradas", "n_reocr_rescatadas")],
                   "dpi_det": d.get("dpi_deteccion"), "redet": dict(redeteccion.ESTADO) if redet else None}
            fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
            fh.flush()
            print(id_, reg["seg"], reg["reocr"], flush=True)


if __name__ == "__main__":
    main()

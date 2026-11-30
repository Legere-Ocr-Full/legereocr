r"""Vías (b) y (c) de la prueba de sellos, con el Python del venv de Paddle y bajo tope de memoria::

    python -I benchmark/con_tope.py --gb 8 -- ^
        <venv-paddle>/Scripts/python.exe -X utf8 benchmark/sellos/paddle_sellos.py c --seal-det DIR_ONNX

``c``: pipeline de sellos de Paddle COMPLETO (layout PP-DocLayout_plus-L + PP-OCRv4_server_seal_det con
su rectificador curvo + reconocedor), onnxruntime; escribe ``salidas/c.json`` (misma forma que las demás vías).
``b``: SOLO el seal_det ONNX convertido por nosotros + el rectificador de ``seal_det_warp.py`` sobre las cajas de
sello que halló nuestro localizador (``salidas/a.json``); guarda los recortes rectificados en ``salidas/b_cortes``
para que el reconocedor de LegereOCR los lea (``medir.py correr --via b``). ``DIR_ONNX`` lleva ``inference.onnx``
+ ``inference.yml`` del modelo. Reconocedor del pipeline (c): PP-OCRv5_server_rec en caché (el v4 no está local).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
CORPUS = AQUI / "corpus"
SALIDAS = AQUI / "salidas"
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", os.path.join((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")), "paddlex_v3"))
CACHE = Path(os.environ["PADDLE_PDX_CACHE_HOME"]) / "official_models"


class PicoRam:
    def __init__(self):
        import psutil
        self.p, self.pico, self._fin = psutil.Process(), 0, threading.Event()
        self._t = threading.Thread(target=self._bucle, daemon=True)

    def _bucle(self):
        while not self._fin.is_set():
            try:
                r = self.p.memory_info().rss + sum(h.memory_info().rss for h in self.p.children(recursive=True))
                self.pico = max(self.pico, r)
            except Exception:
                pass
            self._fin.wait(0.2)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._fin.set()


def _imagen(nombre):
    import cv2
    import numpy as np
    return cv2.imdecode(np.fromfile(str(CORPUS / nombre), np.uint8), cv2.IMREAD_COLOR)


def via_c(seal_det: Path, maximo, hilos):
    from paddleocr import SealRecognition
    meta = json.loads((CORPUS / "verdad.json").read_text(encoding="utf-8"))[:maximo]
    t0 = time.perf_counter()
    with PicoRam() as ram:
        pipe = SealRecognition(
            engine="onnxruntime", engine_config={"intra_op_num_threads": hilos, "enable_cpu_mem_arena": False},
            use_doc_orientation_classify=False, use_doc_unwarping=False, use_layout_detection=True,
            layout_detection_model_name="PP-DocLayout_plus-L", layout_detection_model_dir=str(CACHE / "PP-DocLayout_plus-L_onnx"),
            seal_text_detection_model_name="PP-OCRv4_server_seal_det", seal_text_detection_model_dir=str(seal_det),
            text_recognition_model_name="PP-OCRv5_server_rec", text_recognition_model_dir=str(CACHE / "PP-OCRv5_server_rec_onnx"))
        carga = time.perf_counter() - t0
        filas = []
        for p in meta:
            t1 = time.perf_counter()
            res = list(pipe.predict(str(CORPUS / p["id"])))
            fila = {"id": p["id"], "sellos": []}
            for r in res:
                lay = r["layout_det_res"]["boxes"] if "layout_det_res" in r else []
                cajas = [b["coordinate"] for b in lay if b.get("label") == "seal"]
                for k, sr in enumerate(r["seal_res_list"]):
                    textos = [t for t in sr.get("rec_texts", []) if t]
                    caja = cajas[k] if k < len(cajas) else [0, 0, 1, 1]
                    fila["sellos"].append({"caja": [float(v) for v in caja], "texto": " ".join(textos), "forma": "?"})
            fila["s"] = round(time.perf_counter() - t1, 3)
            filas.append(fila)
    SALIDAS.mkdir(exist_ok=True)
    (SALIDAS / "c.json").write_text(json.dumps(filas, ensure_ascii=False), encoding="utf-8")
    n = sum(len(f["sellos"]) for f in filas)
    print(f"vía c: {len(filas)} páginas, {n} sellos; carga {carga:.1f}s; pico RAM {ram.pico / 2**20:.0f} MB; "
          f"{sum(f['s'] for f in filas) / len(filas):.2f} s/pág")


def _roi(img, p, k, s, aislados: bool):
    import cv2
    import numpy as np
    if aislados:
        return cv2.imdecode(np.fromfile(str(SALIDAS / "aislados" / f"{p['id'][:-4]}_{k}.png"), np.uint8), cv2.IMREAD_COLOR)
    x0, y0, x1, y1 = s["caja"]
    m = int(0.08 * max(x1 - x0, y1 - y0))
    return np.ascontiguousarray(img[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m])


def via_c2(seal_det: Path, maximo, hilos, aislados=False):
    """Sub-pipeline de sellos de Paddle (seal_det + rectificador + rec) sobre las cajas de nuestro localizador."""
    import cv2
    import numpy as np
    from paddleocr import SealRecognition
    meta = json.loads((CORPUS / "verdad.json").read_text(encoding="utf-8"))[:maximo]
    cand = {f["id"]: f["sellos"] for f in json.loads((SALIDAS / "a.json").read_text(encoding="utf-8"))}
    with PicoRam() as ram:
        pipe = SealRecognition(
            engine="onnxruntime", engine_config={"intra_op_num_threads": hilos, "enable_cpu_mem_arena": False},
            use_doc_orientation_classify=False, use_doc_unwarping=False, use_layout_detection=False,
            seal_text_detection_model_name="PP-OCRv4_server_seal_det", seal_text_detection_model_dir=str(seal_det),
            text_recognition_model_name="PP-OCRv5_server_rec", text_recognition_model_dir=str(CACHE / "PP-OCRv5_server_rec_onnx"))
        filas = []
        for p in meta:
            img = _imagen(p["id"])
            fila = {"id": p["id"], "sellos": []}
            t1 = time.perf_counter()
            for k, s in enumerate(cand.get(p["id"], [])):
                roi = _roi(img, p, k, s, aislados)
                textos = []
                for r in pipe.predict(roi):
                    for sr in r["seal_res_list"]:
                        textos += [t for t in sr.get("rec_texts", []) if t]
                fila["sellos"].append({"caja": s["caja"], "texto": " ".join(textos), "forma": s.get("forma", "?")})
            fila["s"] = round(time.perf_counter() - t1, 3)
            filas.append(fila)
    (SALIDAS / ("c2i.json" if aislados else "c2.json")).write_text(json.dumps(filas, ensure_ascii=False), encoding="utf-8")
    n = sum(len(f["sellos"]) for f in filas)
    print(f"vía c2: {len(filas)} páginas, {n} sellos; pico RAM {ram.pico / 2**20:.0f} MB; "
          f"{sum(f['s'] for f in filas) / max(n, 1):.2f} s/sello")


def via_b(seal_det: Path, maximo, hilos, aislados=False):
    import cv2
    import numpy as np
    from paddleocr import TextDetection
    from paddlex.inference.pipelines.components.common.seal_det_warp import AutoRectifier

    meta = json.loads((CORPUS / "verdad.json").read_text(encoding="utf-8"))[:maximo]
    cand = {f["id"]: f["sellos"] for f in json.loads((SALIDAS / "a.json").read_text(encoding="utf-8"))}
    destino = SALIDAS / "b_cortes"
    destino.mkdir(parents=True, exist_ok=True)
    with PicoRam() as ram:
        det = TextDetection(model_name="PP-OCRv4_server_seal_det", model_dir=str(seal_det), engine="onnxruntime",
                            engine_config={"intra_op_num_threads": hilos, "enable_cpu_mem_arena": False},
                            limit_side_len=736, limit_type="min", thresh=0.2, box_thresh=0.6, unclip_ratio=0.5)
        rect = AutoRectifier()
        indice, t_det, t_rect, n_sel = [], 0.0, 0.0, 0
        for p in meta:
            img = _imagen(p["id"])
            for k, s in enumerate(cand.get(p["id"], [])):
                roi = _roi(img, p, k, s, aislados)
                t = time.perf_counter()
                res = list(det.predict(roi))[0]
                t_det += time.perf_counter() - t
                polys = res["dt_polys"]
                t = time.perf_counter()
                cortes = []
                for poly in polys:
                    pts = np.asarray(poly).reshape(-1).tolist()
                    cortes.append(rect(roi, pts))
                t_rect += time.perf_counter() - t
                n_sel += 1
                for j, c in enumerate(cortes):
                    nombre = f"{p['id'][:-4]}_{k}_{j:02d}.png"
                    cv2.imencode(".png", c)[1].tofile(str(destino / nombre))
                    indice.append({"id": p["id"], "sello": k, "caja": s["caja"], "forma": s.get("forma", "?"),
                                   "poly": np.asarray(poly).reshape(-1, 2)[:, 0].mean().item(), "corte": nombre})
    (SALIDAS / "b_indice.json").write_text(json.dumps(indice), encoding="utf-8")
    (SALIDAS / "b_tiempos.json").write_text(json.dumps({"det_s": t_det, "rect_s": t_rect, "sellos": n_sel,
                                                        "pico_mb": ram.pico / 2**20}), encoding="utf-8")
    print(f"vía b etapa 1: {n_sel} sellos, {len(indice)} recortes; det {t_det / max(n_sel, 1):.2f} s/sello, "
          f"rectificado {t_rect / max(n_sel, 1):.2f} s/sello; pico RAM {ram.pico / 2**20:.0f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("via", choices=["b", "c", "c2"])
    ap.add_argument("--seal-det", type=Path, required=True)
    ap.add_argument("--max", type=int, default=None)
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--aislados", action="store_true", help="usa los recortes con tinta aislada de medir.py aislar")
    a = ap.parse_args()
    if a.via == "c":
        via_c(a.seal_det, a.max, a.hilos)
    else:
        {"c2": via_c2, "b": via_b}[a.via](a.seal_det, a.max, a.hilos, a.aislados)
    sys.exit(0)

"""RapidTable (``rapid-table==3.0.2``) sobre tablas RECORTADAS: SLANet_plus (onnxruntime) o UniTable (torch).

Mismas 60 tablas por banco y mismo preprocesado que ``medir_paddle.py`` (x2 si el lado mayor < 1100 px y margen).
Texto: OCR de RapidOCR con sus modelos por defecto (PP-OCRv6 small). SLANet_plus usa el OCR incorporado de RapidTable
(``use_ocr=True``); UniTable corre en el venv de Docling (que trae torch) y recibe el OCR de Docling
(``--ocr docling``: los mismos modelos PP-OCRv6 small sobre torch), porque ese venv no trae onnxruntime.

    RIVALES_MODELOS=<modelos rapidocr> RAPIDTABLE_MODELOS=<slanet-plus.onnx y unitable/> LEGERE_MUESTRAS=... \\
        python -I -X utf8 rapidtable_tablas.py --modelo slanet_plus --salida a.jsonl
Bajo ``benchmark/con_tope.py --gb 8``. Salida: jsonl con ``html_pred`` (se puntúa con ``puntuar.py``).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402


def _pico():
    try:
        import psutil
    except ImportError:   # el venv de RapidTable no lo trae: el pico lo da con_tope.py
        return {"pico": 0}, threading.Event()
    p = psutil.Process()
    est = {"pico": 0}
    fin = threading.Event()

    def bucle():
        while not fin.is_set():
            try:
                est["pico"] = max(est["pico"], p.memory_info().rss + sum(h.memory_info().rss for h in p.children(recursive=True)))
            except Exception:
                pass
            fin.wait(0.2)
    threading.Thread(target=bucle, daemon=True).start()
    return est, fin


def _docling_ocr(hilos: int):
    """Lector OCR de Docling (RapidOCR sobre torch, PP-OCRv6 small) para el venv de Docling."""
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.pipeline_options import RapidOcrOptions
    from docling.models.stages.ocr.rapid_ocr_model import RapidOcrModel
    arte = os.environ.get("DOCLING_ARTIFACTS_PATH") or sys.exit("Falta DOCLING_ARTIFACTS_PATH")
    m = RapidOcrModel(True, Path(arte), RapidOcrOptions(backend="torch"), AcceleratorOptions(num_threads=hilos, device="cpu"))
    return m.reader


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", choices=["slanet_plus", "unitable"], required=True)
    ap.add_argument("--ocr", choices=["rapidtable", "docling"], default="rapidtable")
    ap.add_argument("--bancos", nargs="+", default=comun.BANCOS)
    ap.add_argument("--muestras", default=None)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--escala", default="auto")
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    muestras = comun.carpeta_muestras(a.muestras)
    mod = Path(os.environ.get("RAPIDTABLE_MODELOS") or sys.exit("Falta RAPIDTABLE_MODELOS (slanet-plus.onnx y unitable/)"))

    if os.environ.get("RAPIDTABLE_PKG"):   # paquete descomprimido (UniTable corre en el venv de Docling, que no lo trae)
        sys.path.insert(0, os.environ["RAPIDTABLE_PKG"])
    from rapid_table import ModelType, RapidTable, RapidTableInput
    est, fin = _pico()
    t0 = time.perf_counter()
    ocr_params = {}
    rapidocr_modelos = os.environ.get("RIVALES_MODELOS")
    if rapidocr_modelos:
        ocr_params["Global.model_root_dir"] = rapidocr_modelos
    use_ocr = a.ocr == "rapidtable"
    if a.modelo == "slanet_plus":
        cfg = RapidTableInput(model_type=ModelType.SLANETPLUS, model_dir_or_path=str(mod / "slanet-plus.onnx"),
                              engine_cfg={"intra_op_num_threads": a.hilos}, use_ocr=use_ocr, ocr_params=ocr_params)
    else:
        import torch
        torch.set_num_threads(a.hilos)
        cfg = RapidTableInput(model_type=ModelType.UNITABLE,
                              model_dir_or_path={"encoder": str(mod / "unitable" / "encoder.pth"),
                                                 "decoder": str(mod / "unitable" / "decoder.pth"),
                                                 "vocab": str(mod / "unitable" / "vocab.json")},
                              use_ocr=use_ocr, ocr_params=ocr_params)
    motor = RapidTable(cfg)
    if not use_ocr:
        motor.cfg.use_ocr = True   # el OCR llega ya hecho (ocr_results); sin esto RapidTable salta la union celdas-texto
    lector = None if use_ocr else _docling_ocr(a.hilos)
    carga = round(time.perf_counter() - t0, 1)

    import contextlib
    # RapidTable no desactiva el grafo de autograd al decodificar UniTable: sin esto una tabla pasa de 10 GB de pico y no
    # cabe en el tope de 8 GB; con ``no_grad`` (API publica de torch, el modelo no cambia) el pico es de 1 GB.
    if a.modelo == "unitable":
        import torch
        sin_grad = torch.no_grad
    else:
        sin_grad = contextlib.nullcontext
    ya = comun.hechos(a.salida)
    with a.salida.open("a", encoding="utf-8") as fh:
        for banco in a.bancos:
            lista = comun.items(muestras, banco)
            if a.max:
                lista = lista[: a.max]
            for it in lista:
                if (banco, it["id"]) in ya:
                    continue
                img = comun.preparar(comun.cargar_imagen(muestras, banco, it["id"]), a.escala)
                reg = {"motor": f"rapidtable-{a.modelo}", "banco": banco, "id": it["id"], "particion": it["particion"]}
                t1 = time.perf_counter()
                try:
                    with sin_grad():
                        if lector is not None:
                            r = lector(img)
                            if r is None or r.boxes is None:
                                raise RuntimeError("OCR vacio")
                            res = motor(img, ocr_results=[(r.boxes, r.txts, r.scores)])
                        else:
                            res = motor(img)
                    htmls = res.pred_htmls
                    if htmls and htmls[0]:
                        m = re.search(r"<table.*</table>", htmls[0], re.S)
                        reg.update(detectada=True, n_tablas=1, html_pred=m.group(0) if m else htmls[0])
                    else:
                        reg["detectada"] = False
                except Exception as e:  # noqa: BLE001
                    reg.update(detectada=False, error=f"{type(e).__name__}: {e}"[:200])
                reg["s"] = round(time.perf_counter() - t1, 2)
                reg["html_gt"] = it["html"]
                fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                fh.flush()
                print(banco, it["id"][:24], f"{reg['s']}s", reg.get("error", ""), flush=True)
    fin.set()
    print("carga_s", carga, "ram_pico_gb", round(est["pico"] / 2**30, 2))


if __name__ == "__main__":
    main()

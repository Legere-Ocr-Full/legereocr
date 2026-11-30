"""Fase 1 (con torch, venv de Docling): estructura OTSL + cajas de TableFormer sobre las tablas recortadas.

NO usa OCR ni el emparejado de celdas de Docling: solo el modelo (etiquetas OTSL y una caja normalizada por celda).
Mismas 60 tablas por banco y mismo preprocesado que ``benchmark/comparativa/tablas_rivales`` (x2 si el lado mayor mide
< 1100 px, margen de fondo). Salida: un jsonl por tabla con ``otsl``, ``cajas`` (xyxy normalizadas a la imagen
entregada) y ``ancho``/``alto`` de esa imagen. Se consume desde el entorno de Legere con ``medir_estructura.py``.

    LEGERE_MUESTRAS=... DOCLING_ARTIFACTS_PATH=... python -I -X utf8 extraer_estructura.py --modo fast --salida f.jsonl
Bajo ``benchmark/con_tope.py --gb 8``. Entorno: ``docling==2.142.0`` / ``docling-ibm-models``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ / "benchmark" / "comparativa" / "tablas_rivales"))
import comun  # noqa: E402


def cargar_predictor(arte: Path, modo: str, hilos: int):
    import docling_ibm_models.tableformer.common as c
    from docling_ibm_models.tableformer.data_management.tf_predictor import TFPredictor
    carpeta = arte / "docling-project--docling-models" / "model_artifacts" / "tableformer" / modo
    if not carpeta.exists():
        carpeta = arte / "model_artifacts" / "tableformer" / modo
    cfg = c.read_config(str(carpeta / "tm_config.json"))
    cfg["model"]["save_dir"] = str(carpeta)
    return TFPredictor(cfg, "cpu", hilos)


def predecir(pred, rgb):
    """(otsl, cajas_normalizadas_xyxy) de una imagen RGB; mismo camino que ``predict_dummy`` de docling-ibm-models."""
    import torch
    import docling_ibm_models.tableformer.utils.utils as u
    img, _ = pred.resize_img(rgb, height=1024)
    lote = pred._prepare_image(img)
    cfg = pred._config["predict"]
    with torch.no_grad():
        seq, clases, coord = pred._model.predict(lote, cfg["max_steps"], cfg["beam_size"])
        cajas = [] if (coord is None or len(coord) == 0) else u.box_cxcywh_to_xyxy(coord).tolist()
    prediccion = {"bboxes": cajas, "tag_seq": seq}
    prediccion["rs_seq"] = pred._get_html_tags(seq)
    from docling_ibm_models.tableformer.otsl import otsl_to_html
    prediccion["html_seq"] = otsl_to_html(prediccion["rs_seq"], False)
    sync, corr = pred._check_bbox_sync(prediccion)
    return prediccion["rs_seq"], (prediccion["bboxes"] if sync else corr), sync


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["fast", "accurate"], default="fast")
    ap.add_argument("--bancos", nargs="+", default=comun.BANCOS)
    ap.add_argument("--muestras", default=None)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--n", type=int, default=comun.N_POR_BANCO, help="tablas por banco (partición prueba)")
    ap.add_argument("--particion", default="prueba")
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--escala", default="auto")
    ap.add_argument("--sin-margen", action="store_true", help="la imagen entra tal cual (sin margen de fondo)")
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    muestras = comun.carpeta_muestras(a.muestras)
    arte = os.environ.get("DOCLING_ARTIFACTS_PATH") or sys.exit("Falta DOCLING_ARTIFACTS_PATH.")
    import cv2
    import torch
    torch.set_num_threads(a.hilos)
    pred = cargar_predictor(Path(arte), a.modo, a.hilos)
    ya = comun.hechos(a.salida)
    with a.salida.open("a", encoding="utf-8") as fh:
        for banco in a.bancos:
            filas = [json.loads(x) for x in (muestras / banco / "gt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            lista = [i for i in filas if i["particion"] == a.particion][: a.n]
            if a.max:
                lista = lista[: a.max]
            for it in lista:
                if (banco, it["id"]) in ya:
                    continue
                img0 = comun.cargar_imagen(muestras, banco, it["id"])
                if a.sin_margen:
                    f = (2.0 if max(img0.shape[:2]) < 1100 else 1.0) if a.escala == "auto" else float(a.escala)
                    img = cv2.resize(img0, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC) if f != 1.0 else img0
                else:
                    img = comun.preparar(img0, a.escala)
                h, w = img.shape[:2]
                reg = {"modo": a.modo, "banco": banco, "id": it["id"], "ancho": w, "alto": h}
                t0 = time.perf_counter()
                try:
                    otsl, cajas, sync = predecir(pred, cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    reg.update(otsl=otsl, cajas=[[round(v, 5) for v in c] for c in cajas], sync=bool(sync))
                except Exception as e:  # noqa: BLE001
                    reg.update(error=f"{type(e).__name__}: {e}"[:200])
                reg["s"] = round(time.perf_counter() - t0, 2)
                fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                fh.flush()
                print(banco, it["id"][:24], len(reg.get("otsl", [])), f"{reg['s']}s", reg.get("error", ""), flush=True)


if __name__ == "__main__":
    main()

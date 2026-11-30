"""TEDS / TEDS-struct del HTML de tablas de PaddleOCR 3.7 sobre las mismas muestras que ``medir_externos.py``.

Se corre con el Python del venv de Paddle y bajo el tope de memoria::

    python -I benchmark/con_tope.py --gb 8 -- ^
        %VENV_PADDLE37%/Scripts/python.exe -X utf8 benchmark/tablas/externos/medir_paddle.py ^
        --motor v2 --salida benchmark/validacion/word-excel-2026-10-18/teds_paddle_v2.jsonl

Motores:
  v2         ``TableRecognitionPipelineV2`` sobre el recorte, SIN layout (la imagen ES la tabla): es el
             equivalente del ``--modo region`` de Legere (estructura + texto, no detección).
  estructura ``PPStructureV3`` sobre la imagen con margen (layout detecta la región, como ``--modo pipeline``).

Mismo preprocesado que Legere: ``--escala auto`` (x2 si el lado mayor < 1100 px) y margen de fondo. Solo cifras
en pantalla. Reanudable. Puntúa con el mismo ``teds.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
_DESCARGAS = os.environ.get("LEGERE_DESCARGAS") or sys.exit(
    "Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", os.path.join(_DESCARGAS, "paddlex_v3"))
MUESTRAS = Path(_DESCARGAS) / "muestras"


def _margen(img, frac: float = 0.08):
    import cv2
    import numpy as np
    h, w = img.shape[:2]
    p = max(24, int(frac * max(h, w)))
    borde = img[[0, -1], :, :].reshape(-1, 3)
    fondo = [int(v) for v in np.median(borde, axis=0)]
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=fondo)


def _pico():
    import psutil
    p = psutil.Process()
    est = {"pico": 0}
    fin = threading.Event()

    def bucle():
        while not fin.is_set():
            try:
                r = p.memory_info().rss + sum(h.memory_info().rss for h in p.children(recursive=True))
                est["pico"] = max(est["pico"], r)
            except Exception:
                pass
            fin.wait(0.2)
    t = threading.Thread(target=bucle, daemon=True)
    t.start()
    return est, fin


def _html_de(res) -> list[str]:
    out = []
    for r in res:
        for t in (r["table_res_list"] if "table_res_list" in r else []):
            h = t.get("pred_html") if hasattr(t, "get") else None
            if h:
                out.append(h)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bancos", nargs="+", default=["fintabnet", "pubtabnet", "pubtabnet_escaneo", "tabrecset"])
    ap.add_argument("--particion", choices=["desarrollo", "prueba", "ambas"], default="prueba")
    ap.add_argument("--motor", choices=["v2", "estructura"], default="v2")
    ap.add_argument("--escala", default="auto")
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--muestras", type=Path, default=MUESTRAS)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--solo-puntuar", action="store_true",
                    help="no corre Paddle: puntua el jsonl (con el Python de Legere, que trae rapidfuzz)")
    a = ap.parse_args()

    import cv2
    import numpy as np
    try:
        from teds import teds
    except ModuleNotFoundError:       # el venv de Paddle no trae rapidfuzz: se puntua aparte
        teds = None
    if a.solo_puntuar:
        return puntuar(a.salida, a.bancos)
    from paddleocr import PPStructureV3, TableRecognitionPipelineV2

    cfg = dict(engine="onnxruntime",
               engine_config={"intra_op_num_threads": a.hilos, "enable_cpu_mem_arena": False},
               use_doc_orientation_classify=False, use_doc_unwarping=False)
    est, fin = _pico()
    t0 = time.perf_counter()
    if a.motor == "v2":
        pipe = TableRecognitionPipelineV2(use_layout_detection=False,
                                          text_detection_model_name="PP-OCRv5_server_det",
                                          text_recognition_model_name="PP-OCRv5_server_rec", **cfg)
    else:
        pipe = PPStructureV3(use_formula_recognition=False, use_chart_recognition=False,
                             use_seal_recognition=False, use_table_recognition=True, **cfg)
    carga = round(time.perf_counter() - t0, 1)

    hechos = set()
    if a.salida.exists():
        for linea in a.salida.read_text(encoding="utf-8").splitlines():
            r = json.loads(linea)
            hechos.add((r["banco"], r["id"]))
    tmp = Path(tempfile.mkdtemp(prefix="pdx_t_"))
    with a.salida.open("a", encoding="utf-8") as fh:
        for banco in a.bancos:
            carpeta = a.muestras / banco
            items = [json.loads(x) for x in
                     (carpeta / "gt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            if a.particion != "ambas":
                items = [i for i in items if i["particion"] == a.particion]
            if a.max:
                items = items[: a.max]
            for it in items:
                if (banco, it["id"]) in hechos:
                    continue
                img = cv2.imdecode(np.fromfile(str(carpeta / (it["id"] + ".png")), np.uint8), cv2.IMREAD_COLOR)
                factor = (2.0 if max(img.shape[:2]) < 1100 else 1.0) if a.escala == "auto" else float(a.escala)
                if factor != 1.0:
                    img = cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
                ruta = tmp / "t.png"
                cv2.imencode(".png", _margen(img))[1].tofile(str(ruta))
                reg = {"motor": a.motor, "banco": banco, "id": it["id"], "particion": it["particion"]}
                t1 = time.perf_counter()
                htmls = []
                try:
                    htmls = _html_de(list(pipe.predict(str(ruta))))
                except Exception as e:
                    reg["error"] = f"{type(e).__name__}: {e}"[:200]
                reg["s"] = round(time.perf_counter() - t1, 2)
                if htmls:
                    # si hay varias, la más larga (equivale a "mayor área")
                    h = max(htmls, key=len)
                    reg.update(detectada=True, n_tablas=len(htmls), html_pred=h)
                    if teds:
                        reg.update(teds=teds(h, it["html"]), teds_struct=teds(h, it["html"], True))
                else:
                    reg.update(detectada=False, teds=0.0, teds_struct=0.0)
                reg["html_gt"] = it["html"]
                fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                fh.flush()
                print(banco, it["id"][:30], f"TEDS={reg.get('teds', -1):.3f}", f"{reg['s']}s", flush=True)
    fin.set()
    print("carga_s", carga, "ram_pico_gb", round(est["pico"] / 2**30, 2))
    resumen(a.salida, a.bancos)


def resumen(salida: Path, bancos) -> None:
    filas = [json.loads(x) for x in salida.read_text(encoding="utf-8").splitlines() if x.strip()]
    for banco in bancos:
        g = [r for r in filas if r["banco"] == banco and "teds" in r]
        if g:
            n = len(g)
            print(f"{banco:18s} n={n:3d} TEDS={sum(r['teds'] for r in g)/n:.4f} "
                  f"TEDS-struct={sum(r['teds_struct'] for r in g)/n:.4f} "
                  f"detectadas={sum(r['detectada'] for r in g)/n:.3f} "
                  f"s/tabla={sum(r['s'] for r in g)/n:.2f}")


def puntuar(salida: Path, bancos) -> None:
    from teds import teds
    filas = [json.loads(x) for x in salida.read_text(encoding="utf-8").splitlines() if x.strip()]
    for r in filas:
        if r.get("html_pred"):
            r["teds"] = teds(r["html_pred"], r["html_gt"])
            r["teds_struct"] = teds(r["html_pred"], r["html_gt"], True)
    salida.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in filas), encoding="utf-8")
    resumen(salida, bancos)


if __name__ == "__main__":
    main()

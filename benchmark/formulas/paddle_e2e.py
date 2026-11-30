r"""PP-StructureV3 de Paddle (su fórmula por defecto: PP-FormulaNet_plus-L, su layout plus-L) sobre las MISMAS páginas
de OmniDocBench que ``e2e_omnidoc.py`` (lee ``gt_<etiqueta>.json``), con el Markdown de Paddle para el evaluador oficial.

ONNX Runtime para todo el pipeline salvo la fórmula, que corre en Paddle (no existe ONNX oficial de FormulaNet; con
el motor Paddle para todo, el layout plus-L revienta en CPU: error de oneDNN/PIR y más de 8 GB). Se corre con el
Python del venv de Paddle, bajo el tope de memoria::

    python -I benchmark/con_tope.py --gb 8 -- ^
        <python del venv de Paddle> -X utf8 benchmark/formulas/paddle_e2e.py --etiqueta f1

Variables de entorno: LEGERE_OMNIDOC, LEGERE_FORM_TMP, LEGERE_FORMULA_PADDLE y PADDLE_PDX_CACHE_HOME (pesos escaneados
con Defender antes de cargarlos). Una página por proceso (``--desde N --hasta N``) para acotar la memoria. Escribe
``pred/<etiqueta>_paddle/*.md`` y ``resultados/paddle_e2e_<etiqueta>.json`` (tiempos, pico de RAM, fórmulas por
página). Solo cifras en pantalla."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
BASE = Path(os.environ["LEGERE_OMNIDOC"])
FORMULA = os.environ["LEGERE_FORMULA_PADDLE"]   # carpeta de PP-FormulaNet_plus-L; PADDLE_PDX_CACHE_HOME apunta a los pesos de PP-StructureV3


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
            self._fin.wait(0.3)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._fin.set()
        self._t.join()


def _config(hilos: int) -> str:
    """Config por defecto de PP-StructureV3 con la fórmula en Paddle (su propio motor) y su carpeta local."""
    import paddlex
    import yaml
    c = yaml.safe_load((Path(paddlex.__file__).parent / "configs" / "pipelines" / "PP-StructureV3.yaml")
                       .read_text(encoding="utf8"))
    fr = c["SubPipelines"]["FormulaRecognition"]
    fr["engine"] = "paddle"
    fr["engine_config"] = {"enable_mkldnn": False, "cpu_threads": hilos}
    fr["SubModules"]["FormulaRecognition"]["model_dir"] = FORMULA
    ruta = Path(tempfile.gettempdir()) / "pp_structurev3_formulas.yaml"
    ruta.write_text(yaml.safe_dump(c), encoding="utf8")
    return str(ruta)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiqueta", default="f1")
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--desde", type=int, default=1, help="primera página (1-based)")
    ap.add_argument("--hasta", type=int, default=0, help="última página (0 = todas)")
    ap.add_argument("--rehacer", action="store_true", help="no saltar páginas con Markdown ya escrito")
    ap.add_argument("--sin-tablas", action="store_true")
    ap.add_argument("--salida", default=str(Path(os.environ["LEGERE_FORM_TMP"]) / "resultados"))
    a = ap.parse_args()
    from paddleocr import PPStructureV3
    Path(a.salida).mkdir(parents=True, exist_ok=True)

    paginas = json.loads((BASE / f"gt_{a.etiqueta}.json").read_text(encoding="utf8"))
    if a.max:
        paginas = paginas[:a.max]
    indices = range(a.desde - 1, a.hasta or len(paginas))
    pred = Path(os.environ["LEGERE_FORM_TMP"]) / "pred" / f"{a.etiqueta}_paddle"
    pred.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    filas = []
    with PicoRam() as ram:
        pipe = PPStructureV3(paddlex_config=_config(a.hilos), engine="onnxruntime",
                             engine_config={"intra_op_num_threads": a.hilos, "enable_cpu_mem_arena": False},
                             use_doc_orientation_classify=False, use_doc_unwarping=False,
                             use_textline_orientation=False, use_formula_recognition=True,
                             use_chart_recognition=False, use_seal_recognition=False,
                             use_table_recognition=not a.sin_tablas)
        carga = time.perf_counter() - t0
        pico_carga = ram.pico
        print(f"carga {carga:.0f} s, pico {pico_carga/2**30:.2f} GB", flush=True)
        for i in (j + 1 for j in indices):
            p = paginas[i - 1]
            img = p["page_info"]["image_path"]
            if not a.rehacer and (pred / (Path(img).with_suffix(".md").name)).exists():
                continue
            t1 = time.perf_counter()
            fallo = ""
            try:
                res = list(pipe.predict(str(BASE / "images" / img)))[0]
            except Exception as exc:  # noqa: BLE001 - fallo propio de Paddle: se mide como fallo y se sigue sin fórmulas
                fallo = f"{type(exc).__name__}: {str(exc)[:200]}"
                print("FALLO de Paddle con fórmulas:", fallo, flush=True)
                res = list(pipe.predict(str(BASE / "images" / img), use_formula_recognition=False))[0]
            seg = time.perf_counter() - t1
            md = res.markdown["markdown_texts"]
            (pred / (Path(img).with_suffix(".md").name)).write_text(md, encoding="utf8")
            fl = res["formula_res_list"] if "formula_res_list" in res else []
            filas.append({"pagina": img, "fallo_formulas": fallo, "seg": round(seg, 2), "pico_gb": round(ram.pico / 2**30, 2),
                          "formulas": [{"latex": f["rec_formula"], "region": f.get("formula_region_id"),
                                        "caja": [float(v) for v in f["dt_polys"]] if "dt_polys" in f else None}
                                       for f in fl],
                          "layout": [[b["label"], float(b["score"]), *[float(v) for v in b["coordinate"]]]
                                     for b in res["layout_det_res"]["boxes"]]})
            print(f"{i}/{len(paginas)} {seg:.1f}s fórmulas {len(fl)} pico {ram.pico/2**30:.2f} GB", flush=True)
        pico = ram.pico
    out = {"carga_s": round(carga, 1), "pico_carga_gb": round(pico_carga / 2**30, 2), "pico_gb": round(pico / 2**30, 2),
           "total_s": round(time.perf_counter() - t0, 1), "filas": filas}
    Path(a.salida, f"paddle_e2e_{a.etiqueta}_{a.desde}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
    print("listo", out["pico_gb"], "GB", out["total_s"], "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Salidas Word/Excel/Markdown de PaddleOCR 3.7 (PP-StructureV3) sobre la muestra de la comparativa.

Se corre con el Python del venv de Paddle, bajo el tope de memoria::

    python -I benchmark/con_tope.py --gb 8 -- ^
        <venv-paddle>/Scripts/python.exe -X utf8 benchmark/comparativa/paddle_estructura.py

Escribe ``<id>.docx|.xlsx|.md`` (con ``_pNN`` si el documento tiene varias páginas) y ``tiempos.json``.
Solo cifras en pantalla: no imprime texto de los documentos.
"""
from __future__ import annotations

import sys
import argparse
import json
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
BASE = RAIZ / "benchmark" / "validacion" / "word-excel-2026-10-18"
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", os.path.join((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")), "paddlex_v3"))


class PicoRam:
    """Muestrea el RSS del proceso (y sus hijos) en un hilo."""

    def __init__(self):
        import psutil
        self.p = psutil.Process()
        self.pico = 0
        self._fin = threading.Event()
        self._t = threading.Thread(target=self._bucle, daemon=True)

    def _bucle(self):
        while not self._fin.is_set():
            try:
                r = self.p.memory_info().rss
                for h in self.p.children(recursive=True):
                    try:
                        r += h.memory_info().rss
                    except Exception:
                        pass
                self.pico = max(self.pico, r)
            except Exception:
                pass
            self._fin.wait(0.2)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._fin.set()
        self._t.join()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--muestra", type=Path, default=BASE / "muestra.json")
    ap.add_argument("--salida", type=Path, default=BASE / "paddle")
    ap.add_argument("--engine", default="onnxruntime")
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--ids", nargs="*", default=None)
    a = ap.parse_args()

    from paddleocr import PPStructureV3
    kw = dict(use_doc_unwarping=False, use_formula_recognition=False,
              use_chart_recognition=False, use_seal_recognition=False,
              use_table_recognition=True)
    if a.engine != "paddle":
        kw["engine"] = a.engine
        if a.engine == "onnxruntime":
            kw["engine_config"] = {"intra_op_num_threads": a.hilos, "enable_cpu_mem_arena": False}
    else:
        kw["cpu_threads"] = a.hilos
    a.salida.mkdir(parents=True, exist_ok=True)
    items = json.loads(a.muestra.read_text(encoding="utf-8"))
    if a.ids:
        items = [i for i in items if i["id"] in a.ids]

    t0 = time.perf_counter()
    with PicoRam() as ram:
        pipe = PPStructureV3(**kw)
        t_carga = time.perf_counter() - t0
        filas = []
        for it in items:
            ruta = Path(it["ruta"])
            if not ruta.exists():
                filas.append({"id": it["id"], "error": "entrada inexistente"})
                continue
            fila = {"id": it["id"], "tipo": it["tipo"]}
            t1 = time.perf_counter()
            try:
                res = list(pipe.predict(str(ruta)))
            except Exception as e:
                fila["error"] = f"{type(e).__name__}: {e}"[:200]
                filas.append(fila)
                print(it["id"], "ERROR", fila["error"][:80], flush=True)
                continue
            fila["s"] = round(time.perf_counter() - t1, 2)
            fila["paginas"] = len(res)
            fila["s_por_pagina"] = round(fila["s"] / max(1, len(res)), 2)
            fila["generados"], fila["sin_archivo"] = {}, []
            for n, r in enumerate(res, 1):
                suf = "" if len(res) == 1 else f"_p{n:02d}"
                for ext, metodo in (("docx", "save_to_word"), ("xlsx", "save_to_xlsx"),
                                    ("md", "save_to_markdown")):
                    tmp = Path(tempfile.mkdtemp(prefix="pdx_"))
                    try:
                        try:
                            getattr(r, metodo)(str(tmp))
                        except Exception as e:
                            fila["sin_archivo"].append(f"{ext}{suf}: {type(e).__name__}")
                            continue
                        arch = sorted(p for p in tmp.rglob(f"*.{ext}") if p.is_file())
                        if not arch:
                            fila["sin_archivo"].append(f"{ext}{suf}: sin archivo")
                            continue
                        for k, p in enumerate(arch):
                            # xlsx: un archivo por tabla -> _tK
                            extra = f"_t{k + 1}" if (ext == "xlsx" and len(arch) > 1) else ""
                            dest = a.salida / f"{it['id']}{suf}{extra}.{ext}"
                            shutil.copyfile(p, dest)
                            fila["generados"][dest.name] = dest.stat().st_size
                        if ext == "md":      # imágenes que acompañan al markdown
                            for im in tmp.rglob("*"):
                                if im.is_file() and im.suffix.lower() in (".png", ".jpg", ".jpeg"):
                                    d = a.salida / "imgs" / f"{it['id']}{suf}" / im.name
                                    try:
                                        d.parent.mkdir(parents=True, exist_ok=True)
                                        shutil.copyfile(im, d)
                                    except OSError:      # ruta > 260 caracteres en Windows: la imagen no importa
                                        pass
                    finally:
                        shutil.rmtree(tmp, ignore_errors=True)
            filas.append(fila)
            print(it["id"], f"{fila['paginas']}p", f"{fila['s_por_pagina']}s/pag",
                  f"archivos={len(fila['generados'])} sin={len(fila['sin_archivo'])}", flush=True)
    total_pag = sum(f.get("paginas", 0) for f in filas)
    total_s = sum(f.get("s", 0) for f in filas)
    out = {"engine": a.engine, "hilos": a.hilos, "carga_s": round(t_carga, 1),
           "ram_pico_gb": round(ram.pico / 2**30, 2), "paginas": total_pag,
           "s_por_pagina_medio": round(total_s / max(1, total_pag), 2), "documentos": filas}
    (a.salida / "tiempos.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("RESUMEN", out["engine"], "pags", total_pag, "s/pag", out["s_por_pagina_medio"],
          "RAMpico", out["ram_pico_gb"], "GB")


if __name__ == "__main__":
    main()

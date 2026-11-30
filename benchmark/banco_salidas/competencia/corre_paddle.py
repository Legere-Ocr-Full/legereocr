"""PP-StructureV3 (Paddle 3.x, ONNX Runtime) -> markdown, word, excel, html por pagina.

Correr con el python del venv de Paddle, bajo el tope::

    python -I benchmark/con_tope.py --gb 8 -- <venv-paddle>/Scripts/python.exe -X utf8 \
        benchmark/banco_salidas/competencia/corre_paddle.py [ids...]
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402

os.environ.setdefault("PADDLE_PDX_CACHE_HOME", os.path.join(
    os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta LEGERE_DESCARGAS"), "paddlex_v3"))

MOTOR = "paddle_ppstructurev3"
METODOS = (("markdown", "save_to_markdown", "md"), ("word", "save_to_word", "docx"),
           ("excel", "save_to_xlsx", "xlsx"), ("html", "save_to_html", "html"))


def main() -> None:
    import paddleocr
    from paddleocr import PPStructureV3
    ids = sys.argv[1:] or None
    with comun.PicoRam() as ram:
        t0 = time.perf_counter()
        pipe = PPStructureV3(use_doc_unwarping=False, use_formula_recognition=False,
                             use_chart_recognition=False, use_seal_recognition=False,
                             use_table_recognition=True, engine="onnxruntime",
                             engine_config={"intra_op_num_threads": 8, "enable_cpu_mem_arena": False})
        carga = round(time.perf_counter() - t0, 1)
        tmpd = tempfile.TemporaryDirectory(prefix="pdxin_")
        paginas = [(pid, png) for pid0, ruta in comun.entradas(ids) for pid, png in comun.paginas_png(pid0, ruta, Path(tmpd.name), dpi=200)]
        for pag, png in paginas:
            if comun.ya_hecha(MOTOR, pag):
                continue
            ram.reiniciar()
            t1 = time.perf_counter()
            reducida = None
            try:
                try:
                    res = list(pipe.predict(str(png)))
                except Exception as e0:
                    if "bad allocation" not in str(e0):
                        raise
                    # No cabe en el tope de 8 GB a resolucion completa: se reduce el lado largo y se anota
                    from PIL import Image
                    im = Image.open(png).convert("RGB")
                    reducida = 2000
                    im.thumbnail((reducida, reducida))
                    chico = Path(tmpd.name) / f"{pag}_red.png"
                    im.save(chico)
                    res = list(pipe.predict(str(chico)))
            except Exception as e:
                print(pag, "ERROR", f"{type(e).__name__}: {e}"[:100], flush=True)
                comun.escribir_meta(MOTOR, pag, error=f"{type(e).__name__}: {e}"[:300])
                continue
            seg = round(time.perf_counter() - t1, 2)
            for r in res[:1]:
                dest = comun.carpeta_pagina(MOTOR, pag)
                gen, fallos = {}, []
                for tipo, metodo, ext in METODOS:
                    tmp = Path(tempfile.mkdtemp(prefix="pdx_"))
                    try:
                        try:
                            getattr(r, metodo)(str(tmp))
                        except Exception as e:
                            fallos.append(f"{tipo}: {type(e).__name__}")
                            continue
                        arch = sorted(p for p in tmp.rglob(f"*.{ext}") if p.is_file())
                        if not arch:
                            fallos.append(f"{tipo}: sin archivo")
                            continue
                        shutil.copyfile(arch[0], dest / f"{tipo}.{ext}")
                        gen[tipo] = (dest / f"{tipo}.{ext}").stat().st_size
                        if tipo == "excel" and len(arch) > 1:     # un xlsx por tabla
                            for k, p in enumerate(arch[1:], 2):
                                shutil.copyfile(p, dest / f"{tipo}_t{k}.{ext}")
                        if tipo in ("markdown", "html"):          # imagenes que acompanan
                            for im in tmp.rglob("*"):
                                if im.is_file() and im.suffix.lower() in (".png", ".jpg", ".jpeg"):
                                    d = dest / "imgs" / im.name
                                    try:
                                        d.parent.mkdir(exist_ok=True)
                                        shutil.copyfile(im, d)
                                    except OSError:
                                        pass
                    finally:
                        shutil.rmtree(tmp, ignore_errors=True)
                comun.escribir_meta(MOTOR, pag, motor="PP-StructureV3", version_paddleocr=paddleocr.__version__,
                                    comando="PPStructureV3(engine=onnxruntime, hilos=8, sin unwarping/formula/grafico/sello).predict + save_to_*",
                                    segundos=seg, segundos_carga_modelos=carga,
                                    ram_pico_gb=ram.gb, generados=gen, fallos=fallos, entrada_reducida_lado_largo_px=reducida)
                print(pag, f"{seg}s", f"gen={list(gen)}", f"fallos={fallos}", flush=True)


if __name__ == "__main__":
    main()

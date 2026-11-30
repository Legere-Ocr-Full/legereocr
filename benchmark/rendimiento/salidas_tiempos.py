"""Costo de ESCRIBIR cada salida (descontando el OCR): total de la llamada - tiempo acumulado de _procesar_pagina.

Una página escaneada y una de tabla, perfil equilibrado, 1 worker (el tiempo de OCR se acumula serie).
"""
from __future__ import annotations
import os
import json, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _comun as C
C.salida_utf8()

def main():
    from legereocr import Legere
    import legereocr.api as api
    acum = {"ocr": 0.0}
    orig = api.Legere._procesar_pagina
    def w(self, *a, **k):
        t = time.perf_counter()
        try:
            return orig(self, *a, **k)
        finally:
            acum["ocr"] += time.perf_counter() - t
    api.Legere._procesar_pagina = w
    ocr = Legere(perfil="equilibrado", workers=1)
    tmp = Path(tempfile.mkdtemp(prefix="rend_sal_"))
    res = {}
    for tipo in ("escaneo_pdf", "tabla"):
        ruta = C.PAGINAS[tipo]
        ocr.analizar(ruta)                        # calentamiento
        casos = {
            "analizar(solo OCR+relaciones)": lambda: ocr.analizar(ruta),
            "analizar(tablas=True)": lambda: ocr.analizar(ruta, tablas=True),
            "pdf_buscable fiel": lambda: ocr.pdf_buscable(ruta, tmp / "f.pdf"),
            "pdf_buscable presentable": lambda: ocr.pdf_buscable(ruta, tmp / "p.pdf", modo="presentable"),
            "presentable+mrc+pdfa": lambda: ocr.pdf_buscable(ruta, tmp / "m.pdf", modo="presentable", mrc_lite=True, pdfa=True),
            "pdf_transcrito": lambda: ocr.pdf_transcrito(ruta, tmp / "t.pdf"),
        }
        try:
            import docx  # noqa: F401
            casos["word"] = lambda: ocr.word(ruta, tmp / "w.docx")
        except Exception:
            pass
        res[tipo] = {}
        for nombre, fn in casos.items():
            filas = []
            for _ in range(3):
                acum["ocr"] = 0.0
                t = time.perf_counter(); c = time.process_time()
                try:
                    fn()
                except Exception as exc:
                    filas.append({"error": f"{type(exc).__name__}: {exc}"[:100]}); break
                tot = time.perf_counter() - t
                filas.append({"total": round(tot, 3), "ocr": round(acum["ocr"], 3), "salida": round(tot - acum["ocr"], 3),
                              "cpu": round(time.process_time() - c, 3)})
            res[tipo][nombre] = filas
            print(tipo, nombre, filas[-1], flush=True)
    res["host"] = C.carga_host()
    json.dump(res, open(os.path.join(tempfile.gettempdir(), "rend", "salidas.json"), "w"), indent=1)
main()

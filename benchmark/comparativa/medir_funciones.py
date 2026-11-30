"""Mide funciones de Legere y velocidad por tipo de página con una misma vara.

Cada función incluye OCR completo: no son tiempos incrementales de exportación.
Las entradas son sintéticas o del GT local; no se envía contenido a servicios.

  .venv/Scripts/python.exe -I -X utf8 benchmark/comparativa/medir_funciones.py \
      --salida salidas/rendimiento/funciones.json --repeticiones 3
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "rendimiento"))
import _comun as C  # noqa: E402


def resumen(valores: list[float]) -> dict:
    return {"n": len(valores), "mediana_s": round(statistics.median(valores), 4),
            "media_s": round(statistics.fmean(valores), 4),
            "min_s": round(min(valores), 4), "max_s": round(max(valores), 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--repeticiones", type=int, default=3)
    ap.add_argument("--hilos", type=int, default=8)
    a = ap.parse_args()
    if a.repeticiones < 1:
        ap.error("--repeticiones debe ser positivo")
    os.environ["LEGERE_MOTOR"] = "ort"
    os.environ["LEGERE_INTRA"] = str(a.hilos)
    os.environ["LEGERE_WORKERS"] = "1"
    from legereocr import Legere
    from legereocr.salidas import markdown

    salida = a.salida.resolve()
    salida.parent.mkdir(parents=True, exist_ok=True)
    artefactos = salida.parent / "funciones_salidas"
    artefactos.mkdir(exist_ok=True)
    paginas = {"escaneo_pdf": C.PAGINAS["escaneo_pdf"], "tabla_densa": C.PAGINAS["tabla"]}
    ocr = Legere(perfil="equilibrado", workers=1)
    ocr.analizar(next(iter(paginas.values())))  # calentamiento común
    resultado = {"config": {"perfil": "equilibrado", "motor": "ort", "workers": 1,
                            "intra": a.hilos, "repeticiones": a.repeticiones},
                 "nota": "Cada función incluye OCR completo; una ronda y muestra pequeña.",
                 "funciones": {}, "tipos_pagina": {}, "host_antes": C.carga_host()}

    def medir(destino: dict, nombre: str, fn) -> None:
        filas = []
        for _ in range(a.repeticiones):
            t, c = time.perf_counter(), time.process_time()
            try:
                fn()
            except Exception as exc:  # una salida opcional no oculta las demás
                filas.append({"error": f"{type(exc).__name__}: {exc}"[:200]})
                break
            filas.append({"s": time.perf_counter() - t, "cpu_s": time.process_time() - c})
        destino[nombre] = {"resumen_s": resumen([r["s"] for r in filas if "s" in r]),
                           "resumen_cpu_s": resumen([r["cpu_s"] for r in filas if "cpu_s" in r]),
                           "filas": filas}
        salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=1), encoding="utf-8")
        print(nombre, destino[nombre]["resumen_s"], filas[-1].get("error", ""), flush=True)

    for tipo, ruta in paginas.items():
        grupo = resultado["funciones"].setdefault(tipo, {})
        pref = artefactos / tipo
        casos = {
            "ocr_plano": lambda: ocr.analizar(ruta),
            "estructura": lambda: ocr.analizar(ruta, tablas=True, regiones=True),
            "markdown": lambda: (artefactos / f"{pref.name}.md").write_text(
                markdown(ocr.analizar(ruta, tablas=True, regiones=True)), encoding="utf-8"),
            "word": lambda: ocr.word(ruta, pref.with_suffix(".docx")),
            "excel": lambda: ocr.excel(ruta, pref.with_suffix(".xlsx")),
            "pdf_buscable": lambda: ocr.pdf_buscable(ruta, pref.with_suffix(".pdf")),
        }
        for nombre, fn in casos.items():
            medir(grupo, nombre, fn)

    tipos = {
        "escaneo_limpio_denso": C.PAGINAS["limpia_densa"],
        "escaneo_degradado_medio": C.PAGINAS["media"],
        "escaneo_degradado_fuerte": C.PAGINAS["fuerte"],
        "foto_sintetica_sombra": RAIZ / "benchmark" / "salidas" / "verificacion" / "imagen" / "fotos" / "foto_sombra" / "foto_sombra_01.png",
        "pdf_nativo": C.PAGINAS["nativo"],
        "tabla_densa": C.PAGINAS["tabla"],
        "pdf_escaneado": C.PAGINAS["escaneo_pdf"],
    }
    for tipo, ruta in tipos.items():
        if not ruta.is_file():
            resultado["tipos_pagina"][tipo] = {"error": "entrada inexistente", "ruta": str(ruta)}
            continue
        medir(resultado["tipos_pagina"], tipo, lambda ruta=ruta: ocr.analizar(ruta))
    resultado["host_despues"] = C.carga_host()
    salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

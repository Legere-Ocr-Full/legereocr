"""Hijo de ``correr_uno.py``: procesa UNA entrada con UN motor y escribe sus salidas.

Motores (cada uno con su API pública y valores por defecto):

- ``legere``: ``Legere().analizar(ruta, tablas=True)`` -> markdown, hOCR, CSV/HTML por tabla y
  xlsx de tablas; con ``COMPLETO=1`` además ``Legere.excel`` (libro con hoja ``Texto``).
- ``paddle_ocr``: ``PaddleOCR(engine="onnxruntime", engine_config=...)`` por defecto (PP-OCRv6 medium + orientación
  + UVDoc) -> JSON.
- ``paddle_struct``: ``PPStructureV3(engine="onnxruntime", use_formula_recognition=False)`` ->
  markdown, HTML y xlsx de tablas y JSON (``save_to_*``). Fórmulas apagadas como en Legere.

Fases: (1) construir el motor y CALENTARLO con la misma imagen sintética mínima en los tres
casos (Legere carga perezoso; Paddle carga al construir), escribir ``listo`` con la memoria del
cgroup en ese momento; (2) procesar la entrada hostil. El padre solo cronometra el tope por
entrada desde ``listo``: el tiempo de carga no cuenta contra la entrada.

Sale con 0 y ``estado.json = {"estado": "ok", ...}``, o con 3 y ``{"estado": "error", "tipo",
"modulo", "mensaje"}`` si atrapó una excepción. Cualquier otra muerte la clasifica el padre.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path


def _imagen_calentamiento() -> str:
    from PIL import Image, ImageDraw, ImageFont

    ruta = Path(tempfile.mkdtemp()) / "calentar.png"
    img = Image.new("RGB", (900, 160), "white")
    ImageDraw.Draw(img).text((30, 50), "Prueba 202600000926", fill="black",
                             font=ImageFont.load_default(size=40))
    img.save(ruta)
    return str(ruta)


class _Legere:
    def __init__(self) -> None:
        from legereocr import Legere

        self.motor = Legere()

    def calentar(self, ruta: str) -> None:
        self.motor.analizar(ruta, tablas=True)

    def procesar(self, entrada: str, salida: Path) -> dict:
        from legereocr.salidas.excel import tablas_a_excel
        from legereocr.salidas.hocr import hocr
        from legereocr.salidas.markdown import markdown

        doc = self.motor.analizar(entrada, tablas=True)
        (salida / "salida.md").write_text(markdown(doc), encoding="utf-8")
        (salida / "salida.hocr").write_text(hocr(doc), encoding="utf-8")
        n_tablas = 0
        for pagina in doc.paginas:
            for k, tabla in enumerate(getattr(pagina, "tablas", None) or []):
                (salida / f"tabla_p{pagina.indice}_{k}.csv").write_text(tabla.csv(), encoding="utf-8")
                (salida / f"tabla_p{pagina.indice}_{k}.html").write_text(tabla.html(), encoding="utf-8")
                n_tablas += 1
        tablas_a_excel(doc, salida / "tablas.xlsx")
        if os.environ.get("COMPLETO") == "1":
            self.motor.excel(entrada, salida / "completo.xlsx")
        texto = "\n".join(linea.texto for p in doc.paginas for linea in p.lineas)
        (salida / "texto.txt").write_text(texto, encoding="utf-8")
        avisos = sorted({str(p.diagnostico.get("error"))[:120] for p in doc.paginas
                         if p.diagnostico.get("error")})
        return {"paginas": len(doc.paginas), "caracteres": len(texto), "tablas": n_tablas,
                "avisos_pagina": avisos}


def _config_ort() -> dict | None:
    """Config de ORT de la comparativa: hilos = núcleos del contenedor y arena apagada (como Legere).

    ``SEG_PADDLE_ORT=defecto`` deja los valores por defecto de ORT: con 4 CPU, PP-StructureV3 tarda
    ~240 s en cargar y no termina una imagen legítima en 120 s (sobresuscripción de hilos).
    """
    if os.environ.get("SEG_PADDLE_ORT") == "defecto":
        return None
    return {"intra_op_num_threads": len(os.sched_getaffinity(0)), "enable_cpu_mem_arena": False}


class _PaddleOcr:
    def __init__(self) -> None:
        from paddleocr import PaddleOCR

        self.motor = PaddleOCR(engine="onnxruntime", engine_config=_config_ort())

    def calentar(self, ruta: str) -> None:
        list(self.motor.predict(ruta))

    def procesar(self, entrada: str, salida: Path) -> dict:
        textos, paginas = [], 0
        for res in self.motor.predict(entrada):
            paginas += 1
            res.save_to_json(str(salida))
            textos.extend(res["rec_texts"])
        texto = "\n".join(textos)
        (salida / "texto.txt").write_text(texto, encoding="utf-8")
        return {"paginas": paginas, "caracteres": len(texto)}


class _PaddleStruct(_PaddleOcr):
    def __init__(self) -> None:
        from paddleocr import PPStructureV3

        self.motor = PPStructureV3(engine="onnxruntime", engine_config=_config_ort(),
                                   use_formula_recognition=False)

    def procesar(self, entrada: str, salida: Path) -> dict:
        paginas, n_tablas, textos = 0, 0, []
        for res in self.motor.predict(entrada):
            paginas += 1
            res.save_to_json(str(salida))
            res.save_to_markdown(str(salida))
            res.save_to_html(str(salida))
            res.save_to_xlsx(str(salida))
            n_tablas += len(res.get("table_res_list") or [])
            textos.extend((res.get("overall_ocr_res") or {}).get("rec_texts") or [])
        texto = "\n".join(textos)
        (salida / "texto.txt").write_text(texto, encoding="utf-8")
        return {"paginas": paginas, "caracteres": len(texto), "tablas": n_tablas}


MOTORES = {"legere": _Legere, "paddle_ocr": _PaddleOcr, "paddle_struct": _PaddleStruct}


def _memoria_actual() -> float | None:
    try:
        return round(int(Path("/sys/fs/cgroup/memory.current").read_text()) / 2**20, 1)
    except (OSError, ValueError):
        return None


def main() -> int:
    nombre, entrada, salida = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    t0 = time.monotonic()
    motor = MOTORES[nombre]()
    motor.calentar(_imagen_calentamiento())
    listo = {"t_carga": round(time.monotonic() - t0, 2), "mb_tras_carga": _memoria_actual()}
    (salida / "listo").write_text(json.dumps(listo), encoding="utf-8")
    t1 = time.monotonic()
    try:
        datos = motor.procesar(entrada, salida)
    except Exception as exc:  # noqa: BLE001 — se clasifica, no se oculta
        traza = traceback.extract_tb(exc.__traceback__)
        origen = traza[-1].filename if traza else ""
        estado = {"estado": "error", "tipo": type(exc).__name__,
                  "modulo": type(exc).__module__, "mensaje": str(exc)[:300],
                  "origen": "/".join(Path(origen).parts[-3:]),
                  "t_proceso": round(time.monotonic() - t1, 2), **listo}
        (salida / "estado.json").write_text(json.dumps(estado, ensure_ascii=False), encoding="utf-8")
        traceback.print_exc()
        return 3
    estado = {"estado": "ok", **datos, "t_proceso": round(time.monotonic() - t1, 2), **listo}
    (salida / "estado.json").write_text(json.dumps(estado, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

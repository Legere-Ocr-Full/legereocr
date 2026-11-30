"""Motores OCR rivales sobre una lista de trabajo -> JSONL {clave, texto, n_lineas, tiempo_ms, cpu_ms} (reanudable).

Mismo formato que ``benchmark/publico/correr_legere_trabajo.py`` y ``benchmark/fase0/correr_paddle.py``, asi que
``comparar_rivales.py`` (GT 172) y ``benchmark/publico/puntuar_xfund.py`` (XFUND) puntuan a todos igual.

  <python del venv del motor> -I benchmark/comparativa/correr_rival.py MOTOR TRABAJO.json SALIDA.jsonl [--limite N]

MOTOR (cada uno en su propio venv; ver RESULTADOS-rivales-oct22.md):
  rapidocr-defecto        RapidOCR() con su configuracion por defecto (PP-OCRv6 small det+rec, cls v2 mobile)
  rapidocr-v6-medium      PP-OCRv6 medium det+rec, resto por defecto de RapidOCR
  rapidocr-v6-medium-1600 igual, con el detector acotado a 1600 px (limit_type max), como el brazo -1600 de Paddle
  rapidocr-v5-mobile      PP-OCRv5 mobile det + rec latino (los modelos de Legere equilibrado antes de det_v6_tiny)
  rapidocr-v5-server      PP-OCRv5 server det + rec latino
  docling                 DocumentConverter por defecto + OCR forzado en pagina completa (motor que elige Docling)
  docling-mejor           igual, exportando cada celda de tabla una vez (ver adaptador)
  tesseract               tesseract -l spa+eng (--psm 3), binario en TESSERACT_CMD (admite "wsl -d Ubuntu tesseract")
  surya                   surya-ocr en CPU (deteccion + reconocimiento)

Variables de entorno (sin valores por defecto con rutas): RIVALES_MODELOS = carpeta de descarga de modelos
(RapidOCR); TESSERACT_CMD; TESSDATA_PREFIX (opcional).
"""
import argparse
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path


# ------------------------------------------------------------------ adaptadores
def _rapidocr(variante: str):
    from rapidocr import RapidOCR
    from rapidocr.utils.typings import LangRec, ModelType, OCRVersion

    params = {}
    modelos = os.environ.get("RIVALES_MODELOS")
    if modelos:
        params["Global.model_root_dir"] = modelos
    if variante in ("v6-medium", "v6-medium-1600"):
        params.update({"Det.model_type": ModelType.MEDIUM, "Rec.model_type": ModelType.MEDIUM})
        if variante.endswith("1600"):
            params.update({"Det.limit_side_len": 1600, "Det.limit_type": "max", "Global.max_side_len": 100000})
    elif variante in ("v5-mobile", "v5-server"):
        params.update({"Det.ocr_version": OCRVersion.PPOCRV5,
                       "Det.model_type": ModelType.SERVER if variante == "v5-server" else ModelType.MOBILE,
                       "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.model_type": ModelType.MOBILE,
                       "Rec.lang_type": LangRec.LATIN})
    if os.environ.get("RIVALES_HILOS"):   # celdas de recursos: hilos de computo fijados
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = int(os.environ["RIVALES_HILOS"])
        params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1
    ocr = RapidOCR(params=params or None)

    def leer(ruta: str):
        r = ocr(ruta)
        txts = [t for t in (r.txts or ()) if t]
        return "\n".join(txts), len(txts)
    return leer


def _docling(mejor: bool = False):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, ImageFormatOption

    opc = PdfPipelineOptions()
    opc.do_ocr = True
    if os.environ.get("DOCLING_ARTIFACTS_PATH"):
        opc.artifacts_path = os.environ["DOCLING_ARTIFACTS_PATH"]
    opc.ocr_options.force_full_page_ocr = True   # OCR de pagina completa (motor: el que elige Docling)
    print("docling ocr_options:", type(opc.ocr_options).__name__, getattr(opc.ocr_options, "kind", ""), flush=True)
    conv = DocumentConverter(format_options={InputFormat.IMAGE: ImageFormatOption(pipeline_options=opc)})

    def leer(ruta: str):
        doc = conv.convert(ruta).document
        if not mejor:
            texto = doc.export_to_text()   # exportacion por defecto: las tablas salen serializadas (celdas combinadas repetidas)
        else:
            # Mejor configuracion razonable: texto de los elementos en orden de lectura; de cada tabla, el texto de cada
            # celda UNA vez (las celdas combinadas no se repiten por cada casilla que cubren).
            from docling_core.types.doc import TableItem, TextItem
            partes = []
            for it, _nivel in doc.iterate_items():
                if isinstance(it, TableItem):
                    celdas = sorted(it.data.table_cells, key=lambda c: (c.start_row_offset_idx, c.start_col_offset_idx))
                    partes += [c.text for c in celdas if c.text and c.text.strip()]
                elif isinstance(it, TextItem) and it.text.strip():
                    partes.append(it.text)
            texto = chr(10).join(partes)
        return texto, len([l for l in texto.splitlines() if l.strip()])
    return leer


def _tesseract():
    cmd = shlex.split(os.environ["TESSERACT_CMD"])
    wsl = Path(cmd[0]).name.lower().startswith("wsl")

    def leer(ruta: str):
        p = ruta
        if wsl:  # C:\a\b -> /mnt/c/a/b
            p = "/mnt/" + ruta[0].lower() + ruta[2:].replace("\\", "/")
        out = subprocess.run([*cmd, p, "stdout", "-l", "spa+eng", "--psm", "3"], capture_output=True, check=True).stdout
        texto = out.decode("utf-8", "replace")
        return texto, len([l for l in texto.splitlines() if l.strip()])
    return leer


def _surya():
    from PIL import Image
    from surya.detection import DetectionPredictor
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor

    det = DetectionPredictor()
    rec = RecognitionPredictor(FoundationPredictor())

    def leer(ruta: str):
        im = Image.open(ruta).convert("RGB")
        lado = int(os.environ.get("RIVALES_LADO_MAX", "0"))   # condicion declarada: acota el lado mayor (memoria)
        if lado and max(im.size) > lado:
            f = lado / max(im.size)
            im = im.resize((round(im.size[0] * f), round(im.size[1] * f)), Image.LANCZOS)
        res = rec([im], det_predictor=det)[0]
        lineas = [l.text for l in res.text_lines if l.text.strip()]
        return "\n".join(lineas), len(lineas)
    return leer


def construir(motor: str):
    if os.environ.get("RIVALES_HILOS") and motor in ("docling", "surya"):
        import torch
        torch.set_num_threads(int(os.environ["RIVALES_HILOS"]))
    if motor.startswith("rapidocr-"):
        return _rapidocr(motor[len("rapidocr-"):])
    if motor == "docling-mejor":
        return _docling(mejor=True)
    return {"docling": _docling, "tesseract": _tesseract, "surya": _surya}[motor]()


def versiones() -> dict:
    v = {"python": platform.python_version()}
    for mod in ("rapidocr", "onnxruntime", "docling", "surya", "torch", "transformers", "numpy"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("motor")
    ap.add_argument("trabajo", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--paso", type=int, default=1, help="toma 1 de cada N elementos (muestra declarada)")
    ap.add_argument("--sin-calentar", action="store_true")
    a = ap.parse_args()
    trabajo = json.loads(a.trabajo.read_text(encoding="utf-8"))[:: a.paso]
    if a.limite:
        trabajo = trabajo[: a.limite]
    hechas = set()
    if a.salida.exists():
        for ln in a.salida.read_text(encoding="utf-8").splitlines():
            try:
                hechas.add(json.loads(ln)["clave"])
            except (json.JSONDecodeError, KeyError):
                pass
    pend = [t for t in trabajo if t["clave"] not in hechas]
    t0 = time.perf_counter()
    leer = construir(a.motor)
    carga = time.perf_counter() - t0
    print(f"{a.motor}: construido en {carga:.1f}s; {len(pend)} pendientes de {len(trabajo)}", flush=True)
    a.salida.with_suffix(".meta.json").write_text(json.dumps(
        {"motor": a.motor, "versiones": versiones(), "carga_s": round(carga, 1), "n_trabajo": len(trabajo),
         "paso": a.paso, "fecha": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1), encoding="utf-8")
    if pend and not a.sin_calentar and a.motor != "tesseract":
        try:
            leer(pend[0]["ruta"])   # calentamiento (no cuenta)
        except Exception as exc:  # noqa: BLE001
            print("calentamiento fallo:", type(exc).__name__, str(exc)[:120], flush=True)
    with a.salida.open("a", encoding="utf-8") as fh:
        for i, it in enumerate(pend):
            reg = {"clave": it["clave"], "inicio_ts": round(time.time(), 3)}
            c0, t = time.process_time(), time.perf_counter()
            try:
                reg["texto"], reg["n_lineas"] = leer(it["ruta"])
            except Exception as exc:  # noqa: BLE001
                reg["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            reg["tiempo_ms"] = round((time.perf_counter() - t) * 1000, 1)
            reg["cpu_ms"] = round((time.process_time() - c0) * 1000, 1)
            fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
            fh.flush()
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(pend)}", flush=True)
    print("fin", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

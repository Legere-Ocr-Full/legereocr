"""Carril A de la prueba de tarea: paddle-espejo sobre las 20 imágenes del corpus.

Réplica EXACTA de la config "espejo" de fase0 (la del entorno de referencia:
modelos de referencia): reutiliza ``benchmark/fase0/correr_paddle.py`` (modelos, cap 2200
LANCZOS, mkldnn off, extracción de texto idéntica). Salida incremental
reanudable en ``benchmark/tarea/paddle_espejo.jsonl`` — si paddle muere,
relanzar continúa donde iba (mismo patrón de marcador que fase0).

Uso (SIEMPRE con el python de .venv-paddle; correr ANTES generar.py --corpus):
    .venv-paddle\\Scripts\\python.exe benchmark\\tarea\\correr_paddle_tarea.py [--limite N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))

# Importa los helpers de fase0 (y fija FLAGS_use_mkldnn=0 ANTES de paddle).
import correr_paddle as fase0  # noqa: E402

TAREA = RAIZ / "benchmark" / "tarea"
CORPUS = TAREA / "corpus"
JSONL = TAREA / "paddle_espejo.jsonl"
MARCADOR = TAREA / "_en_curso_paddle.txt"
CFG = fase0.CONFIGS["espejo"]


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limite", type=int, default=0,
                        help="procesar a lo sumo N pendientes (tandas)")
    args = parser.parse_args()

    imagenes = sorted(CORPUS.glob("doc_*.png"))
    if not imagenes:
        print("No hay corpus: correr antes "
              ".venv\\Scripts\\python.exe benchmark\\tarea\\generar.py --corpus")
        return 1

    hechas: dict[str, dict] = {}
    if JSONL.exists():
        for linea in JSONL.read_text(encoding="utf-8").splitlines():
            if linea.strip():
                try:
                    d = json.loads(linea)
                    hechas[d["id"]] = d
                except json.JSONDecodeError:
                    continue
    if MARCADOR.exists():     # crash nativo en la corrida anterior: registrar y saltar
        muerta = MARCADOR.read_text(encoding="utf-8").strip()
        if muerta and muerta not in hechas:
            d = {"id": muerta, "error": "proceso paddle muerto en esta imagen "
                                        "(crash nativo presunto)", "fecha": _utcnow()}
            with JSONL.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            hechas[muerta] = d
        MARCADOR.unlink(missing_ok=True)

    pendientes = [r for r in imagenes if r.stem not in hechas]
    if args.limite:
        pendientes = pendientes[:args.limite]
    print(f"paddle espejo (tarea): {len(imagenes)} imágenes, {len(hechas)} hechas, "
          f"{len(pendientes)} en esta tanda", flush=True)
    if not pendientes:
        return 0

    t0 = time.perf_counter()
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(
        text_detection_model_name=fase0.MODELOS["det"],
        text_recognition_model_name=fase0.MODELOS["rec"],
        enable_mkldnn=False,
        use_doc_orientation_classify=CFG["use_doc_orientation_classify"],
        use_doc_unwarping=CFG["use_doc_unwarping"],
        use_textline_orientation=CFG["use_textline_orientation"],
    )
    print(f"carga modelo {time.perf_counter() - t0:.1f}s", flush=True)
    calent = fase0._imagen_calentamiento()
    try:
        ocr.predict(calent)
    finally:
        os.unlink(calent)

    with JSONL.open("a", encoding="utf-8") as fh:
        for i, ruta in enumerate(pendientes):
            MARCADOR.write_text(ruta.stem, encoding="utf-8")
            reg: dict = {"id": ruta.stem, "config": CFG["nombre"]}
            try:
                ruta_uso, es_tmp = fase0.capar_lado_largo(str(ruta), CFG["cap_lado_px"])
                t1 = time.perf_counter()
                try:
                    res = ocr.predict(ruta_uso)
                finally:
                    if es_tmp:
                        os.unlink(ruta_uso)
                texto, n_lineas = fase0.texto_de_resultado(res)
                reg.update({"texto": texto, "n_lineas": n_lineas,
                            "tiempo_ms": round((time.perf_counter() - t1) * 1000, 1)})
            except Exception as exc:  # noqa: BLE001 — el error ES dato
                reg["error"] = f"{type(exc).__name__}: {exc}"
            reg["fecha"] = _utcnow()
            fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
            fh.flush()
            MARCADOR.unlink(missing_ok=True)
            detalle = (f"ERROR {reg['error'][:80]}" if "error" in reg
                       else f"{reg['n_lineas']} líneas, {reg['tiempo_ms'] / 1000:.1f}s")
            print(f"  {i + 1}/{len(pendientes)} {ruta.stem}: {detalle}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

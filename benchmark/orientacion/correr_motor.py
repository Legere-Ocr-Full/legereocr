"""Corre UN motor (legere | paddle) sobre el manifiesto de bancos.py y escribe un JSONL reanudable.

Uso (Legere, venv del repo):   python benchmark/orientacion/correr_motor.py legere MANIFIESTO.json SALIDA.jsonl [--variante X]
Uso (Paddle, venv_paddle37_ort): python benchmark/orientacion/correr_motor.py paddle MANIFIESTO.json SALIDA.jsonl
Cada registro: clave, banco, ms, angulo (orientacion de pagina detectada), texto, n_volteadas | angulos_linea.
No imprime texto de documentos.
"""
import argparse, json, os, sys, time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent.parent
os.environ.setdefault("LEGERE_ARENA", "0")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def _legere(perfil):
    sys.path.insert(0, str(RAIZ))
    from legereocr import Legere
    from legereocr.api import _texto_pagina
    ocr = Legere(perfil=perfil, modelos_dir=RAIZ / "modelos")

    def correr(ruta):
        t = time.perf_counter()
        p = ocr.analizar(ruta).paginas[0]
        ms = (time.perf_counter() - t) * 1000
        d = p.diagnostico
        return {"ms": round(ms), "angulo": d.get("orientacion_grados"), "texto": _texto_pagina(p),
                "n_volteadas": d.get("n_volteadas"), "ms_ori": d.get("tiempos_ms", {}).get("orientacion"),
                "ms_ori_lineas": d.get("tiempos_ms", {}).get("ori_lineas")}
    return correr


def _paddle(config):
    sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
    os.environ["PP_ENGINE"] = "onnxruntime"
    os.environ.setdefault("PP_ORT_HILOS", "8")
    import correr_paddle as cp
    ocr = cp.construir_ocr(cp.CONFIGS[config])

    def correr(ruta):
        t = time.perf_counter()
        r = ocr.predict(ruta)[0]
        ms = (time.perf_counter() - t) * 1000
        dp = r.get("doc_preprocessor_res") or {}
        ang = dp.get("angle")
        return {"ms": round(ms), "angulo": int(ang) if ang is not None else None,
                "texto": "\n".join(r.get("rec_texts", [])),
                "angulos_linea": [int(x) for x in r.get("textline_orientation_angles", [])]}
    return correr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("motor", choices=["legere", "paddle"])
    ap.add_argument("manifiesto", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--perfil", default="equilibrado")
    ap.add_argument("--config", default="servidor")
    ap.add_argument("--bancos", default="")
    a = ap.parse_args()
    man = json.loads(a.manifiesto.read_text(encoding="utf-8"))
    if a.bancos:
        man = [m for m in man if m["banco"] in a.bancos]
    hechas = set()
    if a.salida.exists():
        hechas = {json.loads(l)["clave"] for l in a.salida.read_text(encoding="utf-8").splitlines() if l.strip()}
    correr = _legere(a.perfil) if a.motor == "legere" else _paddle(a.config)
    correr(man[0]["ruta"])  # calentamiento
    with a.salida.open("a", encoding="utf-8") as f:
        for m in man:
            if m["clave"] in hechas:
                continue
            try:
                r = correr(m["ruta"])
            except Exception as e:  # noqa: BLE001
                r = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
            f.write(json.dumps({"clave": m["clave"], "banco": m["banco"], **r}, ensure_ascii=False) + "\n")
            f.flush()


main()

"""Contraparte de perfil_rec.py para PaddleOCR 3.7 con engine=onnxruntime (venv_paddle37_ort).

  python benchmark/comparativa/perfil_rec_paddle.py TRABAJO.json SALIDA.json [--hilos 8] [--config mejor]

Envuelve onnxruntime.InferenceSession.run y registra, por página, cada ejecución (forma de entrada y ms).
Las entradas [B,3,48,W] son del reconocedor; las [1,3,H,W] del detector; las de 4D con 3 canales a 80x160 u
otras formas, del clasificador de línea/documento. No imprime texto de documentos.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trabajo", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--config", default="mejor")
    ap.add_argument("--limite", type=int, default=0)
    a = ap.parse_args()
    os.environ["PP_ENGINE"] = "onnxruntime"
    os.environ["PP_ORT_HILOS"] = str(a.hilos)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fase0"))
    import correr_paddle as cp
    import onnxruntime as ort

    runs: list = []
    orig = ort.InferenceSession.run

    def run(self, out, feed, *x, **k):
        v = next(iter(feed.values()))
        t = time.perf_counter()
        r = orig(self, out, feed, *x, **k)
        runs.append((tuple(v.shape), (time.perf_counter() - t) * 1000))
        return r
    ort.InferenceSession.run = run

    trabajo = json.loads(a.trabajo.read_text(encoding="utf-8"))
    if a.limite:
        trabajo = trabajo[: a.limite]
    ocr = cp.construir_ocr(cp.CONFIGS[a.config] if hasattr(cp, "CONFIGS") else cp.CONFIG[a.config])
    ocr.predict(trabajo[0]["ruta"])  # calentamiento
    paginas = []
    for it in trabajo:
        runs.clear()
        t = time.perf_counter()
        res = ocr.predict(it["ruta"])
        pared = (time.perf_counter() - t) * 1000
        r0 = res[0]
        n_lin = len(r0["rec_texts"]) if "rec_texts" in r0 else -1
        rec = [(s, round(ms, 1)) for s, ms in runs if len(s) == 4 and s[2] == 48]
        det = [(s, round(ms, 1)) for s, ms in runs if len(s) == 4 and s[0] == 1 and s[2] > 100 and s[2] != 48]
        paginas.append({"clave": it["clave"], "pared_ms": round(pared, 1), "n_lineas_salida": n_lin,
                        "n_runs_rec": len(rec), "forma_runs_rec": rec,
                        "lienzo_px_rec": sum(s[0] * s[3] for s, _ in rec),
                        "ms_rec": round(sum(ms for _, ms in rec), 1),
                        "ms_otros": round(sum(ms for s, ms in runs if not (len(s) == 4 and s[2] == 48)), 1),
                        "formas_otros": [(s, round(ms, 1)) for s, ms in runs if not (len(s) == 4 and s[2] == 48)]})
    a.salida.write_text(json.dumps(paginas, indent=1), encoding="utf-8")
    n = len(paginas)
    print("pared media ms/pag:", round(sum(p["pared_ms"] for p in paginas) / n, 1))
    print("ms rec/pag:", round(sum(p["ms_rec"] for p in paginas) / n, 1),
          "otros (det/cls):", round(sum(p["ms_otros"] for p in paginas) / n, 1))
    print("lineas/pag:", round(sum(p["n_lineas_salida"] for p in paginas) / n, 1),
          "runs rec/pag:", round(sum(p["n_runs_rec"] for p in paginas) / n, 1),
          "lienzo px/pag:", round(sum(p["lienzo_px_rec"] for p in paginas) / n))
    return 0


if __name__ == "__main__":
    sys.exit(main())

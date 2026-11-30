r"""PP-FormulaNet_plus (Paddle) sobre la MISMA muestra de UniMER-Test que ``medir_unimer.py``, con la misma métrica.

Cuatro modos: ``muestra`` y ``legere`` y ``medir`` con el Python del repo; ``predecir`` con el venv de Paddle, ``<venv-paddle-formula>``,
paddlepaddle CPU de PyPI; los pesos están en la carpeta local de datos):

  .venv\Scripts\python.exe -I -X utf8 benchmark\formulas\paddle_unimer.py muestra --zip ZIP --extraer CARPETA --salida m.json
  <venv-paddle-formula>\Scripts\python.exe -X utf8 benchmark\formulas\paddle_unimer.py predecir \
      --muestra m.json --nombre PP-FormulaNet_plus-L --pesos RUTA --salida p_L.json
  .venv\Scripts\python.exe -I -X utf8 benchmark\formulas\paddle_unimer.py medir --muestra m.json p_L.json [p_M.json ...]

``predecir`` guarda el LaTeX crudo y los segundos por fórmula; ``medir`` aplica ``metricas.normalizar`` /
``ed_normalizada`` / ``bleu4`` (iguales a las de Legere) y resume por subconjunto."""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))


def muestra(a):
    from medir_unimer import extraer_muestra
    m = extraer_muestra(Path(a.zip), Path(a.extraer), a.por_subconjunto)
    Path(a.salida).write_text(json.dumps({s: [[str(r), gt] for r, gt in f] for s, f in m.items()},
                                         ensure_ascii=False), encoding="utf-8")
    print({s: len(f) for s, f in m.items()})


def predecir(a):
    import os
    import numpy as np
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", os.path.join((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")), "paddlex_formula"))
    os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "huggingface")
    from paddlex import create_model
    m = json.loads(Path(a.muestra).read_text(encoding="utf-8"))
    # intercalado entre subconjuntos y (opcional) una de cada ``cada``: cualquier prefijo queda equilibrado
    m = {s: f[::a.cada] for s, f in m.items()}
    orden = [(s, f[i]) for i in range(max(len(f) for f in m.values())) for s, f in m.items() if i < len(f)]
    t0 = time.perf_counter()
    modelo = create_model(a.nombre, model_dir=a.pesos, device="cpu", cpu_threads=a.hilos)
    if a.onnx:        # mismo preproceso y decodificación de Paddle; solo la inferencia pasa a ONNX Runtime
        import onnxruntime as ort
        op = ort.SessionOptions()
        op.intra_op_num_threads = a.hilos
        sesion = ort.InferenceSession(a.onnx, op, providers=["CPUExecutionProvider"])
        entrada = sesion.get_inputs()[0].name
        modelo.runner = lambda x=None, **k: sesion.run(None, {entrada: np.asarray(x, dtype=np.float32)})
    carga = time.perf_counter() - t0
    out = {"modelo": a.nombre, "carga_s": round(carga, 2), "filas": []}
    primera = True
    for sub, (ruta, gt) in orden:
        if primera:                      # calentamiento fuera de la medición
            list(modelo.predict(ruta, batch_size=1))
            primera = False
        t = time.perf_counter()
        r = list(modelo.predict(ruta, batch_size=1))[0]
        dt = time.perf_counter() - t
        out["filas"].append({"sub": sub, "archivo": Path(ruta).name, "seg": round(dt, 3), "latex": r["rec_formula"]})
        if len(out["filas"]) % 8 == 0 or len(out["filas"]) == len(orden):     # escritura incremental
            Path(a.salida).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            print(len(out["filas"]), flush=True)


def legere(a):
    """Predicciones de Legere (Pix2Text-MFR 1.5, ``estirar``) sobre la misma muestra, en el formato de ``predecir``."""
    import cv2
    import numpy as np
    sys.path.insert(0, str(RAIZ))
    from legereocr.formulas.reconocedor import ReconocedorFormulas
    m = json.loads(Path(a.muestra).read_text(encoding="utf-8"))
    rec = ReconocedorFormulas(a.modelo, hilos=a.hilos)
    out = {"modelo": "Legere Pix2Text-MFR 1.5", "carga_s": 0.0, "filas": []}
    for sub, filas in m.items():
        for ruta, gt in filas:
            img = cv2.imdecode(np.fromfile(ruta, np.uint8), 1)
            t = time.perf_counter()
            latex, _ = rec.reconocer(img, "estirar")
            out["filas"].append({"sub": sub, "archivo": Path(ruta).name, "seg": round(time.perf_counter() - t, 3),
                                 "latex": latex})
    Path(a.salida).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def medir(a):
    import metricas
    m = json.loads(Path(a.muestra).read_text(encoding="utf-8"))
    gts = {(s, Path(r).name): gt for s, f in m.items() for r, gt in f}
    todos = [json.loads(Path(r).read_text(encoding="utf-8")) for r in a.predicciones]
    comunes = set.intersection(*({(f["sub"], f["archivo"]) for f in p["filas"]} for p in todos))
    print("fórmulas comunes a todos los archivos:", len(comunes))
    for p in todos:
        filas = []
        for f in p["filas"]:
            if (f["sub"], f["archivo"]) not in comunes:
                continue
            g, q = metricas.normalizar(gts[(f["sub"], f["archivo"])]), metricas.normalizar(f["latex"])
            filas.append({"sub": f["sub"], "seg": f["seg"], "ed": metricas.ed_normalizada(q, g),
                          "bleu": metricas.bleu4(q, g), "exacto": q == g, "conf": 0.0})
        print(p["modelo"], "carga_s", p["carga_s"])
        for sub in ("spe", "cpe", "sce", "hwe", None):
            sel = [x for x in filas if sub is None or x["sub"] == sub]
            r = metricas.resumir(sel)
            print(" ", sub or "global", json.dumps(r, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="modo", required=True)
    s = sp.add_parser("muestra")
    s.add_argument("--zip", required=True)
    s.add_argument("--extraer", required=True)
    s.add_argument("--salida", required=True)
    s.add_argument("--por-subconjunto", type=int, default=40)
    s.set_defaults(f=muestra)
    s = sp.add_parser("predecir")
    s.add_argument("--muestra", required=True)
    s.add_argument("--nombre", required=True)
    s.add_argument("--pesos", required=True)
    s.add_argument("--salida", required=True)
    s.add_argument("--hilos", type=int, default=4)
    s.add_argument("--onnx", default="", help="ruta del .onnx exportado: inferencia con ONNX Runtime en vez de Paddle")
    s.add_argument("--cada", type=int, default=1, help="una de cada N fórmulas de la muestra")
    s.set_defaults(f=predecir)
    s = sp.add_parser("legere")
    s.add_argument("--muestra", required=True)
    s.add_argument("--modelo", required=True)
    s.add_argument("--salida", required=True)
    s.add_argument("--hilos", type=int, default=4)
    s.set_defaults(f=legere)
    s = sp.add_parser("medir")
    s.add_argument("--muestra", required=True)
    s.add_argument("predicciones", nargs="+")
    s.set_defaults(f=medir)
    a = ap.parse_args()
    a.f(a)


main()

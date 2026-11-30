"""RAM a lo largo de N páginas (¿fuga o meseta?) y por etapa de vida del proceso.

Procesa ciclicamente los PNG sintéticos de benchmark/tarea/corpus hasta N páginas con UNA instancia de Legere
y anota el working set (RSS) y la memoria privada tras cada documento. Opcional: backend OpenVINO.
    python mem_estable.py --perfil equilibrado --paginas 100 --salida r.json [--ov rec,det_mobile]
"""
from __future__ import annotations
import argparse, json, sys, time, threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _comun as C
C.salida_utf8()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perfil", default="equilibrado"); ap.add_argument("--paginas", type=int, default=100)
    ap.add_argument("--workers", type=int, default=0); ap.add_argument("--ov", default="")
    ap.add_argument("--ov-estrategia", default="dyn"); ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    if a.ov:
        import ov_adaptador
        ov_adaptador.instalar(hilos=4, estrategia="dinamico" if a.ov_estrategia.startswith("d") else "estatico",
                              modelos=tuple(a.ov.split(",")))
    from legereocr import Legere
    archivos = sorted((C.RAIZ / "benchmark" / "tarea" / "corpus").glob("doc_*.png"))
    serie = []
    m0 = C.memoria_proceso()
    t0 = time.perf_counter()
    over = {"workers": a.workers} if a.workers else {}
    ocr = Legere(perfil=a.perfil, **over)
    hecho = 0
    pico = [0.0]; parar = threading.Event()
    def muestreo():
        while not parar.is_set():
            pico[0] = max(pico[0], C.memoria_proceso()["ws_mb"]); time.sleep(0.2)
    threading.Thread(target=muestreo, daemon=True).start()
    cpu0 = time.process_time()
    i = 0
    while hecho < a.paginas:
        ruta = archivos[i % len(archivos)]; i += 1
        doc = ocr.analizar(ruta)
        hecho += len(doc.paginas)
        m = C.memoria_proceso()
        serie.append({"paginas": hecho, "ws_mb": m["ws_mb"], "privado_mb": m["privado_mb"], "t_s": round(time.perf_counter() - t0, 1)})
        if hecho % 10 == 0:
            print(serie[-1], flush=True)
    parar.set()
    res = {"args": vars(a), "perfil": {k: getattr(ocr.perfil, k) for k in ("nombre", "workers", "arena", "intra_op")},
           "inicio": m0, "serie": serie, "pico_ws_mb": pico[0], "pared_s": round(time.perf_counter() - t0, 1),
           "cpu_s": round(time.process_time() - cpu0, 1)}
    ocr.cerrar()
    res["tras_cerrar"] = C.memoria_proceso()
    Path(a.salida).write_text(json.dumps(res), encoding="utf-8")
    print("fin", res["pico_ws_mb"], res["tras_cerrar"])
main()

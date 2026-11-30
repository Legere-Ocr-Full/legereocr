"""A/B de extremo a extremo: procesa un documento con una configuración y vuelca tiempos, memoria y TEXTO.

Una configuración por proceso (el modo de hilos de ORT es global al proceso). El driver alterna procesos
A,B,A,B... y ``comparar_ab.py`` resume medianas y verifica que el texto sea idéntico entre configuraciones.

    python ab_e2e.py --nombre ort_max --perfil maximo --doc multipagina12 --salida r.json \
        [--workers N] [--intra N] [--ov rec,det_mobile --ov-hilos 4 --ov-estrategia sta --ov-precision f32] [--paginas 0:6]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _comun as C  # noqa: E402

C.salida_utf8()


def resumen_diag(paginas):
    """Conteos de decisiones del pipeline y suma de tiempos por etapa (ms) del diagnóstico."""
    d = {"n2_intentado": 0, "n2_gano": 0, "girada": 0, "giro_verificado": 0, "reocr_intentos": 0, "tiempos_ms": {}}
    for p in paginas:
        g = p.diagnostico or {}
        d["n2_intentado"] += bool(g.get("nivel2_intentado"))
        d["n2_gano"] += bool(g.get("nivel2_gano"))
        d["girada"] += bool(g.get("orientacion_grados"))
        d["giro_verificado"] += "orientacion_verificada" in g
        d["reocr_intentos"] += int(g.get("n_reocr_intentadas", 0) or 0)
        for k, v in (g.get("tiempos_ms") or {}).items():
            d["tiempos_ms"][k] = round(d["tiempos_ms"].get(k, 0) + float(v), 1)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--perfil", default="maximo")
    ap.add_argument("--doc", default="multipagina12", help="clave de _comun.PAGINAS o ruta")
    ap.add_argument("--repeticiones", type=int, default=1, help="veces que se procesa el documento (la 1a es calentamiento)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--intra", type=int, default=0)
    ap.add_argument("--paginas", default="")
    ap.add_argument("--ov", default="")
    ap.add_argument("--ov-hilos", type=int, default=4)
    ap.add_argument("--ov-estrategia", default="sta")
    ap.add_argument("--ov-precision", default="f32")
    ap.add_argument("--ov-hint", default="LATENCY")
    ap.add_argument("--ov-streams", type=int, default=0)
    ap.add_argument("--tablas", action="store_true")
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()

    if a.ov:
        import ov_adaptador
        ov_adaptador.instalar(hilos=a.ov_hilos, estrategia="dinamico" if a.ov_estrategia.startswith("d") else "estatico",
                              hint=a.ov_hint, modelos=tuple(a.ov.split(",")), precision=a.ov_precision,
                              streams=a.ov_streams or None)
    from legereocr import Legere
    if "*" in a.doc:                      # varios archivos: glob relativo a la raíz del repo
        rutas = sorted(C.RAIZ.glob(a.doc))
    else:
        rutas = [C.PAGINAS.get(a.doc) or Path(a.doc)]
    ov_over = {}
    if a.workers:
        ov_over["workers"] = a.workers
    if a.intra:
        ov_over["intra_op"] = a.intra
    sl = None
    if a.paginas:
        i, j = a.paginas.split(":")
        sl = slice(int(i), int(j))

    # muestreo de RSS pico propio (working set) cada 100 ms en un hilo
    pico = {"ws": 0.0}
    parar = threading.Event()

    def muestrear():
        while not parar.is_set():
            pico["ws"] = max(pico["ws"], C.memoria_proceso()["ws_mb"])
            time.sleep(0.1)
    hilo = threading.Thread(target=muestrear, daemon=True)
    hilo.start()

    host0 = C.carga_host()
    t_ini_w, t_ini_c = time.perf_counter(), time.process_time()
    ocr = Legere(perfil=a.perfil, **ov_over)
    t_ctor = time.perf_counter() - t_ini_w
    res = {"nombre": a.nombre, "perfil": a.perfil, "doc": a.doc, "host_antes": host0,
           "perfil_efectivo": {k: getattr(ocr.perfil, k) for k in
                               ("nombre", "det_modelo", "workers", "intra_op", "rec_batch", "arena", "spinning")},
           "args": vars(a), "rondas": []}
    for r in range(a.repeticiones):
        w0, c0 = time.perf_counter(), time.process_time()
        paginas_tot = []
        for ruta in rutas:
            paginas_tot += ocr.analizar(ruta, paginas=sl, tablas=a.tablas).paginas
        w, c = time.perf_counter() - w0, time.process_time() - c0
        textos = ["\n".join(ln.texto for ln in p.lineas) for p in paginas_tot]
        res["rondas"].append({"pared_s": round(w, 3), "cpu_s": round(c, 3), "n_paginas": len(paginas_tot),
                              "s_por_pagina": round(w / max(1, len(paginas_tot)), 3),
                              "ws_mb": C.memoria_proceso()["ws_mb"],
                              "sha_texto": hashlib.sha256("\x00".join(textos).encode()).hexdigest()[:16],
                              "diag": resumen_diag(paginas_tot),
                              "lineas": sum(len(p.lineas) for p in paginas_tot),
                              "texto": textos})
        print(f"{a.nombre} ronda {r}: {w:.2f}s pared, {c:.2f}s cpu, {w/len(paginas_tot):.2f} s/pág, ws {C.memoria_proceso()['ws_mb']} MB", flush=True)
    parar.set()
    res["pico_ws_mb"] = max(pico["ws"], C.memoria_proceso()["pico_ws_mb"])
    res["t_ctor_s"] = round(t_ctor, 3)
    res["host_despues"] = C.carga_host()
    ocr.cerrar()
    res["ws_tras_cerrar_mb"] = C.memoria_proceso()["ws_mb"]
    Path(a.salida).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

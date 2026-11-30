"""Legere sobre una lista de trabajo (preparar_xfund.py) -> JSONL {clave, texto, tiempo_ms, cpu_ms}.

  python -I benchmark/publico/correr_legere_trabajo.py TRABAJO.json SALIDA.jsonl --perfil maximo|equilibrado
         [--motor ort|openvino|auto]  (LEGERE_MOTOR; auto = openvino si el extra esta instalado) [--modelos DIR] [--paquete DIR] [--hilos N] [--det-modelo ID]

Texto = lineas confiables (igual que correr_legere.py). Reanudable por clave. Todas las LEGERE_* del
entorno se limpian salvo las que fija esta herramienta (LEGERE_ARENA=0 siempre; --hilos -> LEGERE_INTRA y
LEGERE_WORKERS=1 para una sola corriente de procesamiento con N hilos).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trabajo", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--perfil", default="maximo")
    ap.add_argument("--motor", default="auto")
    ap.add_argument("--modelos", type=Path, default=None)
    ap.add_argument("--paquete", type=Path, default=None)
    ap.add_argument("--hilos", type=int, default=0)
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--spinning", default="", help="fija LEGERE_SPINNING (0/1); vacio = el del perfil")
    ap.add_argument("--det-modelo", default="", help="fija LEGERE_DET_MODELO (p. ej. det_v6_tiny); vacio = el del perfil")
    ap.add_argument("--lineas", action="store_true", help="guarda TODAS las lineas (texto, confianza, caja, orden, dudosa) y el diagnostico")
    ap.add_argument("--grafo", default="", help="fija LEGERE_GRAFO (0 = sin cirugia del grafo); vacio = por defecto")
    ap.add_argument("--sin-calentar", action="store_true", help="no hace la pasada de calentamiento")
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS_DIR", "LEGERE_FOTOMETRIA_RESCATE")]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    for par in filter(None, os.environ.get("COMPARATIVA_ENV", "").split(";")):  # interruptores extra "K=V;K2=V2"
        k, _, v = par.partition("=")
        os.environ[k.strip()] = v.strip()
    os.environ["LEGERE_MOTOR"] = a.motor
    if a.grafo:
        os.environ["LEGERE_GRAFO"] = a.grafo
    if a.spinning:
        os.environ["LEGERE_SPINNING"] = a.spinning
    if a.det_modelo:
        os.environ["LEGERE_DET_MODELO"] = a.det_modelo
    if a.hilos:
        os.environ["LEGERE_INTRA"] = str(a.hilos)
        os.environ["LEGERE_WORKERS"] = "1"
    if a.paquete:
        sys.path.insert(0, str(a.paquete.resolve()))
    from legereocr import Legere
    from legereocr.post import lineas_confiables
    import legereocr
    print("paquete:", Path(legereocr.__file__).parent, flush=True)
    trabajo = json.loads(a.trabajo.read_text(encoding="utf-8"))
    if a.limite:
        trabajo = trabajo[: a.limite]
    hechas = set()
    if a.salida.exists():
        for ln in a.salida.read_text(encoding="utf-8").splitlines():
            try:
                hechas.add(json.loads(ln)["clave"])
            except (json.JSONDecodeError, KeyError):
                pass
    modelos = a.modelos or os.environ.get("LEGERE_MODELOS_DIR")
    kw = {"perfil": a.perfil}
    if modelos:
        kw["modelos_dir"] = str(modelos)
    t0 = time.perf_counter()
    lg = Legere(**kw)
    print(f"construido en {time.perf_counter() - t0:.1f}s", flush=True)
    pend = [t for t in trabajo if t["clave"] not in hechas]
    if pend and not a.sin_calentar:
        lg.analizar(pend[0]["ruta"])  # calentamiento (no cuenta)
    with a.salida.open("a", encoding="utf-8") as fh:
        for i, it in enumerate(pend):
            c0 = time.process_time()
            t = time.perf_counter()
            reg = {"clave": it["clave"], "inicio_ts": round(time.time(), 3)}
            try:
                doc = lg.analizar(it["ruta"])
                pag = doc.paginas[0]
                reg["texto"] = "\n".join(l.texto for l in lineas_confiables(pag) if l.texto)
                reg["n_lineas"] = len(pag.lineas)
                if a.lineas:
                    nd = int(pag.diagnostico.get("n_dudosas", 0) or 0)
                    pd_ = len(pag.lineas) - nd
                    reg["lineas"] = [{"texto": ln.texto, "confianza": round(float(ln.confianza), 4),
                                      "caja": [round(float(v), 1) for v in ln.caja], "orden": ln.orden,
                                      "dudosa": i >= pd_} for i, ln in enumerate(pag.lineas) if ln.texto]
                    reg["diagnostico"] = {k: v for k, v in pag.diagnostico.items() if isinstance(v, (int, float, bool, str, type(None)))}
            except Exception as exc:  # noqa: BLE001
                reg["error"] = f"{type(exc).__name__}: {exc}"
            reg["fin_ts"] = round(time.time(), 3)
            reg["tiempo_ms"] = round((time.perf_counter() - t) * 1000, 1)
            reg["cpu_ms"] = round((time.process_time() - c0) * 1000, 1)
            fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
            fh.flush()
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(pend)}", flush=True)
    print("fin", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

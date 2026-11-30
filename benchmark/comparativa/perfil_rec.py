"""Perfila el reconocedor de Legere por etapa sobre una lista de trabajo (sin imprimir texto de documentos).

  python -I benchmark/comparativa/perfil_rec.py TRABAJO.json SALIDA.json --perfil equilibrado --hilos 8
         [--paquete DIR] [--motor ort|openvino] [--modelos DIR] [--limite N]

Por página: nº de llamadas a Reconocedor.reconocer y líneas por llamada, tiempo por etapa del reconocedor
(normalizar recorte, session.run, softmax, construir línea/CTC), formas de los tensores de entrada
(B, alto, ancho) con su tiempo, y los tiempos del pipeline (diagnostico.tiempos_ms).
Comparable con perfil_rec_paddle.py (mismas métricas sobre las sesiones ORT de Paddle).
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
    ap.add_argument("--perfil", default="equilibrado")
    ap.add_argument("--motor", default="ort")
    ap.add_argument("--modelos", type=Path, default=None)
    ap.add_argument("--paquete", type=Path, default=None)
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--env", action="append", default=[], help="K=V extra (p. ej. LEGERE_REC_PX_LOTE=0)")
    ap.add_argument("--spinning", default="", help="fija LEGERE_SPINNING (0/1); vacío = el del perfil")
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k != "LEGERE_MODELOS_DIR"]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    os.environ["LEGERE_MOTOR"] = a.motor
    os.environ["LEGERE_INTRA"] = str(a.hilos)
    os.environ["LEGERE_WORKERS"] = "1"
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    if a.spinning:
        os.environ["LEGERE_SPINNING"] = a.spinning
    if a.paquete:
        sys.path.insert(0, str(a.paquete.resolve()))
    from legereocr import Legere
    import legereocr.motores.reconocimiento as rm

    acc: dict[str, float] = {}

    def suma(k, dt):
        acc[k] = acc.get(k, 0.0) + dt

    formas: list = []
    llamadas: list = []

    o_norm = rm.normalizar_recorte

    def norm(rec, ancho):
        t = time.perf_counter()
        r = o_norm(rec, ancho)
        suma("normalizar", time.perf_counter() - t)
        suma("contenido_px", float(r[1]))
        return r
    rm.normalizar_recorte = norm
    o_sm = rm.softmax_si_hace_falta

    def sm(s):
        t = time.perf_counter()
        r = o_sm(s)
        suma("softmax", time.perf_counter() - t)
        return r
    rm.softmax_si_hace_falta = sm
    o_dec = rm.Reconocedor._construir_linea

    def dec(self, *x, **k):
        t = time.perf_counter()
        r = o_dec(self, *x, **k)
        suma("construir_linea", time.perf_counter() - t)
        return r
    rm.Reconocedor._construir_linea = dec
    o_rec = rm.Reconocedor.reconocer

    class Proxy:
        def __init__(self, s):
            self._s = s

        def run(self, a_, feed):
            x = next(iter(feed.values()))
            t = time.perf_counter()
            r = self._s.run(a_, feed)
            dt = time.perf_counter() - t
            suma("session_run", dt)
            formas.append((x.shape[0], x.shape[2], x.shape[3], dt * 1000))
            return r

        def __getattr__(self, n):
            return getattr(self._s, n)

    def rec(self, img, cajas, recortes=None, devolver_logits=False):
        self._asegurar_sesion()
        if not isinstance(self._sesion, Proxy):
            self._sesion = Proxy(self._sesion)
        llamadas.append(len(cajas))
        t = time.perf_counter()
        r = o_rec(self, img, cajas, recortes=recortes, devolver_logits=devolver_logits)
        suma("reconocer_total", time.perf_counter() - t)
        return r
    rm.Reconocedor.reconocer = rec

    trabajo = json.loads(a.trabajo.read_text(encoding="utf-8"))
    if a.limite:
        trabajo = trabajo[: a.limite]
    kw = {"perfil": a.perfil}
    modelos = a.modelos or os.environ.get("LEGERE_MODELOS_DIR")
    if modelos:
        kw["modelos_dir"] = str(modelos)
    lg = Legere(**kw)
    lg.analizar(trabajo[0]["ruta"])  # calentamiento
    paginas = []
    for it in trabajo:
        acc.clear()
        formas.clear()
        llamadas.clear()
        t = time.perf_counter()
        doc = lg.analizar(it["ruta"])
        pared = time.perf_counter() - t
        pag = doc.paginas[0]
        tm = (pag.diagnostico or {}).get("tiempos_ms")
        paginas.append({"clave": it["clave"], "pared_ms": round(pared * 1000, 1),
                        "n_lineas_salida": len(pag.lineas),
                        "llamadas_rec": list(llamadas), "n_runs": len(formas),
                        "forma_runs": [(b, h, w, round(ms, 1)) for b, h, w, ms in formas],
                        "lienzo_px_total": sum(b * w for b, h, w, _ in formas),
                        "etapas_ms": {k: round(v * (1.0 if k == "contenido_px" else 1000), 1) for k, v in acc.items()},
                        "tiempos_pipeline": tm})
    a.salida.write_text(json.dumps(paginas, indent=1, default=str), encoding="utf-8")
    n = len(paginas)
    tot: dict[str, float] = {}
    for p in paginas:
        for k, v in p["etapas_ms"].items():
            tot[k] = tot.get(k, 0) + v / n
    print("pared media ms/pag:", round(sum(p["pared_ms"] for p in paginas) / n, 1))
    print("etapas media ms/pag:", {k: round(v, 1) for k, v in tot.items()})
    print("lineas rec/pag (suma llamadas):", round(sum(sum(p["llamadas_rec"]) for p in paginas) / n, 1),
          "runs/pag:", round(sum(p["n_runs"] for p in paginas) / n, 1),
          "lienzo px/pag:", round(sum(p["lienzo_px_total"] for p in paginas) / n))
    return 0


if __name__ == "__main__":
    sys.exit(main())

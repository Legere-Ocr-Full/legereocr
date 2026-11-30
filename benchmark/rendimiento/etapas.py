"""Desglose del tiempo por ETAPA (pared y CPU) de una página, sin tocar ``legereocr/``.

Instrumenta con monkeypatch las funciones de cada etapa y atribuye el tiempo de forma EXCLUSIVA (una pila:
mientras corre una función anidada el tiempo cuenta para ella, no para quien la llamó). Mide con UN solo
worker y una página a la vez, así el tiempo de CPU del proceso (que incluye los hilos de ORT) se puede
atribuir a la etapa. Las llamadas a ONNX Runtime se separan por modelo (``ort:<modelo>``) del resto del
código Python de cada etapa.

Uso (venv del proyecto):
    .venv\\Scripts\\python.exe benchmark\\rendimiento\\etapas.py --perfil maximo --tipos limpia_densa,fuerte \\
        --reps 5 --salida <tmp>\\etapas_maximo.json

Cada corrida anota la carga del host antes y después. ``LEGERE_ARENA`` y el resto de ``LEGERE_*`` se heredan
del entorno.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _comun as C  # noqa: E402

C.salida_utf8()


class Cron:
    """Acumulador exclusivo con pila; contextos (prefijo ``@``) reetiquetan lo anidado."""

    def __init__(self):
        self.acum = defaultdict(lambda: [0.0, 0.0, 0])   # etiqueta -> [pared, cpu, n]
        self.pila: list[str] = []
        self.marca = (time.perf_counter(), time.process_time())
        self.activo = False

    def reiniciar(self):
        self.acum.clear()
        self.pila.clear()
        self.marca = (time.perf_counter(), time.process_time())

    def _cargar(self, etq):
        p, c = time.perf_counter(), time.process_time()
        if etq is not None and self.activo:
            a = self.acum[etq]
            a[0] += p - self.marca[0]
            a[1] += c - self.marca[1]
        self.marca = (p, c)

    def entrar(self, etq):
        self._cargar(self._tope())
        self.pila.append(etq)
        if self.activo:
            self.acum[self._tope()][2] += 1

    def salir(self):
        self._cargar(self._tope())
        self.pila.pop()

    def _tope(self):
        if not self.pila:
            return "fuera"
        etq = self.pila[-1]
        ctx = [e[1:] for e in self.pila[:-1] if e.startswith("@")]
        base = etq.lstrip("@")
        return ("/".join(ctx) + "|" + base) if ctx else base


CRON = Cron()
PARCHES: dict[str, int] = {}


def envolver(obj, nombre: str, etq: str, clave: str | None = None):
    original = getattr(obj, nombre)
    clave = clave or f"{getattr(obj, '__name__', type(obj).__name__)}.{nombre}"

    def f(*a, **k):
        PARCHES[clave] = PARCHES.get(clave, 0) + 1
        CRON.entrar(etq)
        try:
            return original(*a, **k)
        finally:
            CRON.salir()
    f.__wrapped__ = original
    setattr(obj, nombre, f)


def instalar():
    import onnxruntime as ort
    from legereocr import api, ingesta, post, pre
    from legereocr.ingesta import imagenes
    from legereocr.ingesta import pdf as ipdf
    from legereocr.motores import deteccion, orientacion, reconocimiento
    from legereocr.motores.deteccion import Detector
    from legereocr.motores.orientacion import Orientacion
    from legereocr.motores.reconocimiento import Reconocedor

    # ingesta
    envolver(ipdf, "_renderizar", "ingesta:render_pdf")
    envolver(ipdf, "_extraer_texto", "ingesta:nativo_texto")
    envolver(ipdf, "_extraer_lineas_nativas", "ingesta:nativo_lineas")
    envolver(ipdf, "_hibrida_por_imagen", "ingesta:nativo_fraccion")
    envolver(imagenes, "leer_frame_y_dpi", "ingesta:decodificar_imagen")
    envolver(imagenes, "reescalar", "ingesta:reescalar")
    # pre
    envolver(pre, "diagnosticar", "pre:diagnostico")
    envolver(pre, "corregir", "pre:corregir")
    # orientación de página y giro verificado
    envolver(Orientacion, "pagina", "ori_pagina:fn")
    envolver(orientacion, "preparar_pagina", "ori_pagina:prep")
    envolver(api, "decidir_orientacion", "@giro")
    # detección
    envolver(Detector, "detectar", "det:fn")
    envolver(deteccion, "preprocesar", "det:prep")
    envolver(deteccion, "postprocesar", "det:postproceso")
    envolver(deteccion, "ordenar_topdown", "det:orden")
    envolver(api, "partir_en_reglas", "det:partir_reglas")
    # recortes y orientación de línea
    envolver(api, "recortar_caja", "recorte:warp")
    envolver(api, "ajustar_vertical", "recorte:ajuste_vertical")
    envolver(api, "_candidatas_volteo", "ori_lineas:fn")
    envolver(orientacion, "preparar_linea", "ori_lineas:prep")
    # reconocimiento
    envolver(Reconocedor, "reconocer", "rec:fn")
    envolver(reconocimiento, "normalizar_recorte", "rec:normalizar")
    envolver(reconocimiento, "softmax_si_hace_falta", "rec:softmax")
    envolver(reconocimiento, "decodificar_ctc", "rec:ctc")
    envolver(reconocimiento, "aplicar_formas", "rec:formas")
    envolver(reconocimiento, "construir_palabras", "rec:palabras")
    envolver(Reconocedor, "_construir_linea", "rec:construir_linea")
    envolver(api, "_aplicar_volteo_verificado", "@volteo")
    envolver(api, "_reocr_dudosas", "@reocr")
    # post
    envolver(post, "filtrar", "post:filtrar")
    envolver(post, "ordenar", "post:ordenar")
    envolver(post, "fusionar", "post:fusionar")
    envolver(post, "resumen_confianza", "post:resumen")
    # nativo
    envolver(api, "_pagina_nativa", "nativo:pagina")
    # relaciones y tablas
    envolver(api.capa_relacional, "extraer", "relaciones")
    envolver(api.Legere, "_adjuntar_tablas", "@tablas")

    # ONNX Runtime: una etiqueta por modelo
    run_orig = ort.InferenceSession.run

    def run(self, *a, **k):
        nombre = str(getattr(self, "_model_path", "") or "?").lower()
        for clave in ("det_server", "det_mobile", "medium_det", "textline_ori", "doc_ori", "rec",
                      "doclayout", "slanet"):
            if clave in nombre:
                break
        else:
            clave = "otro"
        CRON.entrar(f"ort:{clave}")
        try:
            return run_orig(self, *a, **k)
        finally:
            CRON.salir()
    ort.InferenceSession.run = run

    # escalafón nivel 2 = segunda llamada a _ocr_nucleo de la misma página
    nucleo = api.Legere._ocr_nucleo
    estado = {"n": 0}

    def nucleo_w(self, *a, **k):
        estado["n"] += 1
        ctx = "@nivel2" if estado["n"] >= 2 else "@nucleo"
        CRON.entrar(ctx)
        try:
            return nucleo(self, *a, **k)
        finally:
            CRON.salir()
    api.Legere._ocr_nucleo = nucleo_w
    return estado


def medir_pagina(ocr, ruta: Path, estado, tablas: bool, rep_indices=None):
    """Procesa todas las páginas de ``ruta``; devuelve lista de dicts por página."""
    from legereocr import ingesta
    import legereocr.api as api
    salida = []
    CRON.reiniciar()
    CRON.activo = True
    t0w, t0c = time.perf_counter(), time.process_time()
    it = ingesta.iterar_paginas(ruta)
    n = 0
    while True:
        CRON.entrar("@ingesta_iter")        # el render ocurre al avanzar el iterador
        try:
            cruda = next(it)
        except StopIteration:
            CRON.salir()
            break
        CRON.salir()
        estado["n"] = 0
        r = ocr._procesar_pagina(cruda, devolver_imagen=tablas, imagen_nativas=tablas)
        pagina, img = r if tablas else (r, None)
        if tablas and img is not None:
            ocr._adjuntar_tablas(pagina, img)
        n += 1
    CRON.activo = False
    pared, cpu = time.perf_counter() - t0w, time.process_time() - t0c
    return n, pared, cpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perfil", default="maximo")
    ap.add_argument("--tipos", default="limpia_densa,media,fuerte,escaneo_pdf,tabla")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--ov", default="", help="modelos (subcadenas del nombre) que corren en OpenVINO")
    ap.add_argument("--ov-hilos", type=int, default=4)
    ap.add_argument("--ov-estrategia", default="dinamico")
    ap.add_argument("--ov-hint", default="LATENCY")
    ap.add_argument("--cprofile", default="", help="ruta .txt para volcar cProfile de una repetición")
    args = ap.parse_args()

    estado = instalar()
    import legereocr.motores.sesiones as ses
    from legereocr import Legere
    if args.ov:
        import ov_adaptador
        ov_adaptador.instalar(hilos=args.ov_hilos, estrategia=args.ov_estrategia, hint=args.ov_hint,
                              modelos=tuple(args.ov.split(",")))
        orig = ov_adaptador.SesionOV.run

        def run_ov(self, *a, **k):
            nombre = self._ruta.name.lower()
            for clave in ("det_server", "det_mobile", "medium_det", "textline_ori", "doc_ori", "rec",
                          "doclayout", "slanet"):
                if clave in nombre:
                    break
            CRON.entrar(f"ort:{clave}")
            try:
                return orig(self, *a, **k)
            finally:
                CRON.salir()
        ov_adaptador.SesionOV.run = run_ov
    host_antes = C.carga_host()
    ocr = Legere(perfil=args.perfil, workers=args.workers)
    resultado = {"ov": args.ov, "ov_cfg": [args.ov_hilos, args.ov_estrategia, args.ov_hint],
                 "perfil": args.perfil, "workers": args.workers, "host_antes": host_antes,
                 "perfil_efectivo": {k: getattr(ocr.perfil, k) for k in
                                     ("nombre", "det_modelo", "workers", "intra_op", "rec_batch", "arena",
                                      "spinning", "det_limite_lado", "tiling")},
                 "env": {k: v for k, v in os.environ.items() if k.startswith("LEGERE_")},
                 "tipos": {}}
    for tipo in args.tipos.split(","):
        ruta = C.PAGINAS.get(tipo) or Path(tipo)
        tablas = tipo == "tabla"
        print(f"== {args.perfil} / {tipo} ({ruta.name})", flush=True)
        medir_pagina(ocr, ruta, estado, tablas)       # calentamiento (carga de modelos, caché)
        reps = []
        for i in range(args.reps):
            cpu_host = C.cpu_host_pct(0.5)
            n, pared, cpu = medir_pagina(ocr, ruta, estado, tablas)
            etapas = {k: {"pared_s": round(v[0], 4), "cpu_s": round(v[1], 4), "n": v[2]}
                      for k, v in CRON.acum.items()}
            reps.append({"n_paginas": n, "pared_s": round(pared, 4), "cpu_s": round(cpu, 4),
                         "cpu_host_previo_pct": cpu_host, "etapas": etapas,
                         "mem": C.memoria_proceso()})
            print(f"  rep {i}: pared {pared:.2f}s cpu {cpu:.2f}s host_previo {cpu_host}%", flush=True)
        resultado["tipos"][tipo] = {"archivo": ruta.name, "reps": reps}
        if args.cprofile and tipo == args.tipos.split(",")[0]:
            import cProfile, pstats, io
            pr = cProfile.Profile()
            pr.enable()
            medir_pagina(ocr, ruta, estado, tablas)
            pr.disable()
            s = io.StringIO()
            pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(35)
            Path(args.cprofile).write_text(s.getvalue(), encoding="utf-8")
    resultado["host_despues"] = C.carga_host()
    resultado["parches"] = PARCHES
    resultado["mem_final"] = C.memoria_proceso()
    ocr.cerrar()
    Path(args.salida).write_text(json.dumps(resultado, indent=1, ensure_ascii=False), encoding="utf-8")
    print("ok", args.salida)


if __name__ == "__main__":
    main()

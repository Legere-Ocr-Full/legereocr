r"""Perfil de tiempo por etapa de una pagina (E0), barrido pareado de workers x intra (E1) y GIL (E1b).

  python -I -X utf8 benchmark/velocidad/perfil_etapas.py e0 TRABAJO.json SALIDA.json [--workers 1 --intra 8]
         [--modo seq|lote] [--pdf] [--limite N] [--spinning 0|1]
  python -I -X utf8 benchmark/velocidad/perfil_etapas.py celda TRABAJO.json [--workers W --intra I --modo seq|lote]
  python -I -X utf8 benchmark/velocidad/perfil_etapas.py e1 TRABAJO.json SALIDA.json --configs 1x8s,1x8,2x4 --rondas 2
  python -I -X utf8 benchmark/velocidad/perfil_etapas.py informe SALIDA_E0.json [...]

TRABAJO.json = lista de trabajo de benchmark/comparativa/preparar_muestra.py (--paso 9 --max 20).
Solo MIDE: envuelve funciones de legereocr desde aqui (monkeypatch en memoria), no toca el paquete.

Que registra el modo e0 (por pagina y por etapa): inicio y fin (perf_counter), hilo, CPU del hilo
(``time.thread_time``: lo que gasta el Python de esa etapa), CPU del PROCESO (``time.process_time``: incluye los hilos
de ONNX Runtime; solo atribuible a una etapa con UNA pagina en vuelo) y la espera por cada candado (api.py y
``_BLOQUEO_PDFIUM``). ``tiempos_ms`` del diagnostico queda aparte. ``ort_run`` envuelve ``InferenceSession.run``
y se separa por la etapa que lo llama (det, rec, ori...), asi se ve cuanto de cada etapa es ONNX y cuanto Python.

Con carga de la máquina valen las razones y la CPU, no los ms absolutos.
"""
from __future__ import annotations

import argparse
import ctypes
import functools
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
AFINIDAD_DEFECTO = "0x5555"      # 8 nucleos fisicos (un hilo logico por nucleo), como la comparativa


# ----------------------------------------------------------------------------------------------------------------
# Entorno
# ----------------------------------------------------------------------------------------------------------------
def fijar_afinidad(mascara: str) -> None:
    if not mascara or sys.platform != "win32":
        return
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), int(mascara, 16)):
        raise OSError("no se pudo fijar la afinidad")


def pares_env(txt: str) -> dict:
    return dict(p.split("=", 1) for p in txt.split(";") if p)


def limpiar_entorno(workers: int, intra: int, spinning: str = "", extra: dict | None = None) -> None:
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_MODELOS_DIR")]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    os.environ["LEGERE_MOTOR"] = "ort"
    os.environ["LEGERE_WORKERS"] = str(workers)
    os.environ["LEGERE_INTRA"] = str(intra)
    if spinning:
        os.environ["LEGERE_SPINNING"] = spinning
    for k, v in (extra or {}).items():
        os.environ[k] = v


# ----------------------------------------------------------------------------------------------------------------
# Registro de eventos
# ----------------------------------------------------------------------------------------------------------------
class Registro:
    def __init__(self) -> None:
        self.eventos: list[tuple] = []     # (nombre, ruta, tid, pagina, t0, t1, hilo0, hilo1, proc0, proc1)
        self.esperas: dict[str, list[float]] = {}
        self.local = threading.local()
        self.activo = False
        self._l = threading.Lock()

    def pila(self) -> list:
        p = getattr(self.local, "pila", None)
        if p is None:
            p = self.local.pila = []
        return p

    def pagina(self):
        return getattr(self.local, "pagina", None)

    def anotar(self, ev: tuple) -> None:
        with self._l:
            self.eventos.append(ev)

    def espera(self, nombre: str, s: float) -> None:
        with self._l:
            self.esperas.setdefault(nombre, []).append(s)


R = Registro()


def envolver(fn, nombre: str, *, fija_pagina=None):
    """Envuelve ``fn``: registra el intervalo, el hilo y las CPU. ``fija_pagina(args)`` da el id de pagina del hilo."""
    @functools.wraps(fn)
    def w(*a, **k):
        if not R.activo:
            return fn(*a, **k)
        pila = R.pila()
        if fija_pagina is not None:
            R.local.pagina = fija_pagina(a, k)
        ruta = ">".join(pila + [nombre])
        pila.append(nombre)
        t0, h0, p0 = time.perf_counter(), time.thread_time(), time.process_time()
        try:
            return fn(*a, **k)
        finally:
            t1, h1, p1 = time.perf_counter(), time.thread_time(), time.process_time()
            pila.pop()
            R.anotar((nombre, ruta, threading.get_ident(), R.pagina(), t0, t1, h0, h1, p0, p1))
            if fija_pagina is not None:
                R.local.pagina = None
    return w


class CandadoMedido:
    """Envoltorio de Lock/RLock que mide la espera por adquirirlo (solo cuenta si hubo que esperar de verdad)."""

    def __init__(self, nombre: str, real) -> None:
        self._n, self._r = nombre, real

    def acquire(self, blocking=True, timeout=-1):
        if self._r.acquire(False):
            R.espera(self._n, 0.0)
            return True
        if not blocking:
            return False
        t = time.perf_counter()
        ok = self._r.acquire(True, timeout)
        R.espera(self._n, time.perf_counter() - t)
        return ok

    def release(self):
        self._r.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self._r.release()

    def locked(self):
        return self._r.locked()

    def __getattr__(self, nombre):
        return getattr(self._r, nombre)


def instalar(lg) -> None:
    """Parchea (en memoria) las funciones de cada etapa del pipeline y los candados del objeto ``lg``."""
    import legereocr.api as api
    from legereocr import post, pre
    from legereocr.ingesta import imagenes, pdf
    from legereocr.motores import deteccion, orientacion, reconocimiento
    import onnxruntime as ort

    def pid(a, k):
        c = a[1] if len(a) > 1 else None          # (self, cruda, ...)
        return getattr(c, "indice", None)

    cls = type(lg)
    cls._procesar_pagina = envolver(cls._procesar_pagina, "pagina", fija_pagina=pid)
    cls._pagina_ocr = envolver(cls._pagina_ocr, "pagina_ocr")
    cls._pagina_en_blanco = envolver(cls._pagina_en_blanco, "blanco")
    cls._ocr_nucleo = envolver(cls._ocr_nucleo, "ocr_nucleo")
    cls._ordenar_lineas = envolver(cls._ordenar_lineas, "orden_lectura")
    cls._idioma_auto = envolver(cls._idioma_auto, "idioma_auto")
    cls.analizar = envolver(cls.analizar, "analizar")
    from legereocr.ingesta.pdf import PaginaCruda
    PaginaCruda.cargar_imagen = envolver(PaginaCruda.cargar_imagen, "cargar_imagen")
    pre.diagnosticar = envolver(pre.diagnosticar, "pre_diagnostico")
    pre.corregir = envolver(pre.corregir, "pre_corregir")
    post.filtrar = envolver(post.filtrar, "post_filtrar")
    post.fusionar = envolver(post.fusionar, "post_fusionar")
    api.decidir_orientacion = envolver(api.decidir_orientacion, "ori_pagina_verificada")
    api._candidatas_volteo = envolver(api._candidatas_volteo, "ori_lineas_clasif")
    api._aplicar_volteo_verificado = envolver(api._aplicar_volteo_verificado, "volteo_verificado")
    api._beam_lineas = envolver(api._beam_lineas, "beam")
    api._reocr_dudosas = envolver(api._reocr_dudosas, "reocr")
    api.capa_relacional.extraer = envolver(api.capa_relacional.extraer, "relaciones")
    api._anotar_documento = envolver(api._anotar_documento, "anotar_documento")
    api.partir_en_reglas = envolver(api.partir_en_reglas, "partir_reglas")
    api.partir_en_huecos = envolver(api.partir_en_huecos, "partir_huecos")
    deteccion.Detector.detectar = envolver(deteccion.Detector.detectar, "det")
    reconocimiento.Reconocedor.reconocer = envolver(reconocimiento.Reconocedor.reconocer, "rec")
    orientacion.Orientacion.pagina_confianza = envolver(orientacion.Orientacion.pagina_confianza, "ori_pagina")
    orientacion.Orientacion.lineas = envolver(orientacion.Orientacion.lineas, "ori_lineas_modelo")
    imagenes.leer_frame_y_estado = envolver(imagenes.leer_frame_y_estado, "ingesta_decodificar")
    imagenes.tiene_exif_camara = envolver(imagenes.tiene_exif_camara, "ingesta_exif")
    pdf._construir_pagina = envolver(pdf._construir_pagina, "ingesta_pdf_pagina")
    pdf._renderizar = envolver(pdf._renderizar, "ingesta_pdf_render")
    ort.InferenceSession.run = envolver(ort.InferenceSession.run, "ort_run")
    # candados
    for nombre in ("_candado_motores", "_candado_escalada", "_candado_beam", "_candado_orden", "_candado_precarga",
                   "_candado_hijo", "_candado_formulas"):
        setattr(lg, nombre, CandadoMedido(nombre, getattr(lg, nombre)))
    pdf._BLOQUEO_PDFIUM = CandadoMedido("_BLOQUEO_PDFIUM", pdf._BLOQUEO_PDFIUM)


# ----------------------------------------------------------------------------------------------------------------
# Variantes EXPERIMENTALES del pool (solo medicion; el paquete no se toca)
# ----------------------------------------------------------------------------------------------------------------
def instalar_variante(v: str) -> None:
    """v1: los marcadores de fin de archivo del flujo de ``analizar_lote`` ya no ocupan plazas de la ventana de
    ``workers`` (hoy una imagen suelta = pagina + marcador, y solo trabaja la mitad de los workers).
    v2: v1 + un hilo que decodifica/renderiza el item siguiente mientras los workers procesan (adelanto de 1)."""
    if v in ("", "v0"):
        return
    import queue
    from collections import deque
    from concurrent.futures import Future, ThreadPoolExecutor
    from legereocr import paralelo

    fin_ = object()

    def es_trabajo(x) -> bool:
        return not (isinstance(x, tuple) and len(x) == 3 and x[1] != "pagina")

    def adelanto(it, k=1):
        q: queue.Queue = queue.Queue(maxsize=k)
        parar = threading.Event()

        def productor():
            try:
                for x in it:
                    while not parar.is_set():
                        try:
                            q.put(("x", x), timeout=0.2)
                            break
                        except queue.Full:
                            pass
                    if parar.is_set():
                        return
                q.put(("fin", None))
            except BaseException as exc:      # noqa: BLE001
                q.put(("err", exc))

        threading.Thread(target=productor, daemon=True, name="legere-adelanto").start()
        try:
            while True:
                tipo, x = q.get()
                if tipo == "fin":
                    return
                if tipo == "err":
                    raise x
                yield x
        finally:
            parar.set()

    def mapear(self, items, fn):
        it = iter(items)
        if v == "v2":
            it = adelanto(it, 1)
        pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="legere-pagina")
        ventana: deque = deque()
        estado = {"vuelo": 0, "fin": False}
        esperar = True

        def llenar():
            while not estado["fin"] and estado["vuelo"] < self.workers:
                x = next(it, fin_)
                if x is fin_:
                    estado["fin"] = True
                    return
                if es_trabajo(x):
                    ventana.append((True, pool.submit(paralelo._envolver, fn, x)))
                    estado["vuelo"] += 1
                else:
                    f: Future = Future()
                    f.set_result(paralelo._envolver(fn, x))
                    ventana.append((False, f))

        try:
            llenar()
            while ventana:
                es, f = ventana.popleft()
                r = f.result()
                if es:
                    estado["vuelo"] -= 1
                yield r
                llenar()
        except GeneratorExit:
            esperar = False
            raise
        finally:
            pool.shutdown(wait=esperar, cancel_futures=True)

    paralelo.PoolPaginas.mapear = mapear


# ----------------------------------------------------------------------------------------------------------------
# Analisis de eventos
# ----------------------------------------------------------------------------------------------------------------
def _exclusivos(eventos: list[tuple]) -> list[dict]:
    """Por evento: tiempo propio (sin hijos del MISMO hilo) en reloj, CPU de hilo y CPU de proceso."""
    por_hilo: dict[int, list[tuple]] = {}
    for e in eventos:
        por_hilo.setdefault(e[2], []).append(e)
    salida = []
    for tid, evs in por_hilo.items():
        evs.sort(key=lambda e: (e[4], -e[5]))
        pila: list[dict] = []
        for e in evs:
            d = {"nombre": e[0], "ruta": e[1], "tid": tid, "pagina": e[3], "t0": e[4], "t1": e[5],
                 "w": e[5] - e[4], "h": e[7] - e[6], "p": e[9] - e[8], "hijos_w": 0.0, "hijos_h": 0.0,
                 "hijos_p": 0.0}
            while pila and pila[-1]["t1"] <= e[4] + 1e-9:
                pila.pop()
            if pila:
                pila[-1]["hijos_w"] += d["w"]
                pila[-1]["hijos_h"] += d["h"]
                pila[-1]["hijos_p"] += d["p"]
            pila.append(d)
            salida.append(d)
    return salida


def resumen_eventos(eventos: list[tuple], esperas: dict[str, list[float]], n_paginas: int, pared_s: float,
                    secuencial: bool) -> dict:
    ex = _exclusivos(eventos)
    # la raiz "analizar" del hilo principal: su tiempo propio incluye esperar al hilo del pool; se le resta lo que
    # hicieron los hilos del pool (eventos de nivel superior de otros hilos)
    raices = [d for d in ex if d["nombre"] == "analizar"]
    tope_otros = [d for d in ex if d["nombre"] == "pagina"]
    claves: dict[str, dict] = {}

    def acc(clave, w, h, p, n=1):
        c = claves.setdefault(clave, {"n": 0, "w": 0.0, "h": 0.0, "p": 0.0})
        c["n"] += n
        c["w"] += w
        c["h"] += h
        c["p"] += p

    for d in ex:
        w = d["w"] - d["hijos_w"]
        h = d["h"] - d["hijos_h"]
        p = d["p"] - d["hijos_p"]
        if d["nombre"] == "analizar":
            ajenas = [o for o in tope_otros if o["t0"] >= d["t0"] and o["t1"] <= d["t1"] and o["tid"] != d["tid"]]
            w -= sum(o["w"] for o in ajenas)
            h -= 0.0
            p -= sum(o["p"] for o in ajenas)
            acc("(sin etiquetar: analizar fuera de la pagina)", max(w, 0.0), max(h, 0.0), max(p, 0.0))
            continue
        if d["nombre"] == "ort_run":
            padre = d["ruta"].split(">")[-2] if ">" in d["ruta"] else "?"
            acc(f"{padre}>ort_run", w, h, p)
        else:
            acc(d["nombre"], w, h, p)
    # tiempo propio de cada etapa
    for nombre, c in claves.items():
        c["w_pag_ms"] = 1000 * c["w"] / max(n_paginas, 1)
        c["h_pag_ms"] = 1000 * c["h"] / max(n_paginas, 1)
        c["p_pag_ms"] = 1000 * c["p"] / max(n_paginas, 1)
        c["nucleos"] = c["p"] / c["w"] if c["w"] > 1e-9 else 0.0
        c["llamadas_pag"] = c["n"] / max(n_paginas, 1)
    sal = {"n_paginas": n_paginas, "pared_s": pared_s, "claves": claves,
           "esperas": {k: {"n": len(v), "con_espera": sum(1 for x in v if x > 1e-4),
                           "total_ms_pag": 1000 * sum(v) / max(n_paginas, 1),
                           "max_ms": 1000 * max(v) if v else 0.0} for k, v in esperas.items()}}
    # llamadas a ONNX: ancho de banda de hilos por llamada (H3)
    ort = [d for d in ex if d["nombre"] == "ort_run"]
    por_padre: dict[str, list[dict]] = {}
    for d in ort:
        padre = d["ruta"].split(">")[-2] if ">" in d["ruta"] else "?"
        por_padre.setdefault(padre, []).append(d)
    sal["ort_llamadas"] = {}
    for padre, lst in por_padre.items():
        ws = sorted(x["w"] for x in lst)
        sal["ort_llamadas"][padre] = {
            "n": len(lst), "w_mediana_ms": 1000 * statistics.median(ws), "w_p90_ms": 1000 * ws[int(0.9 * (len(ws) - 1))],
            "w_total_pag_ms": 1000 * sum(ws) / max(n_paginas, 1),
            "nucleos_medios": (sum(x["p"] for x in lst) / sum(x["w"] for x in lst)) if sum(x["w"] for x in lst) else 0.0,
            "cpu_hilo_llamador_frac": (sum(x["h"] for x in lst) / sum(x["w"] for x in lst)) if sum(x["w"] for x in lst) else 0.0}
    # perfil de concurrencia: segmentos de reloj segun cuantas llamadas a ONNX hay activas y cuantos hilos de pagina
    puntos = []
    for d in ort:
        puntos.append((d["t0"], 1, 0))
        puntos.append((d["t1"], -1, 0))
    for d in ex:
        if d["nombre"] == "pagina":
            puntos.append((d["t0"], 0, 1))
            puntos.append((d["t1"], 0, -1))
    puntos.sort()
    if puntos:
        t_ini, t_fin = puntos[0][0], puntos[-1][0]
        a_ort = a_pag = 0
        prev = t_ini
        acum: dict[tuple, float] = {}
        for t, do, dp in puntos:
            clave = (min(a_ort, 3), min(a_pag, 3))
            acum[clave] = acum.get(clave, 0.0) + (t - prev)
            a_ort += do
            a_pag += dp
            prev = t
        total = t_fin - t_ini
        sal["concurrencia"] = {f"ort{o}_pag{p}": v / total for (o, p), v in sorted(acum.items())}
        sal["ventana_s"] = total
    t_base = min((d["t0"] for d in ex), default=0.0)
    sal["linea_de_tiempo"] = sorted(
        [[d["nombre"], d["tid"] % 100000, d["pagina"], round(1000 * (d["t0"] - t_base), 1), round(1000 * (d["t1"] - t_base), 1)]
         for d in ex if d["nombre"] in ("pagina", "ingesta_decodificar", "ingesta_exif", "ingesta_pdf_pagina", "analizar")],
        key=lambda x: x[3])
    sal["secuencial"] = bool(secuencial)     # con UNA pagina en vuelo el camino critico = reloj propio de cada etapa
    return sal


# ----------------------------------------------------------------------------------------------------------------
# Ejecuciones
# ----------------------------------------------------------------------------------------------------------------
def cargar_trabajo(ruta: str, limite: int = 0) -> list[str]:
    t = json.loads(Path(ruta).read_text(encoding="utf-8"))
    rutas = [x["ruta"] for x in t]
    return rutas[:limite] if limite else rutas


def pdf_de_imagenes(rutas: list[str], destino: Path) -> Path:
    from PIL import Image
    imgs = [Image.open(r).convert("RGB") for r in rutas]
    imgs[0].save(destino, "PDF", resolution=300.0, save_all=True, append_images=imgs[1:])
    for i in imgs:
        i.close()
    return destino


def crear(args):
    from legereocr import Legere
    kw = {"perfil": args.perfil}
    m = os.environ.get("LEGERE_MODELOS_DIR") or os.environ.get("LEGERE_MODELOS")
    if m:
        kw["modelos_dir"] = m
    return Legere(**kw)


def correr(lg, rutas: list[str], modo: str, es_pdf: bool) -> int:
    """Devuelve el numero de paginas procesadas."""
    if es_pdf:
        doc = lg.analizar(rutas[0])
        return len(doc.paginas)
    if modo == "lote":
        res = lg.analizar_lote(rutas)
        return sum(len(r.documento.paginas) for r in res if r.documento is not None)
    n = 0
    for r in rutas:
        n += len(lg.analizar(r).paginas)
    return n


def cmd_e0(a) -> int:
    fijar_afinidad(a.afinidad)
    limpiar_entorno(a.workers, a.intra, a.spinning, pares_env(a.env))
    sys.path.insert(0, str(RAIZ))
    import legereocr
    print("paquete en el worktree:", Path(legereocr.__file__).resolve().is_relative_to(RAIZ), flush=True)
    rutas = cargar_trabajo(a.trabajo, a.limite)
    tmp = None
    if a.pdf:
        tmp = tempfile.TemporaryDirectory()
        rutas = [str(pdf_de_imagenes(rutas, Path(tmp.name) / "muestra.pdf"))]
    instalar_variante(a.variante)
    lg = crear(a)
    print("workers", lg.perfil.workers, "intra", lg.perfil.intra_op, "spinning", getattr(lg.perfil, "spinning", "?"), flush=True)
    instalar(lg)
    # calentamiento (no cuenta): primera pagina por el mismo camino
    R.activo = False
    lg.analizar(cargar_trabajo(a.trabajo, 1)[0])
    R.eventos.clear()
    R.esperas.clear()
    R.activo = True
    c0, t0 = time.process_time(), time.perf_counter()
    n = correr(lg, rutas, a.modo, a.pdf)
    pared, cpu = time.perf_counter() - t0, time.process_time() - c0
    R.activo = False
    lg.cerrar()
    res = resumen_eventos(R.eventos, R.esperas, n, pared, secuencial=(a.modo == "seq" and not a.pdf and a.workers == 1))
    res.update({"config": {"workers": lg.perfil.workers, "intra": lg.perfil.intra_op, "modo": a.modo, "pdf": a.pdf,
                           "spinning": a.spinning or "perfil", "perfil": a.perfil, "variante": a.variante or "v0"},
                "reloj_s_pag": pared / n, "cpu_s_pag": cpu / n, "nucleos": cpu / pared})
    Path(a.salida).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("reloj_s_pag", "cpu_s_pag", "nucleos")}))
    return 0


def cmd_celda(a) -> int:
    """Una celda de E1 SIN instrumentar: reloj y CPU por pagina (la primera imagen calienta y no cuenta)."""
    fijar_afinidad(a.afinidad)
    limpiar_entorno(a.workers, a.intra, a.spinning, pares_env(a.env))
    sys.path.insert(0, str(RAIZ))
    rutas = cargar_trabajo(a.trabajo, a.limite)
    instalar_variante(a.variante)
    lg = crear(a)
    tmp = None
    if a.pdf:
        tmp = tempfile.TemporaryDirectory()
        rutas_med = [str(pdf_de_imagenes(rutas, Path(tmp.name) / "muestra.pdf"))]
    else:
        rutas_med = rutas
    lg.analizar(rutas[0])
    c0, t0 = time.process_time(), time.perf_counter()
    n = correr(lg, rutas_med, a.modo, a.pdf)
    pared, cpu = time.perf_counter() - t0, time.process_time() - c0
    lg.cerrar()
    print("CELDA " + json.dumps({"workers": a.workers, "intra": a.intra, "modo": a.modo, "n": n,
                                  "reloj_s_pag": pared / n, "cpu_s_pag": cpu / n}))
    return 0


def cfg_a_args(c: str) -> dict:
    c, _, env = c.partition("@")          # '4x2a@LEGERE_BATCH=16' = esa config con variables extra (separadas por '+')
    """'2x4' -> lote 2 workers x 4 hilos; '1x8s' -> secuencial (bucle de analizar, como la comparativa);
    sufijo 'p' = PDF de la muestra; sufijo 'S' = LEGERE_SPINNING=1; 'a'/'b' = variantes v1/v2 del pool."""
    modo = "lote"
    pdf = False
    spin = ""
    var = ""
    while c and c[-1] in "spSab":
        if c[-1] in "ab":
            var = {"a": "v1", "b": "v2"}[c[-1]]
        elif c[-1] == "s":
            modo = "seq"
        elif c[-1] == "p":
            pdf = True
        else:
            spin = "1"
        c = c[:-1]
    w, i = c.split("x")
    return {"workers": int(w), "intra": int(i), "modo": modo, "pdf": pdf, "spinning": spin, "variante": var, "env": env.replace("+", ";")}


def cmd_e1(a) -> int:
    configs = a.configs.split(",")
    base = configs[0]
    # ABBA: ronda par en orden, ronda impar en orden inverso
    celdas = []
    for r in range(a.rondas):
        orden = configs if r % 2 == 0 else list(reversed(configs))
        for c in orden:
            celdas.append((r, c))
    salida = []
    for r, c in celdas:
        k = cfg_a_args(c)
        cmd = [sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve()), "celda", a.trabajo,
               "--workers", str(k["workers"]), "--intra", str(k["intra"]), "--modo", k["modo"],
               "--afinidad", a.afinidad, "--perfil", a.perfil]
        if k["pdf"]:
            cmd.append("--pdf")
        if k["spinning"]:
            cmd += ["--spinning", k["spinning"]]
        if k["variante"]:
            cmd += ["--variante", k["variante"]]
        if k["env"]:
            cmd += ["--env", k["env"]]
        if a.limite:
            cmd += ["--limite", str(a.limite)]
        out = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ))
        linea = next((l for l in out.stdout.splitlines() if l.startswith("CELDA ")), None)
        if linea is None:
            print("FALLO", c, out.stderr[-400:], flush=True)
            continue
        reg = json.loads(linea[6:])
        reg.update({"ronda": r, "config": c})
        salida.append(reg)
        print(f"ronda {r} {c}: {reg['reloj_s_pag']:.3f} s/pag {reg['cpu_s_pag']:.3f} cpu-s/pag", flush=True)
        Path(a.salida).write_text(json.dumps(salida, indent=1), encoding="utf-8")
    # razones pareadas contra la base, por ronda
    print("\nconfig  reloj_s/pag  cpu_s/pag  razon_reloj  razon_cpu (mediana de rondas, vs " + base + ")")
    for c in configs:
        rel, cp, rr, rc = [], [], [], []
        for r in range(a.rondas):
            x = next((s for s in salida if s["config"] == c and s["ronda"] == r), None)
            b = next((s for s in salida if s["config"] == base and s["ronda"] == r), None)
            if x and b:
                rel.append(x["reloj_s_pag"]); cp.append(x["cpu_s_pag"])
                rr.append(x["reloj_s_pag"] / b["reloj_s_pag"]); rc.append(x["cpu_s_pag"] / b["cpu_s_pag"])
        if rel:
            print(f"{c:8s} {statistics.median(rel):.3f}  {statistics.median(cp):.3f}  "
                  f"{statistics.median(rr):.3f}  {statistics.median(rc):.3f}")
    return 0


GRUPOS = {
    "ingesta (decodificar, exif, render)": ["ingesta_decodificar", "ingesta_exif", "ingesta_pdf_pagina", "ingesta_pdf_render", "cargar_imagen"],
    "preprocesado (diagnostico + correccion)": ["pre_diagnostico", "pre_corregir"],
    "orientacion (pagina + lineas)": ["ori_pagina_verificada", "ori_pagina", "ori_lineas_modelo", "ori_lineas_clasif", "volteo_verificado"],
    "deteccion (det + partir en reglas)": ["det", "partir_reglas"],
    "reconocimiento (rec)": ["rec"],
    "orden de lectura + post + relaciones": ["orden_lectura", "post_filtrar", "post_fusionar", "reocr", "relaciones",
                                              "anotar_documento", "idioma_auto", "beam"],
    "pegamento (ocr_nucleo, pagina_ocr, sin etiquetar)": ["ocr_nucleo", "pagina_ocr", "pagina", "blanco",
                                                          "(sin etiquetar: analizar fuera de la pagina)"],
}


def tabla_grupos(d: dict) -> list[str]:
    """Reloj por grupo de etapas, separado en Python (hilo de la pagina) y ONNX (dentro de ``InferenceSession.run``)."""
    tot = d["reloj_s_pag"] * 1000
    filas: dict[str, dict] = {}
    for k, c in d["claves"].items():
        base = k.split(">")[0]
        g = next((n for n, ls in GRUPOS.items() if base in ls), "otros: " + base)
        f = filas.setdefault(g, {"py": 0.0, "ort": 0.0, "h": 0.0, "p": 0.0})
        f["ort" if k.endswith("ort_run") else "py"] += c["w_pag_ms"]
        f["h"] += c["h_pag_ms"] if not k.endswith("ort_run") else 0.0
        f["p"] += c["p_pag_ms"]
    sal = ["| grupo | Python ms | ONNX ms | reloj ms | % | CPU proceso ms | nucleos |", "|---|---:|---:|---:|---:|---:|---:|"]
    for g, f in sorted(filas.items(), key=lambda kv: -(kv[1]["py"] + kv[1]["ort"])):
        t = f["py"] + f["ort"]
        sal.append(f"| {g} | {f['py']:.0f} | {f['ort']:.0f} | {t:.0f} | {100 * t / tot:.1f} | {f['p']:.0f} | "
                   f"{(f['p'] / t if t else 0):.2f} |")
    py = sum(f["py"] for f in filas.values())
    ort = sum(f["ort"] for f in filas.values())
    hpy = sum(f["h"] for f in filas.values())
    sal.append(f"\nPython {py:.0f} ms ({100 * py / tot:.0f} %), ONNX {ort:.0f} ms ({100 * ort / tot:.0f} %); "
               f"CPU de hilo del Python puro {hpy:.0f} ms/pag.")
    return sal


def cmd_informe(a) -> int:
    for f in a.archivos:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        cfg = d["config"]
        print(f"\n## {Path(f).name}: {cfg}  reloj {d['reloj_s_pag']:.3f} s/pag, CPU {d['cpu_s_pag']:.3f} s/pag, "
              f"{d['nucleos']:.2f} nucleos")
        seq = d.get("secuencial")
        print("| etapa | reloj ms/pag | CPU proc ms/pag | CPU hilo ms/pag | nucleos | llam/pag | % camino critico |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for k, c in sorted(d["claves"].items(), key=lambda kv: -kv[1]["w_pag_ms"]):
            pc = f"{100 * c['w'] / d['pared_s']:.1f}" if seq else "-"
            print(f"| {k} | {c['w_pag_ms']:.1f} | {c['p_pag_ms']:.1f} | {c['h_pag_ms']:.1f} | {c['nucleos']:.2f} | "
                  f"{c['llamadas_pag']:.1f} | {pc} |")
        print("\n" + "\n".join(tabla_grupos(d)) + "\n")
        if d.get("esperas"):
            print("\ncandados:", json.dumps({k: (v["con_espera"], round(v["total_ms_pag"], 2)) for k, v in d["esperas"].items()}))
        if d.get("concurrencia"):
            print("concurrencia:", json.dumps({k: round(v, 3) for k, v in d["concurrencia"].items()}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def comunes(p):
        p.add_argument("--workers", type=int, default=1)
        p.add_argument("--intra", type=int, default=8)
        p.add_argument("--modo", choices=["seq", "lote"], default="seq")
        p.add_argument("--pdf", action="store_true")
        p.add_argument("--limite", type=int, default=0)
        p.add_argument("--spinning", default="")
        p.add_argument("--variante", default="")
        p.add_argument("--env", default="", help="K=V;K2=V2 extra (LEGERE_*)")
        p.add_argument("--afinidad", default=AFINIDAD_DEFECTO)
        p.add_argument("--perfil", default="equilibrado")

    p = sub.add_parser("e0")
    p.add_argument("trabajo")
    p.add_argument("salida")
    comunes(p)
    p = sub.add_parser("celda")
    p.add_argument("trabajo")
    comunes(p)
    p = sub.add_parser("e1")
    p.add_argument("trabajo")
    p.add_argument("salida")
    p.add_argument("--configs", required=True)
    p.add_argument("--rondas", type=int, default=2)
    p.add_argument("--limite", type=int, default=0)
    p.add_argument("--afinidad", default=AFINIDAD_DEFECTO)
    p.add_argument("--perfil", default="equilibrado")
    p = sub.add_parser("informe")
    p.add_argument("archivos", nargs="+")
    a = ap.parse_args()
    return {"e0": cmd_e0, "celda": cmd_celda, "e1": cmd_e1, "informe": cmd_informe}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

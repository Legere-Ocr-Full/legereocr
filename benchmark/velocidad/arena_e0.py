"""E0 del arena de ORT: variantes por modelo (det/rec), tiempo por rol, RSS pico y estable.

Trabajador (un proceso por variante y repeticion; el RSS exige proceso aislado):

    python benchmark/velocidad/arena_e0.py trabajo VARIANTE SALIDA.json [--perfil maximo] [--paginas lista.txt]

VARIANTE = claves ``k=v`` separadas por coma: ``det=0|1`` y ``rec=0|1`` (arena por modelo),
``strat=same`` (arena_extend_strategy=kSameAsRequested), ``shrink=det|rec|todo`` (RunOptions
``memory.enable_memory_arena_shrinkage`` tras cada run), ``shared=1`` (un solo arena de entorno),
``real=h1|h2`` (CODIGO REAL del paquete: h2 = LEGERE_ARENA_DET=shrink; ignora det=/rec=/strat=/shrink=).
Conductor (intercala variantes y repeticiones, agrega con IC95 pareado por pagina):

    python benchmark/velocidad/arena_e0.py conducir CARPETA_SALIDA V1 V2 ... [--reps 3] [--n-gt 30] [--n-omni 10]

Requiere LEGERE_MODELOS, LEGERE_CORPUS_GT (carpeta con imagenes ``gt_*``) y LEGERE_OMNI (carpeta de imagenes).
Con carga en el servidor solo valen las razones. Corridas pesadas: bajo ``benchmark/con_tope.py --gb 8``.
"""
from __future__ import annotations

import ctypes
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def memoria_mb() -> tuple[float, float, int]:
    """(working set, pico, fallos de pagina) del proceso."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ps = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    c = _PMC()
    c.cb = ctypes.sizeof(c)
    ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.WorkingSetSize / 2**20, c.PeakWorkingSetSize / 2**20, int(c.PageFaultCount)


def parsear(variante: str) -> dict:
    d = {"det": "0", "rec": "0", "strat": "", "shrink": "", "shared": "0", "real": ""}
    for par in filter(None, variante.split(",")):
        k, v = par.split("=")
        d[k] = v
    return d


def trabajo(variante: str, salida: Path, perfil: str, lista: list[str]) -> None:
    v = parsear(variante)
    os.environ["LEGERE_MOTOR"] = "ort"
    if v["real"]:   # codigo real del paquete: real=h1 (arena_rec por defecto) | real=h2 (+ LEGERE_ARENA_DET=shrink)
        os.environ.pop("LEGERE_ARENA_DET", None)
        os.environ.pop("LEGERE_ARENA", None)
        os.environ["LEGERE_ARENA_REC"] = "1"
        if v["real"] == "h2":
            os.environ["LEGERE_ARENA_DET"] = "shrink"
    import dataclasses

    import onnxruntime as ort

    from legereocr import Legere
    from legereocr.motores import deteccion, reconocimiento, sesiones

    tiempos = {"det": 0.0, "rec": 0.0}
    llamadas = {"det": 0, "rec": 0}
    candado = threading.Lock()
    rol_actual = threading.local()
    original_abrir = sesiones.abrir_sesion_bytes
    original_crear = sesiones.crear_sesion

    if v["shared"] == "1":
        info = ort.OrtMemoryInfo("Cpu", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)
        ort.create_and_register_allocator(info, ort.OrtArenaCfg(0, -1, -1, -1))

    def abrir(datos, opciones=None, proveedores=("CPUExecutionProvider",)):
        if v["shared"] == "1":
            opciones.add_session_config_entry("session.use_env_allocators", "1")
            opciones.enable_cpu_mem_arena = True
        if v["strat"] == "same" and opciones is not None and opciones.enable_cpu_mem_arena:
            proveedores = [("CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})]
        return original_abrir(datos, opciones, proveedores)

    class Proxy:
        def __init__(self, sesion, rol):
            self._s, self._rol = sesion, rol
            self._ro = None
            if v["shrink"] in (rol, "todo"):
                self._ro = ort.RunOptions()
                self._ro.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")

        def run(self, salidas, entradas, *extra):
            t = time.perf_counter()
            r = (self._s.run(salidas, entradas, self._ro) if self._ro
                 else self._s.run(salidas, entradas, *extra))
            dt = time.perf_counter() - t
            with candado:
                tiempos[self._rol] += dt
                llamadas[self._rol] += 1
            return r

        def __getattr__(self, n):
            return getattr(self._s, n)

    def crear(ruta, perfil_=None, **kw):
        nombre = Path(ruta).stem.lower()
        rol = "det" if "det" in nombre else ("rec" if "rec" in nombre else "otro")
        if rol == "otro":
            return original_crear(ruta, perfil_, **kw)
        if v["real"]:
            return Proxy(original_crear(ruta, perfil_, **kw), rol)
        p = dataclasses.replace(perfil_, arena=(v[rol] == "1"), arena_rec=False)
        return Proxy(original_crear(ruta, p, **kw), rol)

    sesiones.abrir_sesion_bytes = abrir
    deteccion.crear_sesion = crear
    reconocimiento.crear_sesion = crear

    ocr = Legere(perfil=perfil)
    # calentamiento: carga de sesiones (no cuenta en tiempos por rol)
    ocr.analizar_lote(lista[:1])
    tiempos.update(det=0.0, rec=0.0)
    llamadas.update(det=0, rec=0)
    ws0, _, pf0 = memoria_mb()
    paginas, ws_serie = {}, []
    t0 = time.perf_counter()
    c0 = os.times()
    lote = max(1, ocr.perfil.workers)
    for i in range(0, len(lista), lote):
        trozo = lista[i:i + lote]
        for ruta, r in zip(trozo, ocr.analizar_lote(trozo)):
            doc = r.documento
            paginas[Path(ruta).name] = {
                "ms": sum(p.tiempo_ms or 0.0 for p in doc.paginas),
                "texto": "\n".join(l.texto for p in doc.paginas for l in p.lineas)}
        ws_serie.append(round(memoria_mb()[0]))
    pared = time.perf_counter() - t0
    c1 = os.times()
    ws, pico, pf = memoria_mb()
    ocr.cerrar()
    ws_cierre = memoria_mb()[0]
    salida.write_text(json.dumps({
        "variante": variante, "perfil": perfil, "pared_s": pared, "tiempo_det_s": tiempos["det"],
        "tiempo_rec_s": tiempos["rec"], "llamadas": llamadas, "ws_ini_mb": ws0, "ws_fin_mb": ws,
        "pico_mb": pico, "ws_tras_cerrar_mb": ws_cierre, "fallos_pagina": pf - pf0,
        "cpu_usuario_s": c1.user - c0.user, "cpu_sistema_s": c1.system - c0.system,
        "ws_serie": ws_serie, "paginas": paginas}, ensure_ascii=False), encoding="utf-8")


def elegir_paginas(n_gt: int, n_omni: int) -> list[str]:
    gt = sorted(Path(os.environ["LEGERE_CORPUS_GT"]).glob("gt_*__*.png"))
    omni = sorted(Path(os.environ["LEGERE_OMNI"]).glob("*.png"))
    paso_g, paso_o = max(1, len(gt) // n_gt), max(1, len(omni) // max(1, n_omni))
    return [str(p) for p in gt[::paso_g][:n_gt]] + [str(p) for p in omni[::paso_o][:n_omni]]


def ic95(a: list[float], b: list[float], n: int = 4000) -> tuple[float, float, float]:
    """Razon suma(b)/suma(a) con IC95 por bootstrap pareado sobre paginas."""
    import random
    rng = random.Random(7)
    idx = range(len(a))
    est = sum(b) / sum(a)
    rs = []
    for _ in range(n):
        m = [rng.choice(idx) for _ in idx]
        rs.append(sum(b[i] for i in m) / sum(a[i] for i in m))
    rs.sort()
    return est, rs[int(0.025 * n)], rs[int(0.975 * n)]


def conducir(carpeta: Path, variantes: list[str], reps: int, n_gt: int, n_omni: int, perfil: str) -> None:
    carpeta.mkdir(parents=True, exist_ok=True)
    lista = elegir_paginas(n_gt, n_omni)
    (carpeta / "paginas.txt").write_text("\n".join(lista), encoding="utf-8")
    for r in range(reps):
        orden = variantes[r % len(variantes):] + variantes[:r % len(variantes)]
        if r % 2:
            orden = orden[::-1]
        for k, v in enumerate(orden):
            sal = carpeta / f"r{r}_{k}_{v.replace(',', '_').replace('=', '')}.json"
            if sal.exists():
                continue
            subprocess.run([sys.executable, __file__, "trabajo", v, str(sal), "--perfil", perfil,
                            "--paginas", str(carpeta / "paginas.txt")], check=True)
            print("hecho", sal.name, flush=True)


def agregar(carpeta: Path, base: str) -> None:
    runs: dict[str, list[dict]] = {}
    for f in sorted(carpeta.glob("r*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        runs.setdefault(d["variante"], []).append(d)
    nombres = list(runs)
    if base not in runs:
        base = nombres[0]

    def por_pagina(v):   # mediana entre repeticiones por pagina
        pg = {}
        for d in runs[v]:
            for k, x in d["paginas"].items():
                pg.setdefault(k, []).append(x["ms"])
        return {k: statistics.median(x) for k, x in pg.items()}

    pb = por_pagina(base)
    claves = sorted(pb)
    cpu = lambda v, c: statistics.median(d.get(c, float("nan")) for d in runs[v])  # noqa: E731
    print(f"| variante | ms/pag (razon vs {base}) | IC95 | pared (razon) | det s | rec s | CPU usuario s | CPU sistema s | pico MB | WS fin MB | texto igual |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    textos_base = runs[base][0]["paginas"]
    for v in nombres:
        pv = por_pagina(v)
        est, lo, hi = ic95([pb[k] for k in claves], [pv[k] for k in claves])
        pared = statistics.median(d["pared_s"] for d in runs[v]) / statistics.median(d["pared_s"] for d in runs[base])
        dif = sum(1 for k in textos_base if runs[v][0]["paginas"][k]["texto"] != textos_base[k]["texto"])
        med = lambda c: statistics.median(d[c] for d in runs[v])  # noqa: E731
        print(f"| {v} | {est:.3f} | [{lo:.3f}, {hi:.3f}] | {pared:.3f} | {med('tiempo_det_s'):.1f} | "
              f"{med('tiempo_rec_s'):.1f} | {cpu(v, 'cpu_usuario_s'):.1f} | {cpu(v, 'cpu_sistema_s'):.1f} | {med('pico_mb'):.0f} | {med('ws_fin_mb'):.0f} | "
              f"{'si' if dif == 0 else f'NO ({dif} pag)'} |")


if __name__ == "__main__":
    a = sys.argv[1:]
    perfil = a[a.index("--perfil") + 1] if "--perfil" in a else "maximo"
    if a[0] == "trabajo":
        lista = Path(a[a.index("--paginas") + 1]).read_text(encoding="utf-8").split("\n")
        trabajo(a[1], Path(a[2]), perfil, lista)
    elif a[0] == "conducir":
        reps = int(a[a.index("--reps") + 1]) if "--reps" in a else 3
        n_gt = int(a[a.index("--n-gt") + 1]) if "--n-gt" in a else 30
        n_omni = int(a[a.index("--n-omni") + 1]) if "--n-omni" in a else 10
        vs = [x for x in a[2:] if not x.startswith("--") and not x.isdigit() and x != perfil]
        conducir(Path(a[1]), vs, reps, n_gt, n_omni, perfil)
    elif a[0] == "agregar":
        agregar(Path(a[1]), a[2])

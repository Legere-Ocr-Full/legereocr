r"""Pico por etapa del preprocesado (tracemalloc de numpy + ws muestreado). Uso: traza.py RAIZ INDICE [INDICE...]"""
import ctypes, gc, json, os, sys, threading, time, tracemalloc, types
from ctypes import wintypes
from pathlib import Path
RAIZ = sys.argv[1]; idx = [int(a) for a in sys.argv[2:]]
for k in [k for k in os.environ if k.startswith("LEGERE_") and k != "LEGERE_MODELOS"]: del os.environ[k]
os.environ.update({"LEGERE_ARENA": "0", "LEGERE_ORDEN": "heuristica"})
sys.path.insert(0, RAIZ)
MB = 2**20
class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("pf", wintypes.DWORD), ("pws", ctypes.c_size_t), ("ws", ctypes.c_size_t), ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("commit", ctypes.c_size_t), ("pcommit", ctypes.c_size_t)]
def ram():
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = wintypes.HANDLE
    p = PMC(); p.cb = ctypes.sizeof(p); f = ctypes.windll.psapi.GetProcessMemoryInfo
    f.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]; f(k.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return p.ws / MB, p.commit / MB
ETIQ = ["fuera"]; PICO = {}
def muestrea():
    while True:
        w, c = ram(); e = ETIQ[-1]; m = PICO.setdefault(e, [0, 0]); m[0] = max(m[0], w); m[1] = max(m[1], c); time.sleep(0.005)
FILAS = []
def envolver(mod, nombre, etiq=None):
    f = getattr(mod, nombre); etiq = etiq or f"{mod.__name__.split('.')[-1]}.{nombre}"
    def g(*a, **k):
        ETIQ.append(etiq); tracemalloc.reset_peak(); a0, _ = tracemalloc.get_traced_memory(); w0 = ram()[0]; t0 = time.perf_counter()
        try: return f(*a, **k)
        finally:
            a1, p1 = tracemalloc.get_traced_memory(); ETIQ.pop()
            FILAS.append((etiq, round((p1 - a0) / MB), round((a1 - a0) / MB), round(w0), round(time.perf_counter() - t0, 2)))
    g.__wrapped__ = f; setattr(mod, nombre, g)
from legereocr import Legere
import legereocr.api as api
from legereocr import pre
from legereocr.pre import recetas, foto, jpeg, niveles, geometria
import cv2, numpy as np
for m, ns in [(recetas, ["gamma_adaptativo", "clahe", "aplanar_fondo", "_aplanar_fondo", "quitar_ruido", "afilar", "sauvola", "proyeccion_croma", "vista_color", "vista_suave", "vista_color_segura", "_corregir", "_contraste"]),
              (pre, ["diagnosticar"]), (jpeg, ["aplicar"]), (niveles, [n for n in dir(niveles) if n in ("aplicar", "niveles", "estirar")]),
              (geometria, [n for n in dir(geometria) if callable(getattr(geometria, n)) and not n.startswith("__") and n[0].islower() and getattr(getattr(geometria, n), "__module__", "") == geometria.__name__])]:
    for n in ns:
        if hasattr(m, n) and callable(getattr(m, n)): envolver(m, n)
from legereocr.motores import deteccion, reconocimiento
envolver(deteccion.Detector, "detectar", "det.detectar"); envolver(reconocimiento.Reconocedor, "reconocer", "rec.reconocer")
import importlib, pkgutil, inspect
for mi in pkgutil.iter_modules(pre.__path__):
    try: mod = importlib.import_module("legereocr.pre." + mi.name)
    except Exception: continue
    for n, f in list(vars(mod).items()):
        if inspect.isfunction(f) and f.__module__ == mod.__name__ and not getattr(f, "__wrapped__", None) and n not in ("envolver",):
            envolver(mod, n)
corpus = Path(__file__).resolve().parent / "fase0" / "corpus"
man = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
trabajo = [str(corpus / v["archivo"]) for it in man["items"] for n in ("limpia", "leve", "media", "fuerte") if (v := it["variantes"].get(n))]
lg = Legere(perfil="equilibrado", modelos_dir=os.environ.get("LEGERE_MODELOS", str(Path(RAIZ) / "modelos")))
lg.analizar(trabajo[0]); gc.collect()      # calentar
threading.Thread(target=muestrea, daemon=True).start()
for i in idx:
    FILAS.clear(); PICO.clear(); gc.collect()
    tracemalloc.start(); tracemalloc.reset_peak()
    base = ram()
    r = lg.analizar(trabajo[i])
    a, p = tracemalloc.get_traced_memory(); tracemalloc.stop()
    img = cv2.imdecode(np.fromfile(trabajo[i], np.uint8), cv2.IMREAD_COLOR)
    print(f"\n== pagina {i} {img.shape} pagina={img.nbytes/MB:.0f} MB; base ws/commit {base[0]:.0f}/{base[1]:.0f}; pico numpy total {p/MB:.0f} MB; lineas {len(r.paginas[0].lineas)}")
    print("etapa | pico_numpy_MB(sobre entrada) | vivo_al_salir | ws_entrada | s")
    for f in FILAS:
        if f[1] >= 15: print(" | ".join(map(str, f)))
    print("ws/commit max por etiqueta:", {k: (round(v[0]), round(v[1])) for k, v in PICO.items()})

r"""Pico del proceso en N paginas del GT. Uso: medir.py RAIZ N [salto]  (salida: JSON; hash de textos y de lineas)"""
import ctypes, gc, hashlib, json, os, sys, time
from ctypes import wintypes
from pathlib import Path
RAIZ = sys.argv[1]; N = int(sys.argv[2]); SAL = int(sys.argv[3]) if len(sys.argv) > 3 else 1
for k in [k for k in os.environ if k.startswith("LEGERE_") and k != "LEGERE_MODELOS"]: del os.environ[k]
os.environ["LEGERE_ARENA"] = "0"
for kv in filter(None, os.environ.get("MEMPRE_EXTRA", "").split(",")):
    k, v = kv.split("=", 1); os.environ[k] = v
sys.path.insert(0, RAIZ)
MB = 2**20
class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("pf", wintypes.DWORD), ("pws", ctypes.c_size_t), ("ws", ctypes.c_size_t), ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("commit", ctypes.c_size_t), ("pcommit", ctypes.c_size_t)]
def ram():
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = wintypes.HANDLE
    p = PMC(); p.cb = ctypes.sizeof(p); f = ctypes.windll.psapi.GetProcessMemoryInfo
    f.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]; f(k.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return dict(ws=round(p.ws / MB), pico_ws=round(p.pws / MB), commit=round(p.commit / MB), pico_commit=round(p.pcommit / MB))
from legereocr import Legere
corpus = Path(__file__).resolve().parent / "fase0" / "corpus"
man = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
trabajo = [str(corpus / v["archivo"]) for it in man["items"] for n in ("limpia", "leve", "media", "fuerte") if (v := it["variantes"].get(n))][::SAL][:N]
lg = Legere(perfil="equilibrado", modelos_dir=os.environ.get("LEGERE_MODELOS", str(Path(RAIZ) / "modelos")))
t0 = time.perf_counter(); h = hashlib.sha256(); nl = 0
base = ram()
if os.environ.get("MEMPRE_LOTE"):
    res = list(lg.analizar_lote(trabajo))
    for r in res:
        for p in r.documento.paginas:
            for l in p.lineas: h.update(l.texto.encode() + b"\n"); nl += 1
else:
    for p_ in trabajo:
        r = lg.analizar(p_)
        if os.environ.get("MEMPRE_TRAZA"):
            _r = ram(); _u = globals().get("_ult", {"commit": 0, "ws": 0})
            if _r["commit"] - _u["commit"] > 60 or _r["ws"] - _u["ws"] > 100: print("salto", Path(p_).name, _u, "->", _r, file=sys.stderr, flush=True)
            _ult = _r
        for p in r.paginas:
            for l in p.lineas: h.update(l.texto.encode() + b"\n"); nl += 1
seg = time.perf_counter() - t0
print(json.dumps(dict(n=len(trabajo), seg=round(seg, 1), s_pag=round(seg / len(trabajo), 3), lineas=nl, hash=h.hexdigest()[:16], antes=base, despues=ram(), extra=os.environ.get("MEMPRE_EXTRA", ""))))
lg.cerrar()

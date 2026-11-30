import os,sys,json,time
"""Descompone la RAM pico de Legere: lista cada sesion (ORT u OpenVINO) con su tamano y el RSS antes/despues, y el RSS por pagina.

  python ram_descomponer.py PAQUETE ort|openvino N TRABAJO.json     (interruptores: COMPARATIVA_ENV="LEGERE_X=1;LEGERE_Y=0")
Windows (psapi). Modelos: LEGERE_MODELOS_DIR.
"""
paq=sys.argv[1]; motor=sys.argv[2]; n=int(sys.argv[3]); TRAB=sys.argv[4]
for k in [k for k in os.environ if k.startswith("LEGERE_") and k!="LEGERE_MODELOS_DIR"]: del os.environ[k]
os.environ["LEGERE_ARENA"]="0"; os.environ["LEGERE_MOTOR"]=motor; os.environ["LEGERE_INTRA"]="8"; os.environ["LEGERE_WORKERS"]="1"
for par in filter(None,os.environ.get("COMPARATIVA_ENV","").split(";")):
    k,_,v=par.partition("="); os.environ[k.strip()]=v.strip()
sys.path.insert(0,paq)
import ctypes
from ctypes import wintypes
class PMC(ctypes.Structure):
    _fields_=[("cb",wintypes.DWORD),("pf",wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ("peak","ws","qpp","qp","qnpp","qnp","pf2","peakpf")]
k=ctypes.WinDLL("kernel32"); ps=ctypes.WinDLL("psapi")
k.GetCurrentProcess.restype=ctypes.c_void_p
ps.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.POINTER(PMC),wintypes.DWORD]
def rss():
    m=PMC(); m.cb=ctypes.sizeof(m); ps.GetProcessMemoryInfo(k.GetCurrentProcess(),ctypes.byref(m),m.cb); return m.ws/1e6
def pico():
    m=PMC(); m.cb=ctypes.sizeof(m); ps.GetProcessMemoryInfo(k.GetCurrentProcess(),ctypes.byref(m),m.cb); return m.peak/1e6
import onnxruntime as ort
try:
    import openvino as _ov
except Exception: _ov=None
orig=ort.InferenceSession
class S(orig):
    def __init__(self,m,*a,**k):
        r0=rss(); t=time.time(); super().__init__(m,*a,**k)
        sz=len(m) if isinstance(m,(bytes,bytearray)) else (os.path.getsize(m) if os.path.exists(m) else -1)
        import traceback
        if sz>50e6: print("".join(traceback.format_stack(limit=9)[:-1])[-900:])
        print(f"  ORTSES {os.path.basename(m) if isinstance(m,str) else 'bytes'} {sz/1e6:.1f}MB rss {r0:.0f}->{rss():.0f}",flush=True)
ort.InferenceSession=S
import legereocr; from legereocr import Legere
try:
    import legereocr.motores.openvino_motor as OM
    _i=OM.SesionOpenVINO.__init__
    def _ni(self,ruta,*a,**k):
        r0=rss(); _i(self,ruta,*a,**k); print(f"  OVSES {os.path.basename(str(ruta))} rss {r0:.0f}->{rss():.0f}",flush=True)
    OM.SesionOpenVINO.__init__=_ni
except Exception as e: print("noov",e)

print("paq",legereocr.__file__,"rss import",round(rss()),flush=True)
tr=json.load(open(TRAB,encoding="utf-8"))
if n>len(tr): tr=(tr*5)[:n]
r0=rss(); lg=Legere(perfil="equilibrado",modelos_dir=os.environ["LEGERE_MODELOS_DIR"])
print("construido rss",round(rss()),flush=True)
pk=0
for i,t in enumerate(tr):
    lg.analizar(t["ruta"]); 
    if i in (0,1,4,9,19,29,39,59,79,99) : print(f"  pag {i+1} rss {rss():.0f}",flush=True)
print("final",round(rss()),"pico",round(pico()))

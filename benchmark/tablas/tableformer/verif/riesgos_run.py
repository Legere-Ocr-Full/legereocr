"""uso: riesgos_run.py <carpeta> <defecto|tf> <salida.jsonl> [prefijo]"""
import json, os, sys, time
from pathlib import Path
carp, var, sal = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
pref = sys.argv[4] if len(sys.argv) > 4 else ""
if var in ("tf", "tf_auto"):
    os.environ["LEGERE_TABLAS_ESTRUCTURA"] = "tableformer" if var == "tf" else "tf_auto"
os.environ.setdefault("LEGERE_ARENA", "0")
WT = Path(os.environ["WT"]); sys.path.insert(0, str(WT)); sys.path.insert(0, str(WT / "benchmark/tablas/externos"))
from teds import teds
from medir_externos import html_de_tabla
import legereocr
from legereocr.api import Legere
print("legereocr:", Path(legereocr.__file__).parents[1], flush=True)
casos = json.loads((carp / "casos.json").read_text(encoding="utf-8"))
ocr = Legere(perfil="maximo", modelos_dir=os.environ["LEGERE_MODELOS"])
hechos = set()
if sal.exists():
    hechos = {json.loads(x)["id"] for x in sal.read_text(encoding="utf-8").split("\n") if x.strip()}
import ctypes
from ctypes import wintypes
class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
def pico_gb():
    m = _PMC(); m.cb = ctypes.sizeof(m)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(m), m.cb)
    return round(m.PeakWorkingSetSize / 2**30, 2)
with sal.open("a", encoding="utf-8") as fh:
    for c in casos:
        if c["id"] in hechos or not c["id"].startswith(pref): continue
        reg = {"id": c["id"], "var": var, "grupo": c["meta"].get("grupo"), "meta": c["meta"]}
        t0 = time.perf_counter()
        try:
            doc = ocr.analizar(carp / (c["id"] + ".png"), tablas=True)
            tabs = [t for p in doc.paginas for t in (getattr(p, "tablas", None) or [])]
            reg["n_tablas"] = len(tabs)
            reg["diag_err"] = [p.diagnostico.get("tablas_error") for p in doc.paginas if p.diagnostico.get("tablas_error")]
            if tabs:
                t = max(tabs, key=lambda t: t.n_filas * t.n_columnas)
                reg["dims"] = [t.n_filas, t.n_columnas]
                reg["dudosa"] = bool(t.dudosa); reg["motivo"] = t.motivo_dudosa
                reg["verif"] = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)[:80]) for k, v in (t.verificacion or {}).items()}
                h = html_de_tabla(t)
                if c["html"]:
                    reg["teds"] = teds(h, c["html"]); reg["teds_struct"] = teds(h, c["html"], True)
                reg["html_len"] = len(h)
            elif c["html"]:
                reg["teds"] = 0.0; reg["teds_struct"] = 0.0
        except Exception as e:
            reg["error"] = f"{type(e).__name__}: {e}"[:300]
        reg["s"] = round(time.perf_counter() - t0, 2)
        reg["rss_gb"] = pico_gb()
        fh.write(json.dumps(reg, ensure_ascii=False) + "\n"); fh.flush()
        print(c["id"], reg.get("n_tablas"), reg.get("dims"), reg.get("teds"), reg["s"], reg.get("error", ""), flush=True)

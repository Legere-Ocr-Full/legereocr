"""Arranque en frío por fases: import, Legere(), 1a página (carga de modelos), 2a página. Opcional OpenVINO."""
import sys, time, json
t0 = time.perf_counter(); c0 = time.process_time()
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _comun as C
perfil = sys.argv[1]; ov = sys.argv[2] if len(sys.argv) > 2 else ""
fases = {}
def marca(n):
    fases[n] = {"pared_s": round(time.perf_counter() - t0, 3), "cpu_s": round(time.process_time() - c0, 3), "ws_mb": C.memoria_proceso()["ws_mb"]}
import legereocr; marca("import legereocr")
if ov:
    import ov_adaptador; ov_adaptador.instalar(hilos=4, estrategia="dinamico", modelos=tuple(ov.split(","))); marca("import openvino")
from legereocr import Legere
ocr = Legere(perfil=perfil); marca("Legere()")
ruta = C.PAGINAS["escaneo_pdf"]
ocr.analizar(ruta); marca("1a pagina")
ocr.analizar(ruta); marca("2a pagina")
print(json.dumps({"perfil": perfil, "ov": ov, "fases": fases}))

"""Longevidad y arena de ONNX: curva de RAM del proceso procesando N imágenes.

Auditoría DEFENSIVA de robustez de producción (no es un test funcional). El
OCR es un servicio expuesto que en producción procesa miles de documentos de
TERCEROS por proceso: este script verifica que la librería NO acumula memoria
muerta a lo largo del tiempo y mide el efecto real del arena de ORT
(``enable_cpu_mem_arena``), que según la documentación de ORT «crece sin límite con shapes
de entrada variables».

Qué hace:

* Sintetiza ``N`` imágenes de ANCHOS VARIADOS (el adversario del arena: cada
  ancho de página distinto es una shape de entrada distinta para el detector;
  el reconocedor ya cuantiza su ancho de lote a 21 valores —
  ``reconocimiento.ancho_lote_bucket`` —, pero el det ve el ancho crudo de
  cada página). Texto contractual SINTÉTICO — número de contrato siempre la
  variante ``202600000926``, jamás datos reales.
* Procesa todas con UNA sola instancia ``Legere`` en bucle, muestreando la RAM
  del proceso (working set y carga privada) cada ``K`` documentos vía
  ``GetProcessMemoryInfo`` (psapi, ctypes — sin dependencias nuevas).
* Repite con el arena ENCENDIDO y APAGADO (``LEGERE_ARENA``) y reporta ambas
  curvas + el veredicto: ¿la RAM se ESTABILIZA (meseta) o CRECE monótona?

Uso::

    .venv\\Scripts\\python.exe benchmark\\seguridad\\longevidad.py [--n 60] [--cada 10]
                                                                   [--perfil minimo]
                                                                   [--solo-arena on|off]
                                                                   [--workers 1]

Sin modelos en ``modelos/`` aborta con aviso (necesita OCR real). Vive en
``benchmark/seguridad/`` (gitignored salvo este script): sus salidas no se
versionan.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import os
import statistics
import sys
import tempfile
from ctypes import wintypes
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

MODELOS = RAIZ / "modelos"
_ARCHIVOS_MODELOS = (
    "ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx",
    "rec_latin_charset.txt", "PP-LCNet_x1_0_doc_ori.onnx",
    "ch_PP-LCNet_x0_25_textline_ori.onnx",
)

# Texto base SINTÉTICO (privacidad: número de contrato = variante de prueba).
_LINEAS_BASE = [
    "ACTA DE INICIO DEL CONTRATO DE PRESTACION",
    "Contrato No. 202600000926 de 2020 suscrito entre las partes",
    "El contratista entregara los informes mensuales de avance",
    "Valor total del contrato: $25.000.000 de pesos colombianos",
    "Plazo de ejecucion: noventa (90) dias calendario contados",
    "Bogota D.C., treinta de diciembre de dos mil veinte",
    "Clausula primera del objeto contractual pactado por ambas",
    "Supervision a cargo de la dependencia competente designada",
]


# --- RAM del proceso vía GetProcessMemoryInfo (psapi) ------------------------

class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _preparar_psapi():
    """Configura ``GetProcessMemoryInfo`` con los tipos correctos (o None si no aplica).

    CLAVE en Windows de 64 bits: hay que declarar ``GetCurrentProcess.restype =
    c_void_p`` y los ``argtypes`` de ``GetProcessMemoryInfo``. Sin ello ctypes
    asume ``c_int`` y el PSEUDO-handle ``(HANDLE)-1`` se trunca → la llamada
    falla con ERROR_INVALID_HANDLE (6) y devuelve 0 en silencio (síntoma:
    curva de RAM toda en 0.0).
    """
    if not sys.platform.startswith("win"):
        return None
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                           wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    return k32, psapi


_PSAPI = _preparar_psapi()


def ram_proceso_mb() -> tuple[float, float]:
    """``(working_set_mb, private_mb)`` del proceso actual (Windows, psapi).

    ``WorkingSetSize`` es la RAM física residente; ``PagefileUsage`` la carga
    privada comprometida (commit) — la segunda delata fugas que aún no tocan
    páginas físicas. En plataformas no-Windows devuelve ``(0.0, 0.0)`` (el
    script avisa y la curva queda vacía: la medida es específica de Windows,
    el objetivo de producción).
    """
    if _PSAPI is None:
        return 0.0, 0.0
    k32, psapi = _PSAPI
    contadores = _PROCESS_MEMORY_COUNTERS()
    contadores.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(),
                                    ctypes.byref(contadores), contadores.cb)
    if not ok:
        return 0.0, 0.0
    mb = 1024.0 * 1024.0
    return contadores.WorkingSetSize / mb, contadores.PagefileUsage / mb


# --- Corpus sintético de anchos variados -------------------------------------

def _fuente(tamano: int):
    try:
        return ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", tamano)
    except OSError:
        return ImageFont.load_default(size=tamano)


def generar_corpus(n: int, carpeta: Path, semilla: int = 42) -> list[Path]:
    """``n`` imágenes PNG de ANCHOS variados (el caso adverso del arena de ORT).

    El ancho de cada página se barre por un ciclo de valores muy dispares
    (640..2400 px): para el detector cada uno es una shape de entrada distinta
    (resize a múltiplo de 32), así que si el arena creciera sin control esta es
    la entrada que lo dispararía. El contenido varía un poco por página (líneas
    rotadas del bloque base) para que el rec también vea anchos de línea
    distintos, pero el texto es siempre el bloque sintético de prueba.
    """
    rng = np.random.default_rng(semilla)
    anchos = [640, 760, 900, 1040, 1180, 1320, 1500, 1700, 1920, 2160, 2400]
    rutas: list[Path] = []
    for i in range(n):
        ancho = anchos[i % len(anchos)]
        desfase = i % len(_LINEAS_BASE)
        lineas = _LINEAS_BASE[desfase:] + _LINEAS_BASE[:desfase]
        tamano = 30 + int(rng.integers(0, 14))     # 30..43 px: alturas variadas
        margen = 60
        alto_linea = tamano + 60
        alto = margen * 2 + alto_linea * len(lineas)
        img = Image.new("RGB", (ancho, alto), "white")
        dibujo = ImageDraw.Draw(img)
        fuente = _fuente(tamano)
        for j, texto in enumerate(lineas):
            dibujo.text((margen, margen + j * alto_linea), texto,
                        fill="black", font=fuente)
        ruta = carpeta / f"doc_{i:03d}_{ancho}px.png"
        img.save(ruta)
        rutas.append(ruta)
    return rutas


# --- Bucle de longevidad -----------------------------------------------------

def _pendiente_mb_por_doc(muestras: list[tuple[int, float]]) -> float:
    """Pendiente (MB por documento) de la 2ª mitad de la curva por mínimos cuadrados.

    Se ignora la 1ª mitad (calentamiento: carga de modelos, primer arena, caché
    del grafo). Una pendiente ~0 en la cola = RAM estabilizada; claramente
    positiva y sostenida = crecimiento monótono (posible fuga / arena suelto).
    """
    cola = muestras[len(muestras) // 2:]
    if len(cola) < 2:
        return 0.0
    xs = [float(x) for x, _ in cola]
    ys = [y for _, y in cola]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def correr(rutas: list[Path], perfil: str, cada: int, workers: int,
           arena: bool | None) -> dict:
    """Procesa todo el corpus con UNA instancia, muestreando RAM cada ``cada`` docs.

    ``arena``: ``True``/``False`` fuerza ``LEGERE_ARENA``; ``None`` deja el
    default del perfil. Devuelve el resumen con la curva y el veredicto.
    """
    if arena is not None:
        os.environ["LEGERE_ARENA"] = "1" if arena else "0"
    else:
        os.environ.pop("LEGERE_ARENA", None)

    # import TARDÍO: LEGERE_ARENA debe estar puesto antes de resolver el perfil
    from legereocr import Legere

    gc.collect()
    ws0, priv0 = ram_proceso_mb()
    curva_ws: list[tuple[int, float]] = [(0, ws0)]
    curva_priv: list[tuple[int, float]] = [(0, priv0)]
    n_lineas_total = 0

    ocr = Legere(perfil=perfil, modelos_dir=MODELOS, workers=workers)
    arena_efectiva = ocr.perfil.arena
    try:
        for i, ruta in enumerate(rutas, start=1):
            doc = ocr.analizar(ruta)
            n_lineas_total += sum(len(p.lineas) for p in doc.paginas)
            del doc
            if i % cada == 0 or i == len(rutas):
                gc.collect()
                ws, priv = ram_proceso_mb()
                curva_ws.append((i, ws))
                curva_priv.append((i, priv))
                print(f"    [{i:>4}/{len(rutas)}] WS {ws:8.1f} MB | "
                      f"priv {priv:8.1f} MB", flush=True)
    finally:
        ocr.cerrar()
    gc.collect()
    ws_fin, priv_fin = ram_proceso_mb()

    pico_ws = max(v for _, v in curva_ws)
    return {
        "arena": arena_efectiva,
        "n_docs": len(rutas),
        "n_lineas_total": n_lineas_total,
        "ws_inicial_mb": round(ws0, 1),
        "ws_pico_mb": round(pico_ws, 1),
        "ws_final_mb": round(ws_fin, 1),
        "ws_tras_cerrar_mb": round(ws_fin, 1),
        "priv_inicial_mb": round(priv0, 1),
        "priv_final_mb": round(priv_fin, 1),
        "pendiente_ws_mb_por_doc": round(_pendiente_mb_por_doc(curva_ws), 4),
        "pendiente_priv_mb_por_doc": round(_pendiente_mb_por_doc(curva_priv), 4),
        "curva_ws": [(i, round(v, 1)) for i, v in curva_ws],
        "curva_priv": [(i, round(v, 1)) for i, v in curva_priv],
    }


def _veredicto(res: dict, umbral_mb_doc: float = 0.5) -> str:
    """Plana vs creciente según la pendiente de la cola (working set Y privada)."""
    p_ws = res["pendiente_ws_mb_por_doc"]
    p_priv = res["pendiente_priv_mb_por_doc"]
    if p_ws <= umbral_mb_doc and p_priv <= umbral_mb_doc:
        return f"ESTABLE (cola plana: {p_ws:+.3f} MB/doc WS, {p_priv:+.3f} priv)"
    return (f"CRECE (cola: {p_ws:+.3f} MB/doc WS, {p_priv:+.3f} priv > "
            f"{umbral_mb_doc} MB/doc) — revisar arena/fuga")


def _imprimir(res: dict) -> None:
    estado = "ON" if res["arena"] else "OFF"
    print(f"\n=== arena {estado} | {res['n_docs']} docs, "
          f"{res['n_lineas_total']} líneas ===", flush=True)
    print(f"  working set: inicial {res['ws_inicial_mb']} MB -> "
          f"pico {res['ws_pico_mb']} MB -> final {res['ws_final_mb']} MB")
    print(f"  privada    : inicial {res['priv_inicial_mb']} MB -> "
          f"final {res['priv_final_mb']} MB")
    print(f"  curva WS (doc: MB): "
          + ", ".join(f"{i}:{v}" for i, v in res["curva_ws"]))
    print(f"  veredicto  : {_veredicto(res)}")


def main(argv: list[str] | None = None) -> int:
    # Consola Windows en cp1252: que los acentos no rompan la salida.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Curva de RAM / arena de longevidad")
    ap.add_argument("--n", type=int, default=60, help="número de imágenes")
    ap.add_argument("--cada", type=int, default=10, help="muestrear RAM cada K docs")
    ap.add_argument("--perfil", default="minimo",
                    help="perfil base (minimo/equilibrado/maximo/auto)")
    ap.add_argument("--workers", type=int, default=1,
                    help="workers (1 = secuencial, curva de RAM limpia)")
    ap.add_argument("--solo-arena", choices=["on", "off"], default=None,
                    help="medir solo una variante del arena (default: ambas)")
    ap.add_argument("--semilla", type=int, default=42)
    args = ap.parse_args(argv)

    if not sys.platform.startswith("win"):
        print("AVISO: GetProcessMemoryInfo es de Windows; la curva quedará en 0.")
    faltan = [n for n in _ARCHIVOS_MODELOS if not (MODELOS / n).exists()]
    if faltan:
        print(f"ABORTA: faltan modelos en {MODELOS}: {', '.join(faltan)}\n"
              "  ejecutar: .venv\\Scripts\\python.exe -m legereocr.motores.descarga")
        return 2

    with tempfile.TemporaryDirectory(prefix="legere_longevidad_") as tmp:
        carpeta = Path(tmp)
        print(f"Generando {args.n} imágenes de anchos variados en {carpeta}...")
        rutas = generar_corpus(args.n, carpeta, semilla=args.semilla)

        variantes: list[bool]
        if args.solo_arena == "on":
            variantes = [True]
        elif args.solo_arena == "off":
            variantes = [False]
        else:
            variantes = [True, False]

        resultados = []
        for arena in variantes:
            res = correr(rutas, args.perfil, args.cada, args.workers, arena)
            _imprimir(res)
            resultados.append(res)

    if len(resultados) == 2:
        on, off = resultados
        print("\n=== comparación arena ON vs OFF ===")
        print(f"  pico WS:   ON {on['ws_pico_mb']} MB | OFF {off['ws_pico_mb']} MB")
        print(f"  final WS:  ON {on['ws_final_mb']} MB | OFF {off['ws_final_mb']} MB")
        print(f"  pendiente: ON {on['pendiente_ws_mb_por_doc']:+.3f} | "
              f"OFF {off['pendiente_ws_mb_por_doc']:+.3f} MB/doc")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Utilidades comunes de los scripts de rendimiento (sin dependencias extra: ctypes).

- Carga del host (CPU % global y RAM libre) para anotar la contención de cada corrida.
- RSS / working set / pico / privado del proceso (GetProcessMemoryInfo).
- Estadísticos (mediana, dispersión) y el conjunto de páginas de prueba por tipo.

La máquina comparte CPU con otros procesos: toda cifra de pared va acompañada
del tiempo de CPU del proceso y de la carga del host medida antes y después.
"""
from __future__ import annotations

import ctypes
import statistics
import sys
import time
from ctypes import wintypes
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]

# ------------------------------------------------------------------ páginas de prueba
FASE0 = RAIZ / "benchmark" / "fase0" / "corpus" / "imagenes"
TAREA = RAIZ / "benchmark" / "tarea" / "corpus"
TABLAS = RAIZ / "benchmark" / "tablas" / "datos"
EJEMPLOS = RAIZ / "ejemplos"

# tipo de página -> ruta (corpus sintético o del GT de fase 0; nada de documentos de la carpeta local de datos)
PAGINAS = {
    "limpia_densa": FASE0 / "gt_001__limpia.png",
    "media": FASE0 / "gt_001__media.png",
    "fuerte": FASE0 / "gt_001__fuerte.png",
    "escaneo_pdf": EJEMPLOS / "acta_inicio_escaneada_degradada.pdf",
    "tabla": TABLAS / "tabla_01.png",
    "tarea_doc": TAREA / "doc_03.png",
    "nativo": RAIZ / "benchmark" / "salidas" / "acta_transcrita.pdf",   # PDF con capa de texto real (sintético)
    "multipagina12": RAIZ / "benchmark" / "salidas" / "multipagina_12.pdf",
}


# ------------------------------------------------------------------ host
class _FILETIME(ctypes.Structure):
    _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]


def _ft(f: _FILETIME) -> int:
    return (f.hi << 32) | f.lo


def _tiempos_sistema() -> tuple[int, int, int]:
    ocioso, kernel, usuario = _FILETIME(), _FILETIME(), _FILETIME()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(ocioso), ctypes.byref(kernel),
                                          ctypes.byref(usuario))
    return _ft(ocioso), _ft(kernel), _ft(usuario)


def cpu_host_pct(ventana_s: float = 1.0) -> float:
    """% de CPU global del host en una ventana (incluye a este proceso si trabaja)."""
    o0, k0, u0 = _tiempos_sistema()
    time.sleep(ventana_s)
    o1, k1, u1 = _tiempos_sistema()
    total = (k1 - k0) + (u1 - u0)
    return round(100.0 * (total - (o1 - o0)) / total, 1) if total else 0.0


class _MemEx(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                ("total", ctypes.c_uint64), ("libre", ctypes.c_uint64),
                ("totalpf", ctypes.c_uint64), ("librepf", ctypes.c_uint64),
                ("totalv", ctypes.c_uint64), ("librev", ctypes.c_uint64),
                ("ext", ctypes.c_uint64)]


def ram_libre_gb() -> float:
    m = _MemEx()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round(m.libre / 2**30, 1)


def carga_host() -> dict:
    return {"cpu_host_pct": cpu_host_pct(1.0), "ram_libre_gb": ram_libre_gb()}


# ------------------------------------------------------------------ memoria del proceso
class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def memoria_proceso() -> dict:
    """Working set actual, pico y memoria privada (MB) de este proceso."""
    p = _PMC()
    p.cb = ctypes.sizeof(p)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = wintypes.HANDLE
    h = k.GetCurrentProcess()
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC),
                                                         wintypes.DWORD]
    ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(p), p.cb)
    mb = 2**20
    return {"ws_mb": round(p.WorkingSetSize / mb, 1), "pico_ws_mb": round(p.PeakWorkingSetSize / mb, 1),
            "privado_mb": round(p.PagefileUsage / mb, 1)}


# ------------------------------------------------------------------ estadística
def resumen(xs: list[float]) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    med = statistics.median(xs)
    q = statistics.quantiles(xs, n=4) if len(xs) >= 4 else [min(xs), med, max(xs)]
    return {"n": len(xs), "mediana": round(med, 4), "min": round(min(xs), 4),
            "max": round(max(xs), 4), "iqr": round(q[2] - q[0], 4),
            "mad": round(statistics.median([abs(x - med) for x in xs]), 4)}


def salida_utf8() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

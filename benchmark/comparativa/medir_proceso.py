"""Ejecuta UN comando fijando afinidad de CPU y mide pared, CPU y RAM pico de todo su arbol de procesos (Windows).

  python medir_proceso.py --afinidad 0xFF --salida r.json -- <comando> [args...]

* Afinidad: el comando se mete en un Job Object con ese mascara de CPUs logicas (la heredan los hijos).
* CPU: contabilidad del Job (tiempo de usuario + kernel de TODOS los procesos del job, incluidos los ya terminados).
* RAM pico: suma del working set de todo el arbol, muestreada cada 50 ms (psutil); tambien se anota el pico
  de memoria comprometida (commit) que da el Job.
* Pared: desde el lanzamiento hasta la salida del proceso (incluye imports, carga de modelos y cierre).
Tope de RAM (--tope-ram-mb, 8192 por defecto): limite DURO de memoria comprometida del Job + vigilancia del working set.
Escribe un JSON con las cifras y devuelve el codigo de salida del comando. No imprime texto de documentos.
"""
import argparse
import ctypes
import json
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

import psutil

k32 = ctypes.WinDLL("kernel32", use_last_error=True)


class BASIC_LIMIT(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]


class EXT_LIMIT(ctypes.Structure):
    _fields_ = [("Basic", BASIC_LIMIT), ("Io", IO_COUNTERS), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


class BASIC_ACCT(ctypes.Structure):
    _fields_ = [("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
                ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                ("TotalPageFaultCount", wintypes.DWORD), ("TotalProcesses", wintypes.DWORD),
                ("ActiveProcesses", wintypes.DWORD), ("TotalTerminatedProcesses", wintypes.DWORD)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--afinidad", default="0", help="mascara hex de CPUs logicas (0 = sin fijar)")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--etiqueta", default="")
    ap.add_argument("--tope-ram-mb", type=int, default=8192,
                    help="si el working set del arbol supera esto se mata SOLO ese arbol (0 = sin tope)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    mascara = int(a.afinidad, 16)

    job = k32.CreateJobObjectW(None, None)
    info = EXT_LIMIT()
    info.Basic.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE: sin huerfanos si este lanzador muere
    if mascara:
        info.Basic.LimitFlags |= 0x10  # JOB_OBJECT_LIMIT_AFFINITY
        info.Basic.Affinity = mascara
    if a.tope_ram_mb:  # tope DURO de memoria comprometida del job (las asignaciones fallan dentro del proceso)
        info.Basic.LimitFlags |= 0x200  # JOB_OBJECT_LIMIT_JOB_MEMORY
        info.JobMemoryLimit = a.tope_ram_mb * 2**20
    if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        raise OSError(ctypes.get_last_error())
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd)
    k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(p._handle)))
    pico_ws = [0]
    abortado = [False]
    parar = threading.Event()

    def muestrear():
        raiz = psutil.Process(p.pid)
        while not parar.is_set():
            try:
                total = 0
                for q in [raiz, *raiz.children(recursive=True)]:
                    try:
                        total += q.memory_info().rss
                    except psutil.Error:
                        pass
                pico_ws[0] = max(pico_ws[0], total)
                if a.tope_ram_mb and total > a.tope_ram_mb * 2**20 and not abortado[0]:
                    abortado[0] = True
                    for q in [*raiz.children(recursive=True), raiz]:
                        try:
                            q.kill()
                        except psutil.Error:
                            pass
            except psutil.Error:
                pass
            parar.wait(0.05)

    th = threading.Thread(target=muestrear, daemon=True)
    th.start()
    rc = p.wait()
    pared = time.perf_counter() - t0
    parar.set()
    th.join()
    acct = BASIC_ACCT()
    k32.QueryInformationJobObject(job, 1, ctypes.byref(acct), ctypes.sizeof(acct), None)
    ext = EXT_LIMIT()
    k32.QueryInformationJobObject(job, 9, ctypes.byref(ext), ctypes.sizeof(ext), None)
    res = {"etiqueta": a.etiqueta, "cmd": cmd[:3] + ["..."], "afinidad": a.afinidad, "rc": rc, "abortado_por_tope_ram": abortado[0],
           "pared_s": round(pared, 3),
           "cpu_s": round((acct.TotalUserTime + acct.TotalKernelTime) / 1e7, 3),
           "ram_pico_ws_mb": round(pico_ws[0] / 2**20, 1),
           "commit_pico_mb": round(ext.PeakJobMemoryUsed / 2**20, 1)}
    a.salida.write_text(json.dumps(res), encoding="utf-8")
    print(json.dumps(res))
    return rc


if __name__ == "__main__":
    sys.exit(main())

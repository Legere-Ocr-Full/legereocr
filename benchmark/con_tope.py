"""Corre un comando con un tope DURO de memoria impuesto por Windows (job object).

Uso:  python -I benchmark/con_tope.py [--gb 8] [--prioridad baja|normal] -- comando arg1 arg2 ...

El tope es de memoria comprometida (privada) para el proceso y TODOS sus hijos juntos
(incluye el lanzador del venv). Si la corrida intenta pasarlo, la asignación falla dentro de
ella (MemoryError / bad_alloc) y nadie se entera. Si este envoltorio muere, el job
mata a los hijos (sin huérfanos). Al final imprime el pico real de memoria del trabajo.

La prioridad del trabajo es «por debajo de lo normal» por defecto: en una máquina compartida, con
varias corridas a la vez la CPU llega al 100 %. Los estudios de velocidad (que corren solos) pasan
``--prioridad normal`` para medir igual que antes.
"""
import ctypes
import os
import shutil
import subprocess
import sys
from ctypes import wintypes

JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x100
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x200
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JOB_OBJECT_LIMIT_PRIORITY_CLASS = 0x20
PRIORIDADES = {"baja": 0x4000, "normal": 0x20}   # BELOW_NORMAL / NORMAL_PRIORITY_CLASS
EXTENDED_LIMIT_INFORMATION = 9


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class BASIC_LIMIT(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class EXTENDED_LIMIT(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", BASIC_LIMIT),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


def main() -> int:
    args = sys.argv[1:]
    gb = 8.0
    prioridad = "baja"
    while args[:1] in (["--gb"], ["--prioridad"]):
        if args[0] == "--gb":
            gb = float(args[1])
        else:
            prioridad = args[1]
        args = args[2:]
    if prioridad not in PRIORIDADES:
        print(f"prioridad desconocida: {prioridad} (baja|normal)", file=sys.stderr)
        return 2
    if args[:1] == ["--"]:
        args = args[1:]
    if not args:
        print(__doc__, file=sys.stderr)
        return 2

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())

    info = EXTENDED_LIMIT()
    info.BasicLimitInformation.LimitFlags = (JOB_OBJECT_LIMIT_PROCESS_MEMORY
                                             | JOB_OBJECT_LIMIT_JOB_MEMORY
                                             | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                                             | JOB_OBJECT_LIMIT_PRIORITY_CLASS)
    info.BasicLimitInformation.PriorityClass = PRIORIDADES[prioridad]
    info.ProcessMemoryLimit = info.JobMemoryLimit = int(gb * 1024 ** 3)
    if not k32.SetInformationJobObject(wintypes.HANDLE(job), EXTENDED_LIMIT_INFORMATION,
                                       ctypes.byref(info), ctypes.sizeof(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    # el envoltorio entra al job ANTES de lanzar: los hijos y nietos heredan el tope
    if not k32.AssignProcessToJobObject(wintypes.HANDLE(job),
                                        wintypes.HANDLE(k32.GetCurrentProcess())):
        raise ctypes.WinError(ctypes.get_last_error())

    # CreateProcess no resuelve rutas relativas con '/': se entrega la absoluta
    args[0] = os.path.abspath(args[0]) if os.path.exists(args[0]) else (shutil.which(args[0]) or args[0])
    codigo = subprocess.call(args)

    k32.QueryInformationJobObject(wintypes.HANDLE(job), EXTENDED_LIMIT_INFORMATION,
                                  ctypes.byref(info), ctypes.sizeof(info), None)
    print(f"[con_tope] pico del trabajo: {info.PeakJobMemoryUsed / 1024 ** 3:.2f} GB "
          f"(tope {gb:g} GB), código {codigo}", file=sys.stderr)
    return codigo


if __name__ == "__main__":
    sys.exit(main())

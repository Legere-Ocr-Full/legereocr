"""Proceso 1 del contenedor: corre UN caso de la batería con UN motor y mide el desenlace.

Lanza ``trabajador.py`` como hijo en su propio grupo de procesos, lo espera con tiempo
máximo y clasifica:

- ``ok``: el hijo terminó y escribió ``estado.json`` con ``ok``;
- ``error``: el hijo atrapó una excepción y la escribió (``tipo`` y ``mensaje``);
- ``crash``: murió con código anómalo o por señal sin que el cgroup registrara OOM;
- ``oom``: el cgroup registró un ``oom_kill`` (``memory.events``);
- ``timeout``: pasó del tiempo máximo POR ENTRADA (contado desde que el motor escribió ``listo``,
  ya cargado y calentado) y se mató el grupo entero;
- ``fallo_carga``: no llegó a ``listo`` (no es un desenlace de la entrada).

Lee ``memory.peak`` y ``memory.events`` del cgroup del contenedor (cgroup v2, espacio de
nombres propio: ``/sys/fs/cgroup`` es el del contenedor). Escribe ``resultado.json`` en la
carpeta de salida. Solo usa la biblioteca estándar.

Uso: ``python -I correr_uno.py MOTOR ENTRADA SALIDA [--tiempo 120]``
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

CG = Path("/sys/fs/cgroup")


def _leer(nombre: str) -> str:
    try:
        return (CG / nombre).read_text()
    except OSError:
        return ""


def _eventos() -> dict[str, int]:
    salida = {}
    for linea in _leer("memory.events").splitlines():
        clave, _, valor = linea.partition(" ")
        if valor.strip().isdigit():
            salida[clave] = int(valor)
    return salida


def _preparar_paddle() -> None:
    """Caché de PaddleX en el tmpfs; los modelos (de solo lectura) quedan enlazados dentro."""
    cache = Path(os.environ["PADDLE_PDX_CACHE_HOME"])
    cache.mkdir(parents=True, exist_ok=True)
    enlace = cache / "official_models"
    if not enlace.exists():
        enlace.symlink_to("/opt/pdx/official_models")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("motor")
    ap.add_argument("entrada")
    ap.add_argument("salida")
    ap.add_argument("--tiempo", type=float, default=120.0, help="tope por entrada, desde «listo»")
    ap.add_argument("--carga", type=float, default=600.0, help="tope de carga + calentamiento")
    a = ap.parse_args()
    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    if a.motor.startswith("paddle"):
        _preparar_paddle()

    antes = _eventos()
    t0 = time.monotonic()
    with open(salida / "registro.txt", "wb") as reg:
        hijo = subprocess.Popen(
            [sys.executable, "-I", str(Path(__file__).with_name("trabajador.py")),
             a.motor, a.entrada, str(salida)],
            stdout=reg, stderr=subprocess.STDOUT, start_new_session=True)
        # Fase 1: carga + calentamiento (hasta --carga s). Fase 2: la entrada (hasta --tiempo s).
        marca = salida / "listo"
        inicio_entrada = None
        vencido = False
        while True:
            codigo = hijo.poll()
            if codigo is not None:
                break
            ahora = time.monotonic()
            if inicio_entrada is None and marca.exists():
                inicio_entrada = ahora
            limite = (inicio_entrada + a.tiempo) if inicio_entrada is not None else (t0 + a.carga)
            if ahora > limite:
                os.killpg(hijo.pid, signal.SIGKILL)
                codigo = hijo.wait()
                vencido = True
                break
            time.sleep(0.1)
    segundos = time.monotonic() - t0
    if not marca.exists():
        # Murió o venció ANTES de terminar de cargar: no es un desenlace de la entrada.
        fase = "carga"
    else:
        fase = "entrada"
    despues = _eventos()
    oom = despues.get("oom_kill", 0) - antes.get("oom_kill", 0)

    estado = {}
    if marca.exists():
        try:
            estado.update(json.loads(marca.read_text(encoding="utf-8")))
        except ValueError:
            pass
    if (salida / "estado.json").exists():
        try:
            estado.update(json.loads((salida / "estado.json").read_text(encoding="utf-8")))
        except ValueError:
            pass
    if fase == "carga":
        desenlace = "fallo_carga"
    elif vencido:
        desenlace = "timeout"
    elif oom > 0:
        desenlace = "oom"
    elif codigo == 0 and estado.get("estado") == "ok":
        desenlace = "ok"
    elif codigo == 3 and estado.get("estado") == "error":
        desenlace = "error"
    else:
        desenlace = "crash"

    pico = _leer("memory.peak").strip()
    resultado = {
        "motor": a.motor,
        "entrada": Path(a.entrada).name,
        "desenlace": desenlace,
        "codigo": codigo,
        "senal": -codigo if codigo < 0 else None,
        "oom_kills": oom,
        "segundos": round(segundos, 2),
        "s_entrada": round(time.monotonic() - inicio_entrada, 2) if inicio_entrada else None,
        "pico_mb": round(int(pico) / 2**20, 1) if pico.isdigit() else None,
        **{k: v for k, v in estado.items() if k != "estado"},
    }
    (salida / "resultado.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    print(json.dumps(resultado, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

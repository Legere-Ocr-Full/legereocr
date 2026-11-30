"""Cliente (entorno de Legere, sin torch) del servidor de TableFormer: objeto con el contrato ``rejilla(recorte_bgr)`` de
``EstructuraSLANet``, para enchufarlo en ``ExtractorTablas._estructura`` sin tocar el resto del módulo de tablas."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import otsl as m_otsl  # noqa: E402


class EstructuraTableFormer:
    def __init__(self, modo: str = "fast", python: str | None = None, hilos: int = 8):
        python = python or os.environ["TF_PYTHON"]            # python del venv de Docling
        self._tmp = Path(tempfile.mkdtemp(prefix="tf_cli_"))
        self.proc = subprocess.Popen([python, "-I", "-X", "utf8", str(AQUI / "servidor_tf.py"), "--modo", modo,
                                      "--hilos", str(hilos)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        primera = json.loads(self.proc.stdout.readline())
        assert primera.get("listo"), primera
        self.llamadas = 0
        self.segundos = 0.0
        self.ultimo: dict = {}

    def rejilla(self, recorte_bgr):
        ruta = self._tmp / "r.png"
        cv2.imencode(".png", recorte_bgr)[1].tofile(str(ruta))
        self.proc.stdin.write(json.dumps({"png": str(ruta)}) + "\n")
        self.proc.stdin.flush()
        r = json.loads(self.proc.stdout.readline())
        if "error" in r:
            raise RuntimeError(r["error"])
        self.llamadas += 1
        self.segundos += r["s"]
        self.ultimo = r
        h, w = recorte_bgr.shape[:2]
        return m_otsl.a_rejilla(r["otsl"], r["cajas"], w, h)

    def cerrar(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()

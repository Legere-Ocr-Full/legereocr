"""Utilidades comunes de los corredores de la competencia (banco de salidas).

Contrato de salida: ``<SALIDAS_COMP>/<motor>/<pagina>/<tipo>.<ext>`` + ``meta.json``.
Variables de entorno (sin valor por defecto con ruta interna): ``SALIDAS_COMP`` (raiz de salida) y
``SALIDAS_ENTRADAS`` (carpeta con las paginas de entrada: png/jpg/pdf).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

TIPOS = {"markdown": "md", "word": "docx", "excel": "xlsx", "html": "html",
         "pdf_buscable": "pdf", "hocr": "hocr", "alto": "xml", "texto": "txt"}


def _env(nombre: str) -> Path:
    v = os.environ.get(nombre)
    if not v:
        sys.exit(f"Falta la variable de entorno {nombre}")
    return Path(v)


def raiz_salida() -> Path:
    return _env("SALIDAS_COMP")


def entradas(ids: list[str] | None = None) -> list[tuple[str, Path]]:
    """Paginas de entrada como (id, ruta). Con ``SALIDAS_MANIFIESTO`` (manifiesto.json del banco) salen sus ids; si no,
    las imagenes/PDF de ``SALIDAS_ENTRADAS`` con el nombre sin extension como id."""
    man = os.environ.get("SALIDAS_MANIFIESTO")
    if man:
        lista = [(p["id"], Path(p["imagen"])) for p in json.loads(Path(man).read_text(encoding="utf-8"))]
    else:
        carpeta = _env("SALIDAS_ENTRADAS")
        ext = {".png", ".jpg", ".jpeg", ".pdf", ".tif", ".tiff"}
        lista = [(p.stem, p) for p in sorted(carpeta.iterdir()) if p.suffix.lower() in ext]
    lista = [(i, p) for i, p in lista if not ids or i in ids]
    return lista[::-1] if os.environ.get("SALIDAS_ORDEN") == "inverso" else lista


def carpeta_pagina(motor: str, pagina: str) -> Path:
    d = raiz_salida() / motor / pagina
    d.mkdir(parents=True, exist_ok=True)
    return d


def escribir_meta(carpeta_motor: str, pagina: str, **kw) -> None:
    d = carpeta_pagina(carpeta_motor, pagina)
    (d / "meta.json").write_text(json.dumps(kw, ensure_ascii=False, indent=1), encoding="utf-8")


class PicoRam:
    """Muestrea el RSS del proceso y sus hijos (GB al final en ``pico``)."""

    def __init__(self):
        import psutil
        self.p = psutil.Process()
        self.pico = 0
        self._fin = threading.Event()
        self._t = threading.Thread(target=self._bucle, daemon=True)

    def _bucle(self):
        while not self._fin.is_set():
            try:
                r = self.p.memory_info().rss
                for h in self.p.children(recursive=True):
                    try:
                        r += h.memory_info().rss
                    except Exception:
                        pass
                self.pico = max(self.pico, r)
            except Exception:
                pass
            self._fin.wait(0.2)

    def reiniciar(self):
        self.pico = 0

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._fin.set()
        self._t.join()

    @property
    def gb(self) -> float:
        return round(self.pico / 2**30, 2)


def wsl(cmd: str, timeout: int = 1800) -> tuple[int, str]:
    """Corre ``cmd`` en el WSL aislado (Ubuntu); devuelve (codigo, salida)."""
    import subprocess
    exe = os.environ.get("WSL_EXE") or r"C:\Program Files\WSL\wsl.exe"
    p = subprocess.run([exe, "-d", "Ubuntu", "--", "bash", "-c", cmd], capture_output=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr).decode("utf-8", "replace").replace("\x00", "")


def a_wsl(p: Path) -> str:
    s = str(Path(p).resolve()).replace("\\", "/")
    return "/mnt/" + s[0].lower() + s[2:]


def paginas_png(pid: str, ruta: Path, tmp: Path, dpi: int = 300) -> list[tuple[str, Path]]:
    """Lista (id_pagina, imagen) con nombre ASCII en ``tmp``. Un PDF se rasteriza con pdfium (una pagina por PNG)."""
    import shutil
    if ruta.suffix.lower() != ".pdf":
        d = tmp / f"{pid}{ruta.suffix.lower()}"
        shutil.copyfile(ruta, d)
        return [(pid, d)]
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(ruta))
    n = len(doc)
    out = []
    for i in range(n):
        p = pid if n == 1 else f"{pid}_p{i + 1:02d}"
        d = tmp / f"{p}.png"
        doc[i].render(scale=dpi / 72).to_pil().save(d)
        out.append((p, d))
    return out


def ya_hecha(carpeta_motor: str, pagina: str) -> bool:
    """True si la pagina ya tiene meta.json sin error (permite reanudar una corrida cortada)."""
    m = raiz_salida() / carpeta_motor / pagina / "meta.json"
    try:
        return m.is_file() and "error" not in json.loads(m.read_text(encoding="utf-8"))
    except Exception:
        return False

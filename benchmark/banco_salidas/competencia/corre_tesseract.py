"""Tesseract 5 (WSL) -> pdf buscable, hOCR, ALTO, texto por pagina. Correr con el python del repo (tiene pypdfium2)."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402

MOTOR = "tesseract"


def main() -> None:
    ids = sys.argv[1:] or None
    rc, ver = comun.wsl("tesseract --version 2>&1 | head -1")
    ver = ver.strip()
    with tempfile.TemporaryDirectory(prefix="tess_") as t:
        tmp = Path(t)
        for pid0, ruta in comun.entradas(ids):
            for pid, png in comun.paginas_png(pid0, ruta, tmp):
                if comun.ya_hecha(MOTOR, pid):
                    continue
                dest = comun.carpeta_pagina(MOTOR, pid)
                wd = f"/tmp/tess_{pid}"
                cmd = (f"rm -rf {wd}; mkdir -p {wd}; cp '{comun.a_wsl(png)}' {wd}/in.png; cd {wd}; "
                       f"/usr/bin/time -f 'SEG=%e RAMKB=%M' tesseract in.png out -l eng+spa pdf hocr alto txt 2>&1 | tail -2")
                rc, salida = comun.wsl(cmd)
                seg = ram = None
                for lin in salida.splitlines():
                    if lin.startswith("SEG="):
                        seg = float(lin.split()[0][4:])
                        ram = round(int(lin.split()[1][6:]) / 2**20, 2)
                gen = {}
                for tipo, src in (("pdf_buscable", "out.pdf"), ("hocr", "out.hocr"), ("alto", "out.xml"), ("texto", "out.txt")):
                    ext = comun.TIPOS[tipo]
                    rc2, _ = comun.wsl(f"cp {wd}/{src} '{comun.a_wsl(dest)}/{tipo}.{ext}'")
                    if (dest / f"{tipo}.{ext}").exists():
                        gen[tipo] = (dest / f"{tipo}.{ext}").stat().st_size
                comun.wsl(f"rm -rf {wd}")
                comun.escribir_meta(MOTOR, pid, motor="Tesseract", version=ver,
                                    comando="tesseract in.png out -l eng+spa pdf hocr alto txt",
                                    segundos=seg, ram_pico_gb=ram, generados=gen)
                print(pid, seg, ram, list(gen), flush=True)


if __name__ == "__main__":
    main()

"""ocrmypdf (WSL, venv propio) -> pdf_buscable (PDF/A) por pagina; ademas --force-ocr sobre los PDF de entrada.

Correr con el python del repo (pypdfium2 para rasterizar los PDF).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun  # noqa: E402

VENV = "~/venv_ocrmypdf/bin/ocrmypdf"


def correr(motor: str, pid: str, entrada: Path, extra: str, comando: str) -> None:
    if comun.ya_hecha(motor, pid):
        return
    dest = comun.carpeta_pagina(motor, pid)
    wd = f"/tmp/ocrmypdf_{motor}_{pid}"
    cmd = (f"rm -rf {wd}; mkdir -p {wd}; cp '{comun.a_wsl(entrada)}' {wd}/in{entrada.suffix}; cd {wd}; "
           f"/usr/bin/time -f 'SEG=%e RAMKB=%M' {VENV} -l eng+spa --output-type pdfa --jobs 2 {extra} in{entrada.suffix} out.pdf 2>&1 | tail -4; "
           f"cp out.pdf '{comun.a_wsl(dest)}/pdf_buscable.pdf'")
    rc, salida = comun.wsl(cmd)
    seg = ram = None
    for lin in salida.splitlines():
        if lin.startswith("SEG="):
            seg = float(lin.split()[0][4:])
            ram = round(int(lin.split()[1][6:]) / 2**20, 2)
    comun.wsl(f"rm -rf {wd}")
    ok = (dest / "pdf_buscable.pdf").exists()
    meta = dict(motor="ocrmypdf", version="16.10.4 (tesseract 5.3.4, ghostscript 10.02.1)", comando=comando,
                segundos=seg, ram_pico_gb=ram, generados={"pdf_buscable": (dest / "pdf_buscable.pdf").stat().st_size} if ok else {})
    if not ok:
        meta["error"] = salida[-300:]
    comun.escribir_meta(motor, pid, **meta)
    print(motor, pid, seg, ram, ok, flush=True)


def main() -> None:
    ids = sys.argv[1:] or None
    with tempfile.TemporaryDirectory(prefix="ocrmypdf_") as t:
        for pid0, ruta in comun.entradas(ids):
            for pid, png in comun.paginas_png(pid0, ruta, Path(t), dpi=300):
                correr("ocrmypdf", pid, png, "--image-dpi 300",
                       "ocrmypdf -l eng+spa --output-type pdfa --image-dpi 300 in.png out.pdf")
            if ruta.suffix.lower() == ".pdf":
                correr("ocrmypdf_forceocr", pid0, ruta, "--force-ocr",
                       "ocrmypdf -l eng+spa --output-type pdfa --force-ocr in.pdf out.pdf")


if __name__ == "__main__":
    main()

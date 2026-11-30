r"""Paneles original | antes | después del PDF transcrito y del Word de unas fotos (revisión visual).

``antes`` = una copia del paquete en otra carpeta (``--antes``, p. ej. ``git archive <rama> legereocr | tar -x -C X``)
con ``LEGERE_FOTO_FONDO_COLOR=0``; ``después`` = este repo con el entorno por defecto.

    python -I -X utf8 benchmark/fotos/paneles_foto.py --banco b.json --ids sd_03,sd_11 --antes CARPETA --salida V

Variables de entorno (sin valor por defecto con rutas): LEGERE_MODELOS, LEGERE_WSL (wsl.exe; el Word se convierte con
LibreOffice en esa distribución). Cada panel se guarda como ``<id>_transcrito.png`` y ``<id>_word.png``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium

RAIZ = Path(__file__).resolve().parents[2]
WSL = os.environ.get("LEGERE_WSL") or sys.exit("Falta LEGERE_WSL (ruta de wsl.exe).")
DISTRO = os.environ.get("LEGERE_WSL_DISTRO", "Ubuntu")


def correr(args, env_extra, cwd, paquete):
    env = dict(os.environ)
    env.update(env_extra)
    env["PYTHONPATH"] = str(paquete)
    p = subprocess.run([sys.executable, "-X", "utf8", "-m", "legereocr.cli"] + args, cwd=cwd, env=env,
                       capture_output=True, timeout=1500)
    if p.returncode:
        print("ERR", p.stderr.decode("utf8", "replace")[-300:])


def tam(img, h):
    return cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)


def borde(img):
    return cv2.copyMakeBorder(img, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(120, 120, 120))


def word_a_png(carpeta: Path, nombre: str):
    wd = str(carpeta.resolve()).replace("\\", "/")
    wd = "/mnt/" + wd[0].lower() + wd[2:]
    subprocess.run([WSL, "-d", DISTRO, "--", "bash", "-lc",
                    f"cd '{wd}' && timeout 170 soffice --headless --convert-to pdf --outdir /tmp/lo_{nombre} w.docx "
                    f">/dev/null 2>&1; cp /tmp/lo_{nombre}/w.pdf w_lo.pdf"], timeout=600, capture_output=True)
    doc = pdfium.PdfDocument(str(carpeta / "w_lo.pdf"))
    return tam(doc[0].render(scale=1.3).to_numpy()[..., :3][..., ::-1].copy(), 900)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--antes", help="carpeta con el paquete legereocr de antes (sin ella, este repo con --env-antes)")
    ap.add_argument("--env-antes", default="LEGERE_FOTO_FONDO_COLOR=0", help="K=V,K=V del entorno de «antes»")
    ap.add_argument("--env-despues", default="", help="K=V,K=V del entorno de «después»")
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    banco = {i["id"]: i["img"] for i in json.loads(Path(a.banco).read_text(encoding="utf-8"))}
    out = Path(a.salida)
    def _env(t):
        return dict(kv.split("=", 1) for kv in t.split(",") if kv)
    variantes = {"antes": (_env(a.env_antes), Path(a.antes) if a.antes else RAIZ),
                 "despues": (_env(a.env_despues), RAIZ)}
    for i in a.ids.split(","):
        orig = cv2.imdecode(np.fromfile(banco[i], np.uint8), 1)
        cols_t, cols_w = [tam(orig, 900)], [tam(orig, 900)]
        for v, (env, paquete) in variantes.items():
            d = out / "trab" / i.replace("|", "_") / v
            d.mkdir(parents=True, exist_ok=True)
            correr(["pdf", banco[i], "--transcribed", "-o", str(d / "t.pdf")], env, paquete, paquete)
            doc = pdfium.PdfDocument(str(d / "t.pdf"))
            cols_t.append(tam(doc[0].render(scale=1.5).to_numpy()[..., :3][..., ::-1].copy(), 900))
            correr(["docx", banco[i], "-o", str(d / "w.docx")], env, paquete, paquete)
            try:
                cols_w.append(word_a_png(d, f"{i.replace('|', '_')}_{v}"))
            except Exception as ex:
                print("sin word", i, v, ex)
                cols_w.append(np.full((900, 640, 3), 255, np.uint8))
        for nom, cols in (("transcrito", cols_t), ("word", cols_w)):
            cv2.imwrite(str(out / f"{i.replace('|', '_')}_{nom}.png"), np.hstack([borde(c) for c in cols]))
        print(i, "ok", flush=True)


if __name__ == "__main__":
    main()

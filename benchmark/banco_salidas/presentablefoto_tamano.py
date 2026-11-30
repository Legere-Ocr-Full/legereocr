"""Tamaño (con y sin ``--mrc``) y tiempo del PDF presentable con la vista de fotos (``LEGERE_VISTA_FOTO``) encendida y apagada.

Uso:  python -I -X utf8 benchmark/banco_salidas/presentablefoto_tamano.py --lista L.txt --trabajo DIR --salida R.json
Corre en un solo proceso, intercalando apagada/encendida por imagen. ``LEGERE_MODELOS`` apunta a los modelos.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lista", required=True)
    ap.add_argument("--trabajo", required=True)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    from legereocr import Legere
    trabajo = Path(a.trabajo)
    trabajo.mkdir(parents=True, exist_ok=True)
    rutas = [ln.strip() for ln in Path(a.lista).read_text(encoding="utf-8").splitlines() if ln.strip()]
    res = []
    with Legere() as lg:
        for i, ruta in enumerate(rutas):
            fila = {"id": Path(ruta).stem}
            for mrc in (False, True):
                for vista in ((False, True) if i % 2 == 0 else (True, False)):
                    os.environ["LEGERE_VISTA_FOTO"] = "1" if vista else "0"
                    destino = trabajo / "p.pdf"
                    t = time.perf_counter()
                    lg.pdf_buscable(ruta, destino, modo="presentable", mrc_lite=mrc)
                    dt = time.perf_counter() - t
                    etiqueta = ("mrc_" if mrc else "") + ("nuevo" if vista else "hoy")
                    datos = destino.read_bytes()
                    fila[etiqueta + "_kb"] = round(len(datos) / 1024, 1)
                    fila[etiqueta + "_s"] = round(dt, 2)
                    fila[etiqueta + "_sha"] = hashlib.sha256(datos).hexdigest()[:12]
            res.append(fila)
            print(json.dumps(fila), flush=True)
            Path(a.salida).write_text(json.dumps(res, indent=1), encoding="utf-8")
    os.environ.pop("LEGERE_VISTA_FOTO", None)


if __name__ == "__main__":
    main()

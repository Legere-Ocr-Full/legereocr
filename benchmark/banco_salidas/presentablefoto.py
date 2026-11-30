"""Compuerta de la vista de fotos del PDF presentable: hoy (imagen corregida del OCR) contra nuevo (``pre.vista``).

Por cada imagen corre el OCR dos veces, intercalado (``vista=False`` y ``vista=True``), y mide:
documento idéntico (texto, cajas, confianzas), imagen idéntica píxel a píxel, fracción de píxeles de las cajas de
texto que cambian (debe ser 0: ni texto aclarado ni perdido) y tiempos. Guarda paneles original | hoy | nuevo.

Uso:  python -I -X utf8 benchmark/banco_salidas/presentablefoto.py --lista L.txt --salida SALIDA.json [--paneles DIR]
``L.txt``: una ruta de imagen por línea (relativas al cwd o absolutas). ``LEGERE_MODELOS`` apunta a los modelos.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


# la detección del cuadrilátero de la foto NO es determinista de una corrida a otra (con o sin vista: dos corridas iguales
# difieren en décimas de px); no afecta a la imagen ni al texto
_NO_DETERMINISTAS = {"foto_esquinas", "foto_perspectiva", "foto_ocupacion"}


def _sin_tiempos(o):
    if isinstance(o, dict):
        return {k: _sin_tiempos(v) for k, v in o.items()
                if "tiempo" not in k and "_ms" not in k and not k.startswith("ms_") and k not in _NO_DETERMINISTAS}
    if isinstance(o, (list, tuple)):
        return [_sin_tiempos(v) for v in o]
    return o


def _firma(pagina) -> str:
    d = dataclasses.asdict(pagina)
    return json.dumps(_sin_tiempos(d), sort_keys=True, default=str)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lista", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--paneles")
    a = ap.parse_args()
    from legereocr import Legere, ingesta
    rutas = [ln.strip() for ln in Path(a.lista).read_text(encoding="utf-8").splitlines() if ln.strip()]
    paneles = Path(a.paneles) if a.paneles else None
    if paneles:
        paneles.mkdir(parents=True, exist_ok=True)
    res = []
    with Legere() as lg:
        for i, ruta in enumerate(rutas):
            fila = {"id": Path(ruta).stem}
            salidas, tiempos = {}, {}
            for vista in ((False, True) if i % 2 == 0 else (True, False)):
                cruda = next(iter(ingesta.iterar_paginas(ruta)))
                original = cruda.imagen.copy() if vista is False else None
                t = time.perf_counter()
                pagina, img = lg._procesar_pagina(cruda, devolver_imagen=True, vista=vista)
                tiempos[vista] = time.perf_counter() - t
                salidas[vista] = (pagina, img, original)
            (p0, i0, orig), (p1, i1, _) = salidas[False], salidas[True]
            fila["foto"] = bool((p0.diagnostico or {}).get("foto_correccion"))
            fila["documento_identico"] = _firma(p0) == _firma(p1)
            fila["misma_forma"] = bool(i0 is not None and i1 is not None and i0.shape == i1.shape)
            fila["imagen_identica"] = bool(fila["misma_forma"] and np.array_equal(i0, i1))
            fila["t_hoy_s"], fila["t_nuevo_s"] = round(tiempos[False], 2), round(tiempos[True], 2)
            if fila["misma_forma"] and not fila["imagen_identica"]:
                d = np.abs(i0.astype(np.int16) - i1.astype(np.int16)).max(axis=-1) if i0.ndim == 3 else np.abs(
                    i0.astype(np.int16) - i1.astype(np.int16))
                tot = cambia = 0
                for ln in p0.lineas:
                    if not ln.texto.strip():
                        continue
                    x0, y0, x1, y1 = (int(v) for v in ln.caja)
                    m = max(2, int(0.004 * max(i0.shape[:2])))      # margen de la pluma del borde
                    sub = d[max(0, y0 + m):y1 - m, max(0, x0 + m):x1 - m]
                    tot += sub.size
                    cambia += int((sub > 2).sum())
                fila["pct_px_caja_cambiados"] = round(100.0 * cambia / max(tot, 1), 4)
                fila["pct_px_cambiados"] = round(100.0 * float((d > 2).mean()), 2)
            if paneles and orig is not None and i0 is not None and fila["misma_forma"] and (fila["foto"] or i % 5 == 0):
                h = 700
                def red(x):
                    x = x if x.ndim == 3 else cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)
                    return cv2.resize(x, (max(1, int(x.shape[1] * h / x.shape[0])), h), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(paneles / f"{fila['id']}.jpg"), np.hstack([red(orig), red(i0), red(i1)]),
                            [cv2.IMWRITE_JPEG_QUALITY, 85])
            res.append(fila)
            print(json.dumps(fila), flush=True)
            Path(a.salida).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

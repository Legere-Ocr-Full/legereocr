"""Mide, por tabla y en UNA sola pasada de OCR, varias variantes de estructura/consenso (oraculo y selector).

Variantes: ``s_c`` (SLANet-plus + consenso, defecto), ``s_n`` (SLANet-plus sin consenso), ``x_c`` (SLANeXt +
consenso), ``x_n`` (SLANeXt sin consenso). Guarda TEDS, TEDS-struct, dims, dudosa y las senales de la imagen.
Uso: python -I -X utf8 variantes_por_tabla.py --particion desarrollo|prueba --max N --salida r.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
MODELOS = Path(__file__).resolve().parents[3] / "modelos"
MUESTRAS = Path(os.path.join((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")), "muestras"))
VARIANTES = {"s_c": ("slanet", "1"), "s_n": ("slanet", "0"), "x_c": ("xl", "1"), "x_n": ("xl", "0")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bancos", nargs="+", default=["fintabnet", "pubtabnet", "pubtabnet_escaneo", "tabrecset"])
    ap.add_argument("--particion", default="prueba")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--variantes", nargs="+", default=list(VARIANTES))
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    import cv2
    import numpy as np
    from medir_externos import _margen, html_de_tabla
    from teds import teds
    import legereocr.tablas as mod_tablas
    from legereocr import ingesta
    from legereocr.api import Legere
    from legereocr.tablas.fondo import fondo_de_papel
    import legereocr.api as _api
    _api.decidir_orientacion = lambda *args, **kw: (0, {})
    ocr = Legere(perfil="maximo", modelos_dir=MODELOS)
    hechos = set()
    if a.salida.exists():
        hechos = {(r["banco"], r["id"]) for r in map(json.loads, a.salida.read_text(encoding="utf-8").splitlines())}
    tmp = Path(tempfile.mkdtemp(prefix="vpt_"))
    with a.salida.open("a", encoding="utf-8") as fh:
        for banco in a.bancos:
            carpeta = MUESTRAS / banco
            items = [json.loads(x) for x in (carpeta / "gt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            items = [i for i in items if i["particion"] == a.particion]
            if a.max:
                items = items[: a.max]
            for it in items:
                if (banco, it["id"]) in hechos:
                    continue
                img = cv2.imdecode(np.fromfile(str(carpeta / (it["id"] + ".png")), np.uint8), cv2.IMREAD_COLOR)
                if max(img.shape[:2]) < 1100:
                    img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                con_margen, pad = _margen(img)
                ruta = tmp / "t.png"
                cv2.imencode(".png", con_margen)[1].tofile(str(ruta))
                reg = {"banco": banco, "id": it["id"], "particion": it["particion"], "v": {}}
                try:
                    cruda = next(iter(ingesta.iterar_paginas(ruta)))
                    pagina, imagen = ocr._procesar_pagina(cruda, devolver_imagen=True)
                    hi, wi = imagen.shape[:2]
                    sy, sx = hi / con_margen.shape[0], wi / con_margen.shape[1]
                    h0, w0 = img.shape[:2]
                    caja = (pad * sx, pad * sy, (pad + w0) * sx, (pad + h0) * sy)
                    reg["fondo"] = fondo_de_papel(imagen[int(caja[1]):int(caja[3]), int(caja[0]):int(caja[2])])
                    reg["diag"] = {k: v for k, v in (pagina.diagnostico or {}).items() if isinstance(v, (int, float, bool))}
                    reg["n_palabras"] = sum(len(l.palabras) for l in pagina.lineas)
                    for nombre in a.variantes:
                        est, cons = VARIANTES[nombre]
                        os.environ["LEGERE_TABLAS_ESTRUCTURA"] = est
                        os.environ["LEGERE_TABLAS_CONSENSO"] = cons
                        t0 = time.perf_counter()
                        t = mod_tablas.extraer_tabla_en_region(pagina, imagen, caja, modelos_dir=MODELOS)
                        if t is None:
                            reg["v"][nombre] = {"teds": 0.0, "teds_struct": 0.0}
                            continue
                        h = html_de_tabla(t)
                        reg["v"][nombre] = {"teds": teds(h, it["html"]), "teds_struct": teds(h, it["html"], True),
                                            "dims": [t.n_filas, t.n_columnas], "dudosa": bool(t.dudosa),
                                            "consenso": (t.verificacion or {}).get("consenso"),
                                            "estruct": str((t.verificacion or {}).get("estructura", ""))[:40],
                                            "s": round(time.perf_counter() - t0, 2), "html": h}
                except Exception as e:
                    reg["error"] = f"{type(e).__name__}: {e}"[:200]
                reg["html_gt"] = it["html"]
                fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                fh.flush()
                print(banco, it["id"][:30], {k: round(v["teds"], 3) for k, v in reg["v"].items()}, flush=True)


if __name__ == "__main__":
    main()

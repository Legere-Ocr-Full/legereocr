"""Captura, por tabla de los bancos recortados (FinTabNet, PubTabNet, escaneo, TabRecSet), las salidas de SLANet y de las
líneas SIN aplicar el consenso, para re-puntuar compuertas sin correr los modelos (ver ``consenso_replay_bancos.py``).

    LEGERE_MUESTRAS=<carpeta de preparar.py> LEGERE_TP_CAP2=<salida> python -I -X utf8 consenso_captura_bancos.py
Estructura en su defecto (``auto``). Pico de RAM bajo ``benchmark/con_tope.py --gb 8``.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
MODELOS = Path(os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
MUESTRAS = Path(os.environ["LEGERE_MUESTRAS"]) if os.environ.get("LEGERE_MUESTRAS") else None
SALIDA = Path(os.environ["LEGERE_TP_CAP2"]) if os.environ.get("LEGERE_TP_CAP2") else None
BANCOS = ["fintabnet", "pubtabnet", "pubtabnet_escaneo", "tabrecset"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bancos", nargs="+", default=BANCOS)
    ap.add_argument("--dev", type=int, default=30)
    ap.add_argument("--prueba", type=int, default=60)
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    SALIDA.mkdir(parents=True, exist_ok=True)
    import cv2
    import numpy as np
    from medir_externos import _margen
    import legereocr.tablas as mod_tablas
    from legereocr import ingesta
    from legereocr.api import Legere
    from legereocr.tablas.fondo import fondo_de_papel
    from legereocr.salidas.estructura_tabla import construir_tablas
    import legereocr.api as _api
    _api.decidir_orientacion = lambda *args, **kw: (0, {})
    cap: dict = {}

    def diferido(tablas, lineas, imagen):
        palabras = [p for li in lineas or [] for p in li.palabras if p.texto.strip()]
        cap["x"] = (copy.deepcopy(tablas), construir_tablas(imagen, palabras), palabras)
        return tablas

    mod_tablas.ExtractorTablas._aplicar_consenso = staticmethod(diferido)
    ocr = Legere(perfil="maximo", modelos_dir=MODELOS)
    tmp = Path(tempfile.mkdtemp(prefix="cb_"))
    for banco in a.bancos:
        carpeta = MUESTRAS / banco
        items = [json.loads(x) for x in (carpeta / "gt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        sel = [i for i in items if i["particion"] == "desarrollo"][: a.dev] + \
              [i for i in items if i["particion"] == "prueba"][: a.prueba]
        for it in sel:
            dest = SALIDA / f"{banco}__{it['id']}.pkl"
            if dest.exists():
                continue
            img = cv2.imdecode(np.fromfile(str(carpeta / (it["id"] + ".png")), np.uint8), cv2.IMREAD_COLOR)
            if max(img.shape[:2]) < 1100:
                img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            con_margen, pad = _margen(img)
            ruta = tmp / "t.png"
            cv2.imencode(".png", con_margen)[1].tofile(str(ruta))
            reg = {"banco": banco, "id": it["id"], "particion": it["particion"], "html_gt": it["html"]}
            cap.clear()
            try:
                cruda = next(iter(ingesta.iterar_paginas(ruta)))
                pagina, imagen = ocr._procesar_pagina(cruda, devolver_imagen=True)
                hi, wi = imagen.shape[:2]
                sy, sx = hi / con_margen.shape[0], wi / con_margen.shape[1]
                h0, w0 = img.shape[:2]
                caja = (pad * sx, pad * sy, (pad + w0) * sx, (pad + h0) * sy)
                reg["caja"] = caja
                reg["fondo"] = fondo_de_papel(imagen[int(caja[1]):int(caja[3]), int(caja[0]):int(caja[2])])
                t = mod_tablas.extraer_tabla_en_region(pagina, imagen, caja, modelos_dir=MODELOS)
                if "x" in cap:
                    reg["slanet"], reg["visuales"], reg["palabras"] = cap["x"]
                reg["ok"] = t is not None
            except Exception as e:  # noqa: BLE001
                reg["error"] = f"{type(e).__name__}: {e}"[:200]
            with open(dest, "wb") as fh:
                pickle.dump(reg, fh)
            print(banco, it["id"][:24], reg.get("error", "ok"), flush=True)


if __name__ == "__main__":
    main()

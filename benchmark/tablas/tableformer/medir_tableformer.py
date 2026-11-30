"""Mide TEDS / TEDS-struct de Legere con la estructura de TableFormer (fase 1).

Igual que ``benchmark/tablas/externos/medir_externos.py --modo region --escala auto``, pero con ``--estructura``:

* ``defecto``: el módulo de tablas tal cual (perfil ``--perfil``, estructura ``auto``).
* ``tf``: la rejilla la da TableFormer (``--modo-tf``) en un proceso aparte con torch (``servidor_tf.py``, ``TF_PYTHON`` =
  python del venv de Docling) enchufado como ``_estructura`` del extractor; todo lo demás (OCR de Legere, llenado de
  celdas por geometría, bandas, líneas reales + consenso, aritmética) queda igual.

    LEGERE_MUESTRAS=... LEGERE_MODELOS=... python -I -X utf8 medir_tableformer.py --estructura tf \\
        --salida r.jsonl
Bajo ``benchmark/con_tope.py --gb 8``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "tablas" / "externos"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

MODELOS = Path(os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
BANCOS = ["fintabnet", "pubtabnet", "pubtabnet_escaneo", "tabrecset"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bancos", nargs="+", default=BANCOS)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--perfil", default="maximo")
    ap.add_argument("--estructura", choices=["defecto", "tf", "onnx"], default="defecto",
                    help="onnx = la integracion real (LEGERE_TABLAS_ESTRUCTURA=tableformer, sin torch); tf = proceso torch de la fase 1")
    ap.add_argument("--modo-tf", choices=["fast", "accurate"], default="fast")
    ap.add_argument("--sin-consenso", action="store_true", help="LEGERE_TABLAS_CONSENSO=0")
    ap.add_argument("--muestras", type=Path, default=None)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--etiqueta", default="")
    ap.add_argument("--tf-dir", type=Path, default=None, help="carpeta de los ONNX de TableFormer (LEGERE_TF_MODELOS)")
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    if a.sin_consenso:
        os.environ["LEGERE_TABLAS_CONSENSO"] = "0"
    if a.estructura == "tf":
        os.environ["LEGERE_TABLAS_ESTRUCTURA"] = "slanet"       # el camino que sustituimos
    if a.estructura == "onnx":
        os.environ["LEGERE_TABLAS_ESTRUCTURA"] = "tableformer"
        if a.tf_dir:
            os.environ["LEGERE_TF_MODELOS"] = str(a.tf_dir)
    muestras = a.muestras or Path(os.environ["LEGERE_MUESTRAS"])

    import cv2
    import numpy as np
    from teds import teds
    from medir_externos import _DIAG_SELECTOR, _margen, _num, html_de_tabla
    import legereocr
    import legereocr.tablas as mod_tablas
    from legereocr import ingesta
    from legereocr.api import Legere
    print("legereocr:", Path(legereocr.__file__).resolve().parents[1].name, flush=True)

    import legereocr.api as _api
    _api.decidir_orientacion = lambda *args, **kw: (0, {})

    cliente = None
    if a.estructura == "tf":
        from cliente_tf import EstructuraTableFormer
        cliente = EstructuraTableFormer(a.modo_tf)
        orig_init = mod_tablas.ExtractorTablas.__init__

        def _init(self, *args, **kw):
            orig_init(self, *args, **kw)
            self._estructura = cliente          # contrato: .rejilla(recorte_bgr) -> RejillaTabla

        mod_tablas.ExtractorTablas.__init__ = _init

    ocr = Legere(perfil=a.perfil, modelos_dir=MODELOS)
    hechos = set()
    if a.salida.exists():
        for linea in a.salida.read_text(encoding="utf-8").splitlines():
            r = json.loads(linea)
            hechos.add((r["banco"], r["id"]))
    tmp = Path(tempfile.mkdtemp(prefix="tf_tabla_"))
    with a.salida.open("a", encoding="utf-8") as fh:
        for banco in a.bancos:
            carpeta = muestras / banco
            items = [json.loads(x) for x in (carpeta / "gt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            items = [i for i in items if i["particion"] == "prueba"][: a.n]
            for it in items:
                if (banco, it["id"]) in hechos:
                    continue
                img = cv2.imdecode(np.fromfile(str(carpeta / (it["id"] + ".png")), np.uint8), cv2.IMREAD_COLOR)
                ruta = tmp / "t.png"
                if max(img.shape[:2]) < 1100:
                    img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                con_margen, pad = _margen(img)
                cv2.imencode(".png", con_margen)[1].tofile(str(ruta))
                reg = {"modo": "region", "estructura": a.estructura, "banco": banco, "id": it["id"],
                       "particion": it["particion"], "meta": it.get("meta", {}), "etiqueta": a.etiqueta}
                t0 = time.perf_counter()
                tablas = []
                try:
                    cruda = next(iter(ingesta.iterar_paginas(ruta)))
                    pagina, imagen = ocr._procesar_pagina(cruda, devolver_imagen=True)
                    reg["diag"] = {k: _num(v) for k, v in (pagina.diagnostico or {}).items()
                                   if k in _DIAG_SELECTOR and _num(v) is not None}
                    hi, wi = imagen.shape[:2]
                    sy, sx = hi / con_margen.shape[0], wi / con_margen.shape[1]
                    h0, w0 = img.shape[:2]
                    caja = (pad * sx, pad * sy, (pad + w0) * sx, (pad + h0) * sy)
                    t1 = mod_tablas.extraer_tabla_en_region(pagina, imagen, caja, modelos_dir=MODELOS, perfil=ocr._perfil)
                    tablas = [t1] if t1 is not None else []
                except Exception as e:                      # un fallo no tumba la corrida
                    reg["error"] = f"{type(e).__name__}: {e}"[:200]
                if tablas:
                    t = tablas[0]
                    h = html_de_tabla(t)
                    reg.update(detectada=True, n_tablas=1, dudosa=bool(t.dudosa), motivo=t.motivo_dudosa,
                               consenso=(t.verificacion or {}).get("consenso"),
                               estructura_usada=(t.verificacion or {}).get("estructura"),
                               dims=[t.n_filas, t.n_columnas],
                               teds=teds(h, it["html"]), teds_struct=teds(h, it["html"], True), html_pred=h)
                else:
                    reg.update(detectada=False, teds=0.0, teds_struct=0.0)
                reg["s"] = round(time.perf_counter() - t0, 2)
                reg["html_gt"] = it["html"]
                fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                fh.flush()
                print(banco, it["id"][:30], f"TEDS={reg['teds']:.3f} S={reg['teds_struct']:.3f}", f"{reg['s']}s",
                      reg.get("error", ""), flush=True)
    if cliente is not None:
        print("llamadas TF", cliente.llamadas, "s en el modelo", round(cliente.segundos, 1))
        cliente.cerrar()
    from medir_externos import resumen
    resumen(a.salida)


if __name__ == "__main__":
    main()

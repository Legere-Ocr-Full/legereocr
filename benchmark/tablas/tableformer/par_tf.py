"""Mide, tabla por tabla, las DOS candidatas (defecto ``auto`` y TableFormer) en una sola pasada, intercaladas.

Para cada recorte de un banco público: OCR una vez; luego, en orden alterno, la extracción de la región con
``LEGERE_TABLAS_ESTRUCTURA=auto`` y con ``=tableformer``. De cada una se guarda (antes del consenso) el ajuste a las
palabras (``tablas.seleccion``) y (después del consenso, es decir lo que saldría) el HTML, TEDS y banderas. Con eso
cualquier regla de elección se puntúa SIN volver a correr modelos: elegir una candidata equivale a su resultado.

    LEGERE_DESCARGAS=... LEGERE_MODELOS=... python -I -X utf8 par_tf.py --muestras <carpeta> --desde 0 --hasta 480 \\
        --paso 5 --salida par.jsonl
Bajo ``benchmark/con_tope.py --gb 8``. Los tiempos son CON CARGA (máquina compartida).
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

MODELOS = Path(os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
BANCOS = ["fintabnet", "pubtabnet", "pubtabnet_escaneo", "tabrecset"]
MODOS = {"def": "auto", "tf": "tableformer"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bancos", nargs="+", default=BANCOS)
    ap.add_argument("--muestras", type=Path, required=True)
    ap.add_argument("--desde", type=int, default=0)
    ap.add_argument("--hasta", type=int, default=480)
    ap.add_argument("--paso", type=int, default=1)
    ap.add_argument("--perfil", default="maximo")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--modo-tf", default="tableformer",
                    help="valor de LEGERE_TABLAS_ESTRUCTURA para la segunda variante (tf_auto: comprobar la integración)")
    ap.add_argument("--max-por-banco", type=int, default=0)
    a = ap.parse_args()
    MODOS["tf"] = a.modo_tf
    os.environ.setdefault("LEGERE_ARENA", "0")

    import cv2
    import numpy as np
    from teds import teds
    from medir_externos import _margen, html_de_tabla
    import legereocr
    import legereocr.tablas as mod_tablas
    from legereocr import ingesta
    from legereocr.api import Legere
    from legereocr.tablas import seleccion
    from legereocr.tablas.aritmetica import anotar_tabla
    from legereocr.tablas.cruce import palabras_en_region
    from legereocr.tablas.detector import CLASE_TABLA, CLASES_LAYOUT, RegionLayout
    from legereocr.tablas.fondo import fondo_de_papel
    print("legereocr:", Path(legereocr.__file__).resolve().parents[1].name, flush=True)

    import legereocr.api as _api
    _api.decidir_orientacion = lambda *args, **kw: (0, {})
    ocr = Legere(perfil=a.perfil, modelos_dir=MODELOS)
    hechos = set()
    if a.salida.exists():
        for linea in a.salida.read_text(encoding="utf-8").splitlines():
            r = json.loads(linea)
            hechos.add((r["banco"], r["id"]))
    tmp = Path(tempfile.mkdtemp(prefix="par_tf_"))
    k = 0
    with a.salida.open("a", encoding="utf-8") as fh:
        for banco in a.bancos:
            carpeta = a.muestras / banco
            items = [json.loads(x) for x in (carpeta / "gt.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()]
            for pos in list(range(a.desde, min(a.hasta, len(items)), a.paso))[: (a.max_por_banco or 10**9)]:
                it = items[pos]
                if (banco, it["id"]) in hechos:
                    continue
                img = cv2.imdecode(np.fromfile(str(carpeta / (it["id"] + ".png")), np.uint8), cv2.IMREAD_COLOR)
                ruta = tmp / "t.png"
                if max(img.shape[:2]) < 1100:
                    img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                con_margen, pad = _margen(img)
                cv2.imencode(".png", con_margen)[1].tofile(str(ruta))
                reg = {"banco": banco, "id": it["id"], "pos": pos, "particion": it["particion"], "html_gt": it["html"]}
                try:
                    cruda = next(iter(ingesta.iterar_paginas(ruta)))
                    t0 = time.perf_counter()
                    pagina, imagen = ocr._procesar_pagina(cruda, devolver_imagen=True)
                    reg["t_ocr"] = round(time.perf_counter() - t0, 3)
                    hi, wi = imagen.shape[:2]
                    sy, sx = hi / con_margen.shape[0], wi / con_margen.shape[1]
                    h0, w0 = img.shape[:2]
                    caja = (pad * sx, pad * sy, (pad + w0) * sx, (pad + h0) * sy)
                    ext = mod_tablas._extractor(MODELOS, ocr._perfil)
                    region = RegionLayout(clase=CLASES_LAYOUT[CLASE_TABLA], clase_id=CLASE_TABLA, confianza=1.0, caja=caja)
                    x0, y0, x1, y1 = (int(v) for v in caja)
                    rec = imagen[max(0, y0):y1, max(0, x0):x1]
                    reg["fondo"] = round(fondo_de_papel(rec), 2)
                    reg["reglas_h"] = seleccion.reglas_horizontales(rec)
                    reg["rec_hw"] = [int(rec.shape[0]), int(rec.shape[1])]
                    mg = max(4, int(max(x1 - x0, y1 - y0) * 0.01))
                    caja_m = (x0 - mg, y0 - mg, x1 + mg, y1 + mg)
                    palabras = palabras_en_region(pagina.lineas, caja_m)
                    cajas_pal = [tuple(p.caja) for p in palabras]
                    reg["n_palabras"] = len(cajas_pal)
                    r1 = lambda c: [round(float(v), 1) for v in c]
                    reg["geo"] = {"caja": r1(caja_m), "palabras": [r1(c) for c in cajas_pal],
                                  "escala": [round(sx, 4), round(sy, 4)], "pad": pad}
                    from legereocr.tablas import ajuste as _aj
                    cajas_lin = _aj._cajas_en(pagina.lineas, caja_m)
                    reg["geo"]["lineas"] = [r1(c) for c in cajas_lin]
                    orden = ["def", "tf"] if k % 2 == 0 else ["tf", "def"]
                    k += 1
                    for nombre in orden:
                        os.environ["LEGERE_TABLAS_ESTRUCTURA"] = MODOS[nombre]
                        v = {}
                        try:
                            t1 = time.perf_counter()
                            tabla = ext._extraer_region(region, pagina.lineas, imagen)
                            v["t_struct"] = round(time.perf_counter() - t1, 3)
                            v["dims_pre"] = [tabla.n_filas, tabla.n_columnas]
                            v["dudosa_pre"] = bool(tabla.dudosa)
                            v["celdas"] = [[c.fila, c.columna, c.rowspan, c.colspan, *r1(c.caja), len(c.texto or "")]
                                           for c in tabla.celdas]
                            v["rasgos"] = {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in
                                           seleccion.rasgos_ajuste(tabla.celdas, cajas_pal, cajas_lin, tabla.n_filas).items()}
                            v["ajuste_viejo"] = round(_aj.ajuste(tabla.celdas, pagina.lineas, caja_m), 4)
                            t2 = time.perf_counter()
                            tablas = ext._aplicar_consenso([tabla], pagina.lineas, imagen)
                            v["t_cons"] = round(time.perf_counter() - t2, 3)
                            if tablas:
                                from legereocr.tablas import _iou
                                tablas.sort(key=lambda t: _iou(t.region, region.caja), reverse=True)
                                t = tablas[0]
                                anotar_tabla(t)
                                h = html_de_tabla(t)
                                v.update(detectada=True, dudosa=bool(t.dudosa), motivo=t.motivo_dudosa,
                                         consenso=(t.verificacion or {}).get("consenso"),
                                         dims=[t.n_filas, t.n_columnas],
                                         teds=teds(h, it["html"]), teds_struct=teds(h, it["html"], True), html_pred=h)
                            else:
                                v.update(detectada=False, teds=0.0, teds_struct=0.0)
                        except Exception as e:
                            v.update(error=f"{type(e).__name__}: {e}"[:200], detectada=False, teds=0.0, teds_struct=0.0)
                        reg[nombre] = v
                except Exception as e:
                    reg["error"] = f"{type(e).__name__}: {e}"[:200]
                fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                fh.flush()
                d, t = reg.get("def", {}), reg.get("tf", {})
                print(banco, pos, f"def={d.get('teds', 0):.3f} tf={t.get('teds', 0):.3f}",
                      f"{d.get('t_struct', 0):.2f}s/{t.get('t_struct', 0):.2f}s", reg.get("error", ""), flush=True)


if __name__ == "__main__":
    main()

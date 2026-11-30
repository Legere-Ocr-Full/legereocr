"""Costo INTERCALADO por tabla (misma corrida, alterna defecto/TableFormer): solo la extraccion de tabla (sin el OCR)."""
import json, os, sys, time, statistics as st
from pathlib import Path
WT = Path(os.environ["WT"]); sys.path.insert(0, str(WT)); sys.path.insert(0, str(WT / "benchmark/tablas/externos"))
os.environ.setdefault("LEGERE_ARENA", "0")
import cv2, numpy as np
from medir_externos import _margen
import legereocr.tablas as mod
from legereocr import ingesta
from legereocr.api import Legere
import legereocr.api as _api
_api.decidir_orientacion = lambda *a, **k: (0, {})
M = Path(os.environ["LEGERE_MODELOS"]); MU = Path(os.environ["LEGERE_MUESTRAS"]); N = int(sys.argv[1])
ocr = Legere(perfil="maximo", modelos_dir=M)
tmp = Path(os.environ["TMP_TF"]); tmp.mkdir(exist_ok=True)
res = {"auto": [], "tableformer": []}; por_banco = {}
def corre(est, pagina, imagen, caja):
    os.environ["LEGERE_TABLAS_ESTRUCTURA"] = est
    t = time.perf_counter(); mod.extraer_tabla_en_region(pagina, imagen, caja, modelos_dir=M, perfil=ocr._perfil); return time.perf_counter() - t
for banco in ["fintabnet", "pubtabnet", "pubtabnet_escaneo", "tabrecset"]:
    items = [json.loads(x) for x in (MU / banco / "gt.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()][:N]
    for k, it in enumerate(items):
        img = cv2.imdecode(np.fromfile(str(MU / banco / (it["id"] + ".png")), np.uint8), cv2.IMREAD_COLOR)
        if max(img.shape[:2]) < 1100: img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        cm, pad = _margen(img); ruta = tmp / "t.png"; cv2.imencode(".png", cm)[1].tofile(str(ruta))
        pagina, imagen = ocr._procesar_pagina(next(iter(ingesta.iterar_paginas(ruta))), devolver_imagen=True)
        hi, wi = imagen.shape[:2]; sy, sx = hi / cm.shape[0], wi / cm.shape[1]; h0, w0 = img.shape[:2]
        caja = (pad * sx, pad * sy, (pad + w0) * sx, (pad + h0) * sy)
        orden = ["auto", "tableformer"] if k % 2 == 0 else ["tableformer", "auto"]
        if banco == "fintabnet" and k == 0:
            corre("tableformer", pagina, imagen, caja); corre("auto", pagina, imagen, caja)   # calentamiento
        for est in orden:
            dt = corre(est, pagina, imagen, caja); res[est].append(dt); por_banco.setdefault(banco, {"auto": [], "tableformer": []})[est].append(dt)
    print(banco, "listo", flush=True)
out = {}
for est, v in res.items(): out[est] = {"n": len(v), "mediana": round(st.median(v), 2), "media": round(st.mean(v), 2), "p90": round(sorted(v)[int(.9 * len(v))], 2)}
out["razon_media"] = round(out["tableformer"]["media"] / out["auto"]["media"], 3)
out["razon_mediana_por_tabla"] = round(st.median([b / a for a, b in zip(res["auto"], res["tableformer"])]), 3)
out["por_banco"] = {b: round(st.mean(v["tableformer"]) / st.mean(v["auto"]), 3) for b, v in por_banco.items()}
print(json.dumps(out, indent=1))

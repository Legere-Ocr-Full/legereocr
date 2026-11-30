"""Compuerta previa de bandas (mejora-bandas3, hipótesis 1): por imagen, OCR una vez y la extracción de la tabla DOS veces
en el mismo proceso, intercalando el orden: con la compuerta previa (defecto) y sin ella (LEGERE_TABLAS_BANDAS_PREVIA=0).
Registra disparos (cortes), aceptación, HTML idéntico, dimensiones, dudosa, TEDS y tiempos.

  python -I -X utf8 bandas3_previa.py <muestras> <banco> <salida.jsonl>   (LEGERE_MODELOS puesto)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "tablas" / "externos"))
os.environ.setdefault("LEGERE_ARENA", "0")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import medir_externos as M  # noqa: E402
from teds import teds  # noqa: E402

import legereocr.api as _api  # noqa: E402
import legereocr.tablas as mod_tablas  # noqa: E402
from legereocr import ingesta  # noqa: E402
from legereocr.api import Legere  # noqa: E402
from legereocr.tablas import bandas as B  # noqa: E402

_api.decidir_orientacion = lambda *a, **k: (0, {})
EVENTOS: list[dict] = []
_cortes0, _acepta0 = B.cortes, B.acepta


def _cortes(cajas, alto, filas_leidas=None):
    r = _cortes0(cajas, alto, filas_leidas)
    EVENTOS.append({"ev": "cortes", "renglones": len(B.renglones(cajas)), "leidas": filas_leidas, "cortes": len(r)})
    return r


def _acepta(entera, banda, n=None):
    r = _acepta0(entera, banda, n)
    EVENTOS.append({"ev": "acepta", "ok": bool(r), "filas_entera": entera.n_filas, "filas_bandas": banda.n_filas,
                    "celdas_entera": len(entera.celdas), "celdas_bandas": len(banda.celdas),
                    "dpf_entera": round(len(entera.celdas) / max(entera.n_filas, 1), 2),
                    "dpf_bandas": round(len(banda.celdas) / max(banda.n_filas, 1), 2)})
    return r


B.cortes, B.acepta = _cortes, _acepta


def celdas_html(h: str) -> list[list[str]]:
    filas = re.findall(r"<tr>(.*?)</tr>", h, flags=re.S)
    return [[re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip().lower() for c in re.findall(r"<td[^>]*>(.*?)</td>", f, flags=re.S)]
            for f in filas]


def f1(pred: list[list[str]], gt: list[list[str]]) -> tuple[float, float]:
    """(F1 bolsa de celdas con texto, F1 posicional por (fila, índice))."""
    bp = Counter(c for f in pred for c in f if c)
    bg = Counter(c for f in gt for c in f if c)
    def prf(tp, np_, ng):
        if not np_ or not ng or not tp:
            return 0.0
        p, r = tp / np_, tp / ng
        return 2 * p * r / (p + r)
    bolsa = prf(sum((bp & bg).values()), sum(bp.values()), sum(bg.values()))
    pp = {(i, j): c for i, f in enumerate(pred) for j, c in enumerate(f) if c}
    pg = {(i, j): c for i, f in enumerate(gt) for j, c in enumerate(f) if c}
    pos = prf(sum(1 for k, v in pp.items() if pg.get(k) == v), len(pp), len(pg))
    return bolsa, pos


def pico_mb() -> float:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2**20)
    except Exception:
        return -1


def medida(t, it):
    if t is None:
        return {"detectada": False, "teds": 0.0, "teds_struct": 0.0, "f1_bolsa": 0.0, "f1_pos": 0.0}
    h = M.html_de_tabla(t)
    b, p = f1(celdas_html(h), celdas_html(it["html"]))
    return {"detectada": True, "teds": teds(h, it["html"]), "teds_struct": teds(h, it["html"], True),
            "f1_bolsa": b, "f1_pos": p, "dims": [t.n_filas, t.n_columnas], "dudosa": bool(t.dudosa),
            "motivo": t.motivo_dudosa}


def main() -> None:
    muestras, banco, salida = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    modelos = Path(os.environ["LEGERE_MODELOS"])
    ocr = Legere(perfil="maximo", modelos_dir=modelos)
    carpeta = muestras / banco
    items = [json.loads(x) for x in (carpeta / "gt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    hechos = set()
    if salida.exists():
        hechos = {json.loads(x)["id"] for x in salida.read_text(encoding="utf-8").splitlines() if x.strip()}
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="vbandas_"))
    with salida.open("a", encoding="utf-8") as fh:
        for it in items:
            if it["id"] in hechos:
                continue
            img = cv2.imdecode(np.fromfile(str(carpeta / (it["id"] + ".png")), np.uint8), cv2.IMREAD_COLOR)
            con_margen, pad = M._margen(img)
            ruta = tmp / "t.png"
            cv2.imencode(".png", con_margen)[1].tofile(str(ruta))
            reg = {"banco": banco, "id": it["id"], "meta": it.get("meta", {})}
            try:
                cruda = next(iter(ingesta.iterar_paginas(ruta)))
                pagina, imagen = ocr._procesar_pagina(cruda, devolver_imagen=True)
                hi, wi = imagen.shape[:2]
                sy, sx = hi / con_margen.shape[0], wi / con_margen.shape[1]
                h0, w0 = img.shape[:2]
                caja = (pad * sx, pad * sy, (pad + w0) * sx, (pad + h0) * sy)
                res = {}
                orden = (("on", None), ("off", "0")) if len(hechos) % 2 == 0 else (("off", "0"), ("on", None))
                hechos.add(it["id"] + "#")
                for etiqueta, valor in orden:
                    if valor is None:
                        os.environ.pop("LEGERE_TABLAS_BANDAS_PREVIA", None)
                    else:
                        os.environ["LEGERE_TABLAS_BANDAS_PREVIA"] = valor
                    EVENTOS.clear()
                    t0 = time.perf_counter()
                    t = mod_tablas.extraer_tabla_en_region(pagina, imagen, caja, modelos_dir=modelos)
                    dt = time.perf_counter() - t0
                    res[etiqueta] = {**medida(t, it), "s": round(dt, 2), "ram_pico_mb": pico_mb(),
                                     "html": M.html_de_tabla(t) if t is not None else "",
                                     "eventos": list(EVENTOS)}
                os.environ.pop("LEGERE_TABLAS_BANDAS_PREVIA", None)
                reg.update(res)
                for k in ("on", "off"):
                    ev = res[k]["eventos"]
                    res[k]["partio"] = any(e["ev"] == "cortes" and e["cortes"] > 0 for e in ev)
                    res[k]["acepto"] = any(e["ev"] == "acepta" and e["ok"] for e in ev)
                reg["identica"] = res["on"]["html"] == res["off"]["html"]
            except Exception as e:
                reg["error"] = f"{type(e).__name__}: {e}"[:200]
            fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
            fh.flush()
            if "on" in reg:
                print(it["id"][:30], f"identica={reg['identica']} partio on/off={reg['on']['partio']}/{reg['off']['partio']}", flush=True)
            else:
                print(it["id"][:30], reg.get("error"), flush=True)


if __name__ == "__main__":
    main()

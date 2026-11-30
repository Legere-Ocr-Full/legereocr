"""Cache unificado de la segunda puerta: por imagen, el OCR del recorte a ×1 y a ×2, la lectura de F2 y el texto del modelo.

    python -I p2_cache.py MODELOS BANCO RES_PREVIO SALIDA.json [--tope-lado N]

``RES_PREVIO`` es la salida de ``puerta_correr.py`` (g4) o de ``correr.py`` (verificación / bancos nuevos): de allí se
toma el texto del modelo (``texto``, ``pc``, ``motivo``); NO se vuelve a llamar al modelo. Aquí se recalcula el OCR a ×1
(el de ``Legere._ocr_recorte_grafico``) y a ×2 (la imagen duplicada con cúbica antes de la misma preparación), con su
tiempo, y la lectura de F2 (``leer_grafico``). Se reanuda. Bajo ``benchmark/con_tope.py --gb 8``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_WT") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(RAIZ))

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def ampliar2(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("modelos")
    ap.add_argument("banco")
    ap.add_argument("previo")
    ap.add_argument("salida")
    a = ap.parse_args()
    import legereocr
    from legereocr import Legere
    from legereocr.graficos.hibrido import f2_basta, resumen_f2
    from legereocr.graficos.lector import leer_grafico

    assert str(RAIZ).lower() in str(Path(legereocr.__file__).resolve()).lower(), legereocr.__file__
    banco = json.loads((Path(a.banco) / "verdad.json").read_text(encoding="utf8"))
    previo = json.loads(Path(a.previo).read_text(encoding="utf8"))
    sal = Path(a.salida)
    out = json.loads(sal.read_text(encoding="utf8")) if sal.exists() else {}
    leg = Legere(modelos_dir=a.modelos)
    leg._ocr_recorte_grafico(np.full((200, 300, 3), 255, np.uint8))     # calentamiento (carga de sesiones)
    for k, e in enumerate(banco):
        i = e["id"]
        if i in out or i not in previo:
            continue
        p = previo[i]
        img = cv2.imdecode(np.fromfile(str(Path(a.banco) / e["archivo"]), np.uint8), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        l1 = leg._ocr_recorte_grafico(img)
        t1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        l2 = leg._ocr_recorte_grafico(ampliar2(img))
        t2 = time.perf_counter() - t0
        g = leer_grafico(img, l1)
        n_ok, n_todo, conf = resumen_f2(g)
        pasa = bool(g.tipo != "desconocido" and f2_basta(n_ok, n_todo, conf))
        fila = {"tipo": e["tipo"], "alto": int(img.shape[0]), "ancho": int(img.shape[1]),
                "lineas1": [ln.texto for ln in l1], "lineas2": [ln.texto for ln in l2],
                "t1": round(t1, 3), "t2": round(t2, 3), "f2": g.tabla(), "f2_tipo": g.tipo, "f2_pasa": pasa,
                "texto": p.get("texto"), "pc": p.get("pc"), "motivo": p.get("motivo")}
        for c in ("particion", "coleccion", "sub"):
            if c in e:
                fila[c] = e[c]
        out[i] = fila
        if k % 10 == 0:
            sal.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
        print(k, i, fila["t1"], fila["t2"], len(l1), len(l2), flush=True)
    sal.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
    print("FIN", a.banco, flush=True)


if __name__ == "__main__":
    main()

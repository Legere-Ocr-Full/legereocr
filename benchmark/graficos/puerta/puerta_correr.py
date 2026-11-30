"""Puerta de anclaje: guarda, por imagen, el OCR del recorte, la lectura de F2 y el texto del modelo (si F2 no basta).

    python -I puerta_correr.py MODELOS BANCO SALIDA_JSON [--previo res.json] [--n N]

Se reanuda. Con ``--previo`` (salida de ``correr_calidad.py`` de la verificación) NO corre el modelo: toma de allí el
texto, el motivo y la lectura de F2, y solo calcula el OCR. Bajo ``benchmark/con_tope.py --gb 8``.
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
sys.path.insert(0, str(RAIZ / "benchmark" / "graficos"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from g4_correr import ws_pico_mb  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("modelos")
    ap.add_argument("banco")
    ap.add_argument("salida")
    ap.add_argument("--previo", default=None)
    ap.add_argument("--n", type=int, default=10 ** 6)
    ap.add_argument("--cada", type=int, default=1)
    a = ap.parse_args()
    import legereocr
    from legereocr import Legere
    from legereocr.graficos.hibrido import f2_basta, resumen_f2
    from legereocr.graficos.lector import leer_grafico

    assert str(RAIZ).lower() in str(Path(legereocr.__file__).resolve()).lower(), legereocr.__file__
    banco = json.loads((Path(a.banco) / "verdad.json").read_text(encoding="utf8"))[:: a.cada][: a.n]
    previo = json.loads(Path(a.previo).read_text(encoding="utf8")) if a.previo else None
    sal = Path(a.salida)
    out = json.loads(sal.read_text(encoding="utf8")) if sal.exists() else {}
    leg = Legere(modelos_dir=a.modelos)
    lector = None if previo is not None else leg._lector_modelo_graficos()
    for k, e in enumerate(banco):
        if e["id"] in out:
            continue
        img = cv2.imdecode(np.fromfile(str(Path(a.banco) / e["archivo"]), np.uint8), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        lineas = leg._ocr_recorte_grafico(img)
        t_ocr = time.perf_counter() - t0
        fila = {"tipo": e["tipo"], "lineas": [[ln.texto, [round(float(c), 1) for c in ln.caja]] for ln in lineas],
                "alto": img.shape[0], "ancho": img.shape[1], "t_ocr": round(t_ocr, 2)}
        for c in ("particion", "coleccion"):
            if c in e:
                fila[c] = e[c]
        if previo is not None:
            p = previo[e["id"]]
            fila.update({"f2": p["f2"], "f2_tipo": p["f2_tipo"], "f2_pasa": p["f2_pasa"], "texto": p["texto"],
                         "motivo": p["motivo"], "fichas": p["fichas"], "t_modelo": p["t_modelo"], "pc": None})
        else:
            g = leer_grafico(img, lineas)
            n_ok, n_todo, conf = resumen_f2(g)
            pasa = bool(g.tipo != "desconocido" and f2_basta(n_ok, n_todo, conf))
            fila.update({"f2": g.tabla(), "f2_tipo": g.tipo, "f2_pasa": pasa})
            if not pasa:
                t1 = time.perf_counter()
                gen = lector.generar(img)
                fila.update({"texto": gen.texto, "pc": [round(p, 3) for p in gen.prob_caracter], "motivo": gen.motivo,
                             "fichas": gen.fichas, "t_modelo": round(time.perf_counter() - t1, 2)})
        fila["ws_mb"] = ws_pico_mb()
        out[e["id"]] = fila
        if k % 5 == 0:
            sal.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
        print(k, e["id"], fila["f2_tipo"], fila["f2_pasa"], fila.get("t_modelo"), fila.get("fichas"), fila.get("motivo"),
              fila["ws_mb"], flush=True)
    sal.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()

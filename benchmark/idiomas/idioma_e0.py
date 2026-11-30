"""E0 del idioma automático por página: cachea la primera pasada latina y las lecturas del rec CJK sobre las mismas cajas.

Cada página de la lista de trabajo (JSON ``[{grupo, nombre, ruta, gt, pagina}]``) se procesa con el pipeline latino
(nivel 2 apagado: así las líneas son la «primera pasada»), y las 16 cajas más grandes se leen también con el reconocedor CJK. De ahí salen, sin re-inferir, los rasgos de la compuerta y del
verificador, que ``idioma_e0_analizar.py`` puntúa.

    LEGERE_MODELOS=<modelos> python benchmark/idiomas/idioma_e0.py LISTA.json SALIDA.jsonl [--desde N --hasta M]

Reanudable: salta las claves ya escritas en SALIDA.jsonl. Corridas pesadas, bajo ``benchmark/con_tope.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
MAX_CAJAS = 200
MAX_ZH = 16
MAX_BAJAS = 8      # además, las N líneas anchas de menor confianza (páginas mixtas)


def rasgos_trazo(img, caja) -> tuple[float, float]:
    """(fracción de tinta, cruces de trazo por altura) de una línea: el ideograma denso da valores altos."""
    import cv2
    import numpy as np
    x0, y0, x1, y1 = (int(round(v)) for v in caja)
    rec = img[max(y0, 0):y1, max(x0, 0):x1]
    if rec.size == 0 or rec.shape[0] < 6 or rec.shape[1] < 6:
        return 0.0, 0.0
    g = cv2.cvtColor(rec, cv2.COLOR_BGR2GRAY) if rec.ndim == 3 else rec
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    b = (b > 0).astype(np.int8)
    tinta = float(b.mean())
    cruces = float(np.abs(np.diff(b, axis=0)).sum(axis=0).mean()) / max(rec.shape[0], 1) * rec.shape[0]
    cruces_h = float(np.abs(np.diff(b, axis=1)).sum(axis=1).mean()) / max(rec.shape[1], 1) * rec.shape[0]
    return tinta, cruces + cruces_h


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("lista", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--desde", type=int, default=0)
    ap.add_argument("--hasta", type=int, default=0)
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k != "LEGERE_MODELOS"]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    os.environ["LEGERE_NIVEL2"] = "0"
    sys.path.insert(0, str(RAIZ))
    import numpy as np
    import legereocr
    from legereocr import Legere
    from legereocr.ingesta import iterar_paginas
    print("paquete:", Path(legereocr.__file__).parent.parent.name, flush=True)
    modelos = os.environ.get("LEGERE_MODELOS")
    lat = Legere(modelos_dir=modelos)
    zh = Legere(idioma="zh", modelos_dir=modelos)
    rec_zh = zh._asegurar_motores()[1]
    lista = json.loads(a.lista.read_text(encoding="utf-8"))[a.desde:(a.hasta or None)]
    hechas = set()
    if a.salida.exists():
        hechas = {json.loads(r)["clave"] for r in a.salida.read_text(encoding="utf-8").splitlines() if r.strip()}
    t0 = time.perf_counter()
    with a.salida.open("a", encoding="utf-8") as fs:
        for it in lista:
            paginas = it.get("pagina") or [None]
            for pg in paginas:
                clave = f"{it['grupo']}|{it['nombre']}" + ("" if pg is None else f"|p{pg}")
                if clave in hechas:
                    continue
                try:
                    for cruda in iterar_paginas(it["ruta"], paginas=None if pg is None else slice(pg, pg + 1)):
                        t = time.perf_counter()
                        pagina, img = lat._procesar_pagina(cruda, devolver_imagen=True)
                        ms_lat = (time.perf_counter() - t) * 1000
                        if img is None:
                            continue
                        lin = [l for l in pagina.lineas if (l.caja[2] - l.caja[0]) > 4 and (l.caja[3] - l.caja[1]) > 4]
                        lin.sort(key=lambda l: -(l.caja[2] - l.caja[0]) * (l.caja[3] - l.caja[1]))
                        lin = lin[:MAX_CAJAS]
                        bajas = sorted((l for l in lin[MAX_ZH:] if l.caja[2] - l.caja[0] >= 2 * (l.caja[3] - l.caja[1])),
                                       key=lambda l: l.confianza)[:MAX_BAJAS]
                        leer = lin[:MAX_ZH] + bajas
                        cajas = [np.array([[l.caja[0], l.caja[1]], [l.caja[2], l.caja[1]], [l.caja[2], l.caja[3]],
                                           [l.caja[0], l.caja[3]]], dtype=np.float32) for l in leer]
                        t = time.perf_counter()
                        zlin = rec_zh.reconocer(img, cajas) if cajas else []
                        ms_zh = (time.perf_counter() - t) * 1000
                        z_por_id = {id(l): z for l, z in zip(leer, zlin)}
                        filas = []
                        for l in lin:
                            tinta, cruces = rasgos_trazo(img, l.caja)
                            f = {"t": l.texto, "c": round(float(l.confianza), 4), "caja": [round(float(v), 1) for v in l.caja],
                                 "tinta": round(tinta, 4), "cruces": round(cruces, 3)}
                            z = z_por_id.get(id(l))
                            if z is not None:
                                f["zt"], f["zc"] = z.texto, round(float(z.confianza), 4)
                            filas.append(f)
                        d = pagina.diagnostico
                        fs.write(json.dumps({"clave": clave, "grupo": it["grupo"], "ancho": int(img.shape[1]), "alto": int(img.shape[0]),
                                             "dpi": d.get("dpi_efectivo"), "prop_conf_baja": d.get("prop_conf_baja"),
                                             "confianza_media": d.get("confianza_media"), "n_lineas": len(pagina.lineas),
                                             "ms_lat": round(ms_lat), "ms_zh": round(ms_zh), "lineas": filas,
                                             "texto_lat": "\n".join(l.texto for l in pagina.lineas)[:20000]},
                                            ensure_ascii=False) + "\n")
                        fs.flush()
                except Exception as exc:  # noqa: BLE001 - una página rota no corta la corrida
                    print("ERROR", clave, type(exc).__name__, str(exc)[:100], flush=True)
            print(f"{clave[:50]} {time.perf_counter() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

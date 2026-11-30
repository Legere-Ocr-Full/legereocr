"""Concurrencia del modo híbrido, version por PROCESOS: una instancia de Legere, N pasadas sobre las mismas imágenes.
Guarda la «firma» completa de cada lectura (tabla, tipo, origen, confianza) y sus avisos, para distinguir una
diferencia real de una degradación a F2 por fallo del modelo (``modelo: fallo ...``, p. ej. memoria agotada).

    python -I concurrencia_procesos.py MODELOS BANCO SALIDA_JSON N_IMAGENES [PASADAS] [hilos2]

Se lanza dos veces a la vez, cada una bajo su ``benchmark/con_tope.py --gb 8``, y se compara con una corrida a solas.
"""
from __future__ import annotations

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


def firma(g) -> list:
    return [g.tipo, g.origen, round(g.confianza, 6),
            [[v.categoria, v.serie, v.valor, v.confianza, v.origen, v.dudoso] for v in g.valores]]


def fila(g) -> dict:
    return {"firma": firma(g), "avisos": list(g.avisos), "origen": g.origen,
            "fallo_modelo": any("modelo: fallo" in a for a in g.avisos), "tiempo": any(" tiempo," in a for a in g.avisos)}


def hilos2(inst, modelos, imgs, res, sal) -> None:
    """Referencia secuencial con ``inst`` y luego dos instancias (``inst`` y una nueva) en dos hilos, con órdenes opuestos."""
    import threading

    from legereocr import Legere
    res["referencia"] = [fila(inst.leer_grafico(im, modelo=True)) for im in imgs]
    insts = [inst, Legere(modelos_dir=modelos)]
    salidas: list[dict] = [{}, {}]
    errores: list[str] = []

    def correr(k: int, orden) -> None:
        try:
            for i in orden:
                salidas[k][i] = fila(insts[k].leer_grafico(imgs[i], modelo=True))
        except Exception as exc:  # noqa: BLE001
            errores.append(f"{type(exc).__name__}: {exc}")

    n = len(imgs)
    hilos = [threading.Thread(target=correr, args=(k, o)) for k, o in ((0, range(n)), (1, reversed(range(n))))]
    t0 = time.perf_counter()
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    res.update({"hilos": [[salidas[k].get(i) for i in range(n)] for k in (0, 1)], "errores": errores,
                "segundos": round(time.perf_counter() - t0, 1), "ws_pico_mb": ws_pico_mb()})
    sal.write_text(json.dumps(res, ensure_ascii=False), encoding="utf8")
    for k in (0, 1):
        iguales = [salidas[k].get(i, {}).get("firma") == res["referencia"][i]["firma"] for i in range(n)]
        fallos = sum(1 for i in range(n) if salidas[k].get(i, {}).get("fallo_modelo"))
        print("hilo", k, "idénticas a la referencia:", sum(iguales), "de", n, "; fallos del modelo:", fallos, flush=True)
    print("errores:", errores, flush=True)


def main() -> None:
    from legereocr import Legere
    modelos, banco, sal, n = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    pasadas = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    v = json.loads((banco / "verdad.json").read_text(encoding="utf8"))
    lin = [e for e in v if e["tipo"] == "lineas"][: n // 2]
    otr = [e for e in v if e["tipo"] != "lineas"][: n - len(lin)]
    sel = (lin + otr)[:n]
    imgs = [cv2.imdecode(np.fromfile(str(banco / e["archivo"]), np.uint8), cv2.IMREAD_COLOR) for e in sel]
    inst = Legere(modelos_dir=modelos)
    res = {"ids": [e["id"] for e in sel], "pasadas": []}
    if len(sys.argv) > 6 and sys.argv[6] == "hilos2":
        return hilos2(inst, modelos, imgs, res, sal)
    for k in range(pasadas):
        t0 = time.perf_counter()
        filas = []
        for im in imgs:
            g = inst.leer_grafico(im, modelo=True)
            filas.append({"firma": firma(g), "avisos": list(g.avisos), "origen": g.origen,
                          "fallo_modelo": any("modelo: fallo" in a for a in g.avisos),
                          "tiempo": any(" tiempo," in a for a in g.avisos)})
        res["pasadas"].append({"filas": filas, "segundos": round(time.perf_counter() - t0, 1), "ws_pico_mb": ws_pico_mb()})
        sal.write_text(json.dumps(res, ensure_ascii=False), encoding="utf8")
        print("pasada", k, res["pasadas"][-1]["segundos"], "s; fallos del modelo:",
              sum(f["fallo_modelo"] for f in filas), flush=True)


if __name__ == "__main__":
    main()

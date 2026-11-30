"""RAM y velocidad del backend OpenVINO por variante (una variante = un proceso; las variantes son variables de entorno).

    LEGERE_REPO_DATOS=<raiz del repo con los datos> python ovram.py --banco gt|omni --n 20 --salida r.json
Anota working set tras construir, tras cada página, pico real (PeakWorkingSetSize), tiempo por página y el TEXTO.
El driver ``ab_ovram.py`` intercala procesos A,B,A,B... y compara.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rendimiento"))
import _comun as C  # noqa: E402

C.salida_utf8()


def paginas(banco: str, n: int) -> list[Path]:
    datos = Path(os.environ["LEGERE_REPO_DATOS"])
    if banco == "gt":
        todas = sorted((datos / "benchmark" / "fase0" / "corpus" / "imagenes").glob("*.png"))
        paso = max(1, len(todas) // n)
        return todas[::paso][:n]
    base = datos / "benchmark" / "externos" / "datos" / "omnidocbench"
    nombres = json.loads((base / "muestra_prueba100.json").read_text(encoding="utf8"))
    return [base / "images" / x for x in nombres[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", default="gt")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--perfil", default="equilibrado")
    ap.add_argument("--nombre", default="")
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    rutas = paginas(a.banco, a.n)
    from legereocr import Legere
    m0 = C.memoria_proceso()
    t0 = time.perf_counter()
    ocr = Legere(perfil=a.perfil)
    t_ctor = time.perf_counter() - t0
    m_ctor = C.memoria_proceso()
    serie, textos = [], []
    for r in rutas:
        w = time.perf_counter()
        c0 = time.process_time()
        doc = ocr.analizar(r)
        dt = time.perf_counter() - w
        textos.append("\n".join(ln.texto for p in doc.paginas for ln in p.lineas))
        m = C.memoria_proceso()
        serie.append({"s": round(dt, 3), "cpu": round(time.process_time() - c0, 3), "ws_mb": m["ws_mb"], "pico_mb": m["pico_ws_mb"], "privado_mb": m["privado_mb"]})
    fin = C.memoria_proceso()
    res = {"nombre": a.nombre, "banco": a.banco, "env": {k: v for k, v in os.environ.items() if k.startswith("LEGERE_OV")},
           "motor": ocr.perfil.motor, "antes": m0, "tras_ctor": m_ctor, "t_ctor_s": round(t_ctor, 2),
           "serie": serie, "pico_ws_mb": fin["pico_ws_mb"], "pared_s": round(sum(x["s"] for x in serie), 3),
           "sha": hashlib.sha256("\x00".join(textos).encode()).hexdigest()[:16], "textos": textos}
    ocr.cerrar()
    Path(a.salida).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(a.nombre, "pico", fin["pico_ws_mb"], "pared", res["pared_s"], "sha", res["sha"], flush=True)


if __name__ == "__main__":
    main()

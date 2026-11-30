"""Corrida PAREADA de LEGERE_ESPACIOS en un solo proceso: cada imagen se lee con la opción apagada y encendida
(orden alternado por imagen para repartir el ruido de carga) y se guardan dos JSONL con el formato de
``benchmark/publico/correr_legere_trabajo.py`` (clave, texto, tiempo_ms) listos para ``puntuar_pipe.py``.

  python -I -X utf8 pareado.py TRABAJO.json PREFIJO [--perfil equilibrado] [--umbral 1.5] [--kw '{"dominio": "es-legal"}']
         [--env '{"LEGERE_VISTAS": "1"}'] [--control] [--modelos DIR] [--limite N]

Salida: PREFIJO_off.jsonl y PREFIJO_on.jsonl (con --control, PREFIJO_off2.jsonl en vez de la encendida: mide el
ruido de la propia máquina). ``--env`` se aplica a los dos brazos. Reanudable por clave. Corridas pesadas bajo
``benchmark/con_tope.py``.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trabajo", type=Path)
    ap.add_argument("prefijo", type=Path)
    ap.add_argument("--perfil", default="equilibrado")
    ap.add_argument("--umbral", default="1.5")
    ap.add_argument("--kw", default="{}")
    ap.add_argument("--env", default="{}")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--modelos", type=Path, default=None)
    ap.add_argument("--limite", type=int, default=0)
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_MODELOS_DIR")]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    os.environ.update({k: str(v) for k, v in json.loads(a.env).items()})
    from legereocr import Legere
    from legereocr.post import lineas_confiables
    import legereocr
    print("paquete:", Path(legereocr.__file__).parent, flush=True)
    trabajo = json.loads(a.trabajo.read_text(encoding="utf-8"))
    if a.limite:
        trabajo = trabajo[:a.limite]
    brazos = {"off": "0", ("off2" if a.control else "on"): ("0" if a.control else a.umbral)}
    salidas = {n: Path(f"{a.prefijo}_{n}.jsonl") for n in brazos}
    hechas = {n: set() for n in brazos}
    for n, p in salidas.items():
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                try:
                    hechas[n].add(json.loads(ln)["clave"])
                except (json.JSONDecodeError, KeyError):
                    pass
    modelos = a.modelos or os.environ.get("LEGERE_MODELOS") or os.environ.get("LEGERE_MODELOS_DIR")
    kw = {"perfil": a.perfil, **json.loads(a.kw)}
    if modelos:
        kw["modelos_dir"] = str(modelos)
    lg = Legere(**kw)
    lg.analizar(trabajo[0]["ruta"])  # calentamiento
    fh = {n: p.open("a", encoding="utf-8") for n, p in salidas.items()}
    nombres = list(brazos)
    for i, it in enumerate(trabajo):
        if all(it["clave"] in hechas[n] for n in nombres):
            continue
        for n in (nombres if i % 2 == 0 else nombres[::-1]):
            os.environ["LEGERE_ESPACIOS"] = brazos[n]
            reg = {"clave": it["clave"]}
            t = time.perf_counter()
            c0 = time.process_time()
            try:
                pag = lg.analizar(it["ruta"]).paginas[0]
                reg["texto"] = "\n".join(l.texto for l in lineas_confiables(pag) if l.texto)
                reg["texto_total"] = "\n".join(l.texto for l in pag.lineas if l.texto)
                reg["n_lineas"] = len(pag.lineas)
            except Exception as exc:  # noqa: BLE001
                reg["error"] = f"{type(exc).__name__}: {exc}"
            reg["tiempo_ms"] = round((time.perf_counter() - t) * 1000, 1)
            reg["cpu_ms"] = round((time.process_time() - c0) * 1000, 1)
            fh[n].write(json.dumps(reg, ensure_ascii=False) + "\n")
            fh[n].flush()
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(trabajo)}", flush=True)
    print("fin", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

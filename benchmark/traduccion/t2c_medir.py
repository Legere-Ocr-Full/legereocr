"""Corre UNA configuración del módulo ``legereocr.traduccion`` sobre un banco y guarda las salidas (no puntúa).

Un proceso por configuración: así el pico de RSS es el de esa configuración. Mide el código que se entrega
(``Traductor``), no un prototipo.

    python benchmark/con_tope.py --gb 8 -- python benchmark/traduccion/t2c_medir.py --banco B.json \
        --par en-es --precision int8 --glosario es-legal --salida OUT.json [--carpeta DIR_DEL_PAR]
``--carpeta`` apunta a la carpeta del par (sin ella: ``LEGERE_MODELOS``/traduccion/...). PYTHONPATH debe incluir la
raíz del repo.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def rss_pico_mb() -> float:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2**20
    except Exception:
        return -1.0


def carga_cpu() -> float:
    try:
        import psutil
        return psutil.cpu_percent(interval=1.0)
    except Exception:
        return -1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--par", required=True, help="es-en | en-es")
    ap.add_argument("--precision", default="int8", choices=["int8", "fp32"])
    ap.add_argument("--glosario", default="", help="'' (ninguno) | es-legal")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--carpeta", default=None)
    ap.add_argument("--solo-banco", default=None, help="restringe a un banco: flores | jrc | sintetico")
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    from legereocr.traduccion import Traductor

    origen, destino = a.par.split("-")
    glos = None
    if a.glosario == "es-legal":
        from legereocr.dominios import es_legal
        glos = es_legal.glosario_traduccion(origen, destino)
    banco = json.loads(Path(a.banco).read_text(encoding="utf-8"))
    if a.solo_banco:
        banco = [x for x in banco if x["banco"] == a.solo_banco]
    t_carga = time.perf_counter()
    tr = Traductor(origen, destino, precision=a.precision, beam=a.beam, glosario=glos, hilos=a.hilos, carpeta=a.carpeta)
    t_carga = time.perf_counter() - t_carga
    rss_carga = rss_pico_mb()
    cpu0 = carga_cpu()
    res = {}
    t0 = time.perf_counter()
    for x in banco:
        t = time.perf_counter()
        r = tr.traducir(x[origen])
        res[x["id"]] = {"out": r.texto, "estado": r.estado, "t": time.perf_counter() - t}
    total = time.perf_counter() - t0
    cpu1 = carga_cpu()
    cfg = f"{a.par}:{a.precision}:{'glos' if glos else 'singlos'}:b{a.beam}"
    Path(a.salida).write_text(json.dumps({
        "config": cfg, "n": len(banco), "total_s": total, "carga_modelo_s": t_carga, "rss_carga_mb": rss_carga,
        "rss_pico_mb": rss_pico_mb(), "cpu_pct_antes_despues": [cpu0, cpu1], "tokens_generados": tr.mt.tokens_generados,
        "truncadas": tr.mt.truncadas, "res": res}, ensure_ascii=False), encoding="utf-8")
    print(f"{cfg}: {total:.0f} s, {total / max(len(banco), 1):.2f} s/seg, RSS pico {rss_pico_mb():.0f} MB "
          f"(tras cargar {rss_carga:.0f}), carga CPU {cpu0:.0f}/{cpu1:.0f} %", flush=True)


if __name__ == "__main__":
    main()

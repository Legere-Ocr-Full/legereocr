r"""Mide Legere sobre un banco (el JSON de ``armar_banco.py``) con VARIANTES definidas por variables de entorno.

Cada variante crea su propio ``Legere`` (algunas variables se leen al construirlo, p. ej. la ruta directa de tickets).
JSONL reanudable con el texto, el tiempo y las banderas del diagnóstico.

    .venv\Scripts\python.exe -I -X utf8 benchmark\fotos\medir_variantes_env.py --banco b.json --salida r.jsonl \
        --variante base=LEGERE_FOTO_FONDO_COLOR=0 --variante nuevo= [--variante sin_directo=LEGERE_RECIBO_DIRECTO=0,...]

``--variante NOMBRE=K=V,K=V`` (vacío tras ``=``: entorno por defecto). ``--bancos smartdoc,uvdoc`` filtra el banco.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--perfil", default="auto")
    ap.add_argument("--bancos", default="")
    ap.add_argument("--variante", action="append", required=True)
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    from legereocr import Legere
    from legereocr.api import _texto_pagina
    items = json.loads(Path(a.banco).read_text(encoding="utf-8"))
    if a.bancos:
        items = [i for i in items if i["banco"] in a.bancos.split(",")]
    sal = Path(a.salida)
    hechos = {(r["id"], r["variante"]) for r in map(json.loads, sal.read_text(encoding="utf-8").splitlines())} \
        if sal.exists() else set()
    base_env = dict(os.environ)
    variantes = []
    for v in a.variante:
        nombre, _, resto = v.partition("=")
        env = dict(kv.split("=", 1) for kv in resto.split(",") if kv)
        variantes.append((nombre, env))
    # variante por variante (un Legere vivo a la vez, RAM acotada); dentro, todas las imágenes
    for nombre, env in variantes:
        pend = [it for it in items if (it["id"], nombre) not in hechos]
        if not pend:
            continue
        os.environ.clear()
        os.environ.update(base_env)
        os.environ.update(env)
        with Legere(perfil=a.perfil, modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos") as leg, \
                sal.open("a", encoding="utf-8") as fh:
            leg.analizar(pend[0]["img"])        # calentamiento
            for it in pend:
                t = time.perf_counter()
                pag = next(iter(leg.iterar(it["img"])))
                seg = time.perf_counter() - t
                d = pag.diagnostico
                reg = {"id": it["id"], "banco": it["banco"], "variante": nombre, "seg": round(seg, 2),
                       "foto": bool(d.get("foto")), "foto_correccion": d.get("foto_correccion"),
                       "directo": "recibo_directo" in d, "escala_carga": d.get("escala_carga"),
                       "texto": _texto_pagina(pag)}
                fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                fh.flush()
                print(nombre, it["id"], reg["seg"], reg["foto"], reg["directo"], flush=True)
    print("fin", flush=True)


if __name__ == "__main__":
    main()

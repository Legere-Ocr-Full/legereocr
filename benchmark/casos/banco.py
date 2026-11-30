"""Banco de regresión de la mejora de casos: GT 172 (CER por imagen) y XFUND (conteos por documento).

  python benchmark/casos/banco.py correr gt|xfund SALIDA.json [--kw '{"dominio": "es-legal"}'] [--env '{"LEGERE_X": "1"}']
         [--perfil equilibrado] [--limite N]
  python benchmark/casos/banco.py comparar gt|xfund A.json B.json     (IC95 pareado, bootstrap 1000x, semilla 42)

Datos: ``LEGERE_DATOS_RAIZ`` (raíz de un repo con ``benchmark/fase0/corpus``; por defecto, esta raíz) y, para XFUND,
``LEGERE_XFUND_TRABAJO`` (lista de trabajo de ``benchmark/publico/preparar_xfund.py``). Nivel 2 apagado como en
``fase0/correr_legere.py`` (atribución limpia). Corridas pesadas: bajo ``benchmark/con_tope.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import unicodedata
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DATOS = Path(os.environ.get("LEGERE_DATOS_RAIZ") or RAIZ)
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
sys.path.insert(0, str(RAIZ / "benchmark" / "publico"))


def _items_gt():
    corpus = DATOS / "benchmark" / "fase0" / "corpus"
    man = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    for it in man["items"]:
        gt = (corpus / it["gt"]).read_text(encoding="utf-8")
        for nv, v in it["variantes"].items():
            yield f"{it['id']}__{nv}", corpus / v["archivo"], gt


def correr(a) -> int:
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_MODELOS_DIR",
                                                                         "LEGERE_DATOS_RAIZ", "LEGERE_XFUND_TRABAJO")]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    os.environ["LEGERE_NIVEL2"] = "0"
    os.environ.update(json.loads(a.env))
    sys.path.insert(0, str(RAIZ))
    import legereocr
    from legereocr import Legere
    from legereocr.api import _texto_pagina
    from legereocr.post import lineas_confiables
    print("paquete:", Path(legereocr.__file__).parent.name, flush=True)
    modelos = os.environ.get("LEGERE_MODELOS") or os.environ.get("LEGERE_MODELOS_DIR")
    kw = {"perfil": a.perfil, **json.loads(a.kw)}
    if modelos:
        kw["modelos_dir"] = modelos
    lg = Legere(**kw)
    if a.banco == "gt":
        import metricas as M
        trabajo = [(k, r, g) for k, r, g in _items_gt()]
    else:
        trabajo = [(t["clave"], t["ruta"], t) for t in
                   json.loads(Path(os.environ["LEGERE_XFUND_TRABAJO"]).read_text(encoding="utf-8"))]
        import puntuar_xfund as X
    if a.limite:
        trabajo = trabajo[::max(1, len(trabajo) // a.limite)][:a.limite]
    res, t0 = {}, time.perf_counter()
    for i, (clave, ruta, ref) in enumerate(trabajo):
        doc = lg.analizar(ruta, tablas=False)
        if a.banco == "gt":
            txt = "\n\n".join(_texto_pagina(pg) for pg in doc.paginas)
            res[clave] = {"cer": M.cer(ref, txt), "n": max(1, len(M.normalizar(ref)))}
        else:
            pag = doc.paginas[0]
            txt = "\n".join(l.texto for l in lineas_confiables(pag) if l.texto)
            res[clave] = X.contar([unicodedata.normalize("NFC", w) for w in ref["palabras"]], X.toks(txt))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(trabajo)}", flush=True)
    Path(a.salida).write_text(json.dumps({"meta": {"kw": kw, "env": json.loads(a.env), "seg": time.perf_counter() - t0},
                                          "items": res}), encoding="utf-8")
    print("fin", round(time.perf_counter() - t0), "s", flush=True)
    return 0


def _ic(dif: list[float], n=1000, semilla=42):
    rng = random.Random(semilla)
    medias = sorted(sum(rng.choice(dif) for _ in dif) / len(dif) for _ in range(n))
    return sum(dif) / len(dif), medias[int(0.025 * n)], medias[int(0.975 * n) - 1]


def comparar(a) -> int:
    A = json.loads(Path(a.a).read_text(encoding="utf-8"))["items"]
    B = json.loads(Path(a.b).read_text(encoding="utf-8"))["items"]
    claves = sorted(set(A) & set(B))
    if a.banco == "gt":
        for est in ("TODOS", "limpia", "leve", "media", "fuerte"):
            ks = [k for k in claves if est == "TODOS" or k.endswith("__" + est)]
            if not ks:
                continue
            ponderar = lambda D: sum(D[k]["cer"] * D[k]["n"] for k in ks) / sum(D[k]["n"] for k in ks)  # noqa: E731
            m, lo, hi = _ic([B[k]["cer"] - A[k]["cer"] for k in ks])
            print(f"{est:7s} n={len(ks):3d} CER A {ponderar(A):.4f} B {ponderar(B):.4f}  "
                  f"dif macro B-A {m:+.4f} IC95 [{lo:+.4f}, {hi:+.4f}]")
    else:
        import puntuar_xfund as X
        for met in ("f1_laxo", "cer_libre"):
            print(met, "A", round(X.agregar([A[k] for k in claves])[met], 4), "B", round(X.agregar([B[k] for k in claves])[met], 4))
        print(json.dumps(X.bootstrap(A, B, claves, "cer_libre"), default=str))
        print(json.dumps(X.bootstrap(A, B, claves, "f1_laxo"), default=str))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("correr")
    c.add_argument("banco", choices=["gt", "xfund"])
    c.add_argument("salida")
    c.add_argument("--kw", default="{}")
    c.add_argument("--env", default="{}")
    c.add_argument("--perfil", default="equilibrado")
    c.add_argument("--limite", type=int, default=0)
    d = sp.add_parser("comparar")
    d.add_argument("banco", choices=["gt", "xfund"])
    d.add_argument("a")
    d.add_argument("b")
    a = ap.parse_args()
    return correr(a) if a.cmd == "correr" else comparar(a)


if __name__ == "__main__":
    sys.exit(main())

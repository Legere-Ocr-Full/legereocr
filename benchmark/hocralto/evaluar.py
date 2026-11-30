"""Escribe hOCR/ALTO desde los Documentos cacheados y los puntúa con las métricas del banco de techo (las mismas de medir.py).

  python -I -X utf8 benchmark/hocralto/evaluar.py --banco B --docs D --salida G --resultados R.json [--solo ids] [--tiempos]
Variables: LEGERE_ALTO_XSD (alto-4-4.xsd). Escribe G/<fila>/<pagina>/{hocr.html,alto.xml}.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "banco_salidas"))
sys.path.insert(0, str(RAIZ / "benchmark" / "word_excel"))
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))


def _cargar(nombre: str, archivo: str):
    import importlib.util
    sp = importlib.util.spec_from_file_location(nombre, RAIZ / "benchmark" / "banco_salidas" / archivo)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[nombre] = mod
    sp.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--resultados", type=Path, required=True)
    ap.add_argument("--solo", default="")
    ap.add_argument("--repeticiones", type=int, default=1)
    ap.add_argument("--particion", choices=["ajuste", "prueba"])
    ap.add_argument("--tipos", default="hocr,alto")
    a = ap.parse_args()
    os.environ.setdefault("LEGERE_ARENA", "0")
    principal = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or RAIZ)
    os.environ.setdefault("LEGERE_MODELOS", str(principal / "modelos"))
    import legereocr
    assert Path(legereocr.__file__).resolve().parents[1] == RAIZ, legereocr.__file__
    import metricas as M
    medir = _cargar('medir_banco', 'medir.py')
    from legereocr.salidas.alto import alto
    from legereocr.salidas.hocr import hocr
    man = json.loads((a.banco / "manifiesto.json").read_text("utf-8"))
    solo = set(filter(None, a.solo.split(",")))
    xsd = os.environ.get("LEGERE_ALTO_XSD")
    res: dict = {}
    for fila in ("legere", "verdad"):
        for m in man:
            if (solo and m["id"] not in solo) or (a.particion and m["particion"] != a.particion):
                continue
            p = a.docs / "docs" / fila / f"{m['id']}.pkl"
            if not p.is_file():
                continue
            doc = pickle.loads(p.read_bytes())
            v = json.loads((a.banco / "verdad" / f"{m['id']}.json").read_text("utf-8"))
            if fila == "verdad":
                G = _cargar('generar_banco', 'generar.py')
                v = G.verdad_de_pagina(v, a.banco) or v
            vv, _img, ww, hw = medir.preparar_verdad(v)
            carpeta = a.salida / fila / m["id"]
            carpeta.mkdir(parents=True, exist_ok=True)
            fila_res = {"particion": m["particion"]}
            for tipo, fn, nom in [t for t in (("hocr", hocr, "hocr.html"), ("alto", alto, "alto.xml")) if t[0] in a.tipos.split(",")]:
                ts = []
                for _ in range(a.repeticiones):
                    t0 = time.perf_counter()
                    txt = fn(doc)
                    ts.append(time.perf_counter() - t0)
                (carpeta / nom).write_text(txt, "utf-8")
                if tipo == "alto":
                    ok, err = M.validar_alto(txt, Path(xsd)) if xsd else (None, "")
                    leido = M.leer_alto(txt)
                else:
                    ok, err = M.validar_hocr(txt)
                    leido = M.leer_hocr(txt)
                out = {"valido": None if ok is None else float(bool(ok)), "seg": min(ts), "npag": len(doc.paginas)}
                if err:
                    out["error_validacion"] = err
                out.update(M.metricas_estructurales(vv, leido, ww, hw))
                out.update(M.metricas_texto(v.get("texto"), [t for t in (M.norm(q["t"]) for q in leido["palabras"]) if t], False))
                fila_res[tipo] = out
            res.setdefault(fila, {})[m["id"]] = fila_res
    a.resultados.write_text(json.dumps(res, indent=1), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

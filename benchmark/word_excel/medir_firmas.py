r"""Mide ``legereocr.firmado`` (firmas y sellos visuales como dato) con la verdad del generador sintetico.

    benchmark\con_tope.py --gb 8 -- .venv\Scripts\python.exe -I benchmark\word_excel\medir_firmas.py [--sellos]

Por cada documento del manifiesto (todos son paginas de una hoja; los de firma/sello llevan ``verdad.firmas``,
los demas son negativos) y por cada version (``limpio`` y ``degradado``): ``Legere(firmas_visuales=True)``
sobre la imagen. F1 por pagina de "tiene firma" y "tiene sello", exactitud del estado del rotulo
(si/no/dudoso) y costo en s/pag (con y sin la funcion). Sin datos reales.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import comun  # noqa: E402


def f1(tp, fp, fn):
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return round(p, 3), round(r, 3), round(2 * p * r / max(1e-9, p + r), 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sellos", action="store_true", help="tambien lee el texto de los sellos (opt-in aparte)")
    ap.add_argument("--repeticiones", type=int, default=2)
    ap.add_argument("--salida", type=Path, default=None)
    args = ap.parse_args()
    from legereocr import Legere

    manifiesto = json.loads((comun.DATOS / "manifiesto.json").read_text(encoding="utf-8"))
    casos = []
    for m in manifiesto:
        verdad = json.loads(Path(m["verdad"]).read_text(encoding="utf-8"))
        fv = verdad.get("firmas") or {"firma": False, "sello": False, "rotulos": []}
        for variante in ("limpio", "degradado"):
            casos.append((m["id"], variante, m[variante], fv))

    cont = {"firma": [0, 0, 0], "sello": [0, 0, 0]}
    rot_ok = rot_n = 0
    fallos = []
    t_con = t_sin = 0.0
    with Legere(firmas_visuales=True, sellos=args.sellos) as lg_con, Legere(sellos=args.sellos) as lg_sin:
        for id_, variante, ruta, fv in casos:
            for _ in range(args.repeticiones):
                t0 = time.perf_counter()
                lg_sin.analizar(ruta)
                t_sin += time.perf_counter() - t0
            for k in range(args.repeticiones):
                t0 = time.perf_counter()
                doc = lg_con.analizar(ruta)
                t_con += time.perf_counter() - t0
            diag = (doc.paginas[0].diagnostico or {}).get("firmas_visuales") or {}
            clases = {f["clase"] for f in diag.get("figuras", [])}
            for clase in ("firma", "sello"):
                pred, real = clase in clases, bool(fv[clase])
                c = cont[clase]
                c[0] += pred and real
                c[1] += pred and not real
                c[2] += (not pred) and real
                if pred != real:
                    fallos.append(f"{id_}/{variante}: {clase} pred={pred} real={real}")
            esperados = fv.get("rotulos") or []
            if esperados:
                rot_n += 1
                estados = [r["estado"] for r in diag.get("rotulos", [])]
                ok = bool(estados) and estados[0] == esperados[0]
                rot_ok += ok
                if not ok:
                    fallos.append(f"{id_}/{variante}: rotulo estados={estados} esperado={esperados}")
    n_pag = len(casos) * args.repeticiones
    res = {"paginas": len(casos), "sellos_leidos": args.sellos,
           "firma_P_R_F1": f1(*cont["firma"]), "sello_P_R_F1": f1(*cont["sello"]),
           "rotulo_exactitud": f"{rot_ok}/{rot_n}", "fallos": fallos,
           "s_por_pag_con": round(t_con / n_pag, 3), "s_por_pag_sin": round(t_sin / n_pag, 3),
           "costo_s_por_pag": round((t_con - t_sin) / n_pag, 3)}
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if args.salida:
        args.salida.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

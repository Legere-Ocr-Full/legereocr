"""Mide la unión entre páginas de Legere y la regla de Paddle sobre el corpus de ``generar.py``.

Uso (corrida pesada: bajo el tope de memoria; antes verifique >= 16 GB libres):
    python -I benchmark/con_tope.py --gb 8 -- \\
        .venv\\Scripts\\python.exe -I benchmark\\union\\correr.py [--variantes limpio,deg] [--solo caso1,caso2]

Para cada documento y variante (limpio / degradado): OCR de Legere (PDF de imágenes, sin capa de texto) -> tablas
de ``tablas_doc`` -> ``post.union_paginas.analizar``. LA MISMA estructura (tablas con su HTML, bloques de texto con sus
coordenadas, encabezados y pies por franja) se vuelca a JSON y ``paddle_union.py`` (venv de Paddle:
``<venv-paddle>``) le aplica el código real de PaddleX: ``can_merge_tables`` para tablas y
``merge_text_across_page`` para párrafos. Las dos reglas ven, pues, exactamente la misma entrada.
Mide, por salto de página, precisión y recall contra la verdad del PDF. Escribe ``RESULTADOS.json`` y ``RESULTADOS.md``.
"""
from __future__ import annotations

import os
import argparse
import html
import json
import pickle
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "benchmark" / "validacion" / "union_sintetico"
def _paddle_py() -> Path:
    """Python del venv de Paddle; se exige al usarlo, no al importar (las pruebas importan este módulo)."""
    v = os.environ.get("COMPARATIVA_PY_PADDLE")
    if not v:
        sys.exit("Falta la variable de entorno COMPARATIVA_PY_PADDLE (python del venv de Paddle con onnxruntime).")
    return Path(v)
AQUI = Path(__file__).resolve().parent
MARGEN = 0.06


def html_tabla(t) -> str:
    filas = defaultdict(list)
    for c in t.celdas:
        filas[c.fila].append(c)
    out = ["<table>"]
    for f in sorted(filas):
        out.append("<tr>" + "".join(
            f'<td rowspan="{c.rowspan}" colspan="{c.colspan}">{html.escape(c.texto or "")}</td>'
            for c in sorted(filas[f], key=lambda c: c.columna)) + "</tr>")
    out.append("</table>")
    return "".join(out)


def estructura(pagina, tablas) -> list[dict]:
    """Bloques de la página (orden de arriba abajo) en el vocabulario de PaddleX."""
    bloques: list[dict] = []
    for t in tablas:
        bloques.append({"label": "table", "bbox": list(t.caja), "content": html_tabla(t), "text": ""})
    en_tabla = lambda ln: any(t.caja[0] <= (ln.caja[0] + ln.caja[2]) / 2 <= t.caja[2]
                              and t.caja[1] <= (ln.caja[1] + ln.caja[3]) / 2 <= t.caja[3] for t in tablas)
    usadas: set[int] = set()
    grupos = []
    for b in getattr(pagina, "bloques", None) or []:
        grupos.append([ln for ln in b.lineas if ln.texto.strip()])
        usadas.update(id(ln) for ln in b.lineas)
    grupos += [[ln] for ln in pagina.lineas if id(ln) not in usadas and ln.texto.strip()]
    for lns in grupos:
        lns = [ln for ln in lns if not en_tabla(ln)]
        if not lns:
            continue
        lns.sort(key=lambda ln: ln.caja[1])
        cy = sum((ln.caja[1] + ln.caja[3]) / 2 for ln in lns) / len(lns) / max(pagina.alto, 1)
        etiqueta = "header" if cy < MARGEN else "footer" if cy > 1 - MARGEN else "text"
        x0 = min(ln.caja[0] for ln in lns)
        x1 = max(ln.caja[2] for ln in lns)
        texto = " ".join(ln.texto for ln in lns)
        bloques.append({"label": etiqueta, "bbox": [x0, lns[0].caja[1], x1, lns[-1].caja[3]], "content": texto,
                        "text": texto, "start": x0, "end": x1, "seg_start": lns[0].caja[0],
                        "seg_end": lns[-1].caja[2], "n_lineas": len(lns), "width": x1 - x0})
    bloques.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
    return bloques


def correr_legere(manifiesto, variantes, solo, reusar=False):
    """Con ``reusar`` solo hace OCR de lo que falta: relee (documento, tablas) de ``DATOS/cache_ocr`` (se escribe en cada corrida)."""
    from legereocr import Legere
    from legereocr.post import union_paginas
    from legereocr.salidas.tablas_doc import tablas_de_pagina

    ocr = None
    cache = DATOS / "cache_ocr"
    cache.mkdir(parents=True, exist_ok=True)
    pred, estruct = {}, {}
    try:
        for m in manifiesto:
            if solo and m["caso"] not in solo:
                continue
            for var in variantes:
                clave = f"{m['id']}|{var}"
                t0 = time.perf_counter()
                arch = cache / f"{clave.replace('|', '_')}.pkl"
                if reusar and arch.exists():
                    doc, tablas = pickle.loads(arch.read_bytes())
                else:
                    ocr = ocr or Legere()
                    doc, imagenes = ocr._doc_e_imagenes(m["limpio" if var == "limpio" else "degradado"], None, None,
                                                        con_figuras=False, imagen_nativas=True)
                    with imagenes:
                        tablas = {p.indice: tablas_de_pagina(p, imagenes.get(p.indice)) for p in doc.paginas}
                    arch.write_bytes(pickle.dumps((doc, tablas)))
                res = union_paginas.anotar_documento(doc, tablas)
                pred[clave] = {
                    "tabla": sorted({g["paginas"][k] for g in res["tablas"] for k in range(len(g["paginas"]) - 1)}),
                    "parrafo": sorted({e["de"]["pagina"] for e in res["parrafos"]}),
                    "n_tablas_por_pagina": {str(i): len(t) for i, t in tablas.items()},
                    "rechazos": res["rechazos"]}
                estruct[clave] = [estructura(p, tablas[p.indice]) for p in doc.paginas]
                print(clave, f"{time.perf_counter() - t0:.1f}s", pred[clave]["tabla"], pred[clave]["parrafo"], flush=True)
    finally:
        if ocr is not None:
            ocr.cerrar()
    return pred, estruct


def correr_paddle(estruct, ruta: Path) -> dict:
    ruta.write_text(json.dumps(estruct, ensure_ascii=False), encoding="utf-8")
    salida = ruta.with_name("paddle_pred.json")
    r = subprocess.run([str(_paddle_py()), "-I", str(AQUI / "paddle_union.py"), str(ruta), str(salida)],
                       capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-800:])
    return json.loads(salida.read_text(encoding="utf-8"))


def medir(manifiesto, pred_l, pred_p, variantes, solo):
    """Cuenta TP/FP/FN por salto de página, por caso y variante, para tablas y párrafos."""
    cuentas = defaultdict(lambda: defaultdict(int))
    for m in manifiesto:
        if solo and m["caso"] not in solo:
            continue
        verdad = json.loads(Path(m["verdad"]).read_text(encoding="utf-8"))
        for var in variantes:
            clave = f"{m['id']}|{var}"
            for motor, pred in (("legere", pred_l), ("paddle", pred_p)):
                for tipo in ("tabla", "parrafo"):
                    pr = set(pred[clave][tipo])
                    for s in verdad["saltos"]:
                        v = bool(s[f"{tipo}_partida" if tipo == "tabla" else "parrafo_partido"])
                        p = s["salto"] in pr
                        c = cuentas[(motor, tipo, m["caso"], var)]
                        c["tp"] += v and p
                        c["fp"] += (not v) and p
                        c["fn"] += v and (not p)
                        c["tn"] += (not v) and (not p)
    return cuentas


def pr(tp, fp, fn):
    return (tp / (tp + fp) if tp + fp else None), (tp / (tp + fn) if tp + fn else None)


def f(x):
    return "n/a" if x is None else f"{x:.2f}"


def a_markdown(cuentas, variantes, casos) -> str:
    L = ["# Unión entre páginas: Legere contra la regla de Paddle", "",
         "Precisión (P) y recall (R) por salto de página. TP/FP/FN entre paréntesis; `n/a` = no hay positivos (R) o "
         "no hubo predicciones (P).", ""]
    for var in variantes:
        for tipo, titulo in (("tabla", "Tablas"), ("parrafo", "Párrafos")):
            L += [f"## {titulo} - {var}", "", "| Caso | Legere P | Legere R | Paddle P | Paddle R |", "|---|---|---|---|---|"]
            tot = {"legere": [0, 0, 0], "paddle": [0, 0, 0]}
            for caso in casos:
                fila = [f"`{caso}`"]
                for motor in ("legere", "paddle"):
                    c = cuentas.get((motor, tipo, caso, var))
                    if c is None:
                        fila += ["-", "-"]
                        continue
                    p, r = pr(c["tp"], c["fp"], c["fn"])
                    for k, n in enumerate(("tp", "fp", "fn")):
                        tot[motor][k] += c[n]
                    fila += [f"{f(p)} ({c['tp']}/{c['fp']})", f"{f(r)} ({c['tp']}/{c['fn']})"]
                L.append("| " + " | ".join(fila) + " |")
            fila = ["**Total**"]
            for motor in ("legere", "paddle"):
                p, r = pr(*tot[motor])
                fila += [f"**{f(p)}** ({tot[motor][0]}/{tot[motor][1]})", f"**{f(r)}** ({tot[motor][0]}/{tot[motor][2]})"]
            L += ["| " + " | ".join(fila) + " |", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variantes", default="limpio,deg")
    ap.add_argument("--solo", default="")
    ap.add_argument("--reusar", action="store_true", help="sin OCR: reutiliza cache_ocr de la corrida previa")
    ap.add_argument("--solo-legere", action="store_true", help="no vuelve a correr Paddle (usa paddle_pred.json)")
    ap.add_argument("--conjunto", choices=("ajuste", "prueba", "todo"), default="todo",
                    help="prueba = ids con sufijo _pr (generar.py --prueba); ajuste = el resto")
    ap.add_argument("--salida", type=Path, default=AQUI)
    args = ap.parse_args()
    variantes = args.variantes.split(",")
    solo = set(args.solo.split(",")) if args.solo else None
    manifiesto = json.loads((DATOS / "manifiesto.json").read_text(encoding="utf-8"))
    if args.conjunto != "todo":
        manifiesto = [m for m in manifiesto if m["id"].endswith("_pr") == (args.conjunto == "prueba")]
    pred_l, estruct = correr_legere(manifiesto, variantes, solo, args.reusar)
    DATOS.mkdir(parents=True, exist_ok=True)
    if args.solo_legere:
        pred_p = json.loads((DATOS / "paddle_pred.json").read_text(encoding="utf-8"))
    else:
        pred_p = correr_paddle(estruct, DATOS / "estructuras.json")
    cuentas = medir(manifiesto, pred_l, pred_p, variantes, solo)
    casos = list(dict.fromkeys(m["caso"] for m in manifiesto if not solo or m["caso"] in solo))
    (DATOS / "predicciones.json").write_text(json.dumps({"legere": pred_l, "paddle": pred_p}, indent=1), encoding="utf-8")
    md = a_markdown(cuentas, variantes, casos)
    (args.salida / "RESULTADOS.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Corre Legere (Word y Excel) sobre el sintético y la muestra real y mide todo.

Uso (corrida pesada: bajo el tope de memoria):
    python -I benchmark/con_tope.py --gb 8 -- \\
        .venv\\Scripts\\python.exe -I benchmark\\word_excel\\correr.py --etiqueta base [--salida X.json]

Opciones: --solo id1,id2  --sin-real  --sin-sintetico  --sin-paddle  --sin-excel
          --variantes limpio,deg    --reutilizar (no regenera salidas que ya existan)
Escribe ``<salida>.json`` y ``<salida>.md`` (por defecto
``benchmark/validacion/word_excel_sintetico/corridas/<etiqueta>.*``). Los .docx/.xlsx quedan en
``.../salidas/<etiqueta>/``. Las referencias OCR de los escaneos reales se cachean y se
reutilizan entre corridas, así que las corridas son comparables.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import comun  # noqa: E402
import medir  # noqa: E402

RAIZ = comun.RAIZ
CLI = RAIZ / ".venv" / "Scripts" / "legere.exe"
CAMPOS_WORD = ["paginas_ok", "pos_med", "pos_p90", "tam_err_med", "negrita_f1", "img_presentes", "img_iou",
               "teds", "teds_struct", "cer", "palabras_emp"]
CAMPOS_EXCEL = ["num_tipadas_pct", "celdas_f1", "celdas_f1_sinpos", "n_hojas"]
ARRAYS = ("pos_errs", "tam_errs", "img_ious")


# ------------------------------------------------------------------- generación
def generar_salidas(ocr, trabajos: list[dict], con_excel: bool, reutilizar: bool) -> None:
    for t in trabajos:
        t["docx"].parent.mkdir(parents=True, exist_ok=True)
        if not (reutilizar and t["docx"].is_file()):
            t0 = time.perf_counter()
            try:
                ocr.word(t["entrada"], t["docx"])
                t["seg_word"] = round(time.perf_counter() - t0, 2)
            except Exception as e:  # noqa: BLE001
                t["error_word"] = f"{type(e).__name__}: {e}"[:160]
        if not con_excel:
            continue
        if not (reutilizar and t["xlsx"].is_file()):
            t0 = time.perf_counter()
            try:
                if hasattr(ocr, "excel"):
                    ocr.excel(t["entrada"], t["xlsx"])
                else:
                    r = subprocess.run([str(CLI), "excel", str(t["entrada"]), "-o", str(t["xlsx"])],
                                       capture_output=True, text=True, timeout=900)
                    if r.returncode != 0 or not t["xlsx"].is_file():
                        raise RuntimeError((r.stderr or r.stdout or "sin salida")[-120:])
                t["seg_excel"] = round(time.perf_counter() - t0, 2)
            except Exception as e:  # noqa: BLE001
                t["error_excel"] = f"{type(e).__name__}: {e}"[:160]
        print(t["grupo"], t["id"], t.get("seg_word"), t.get("seg_excel"),
              t.get("error_word", ""), t.get("error_excel", ""), flush=True)


def construir_trabajos(args, base: Path, ocr) -> list[dict]:
    trabajos: list[dict] = []
    solo = set(args.solo.split(",")) if args.solo else None
    if not args.sin_sintetico:
        man = json.loads((comun.DATOS / "manifiesto.json").read_text(encoding="utf-8"))
        for m in man:
            if solo and m["id"] not in solo:
                continue
            verdad = json.loads(Path(m["verdad"]).read_text(encoding="utf-8"))
            for var, clave in (("limpio", "limpio"), ("deg", "degradado")):
                if var not in args.variantes.split(","):
                    continue
                grupo = f"sintetico_{var}"
                d = base / grupo
                trabajos.append({"grupo": grupo, "id": m["id"], "entrada": Path(m[clave]),
                                 "docx": d / f"{m['id']}.docx", "xlsx": d / f"{m['id']}.xlsx",
                                 "ref": medir.referencia_de_verdad(verdad), "tablas": verdad["tablas"],
                                 "motor": "legere"})
    if not args.sin_real:
        muestra = json.loads((comun.MUESTRA_REAL / "muestra.json").read_text(encoding="utf-8"))
        for it in muestra:
            if solo and it["id"] not in solo:
                continue
            ruta = Path(it["ruta"])
            if not ruta.is_file():
                continue
            cache = comun.DATOS / "ref_ocr" / f"{it['id']}_{comun.huella(ruta)}.json"
            ref = medir.referencia_ocr(ruta, ocr, cache)
            d = base / "real_legere"
            trabajos.append({"grupo": "real_legere", "id": it["id"], "entrada": ruta, "docx": d / f"{it['id']}.docx",
                             "xlsx": d / f"{it['id']}.xlsx", "ref": ref, "tablas": None, "motor": "legere"})
            pd = comun.MUESTRA_REAL / "paddle"
            if not args.sin_paddle and ((pd / f"{it['id']}.docx").is_file() or (pd / f"{it['id']}.xlsx").is_file()):
                trabajos.append({"grupo": "real_paddle", "id": it["id"], "entrada": ruta,
                                 "docx": pd / f"{it['id']}.docx", "xlsx": pd / f"{it['id']}.xlsx",
                                 "ref": ref, "tablas": None, "motor": "paddle"})
    return trabajos


# ----------------------------------------------------------------------- medición
def medir_trabajos(trabajos: list[dict], base: Path, con_excel: bool) -> list[dict]:
    por_grupo: dict[str, list[dict]] = {}
    for t in trabajos:
        por_grupo.setdefault(t["grupo"], []).append(t)
    pdfs: dict[tuple[str, str], Path | None] = {}
    for g, ts in por_grupo.items():
        archivos = [t["docx"] for t in ts if t["docx"].is_file()]
        if archivos:
            res = comun.convertir_a_pdf(archivos, base / "render" / g)
            for t in ts:
                pdfs[(g, t["id"])] = res.get(t["docx"].stem)
    filas = []
    for t in trabajos:
        fila = {"grupo": t["grupo"], "id": t["id"], "motor": t["motor"]}
        for k in ("seg_word", "seg_excel", "error_word", "error_excel"):
            if k in t:
                fila[k] = t[k]
        if t["docx"].is_file():
            fila["word"] = medir.medir_docx(t["ref"], t["docx"], pdfs.get((t["grupo"], t["id"])))
        elif "error_word" not in fila:
            fila["error_word"] = "sin_docx"
        if con_excel and t["xlsx"].is_file():
            fila["excel"] = medir.medir_xlsx(t["xlsx"], t["tablas"])
        elif con_excel and "error_excel" not in fila:
            fila["error_excel"] = "sin_xlsx"
        filas.append(fila)
    return filas


def _media(vals):
    v = [x for x in vals if x is not None]
    return round(statistics.fmean(v), 4) if v else None


def agregar(filas: list[dict]) -> dict:
    """Agregado por grupo: promedios por documento y percentiles sobre todas las palabras juntas."""
    agg: dict = {}
    for g in sorted({f["grupo"] for f in filas}):
        fs = [f for f in filas if f["grupo"] == g]
        ws = [f["word"] for f in fs if "word" in f and "error" not in f["word"]]
        a: dict = {"n_docs": len(fs), "n_word_ok": len(ws), "n_error_word": len(fs) - len(ws)}
        if ws:
            for c in ("paginas_ok", "negrita_f1", "img_presentes", "img_iou", "teds", "teds_struct", "cer",
                      "palabras_emp"):
                a[c] = _media([w.get(c) for w in ws])
            pos = [e for w in ws for e in w.get("pos_errs", [])]
            tam = [e for w in ws for e in w.get("tam_errs", [])]
            a["pos_med"] = round(statistics.median(pos), 2) if pos else None
            a["pos_p90"] = round(comun.percentil(pos, 0.9), 2) if pos else None
            a["tam_err_med"] = round(statistics.median(tam), 2) if tam else None
            a["cer_med"] = round(statistics.median([w["cer"] for w in ws]), 4)
        xs = [f["excel"] for f in fs if "excel" in f and "error" not in f["excel"]]
        a["n_excel_ok"] = len(xs)
        if xs:
            a["num_tipadas_pct"] = _media([x.get("num_tipadas_pct") for x in xs])
            a["celdas_f1"] = _media([x.get("celdas_f1") for x in xs])
            a["celdas_f1_sinpos"] = _media([x.get("celdas_f1_sinpos") for x in xs])
            a["hojas_media"] = _media([x.get("n_hojas") for x in xs])
            a["a1_largo"] = sum(x.get("a1_largo", 0) for x in xs)
        segs = [f["seg_word"] for f in fs if "seg_word" in f]
        a["seg_word_med"] = round(statistics.median(segs), 2) if segs else None
        agg[g] = a
    return agg


# ------------------------------------------------------------------------ informe
def _f(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def a_markdown(res: dict) -> str:
    L = [f"# Word/Excel: corrida `{res['etiqueta']}` ({res['fecha']})", ""]
    L += ["## Agregado Word (por grupo)", "",
          "| grupo | docs | págs ok | pos med pt | pos p90 pt | tam err pt | negrita F1 | img presentes | img IoU | TEDS | CER | pal. emp. |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g, a in res["agregado"].items():
        L.append(f"| {g} | {a['n_word_ok']}/{a['n_docs']} | {_f(a.get('paginas_ok'))} | {_f(a.get('pos_med'))} | "
                 f"{_f(a.get('pos_p90'))} | {_f(a.get('tam_err_med'))} | {_f(a.get('negrita_f1'))} | "
                 f"{_f(a.get('img_presentes'))} | {_f(a.get('img_iou'))} | {_f(a.get('teds'))} | "
                 f"{_f(a.get('cer'), 3)} | {_f(a.get('palabras_emp'))} |")
    L += ["", "## Agregado Excel", "",
          "| grupo | xlsx ok | números tipados % | celdas F1 | celdas F1 sin pos | hojas (media) | A1 largo | seg word (med) |",
          "|---|---|---|---|---|---|---|---|"]
    for g, a in res["agregado"].items():
        L.append(f"| {g} | {a['n_excel_ok']}/{a['n_docs']} | {_f(a.get('num_tipadas_pct'), 1)} | "
                 f"{_f(a.get('celdas_f1'))} | {_f(a.get('celdas_f1_sinpos'))} | {_f(a.get('hojas_media'), 1)} | "
                 f"{_f(a.get('a1_largo'))} | {_f(a.get('seg_word_med'))} |")
    for g in res["agregado"]:
        L += ["", f"## {g}", "",
              "| id | págs | pos med | pos p90 | tam err | negrita F1 | img pres/IoU | TEDS | CER | tablas ref/hip | xlsx núm% | xlsx F1 | seg |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for f in (x for x in res["docs"] if x["grupo"] == g):
            w, x = f.get("word", {}), f.get("excel", {})
            if "error" in w or not w:
                err = w.get("error") or f.get("error_word", "sin_word")
                L.append(f"| {f['id']} | ERROR: {err} |" + " |" * 11)
                continue
            L.append(f"| {f['id']} | {w['n_paginas_hip']}/{w['n_paginas_ref']} | {_f(w['pos_med'])} | {_f(w['pos_p90'])} | "
                     f"{_f(w['tam_err_med'])} | {_f(w['negrita_f1'])} | {_f(w['img_presentes'])}/{_f(w['img_iou'])} | "
                     f"{_f(w['teds'])} | {_f(w['cer'], 3)} | {_f(w['n_tablas_ref'])}/{w['n_tablas_hip']} | "
                     f"{_f(x.get('num_tipadas_pct'), 1)} | {_f(x.get('celdas_f1'))} | {_f(f.get('seg_word'))} |")
    L += ["", "Notas: con referencia OCR (grupos `real_*`) no hay tamaño, negrita ni TEDS (no hay verdad); "
          "la posición y el CER se miden contra las cajas OCR de Legere sobre el original.", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--etiqueta", default="corrida")
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--solo", default="")
    ap.add_argument("--variantes", default="limpio,deg")
    for o in ("sin-real", "sin-sintetico", "sin-paddle", "sin-excel", "reutilizar"):
        ap.add_argument("--" + o, action="store_true")
    args = ap.parse_args()
    salida = args.salida or comun.DATOS / "corridas" / f"{args.etiqueta}.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    base = comun.DATOS / "salidas" / args.etiqueta
    from legereocr import Legere
    with Legere() as ocr:
        trabajos = construir_trabajos(args, base, ocr)
        propios = [t for t in trabajos if t["motor"] == "legere"]
        generar_salidas(ocr, propios, not args.sin_excel, args.reutilizar)
    filas = medir_trabajos(trabajos, base, not args.sin_excel)
    agregado = agregar(filas)
    for f in filas:
        for k in ("word",):
            for arr in ARRAYS:
                f.get(k, {}).pop(arr, None)
    res = {"etiqueta": args.etiqueta, "fecha": date.today().isoformat(), "agregado": agregado, "docs": filas}
    salida.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    salida.with_suffix(".md").write_text(a_markdown(res), encoding="utf-8")
    print(f"escrito {salida} y {salida.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

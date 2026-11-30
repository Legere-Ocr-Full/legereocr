"""Mide Legere en OmniDocBench y en olmOCR-bench con sus evaluadores oficiales.

    python benchmark/externos/correr.py omnidocbench --muestra 30          # validación rápida
    python benchmark/externos/correr.py omnidocbench --completo            # corrida final (1651 págs)
    python benchmark/externos/correr.py olmocr --muestra 28
    python benchmark/externos/correr.py olmocr --completo                  # corrida final (1403 PDF, 7010 pruebas)

Corre con el Python del repo (``.venv``); el evaluador de cada benchmark vive en su propio venv de
``entornos.py``. Reanudable: las predicciones ya escritas no se repiten (``--rehacer`` las borra).
Predicciones y resultados quedan en ``benchmark/externos/datos/`` (gitignorada).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
DATOS = AQUI / "datos"
ENTORNOS = Path((os.environ.get("LEGERE_EXT_ENTORNOS") or sys.exit("Falta la variable de entorno LEGERE_EXT_ENTORNOS (carpeta con los venvs de los motores externos).")))


def _py(venv: str) -> Path:
    return ENTORNOS / venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _exigir_entorno(venv: str, src: str, quien: str):
    if not _py(venv).exists() or not (ENTORNOS / src).exists():
        sys.exit(f"Falta el entorno de evaluación: python benchmark/externos/entornos.py {quien}")


# ------------------------------------------------------------------ OmniDocBench

def _nombre_md_omni(pred: Path, imagen: str) -> str:
    """Nombre de predicción/GT parejado, acotado para rutas largas de Windows."""
    nombre = Path(imagen).with_suffix(".md").name
    if len(str(pred / nombre)) < 250:
        return nombre
    huella = hashlib.sha1(imagen.encode("utf8")).hexdigest()[:16]
    return f"{Path(imagen).stem[:60]}_{huella}.md"


def _omnidocbench(a):
    import adaptador
    _exigir_entorno("venv_omnidoc", "omnieval_src", "omnidocbench")
    base = DATOS / "omnidocbench"
    descargar = [sys.executable, "-I", str(AQUI / "descargar.py"), "omnidocbench"]
    if a.completo:
        subprocess.run([*descargar, "--todo"], check=True)
    else:
        subprocess.run([*descargar, "--muestra", str(a.muestra), "--idioma", a.idioma,
                        *(["--particion", a.particion] if a.particion else [])], check=True)

    gt = json.loads((base / "OmniDocBench.json").read_text(encoding="utf8"))
    if a.completo:
        paginas = [p for p in gt if not a.idioma or p["page_info"]["page_attribute"].get("language") == a.idioma]
        etiqueta = "completo" + (f"_{a.idioma}" if a.idioma else "")
    else:
        archivo = f"muestra_{a.particion}{a.muestra}.json" if a.particion else "muestra.json"
        nombres = set(json.loads((base / archivo).read_text(encoding="utf8")))
        paginas = [p for p in gt if p["page_info"]["image_path"] in nombres]
        etiqueta = f"muestra{len(paginas)}" + (f"_{a.particion}" if a.particion else "")
    etiqueta += f"_{a.variante}"
    pred = base / "pred" / etiqueta
    if a.rehacer and pred.exists():
        shutil.rmtree(pred)
    pred.mkdir(parents=True, exist_ok=True)

    lg = adaptador.abrir_legere(a.perfil)
    tiempos_f = pred / "_tiempos.json"
    tiempos = json.loads(tiempos_f.read_text()) if tiempos_f.exists() else {}
    errores = {}
    nuevas = 0
    try:
        for i, p in enumerate(paginas, 1):
            img = p["page_info"]["image_path"]
            destino = pred / _nombre_md_omni(pred, img)
            if destino.exists():
                continue
            if a.max_nuevas and nuevas >= a.max_nuevas:
                break
            mds, seg, errs = adaptador.convertir(lg, base / "images" / img, tablas=not a.sin_tablas,
                                                 tablas_html=not a.tablas_pipes, sin_vallas=a.sin_vallas)
            destino.write_text("\n\n".join(mds), encoding="utf8")
            nuevas += 1
            tiempos[img] = round(seg, 2)
            if errs:
                errores[img] = errs
            if i % 10 == 0 or i == len(paginas):
                tiempos_f.write_text(json.dumps(tiempos))
                print(f"  {i}/{len(paginas)}  media {sum(tiempos.values()) / len(tiempos):.1f} s/pág", flush=True)
    finally:
        lg.cerrar()
        tiempos_f.write_text(json.dumps(tiempos))

    pendientes = sum(not (pred / _nombre_md_omni(pred, p["page_info"]["image_path"])).exists()
                     for p in paginas)
    if pendientes:
        print(f"  tanda guardada: {nuevas} nuevas; faltan {pendientes} de {len(paginas)}; no se evalúa aún", flush=True)
        return

    # Alias .jpg: el evaluador quita SIEMPRE 4 caracteres antes de buscar .md;
    # varios identificadores del dataset no tienen extensión y no deben perder sus últimos caracteres.
    paginas_gt = []
    for p in paginas:
        q = dict(p)
        q["page_info"] = dict(p["page_info"])
        nombre_md = _nombre_md_omni(pred, p["page_info"]["image_path"])
        q["page_info"]["image_path"] = str(Path(nombre_md).with_suffix(".jpg"))
        paginas_gt.append(q)
    (base / f"gt_{etiqueta}.json").write_text(json.dumps(paginas_gt, ensure_ascii=False), encoding="utf8")
    metricas_formula = "      - Edit_dist\n" + ("      - CDM\n      cdm_workers: 4\n" if a.cdm else "")
    cfg = f"""end2end_eval:
  metrics:
    text_block:
      metric:
      - Edit_dist
    display_formula:
      metric:
{metricas_formula}    table:
      metric:
      - TEDS
      - Edit_dist
      teds_workers: 8
      timeout_sec: 0
    reading_order:
      metric:
      - Edit_dist
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: {(base / f'gt_{etiqueta}.json').as_posix()}
    prediction:
      data_path: {pred.as_posix()}
    match_method: quick_match
    match_workers: 4
    quick_match_truncated_timeout_sec: 300
    match_timeout_sec: 420
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
"""
    import evaluador_aislado   # copia propia del evaluador por corrida: no comparte result/ con otras

    m = evaluador_aislado.correr(cfg, pred, destino=base / "resultados" / etiqueta, mostrar_salida=True)
    por_idioma = m["text_block"]["page"]["Edit_dist"]
    resumen = {
        "benchmark": "OmniDocBench (dataset v1.6, evaluador 1.6.0)", "etiqueta": etiqueta,
        "paginas": len(paginas), "segundos_por_pagina": round(sum(tiempos.values()) / max(1, len(tiempos)), 2),
        "paginas_con_error": len(errores),
        "texto_edit": m["text_block"]["all"]["Edit_dist"]["ALL_page_avg"],
        "tabla_TEDS": m["table"]["all"]["TEDS"]["all"],
        "tabla_TEDS_estructura": m["table"]["all"]["TEDS_structure_only"]["all"],
        "orden_lectura_edit": m["reading_order"]["all"]["Edit_dist"]["ALL_page_avg"],
        "formula_edit": m["display_formula"]["all"]["Edit_dist"]["ALL_page_avg"],
        "formula_CDM": (m["display_formula"]["all"].get("CDM") or {}).get("all") if a.cdm else None,
        "texto_edit_por_idioma": {k: v for k, v in por_idioma.items() if k.startswith("language:")},
        "texto_edit_por_fuente": {k: v for k, v in por_idioma.items() if k.startswith("data_source:")},
    }
    # Overall oficial = ((1 - TextEdit)*100 + TEDS + CDM)/3. Sin CDM se da la cota con CDM=0 (Legere no lee fórmulas).
    cdm = (resumen["formula_CDM"] or 0.0) * (100 if (resumen["formula_CDM"] or 0) <= 1 else 1)
    teds = resumen["tabla_TEDS"] * (100 if resumen["tabla_TEDS"] <= 1 else 1)
    resumen["overall_con_CDM_0" if not a.cdm else "overall"] = round(((1 - resumen["texto_edit"]) * 100 + teds + cdm) / 3, 2)
    salida = base / "resultados" / etiqueta
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps({k: v for k, v in resumen.items() if not k.startswith("texto_edit_por")}, indent=2))


# ------------------------------------------------------------------ olmOCR-bench

def _olmocr(a):
    import adaptador
    _exigir_entorno("venv_olmocr", "olmocr_src", "olmocr")
    base = DATOS / "olmocr_bench"
    if not (base / "bench_data" / "pdfs").exists():
        subprocess.run([sys.executable, "-I", str(AQUI / "descargar.py"), "olmocr"], check=True)
    completo_dir = base / "bench_data"

    if a.completo:
        dir_bench, etiqueta = completo_dir, "completo"
    else:
        dir_bench = base / f"muestra{a.muestra}"
        etiqueta = f"muestra{a.muestra}"
        if not dir_bench.exists():
            _armar_muestra_olmocr(completo_dir, dir_bench, a.muestra)
    cand_nombre = f"legere_{a.variante}"
    cand = dir_bench / cand_nombre
    if a.rehacer and cand.exists():
        shutil.rmtree(cand)
    cand.mkdir(parents=True, exist_ok=True)

    pdfs = sorted((dir_bench / "pdfs").rglob("*.pdf"))
    lg = adaptador.abrir_legere(a.perfil)
    tiempos_f = cand / "_tiempos.json"
    tiempos = json.loads(tiempos_f.read_text()) if tiempos_f.exists() else {}
    errores = 0
    nuevas = 0
    tmp = base / "_raster"
    try:
        for i, pdf in enumerate(pdfs, 1):
            rel = pdf.relative_to(dir_bench / "pdfs").with_suffix("").as_posix()
            if (cand / f"{rel}_pg1_repeat1.md").exists():
                continue
            if a.max_nuevas and nuevas >= a.max_nuevas:
                break
            fuentes = adaptador.rasterizar_pdf(pdf, tmp, a.dpi) if a.rasterizar else [pdf]
            t_tot = 0.0
            paginas_md: list[str] = []
            for f in fuentes:
                mds, seg, errs = adaptador.convertir(lg, f, tablas=not a.sin_tablas, tablas_html=a.tablas_html, sin_vallas=a.sin_vallas)
                paginas_md += mds
                t_tot += seg
                errores += bool(errs)
            for n, md in enumerate(paginas_md, 1):
                salida = cand / f"{rel}_pg{n}_repeat1.md"
                salida.parent.mkdir(parents=True, exist_ok=True)
                salida.write_text(md, encoding="utf8")
            nuevas += 1
            tiempos[rel] = round(t_tot, 2)
            if i % 10 == 0 or i == len(pdfs):
                tiempos_f.write_text(json.dumps(tiempos))
                print(f"  {i}/{len(pdfs)}  media {sum(tiempos.values()) / len(tiempos):.1f} s/pág", flush=True)
    finally:
        lg.cerrar()
        tiempos_f.write_text(json.dumps(tiempos))
        shutil.rmtree(tmp, ignore_errors=True)

    pendientes = sum(not (cand / f"{p.relative_to(dir_bench / 'pdfs').with_suffix('').as_posix()}_pg1_repeat1.md").exists()
                     for p in pdfs)
    if pendientes:
        print(f"  tanda guardada: {nuevas} nuevas; faltan {pendientes} de {len(pdfs)}; no se evalúa aún", flush=True)
        return

    env = {**os.environ, "PYTHONPATH": str(ENTORNOS / "olmocr_src"), "PYTHONUTF8": "1"}
    p = subprocess.run([str(_py("venv_olmocr")), str(AQUI / "bench_olmocr_win.py"), "--dir", str(dir_bench),
                        "--candidate", cand_nombre], env=env, capture_output=True, text=True, encoding="utf8")
    res_dir = base / "resultados"
    res_dir.mkdir(exist_ok=True)
    (res_dir / f"{etiqueta}_{a.variante}.txt").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr[-3000:], encoding="utf8")
    if p.returncode:
        sys.exit(f"El evaluador falló (ver {res_dir}):\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
    print(p.stdout[-2500:])
    tiempo_medio = sum(tiempos.values()) / max(1, len(tiempos))
    (res_dir / f"{etiqueta}_{a.variante}.json").write_text(json.dumps(
        {"pdfs": len(pdfs), "segundos_por_pdf": round(tiempo_medio, 2), "paginas_con_error": errores}), encoding="utf8")


def _armar_muestra_olmocr(origen: Path, destino: Path, n: int, semilla: int = 20261017):
    """Muestra determinista y estratificada por split: ~n/7 PDF por cada jsonl, con sus pruebas."""
    por_split = max(1, n // 7)
    rnd = random.Random(semilla)
    for jl in sorted(origen.glob("*.jsonl")):
        pruebas = [json.loads(x) for x in jl.read_text(encoding="utf8").splitlines() if x.strip()]
        pdfs = sorted({t["pdf"] for t in pruebas})
        elegidos = set(rnd.sample(pdfs, min(por_split, len(pdfs))))
        (destino).mkdir(parents=True, exist_ok=True)
        with open(destino / jl.name, "w", encoding="utf8") as f:
            for t in pruebas:
                if t["pdf"] in elegidos:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
        for pdf in elegidos:
            d = destino / "pdfs" / pdf
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origen / "pdfs" / pdf, d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("benchmark", choices=["omnidocbench", "olmocr"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--muestra", type=int, help="N páginas/PDF de muestra (estratificada y determinista)")
    g.add_argument("--completo", action="store_true")
    ap.add_argument("--idioma", default=None, help="omnidocbench: filtra por idioma (english|simplified_chinese|en_ch_mixed); "
                    "por defecto: english en la muestra, todos en --completo")
    ap.add_argument("--particion", choices=["ajuste", "prueba"], default=None,
                    help="omnidocbench: muestra tomada solo de esa mitad de las páginas (partición por hash del nombre)")
    ap.add_argument("--perfil", default="maximo")
    ap.add_argument("--variante", default="base", help="etiqueta de la corrida (separa carpetas de salida)")
    ap.add_argument("--sin-tablas", action="store_true", help="sin nivel 3 de tablas")
    ap.add_argument("--tablas-pipes", action="store_true", help="omnidocbench: tablas en pipes en vez de HTML")
    ap.add_argument("--tablas-html", action="store_true", help="olmocr: tablas en HTML en vez de pipes")
    ap.add_argument("--rasterizar", action="store_true", help="olmocr: renderiza el PDF y hace OCR puro (ignora la capa de texto)")
    ap.add_argument("--sin-vallas", action="store_true", help="quita las vallas ``` de bloques monoespaciados y colapsa espacios")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--cdm", action="store_true", help="omnidocbench: calcula CDM (exige TeX Live, ImageMagick, Ghostscript; Linux). Desde Windows usa benchmark/externos/cdm/correr_cdm.py")
    ap.add_argument("--rehacer", action="store_true", help="descarta las predicciones previas de esta variante")
    ap.add_argument("--max-nuevas", type=int, default=0,
                    help="procesa como máximo N páginas/PDF nuevos y pospone la evaluación si faltan (0 = sin tope)")
    a = ap.parse_args()
    if a.max_nuevas < 0:
        ap.error("--max-nuevas debe ser >= 0")
    if a.benchmark == "omnidocbench":
        if a.idioma is None:
            a.idioma = "" if a.completo else "english"
        if not a.completo and a.muestra <= 0:
            ap.error("--muestra debe ser > 0")
        _omnidocbench(a)
    else:
        _olmocr(a)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"total {time.time() - t0:.0f} s")

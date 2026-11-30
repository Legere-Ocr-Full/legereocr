"""Mide las salidas del banco (Legere, Legere con verdad y cada competidor) y las agrega por salida × fila.

Entradas: ``--banco`` (manifiesto.json + verdad/, de ``banco.py``), ``--gen`` (salidas de ``generar.py``: filas ``legere``
y ``verdad``) y, opcional, ``--comp`` (``<motor>/<pagina>/<tipo>.<ext>``: cada motor es una fila más). Todo lo derivado
(renders, PNG, JSON por salida) vive en ``--trabajo`` (fuera del repo).

  python -I -X utf8 benchmark/banco_salidas/medir.py --banco B --gen G [--comp C] --trabajo T --resultados R.json
  python -I -X utf8 benchmark/banco_salidas/medir.py --agregar R.json --md RESULTADOS.md   (solo agrega)

Variables de entorno: LEGERE_CHROME, LEGERE_WSL/LEGERE_WSL_DISTRO (render.py), LEGERE_EXT_ENTORNOS (evaluador oficial
de OmniDocBench, para el Markdown), LEGERE_ALTO_XSD (alto-4-4.xsd de la Biblioteca del Congreso).
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent / "word_excel"))
sys.path.insert(0, str(AQUI.parent / "externos"))

import comun  # noqa: E402
import metricas as M  # noqa: E402
import render as R  # noqa: E402

TIPOS = ["pdf_fiel", "pdf_presentable", "pdf_transcrito", "word", "svg_mixto", "excel", "markdown", "html", "hocr", "alto",
         "layout"]
EXT = {"pdf_fiel": "pdf", "pdf_presentable": "pdf", "pdf_transcrito": "pdf", "word": "docx", "svg_mixto": "svg",
       "excel": "xlsx", "markdown": "md", "html": "html", "hocr": "html", "alto": "xml", "layout": "txt"}
# nombres con que la competencia entrega la misma salida (``competencia/``): tipo -> nombres alternos
ALTERNOS = {"pdf_fiel": ["pdf_buscable.pdf"], "hocr": ["hocr.hocr"]}
LADO_TRABAJO = 1800
# sentido de cada métrica: +1 = más alto es mejor, -1 = más bajo es mejor
SENTIDO = {"iou_palabras": 1, "iou_lineas": 1, "f1_palabras": 1, "cer_orden": -1, "duplicados_pct": -1, "ssim": 1,
           "kb_pagina": -1, "pos_med_pt": -1, "pos_p90_pt": -1, "pct_media_altura": 1, "perdidas": -1, "inventadas": -1,
           "solapes_x100": -1, "var_tam_renglon": -1, "paginas_de_mas": -1, "renglones_distintos_pct": -1,
           "tinta_iou": 1, "celdas_f1": 1, "num_tipadas_pct": 1, "roturas": -1, "valido": 1, "ed_orden": -1,
           "texto_ed": -1, "orden_ed": -1, "teds": 1, "palabras_emparejadas": 1}


# ------------------------------------------------------------------ utilidades
def buscar_archivo(carpeta: Path, tipo: str) -> Path:
    """``<tipo>.<ext>`` o, si no está, el nombre con que la competencia entrega esa salida."""
    base = carpeta / f"{tipo}.{EXT[tipo]}"
    if base.is_file():
        return base
    for alt in ALTERNOS.get(tipo, []):
        if (carpeta / alt).is_file():
            return carpeta / alt
    return base


def leer_imagen(ruta: Path) -> np.ndarray:
    import cv2
    img = cv2.imdecode(np.fromfile(str(ruta), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"imagen ilegible: {ruta.name}")
    return img


def guardar_png(ruta: Path, img: np.ndarray) -> None:
    import cv2
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(str(ruta))


def preparar_verdad(v: dict) -> tuple[dict, np.ndarray, float, float]:
    """Verdad en el marco de trabajo (lado largo <= LADO_TRABAJO) + imagen original reducida + (ancho, alto)."""
    import cv2
    img = leer_imagen(Path(v["imagen"]))
    h0, w0 = img.shape[:2]
    e = min(1.0, LADO_TRABAJO / max(w0, h0))
    ww, hw = round(w0 * e), round(h0 * e)
    if e < 1.0:
        img = cv2.resize(img, (ww, hw), interpolation=cv2.INTER_AREA)
    sx, sy = ww / v["ancho"], hw / v["alto"]
    out = dict(v)
    if v.get("palabras"):
        out["palabras_marco"] = [{"t": p["t"], "c": [p["c"][0] * sx, p["c"][1] * sy, p["c"][2] * sx, p["c"][3] * sy]}
                                 for p in v["palabras"]]
    elif v.get("palabras_pt"):
        pw, ph = v["dims_pt"]
        out["palabras_marco"] = [{"t": p["t"], "c": [p["c"][0] * ww / pw, p["c"][1] * hw / ph,
                                                      p["c"][2] * ww / pw, p["c"][3] * hw / ph]} for p in v["palabras_pt"]]
    else:
        out["palabras_marco"] = None
    return out, img, float(ww), float(hw)


def _palabras_de_pdf(pdf: Path, ww: float, hw: float) -> tuple[list[dict], int]:
    ext = comun.extraer_pdf(pdf)
    dims, palabras = {}, []
    for ip, pg in enumerate(ext["paginas"]):
        dims[ip] = (pg["ancho"], pg["alto"])
        for w in pg["palabras"]:
            palabras.append({"t": w["t"], "c": w["caja"], "p": ip, "tam": w.get("tam")})
    return M.palabras_a_marco(palabras, dims, ww, hw), len(ext["paginas"])


def _texto_layout(ruta: Path) -> list[str]:
    toks = []
    for ln in ruta.read_text("utf-8", errors="replace").splitlines():
        if ln.startswith("=== P"):
            continue
        toks.extend(M._tokens(ln))
    return toks


def _medir_word_excel():
    """``benchmark/word_excel/medir.py`` bajo otro nombre (este módulo también se llama ``medir``)."""
    import importlib.util
    if "medir_word_excel" not in sys.modules:
        spec = importlib.util.spec_from_file_location("medir_word_excel", AQUI.parent / "word_excel" / "medir.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["medir_word_excel"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["medir_word_excel"]


def tokens_markdown(md: str) -> list[str]:
    """Palabras del Markdown sin su sintaxis: marcas de Markdown y etiquetas HTML (tablas ``<td>``, ``<img>``, ``<div>`` de
    PP-StructureV3) fuera, para que una celda pegada a su etiqueta no cuente como palabra distinta."""
    plano = html_lib.unescape(re.sub(r"<[^>]+>", " ", md))
    return [t for t in (M.norm(x) for x in re.sub(r"[#*|>`_\-]+", " ", plano).split()) if t]


# ------------------------------------------------------------------ una salida
def medir_salida(tipo: str, archivo: Path, v: dict, img: np.ndarray, ww: float, hw: float, trabajo: Path,
                 pdf_lo: Path | None, pdf_xlsx: Path | None = None) -> dict:
    """Métricas de UN archivo de salida contra la verdad de su página. Devuelve {} si no aplica."""
    out: dict = {"kb_pagina": round(archivo.stat().st_size / 1024.0, 1)}
    png = trabajo / "png" / f"{tipo}.png"
    try:
        if tipo in ("pdf_fiel", "pdf_presentable", "pdf_transcrito", "word"):
            pdf = archivo if tipo != "word" else pdf_lo
            if pdf is None:
                return {**out, "error": "sin PDF (LibreOffice no convirtió)"}
            hip, n = _palabras_de_pdf(pdf, ww, hw)
            out["paginas"] = n
            out["kb_pagina"] = round(archivo.stat().st_size / 1024.0 / max(n, 1), 1)
            paginas = R.render_pdf(pdf, ancho_objetivo=int(ww))
            if paginas:
                guardar_png(png, paginas[0])
                if tipo == "pdf_presentable":
                    out["ssim"] = M.ssim(img, paginas[0])
                if tipo != "pdf_fiel":
                    out["tinta_iou"] = M.iou_tinta(img, paginas[0])
            if tipo == "pdf_fiel":
                out.update(M.metricas_pdf_fiel(v, hip, ww, hw))
            elif tipo == "pdf_presentable":
                out.update(M.metricas_pdf_fiel(v, hip, ww, hw))
            else:
                out.update(M.metricas_reconstruccion(v, hip, ww, hw, n))
        elif tipo == "svg_mixto":
            hip = R.palabras_svg(archivo, int(ww), int(hw))
            hip = [{**w, "p": 0, "tam": w.get("fs")} for w in hip]
            r = R.render_svg(archivo, png, int(ww), int(hw))
            if r is not None:
                import cv2
                render = leer_imagen(png)
                out["tinta_iou"] = M.iou_tinta(img, render)
            out.update(M.metricas_reconstruccion(v, hip, ww, hw, 1))
        elif tipo == "excel":
            medir_we = _medir_word_excel()
            tablas = v.get("tablas")
            if pdf_xlsx is not None:                    # solo para el panel visual
                pgs = R.render_pdf(pdf_xlsx, ancho_objetivo=int(ww))
                if pgs:
                    guardar_png(png, pgs[0])
            if tablas:
                out.update(medir_we.medir_xlsx(archivo, tablas))
            else:
                return {**out, "n_a": "sin tablas en la verdad"}
        elif tipo == "markdown":
            md = archivo.read_text("utf-8", errors="replace")
            _png, htm = R.render_markdown(archivo, png, int(ww), int(hw))
            out.update(M.roturas_html(md, htm))
            out.update(M.metricas_texto(v.get("texto"), tokens_markdown(md), False))
        elif tipo == "html":
            htm = archivo.read_text("utf-8", errors="replace")
            htm = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", htm)
            plano = html_lib.unescape(re.sub(r"<[^>]+>", " ", htm))
            out.update(M.metricas_texto(v.get("texto"), [t for t in (M.norm(x) for x in plano.split()) if t], False))
        elif tipo in ("hocr", "alto"):
            txt = archivo.read_text("utf-8", errors="replace")
            if tipo == "alto":
                xsd = os.environ.get("LEGERE_ALTO_XSD")
                ok, err = M.validar_alto(txt, Path(xsd)) if xsd else (None, "sin XSD")
                leido = M.leer_alto(txt)
            else:
                ok, err = M.validar_hocr(txt)
                leido = M.leer_hocr(txt)
            out["valido"] = None if ok is None else float(bool(ok))
            if err:
                out["error_validacion"] = err
            out.update(M.metricas_estructurales(v, leido, ww, hw))
            out.update(M.metricas_texto(v.get("texto"), [t for t in (M.norm(p["t"]) for p in leido["palabras"]) if t], False))
        elif tipo == "layout":
            toks = _texto_layout(archivo)
            if v.get("texto") and v.get("orden_fiable"):
                out["ed_orden"] = M.ed_secuencia(M._tokens(v["texto"]), toks)
            out.update(M.metricas_texto(v.get("texto"), toks, False))
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


# ------------------------------------------------------------------ Markdown de OmniDocBench (evaluador oficial)
CONFIG_OMNI = """end2end_eval:
  metrics:
    text_block:
      metric:
      - Edit_dist
    display_formula:
      metric:
      - Edit_dist
    table:
      metric:
      - TEDS
      - Edit_dist
      teds_workers: 4
      timeout_sec: 0
    reading_order:
      metric:
      - Edit_dist
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: {GT}
    prediction:
      data_path: {PRED}
    match_method: quick_match
    match_workers: 4
    quick_match_truncated_timeout_sec: 7200
    match_timeout_sec: 14400
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
"""


def evaluar_omni(fila: str, mds: dict[str, Path], verdades: dict[str, dict], trabajo: Path) -> dict[str, dict]:
    """Corre el evaluador OFICIAL sobre los .md de las páginas OmniDocBench de una fila. Devuelve {id: {texto_ed, orden_ed, teds}}."""
    import shutil
    import evaluador_aislado
    base = Path(os.environ.get("LEGERE_OMNI_BASE") or Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or AQUI.parents[1])
                / "benchmark" / "externos" / "datos" / "omnidocbench")
    gt = json.loads((base / "OmniDocBench.json").read_text("utf8"))
    nombres = {verdades[i]["nombre_original"]: i for i in mds}
    paginas = [p for p in gt if p["page_info"]["image_path"] in nombres]
    pred = evaluador_aislado.carpeta_pred_unica(trabajo / "omni_pred", fila)
    if pred.exists():
        shutil.rmtree(pred)
    pred.mkdir(parents=True)
    for nombre, i in nombres.items():
        shutil.copyfile(mds[i], pred / (Path(nombre).stem + ".md"))
    try:
        m = evaluador_aislado.correr(CONFIG_OMNI, pred, paginas, destino=trabajo / "omni_res" / fila,
                                     extras=("table_per_table_TEDS.json",))
    finally:
        shutil.rmtree(pred, ignore_errors=True)
    res = trabajo / "omni_res" / fila
    pref = pred.name + "_quick_match_"
    texto = json.loads((res / f"{pref}text_block_per_page_edit.json").read_text("utf8"))
    orden = json.loads((res / f"{pref}reading_order_per_page_edit.json").read_text("utf8"))
    teds_tablas = m.get("__extras__", {}).get("table_per_table_TEDS.json", {})
    por_pagina_teds: dict[str, list[float]] = {}
    for k, val in teds_tablas.items():
        por_pagina_teds.setdefault(k.rsplit("_[", 1)[0], []).append(val["TEDS"])
    out = {}
    for nombre, i in nombres.items():
        d: dict = {}
        if nombre in texto:
            d["texto_ed"] = texto[nombre]
        if nombre in orden:
            d["orden_ed"] = orden[nombre]
        if nombre in por_pagina_teds:
            d["teds"] = sum(por_pagina_teds[nombre]) / len(por_pagina_teds[nombre])
        out[i] = d
    out["__global__"] = {"texto_ed": m["text_block"]["all"]["Edit_dist"]["ALL_page_avg"],
                         "orden_ed": m["reading_order"]["all"]["Edit_dist"]["ALL_page_avg"],
                         "teds": m["table"]["all"]["TEDS"]["all"], "teds_timeouts": m.get("__teds_timeouts__", 0)}
    return out


# ------------------------------------------------------------------ agregación
def peor_decil(valores: list[float], sentido: int) -> float | None:
    if not valores:
        return None
    v = sorted(valores, reverse=(sentido < 0))      # los peores primero
    k = max(1, round(len(v) / 10))
    return sum(v[:k]) / k


def agregar(resultados: dict) -> dict:
    """{tipo: {metrica: {fila: {particion: {n, media, peor_decil}}}}}."""
    acum: dict = {}
    for fila, paginas in resultados["filas"].items():
        for pid, tipos in paginas.items():
            part = resultados["paginas"][pid]["particion"]
            for tipo, mets in tipos.items():
                for k, val in mets.items():
                    if isinstance(val, bool) or not isinstance(val, (int, float)) or k in ("paginas",):
                        continue
                    for p in (part, "todo"):
                        acum.setdefault(tipo, {}).setdefault(k, {}).setdefault(fila, {}).setdefault(p, []).append((pid, float(val)))
    out: dict = {}
    for tipo, mets in acum.items():
        for k, filas in mets.items():
            for fila, parts in filas.items():
                for p, vals in parts.items():
                    nums = [x for _, x in vals]
                    out.setdefault(tipo, {}).setdefault(k, {}).setdefault(fila, {})[p] = {
                        "n": len(nums), "media": sum(nums) / len(nums),
                        "peor_decil": peor_decil(nums, SENTIDO.get(k, -1))}
            # lo que pone el OCR: Legere menos Legere con verdad, solo en las páginas que tienen las dos filas
            a, b = filas.get("legere", {}), filas.get("legere_verdad", {})
            for p in a:
                da, db = dict(a[p]), dict(b.get(p, []))
                comunes = [pid for pid in da if pid in db]
                if comunes:
                    out[tipo][k].setdefault("delta_ocr", {})[p] = {
                        "n": len(comunes), "media": sum(da[x] - db[x] for x in comunes) / len(comunes)}
    return out


# ------------------------------------------------------------------ principal
def descubrir_filas(gen: Path, comp: Path | None) -> dict[str, Path]:
    filas = {}
    for fila in ("legere", "verdad"):
        if (gen / fila).is_dir():
            filas["legere_verdad" if fila == "verdad" else "legere"] = gen / fila
    if comp and comp.is_dir():
        for motor in sorted(p for p in comp.iterdir() if p.is_dir() and not p.name.startswith("_")):
            filas[motor.name] = motor
    return filas


def paginas_reducidas(filas: dict[str, Path], verdades: dict) -> dict[str, list[str]]:
    """Páginas que un competidor procesó reducidas (``entrada_reducida_lado_largo_px`` de su ``meta.json``).

    Sus cajas y PDF se normalizan al marco de la página original al medir (``palabras_a_marco`` y ``leer_hocr``/
    ``leer_alto`` usan las dimensiones de la propia salida), así que no hace falta reescalarlas aparte."""
    out: dict[str, list[str]] = {}
    for fila, raiz in filas.items():
        for pid in verdades:
            meta = raiz / pid / "meta.json"
            if meta.is_file():
                try:
                    r = json.loads(meta.read_text("utf-8")).get("entrada_reducida_lado_largo_px")
                except ValueError:
                    r = None
                if r:
                    out.setdefault(fila, []).append(pid)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path)
    ap.add_argument("--gen", type=Path)
    ap.add_argument("--comp", type=Path)
    ap.add_argument("--trabajo", type=Path)
    ap.add_argument("--resultados", type=Path)
    ap.add_argument("--solo", default="")
    ap.add_argument("--tipos", default=",".join(TIPOS))
    ap.add_argument("--sin-omni", action="store_true", help="no corre el evaluador oficial del Markdown")
    ap.add_argument("--rehacer", action="store_true", help="ignora la caché de métricas")
    ap.add_argument("--agregar", type=Path, help="solo agrega un resultados.json ya medido")
    a = ap.parse_args()
    if a.agregar:
        r = json.loads(a.agregar.read_text("utf-8"))
        r["agregado"] = agregar(r)
        a.agregar.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
        return 0
    if not (a.banco and a.gen and a.trabajo and a.resultados):
        ap.error("faltan --banco, --gen, --trabajo y --resultados")
    manifiesto = json.loads((a.banco / "manifiesto.json").read_text("utf-8"))
    solo = set(filter(None, a.solo.split(",")))
    verdades = {m["id"]: json.loads((a.banco / "verdad" / f"{m['id']}.json").read_text("utf-8"))
                for m in manifiesto if not solo or m["id"] in solo}
    tipos = [t for t in a.tipos.split(",") if t in TIPOS]
    filas = descubrir_filas(a.gen, a.comp)
    resultados = {"filas": {f: {} for f in filas},
                  "paginas": {i: {k: v[k] for k in ("banco", "particion", "variante", "verdad_cajas")} for i, v in verdades.items()}}

    # 1) Word y Excel -> PDF por lotes (LibreOffice), una vez por archivo
    pdf_lo: dict[tuple[str, str, str], Path | None] = {}
    for tipo_lo in [t for t in ("word", "excel") if t in tipos]:
        for fila, raiz in filas.items():
            pend = []
            for pid in verdades:
                doc = buscar_archivo(raiz / pid, tipo_lo)
                destino = a.trabajo / "lo" / tipo_lo / fila / f"{pid}.pdf"
                if doc.is_file():
                    if destino.is_file() and not a.rehacer:
                        pdf_lo[(tipo_lo, fila, pid)] = destino
                    else:
                        pend.append((f"{pid}", doc))
            if pend:
                print(f"LibreOffice: {tipo_lo} {fila} {len(pend)} archivos", flush=True)
                res = R.a_pdf_libreoffice_lote(pend, a.trabajo / "lo" / tipo_lo / fila)
                for pid, p in res.items():
                    pdf_lo[(tipo_lo, fila, pid)] = p

    # 2) todo lo demás
    mds_omni: dict[str, dict[str, Path]] = {}
    for fila, raiz in filas.items():
        for pid, vraw in verdades.items():
            carpeta = raiz / pid
            if not carpeta.is_dir():
                continue
            v, img, ww, hw = preparar_verdad(vraw)
            res_pagina: dict = {}
            for tipo in tipos:
                archivo = buscar_archivo(carpeta, tipo)
                if not archivo.is_file():
                    continue
                cache = a.trabajo / "metricas" / fila / pid / f"{tipo}.json"
                previo = json.loads(cache.read_text("utf-8")) if cache.is_file() and not a.rehacer                     and cache.stat().st_mtime > archivo.stat().st_mtime else None
                if previo is not None and "error" not in previo:       # un error no se cachea: se reintenta
                    res_pagina[tipo] = previo
                else:
                    res_pagina[tipo] = medir_salida(tipo, archivo, v, img, ww, hw, a.trabajo / "render" / fila / pid,
                                                    pdf_lo.get(("word", fila, pid)), pdf_lo.get(("excel", fila, pid)))
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    cache.write_text(json.dumps(res_pagina[tipo], ensure_ascii=False), "utf-8")
                if tipo == "markdown" and vraw["banco"] == "omni":
                    mds_omni.setdefault(fila, {})[pid] = archivo
            resultados["filas"][fila][pid] = res_pagina
            print(fila, pid, {t: ("ERR" if "error" in m else "ok") for t, m in res_pagina.items()}, flush=True)

    # 3) Markdown de OmniDocBench con el evaluador oficial
    if not a.sin_omni and os.environ.get("LEGERE_EXT_ENTORNOS"):
        for fila, mds in mds_omni.items():
            try:
                ev = evaluar_omni(fila, mds, verdades, a.trabajo)
            except Exception as exc:  # noqa: BLE001
                print("evaluador oficial falló en", fila, type(exc).__name__, str(exc)[:160], flush=True)
                continue
            resultados.setdefault("omni_global", {})[fila] = ev.pop("__global__")
            for pid, d in ev.items():
                resultados["filas"][fila][pid].setdefault("markdown", {}).update(d)
    resultados["reducidas"] = paginas_reducidas(filas, verdades)
    resultados["agregado"] = agregar(resultados)
    a.resultados.parent.mkdir(parents=True, exist_ok=True)
    a.resultados.write_text(json.dumps(resultados, ensure_ascii=False, indent=1), "utf-8")
    print("listo:", a.resultados)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

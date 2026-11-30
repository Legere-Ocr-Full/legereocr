r"""Descompone el error de fórmulas en bloque de OmniDocBench (las 55 páginas de ``e2e_omnidoc.py``) con cachés.

Etapas (cada una guarda en ``--cache`` y se puede repetir sin re-correr las anteriores):

  ocr      OCR de Legere (``maximo``) una sola vez por página: ``pagina`` (pickle) + imagen corregida (png).
  detectar regiones de fórmula de PP-DocLayout-S, plus-L y V3 (piso 0.2) con su score.
  leer     reconoce LaTeX de un conjunto de cajas: ``--cajas gt|S0.5|L0.5|V30.4|...``, ``--modelo pix2text|formulanet_m``,
           ``--margen 0.03``; guarda ``latex_<nombre>.json`` (cajas + LaTeX + confianza + segundos).
  armar    Markdown de cada página con un conjunto de fórmulas (``--latex nombre``) o con el LaTeX del GT
           (``--latex oraculo``, cajas dadas por ``--cajas``); escribe ``pred/<nombre>/*.md``.
  evaluar  evaluador OFICIAL de OmniDocBench (copia propia en ``--omni``) sobre carpetas de ``pred``.
  filas    resumen por fórmula de un resultado del evaluador (perdidas / espurias / ED).

    .venv\Scripts\python.exe -I -X utf8 benchmark\formulas\descomponer.py ocr
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
def _entorno(nombre: str) -> Path:
    v = os.environ.get(nombre)
    if not v:
        raise SystemExit(f"Falta la variable de entorno {nombre}")
    return Path(v)


BASE = _entorno("LEGERE_OMNIDOC")          # datos de OmniDocBench (images/, gt_f1.json)
TMP = _entorno("LEGERE_FORM_TMP")          # trabajo temporal (cachés, predicciones)
CACHE = TMP / "cache"
MODELOS = _entorno("LEGERE_MODELOS")
OMNI = _entorno("LEGERE_OMNI_EVAL")        # copia propia del evaluador oficial
PY_OMNI = _entorno("LEGERE_PY_OMNI")       # python del entorno del evaluador


def paginas() -> list[dict]:
    return json.loads((BASE / "gt_f1.json").read_text(encoding="utf8"))


def caja_poly(e: dict) -> list[float]:
    xs, ys = e["poly"][0::2], e["poly"][1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def _a_corregida(p: dict, c: list[float]) -> list[float]:
    """Caja de la imagen original a la corregida (rotación de 90 grados y ampliación; sin el deskew)."""
    with open(CACHE / "pagina" / (nombre(p) + ".pkl"), "rb") as f:
        t = pickle.load(f).transformacion
    ancho, alto = p["page_info"]["width"], p["page_info"]["height"]
    x0, y0, x1, y1 = c
    if t.rotacion == 90:
        x0, y0, x1, y1 = alto - y1, x0, alto - y0, x1
    elif t.rotacion == 270:
        x0, y0, x1, y1 = y0, ancho - x1, y1, ancho - x0
    elif t.rotacion == 180:
        x0, y0, x1, y1 = ancho - x1, alto - y1, ancho - x0, alto - y0
    return [x0 * t.escala, y0 * t.escala, x1 * t.escala, y1 * t.escala]


def gt_formulas(p: dict) -> list[dict]:
    return [{"caja": _a_corregida(p, caja_poly(e)), "latex": e["latex"], "id": e["anno_id"]}
            for e in p["layout_dets"] if e["category_type"] == "equation_isolated"]


def iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def inter_sobre_caja(c, g) -> float:
    """Fracción del área de ``c`` que cae dentro de ``g``."""
    x0, y0, x1, y1 = max(c[0], g[0]), max(c[1], g[1]), min(c[2], g[2]), min(c[3], g[3])
    area = (c[2] - c[0]) * (c[3] - c[1])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0) / area if area > 0 else 0.0


def nombre(p: dict) -> str:
    return os.path.basename(p["page_info"]["image_path"])


def imagen(p: dict) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(CACHE / "img" / (nombre(p) + ".png")), np.uint8), 1)


# ---------------------------------------------------------------- etapas
def etapa_ocr(a):
    import adaptador
    from legereocr import ingesta
    (CACHE / "img").mkdir(parents=True, exist_ok=True)
    (CACHE / "pagina").mkdir(parents=True, exist_ok=True)
    lg = adaptador.abrir_legere("maximo")
    info = {}
    try:
        for i, p in enumerate(paginas(), 1):
            n = nombre(p)
            if (CACHE / "pagina" / (n + ".pkl")).exists():
                continue
            (cruda,) = list(ingesta.iterar_paginas(BASE / "images" / n))
            t0 = time.perf_counter()
            pagina, img = lg._procesar_pagina(cruda, devolver_imagen=True)
            seg = time.perf_counter() - t0
            ok, buf = cv2.imencode(".png", img)
            (CACHE / "img" / (n + ".png")).write_bytes(buf.tobytes())
            with open(CACHE / "pagina" / (n + ".pkl"), "wb") as f:
                pickle.dump(pagina, f)
            orig = cv2.imdecode(np.fromfile(str(BASE / "images" / n), np.uint8), 1)
            info[n] = {"seg": round(seg, 2), "corregida": list(img.shape[:2]), "original": list(orig.shape[:2])}
            print(i, n[:30], f"{seg:.1f}s", info[n]["corregida"], info[n]["original"], flush=True)
    finally:
        lg.cerrar()
    (CACHE / "ocr_info.json").write_text(json.dumps(info), encoding="utf8")


def etapa_detectar(a):
    from legereocr.motores.sesiones import crear_sesion
    from legereocr.post.orden_red import detectar_regiones
    from legereocr.tablas.detector import DetectorLayout, DetectorLayoutDETR
    dets = {"S": DetectorLayout(MODELOS / "pp_doclayout_s.onnx"),
            "L": DetectorLayoutDETR(MODELOS / "pp_doclayout_plus_l.onnx")}
    ses_v3 = crear_sesion(MODELOS / "pp_doclayoutv3.onnx")
    salida = {}
    for p in paginas():
        img = imagen(p)
        fila = {}
        for k, d in dets.items():
            t = time.perf_counter()
            fila[k] = [[r.clase, r.confianza, *r.caja] for r in d.regiones(img, 0.2)
                       if r.clase in ("formula", "formula_number")]
            fila[k + "_seg"] = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        fila["V3"] = [[r.clase, r.confianza, *r.caja] for r in detectar_regiones(img, ses_v3, 0.2)
                      if "formula" in r.clase]
        fila["V3_seg"] = round(time.perf_counter() - t, 3)
        salida[nombre(p)] = fila
        print(nombre(p)[:30], {k: len(v) for k, v in fila.items() if isinstance(v, list)}, flush=True)
    (CACHE / "detecciones.json").write_text(json.dumps(salida), encoding="utf8")


def cajas_de(clave: str, p: dict, det: dict) -> list[list[float]]:
    """``gt`` o ``<S|L|V3><umbral>`` (clase formula / display_formula)."""
    if clave == "gt":
        return [f["caja"] for f in gt_formulas(p)]
    for pref in ("V3", "S", "L"):
        if clave.startswith(pref):
            umbral = float(clave[len(pref):])
            clases = ("display_formula",) if pref == "V3" else ("formula",)
            return [r[2:6] for r in det[nombre(p)][pref] if r[0] in clases and r[1] >= umbral]
    raise ValueError(clave)


def recortar(img: np.ndarray, caja, margen: float, margen_px: int = 0) -> np.ndarray:
    alto, ancho = img.shape[:2]
    x0, y0, x1, y1 = caja
    mx, my = (x1 - x0) * margen + margen_px, (y1 - y0) * margen + margen_px
    return img[max(0, int(y0 - my)):min(alto, int(y1 + my) + 1), max(0, int(x0 - mx)):min(ancho, int(x1 + mx) + 1)]


def abrir_reconocedor(modelo: str):
    from legereocr.formulas import ExtractorFormulas
    ext = ExtractorFormulas(MODELOS, modelo=modelo)
    return ext._asegurar()[1]


def etapa_leer(a):
    det = json.loads((CACHE / "detecciones.json").read_text(encoding="utf8"))
    rec = abrir_reconocedor(a.modelo)
    nom = a.nombre or f"{a.cajas}_{a.modelo}_m{a.margen}"
    salida = {}
    for p in paginas():
        img = imagen(p)
        filas = []
        cs = cajas_de(a.cajas, p, det)
        for c in cs:
            if c[2] - c[0] < 10 or c[3] - c[1] < 10:
                continue
            t = time.perf_counter()
            latex, conf = rec.reconocer(recortar(img, c, a.margen, a.margen_px))
            filas.append({"caja": c, "latex": latex, "conf": round(conf, 4), "seg": round(time.perf_counter() - t, 3)})
        salida[nombre(p)] = filas
        print(nombre(p)[:30], len(filas), flush=True)
    (CACHE / f"latex_{nom}.json").write_text(json.dumps(salida, ensure_ascii=False), encoding="utf8")
    print("guardado", nom)


def latex_de(clave: str, p: dict, det: dict | None = None) -> list[dict]:
    """Fórmulas (caja, latex) de un conjunto: ``oraculo:<cajas>`` pone el LaTeX del GT en esas cajas."""
    if clave.startswith("oraculo:"):
        cajas = cajas_de(clave.split(":", 1)[1], p, det)
        asignadas: dict[int, list[dict]] = {}
        for g in sorted(gt_formulas(p), key=lambda g: g["caja"][1]):
            # la caja propia que contiene (>= 50 % del área de la fórmula del GT) con más solape
            puntos = [(inter_sobre_caja(g["caja"], c), i) for i, c in enumerate(cajas)]
            if puntos and max(puntos)[0] >= 0.5:
                asignadas.setdefault(max(puntos)[1], []).append(g)
        return [{"caja": cajas[i], "latex": "\n".join(_sin_delimitadores(g["latex"]) for g in gs), "conf": 1.0}
                for i, gs in sorted(asignadas.items())]
    return json.loads((CACHE / f"latex_{clave}.json").read_text(encoding="utf8"))[nombre(p)]


def _sin_delimitadores(latex: str) -> str:
    t = latex.strip()
    for ini, fin in (("$$", "$$"), (r"\[", r"\]")):
        if t.startswith(ini) and t.endswith(fin) and len(t) >= len(ini) + len(fin):
            t = t[len(ini):-len(fin)]
    return t.strip()


def etapa_armar(a):
    from adaptador import pagina_a_markdown
    from legereocr.tipos import Formula
    det = json.loads((CACHE / "detecciones.json").read_text(encoding="utf8"))
    destino = TMP / "pred" / a.nombre
    if destino.exists():
        shutil.rmtree(destino)
    destino.mkdir(parents=True)
    for p in paginas():
        with open(CACHE / "pagina" / (nombre(p) + ".pkl"), "rb") as f:
            pagina = pickle.load(f)
        fs = [] if a.latex == "ninguna" else latex_de(a.latex, p, det)
        if a.conf_min:
            fs = [f for f in fs if f["conf"] >= a.conf_min]
        pagina.formulas = [Formula(latex=f["latex"], caja=tuple(f["caja"]), confianza=f["conf"]) for f in fs if f["latex"]]
        (destino / (Path(nombre(p)).with_suffix(".md").name)).write_text(pagina_a_markdown(pagina), encoding="utf8")
    print("armado", destino)


def _config(gt: Path, pred: Path, solo_formulas: bool) -> str:
    extra = "" if solo_formulas else """    text_block:
      metric:
      - Edit_dist
    reading_order:
      metric:
      - Edit_dist
"""
    return f"""end2end_eval:
  metrics:
{extra}    display_formula:
      metric:
      - Edit_dist
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: {gt.as_posix()}
    prediction:
      data_path: {pred.as_posix()}
    match_method: quick_match
    match_workers: 4
    quick_match_truncated_timeout_sec: 300
    match_timeout_sec: 420
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
"""


def evaluar_carpeta(nom: str, pred: Path, completo: bool) -> dict:
    cfg = TMP / f"config_{nom}.yaml"
    cfg.write_text(_config(BASE / "gt_f1.json", pred, not completo), encoding="utf8")
    res = OMNI / "result"
    if res.exists():
        shutil.rmtree(res)
    subprocess.run([str(PY_OMNI), "pdf_validation.py", "--config", str(cfg)], cwd=OMNI,
                   env={**os.environ, "PYTHONUTF8": "1"}, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    salida = TMP / "resultados" / nom
    if salida.exists():
        shutil.rmtree(salida)
    shutil.copytree(res, salida)
    m = json.loads(next(salida.glob("*_metric_result.json")).read_text(encoding="utf8"))
    r = {"formula_edit": m["display_formula"]["all"]["Edit_dist"]["ALL_page_avg"]}
    if completo:
        r["texto_edit"] = m["text_block"]["all"]["Edit_dist"]["ALL_page_avg"]
        r["orden_edit"] = m["reading_order"]["all"]["Edit_dist"]["ALL_page_avg"]
    return r


def etapa_evaluar(a):
    registro = TMP / "evaluaciones.json"
    todo = json.loads(registro.read_text(encoding="utf8")) if registro.exists() else {}
    for nom in a.nombres:
        t = time.perf_counter()
        todo[nom] = evaluar_carpeta(nom, TMP / "pred" / nom, a.completo)
        registro.write_text(json.dumps(todo, indent=1), encoding="utf8")
        print(nom, todo[nom], f"{time.perf_counter() - t:.0f}s", flush=True)


def etapa_filas(a):
    from rapidfuzz.distance import Levenshtein  # noqa: F401
    f = next((TMP / "resultados" / a.nombre).glob("*display_formula_result.json"))
    filas = json.loads(f.read_text(encoding="utf8"))
    perdidas = [x for x in filas if not str(x["pred"]).strip()]
    espurias = [x for x in filas if not str(x["gt"]).strip()]
    ambas = [x for x in filas if str(x["pred"]).strip() and str(x["gt"]).strip()]
    ed = [float(x["edit"]) for x in ambas]
    print(json.dumps({"filas": len(filas), "gt_sin_pred": len(perdidas), "pred_sin_gt": len(espurias),
                      "emparejadas": len(ambas), "ed_media_emparejadas": round(float(np.mean(ed)), 4) if ed else None,
                      "ed_mediana": round(float(np.median(ed)), 4) if ed else None}))


def por_pagina(nom: str, metrica: str) -> dict[str, float]:
    f = next((TMP / "resultados" / nom).glob(f"*{metrica}_per_page_edit.json"))
    return json.loads(f.read_text(encoding="utf8"))


def etapa_comparar(a):
    """Diferencia pareada B - A (Edit_dist por página; menor es mejor) con IC95 por bootstrap de páginas."""
    rng = np.random.default_rng(0)
    for metrica in a.metricas:
        x, y = por_pagina(a.a, metrica), por_pagina(a.b, metrica)
        claves = sorted(set(x) & set(y))
        if a.existentes:      # solo las páginas que ya tienen Markdown en esa carpeta de ``pred`` (corrida parcial)
            hechas = {f.stem for f in (TMP / "pred" / a.existentes).glob("*.md") if f.stat().st_mtime <= a.antes_de}
            claves = [k for k in claves if Path(k).stem in hechas]
        d = np.array([y[k] - x[k] for k in claves])
        medias = rng.choice(d, (10000, len(d))).mean(axis=1)
        lo, hi = np.percentile(medias, [2.5, 97.5])
        veredicto = "mejora significativa" if hi < 0 else "empeora significativa" if lo > 0 else "no significativo"
        print(f"{metrica:16s} n={len(d)} A={np.mean([x[k] for k in claves]):.4f} B={np.mean([y[k] for k in claves]):.4f} "
              f"B-A={d.mean():+.4f} IC95 [{lo:+.4f}, {hi:+.4f}] {veredicto}")


def etapa_mezclar(a):
    """Compuerta por confianza: el LaTeX del lector ``rapido`` si su confianza >= umbral; si no, el del ``fuerte``
    (mismas cajas en ambos archivos de ``leer``)."""
    r = json.loads((CACHE / f"latex_{a.rapido}.json").read_text(encoding="utf8"))
    f = json.loads((CACHE / f"latex_{a.fuerte}.json").read_text(encoding="utf8"))
    salida, usadas, total = {}, 0, 0
    for n in r:
        fila = []
        for x, y in zip(r[n], f[n]):
            total += 1
            if x["conf"] >= a.umbral:
                fila.append(x)
            else:
                fila.append(y)
                usadas += 1
        salida[n] = fila
    (CACHE / f"latex_{a.nombre}.json").write_text(json.dumps(salida, ensure_ascii=False), encoding="utf8")
    print(a.nombre, f"{usadas}/{total} fórmulas pasan al lector fuerte")


_ENTORNOS_FILAS = ("aligned", "align", "split", "gathered", "eqnarray", "array")


def filas_de_entorno(latex: str) -> list[str]:
    """Filas de una fórmula que es UN entorno de varias líneas (``aligned``, ``array``...). Si no lo es, ``[latex]``."""
    import re
    t = latex.strip()
    m = re.match(r"\\begin\{(\w+)\*?\}(\{[^}]*\})?", t)
    if not m or m.group(1) not in _ENTORNOS_FILAS or not t.endswith("\\end{" + m.group(1) + "}"):
        return [latex]
    cuerpo = t[m.end():t.rindex("\\end{")]
    filas, nivel, ini, i = [], 0, 0, 0
    while i < len(cuerpo):
        c = cuerpo[i]
        if c == "{":
            nivel += 1
        elif c == "}":
            nivel -= 1
        elif cuerpo.startswith("\\begin", i):
            nivel += 1
        elif cuerpo.startswith("\\end", i):
            nivel -= 1
        elif cuerpo.startswith("\\\\", i) and nivel == 0:
            filas.append(cuerpo[ini:i])
            ini = i + 2
            i += 1
        i += 1
    filas.append(cuerpo[ini:])
    filas = [f.strip() for f in filas if f.strip()]
    return filas if len(filas) >= 2 else [latex]


def etapa_partir(a):
    """Una fórmula por fila de entorno (el GT de OmniDocBench anota cada línea de una ecuación alineada por separado)."""
    ent = json.loads((CACHE / f"latex_{a.entrada}.json").read_text(encoding="utf8"))
    salida, partidas = {}, 0
    for n, fila in ent.items():
        nueva = []
        for x in fila:
            partes = filas_de_entorno(x["latex"])
            partidas += len(partes) > 1
            nueva += [{**x, "latex": q} for q in partes]
        salida[n] = nueva
    (CACHE / f"latex_{a.nombre}.json").write_text(json.dumps(salida, ensure_ascii=False), encoding="utf8")
    print(a.nombre, f"{partidas} fórmulas partidas en filas")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("ocr").set_defaults(f=etapa_ocr)
    sp.add_parser("detectar").set_defaults(f=etapa_detectar)
    s = sp.add_parser("leer")
    s.add_argument("--cajas", required=True)
    s.add_argument("--modelo", default="pix2text")
    s.add_argument("--margen", type=float, default=0.03)
    s.add_argument("--margen-px", type=int, default=0)
    s.add_argument("--nombre", default="")
    s.set_defaults(f=etapa_leer)
    s = sp.add_parser("armar")
    s.add_argument("--nombre", required=True)
    s.add_argument("--latex", required=True)
    s.add_argument("--conf-min", type=float, default=0.0)
    s.set_defaults(f=etapa_armar)
    s = sp.add_parser("evaluar")
    s.add_argument("nombres", nargs="+")
    s.add_argument("--completo", action="store_true")
    s.set_defaults(f=etapa_evaluar)
    s = sp.add_parser("filas")
    s.add_argument("nombre")
    s.set_defaults(f=etapa_filas)
    s = sp.add_parser("partir")
    s.add_argument("--entrada", required=True)
    s.add_argument("--nombre", required=True)
    s.set_defaults(f=etapa_partir)
    s = sp.add_parser("mezclar")
    s.add_argument("--rapido", required=True)
    s.add_argument("--fuerte", required=True)
    s.add_argument("--umbral", type=float, required=True)
    s.add_argument("--nombre", required=True)
    s.set_defaults(f=etapa_mezclar)
    s = sp.add_parser("comparar")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--metricas", nargs="+", default=["display_formula", "text_block", "reading_order"])
    s.add_argument("--existentes", default="")
    s.add_argument("--antes-de", type=float, default=float("inf"), help="época: ignora Markdown escrito después")
    s.set_defaults(f=etapa_comparar)
    a = ap.parse_args()
    a.f(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

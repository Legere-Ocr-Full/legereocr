"""Orden de lectura con columnas: puntúa el orden de las líneas de Legere contra la verdad de OmniDocBench.

Trabaja SIN modelos sobre el caché de páginas (``<LEGERE_OMNI_BASE>/cache_md<LEGERE_MD_CACHE>``: líneas + regiones
de PP-DocLayoutV3 ya calculadas). Por página puntúa, con la verdad = bloques de lectura en su orden:

* CER de lectura del texto en el orden de las líneas (``comun.cer``);
* ``fuera``: fracción (por caracteres) de bloques de la verdad hallados fuera de orden (``brecha_t1.orden_bloques``).

Órdenes: ``heur`` (XY-cut), ``red`` (V3 siempre), ``oraculo`` (``ordenar_auto`` sin preselector = recall perfecto del
preselector) y los de cada candidato de preselector (``oraculo`` si dispara, ``heur`` si no).

Variables: ``LEGERE_OMNI_BASE`` (carpeta de OmniDocBench), ``LEGERE_MD_CACHE`` (sufijo del caché, ``_v3``),
``ORDEN_COL_TRABAJO`` (carpeta de salida de cachés intermedios, fuera del repo).

    python -X utf8 benchmark/markdown/orden_columnas.py puntuar --banco ajuste --salida resultados/orden_col_ajuste.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import statistics
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(RAIZ / "benchmark" / "comparativa" / "vlm_api"))
sys.path.insert(0, str(AQUI))
import comun  # noqa: E402
import brecha_t1 as b1  # noqa: E402

COLUMNAS_ANOT = {"double_column", "three_column", "1andmore_column"}


def _base() -> Path:
    v = os.environ.get("LEGERE_OMNI_BASE")
    if not v:
        sys.exit("falta LEGERE_OMNI_BASE")
    return Path(v)


def seleccion(base: Path, imagenes: Path | None = None, idiomas=("english",)) -> list[dict]:
    """Páginas con verdad de lectura (>= 200 caracteres) sin tablas ni fórmulas aisladas, como ``brecha_t1.ancho``."""
    gt = json.loads((base / "OmniDocBench.json").read_text(encoding="utf8"))
    carpeta = imagenes or (base / "images")
    sel = []
    for p in gt:
        info = p["page_info"]
        cats = {d["category_type"] for d in p["layout_dets"]}
        if info["page_attribute"]["language"] in idiomas and (carpeta / info["image_path"]).exists() \
                and not cats & {"equation_isolated", "table", "table_mask"}:
            cu = sorted((d for d in p["layout_dets"] if d["category_type"] in b1.LECTURA and d.get("text")
                         and not d.get("ignore")), key=lambda d: (d.get("order") is None, d.get("order") or 0))
            texto = "\n".join(d["text"] for d in cu)
            if len(texto) >= 200:
                n = info["image_path"]
                sel.append({"nombre": n, "texto": texto, "bloques": b1.bloques_gt(p),
                            "attr": info["page_attribute"], "ancho": info["width"], "alto": info["height"],
                            "parte": "prueba" if hashlib.sha1(n.encode("utf8")).digest()[-1] & 1 else "ajuste"})
    return sel


def ruta_cache(base: Path, nombre: str, sufijo: str) -> Path:
    return base / f"cache_md{sufijo}" / (hashlib.sha1(nombre.encode("utf8")).hexdigest()[:16] + ".pkl")


def unir(ls) -> str:
    return "\n".join(l.texto for l in ls)


def metricas(pag_gt: dict, lineas) -> dict:
    hip = unir(lineas)
    om = b1.orden_bloques(pag_gt["bloques"], hip)
    return {"cer": comun.cer(pag_gt["texto"], hip), "fuera": om["fuera_de_orden"], "hallado": om["hallado"]}


def ordenes(pag, orden_red, orden_h) -> dict:
    """Líneas en cada orden base: heurística, red siempre, oráculo (auto sin preselector)."""
    L, regs = list(pag.lineas), (getattr(pag, "regiones", None) or [])
    heur = orden_h.ordenar(L, pag.ancho, pag.alto)
    red = orden_red.ordenar_por_regiones(L, regs, pag.ancho, pag.alto)
    conf = orden_red.hay_columnas(L, regs)
    orac = orden_red.ordenar_por_regiones(L, regs, pag.ancho, pag.alto) if conf else heur
    return {"heur": heur, "red": red, "oraculo": orac, "confirma": conf}


def pareado(a: list[float], b: list[float]) -> dict:
    ic = comun.ic95_pareado(a, b)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ic.items()}


def media(x):
    return round(statistics.fmean(x), 4) if x else None


# ---------------------------------------------------------------------------------------------- banco fresco
CUPOS_FRESCO = {"magazine": 30, "newspaper": 30, "academic_literature": 25, "book": 20, "exam_paper": 15,
                "colorful_textbook": 10, "PPT2PDF": 10}


def elegir_fresco(base: Path, semilla: int = 20261023, excluir: frozenset = frozenset(),
                  cupos: dict | None = None) -> list[str]:
    """Páginas en inglés de OmniDocBench que NO están en local (ni en ajuste ni en prueba), estratificadas por tipo."""
    import random
    locales = {p.name for p in (base / "images").iterdir()}
    gt = json.loads((base / "OmniDocBench.json").read_text(encoding="utf8"))
    grupos: dict[str, list[str]] = {}
    for p in gt:
        info, cats = p["page_info"], {d["category_type"] for d in p["layout_dets"]}
        if info["page_attribute"]["language"] != "english" or info["image_path"] in locales | excluir:
            continue
        if cats & {"equation_isolated", "table", "table_mask"}:
            continue
        cu = [d for d in p["layout_dets"] if d["category_type"] in b1.LECTURA and d.get("text") and not d.get("ignore")]
        if len("".join(d["text"] for d in cu)) < 200:
            continue
        grupos.setdefault(info["page_attribute"]["data_source"], []).append(info["image_path"])
    rnd = random.Random(semilla)
    out = []
    for k, cupo in (cupos or CUPOS_FRESCO).items():
        v = sorted(grupos.get(k, []))
        rnd.shuffle(v)
        out += v[:cupo]
    return sorted(out)


def descargar_fresco(destino: Path, semilla: int = 20261023, excluir_lista: Path | None = None) -> None:
    """Baja a ``destino/images`` solo las imágenes elegidas (HTTPS, Hugging Face de los autores; reanudable)."""
    sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
    import descargar as d
    base = _base()
    excluir = frozenset(json.loads(excluir_lista.read_text(encoding="utf8"))) if excluir_lista else frozenset()
    nombres = elegir_fresco(base, semilla, excluir)
    _, archivos = d._listar(d.REPOS["omnidocbench"])
    tam = dict(archivos)
    lote = [("images/" + n, tam.get("images/" + n, 0)) for n in nombres]
    (destino / "images").mkdir(parents=True, exist_ok=True)
    d._lote(d.REPOS["omnidocbench"], lote, destino, "")
    (destino / "lista.json").write_text(json.dumps(nombres), encoding="utf8")
    print(len(nombres), "páginas")


# ---------------------------------------------------------------------------------------------- captura
def capturar(lista: Path, salida: Path) -> None:
    """Corre el pipeline real (perfil ``auto``) sobre ``lista`` (JSON ``[{"id", "ruta"}]``) y guarda, por imagen, las
    líneas ANTES de ordenar, las regiones de PP-DocLayoutV3 y los tiempos (OCR sin orden / red). El pipeline queda
    con la heurística (la captura no cambia nada). Contiene texto: vive FUERA del repo. Pesado: bajo ``con_tope.py``."""
    import time
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_MODELOS_DIR")]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    from legereocr import Legere, post
    from legereocr.post import orden_red
    modelos = os.environ.get("LEGERE_MODELOS_DIR") or os.environ.get("LEGERE_MODELOS")
    lg = Legere(perfil="auto", **({"modelos_dir": modelos} if modelos else {}))
    sesion = orden_red.abrir_sesion(lg._modelos_dir, lg._perfil)
    llamadas: list[dict] = []

    def envuelta(self, lineas, img, ancho, alto):
        t = time.perf_counter()
        regiones = orden_red.detectar_regiones(img, sesion) if len(lineas) > 1 else []
        llamadas.append({"ancho": ancho, "alto": alto, "t_red_ms": round((time.perf_counter() - t) * 1000, 1),
                         "lineas": [[l.texto, round(float(l.confianza), 4), [float(v) for v in l.caja]] for l in lineas],
                         "regiones": [[r.clase, r.confianza, list(r.caja), r.orden] for r in regiones]})
        return post.ordenar(lineas, ancho, alto)

    Legere._ordenar_lineas = envuelta
    items = json.loads(lista.read_text(encoding="utf8"))
    lg.analizar(items[0]["ruta"])   # calentamiento (la llamada queda fuera de la captura)
    with salida.open("w", encoding="utf8") as f:
        for it in items:
            llamadas.clear()
            t = time.perf_counter()
            doc = lg.analizar(it["ruta"])
            seg = time.perf_counter() - t
            f.write(json.dumps({"id": it["id"], "seg_total": round(seg, 3), "llamadas": list(llamadas)},
                               ensure_ascii=False) + "\n")
            f.flush()
    lg.cerrar()
    print("fin", flush=True)


# ---------------------------------------------------------------------------------------------- políticas
import contextlib  # noqa: E402

POLITICAS = ("heur", "heur_lomo", "actual", "solo_lomo", "solo_canal", "nuevo", "v3_todas", "red_siempre")


@contextlib.contextmanager
def _env(**kv):
    previo = {k: os.environ.get(k) for k in kv}
    os.environ.update({k: str(v) for k, v in kv.items()})
    try:
        yield
    finally:
        for k, v in previo.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def aplicar(politica: str, lineas, regs, ancho, alto):
    """(líneas ordenadas, ¿corrió la red?, ¿se usó su orden?) de una política sobre una página capturada."""
    from legereocr.post import orden as oh, orden_red as orr
    lineas = list(lineas)
    lomo, canal = {"heur": (0, 0), "actual": (0, 0), "heur_lomo": (1, 0), "solo_lomo": (1, 0),
                   "solo_canal": (0, 1)}.get(politica, (1, 1))
    with _env(LEGERE_ORDEN_LOMO=lomo, LEGERE_ORDEN_CANAL=canal):
        if politica in ("heur", "heur_lomo"):
            return oh.ordenar(lineas, ancho, alto), False, False
        if politica == "red_siempre":
            return orr.ordenar_por_regiones(lineas, regs, ancho, alto), True, True
        corre = True if politica == "v3_todas" else (len(lineas) > 1 and orr.merece_red(lineas))
        if not corre:
            return oh.ordenar(lineas, ancho, alto), False, False
        usa = orr.hay_columnas(lineas, regs)
        return (orr.ordenar_por_regiones(lineas, regs, ancho, alto) if usa else oh.ordenar(lineas, ancho, alto)), True, usa


def _lineas_json(filas):
    from legereocr.tipos import Linea
    return [Linea(t, tuple(cj), cf, []) for t, cf, cj in filas]


def _regiones_json(filas):
    from legereocr.post.orden_red import Region
    return [Region(a, b, tuple(c), d) for a, b, c, d in filas]


def banco_omni(nombre: str, base: Path, imagenes: Path, cache: Path) -> list[dict]:
    """Páginas de OmniDocBench con líneas y regiones del caché (``analizar.py``) y su verdad."""
    out = []
    for s in seleccion(base, imagenes):
        f = cache / (hashlib.sha1(s["nombre"].encode("utf8")).hexdigest()[:16] + ".pkl")
        if not f.exists():
            continue
        pag = pickle.load(open(f, "rb"))["pagina"]
        out.append({"id": s["nombre"], "banco": nombre, "gt": s, "lineas": list(pag.lineas),
                    "regs": list(getattr(pag, "regiones", None) or []), "w": pag.ancho, "h": pag.alto,
                    "grupo": s["attr"]["data_source"], "parte": s["parte"]})
    return out


def evaluar_omni(banco: list[dict]) -> dict:
    """Por política: CER y ``fuera`` por página, corrida de la red y uso de su orden."""
    res = {p: {} for p in POLITICAS}
    for pg in banco:
        for p in POLITICAS:
            ls, corre, usa = aplicar(p, pg["lineas"], pg["regs"], pg["w"], pg["h"])
            res[p][pg["id"]] = {**metricas(pg["gt"], ls), "corre": corre, "usa": usa}
    return res


def resumen_omni(banco, res) -> dict:
    ids = [pg["id"] for pg in banco]
    grupo = {pg["id"]: pg["grupo"] for pg in banco}
    out = {"n": len(ids)}
    for p in POLITICAS:
        r = res[p]
        out[p] = {"cer": media([r[i]["cer"] for i in ids]), "fuera": media([r[i]["fuera"] for i in ids]),
                  "mediana": round(statistics.median([r[i]["cer"] for i in ids]), 4),
                  "red_%": round(100 * sum(r[i]["corre"] for i in ids) / len(ids), 1),
                  "orden_red_%": round(100 * sum(r[i]["usa"] for i in ids) / len(ids), 1)}
    techo = [min(res["heur"][i]["cer"], res["v3_todas"][i]["cer"]) for i in ids]
    out["techo_por_pagina"] = {"cer": media(techo)}
    for a, b in (("nuevo", "actual"), ("solo_canal", "actual"), ("solo_lomo", "actual"), ("v3_todas", "nuevo"),
                 ("actual", "heur")):
        for campo in ("cer", "fuera"):
            out[f"{a} - {b} [{campo}]"] = pareado([res[a][i][campo] for i in ids], [res[b][i][campo] for i in ids])
    por: dict = {}
    for g in sorted(set(grupo.values())):
        gi = [i for i in ids if grupo[i] == g]
        por[g] = {"n": len(gi), **{p: media([res[p][i]["cer"] for i in gi]) for p in ("heur", "actual", "nuevo", "v3_todas")}}
    out["por_tipo"] = por
    return out


def evaluar_gt(captura: Path, corpus: Path) -> dict:
    """Corpus GT de la compuerta (172 págs.) desde la captura de ``orden_captura_gt.py``: CER micro y por página."""
    sys.path.insert(0, str(RAIZ / "benchmark" / "paddle_a_fondo"))
    import orden_variantes as ov
    from legereocr.post import fusionar
    from rapidfuzz.distance import Levenshtein
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    gt = {it["id"]: ov._plano((corpus / it["gt"]).read_text(encoding="utf-8")) for it in manifest["items"]}
    res = {p: {} for p in POLITICAS}
    for linea in open(captura, encoding="utf-8"):
        r = json.loads(linea)
        if not r["llamadas"]:
            continue
        c = r["llamadas"][-1]
        L, regs = _lineas_json(c["lineas"]), _regiones_json(c["regiones"])
        for p in POLITICAS:
            ls, corre, usa = aplicar(p, L, regs, c["ancho"], c["alto"])
            txt = ov._plano("\n".join(l.texto for l in fusionar(ls) if l.texto))
            d = Levenshtein.distance(gt[r["id"]], txt)
            res[p][f'{r["id"]}|{r["variante"]}'] = {"d": d, "n": len(gt[r["id"]]), "cer": d / max(1, len(gt[r["id"]])),
                                                    "corre": corre, "usa": usa, "t_red": c["t_red_ms"], "txt": txt}
    ids = list(res["heur"])
    out = {"n": len(ids)}
    for p in POLITICAS:
        d = sum(res[p][i]["d"] for i in ids)
        n = sum(res[p][i]["n"] for i in ids)
        out[p] = {"cer_micro": round(d / n, 5), "red_%": round(100 * sum(res[p][i]["corre"] for i in ids) / len(ids), 1),
                  "orden_red_%": round(100 * sum(res[p][i]["usa"] for i in ids) / len(ids), 1)}
    out["paginas_con_texto_distinto_nuevo_vs_actual"] = sum(res["nuevo"][i]["txt"] != res["actual"][i]["txt"] for i in ids)
    for a, b in (("nuevo", "actual"), ("v3_todas", "actual")):
        out[f"{a} - {b} [cer]"] = pareado([res[a][i]["cer"] for i in ids], [res[b][i]["cer"] for i in ids])
    out["t_red_ms_medio_por_pagina_con_red"] = round(statistics.fmean(res["v3_todas"][i]["t_red"] for i in ids), 1)
    return out


def evaluar_xfund(captura: Path) -> dict:
    """XFUND (150 págs.): la métrica oficial (F1 de palabras, CER libre) no depende del orden; se cuenta cuántas
    páginas cambian de orden de líneas, cuántas pagan la red, y que la bolsa de palabras no cambie."""
    from collections import Counter
    filas = [json.loads(l) for l in open(captura, encoding="utf-8")]
    cambia = bolsa = corre_a = corre_n = n = 0
    t_red, t_base = [], []
    for r in filas:
        if not r["llamadas"]:
            continue
        c = r["llamadas"][-1]
        L, regs = _lineas_json(c["lineas"]), _regiones_json(c["regiones"])
        a, ca, _ = aplicar("actual", L, regs, c["ancho"], c["alto"])
        b, cb, _ = aplicar("nuevo", L, regs, c["ancho"], c["alto"])
        n += 1
        corre_a += ca
        corre_n += cb
        cambia += [l.texto for l in a] != [l.texto for l in b]
        bolsa += Counter(" ".join(l.texto for l in a).split()) != Counter(" ".join(l.texto for l in b).split())
        t_red.append(c["t_red_ms"])
        t_base.append(r["seg_total"] * 1000 - c["t_red_ms"])
    return {"n": n, "red_actual_%": round(100 * corre_a / n, 1), "red_nuevo_%": round(100 * corre_n / n, 1),
            "paginas_con_orden_distinto": cambia, "bolsa_de_palabras_distinta": bolsa,
            "ms_pagina_sin_red": round(statistics.fmean(t_base), 1), "ms_red": round(statistics.fmean(t_red), 1)}


def evaluar_dobles(captura: Path, gt: Path) -> dict:
    """Dobles páginas sintéticas (dos páginas de OmniDocBench pegadas con un lomo blanco): la verdad es la izquierda
    entera y luego la derecha. CER del texto en el orden de las líneas por política."""
    from legereocr.post import orden as oh
    verdad = json.loads(gt.read_text(encoding="utf8"))
    res = {p: {} for p in POLITICAS}
    lomo_visto = 0
    for linea in open(captura, encoding="utf-8"):
        r = json.loads(linea)
        if not r["llamadas"]:
            continue
        c = r["llamadas"][-1]
        L, regs = _lineas_json(c["lineas"]), _regiones_json(c["regiones"])
        with _env(LEGERE_ORDEN_LOMO=1):
            lomo_visto += oh.buscar_lomo(L, c["ancho"], c["alto"]) is not None
        for p in POLITICAS:
            ls, _, _ = aplicar(p, L, regs, c["ancho"], c["alto"])
            res[p][r["id"]] = comun.cer(verdad[r["id"]]["texto"], unir(ls))
    ids = list(res["heur"])
    out = {"n": len(ids), "con_lomo_detectado": lomo_visto}
    for p in POLITICAS:
        out[p] = {"cer": media([res[p][i] for i in ids]), "mediana": round(statistics.median([res[p][i] for i in ids]), 4)}
    for a, b in (("heur_lomo", "heur"), ("nuevo", "actual"), ("solo_lomo", "actual"), ("nuevo", "v3_todas")):
        out[f"{a} - {b}"] = pareado([res[a][i] for i in ids], [res[b][i] for i in ids])
    return out


def _evaluar(a) -> None:
    out: dict = {}
    omni = _base()
    sufijo = os.environ.get("LEGERE_MD_CACHE", "_v3")
    b_aj = banco_omni("ajuste", omni, omni / "images", omni / f"cache_md{sufijo}")
    out["ajuste_104"] = resumen_omni(b_aj, evaluar_omni(b_aj))
    fresco = os.environ.get("ORDEN_COL_FRESCO")
    if fresco:
        fr = Path(fresco)
        b_fr = banco_omni("fresca", omni, fr / "images", fr / f"cache_md{sufijo}")
        out["fresca"] = resumen_omni(b_fr, evaluar_omni(b_fr))
    gt_cap = os.environ.get("ORDEN_COL_GT_CAPTURA")
    if gt_cap:
        principal = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or RAIZ)
        out["gt172"] = evaluar_gt(Path(gt_cap), principal / "benchmark" / "fase0" / "corpus")
    dob = os.environ.get("ORDEN_COL_DOBLES")
    if dob:
        d = Path(dob)
        if (d / "captura.jsonl").exists():
            out["dobles"] = evaluar_dobles(d / "captura.jsonl", d / "gt.json")
        if (d / "xfund_captura.jsonl").exists():
            out["xfund"] = evaluar_xfund(d / "xfund_captura.jsonl")
    txt = json.dumps(out, indent=1, ensure_ascii=False)
    print(txt)
    if a.salida:
        a.salida.write_text(txt, encoding="utf8")


def tiempos(lista: Path, salida: Path) -> None:
    """Costo medido del preselector nuevo: para cada imagen de ``lista`` (JSON ``[{"id", "ruta"}]``) corre el pipeline
    real (perfil ``auto``) con ``LEGERE_ORDEN_CANAL=0`` y con ``=1``, alternando el orden entre imágenes. Guarda
    segundos por página y por variante. Con la máquina cargada vale solo como costo RELATIVO. Pesado: bajo ``con_tope.py``."""
    import time
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_MODELOS_DIR")]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    from legereocr import Legere
    modelos = os.environ.get("LEGERE_MODELOS_DIR") or os.environ.get("LEGERE_MODELOS")
    lg = Legere(perfil="auto", **({"modelos_dir": modelos} if modelos else {}))
    items = json.loads(lista.read_text(encoding="utf8"))
    os.environ["LEGERE_ORDEN_CANAL"] = "1"
    lg.analizar(items[0]["ruta"])   # calentamiento (carga la red de orden)
    with salida.open("w", encoding="utf8") as f:
        for k, it in enumerate(items):
            fila = {"id": it["id"]}
            for canal in ("0", "1") if k % 2 == 0 else ("1", "0"):
                os.environ["LEGERE_ORDEN_CANAL"] = canal
                t = time.perf_counter()
                lg.analizar(it["ruta"])
                fila["s_canal" + canal] = round(time.perf_counter() - t, 3)
            f.write(json.dumps(fila) + chr(10))
            f.flush()
    lg.cerrar()
    print("fin", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capturar")
    c.add_argument("lista", type=Path)
    c.add_argument("salida", type=Path)
    t = sub.add_parser("tiempos")
    t.add_argument("lista", type=Path)
    t.add_argument("salida", type=Path)
    e = sub.add_parser("evaluar")
    e.add_argument("--salida", type=Path)
    a = ap.parse_args()
    if a.cmd == "capturar":
        capturar(a.lista, a.salida)
    elif a.cmd == "tiempos":
        tiempos(a.lista, a.salida)
    else:
        _evaluar(a)


if __name__ == "__main__":
    main()

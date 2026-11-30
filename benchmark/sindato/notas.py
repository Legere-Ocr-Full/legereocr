"""Notas al pie y cabeceras (oct-20): clases de V3, umbral por clase y regla geométrica de nota al pie.

    python -I -X utf8 benchmark/sindato/notas.py filas                      # guarda las filas crudas de V3 (score >= piso)
    python -I -X utf8 benchmark/sindato/notas.py barrido --particion prueba # P/R/F1 por configuración y por clase de la verdad
    python -I -X utf8 benchmark/sindato/notas.py efecto --particion ajuste --variantes base,v3,foot0.2

Entorno: el de ``omni.py`` (+ ``LEGERE_MD_CACHE=_v3``, ``LEGERE_MODELOS``). Solo cifras agregadas; sin texto de documentos.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "benchmark" / "markdown"))
import analizar  # noqa: E402
import margenes as mg  # noqa: E402
import omni  # noqa: E402

GT_MARGEN = mg.GT_MARGEN
BASE_V3 = {"header", "footer", "number", "footnote", "header_image", "footer_image"}
CLASES_CUERPO = ("text", "content", "abstract")
CLASES_LIBRES = (None, "text", "content", "paragraph_title", "figure_title", "vision_footnote",
                 "reference_content", "reference", "aside_text")      # donde la regla puede marcar una nota


def _carpeta() -> Path:
    d = omni.trabajo() / "notas"
    d.mkdir(parents=True, exist_ok=True)
    return d


def guardar_filas(particiones=("ajuste", "prueba")) -> None:
    """Filas crudas de PP-DocLayoutV3 por página (score >= piso 0.05), sobre la imagen original."""
    import cv2
    import numpy as np
    from legereocr.motores import layout_v3
    lv = layout_v3.obtener(os.environ["LEGERE_MODELOS"])
    for part in particiones:
        salida = {}
        for n in analizar.paginas_locales(part):
            img = cv2.imdecode(np.fromfile(str(analizar.BASE / "images" / n), dtype=np.uint8), cv2.IMREAD_COLOR)
            salida[n] = {"forma": list(img.shape[:2]), "filas": lv.filas(img).tolist()}
        (_carpeta() / f"filas_{part}.json").write_text(json.dumps(salida), encoding="utf8")
        print(part, len(salida), "paginas", flush=True)


def regiones(filas, umbrales: dict, defecto: float = 0.4):
    """Regiones desde las filas crudas con umbral por clase."""
    from legereocr.post.orden_red import CLASES_V3, Region
    out = []
    for f in filas:
        c = int(f[0])
        if not 0 <= c < len(CLASES_V3):
            continue
        cl = CLASES_V3[c]
        if f[1] >= umbrales.get(cl, defecto):
            out.append(Region(cl, float(f[1]), tuple(map(float, f[2:6])), float(f[6])))
    return sorted(out, key=lambda r: r.orden)


def regla_nota(pagina, regs, h_rel=0.85, tercio=0.67, exige_marca=True):
    """Ids de línea que parecen nota al pie: más pequeñas que el cuerpo, en el último tercio y con marca de nota."""
    cajas = [(r.clase, r.caja) for r in regs if r.clase in CLASES_CUERPO]
    cuerpo = [l.caja[3] - l.caja[1] for l in pagina.lineas
              if mg._smallest((l.caja[0] + l.caja[2]) / 2, (l.caja[1] + l.caja[3]) / 2, cajas) is not None]
    if len(cuerpo) < 3:
        return set()
    med = statistics.median(cuerpo)
    marcas = set("*†‡§¹²³⁴⁵⁶⁷⁸⁹⁰[(")
    out = set()
    for l in pagina.lineas:
        cy = (l.caja[1] + l.caja[3]) / 2
        h = l.caja[3] - l.caja[1]
        t = (l.texto or "").lstrip()
        if cy < tercio * pagina.alto or h >= h_rel * med or not t:
            continue
        if exige_marca and not (t[0].isdigit() or t[0] in marcas):
            continue
        out.add(id(l))
    return out


def barrido(particion: str, configs: dict) -> dict:
    gt = mg._gt(Path(os.environ["LEGERE_OMNI_DATOS"]))
    pad = mg._paddle(particion)
    todas = json.loads((_carpeta() / f"filas_{particion}.json").read_text(encoding="utf8"))
    tp, fp, fn = Counter(), Counter(), Counter()
    rc = defaultdict(Counter)
    paginas = 0
    for n in analizar.paginas_locales(particion):
        if pad and n not in pad:
            continue
        pg = analizar.cargar(n)["pagina"]
        # las filas crudas son de la imagen ORIGINAL: solo valen donde el preprocesado la dejó intacta (sin enderezado ni borde)
        if [pg.alto, pg.ancho] != todas[n]["forma"] or abs(pg.transformacion.deskew_grados) > 1e-6:
            continue
        paginas += 1
        g = gt[n]
        fx, fy = g["page_info"]["width"] / pg.ancho, g["page_info"]["height"] / pg.alto
        cg = [(d["category_type"], mg._bbox(d["poly"])) for d in g["layout_dets"] if d.get("poly")]
        regs_cfg, extra = {}, {}
        for k, cfg in configs.items():
            if k == "paddle":
                regs_cfg[k] = [(l[0], tuple(l[1:5])) for l in (pad[n]["layout"] if pad.get(n) else [])]
                continue
            rs = regiones(todas[n]["filas"], cfg.get("umbrales", {}), cfg.get("defecto", 0.4))
            regs_cfg[k] = [(r.clase, r.caja) for r in rs]
            if cfg.get("regla") is not None:
                extra[k] = regla_nota(pg, rs, **cfg["regla"])
        for ln in pg.lineas:
            cx, cy = (ln.caja[0] + ln.caja[2]) / 2, (ln.caja[1] + ln.caja[3]) / 2
            c_g = mg._smallest(cx * fx, cy * fy, cg)
            gtm = c_g in GT_MARGEN
            for k, cfg in configs.items():
                if k == "paddle":
                    det = mg._smallest(cx * fx, cy * fy, regs_cfg[k]) in mg.PADDLE_MARGEN
                else:
                    cv = mg._smallest(cx, cy, regs_cfg[k])
                    det = cv in cfg.get("clases", BASE_V3)
                    if not det and k in extra and id(ln) in extra[k] and cv in CLASES_LIBRES:
                        det = True
                if det and gtm:
                    tp[k] += 1
                elif det:
                    fp[k] += 1
                elif gtm:
                    fn[k] += 1
                if gtm:
                    rc[c_g][k] += int(det)
            if gtm:
                rc[c_g]["n"] += 1
    r = {"particion": particion, "paginas": paginas, "config": {}, "recall_por_clase": {}}
    for k in configs:
        p, q = tp[k] / max(1, tp[k] + fp[k]), tp[k] / max(1, tp[k] + fn[k])
        r["config"][k] = {"tp": tp[k], "fp": fp[k], "fn": fn[k], "P": round(p, 3), "R": round(q, 3),
                          "F1": round(2 * p * q / max(1e-9, p + q), 3)}
    for c, v in rc.items():
        r["recall_por_clase"][c] = {k: (round(v[k] / v["n"], 3) if k != "n" else v[k]) for k in v}
    return r


def configs_h1() -> dict:
    cf = {"v3_antes": {"clases": {"header", "footer", "number"}}, "v3": {}, "paddle": {}}
    for t in (0.6, 0.5, 0.3, 0.2, 0.15, 0.1):
        cf[f"foot{t}"] = {"umbrales": {"footnote": t}}
    for t in (0.3, 0.2):
        cf[f"head{t}"] = {"umbrales": {"header": t}}
        cf[f"foot{t}_head{t}"] = {"umbrales": {"footnote": t, "header": t}}
    cf["regla"] = {"regla": {}}
    cf["regla_sinmarca"] = {"regla": {"exige_marca": False}}
    cf["regla_h0.95"] = {"regla": {"h_rel": 0.95}}
    cf["regla_h0.75"] = {"regla": {"h_rel": 0.75}}
    return cf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["filas", "barrido"])
    ap.add_argument("--particion", choices=["ajuste", "prueba"])
    a = ap.parse_args()
    if a.modo == "filas":
        guardar_filas()
        return
    r = barrido(a.particion, configs_h1())
    for k, v in r["config"].items():
        print(f"{k:<18} P={v['P']:.3f} R={v['R']:.3f} F1={v['F1']:.3f}  tp={v['tp']} fp={v['fp']} fn={v['fn']}")
    print(json.dumps(r["recall_por_clase"]))
    (AQUI / "resultados").mkdir(exist_ok=True)
    (AQUI / "resultados" / f"notas_barrido_{a.particion}.json").write_text(json.dumps(r, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()

"""Arma el informe en Markdown (solo cifras) a partir de ``resultados.json``.

  python -I -X utf8 benchmark/banco_salidas/informe.py --resultados R.json --salida RESULTADOS.md [--paneles DIR/indice_paneles.json]

Una tabla por salida y por partición: cada celda es «media (peor decil)» de la métrica en esa fila. El techo de cada
métrica está en la columna «ideal». «Legere con verdad» mide el error PROPIO del escritor (OCR perfecto); la columna
«OCR» es Legere menos Legere con verdad, solo en las páginas que tienen las dos filas.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import metricas as _M  # noqa: E402

SENTIDO = _M.cargar_medir().SENTIDO
from paneles import peores_casos  # noqa: E402

NOMBRES = {"pdf_fiel": "PDF fiel (capa de texto sobre el original)", "pdf_presentable": "PDF presentable",
           "pdf_transcrito": "PDF transcrito (reconstrucción visible)", "word": "Word (maqueta)",
           "svg_mixto": "SVG mixto", "excel": "Excel y tablas", "markdown": "Markdown", "html": "HTML",
           "hocr": "hOCR", "alto": "ALTO v4", "layout": "layout.txt"}
# (métrica, ideal, formato)
REPORTE = {
    "pdf_fiel": [("iou_palabras", "1", ".3f"), ("pos_med_pt", "0", ".2f"), ("cer_orden", "0", ".3f"), ("f1_palabras", "1", ".3f"),
                 ("duplicados_pct", "0", ".2f")],
    "pdf_presentable": [("ssim", "1", ".3f"), ("kb_pagina", "menor", ".0f"), ("iou_palabras", "1", ".3f"), ("cer_orden", "0", ".3f"),
                        ("duplicados_pct", "0", ".2f")],
    "pdf_transcrito": [("pos_med_pt", "0", ".2f"), ("pct_media_altura", "100", ".1f"), ("perdidas", "0", ".3f"), ("inventadas", "0", ".3f"),
                       ("solapes_x100", "0", ".2f"), ("var_tam_renglon", "0", ".3f"), ("paginas_de_mas", "0", ".2f"),
                       ("renglones_distintos_pct", "0", ".1f"), ("tinta_iou", "techo = fila con verdad", ".3f")],
    "word": None, "svg_mixto": None,
    "excel": [("celdas_f1", "1", ".3f"), ("num_tipadas_pct", "100", ".1f")],
    "markdown": [("texto_ed", "0", ".3f"), ("orden_ed", "0", ".3f"), ("teds", "1", ".3f"), ("roturas", "0", ".2f"),
                 ("f1_palabras", "1", ".3f")],
    "html": [("f1_palabras", "1", ".3f"), ("perdidas", "0", ".3f"), ("inventadas", "0", ".3f")],
    "hocr": [("valido", "1", ".2f"), ("iou_lineas", "1", ".3f"), ("iou_palabras", "1", ".3f"), ("f1_palabras", "1", ".3f")],
    "alto": None,
    "layout": [("ed_orden", "0", ".3f"), ("f1_palabras", "1", ".3f")],
}
REPORTE["word"] = REPORTE["svg_mixto"] = REPORTE["pdf_transcrito"]
REPORTE["alto"] = REPORTE["hocr"]
ETIQ = {"legere": "Legere", "legere_verdad": "Legere con verdad"}


def celda(agg: dict, tipo: str, metrica: str, fila: str, part: str, fmt: str) -> str:
    d = agg.get(tipo, {}).get(metrica, {}).get(fila, {}).get(part)
    if not d:
        return "—"
    pd = d["peor_decil"]
    return f"{d['media']:{fmt}} ({pd:{fmt}})" if pd is not None else f"{d['media']:{fmt}}"


def delta_ocr(agg: dict, tipo: str, metrica: str, part: str, fmt: str) -> str:
    d = agg.get(tipo, {}).get(metrica, {}).get("delta_ocr", {}).get(part)
    if d:
        return f"{d['media']:+{fmt}}"
    a = agg.get(tipo, {}).get(metrica, {}).get("legere", {}).get(part)
    b = agg.get(tipo, {}).get(metrica, {}).get("legere_verdad", {}).get(part)
    if not a or not b:
        return "—"
    return f"{a['media'] - b['media']:+{fmt}}"


# ------------------------------------------------------------------ Legere contra cada competidor (IC95 pareado)
SIN_COMPARAR = {"kb_pagina"}          # sin sentido de «mejor» para comparar
RESAMPLEOS = 4000


def ic95_pareado(difs: list[float], semilla: int = 7) -> tuple[float, float, float]:
    """Media de las diferencias y su IC95 por bootstrap pareado (remuestreo de páginas)."""
    import numpy as np
    d = np.asarray(difs, dtype=float)
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, len(d), size=(RESAMPLEOS, len(d)))
    medias = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))


def comparar(r: dict, tipo: str, metrica: str, comp: str, part: str) -> dict | None:
    """Legere − competidor en las páginas de la partición donde ambos tienen la métrica."""
    difs = []
    for pid, p in r["paginas"].items():
        if part != "todo" and p["particion"] != part:
            continue
        a = r["filas"].get("legere", {}).get(pid, {}).get(tipo, {}).get(metrica)
        b = r["filas"].get(comp, {}).get(pid, {}).get(tipo, {}).get(metrica)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            difs.append(float(a) - float(b))
    if len(difs) < 3:
        return None
    m, lo, hi = ic95_pareado(difs)
    sent = SENTIDO.get(metrica, -1)
    veredicto = "empate"
    if (sent > 0 and hi < 0) or (sent < 0 and lo > 0):
        veredicto = "pierde"
    elif (sent > 0 and lo > 0) or (sent < 0 and hi < 0):
        veredicto = "gana"
    return {"n": len(difs), "dif": m, "lo": lo, "hi": hi, "veredicto": veredicto}


def metricas_comparables(tipo: str) -> list[tuple[str, str]]:
    return [(m, f) for m, _i, f in REPORTE[tipo] if m not in SIN_COMPARAR]


def tabla_contra(r: dict, tipo: str, comps: list[str]) -> list[str]:
    out = ["**Legere − competidor, páginas comunes** (media y IC95 pareado; «pierde» = el IC no cruza 0 hacia el lado malo "
           "de la métrica):", "", "| Competidor | Métrica | prueba | ajuste |", "|---|---|---|---|"]
    n0 = len(out)
    for comp in comps:
        for metrica, fmt in metricas_comparables(tipo):
            celdas = []
            for part in ("prueba", "ajuste"):
                c = comparar(r, tipo, metrica, comp, part)
                celdas.append("—" if c is None else f"{c['dif']:+{fmt}} [{c['lo']:+{fmt}}, {c['hi']:+{fmt}}] n={c['n']} {c['veredicto']}")
            if any(x != "—" for x in celdas):
                out.append(f"| {ETIQ.get(comp, comp)} | `{metrica}` {'↑' if SENTIDO.get(metrica, -1) > 0 else '↓'} | " + " | ".join(celdas) + " |")
    return out if len(out) > n0 else []


def donde_pierde(r: dict, comps: list[str]) -> list[str]:
    """Lista corta, sin interpretar: salida, métrica y competidor donde Legere pierde con IC que no cruza 0.
    Se cuenta por partición (prueba / ajuste) y sobre todas las páginas comunes."""
    out = ["| Salida | Métrica | Competidor | Legere − comp. (todo) [IC95] | n | prueba | ajuste |", "|---|---|---|---|---|---|---|"]
    n0 = len(out)
    for tipo in REPORTE:
        for comp in comps:
            for metrica, fmt in metricas_comparables(tipo):
                t = comparar(r, tipo, metrica, comp, "todo")
                if t is None:
                    continue
                pr, aj = comparar(r, tipo, metrica, comp, "prueba"), comparar(r, tipo, metrica, comp, "ajuste")
                if "pierde" in (t["veredicto"], pr and pr["veredicto"], aj and aj["veredicto"]):
                    f = lambda c: "—" if c is None else c["veredicto"]  # noqa: E731
                    out.append(f"| {NOMBRES[tipo].split(' (')[0]} | `{metrica}` | {ETIQ.get(comp, comp)} | "
                               f"{t['dif']:+{fmt}} [{t['lo']:+{fmt}}, {t['hi']:+{fmt}}] | {t['n']} | {f(pr)} | {f(aj)} |")
    return out if len(out) > n0 else ["(Legere no pierde con IC95 fuera de 0 en ninguna métrica comparada)"]


def tabla(agg: dict, tipo: str, part: str, filas: list[str]) -> list[str]:
    cab = "| Métrica | Ideal | " + " | ".join(ETIQ.get(f, f) for f in filas) + " | OCR (Legere − con verdad, mismas páginas) |"
    out = [cab, "|" + "---|" * (len(filas) + 3)]
    for metrica, ideal, fmt in REPORTE[tipo]:
        if metrica not in agg.get(tipo, {}):
            continue
        sent = "↑" if SENTIDO.get(metrica, -1) > 0 else "↓"
        out.append(f"| `{metrica}` {sent} | {ideal} | " + " | ".join(celda(agg, tipo, metrica, f, part, fmt) for f in filas)
                   + f" | {delta_ocr(agg, tipo, metrica, part, fmt)} |")
    n = {f: agg.get(tipo, {}).get(REPORTE[tipo][0][0], {}).get(f, {}).get(part, {}).get("n") for f in filas}
    out.append("| páginas (n) | | " + " | ".join(str(n[f] or "—") for f in filas) + " | |")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--paneles", type=Path)
    ap.add_argument("--estado", default="")
    a = ap.parse_args()
    r = json.loads(a.resultados.read_text("utf-8"))
    agg = r["agregado"]
    filas = ["legere", "legere_verdad"] + sorted(f for f in r["filas"] if f not in ("legere", "legere_verdad"))
    filas = [f for f in filas if f in r["filas"]]
    paneles = json.loads(a.paneles.read_text("utf-8")) if a.paneles and a.paneles.is_file() else {}
    L = [f"# Banco de techo de las salidas ({date.today().isoformat()})", ""]
    if a.estado:
        L += [f"Estado: {a.estado}", ""]
    bancos: dict = {}
    for pid, p in r["paginas"].items():
        bancos.setdefault((p["banco"], p["particion"]), 0)
        bancos[(p["banco"], p["particion"])] += 1
    L += ["Páginas: " + ", ".join(f"{b} {q} {n}" for (b, q), n in sorted(bancos.items())) + ".",
          "Cada celda es **media (media del peor decil de páginas)**. ↑ más alto es mejor, ↓ más bajo es mejor.", ""]
    for tipo in REPORTE:
        if tipo not in agg:
            continue
        L += [f"## {NOMBRES[tipo]}", ""]
        for part in ("prueba", "ajuste"):
            L += [f"**{part}**", ""] + tabla(agg, tipo, part, filas) + [""]
        comps = [f for f in filas if f not in ("legere", "legere_verdad")]
        L += tabla_contra(r, tipo, comps) + [""]
        peores = peores_casos(r, tipo, "legere", 10)
        if peores:
            L += ["Los 10 peores casos de Legere (`" + peores[0][2] + "`): " +
                  ", ".join(f"`{p}` {v:.3f}" for p, v, _n in peores), ""]
    comps = [f for f in filas if f not in ("legere", "legere_verdad")]
    if comps:
        L += ["## Dónde Legere pierde contra algún competidor", "",
              "Solo las filas donde, en alguna partición o en todas las páginas comunes, el IC95 pareado de Legere − competidor "
              "no cruza 0 hacia el lado malo de la métrica.", ""] + donde_pierde(r, comps) + [""]
    if r.get("reducidas"):
        L += ["## Páginas que un competidor procesó reducidas", ""]
        L += [f"- {ETIQ.get(f, f)}: {len(v)} de {len(r['paginas'])} páginas (lado largo reducido antes de procesar; las salidas se "
              "normalizan a la página original al medir)." for f, v in r["reducidas"].items()] + [""]
    if r.get("omni_global"):
        L += ["## Markdown: evaluador oficial de OmniDocBench (30 páginas)", "", "| Fila | Texto ED ↓ | Orden ED ↓ | TEDS ↑ |", "|---|---|---|---|"]
        for f, g in r["omni_global"].items():
            L.append(f"| {ETIQ.get(f, f)} | {g['texto_ed']:.4f} | {g['orden_ed']:.4f} | {g['teds']:.3f} |")
        L.append("")
    a.salida.write_text("\n".join(L) + "\n", "utf-8")
    print("escrito", a.salida)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

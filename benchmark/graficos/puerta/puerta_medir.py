"""Mide la puerta de anclaje sobre las salidas de ``puerta_correr.py`` (sin volver a correr el modelo).

    python -I puerta_medir.py CONFIG.json
    CONFIG: {"positivos": {nombre: [verdad_dir, res.json]}, "negativos": {nombre: [res.json, particion|""]},
             "reglas": [{"umbral": .., "min_etiquetas": .., "max_palabras": .., "lado_min": ..}, ..]}

Positivos: RMS-F1 del híbrido SIN puerta contra el híbrido CON puerta (pareado, IC95 por bootstrap).
Negativos: cuántos entregan una tabla del modelo con la puerta puesta (por clase de imagen).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_WT") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "graficos"))
import puntuar as P  # noqa: E402
from g4_medir import celdas_estricta  # noqa: E402

from legereocr.graficos.chart2table import celdas_de_texto  # noqa: E402
from legereocr.graficos.puerta import Regla, juzgar, medir_anclaje  # noqa: E402


def tup(t):
    return [(str(a), str(b), float(c)) for a, b, c in t]


def anclaje_de(x: dict):
    """(celdas, Anclaje) del texto del modelo, o (None, None) si no se llamó al modelo o no dio tabla."""
    if x.get("f2_pasa") or not x.get("texto"):
        return None, None
    celdas = celdas_de_texto(x["texto"], x.get("pc"))
    if not celdas:
        return None, None
    return celdas, medir_anclaje(celdas, [ln[0] for ln in x["lineas"]])


def filas_positivas(nombre: str, verdad_dir: str, res: dict):
    ver = {e["id"]: tup(e["tabla"]) for e in json.loads((Path(verdad_dir) / "verdad.json").read_text(encoding="utf8"))}
    filas = []
    for i, x in res.items():
        if i not in ver:
            continue
        f2 = tup(x["f2"])
        estricta = x.get("texto") and x["tipo"] in ("linea", "barras_v") and "plotqa" in nombre.lower()
        if estricta:
            modelo = tup(celdas_estricta(x["texto"])[0])
        else:
            modelo = tup([[c.categoria, c.serie, c.valor] for c in celdas_de_texto(x["texto"], x.get("pc"))]) if x.get("texto") else []
        celdas, anc = anclaje_de(x)
        hib = f2 if (x["f2_pasa"] or not modelo) else modelo
        filas.append({"id": i, "tipo": x["tipo"], "anc": anc, "llama": celdas is not None,
                      "lado": min(x["alto"], x["ancho"]),
                      "s_f2": P.puntuar_grafico(f2, ver[i])["rms_f1"], "s_hib": P.puntuar_grafico(hib, ver[i])["rms_f1"]})
    return filas


def rechaza(f: dict, regla: Regla) -> bool:
    """¿La puerta descarta la lectura del modelo de esta imagen? (solo si el modelo se llamó y dio tabla)"""
    if not f["llama"]:
        return False
    return f["lado"] < regla.lado_min or bool(juzgar(f["anc"], regla))


def resumen_positivos(filas: list[dict], reglas: list[Regla]) -> list[str]:
    out = ["| regla | n | llama modelo | rechazadas | sin puerta | con puerta | Δ [IC95] |", "|---|---|---|---|---|---|---|"]
    base = [f["s_hib"] for f in filas]
    for r in reglas:
        g = [f["s_f2"] if rechaza(f, r) else f["s_hib"] for f in filas]
        d, lo, hi = P.ic95_dif(g, base)
        out.append(f"| {nombre_regla(r)} | {len(filas)} | {sum(f['llama'] for f in filas)} | "
                   f"{sum(rechaza(f, r) for f in filas)} | {sum(base)/len(base):.3f} | {sum(g)/len(g):.3f} | "
                   f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    return out


def nombre_regla(r: Regla) -> str:
    return f"u{r.umbral:g} n{r.min_etiquetas} p{r.max_palabras:g} l{r.lado_min}"


def filas_negativas(res: dict, particion: str = ""):
    filas = []
    for i, x in res.items():
        if particion and x.get("particion") != particion:
            continue
        celdas, anc = anclaje_de(x)
        filas.append({"id": i, "tipo": x["tipo"], "llama": celdas is not None, "anc": anc, "lado": min(x["alto"], x["ancho"])})
    return filas


def rejilla(cfg: dict) -> None:
    """Todas las combinaciones de la rejilla sobre los positivos (juntos) y los negativos de la partición pedida."""
    import itertools
    pos = []
    for nombre, (vd, rj) in cfg["positivos"].items():
        pos += filas_positivas(nombre, vd, json.loads(Path(rj).read_text(encoding="utf8")))
    neg = []
    for nombre, (rj, part) in cfg["negativos"].items():
        neg += filas_negativas(json.loads(Path(rj).read_text(encoding="utf8")), part)
    g = cfg["rejilla"]
    base = [f["s_hib"] for f in pos]
    clases = ("neg_picture", "neg_text", "neg_table", "grafico_doclaynet")
    print(f"positivos n={len(pos)} (llaman al modelo {sum(f['llama'] for f in pos)}); negativos n={len(neg)}")
    print("| regla | rechaza pos | Δ RMS-F1 [IC95] | " + " | ".join(clases) + " | foto+texto |\n|---|---|---|" + "---|" * (len(clases) + 1))
    for u, n, pm, lm in itertools.product(g["umbral"], g["min_etiquetas"], g["max_palabras"], g["lado_min"]):
        r = Regla(u, n, pm, lm)
        d, lo, hi = P.ic95_dif([f["s_f2"] if rechaza(f, r) else f["s_hib"] for f in pos], base)
        cnt = {c: sum(f["llama"] and not rechaza(f, r) for f in neg if f["tipo"] == c) for c in clases}
        tot = {c: sum(f["tipo"] == c for f in neg) for c in clases}
        ft = cnt["neg_picture"] + cnt["neg_text"]
        print(f"| {nombre_regla(r)} | {sum(rechaza(f, r) for f in pos)} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
              + " | ".join(f"{cnt[c]}/{tot[c]}" for c in clases) + f" | {ft}/{tot['neg_picture'] + tot['neg_text']} |")


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    if "rejilla" in cfg:
        rejilla(cfg)
        return
    reglas = [Regla(**r) for r in cfg["reglas"]]
    for nombre, (vd, rj) in cfg["positivos"].items():
        filas = filas_positivas(nombre, vd, json.loads(Path(rj).read_text(encoding="utf8")))
        print(f"### Positivos {nombre}\n" + "\n".join(resumen_positivos(filas, reglas)) + "\n")
    for nombre, (rj, part) in cfg["negativos"].items():
        filas = filas_negativas(json.loads(Path(rj).read_text(encoding="utf8")), part)
        tipos = sorted({f["tipo"] for f in filas})
        print(f"### Negativos {nombre} {part} (n={len(filas)}); con tabla del modelo y SIN puerta: "
              + ", ".join(f"{t} {sum(f['llama'] for f in filas if f['tipo'] == t)}/{sum(f['tipo'] == t for f in filas)}" for t in tipos))
        print("| regla | " + " | ".join(tipos) + " |\n|---|" + "---|" * len(tipos))
        for r in reglas:
            print(f"| {nombre_regla(r)} | " + " | ".join(
                f"{sum(f['llama'] and not rechaza(f, r) for f in filas if f['tipo'] == t)}/{sum(f['tipo'] == t for f in filas)}"
                for t in tipos) + " |")
        print()


if __name__ == "__main__":
    main()

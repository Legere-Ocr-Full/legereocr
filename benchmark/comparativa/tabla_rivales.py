"""Tablas en Markdown a partir de los JSON de comparar_rivales.py (GT) y puntuar_xfund.py (XFUND y GT libre de orden).

  python -I benchmark/comparativa/tabla_rivales.py --gt s_gt.json --xfund s_xfund.json [--gt-libre s_gt_libre.json]

Solo cifras. Una fila por motor; "S" = IC95 pareado (bootstrap por documento, 1000 remuestras, semilla 42) sin el 0.
"""
import argparse
import json
from pathlib import Path


def sig(d):
    return "S" if d else "ns"


def tabla_gt(p: Path) -> str:
    j = json.loads(p.read_text(encoding="utf-8"))
    cab = "| motor | n | CER global | limpia | leve | media | fuerte | nativo | sintético | WER | Δ CER vs Legere (IC95) |\n|---|---|---|---|---|---|---|---|---|---|---|\n"
    def fila(nombre, n, ag, delta=""):
        g = ag["global"]
        v = ag["por_variante"]
        f = ag["por_fuente"]
        c = lambda x: f"{x.get('cer_micro', float('nan')):.4f}"  # noqa: E731
        return (f"| {nombre} | {n} | {c(g)} | {c(v['limpia'])} | {c(v['leve'])} | {c(v['media'])} | {c(v['fuerte'])} | "
                f"{c(f['nativo'])} | {c(f['sintetico'])} | {g['wer_micro']:.4f} | {delta} |\n")
    out = cab + fila("**Legere equilibrado**", j["legere"]["completo"]["global"]["n"], j["legere"]["completo"])
    for nm, r in j["rivales"].items():
        d = r["delta_rival_menos_legere"]["global"]
        ds = f"{d['delta_cer_micro_observado']:+.4f} [{d['ic95'][0]:+.4f}, {d['ic95'][1]:+.4f}] {sig(d['significativo_al_5pct'])}"
        if r["n"] != j["legere"]["completo"]["global"]["n"]:
            out += fila(f"{nm} (muestra)", r["n"], r["agregados"], ds)
            out += fila("  Legere en esa muestra", r["n"], r["legere_mismas_imagenes"])
        else:
            out += fila(nm, r["n"], r["agregados"], ds)
    return out


def tabla_xf(p: Path, base_nombre: str = "equilibrado") -> str:
    j = json.loads(p.read_text(encoding="utf-8"))
    langs = [k for k in next(iter(j["motores"].values())) if k not in ("global", "s_por_doc_media")]
    out = ("| motor | docs | F1 estricto | F1 laxo | CER libre | " + " | ".join(langs) + " | ΔF1 laxo (IC95) | ΔCER libre (IC95) |\n"
           "|---|---|---|---|---|" + "---|" * len(langs) + "---|---|\n")
    for nm, m in j["motores"].items():
        g = m["global"]
        porl = " | ".join(f"{m[lg]['f1_laxo']:.3f}/{m[lg]['cer_libre']:.3f}" for lg in langs)
        if nm == j["base"]:
            dl = dc = ""
            nombre = f"**Legere {nm}**"
        else:
            d = j["deltas_vs_base"][nm]["global"]
            dl = f"{d['f1_laxo']['delta']:+.4f} [{d['f1_laxo']['ic95'][0]:+.4f}, {d['f1_laxo']['ic95'][1]:+.4f}] {sig(d['f1_laxo']['sig'])}"
            dc = f"{d['cer_libre']['delta']:+.4f} [{d['cer_libre']['ic95'][0]:+.4f}, {d['cer_libre']['ic95'][1]:+.4f}] {sig(d['cer_libre']['sig'])}"
            nombre = nm
        out += f"| {nombre} | {g['n_docs']} | {g['f1_estricto']:.4f} | {g['f1_laxo']:.4f} | {g['cer_libre']:.4f} | {porl} | {dl} | {dc} |\n"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path)
    ap.add_argument("--xfund", type=Path)
    ap.add_argument("--gt-libre", type=Path)
    a = ap.parse_args()
    if a.gt:
        print("### GT fase 0 (CER con orden)\n\n" + tabla_gt(a.gt))
    if a.xfund:
        print("### XFUND (libre de orden; por idioma = F1 laxo/CER libre)\n\n" + tabla_xf(a.xfund))
    if a.gt_libre:
        print("### GT fase 0 libre de orden (por nivel = F1 laxo/CER libre)\n\n" + tabla_xf(a.gt_libre))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

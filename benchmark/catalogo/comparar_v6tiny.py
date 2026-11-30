"""Compara el GT fase 0 (172 imágenes) de varias corridas de Legere: CER/WER micro por estrato y deltas pareados.

Uso:  python -I comparar_v6tiny.py --salida r.json --pares A-B ... --corridas nombre=ruta.json:config ...

Cada corrida es un JSON de `benchmark/fase0/correr_legere.py` (sección `resultados`). Los deltas son A−B de CER micro
con bootstrap pareado por BASE (el de `sintetizar.bootstrap_delta`); negativo = A mejor. No guarda textos.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fase0"))
import sintetizar as sz  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--pares", nargs="+", required=True, help="A-B (nombres)")
    ap.add_argument("--corridas", nargs="+", required=True, help="nombre=ruta.json:config")
    a = ap.parse_args()
    corpus = sz.cargar_corpus()
    filas, textos = {}, {}
    for c in a.corridas:
        nombre, resto = c.split("=", 1)
        ruta, config = resto.rsplit(":", 1) if resto.rsplit(":", 1)[-1].startswith("legere") else (resto, "legere-nivel2")
        datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
        regs = {f"{r['id']}__{r['variante']}": r for r in datos["resultados"] if r["config"] == config}
        filas[nombre] = sz.filas_config(corpus, regs)
        textos[nombre] = {k: r.get("texto") for k, r in regs.items()}
    agregados = {k: sz.agregados_config(v) for k, v in filas.items()}
    conjuntos = {"global": lambda f: True,
                 **{v: (lambda f, v=v: f["variante"] == v) for v in sz.VARIANTES},
                 **{fu: (lambda f, fu=fu: f["fuente"] == fu) for fu in sz.FUENTES}}
    pares = {}
    for p in a.pares:
        na, nb = p.split("-", 1)
        pares[p] = {cn: sz.bootstrap_delta([f for f in filas[na] if fl(f)], [f for f in filas[nb] if fl(f)])
                    for cn, fl in conjuntos.items()}
        comunes = set(textos[na]) & set(textos[nb])
        pares[p]["textos_distintos"] = {"de": sum(textos[na][k] != textos[nb][k] for k in comunes),
                                        "comunes": len(comunes)}
    for k, ag in agregados.items():
        ag.pop("por_variante_fuente", None)
    a.salida.write_text(json.dumps({"agregados": agregados, "pares": pares}, indent=1), encoding="utf-8")
    for k, ag in agregados.items():
        print(k, ag["global"]["cer_micro"], [ag["por_variante"][v]["cer_micro"] for v in sz.VARIANTES], "inc", len(ag["incidencias"]))
    for p, d in pares.items():
        print(p, d["textos_distintos"], {cn: (r["delta_cer_micro_observado"], r["significativo_al_5pct"])
                                         for cn, r in d.items() if cn != "textos_distintos"})
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""CER del GT fase 0 (172 imagenes) de varios motores y deltas pareados (IC95) contra Legere.

Reutiliza ``benchmark/fase0/sintetizar.py`` (mismo CER micro, divisor = largo del GT, Levenshtein sobre texto
aplanado; bootstrap pareado por documento 1000x, semilla 42): el MISMO metodo que la comparativa con Paddle.
Si un motor se corrio sobre una muestra, cada fila se calcula sobre las imagenes que ese motor tiene, y Legere se
recalcula sobre ESAS mismas imagenes (la tabla dice n).

  python -I benchmark/comparativa/comparar_rivales.py --legere equilibrado=a.jsonl \
        --rival rapidocr-defecto=b.jsonl ... --salida X.json

El corpus (gitignorado) se lee de LEGERE_REPO_PRINCIPAL/benchmark/fase0/corpus (por defecto, este repo).
Sin texto de documentos en la salida: solo cifras.
"""
import argparse
import json
import os
import sys
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fase0"))
import sintetizar as sz  # noqa: E402

sz.AQUI = RAIZ / "benchmark" / "fase0"   # el corpus gitignorado vive en el repo principal


def par(s):
    k, v = s.split("=", 1)
    return k, Path(v)


def leer_jsonl(ruta: Path) -> dict:
    regs = {}
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(linea)
            regs[r["clave"]] = r
        except (json.JSONDecodeError, KeyError):
            pass
    return regs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--legere", type=par, required=True)
    ap.add_argument("--rival", nargs="+", type=par, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()

    corpus = sz.cargar_corpus()
    ln, lruta = a.legere
    filas_l = sz.filas_config(corpus, leer_jsonl(lruta))
    conjuntos = {"global": lambda f: True, **{v: (lambda f, v=v: f["variante"] == v) for v in sz.VARIANTES},
                 **{fu: (lambda f, fu=fu: f["fuente"] == fu) for fu in sz.FUENTES}}
    salida = {"legere": {"nombre": ln, "completo": sz.agregados_config(filas_l)}, "rivales": {}}
    for nombre, ruta in a.rival:
        regs = leer_jsonl(ruta)
        filas_r = [f for f in sz.filas_config(corpus, regs) if f["clave"] in regs]
        claves = {f["clave"] for f in filas_r}
        filas_lm = [f for f in filas_l if f["clave"] in claves]
        salida["rivales"][nombre] = {
            "n": len(filas_r),
            "agregados": sz.agregados_config(filas_r),
            "legere_mismas_imagenes": sz.agregados_config(filas_lm),
            "delta_rival_menos_legere": {c: sz.bootstrap_delta(
                [f for f in filas_r if filtro(f)], [f for f in filas_lm if filtro(f)]) for c, filtro in conjuntos.items()
                if any(filtro(f) for f in filas_r)}}
    a.salida.write_text(json.dumps(salida, indent=1), encoding="utf-8")

    cols = ["global", *sz.VARIANTES]
    print("motor | n | " + " | ".join(cols) + " | nativo | sintetico | WER")
    def linea(nm, n, ag):
        fu = ag["por_fuente"]
        print(nm, "|", n, "|", " | ".join(f"{(ag['global'] if c == 'global' else ag['por_variante'][c]).get('cer_micro', float('nan')):.4f}"
                                          for c in cols), "|", " | ".join(f"{fu[x].get('cer_micro', float('nan')):.4f}" for x in sz.FUENTES),
              "|", f"{ag['global']['wer_micro']:.4f}", "| inc:", len(ag["incidencias"]))
    linea("legere-" + ln, len(filas_l), salida["legere"]["completo"])
    for nm, r in salida["rivales"].items():
        linea(nm, r["n"], r["agregados"])
        if r["n"] != len(filas_l):
            linea("  (legere en las mismas)", r["n"], r["legere_mismas_imagenes"])
        for c, d in r["delta_rival_menos_legere"].items():
            print(f"   delta {c:9s} {d['delta_cer_micro_observado']:+.4f} {d['ic95']} {'S' if d['significativo_al_5pct'] else 'ns'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

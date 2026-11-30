"""Comparativo directo Legere vs PaddleOCR sobre el GT fase 0: CER/WER por estrato y deltas pareados.

Reutiliza las funciones de ``sintetizar.py`` (mismo CER micro, mismo divisor, mismo bootstrap pareado por
documento 1000x semilla 42 que el informe de junio). Entradas: JSON de ``correr_legere.py`` (uno por
perfil) y JSONL de ``correr_paddle.py``. Sin texto de documentos: solo cifras.

  python benchmark/fase0/comparar_vs_paddle.py --legere maximo=a.json equilibrado=b.json \\
      --paddle espejo=x.jsonl mejor=y.jsonl servidor=z.jsonl --config-legere legere-nivel2 --salida out.json
"""
import argparse
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import sintetizar as sz  # noqa: E402


def par(s):
    k, v = s.split("=", 1)
    return k, Path(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--legere", nargs="+", type=par, required=True)
    ap.add_argument("--paddle", nargs="+", type=par, required=True)
    ap.add_argument("--config-legere", default="legere-nivel2")
    ap.add_argument("--subconjunto-de", type=Path, default=None,
                    help="JSONL de Paddle cuyas claves definen el subconjunto comun")
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()

    corpus = sz.cargar_corpus()
    filas = {}
    for nombre, ruta in a.legere:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        regs = {f"{r['id']}__{r['variante']}": r for r in datos["resultados"]
                if r["config"] == a.config_legere}
        filas[f"legere-{nombre}"] = sz.filas_config(corpus, regs)
    for nombre, ruta in a.paddle:
        regs = {}
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(linea)
                regs[r["clave"]] = r
            except (json.JSONDecodeError, KeyError):
                pass
        filas[f"paddle-{nombre}"] = sz.filas_config(corpus, regs)

    if a.subconjunto_de:
        claves = set()
        for linea in a.subconjunto_de.read_text(encoding="utf-8").splitlines():
            try:
                claves.add(json.loads(linea)["clave"])
            except (json.JSONDecodeError, KeyError):
                pass
        filas = {k: [f for f in v if f["clave"] in claves] for k, v in filas.items()}
        print(f"subconjunto: {len(claves)} imagenes")
    agregados = {k: sz.agregados_config(v) for k, v in filas.items()}
    pares = {}
    conjuntos = {"global": lambda f: True,
                 **{v: (lambda f, v=v: f["variante"] == v) for v in sz.VARIANTES},
                 **{fu: (lambda f, fu=fu: f["fuente"] == fu) for fu in sz.FUENTES}}
    for ln, _ in a.legere:
        for pn, _ in a.paddle:
            clave = f"legere-{ln} - paddle-{pn}"
            pares[clave] = {}
            for cn, filtro in conjuntos.items():
                fa = [f for f in filas[f"legere-{ln}"] if filtro(f)]
                fb = [f for f in filas[f"paddle-{pn}"] if filtro(f)]
                pares[clave][cn] = sz.bootstrap_delta(fa, fb)
    a.salida.write_text(json.dumps({"agregados": agregados, "pares": pares}, indent=1), encoding="utf-8")

    print("== CER micro (WER micro global) ==")
    cols = ["global", *sz.VARIANTES]
    print("config | " + " | ".join(cols) + " | nativo | sintetico | WER | seg/img")
    for k, ag in agregados.items():
        fu = ag["por_fuente"]
        t = ag["global"]["tiempo_medio_ms"]
        print(k, "|", " | ".join(f"{(ag['global'] if c == 'global' else ag['por_variante'][c])['cer_micro']:.4f}"
                                  for c in cols), "|",
              " | ".join(f"{fu[x]['cer_micro']:.4f}" for x in sz.FUENTES), "|",
              f"{ag['global']['wer_micro']:.4f}", "|", f"{t / 1000:.2f}" if t else "-",
              "| inc:", len(ag["incidencias"]))
    print("\n== deltas CER (legere - paddle; negativo = gana legere) ==")
    for k, d in pares.items():
        print(k)
        for cn, r in d.items():
            sig = "SIG" if r["significativo_al_5pct"] else "ns"
            print(f"   {cn:9s} {r['delta_cer_micro_observado']:+.4f} {r['ic95']} {sig}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

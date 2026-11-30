r"""CER micro y delta pareado (IC95 por documento) de los métodos de pliegue contra su base, en dos conjuntos:
``fuerte25`` (las 25 páginas «fuerte» con Folding) y ``pliegue43`` (el efecto aislado sobre las 43 bases).

Uso: .venv\Scripts\python.exe -I benchmark\restauracion\comparar_pliegues.py pl_a pl_b [...]
(``pl_X`` lee ``resultados/pl_X_fuerte.json`` y ``pl_X_pliegue.json``). Las bases salen de ``base.json`` y ``tipos.json``.
"""
import os
import json
import statistics
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "fase0"))
import sintetizar as S  # noqa: E402

RES = AQUI / "resultados"
corpus = S.cargar_corpus()
fold = [k for k, v in json.loads(Path((os.environ.get("LEGERE_REST_TIPOS") or sys.exit("Falta la variable de entorno LEGERE_REST_TIPOS (carpeta de salida de degradar_por_tipo.py)."))) / "etiquetas_fuerte.json".read_text(encoding="utf-8")).items()
        if v["disparos"].get("Folding")]


def regs(nombre):
    d = json.loads((RES / f"{nombre}.json").read_text(encoding="utf-8"))
    return {f"{r['id']}__{r['variante']}": r for r in d["resultados"]}


def filas(r, variante, ids):
    sub = {i: dict(corpus[i], variantes=[variante]) for i in ids if f"{i}__{variante}" in r}
    return S.filas_config(sub, r)


conjuntos = {"fuerte25": ("fuerte", fold, "base", "pl_{}_fuerte"),
             "pliegue43": ("pliegue", list(corpus), "tipos", "pl_{}_pliegue")}
for nombre, (var, ids, base, plant) in conjuntos.items():
    fb = filas(regs(base), var, ids)
    rb = S._resumen(fb)
    print(f"[{nombre}] base n={rb['n']} CER={rb['cer_micro']:.4f} s/pag={rb['tiempo_medio_ms']/1000:.2f}")
    for m in sys.argv[1:]:
        ruta = RES / (plant.format(m.removeprefix("pl_")) + ".json")
        if not ruta.exists():
            continue
        fc = filas(regs(plant.format(m.removeprefix("pl_"))), var, ids)
        rc = S._resumen(fc)
        b = S.bootstrap_delta(fc, fb)
        print(f"  {m}: CER={rc['cer_micro']:.4f} s/pag={rc['tiempo_medio_ms']/1000:.2f} "
              f"delta={b['delta_cer_micro_observado']:+.4f} IC95={b['ic95']} sig={b['significativo_al_5pct']}")

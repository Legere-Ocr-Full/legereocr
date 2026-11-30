"""det_server (legere-default) vs det_mobile (legere-detmobile) con GT.

Reusa las funciones de sintetizar.py (mismo CER micro/macro y bootstrap
pareado por base) sobre resultados_legere.json — que sintetizar.py no compara
porque su tabla de configs esta cableada. Decide si det_mobile puede ser el
detector default de `maximo`: gana ~0.6 s/pag y la regla del proyecto exige
que la calidad NO baje (con numeros).
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import sintetizar as S   # noqa: E402


def main() -> None:
    corpus = S.cargar_corpus()
    legere = S.cargar_legere()
    filas = {cfg: S.filas_config(corpus, legere[cfg])
             for cfg in ("legere-default", "legere-detmobile")}
    ag = {cfg: S.agregados_config(fs) for cfg, fs in filas.items()}

    def cm(cfg, *ruta):
        d = ag[cfg]
        for k in ruta:
            d = d[k]
        return d["cer_micro"]

    print("== CER micro/macro GLOBAL ==")
    print("%-12s %9s %9s %9s %12s" % ("config", "cer_micro", "cer_macro", "cer_med", "tiempo_med_ms"))
    for cfg, fs in filas.items():
        g = ag[cfg]["global"]
        tiempos = [f["tiempo_ms"] for f in fs if f.get("tiempo_ms")]
        tmed = round(statistics.fmean(tiempos), 1) if tiempos else None
        etq = "det_server" if cfg == "legere-default" else "det_mobile"
        print("%-12s %9s %9s %9s %12s" % (etq, g["cer_micro"], g["cer_macro"],
                                          g["cer_mediana"], tmed))

    print("\n== CER micro por FUENTE (nativo = derivado real, sintetico) ==")
    for fuente in ("nativo", "sintetico"):
        s = cm("legere-default", "por_fuente", fuente)
        m = cm("legere-detmobile", "por_fuente", fuente)
        print(f"  {fuente:10s}  det_server={s}  det_mobile={m}  delta(mobile-server)={round(m - s, 5)}")

    print("\n== CER micro por VARIANTE (degradacion) ==")
    for v in ("limpia", "leve", "media", "fuerte"):
        s = cm("legere-default", "por_variante", v)
        m = cm("legere-detmobile", "por_variante", v)
        print(f"  {v:8s}  det_server={s}  det_mobile={m}  delta={round(m - s, 5)}")

    print("\n== Bootstrap pareado por base: delta = det_mobile - det_server ==")
    print("   (delta > 0 = det_mobile PEOR; IC95 que cruza 0 = empate estadistico)")
    bd = S.bootstrap_delta(filas["legere-detmobile"], filas["legere-default"])
    print(f"   delta_cer_micro = {bd['delta_cer_micro_observado']}  "
          f"IC95 = [{bd['ic95'][0]}, {bd['ic95'][1]}]  p≈{bd.get('p_dos_colas', bd.get('p'))}")


if __name__ == "__main__":
    main()

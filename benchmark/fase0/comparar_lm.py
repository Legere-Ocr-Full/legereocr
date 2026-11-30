"""CER del beam+LM: LM nuevo (350MB/377M tok) vs viejo (51MB/68.8M tok) vs greedy.

Reusa metricas/corpus de sintetizar.py. El beam='dudosas' solo re-decodifica
líneas dudosas (concentradas en 'fuerte'), así que el efecto se mide sobre todo
ahí. Greedy = legere-default de resultados_legere.json (sin beam, det_server).

Uso: comparar_lm.py <wf7_NEW.json> <wf7_OLD.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import sintetizar as S   # noqa: E402

AQUI = Path(__file__).parent


def registros_de(ruta: str) -> dict[str, dict]:
    d = json.loads(Path(ruta).read_text(encoding="utf-8"))
    return {f"{r['id']}__{r['variante']}": r for r in d["resultados"]}


def cer(corpus, regs, variante=None) -> tuple[float, int]:
    filas = S.filas_config(corpus, regs)
    if variante:
        filas = [f for f in filas if f["variante"] == variante]
    dist = sum(f["dist_c"] for f in filas)
    longi = sum(f["len_c"] for f in filas)
    return round(dist / max(1, longi), 5), len(filas)


def main() -> None:
    corpus = S.cargar_corpus()
    fuentes = {"beam+LM NUEVO (377M tok)": registros_de(sys.argv[1]),
               "beam+LM VIEJO (68.8M tok)": registros_de(sys.argv[2])}
    # greedy det_server desde la corrida del detector
    legere = S.cargar_legere()
    if "legere-default" in legere:
        fuentes = {"greedy (sin beam)": legere["legere-default"], **fuentes}

    print("== CER micro GLOBAL y por VARIANTE (beam actúa en dudosas ~ fuerte) ==")
    print("%-28s %9s %9s %9s %9s %9s" % ("config", "global", "limpia", "leve", "media", "fuerte"))
    for etq, regs in fuentes.items():
        g, _ = cer(corpus, regs)
        cols = [cer(corpus, regs, v)[0] for v in ("limpia", "leve", "media", "fuerte")]
        print("%-28s %9.5f %9.5f %9.5f %9.5f %9.5f" % (etq, g, *cols))


if __name__ == "__main__":
    main()

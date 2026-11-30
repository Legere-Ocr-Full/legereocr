"""Re-puntúa las líneas de PlotQA real con alineación POSICIONAL (la verdad etiqueta categorías por índice 0..n-1 y
las series con su nombre; el modelo lee los rótulos del eje). Cada fila del modelo toma el índice de su posición y
cada columna el nombre de la serie de la verdad en el mismo orden. Exploratorio: es una cota generosa del valor leído.

    python -I benchmark/graficos/f3b_lineas_posicional.py --banco CARPETA --modelo cache/m_plotqa_l.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import medir as M  # noqa: E402
import puntuar as P  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--modelo", required=True)
    a = ap.parse_args()
    ver = {e["id"]: e for e in json.loads((Path(a.banco) / "verdad.json").read_text(encoding="utf8"))}
    mod = json.loads(Path(a.modelo).read_text(encoding="utf8"))
    res, seg = [], []
    for i, m in mod.items():
        v = [tuple(c) for c in ver[i]["tabla"]]
        series = list(dict.fromkeys(c[1] for c in v))
        filas = [f for f in (ln.strip().strip("|") for ln in m["texto"].replace("<0x0A>", "\n").splitlines())
                 if f.strip() and not re.fullmatch(r"[\s|:\-]+", f)][1:]
        cel = []
        for r, f in enumerate(filas):
            for j, c in enumerate(f.split("|")[1:]):
                x = P.parse_numero(c.strip())
                if x is not None and j < len(series):
                    cel.append((str(r), series[j], x))
        res.append(P.puntuar_grafico(cel, v))
        seg.append(m["segundos"])
    ag = P.agregar(res)
    ic = P.ic95([r["rms_f1"] for r in res])
    print(f"n={len(res)} RMS-F1 posicional={ag['rms_f1']:.3f} IC95=({ic[1]:.3f}, {ic[2]:.3f}) "
          f"ok90={ag['pct_ok90']:.1f}% inventado={ag['pct_inventado']:.1f}% "
          f"s media={sum(seg) / len(seg):.1f} p95={sorted(seg)[int(.95 * len(seg)) - 1]:.1f} (con carga)")


if __name__ == "__main__":
    main()

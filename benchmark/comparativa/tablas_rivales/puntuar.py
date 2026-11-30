"""Puntúa con ``benchmark/tablas/externos/teds.py`` los jsonl de los rivales (corre con el Python de Legere, trae rapidfuzz).

    python -I -X utf8 benchmark/comparativa/tablas_rivales/puntuar.py a.jsonl [b.jsonl ...]

Añade ``teds`` y ``teds_struct`` a cada fila (una sin ``html_pred`` puntúa 0, igual que ``medir_paddle.py``) y
reescribe el archivo. Imprime el resumen por banco.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ / "benchmark" / "tablas" / "externos"))
from teds import teds  # noqa: E402


def puntuar(ruta: Path) -> None:
    vistos, filas = set(), []
    for x in ruta.read_text(encoding="utf-8").splitlines():   # una corrida repetida deja filas duplicadas: gana la primera
        if x.strip():
            r = json.loads(x)
            if (r["banco"], r["id"]) not in vistos:
                vistos.add((r["banco"], r["id"]))
                filas.append(r)
    for r in filas:
        if r.get("html_pred"):
            r["teds"] = teds(r["html_pred"], r["html_gt"])
            r["teds_struct"] = teds(r["html_pred"], r["html_gt"], True)
        else:
            r["teds"] = r["teds_struct"] = 0.0
    ruta.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in filas), encoding="utf-8")
    por: dict[str, list] = {}
    for r in filas:
        por.setdefault(r["banco"], []).append(r)
    print(ruta.name)
    for b, g in por.items():
        n = len(g)
        print(f"  {b:18s} n={n:3d} TEDS={sum(r['teds'] for r in g)/n:.4f} TEDS-struct={sum(r['teds_struct'] for r in g)/n:.4f} "
              f"detectadas={sum(bool(r.get('detectada')) for r in g)/n:.3f} errores={sum('error' in r for r in g)} "
              f"s/tabla={sum(r.get('s', 0) for r in g)/n:.2f}")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        puntuar(Path(a))

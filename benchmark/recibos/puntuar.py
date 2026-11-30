"""Puntúa salidas de ``medir.py`` contra la verdad de CORD (sin re-correr modelos).

    python -I -X utf8 benchmark/recibos/puntuar.py --banco CARPETA/aj --base CARPETA/res/base_aj CARPETA/res/otra_aj ...

Métricas por recibo: (1) presencia de los valores de la verdad en el OCR, literal y sin puntuación (``alfanum``);
(3) F1 de palabras sin orden. Pareado contra ``--base`` con IC95 por bootstrap. La métrica (2), CER con cajas de la
verdad (detección oráculo), está en ``oraculo_det.py``.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import unicodedata
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "comparativa" / "vlm_api"))
import comun  # noqa: E402


def _lit(s: str) -> str:
    return "".join(unicodedata.normalize("NFKC", s).lower().split())


def por_recibo(banco: Path, res: Path) -> dict[str, dict]:
    out = {}
    for fv in sorted((banco / "verdad").glob("cord*.json")):
        fo = res / fv.name
        if not fo.exists():
            continue
        v = json.loads(fv.read_text(encoding="utf8"))
        o = json.loads(fo.read_text(encoding="utf8"))
        lit, alf = _lit(o["plano"]), comun.alfanum(o["plano"])
        vals = [x for _, x in v["hojas"]]
        n = max(1, len(vals))
        out[fv.stem] = {
            "lit": sum(_lit(x) in lit for x in vals) / n,
            "alf": sum(comun.alfanum(x) in alf for x in vals if comun.alfanum(x)) / max(1, sum(1 for x in vals if comun.alfanum(x))),
            "f1": comun.f1_bolsa(v["todo"], o["plano"])["f1"],
            "seg": o.get("seg", 0.0),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("res", nargs="*")
    ap.add_argument("--json")
    a = ap.parse_args()
    banco = Path(a.banco)
    base = por_recibo(banco, Path(a.base))
    todo = {}
    for r in [a.base, *a.res]:
        m = por_recibo(banco, Path(r))
        ids = sorted(set(m) & set(base))
        fila = {"n": len(ids)}
        for k in ("lit", "alf", "f1"):
            fila[k] = round(statistics.mean(m[i][k] for i in ids), 4)
        fila["bajo70"] = sum(m[i]["alf"] < 0.70 for i in ids)
        fila["seg"] = round(statistics.mean(m[i]["seg"] for i in ids), 2)
        for k in ("alf", "f1"):
            if r != a.base:
                fila["d_" + k] = comun.ic95_pareado([m[i][k] for i in ids], [base[i][k] for i in ids])
        todo[Path(r).name] = fila
        d = fila.get("d_alf")
        print(f"{Path(r).name:34s} n={fila['n']} lit={fila['lit']:.3f} alf={fila['alf']:.3f} f1={fila['f1']:.3f} "
              f"<70%={fila['bajo70']} s/img={fila['seg']}"
              + (f"  dAlf={d}" if d else ""))
    if a.json:
        Path(a.json).write_text(json.dumps(todo, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()

"""Verificación pareada de las regiones de V3 en Markdown (est_solo_reg vs est_nada), por página.

    python -I benchmark/layout/verificar_pareado.py CARPETA_RESULTADOS_OMNI [salida.json]

``CARPETA_RESULTADOS_OMNI`` = ``resultados/`` de OmniDocBench (variable ``LEGERE_OMNI_BASE``/resultados) con
``md_ver_est_nada_<part>`` y ``md_ver_est_solo_reg_<part>`` (los deja ``medir.py legere --etiqueta ver_<variante>_<part>``).
Escribe solo cifras agregadas y por categoría (sin nombres de página ni texto).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

REPS = 10_000


def _por_pagina(carpeta: Path, sufijo: str) -> dict:
    return json.loads(next(carpeta.glob(f"*_{sufijo}_per_page_edit.json")).read_text(encoding="utf8"))


def _ic(difs: list[float], semilla: int = 1) -> tuple[float, float, float]:
    rng = random.Random(semilla)
    n = len(difs)
    medias = sorted(sum(difs[rng.randrange(n)] for _ in range(n)) / n for _ in range(REPS))
    return sum(difs) / n, medias[int(0.025 * REPS)], medias[int(0.975 * REPS) - 1]


def comparar(res: Path, gt: list, part: str) -> dict:
    cat = {p["page_info"]["image_path"]: p["page_info"]["page_attribute"].get("data_source", "?") for p in gt}
    sal = {}
    for metrica, suf in (("texto", "text_block"), ("orden", "reading_order")):
        a = _por_pagina(res / f"md_ver_est_nada_{part}", suf)
        b = _por_pagina(res / f"md_ver_est_solo_reg_{part}", suf)
        comunes = sorted(set(a) & set(b))
        difs = [b[k] - a[k] for k in comunes]          # negativo = mejora
        media, lo, hi = _ic(difs)
        peores = [(d, cat.get(k, "?")) for d, k in zip(difs, comunes) if d > 1e-9]
        por_cat: dict = {}
        for d, k in zip(difs, comunes):
            por_cat.setdefault(cat.get(k, "?"), []).append(d)
        sal[metrica] = {
            "n": len(comunes), "base": round(sum(a[k] for k in comunes) / len(comunes), 4),
            "con_regiones": round(sum(b[k] for k in comunes) / len(comunes), 4),
            "dif_media": round(media, 4), "ic95": [round(lo, 4), round(hi, 4)],
            "significativa": hi < 0 or lo > 0,
            "empeoran": len(peores), "mejoran": sum(1 for d in difs if d < -1e-9),
            "empeora_media_de_las_que_empeoran": round(sum(d for d, _ in peores) / len(peores), 4) if peores else 0,
            "peor": round(max(difs), 4),
            "empeoran_gt_0.1": sum(1 for d in difs if d > 0.1),
            "por_categoria": {c: {"n": len(v), "dif_media": round(sum(v) / len(v), 4),
                                  "empeoran": sum(1 for d in v if d > 1e-9)} for c, v in sorted(por_cat.items())},
        }
    return sal


if __name__ == "__main__":
    res = Path(sys.argv[1])
    gt = json.loads((res.parent / "OmniDocBench.json").read_text(encoding="utf8"))
    out = {part: comparar(res, gt, part) for part in ("prueba", "ajuste")}
    txt = json.dumps(out, indent=1, ensure_ascii=False)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(txt, encoding="utf8")
    print(txt)

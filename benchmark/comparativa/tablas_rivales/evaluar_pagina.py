"""TEDS por tabla (evaluador oficial de OmniDocBench) de una carpeta de ``.md`` de otro motor, igual que ``tablas_pagina``.

    python -I -X utf8 evaluar_pagina.py --md DIR --etiqueta docling --particion prueba --salida docling_prueba.json

Reutiliza ``benchmark/tablas_pagina/evaluar.py::evaluar`` (misma configuración del evaluador: ``quick_match``, TEDS sin
tope de tiempo), de modo que la cifra es comparable con la de Legere (67.1) y la de Paddle PP-StructureV3 (47.7).
Variables: ``LEGERE_OMNI_BASE`` (carpeta con ``images/`` y ``OmniDocBench.json``), ``LEGERE_OMNIEVAL_SRC``,
``LEGERE_OMNIEVAL_PY``, ``LEGERE_TP_ENV`` (carpeta de trabajo del evaluador). Salida: solo cifras (TEDS, estructura, TEDS por tabla,
tablas falsas en páginas sin tabla).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ / "benchmark" / "tablas_pagina"))
sys.path.insert(0, str(RAIZ / "benchmark" / "markdown"))
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
import analizar  # noqa: E402
import evaluar  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", type=Path, required=True)
    ap.add_argument("--etiqueta", required=True)
    ap.add_argument("--particion", choices=["ajuste", "prueba"], default="prueba")
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    nombres = analizar.paginas_locales(a.particion)
    gt = {p["page_info"]["image_path"]: p for p in json.loads((analizar.BASE / "OmniDocBench.json").read_text(encoding="utf8"))}
    con_tabla = [n for n in nombres if any(t["category_type"] == "table" and not t.get("ignore") for t in gt[n]["layout_dets"])]
    falsas = paginas_falsas = 0
    for n in nombres:
        if n in con_tabla:
            continue
        f = a.md / (Path(n).stem + ".md")
        k = f.read_text(encoding="utf8").count("<table") if f.exists() else 0
        falsas += k
        paginas_falsas += bool(k)
    r = evaluar.evaluar(a.etiqueta, a.md, con_tabla)
    r.update(etiqueta=a.etiqueta, particion=a.particion, paginas=len(nombres), paginas_con_tabla=len(con_tabla),
             falsas_tablas=falsas, paginas_sin_tabla_con_tabla_detectada=paginas_falsas,
             paginas_sin_tabla=len(nombres) - len(con_tabla))
    a.salida.write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf8")
    print(f"{a.etiqueta} {a.particion}: TEDS {100*r['teds']:.1f} estr {100*r['teds_estructura']:.1f} "
          f"tablas {len(r['por_tabla'])} falsas {falsas} en {paginas_falsas}/{r['paginas_sin_tabla']} págs sin tabla")


if __name__ == "__main__":
    main()

"""Paso 2: corre Legere (CPU, local) sobre las imágenes del manifiesto y guarda sus salidas. Reanudable.

    # SIEMPRE bajo el tope de memoria y en segundo plano:
    python -I benchmark/con_tope.py --gb 8 -- <python del repo> -X utf8 benchmark/comparativa/vlm_api/legere_lado.py

Guarda ``ocr/<id>.json`` en VLM_TRABAJO con: ``plano`` (líneas en orden), ``md`` (Markdown con regiones),
``lay`` (layout-texto) y ``seg`` (segundos de pared de analizar + salidas). Legere lee la imagen ORIGINAL (o degradada)
de ``img/``, no la reducida que ve el VLM.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[2]))
sys.path.insert(0, str(AQUI))
import comun  # noqa: E402


def main() -> None:
    from legereocr import Legere
    import legereocr
    from legereocr.salidas.layout_texto import layout_texto
    from legereocr.salidas.markdown import markdown

    print("legereocr desde", Path(legereocr.__file__).resolve().parents[1], flush=True)
    t = comun.trabajo()
    (t / "ocr").mkdir(exist_ok=True)
    man = comun.cargar_manifiesto(t)
    with Legere() as ocr:
        for i, m in enumerate(man, 1):
            destino = t / "ocr" / f"{m['id']}.json"
            if destino.exists():
                continue
            t0 = time.perf_counter()
            doc = ocr.analizar(t / m["img"], regiones=True)
            md, lay = markdown(doc), layout_texto(doc)
            seg = time.perf_counter() - t0
            plano = "\n".join(l.texto for p in doc.paginas for l in p.lineas)
            destino.write_text(json.dumps({"plano": plano, "md": md, "lay": lay, "seg": seg}, ensure_ascii=False),
                               encoding="utf8")
            print(f"[{i}/{len(man)}] {m['id']} {seg:.1f}s", flush=True)


if __name__ == "__main__":
    main()

r"""Texto de páginas con fórmulas en bloque (OmniDocBench, 55 páginas): regiones de V3 y variantes de armado.

Reutiliza las cachés de ``descomponer.py`` (``ocr`` y ``leer`` ya corridos). Etapas:

  regiones   PP-DocLayoutV3 sobre la imagen corregida de cada página -> ``cache/regiones.pkl``
  armar      Markdown con ``--latex``, ``--regiones si|no`` y opciones de ``ConfigRegiones`` (``--cfg k=v ...``)

    .venv\Scripts\python.exe -I -X utf8 benchmark\formulas\textofor.py regiones
    .venv\Scripts\python.exe -I -X utf8 benchmark\formulas\textofor.py armar --nombre T1 --latex V304_p2t --regiones si
"""
from __future__ import annotations

import argparse
import dataclasses
import pickle
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import descomponer as D  # noqa: E402


def etapa_regiones(a):
    import cv2
    from legereocr.motores import layout_v3
    v3 = layout_v3.obtener(D.MODELOS, None)
    salida = {}
    for p in D.paginas():
        n = D.nombre(p)
        img = cv2.imdecode(D.np.fromfile(str(D.CACHE / "img" / (n + ".png")), D.np.uint8), 1)
        salida[n] = v3.regiones(img)
        print(n[:30], len(salida[n]), flush=True)
    (D.CACHE / "regiones.pkl").write_bytes(pickle.dumps(salida))


def etapa_armar(a):
    from adaptador import pagina_a_markdown
    from legereocr.salidas.markdown import markdown_pagina  # noqa: F401
    from legereocr.salidas.md_regiones import ConfigRegiones
    from legereocr.tipos import Formula
    det = D.json.loads((D.CACHE / "detecciones.json").read_text(encoding="utf8"))
    regs = pickle.loads((D.CACHE / "regiones.pkl").read_bytes()) if a.regiones == "si" else {}
    campos = {}
    for kv in a.cfg:
        k, v = kv.split("=")
        campos[k] = {"True": True, "False": False}.get(v, v)
    cfg = dataclasses.replace(ConfigRegiones(), **campos)
    destino = D.TMP / "pred" / a.nombre
    if destino.exists():
        shutil.rmtree(destino)
    destino.mkdir(parents=True)
    for p in D.paginas():
        n = D.nombre(p)
        pagina = pickle.loads((D.CACHE / "pagina" / (n + ".pkl")).read_bytes())
        fs = [] if a.latex == "ninguna" else D.latex_de(a.latex, p, det)
        pagina.formulas = [Formula(latex=f["latex"], caja=tuple(f["caja"]), confianza=f["conf"]) for f in fs if f["latex"]]
        if regs:
            pagina.regiones = regs[n]
        if a.regiones == "si":
            from legereocr.salidas.markdown import OpcionesMd
            op = OpcionesMd(regiones=cfg)
            md = pagina_a_markdown_op(pagina, op)
        else:
            md = pagina_a_markdown(pagina)
        (destino / (Path(n).with_suffix(".md").name)).write_text(md, encoding="utf8")
    print("armado", destino)


def pagina_a_markdown_op(pagina, op):
    from adaptador import _desescapar
    from legereocr.salidas.markdown import markdown_pagina
    md = markdown_pagina(pagina, op) if op is not None else markdown_pagina(pagina)
    return _desescapar(md).strip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="cmd", required=True)
    s.add_parser("regiones").set_defaults(f=etapa_regiones)
    r = s.add_parser("armar")
    r.add_argument("--nombre", required=True)
    r.add_argument("--latex", required=True)
    r.add_argument("--regiones", default="si")
    r.add_argument("--cfg", nargs="*", default=[])
    r.set_defaults(f=etapa_armar)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()

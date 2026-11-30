"""Corre el OCR de Legere sobre cada imagen del banco y cachea líneas y palabras (cache/ocr.json).
Uso: python benchmark/graficos/ocr_banco.py [--banco DIR] [--perfil auto] (pesado: bajo con_tope.py --gb 8).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))


def ocr_imagen(leg, ruta: Path) -> dict:
    doc = leg.analizar(str(ruta), relaciones=False)
    p = doc.paginas[0]
    lineas = []
    for ln in p.lineas:
        lineas.append({
            "texto": ln.texto, "caja": [float(x) for x in ln.caja], "conf": float(ln.confianza),
            "palabras": [{"texto": w.texto, "caja": [float(x) for x in w.caja]} for w in (ln.palabras or [])],
        })
    return {"ancho": p.ancho, "alto": p.alto, "lineas": lineas}


def main() -> None:
    from legereocr import Legere
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", default=str(AQUI / "banco"))
    ap.add_argument("--perfil", default="auto")
    ap.add_argument("--salida", default=str(AQUI / "cache" / "ocr.json"))
    a = ap.parse_args()
    banco = json.loads((Path(a.banco) / "verdad.json").read_text(encoding="utf8"))
    out = {}
    sal = Path(a.salida)
    sal.parent.mkdir(parents=True, exist_ok=True)
    with Legere(perfil=a.perfil) as leg:
        for i, e in enumerate(banco):
            out[e["id"]] = ocr_imagen(leg, Path(a.banco) / e["archivo"])
            if i % 25 == 0:
                print(i, flush=True)
    sal.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
    print("listo", len(out))


if __name__ == "__main__":
    main()

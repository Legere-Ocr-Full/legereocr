"""Arma la lista común de imágenes con verdad para medir Legere y Paddle sobre el MISMO banco.

Salida: JSON [{banco, id, img, gt}] (gt = texto de verdad; en uvdoc, el texto de Legere sobre la
textura plana, como en ``medir.py``). Las imágenes de CORD se extraen a ``--tmp`` (no se versionan).
Uso: python -I -X utf8 benchmark/fotos/armar_banco.py --salida b.json --tmp DIR [--cord PARQUET --n-cord 30]
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

CUAR = Path((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", required=True)
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--cord")
    ap.add_argument("--n-cord", type=int, default=30)
    ap.add_argument("--refs", help="cache JSON de textos de referencia de uvdoc")
    a = ap.parse_args()
    tmp = Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    out = []
    sd = CUAR / "smartdoc_qa"
    for it in json.loads((sd / "manifest.json").read_text(encoding="utf-8")):
        out.append({"banco": "smartdoc", "id": f"sd_{it['D']:02d}", "img": str(sd / "img" / it["img"]),
                    "gt": (sd / "gt" / f"page_{it['D']}.txt").read_text(encoding="utf-8", errors="replace")})
    uv = CUAR / "uvdoc_benchmark" / "x" / "UVDoc_benchmark"
    from legereocr import Legere
    leg = Legere(perfil="maximo", modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
    refs_p = Path(a.refs) if a.refs else None
    refs = json.loads(refs_p.read_text(encoding="utf-8")) if refs_p and refs_p.exists() else {}
    for i in range(25, 50):
        n = f"{i:05d}"
        if n not in refs:
            refs[n] = leg.texto(uv / "texture_sample" / f"{n}.png")
            if refs_p:
                refs_p.write_text(json.dumps(refs, ensure_ascii=False), encoding="utf-8")
        out.append({"banco": "uvdoc", "id": f"uv_{n}", "img": str(uv / "img" / f"{n}.png"), "gt": refs[n],
                    "plana": str(uv / "texture_sample" / f"{n}.png")})
    if a.cord:
        import pyarrow.parquet as pq
        from medir_cord import texto_gt
        for i, fila in enumerate(pq.read_table(a.cord).to_pylist()[: a.n_cord]):
            d = fila["image"]["bytes"]
            p = tmp / f"cord_{i:03d}{'.png' if d[1:4] == b'PNG' else '.jpg'}"
            p.write_bytes(d)
            out.append({"banco": "cord", "id": f"cord_{i:03d}", "img": str(p), "gt": texto_gt(fila["ground_truth"])})
    Path(a.salida).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(len(out), "imagenes")


if __name__ == "__main__":
    main()

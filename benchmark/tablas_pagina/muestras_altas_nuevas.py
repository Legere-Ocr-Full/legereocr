"""Muestras NUEVAS de tablas altas (>= 15 filas de verdad) de los bancos públicos, con semilla propia.

Misma fuente y mismo formato que ``benchmark/tablas/externos/preparar.py`` (png + gt.jsonl), pero: baraja con la
semilla dada (60000+), solo conserva tablas con >= ``--min-filas`` filas y descarta los ids que ya están en las
muestras de ``--excluir`` (las que miraron las verificaciones anteriores). Escribe fuera del repo.

Uso: python muestras_altas_nuevas.py <banco> --semilla 60000 --n 70 --destino DIR [--excluir DIR_MUESTRAS ...]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tablas" / "externos"))
import preparar as P  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("banco", choices=["fintabnet", "pubtabnet", "pubtabnet_escaneo", "tabrecset"])
    ap.add_argument("--semilla", type=int, default=60000)
    ap.add_argument("--n", type=int, default=70)
    ap.add_argument("--min-filas", type=int, default=15)
    ap.add_argument("--origen", type=Path, required=True)
    ap.add_argument("--destino", type=Path, required=True)
    ap.add_argument("--excluir", type=Path, nargs="*", default=[])
    a = ap.parse_args()
    previos = set()
    for d in a.excluir:
        g = d / "gt.jsonl"
        if g.exists():
            previos |= {json.loads(x)["id"] for x in g.read_text(encoding="utf-8").splitlines() if x.strip()}
    dest = a.destino / a.banco
    dest.mkdir(parents=True, exist_ok=True)
    filas = []
    if a.banco == "tabrecset":
        import cv2
        import numpy as np
        z = zipfile.ZipFile(a.origen / "tabrecset" / "cropped.zip")
        nombres = sorted(x for x in z.namelist() if x.startswith("val/") and x.endswith(".json") and "segR" not in x)
        random.Random(a.semilla).shuffle(nombres)
        for nombre in nombres:
            if len(filas) >= a.n:
                break
            ident = Path(nombre).stem
            if ident in previos:
                continue
            r = P._grilla_a_html(json.loads(z.read(nombre)).get("shapes", []))
            if r is None or r[0].count("<tr") < a.min_filas:
                continue
            html = r[0]
            texto = re.sub(r"<[^>]+>", "", html)
            if not texto or sum(ord(ch) < 0x250 for ch in texto) < 0.95 * len(texto):
                continue
            img = cv2.imdecode(np.frombuffer(z.read(nombre[:-5] + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            cv2.imencode(".png", img)[1].tofile(str(dest / f"{ident}.png"))
            filas.append({"id": ident, "html": html, "particion": "nueva", "meta": {"celdas": html.count("<td")}})
    else:
        import pyarrow.parquet as pq
        ruta = a.origen / ("fintabnet/test-00000.parquet" if a.banco == "fintabnet" else "pubtabnet/val.parquet")
        tabla = pq.read_table(ruta, columns=["filename", "cells", "html", "image"])
        idx = list(range(tabla.num_rows))
        random.Random(a.semilla).shuffle(idx)
        # primero solo la estructura (barato): filas = tokens <tr>
        nombres = tabla.column("filename").to_pylist()
        n_tr = [sum(t == "<tr>" for t in h) for h in tabla.column("html").to_pylist()]
        for i in idx:
            if len(filas) >= a.n:
                break
            ident = re.sub(r"[^A-Za-z0-9_.-]", "_", nombres[i])[:80]
            if ident in previos or n_tr[i] < a.min_filas:
                continue
            fila = tabla.slice(i, 1).to_pylist()[0]
            celdas = fila["cells"][0] if fila["cells"] and isinstance(fila["cells"][0], list) else fila["cells"]
            html = P.html_desde_tokens(fila["html"], celdas)
            if html.count("<tr") < a.min_filas:
                continue
            datos = fila["image"]["bytes"]
            if a.banco == "pubtabnet_escaneo":
                datos = P._degradar(datos, ident)
            (dest / f"{ident}.png").write_bytes(datos)
            filas.append({"id": ident, "html": html, "particion": "nueva", "meta": {"celdas": html.count("<td")}})
    (dest / "gt.jsonl").write_text("\n".join(json.dumps(f, ensure_ascii=False) for f in filas) + "\n", encoding="utf-8")
    print(a.banco, len(filas), "tablas nuevas")


if __name__ == "__main__":
    main()

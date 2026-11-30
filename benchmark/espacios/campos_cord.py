"""CORD-v2 (test, tickets públicos) para el pipeline completo: lista de trabajo y recall de CAMPOS por frase exacta.

  python -I -X utf8 campos_cord.py preparar PARQUET CARPETA_IMAGENES SALIDA_TRABAJO.json [--n 100]
  python -X utf8 campos_cord.py puntuar TRABAJO.json OFF.jsonl ON.jsonl

Los campos son las hojas de ``gt_parse`` (nombre del producto ``nm``, cantidad ``cnt``, ``price``, y los de
``total``/``sub_total``). Un campo «está» si su valor normalizado (minúsculas, espacios colapsados, sin separador de
miles) aparece en la lectura como frase de fichas completas: es sensible a un espacio omitido o sobrante en el
campo, que es justo lo que cambia LEGERE_ESPACIOS. NO es el F1 del arnés VLM (``comparativa/vlm_api``): es un
sustituto barato y pareado. IC95 por bootstrap pareado de documentos.
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).lower()
    return re.sub(r"\s+", " ", s).strip()


def hojas(gt_parse: dict):
    for k in ("menu",):
        items = gt_parse.get(k) or []
        if isinstance(items, dict):
            items = [items]
        for it in items:
            for c in ("nm", "cnt", "price"):
                if isinstance(it, dict) and it.get(c):
                    yield ("menu_" + c, it[c])
    for k in ("total", "sub_total"):
        d = gt_parse.get(k) or {}
        if isinstance(d, dict):
            for c, v in d.items():
                if isinstance(v, str) and v.strip():
                    yield (k + "_" + c, v)


def en_texto(valor: str, texto: str) -> bool:
    v, t = norm(valor), norm(texto)
    if not v:
        return False
    return re.search(r"(?<!\S)" + re.escape(v) + r"(?!\S)", t) is not None


def preparar(a):
    import pyarrow.parquet as pq
    a.carpeta.mkdir(parents=True, exist_ok=True)
    trabajo = []
    for i, f in enumerate(pq.read_table(a.parquet).to_pylist()[:a.n]):
        ruta = a.carpeta / f"cord_test_{i:03d}.png"
        ruta.write_bytes(f["image"]["bytes"])
        gt = json.loads(f["ground_truth"])
        trabajo.append({"clave": f"cord_{i:03d}", "ruta": str(ruta), "campos": list(hojas(gt["gt_parse"]))})
    a.salida.write_text(json.dumps(trabajo, ensure_ascii=False), encoding="utf-8")
    print(len(trabajo), "tickets;", sum(len(t["campos"]) for t in trabajo), "campos")


def leer(p):
    out = {}
    for ln in Path(p).read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        if "error" not in r:
            out[r["clave"]] = r.get("texto", "")
    return out


def puntuar(a):
    trabajo = {t["clave"]: t for t in json.loads(a.trabajo.read_text(encoding="utf-8"))}
    A, B = leer(a.off), leer(a.on)
    claves = [k for k in trabajo if k in A and k in B]
    tipos = sorted({c[0] for k in claves for c in trabajo[k]["campos"]})
    filas = {tp: [] for tp in tipos + ["TODOS", "numericos"]}
    for k in claves:
        cs = trabajo[k]["campos"]
        for tp in filas:
            sel = [c for c in cs if tp == "TODOS" or c[0] == tp or (tp == "numericos" and (c[0].endswith(("cnt", "price")) or "total" in c[0]))]
            filas[tp].append((sum(en_texto(v, A[k]) for _, v in sel), sum(en_texto(v, B[k]) for _, v in sel), len(sel)))
    rng = np.random.default_rng(5)
    for tp, rows in filas.items():
        f = np.array(rows, float)
        n = f[:, 2].sum()
        if not n:
            continue
        d = []
        for _ in range(3000):
            s = f[rng.integers(0, len(f), len(f))]
            d.append(100 * (s[:, 1].sum() - s[:, 0].sum()) / max(s[:, 2].sum(), 1))
        da = 100 * (f[:, 1].sum() - f[:, 0].sum()) / n
        sig = "S" if np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0 else "ns"
        print(f"{tp:22s} n={int(n):5d} apagada {100*f[:,0].sum()/n:6.2f} % encendida {100*f[:,1].sum()/n:6.2f} %  "
              f"d {da:+.3f} pp [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] {sig}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("preparar")
    p.add_argument("parquet", type=Path)
    p.add_argument("carpeta", type=Path)
    p.add_argument("salida", type=Path)
    p.add_argument("--n", type=int, default=100)
    q = sp.add_parser("puntuar")
    q.add_argument("trabajo", type=Path)
    q.add_argument("off", type=Path)
    q.add_argument("on", type=Path)
    a = ap.parse_args()
    preparar(a) if a.cmd == "preparar" else puntuar(a)


if __name__ == "__main__":
    sys.exit(main())

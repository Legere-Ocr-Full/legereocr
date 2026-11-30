"""Medición A NIVEL DE PÁGINA (pipeline completo) de variantes de entorno, intercaladas por imagen.

Bancos: gt172 (corpus fase 0: 43 paginas x 4 variantes, GT de texto), smartdoc (SmartDoc-QA, fotos de celular),
uvdoc (UVDoc benchmark: GT = Legere sobre la textura plana, con el entorno base), cord (CORD-v2, texto por palabra),
duro (banco duro de fotometria, GT = txt de la pagina).

    python -I -X utf8 benchmark/vistas/pagina_nivel.py --banco smartdoc --salida r.jsonl \
        --variantes "base=LEGERE_VISTAS=0;v1=LEGERE_VISTAS=1" [--n 30] [--particion todo|ajuste|prueba]
Variables de entorno de datos (sin valores por defecto con rutas): LEGERE_DESCARGAS (smartdoc_qa, uvdoc_benchmark,
cord_v2), LEGERE_CORPUS_GT (opcional), LEGERE_BANCO_DURO. Resumen: pagina_nivel.py --resumir r.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import unicodedata
import re
from pathlib import Path

import numpy as np

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import vistas_lib as V  # noqa: E402

_ESP = re.compile(r"\s+")


def plano(t: str) -> str:
    return _ESP.sub(" ", unicodedata.normalize("NFC", t or "")).strip()


def banco_gt172(corpus: Path):
    man = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    out = []
    for it in man["items"]:
        gt = (corpus / it["gt"]).read_text(encoding="utf-8")
        for var, d in it["variantes"].items():
            out.append({"id": f"{it['id']}__{var}", "cond": var, "grupo": it["id"], "img": str(corpus / d["archivo"]), "gt": gt})
    return out


def banco_smartdoc(cuar: Path):
    import re as _re
    out = []
    for f in sorted((cuar / "smartdoc_qa" / "img").glob("*.jpg")):
        m = _re.search(r"_D(\d+)_(L\d)_", f.name)
        out.append({"id": f"D{m.group(1)}__{m.group(2)}", "cond": m.group(2), "grupo": f"D{m.group(1)}", "img": str(f),
                    "gt": (cuar / "smartdoc_qa" / "gt" / f"page_{m.group(1)}.txt").read_text(encoding="utf-8")})
    return out


def banco_uvdoc(cuar: Path, legere):
    base = cuar / "uvdoc_benchmark" / "x" / "UVDoc_benchmark"
    out = []
    for i in range(50):
        n = f"{i:05d}"
        out.append({"id": n, "cond": "uvdoc", "grupo": n, "img": str(base / "img" / f"{n}.png"), "ref": str(base / "texture_sample" / f"{n}.png")})
    return out


def banco_duro(d: Path):
    b = json.loads((d / "banco.json").read_text(encoding="utf-8"))
    return [{"id": x["id"], "cond": x["cond"], "grupo": x["base"], "img": x["img"], "gt": Path(x["gt"]).read_text(encoding="utf-8")} for x in b]


def banco_cord(cuar: Path, tmp: Path):
    import pyarrow.parquet as pq
    ruta = next((cuar / "cord_v2").glob("test-*.parquet"))
    tmp.mkdir(parents=True, exist_ok=True)
    out = []
    for i, f in enumerate(pq.read_table(ruta).to_pylist()):
        datos = f["image"]["bytes"]
        arch = tmp / f"{i:03d}{'.png' if datos[1:4] == b'PNG' else '.jpg'}"
        arch.write_bytes(datos)
        filas: dict = {}
        for bl in json.loads(f["ground_truth"])["valid_line"]:
            for p in bl["words"]:
                q = p["quad"]
                filas.setdefault(p["row_id"], []).append((min(q["x1"], q["x4"]), p["text"]))
        gt = "\n".join(" ".join(t for _, t in sorted(ps)) for _, ps in sorted(filas.items()))
        out.append({"id": f"{i:03d}", "cond": "cord", "grupo": f"{i:03d}", "img": str(arch), "gt": gt})
    return out


def parsear(s: str):
    nombre, _, resto = s.partition("=")
    env = {}
    for par in resto.split("&"):
        if par:
            k, _, v = par.partition("=")
            env[k] = v
    return nombre, env


def correr(a):
    from legereocr import Legere
    cuar = Path(os.environ.get("LEGERE_DESCARGAS", ""))
    legere = Legere()
    if a.banco == "gt172":
        banco = banco_gt172(Path(os.environ.get("LEGERE_CORPUS_GT") or RAIZ / "benchmark" / "fase0" / "corpus"))
    elif a.banco == "smartdoc":
        banco = banco_smartdoc(cuar)
    elif a.banco == "uvdoc":
        banco = banco_uvdoc(cuar, legere)
    elif a.banco == "duro":
        banco = banco_duro(Path(os.environ["LEGERE_BANCO_DURO"]))
    elif a.banco == "cord":
        banco = banco_cord(cuar, Path(a.tmp))
    else:
        raise SystemExit("banco desconocido")
    if a.conds:
        c = set(a.conds.split(","))
        banco = [b for b in banco if b["cond"] in c]
    if a.paso > 1 or a.offset:
        banco = banco[a.offset::a.paso]
    if a.n:
        banco = banco[:a.n]
    variantes = [parsear(v) for v in a.variantes.split(";") if v]
    claves = {k for _, e in variantes for k in e}
    hechos = set()
    salida = Path(a.salida)
    if salida.exists():
        for l in salida.read_text(encoding="utf-8").splitlines():
            d = json.loads(l); hechos.add((d["var"], d["id"]))
    refs_ruta = Path(a.salida).with_suffix(".refs.json")
    refs = json.loads(refs_ruta.read_text(encoding="utf-8")) if refs_ruta.exists() else {}
    out = salida.open("a", encoding="utf-8")
    for b in banco:
        if "gt" not in b:
            if b["id"] not in refs:
                for k in claves:
                    os.environ.pop(k, None)
                refs[b["id"]] = legere.texto(Path(b["ref"]))
                refs_ruta.write_text(json.dumps(refs, ensure_ascii=False), encoding="utf-8")
            b["gt"] = refs[b["id"]]
        gt = plano(b["gt"])
        for nombre, env in variantes:
            if (nombre, b["id"]) in hechos:
                continue
            for k in claves:
                os.environ.pop(k, None)
            os.environ.update(env)
            t0 = time.perf_counter()
            try:
                texto = legere.texto(Path(b["img"]))
                err = None
            except Exception as exc:  # noqa: BLE001 - una imagen mala no tumba la corrida
                texto, err = "", type(exc).__name__
            seg = time.perf_counter() - t0
            e = V.Lev.distance(gt, plano(texto))
            out.write(json.dumps({"var": nombre, "id": b["id"], "cond": b["cond"], "grupo": b["grupo"], "err": e,
                                  "n": len(gt), "seg": round(seg, 3), "fallo": err}) + "\n")
            out.flush()
        for k in claves:
            os.environ.pop(k, None)
    out.close()


def resumir(ruta: str, base: str | None = None):
    filas = [json.loads(l) for l in Path(ruta).read_text(encoding="utf-8").splitlines() if l.strip()]
    vars_ = list(dict.fromkeys(f["var"] for f in filas))
    base = base or vars_[0]
    por = {v: {f["id"]: f for f in filas if f["var"] == v} for v in vars_}
    ids = [i for i in por[base] if all(i in por[v] for v in vars_)]
    conds = ["(todo)"] + sorted({por[base][i]["cond"] for i in ids})
    for c in conds:
        sel = [i for i in ids if c == "(todo)" or por[base][i]["cond"] == c]
        if not sel:
            continue
        n = np.array([por[base][i]["n"] for i in sel], dtype=float)
        gr = np.array([por[base][i]["grupo"] for i in sel])
        eb = np.array([por[base][i]["err"] for i in sel], dtype=float)
        sb = sum(por[base][i]["seg"] for i in sel)
        print(f"== {c} (n={len(sel)}) CER {base}: {eb.sum() / n.sum():.4f}  macro {np.mean(eb / np.maximum(n, 1)):.4f}")
        for v in vars_:
            if v == base:
                continue
            ev = np.array([por[v][i]["err"] for i in sel], dtype=float)
            d, lo, hi = V.boot_pareado(ev, eb, n, gr, B=2000)
            sig = "*" if hi < 0 or lo > 0 else " "
            sv = sum(por[v][i]["seg"] for i in sel)
            print(f"   {v:22s} CER {ev.sum() / n.sum():.4f} dif {d:+.4f} [{lo:+.4f},{hi:+.4f}]{sig} mejoran {(ev < eb).sum()} empeoran {(ev > eb).sum()}  t {sv / sb:.2f}x")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco")
    ap.add_argument("--salida")
    ap.add_argument("--variantes", default="")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--paso", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--conds", default="")
    ap.add_argument("--tmp", default="")
    ap.add_argument("--resumir", default="")
    ap.add_argument("--base", default=None)
    a = ap.parse_args()
    if a.resumir:
        resumir(a.resumir, a.base)
    else:
        correr(a)


if __name__ == "__main__":
    main()

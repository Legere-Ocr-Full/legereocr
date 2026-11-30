"""Bancos FRESCOS para verificar LEGERE_BASURA_FIGURA (ninguno estuvo en las listas del autor, que uso solo la particion de prueba de DocLayNet).
Uso: python basuraverif_preparar.py CARPETA_TRABAJO       Variable (sin valor por defecto): LEGERE_DESCARGAS.
Bancos: dln (DocLayNet validacion, con figura + sin figura, oraculo pdf_cells), graficos (ChartQA val + PlotQA), info (InfographicVQA),
diapos (SlideVQA, copia publica de VisRAG), nolatino (OmniDocBench zh + XFUND zh/ja), escaneos (SmartDoc-QA, FUNSD, XFUND europeo).
Cada manifiesto: id, ruta, w, h, banco y, si el conjunto la trae, ``textos`` (rotulos verdaderos) o ``celdas``/``figs`` (DocLayNet)."""
from __future__ import annotations
import io, json, os, random, sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

trab = Path(sys.argv[1]); (trab / "img").mkdir(parents=True, exist_ok=True)
Q = Path(os.environ["LEGERE_DESCARGAS"])
SEM = 2711


def guardar(im, pid):
    ruta = trab / "img" / (pid + ".png")
    im = im.convert("RGB")
    im.save(ruta)
    return str(ruta), im.size


def dln():
    rnd = random.Random(SEM)
    archivos = [pq.ParquetFile(Q / "basuraverif_dln" / n) for n in ("v0.parquet", "v1.parquet")]
    cand = []
    for fi, pf in enumerate(archivos):
        for gi in range(pf.num_row_groups):
            t = pf.read_row_group(gi, columns=["category_id", "metadata"]).to_pylist()
            for i, r in enumerate(t):
                cand.append((fi, gi, i, 7 in r["category_id"], r["metadata"]["doc_category"]))
    con = [c for c in cand if c[3]]; sin = [c for c in cand if not c[3]]
    rnd.shuffle(con); rnd.shuffle(sin)
    sel = [(c, "dln_con") for c in con[:200]] + [(c, "dln_sin") for c in sin[:60]]
    por = {}
    for c, b in sel:
        por.setdefault((c[0], c[1]), []).append((c, b))
    out = []
    for (fi, gi), lst in sorted(por.items()):
        filas = archivos[fi].read_row_group(gi, columns=["image", "bboxes", "category_id", "pdf_cells", "metadata"]).to_pylist()
        for c, b in lst:
            r = filas[c[2]]; m = r["metadata"]
            pid = "dv_" + m["page_hash"][:12]
            ruta, (w, h) = guardar(Image.open(io.BytesIO(r["image"]["bytes"])), pid)
            sx, sy = w / m["coco_width"], h / m["coco_height"]
            figs = [[x * sx, y * sy, (x + bw) * sx, (y + bh) * sy] for (x, y, bw, bh), cat in zip(r["bboxes"], r["category_id"]) if cat == 7]
            celdas = []
            for grupo in r["pdf_cells"]:
                for cc in grupo or []:
                    x, y, bw, bh = cc["bbox"]
                    if (cc["text"] or "").strip():
                        celdas.append([x * sx, y * sy, (x + bw) * sx, (y + bh) * sy, cc["text"].strip()])
            out.append({"id": pid, "ruta": ruta, "w": w, "h": h, "banco": b, "cat": m["doc_category"], "figs": figs, "celdas": celdas})
    out.sort(key=lambda r: r["id"])
    return out


def graficos():
    rnd = random.Random(SEM)
    base = Q / "chartqa_f2_val" / "ChartQA Dataset" / "val"
    ids = sorted(p.stem for p in (base / "png").glob("*.png"))
    rnd.shuffle(ids)
    out = []
    for i in ids[:120]:
        tex = []
        try:
            a = json.loads((base / "annotations" / f"{i}.json").read_text("utf8"))
            def rec(o):
                if isinstance(o, dict):
                    for k, v in o.items():
                        if k == "text" and isinstance(v, str):
                            tex.append(v)
                        elif k == "values" and isinstance(v, list):
                            tex.extend(str(x) for x in v)
                        else:
                            rec(v)
                elif isinstance(o, list):
                    for v in o:
                        rec(v)
            rec(a)
        except Exception:  # noqa: BLE001
            pass
        csv = base / "tables" / f"{i}.csv"
        if csv.is_file():
            for ln in csv.read_text("utf8", errors="replace").splitlines():
                tex.extend(c.strip() for c in ln.split(","))
        ruta, (w, h) = guardar(Image.open(base / "png" / f"{i}.png"), "gq_" + i)
        out.append({"id": "gq_" + i, "ruta": ruta, "w": w, "h": h, "banco": "grafico_chartqa", "textos": tex})
    pq_ = Q / "plotqa_v" / "banco"
    pl = []
    for sub in ("barras", "lineas"):
        v = json.loads((pq_ / sub / "verdad.json").read_text("utf8"))
        pl += [(sub, x) for x in v]
    rnd.shuffle(pl)
    for sub, x in pl[:45]:
        tex = [str(c) for fila in x["tabla"] for c in fila]
        ruta, (w, h) = guardar(Image.open(pq_ / sub / x["archivo"]), "pq_" + x["id"])
        out.append({"id": "pq_" + x["id"], "ruta": ruta, "w": w, "h": h, "banco": "grafico_plotqa", "textos": tex})
    return out


def info():
    rnd = random.Random(SEM)
    out = []
    pf = pq.ParquetFile(Q / "vcv4_infovqa_train" / "train-00000.parquet")
    vistos, filas = set(), []
    for gi in range(pf.num_row_groups):
        t = pf.read_row_group(gi, columns=["image_filename", "source"]).to_pylist()
        for i, r in enumerate(t):
            if r["image_filename"] not in vistos:
                vistos.add(r["image_filename"]); filas.append((gi, i))
    rnd.shuffle(filas)
    sel = sorted(filas[:90])
    for gi in sorted({g for g, _ in sel}):
        t = pf.read_row_group(gi, columns=["image", "image_filename"]).to_pylist()
        for g, i in sel:
            if g == gi:
                pid = "iv_%d_%d" % (g, i)
                ruta, (w, h) = guardar(Image.open(io.BytesIO(t[i]["image"]["bytes"])), pid)
                out.append({"id": pid, "ruta": ruta, "w": w, "h": h, "banco": "infografia"})
    return out


def diapos():
    rnd = random.Random(SEM)
    pf = pq.ParquetFile(Q / "basuraverif_slide" / "corpus.parquet")
    n = pf.metadata.num_rows
    idx = sorted(rnd.sample(range(n), 100))
    out, base = [], 0
    for gi in range(pf.num_row_groups):
        nr = pf.metadata.row_group(gi).num_rows
        mios = [i - base for i in idx if base <= i < base + nr]
        if mios:
            t = pf.read_row_group(gi).to_pylist()
            for k in mios:
                pid = "sl_%d_%d" % (gi, k)
                ruta, (w, h) = guardar(Image.open(io.BytesIO(t[k]["image"]["bytes"])), pid)
                out.append({"id": pid, "ruta": ruta, "w": w, "h": h, "banco": "diapositiva"})
        base += nr
    return out


def _copiar(ruta, pid, banco):
    r, (w, h) = guardar(Image.open(ruta), pid)
    return {"id": pid, "ruta": r, "w": w, "h": h, "banco": banco}


def nolatino():
    rnd = random.Random(SEM)
    z = sorted((Q / "omni_zh" / "images").glob("*.png"))
    rnd.shuffle(z)
    out = [_copiar(p, "zh_%03d" % i, "nolatino_omni_zh") for i, p in enumerate(z[:90])]
    x = sorted((Q / "xfund_cjk" / "imgs").glob("*.jpg"))
    rnd.shuffle(x)
    out += [_copiar(p, "cj_" + p.stem, "nolatino_xfund") for p in x[:50]]
    return out


def escaneos():
    rnd = random.Random(SEM)
    out = []
    s = sorted(p for p in (Q / "smartdoc_qa").rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg") and "gt" not in p.parts)
    rnd.shuffle(s)
    out += [_copiar(p, "sd_%03d" % i, "escaneo_smartdoc") for i, p in enumerate(s[:40])]
    f = sorted((Q / "funsd_verif2" / "ext" / "dataset" / "testing_data" / "images").glob("*.png"))
    rnd.shuffle(f)
    out += [_copiar(p, "fu_" + p.stem, "escaneo_funsd") for p in f[:35]]
    x = sorted((Q / "xfund_x").glob("*.jpg"))
    rnd.shuffle(x)
    out += [_copiar(p, "xf_" + p.stem, "escaneo_xfund") for p in x[:35]]
    return out


if __name__ == "__main__":
    for nombre, fn in (("dln", dln), ("graficos", graficos), ("info", info), ("diapos", diapos), ("nolatino", nolatino), ("escaneos", escaneos)):
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001
            print("ERR", nombre, type(e).__name__, e); continue
        (trab / f"manifiesto_{nombre}.json").write_text(json.dumps(r, ensure_ascii=False), "utf8")
        print(nombre, len(r), flush=True)

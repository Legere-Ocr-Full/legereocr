"""Prepara los bancos de DocLayNet (paginas CON region Picture) para medir texto inventado sobre dibujos.
Uso: python basura_preparar.py CARPETA_TRABAJO
Variables (sin valor por defecto): LEGERE_DESCARGAS (carpeta con doclaynet/raw/*.parquet).
Escribe CARPETA/img/dln_<hash>.png y CARPETA/manifiesto_{dev,fresco,sinfig,fresco2}.json: id, ruta, w, h, imagen (px), figuras (xyxy en px de la
imagen) y celdas verdaderas ([x0,y0,x1,y1,texto,clase]). Dev y fresco son disjuntos."""
import io
import json
import os
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

trab = Path(sys.argv[1])
(trab / "img").mkdir(parents=True, exist_ok=True)
raw = Path(os.environ["LEGERE_DESCARGAS"]) / "doclaynet" / "raw"
SEM = 2610
N_DEV, N_FRESCO, N_SIN, N_FRESCO2 = 330, 250, 60, 220


def candidatas():
    cand = []
    for f in sorted(raw.glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for gi in range(pf.num_row_groups):
            t = pf.read_row_group(gi, columns=["category_id", "metadata"]).to_pylist()
            for i, r in enumerate(t):
                cand.append((str(f), gi, i, 7 in r["category_id"], r["metadata"]["doc_category"], r["metadata"]["page_hash"][:12]))
    return cand


def estratificar(lista, n, rnd):
    por = {}
    for c in lista:
        por.setdefault(c[4], []).append(c)
    for v in por.values():
        rnd.shuffle(v)
    out, k = [], 0
    while len(out) < n and any(por.values()):
        for cat in sorted(por):
            if por[cat] and len(out) < n:
                out.append(por[cat].pop())
    return out


def registro(r):
    m = r["metadata"]
    pid = "dln_" + m["page_hash"][:12]
    from PIL import Image
    im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
    ruta = trab / "img" / (pid + ".png")
    im.save(ruta)
    sx, sy = im.size[0] / m["coco_width"], im.size[1] / m["coco_height"]
    figs, celdas = [], []
    for bb, cat, cells in zip(r["bboxes"], r["category_id"], r["pdf_cells"]):
        x, y, w, h = bb
        if cat == 7:
            figs.append([x * sx, y * sy, (x + w) * sx, (y + h) * sy])
    for grupo in r["pdf_cells"]:
        for c in grupo or []:
            x, y, w, h = c["bbox"]
            if (c["text"] or "").strip():
                celdas.append([x * sx, y * sy, (x + w) * sx, (y + h) * sy, c["text"].strip()])
    return {"id": pid, "ruta": str(ruta), "w": im.size[0], "h": im.size[1], "cat": m["doc_category"], "figs": figs, "celdas": celdas}


def main():
    rnd = random.Random(SEM)
    cand = candidatas()
    con = [c for c in cand if c[3]]
    sin = [c for c in cand if not c[3]]
    print("paginas", len(cand), "con Picture", len(con), flush=True)
    dev = estratificar(con, N_DEV, rnd)
    usados = {c[5] for c in dev}
    fresco = estratificar([c for c in con if c[5] not in usados], N_FRESCO, rnd)
    sinf = estratificar(sin, N_SIN, rnd)
    usados |= {c[5] for c in fresco}
    fresco2 = estratificar([c for c in con if c[5] not in usados], N_FRESCO2, rnd)     # segundo banco fresco: nunca visto al afinar reglas
    for nombre, sel in (("dev", dev), ("fresco", fresco), ("sinfig", sinf), ("fresco2", fresco2)):
        por_archivo = {}
        for c in sel:
            por_archivo.setdefault((c[0], c[1]), []).append(c)
        regs = []
        for (f, gi), lst in por_archivo.items():
            filas = pq.ParquetFile(f).read_row_group(gi, columns=["image", "bboxes", "category_id", "pdf_cells", "metadata"]).to_pylist()
            for c in lst:
                regs.append(registro(filas[c[2]]))
        regs.sort(key=lambda r: r["id"])
        (trab / f"manifiesto_{nombre}.json").write_text(json.dumps(regs, ensure_ascii=False), "utf8")
        print(nombre, len(regs), "figs", sum(len(r["figs"]) for r in regs), flush=True)


if __name__ == "__main__":
    main()

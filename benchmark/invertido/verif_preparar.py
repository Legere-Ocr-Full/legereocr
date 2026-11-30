"""Listas de trabajo con verdad para la verificacion de la regla continua (bancos publicos, solo lectura).

  python -I benchmark/invertido/verif_preparar.py SALIDA_DIR [--wild N] [--omni N]

Variables: LEGERE_DESCARGAS (carpeta de datos publicos), LEGERE_OMNI_BASE (defecto: benchmark/externos/datos/omnidocbench).
Cada elemento: {clave, banco, ruta, gt: [{texto, caja:[x0,y0,x1,y1]}]} (cajas en px de la imagen ORIGINAL) o, sin cajas,
{gt_texto}. Escribe SALIDA_DIR/<banco>.json y las imagenes de CORD extraidas a SALIDA_DIR/cord_img/.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


def xfund(cu: Path, carpeta: str, imgs: Path, langs) -> list[dict]:
    out = []
    for lang in langs:
        d = json.loads((cu / carpeta / f"{lang}.val.json").read_text(encoding="utf-8"))
        for doc in d["documents"]:
            ruta = imgs / doc["img"]["fname"]
            if not ruta.exists():
                continue
            gt = [{"texto": w["text"], "caja": w["box"]} for seg in doc["document"] for w in seg["words"] if w["text"].strip()]
            out.append({"clave": f"{lang}__{doc['img']['fname']}", "banco": "xfund_" + ("cjk" if lang in ("ja", "zh") else "lat"),
                        "ruta": str(ruta), "gt": gt})
    return out


def cord(cu: Path, dest: Path) -> list[dict]:
    import pyarrow.parquet as pq
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for i, r in enumerate(pq.read_table(next((cu / "cord_v2").glob("test-*.parquet"))).to_pylist()):
        ruta = dest / f"cord_{i:03d}.png"
        if not ruta.exists():
            ruta.write_bytes(r["image"]["bytes"])
        g = json.loads(r["ground_truth"])
        gt = []
        for ln in g["valid_line"]:
            for w in ln["words"]:
                q = w["quad"]
                xs, ys = [q["x1"], q["x2"], q["x3"], q["x4"]], [q["y1"], q["y2"], q["y3"], q["y4"]]
                if w["text"].strip() and not w.get("is_key"):
                    gt.append({"texto": w["text"], "caja": [min(xs), min(ys), max(xs), max(ys)]})
                elif w["text"].strip():
                    gt.append({"texto": w["text"], "caja": [min(xs), min(ys), max(xs), max(ys)]})
        out.append({"clave": f"cord_{i:03d}", "banco": "cord", "ruta": str(ruta), "gt": gt})
    return out


def wild(cu: Path, n: int) -> list[dict]:
    base = cu / "wildreceipt_verif" / "ext" / "wildreceipt"
    out = []
    for ln in (base / "test.txt").read_text(encoding="utf-8").splitlines():
        j = json.loads(ln)
        gt = []
        for a in j["annotations"]:
            xs, ys = a["box"][0::2], a["box"][1::2]
            if a["text"].strip():
                gt.append({"texto": a["text"], "caja": [min(xs), min(ys), max(xs), max(ys)]})
        out.append({"clave": "wr_" + hashlib.sha1(j["file_name"].encode()).hexdigest()[:10], "banco": "wildreceipt",
                    "ruta": str(base / j["file_name"]), "gt": gt})
    out.sort(key=lambda t: t["clave"])
    return out[:n]


def smartdoc(cu: Path) -> list[dict]:
    base = cu / "smartdoc_qa"
    out = []
    for it in json.loads((base / "manifest.json").read_text(encoding="utf-8")):
        gt = base / "gt" / f"page_{it['D']}.txt"
        if gt.exists():
            out.append({"clave": it["img"], "banco": "smartdoc", "ruta": str(base / "img" / it["img"]),
                        "gt_texto": gt.read_text(encoding="utf-8-sig")})
    return out


def omni(n: int) -> list[dict]:
    base = Path(os.environ.get("LEGERE_OMNI_BASE") or RAIZ / "benchmark" / "externos" / "datos" / "omnidocbench")
    gt = json.loads((base / "OmniDocBench.json").read_text(encoding="utf-8"))
    out = []
    for p in sorted(gt, key=lambda p: p["page_info"]["image_path"]):
        ruta = base / "images" / p["page_info"]["image_path"]
        if not ruta.exists() or p["page_info"]["page_attribute"].get("language") not in ("english", None):
            continue
        g = []
        for e in p["layout_dets"]:
            if e.get("ignore") or e["category_type"] in ("table", "equation_isolated", "figure", "table_caption", "figure_caption"):
                continue
            if e.get("text", "").strip() and e.get("poly"):
                xs, ys = e["poly"][0::2], e["poly"][1::2]
                g.append({"texto": e["text"], "caja": [min(xs), min(ys), max(xs), max(ys)]})
        out.append({"clave": p["page_info"]["image_path"], "banco": "omnidoc", "ruta": str(ruta), "gt": g})
    return out[:n] if n else out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("salida", type=Path)
    ap.add_argument("--wild", type=int, default=150)
    ap.add_argument("--omni", type=int, default=0)
    a = ap.parse_args()
    cu = Path(os.environ["LEGERE_DESCARGAS"])
    a.salida.mkdir(parents=True, exist_ok=True)
    bancos = {
        "xfund_lat": xfund(cu, "xfund", cu / "xfund_x", ["es", "pt", "fr", "it", "de"]),
        "xfund_cjk": xfund(cu, "xfund_cjk", cu / "xfund_cjk" / "imgs", ["ja", "zh"]),
        "cord": cord(cu, a.salida / "cord_img"),
        "wildreceipt": wild(cu, a.wild),
        "smartdoc": smartdoc(cu),
        "omnidoc": omni(a.omni),
    }
    for k, v in bancos.items():
        (a.salida / f"{k}.json").write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
        print(k, len(v), sum(len(t.get("gt", [])) for t in v), "elementos de verdad")
    return 0


if __name__ == "__main__":
    sys.exit(main())

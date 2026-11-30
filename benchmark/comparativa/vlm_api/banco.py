"""Paso 1: arma los bancos PÚBLICOS, sus verdades y las imágenes que verá el VLM (~150 DPI). Local, sin red.

    VLM_TRABAJO=... LEGERE_OMNI_BASE=... LEGERE_DESCARGAS=... python -I -X utf8 benchmark/comparativa/vlm_api/banco.py

Bancos (nada de GT 172, 13 casos ni corpus real):
  T1  omni      50 páginas de OmniDocBench, partición ``prueba`` (misma regla que benchmark/markdown/analizar.py), inglés,
                sin tablas ni fórmulas aisladas (esas tienen su propio evaluador); verdad = texto de los bloques de lectura.
  T1  xfund_deg 30 páginas XFUND val es+de (15+15) degradadas con el generador ``fuerte`` de benchmark/idiomas/medir.py.
  T2  cord      CORD v2 test (100 recibos); verdad = ``gt_parse`` aplanado (F1 de campos de Donut).
  T2  xfund_kv  XFUND val es+de (25+25 formularios); verdad = pares pregunta -> respuesta de ``linking``.
Salida en VLM_TRABAJO: manifiesto.json, img/ (lo que lee Legere), vlm/ (lo que ve el VLM), verdad/<id>.json.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
sys.path.insert(0, str(AQUI))
import comun  # noqa: E402

SHA256_CORD = "51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7"
N_OMNI, N_XF_DEG, N_XF_KV = 50, 15, 25          # N_XF_* es por idioma
CATEGORIAS_LECTURA = {"text_block", "title", "figure_caption", "table_caption", "reference", "page_footnote",
                      "figure_footnote", "table_footnote", "code_txt", "equation_caption"}


def _env(nombre: str) -> Path:
    v = os.environ.get(nombre)
    if not v:
        sys.exit(f"falta la variable de entorno {nombre}")
    return Path(v)


def _imread(ruta: Path):
    return cv2.imdecode(np.fromfile(str(ruta), dtype=np.uint8), cv2.IMREAD_COLOR)


def _degradador():
    """``degradar`` de benchmark/idiomas/medir.py (nivel ``fuerte``), cargado por ruta."""
    spec = importlib.util.spec_from_file_location("idiomas_medir", RAIZ / "benchmark" / "idiomas" / "medir.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.degradar


def preparar_vlm(img: np.ndarray, destino: Path) -> tuple[int, int]:
    """Reduce (nunca amplía) a un lado largo de 150 DPI de A4 y guarda JPEG q92. Devuelve (ancho, alto) enviados."""
    alto, ancho = img.shape[:2]
    esc = min(1.0, comun.LADO_LARGO_VLM / max(alto, ancho))
    if esc < 1.0:
        img = cv2.resize(img, (round(ancho * esc), round(alto * esc)), interpolation=cv2.INTER_AREA)
    destino.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(destino))
    return img.shape[1], img.shape[0]


def _guardar_png(img: np.ndarray, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(destino))


def _html_a_texto(h: str) -> str:
    return re.sub(r"<[^>]+>", " ", h)


def _impar(n: str) -> bool:        # misma partición ajuste/prueba que benchmark/markdown/analizar.py
    return bool(hashlib.sha1(n.encode("utf8")).digest()[-1] & 1)


# --------------------------------------------------------------------------------------------------
def banco_omni(t: Path) -> list[dict]:
    base = _env("LEGERE_OMNI_BASE")
    gt = json.loads((base / "OmniDocBench.json").read_text(encoding="utf8"))
    cand = []
    for p in gt:
        info = p["page_info"]
        cats = {d["category_type"] for d in p["layout_dets"]}
        if (info["page_attribute"]["language"] == "english" and _impar(info["image_path"])
                and (base / "images" / info["image_path"]).exists()
                and not cats & {"equation_isolated", "table", "table_mask"}):
            cuerpo = [d for d in sorted((d for d in p["layout_dets"] if d["category_type"] in CATEGORIAS_LECTURA
                                         and d.get("text") and not d.get("ignore")),
                                        key=lambda d: (d.get("order") is None, d.get("order") or 0))]
            if len("".join(d["text"] for d in cuerpo)) >= 200:
                cand.append((p, cuerpo))
    cand.sort(key=lambda x: x[0]["page_info"]["image_path"])
    rng = random.Random(2026)
    elegidas = sorted(rng.sample(range(len(cand)), min(N_OMNI, len(cand))))
    out = []
    for k, i in enumerate(elegidas):
        p, cuerpo = cand[i]
        ident = f"omni{k:03d}"
        origen = base / "images" / p["page_info"]["image_path"]
        img_rel = f"img/{ident}{origen.suffix.lower()}"
        (t / "img").mkdir(exist_ok=True)
        shutil.copyfile(origen, t / img_rel)
        todo = []
        for d in p["layout_dets"]:
            for campo in ("text", "latex"):
                if d.get(campo):
                    todo.append(d[campo])
            if d.get("html"):
                todo.append(_html_a_texto(d["html"]))
        verdad = {"texto": "\n".join(d["text"] for d in cuerpo), "todo": "\n".join(todo)}
        out.append(_item(t, ident, "T1", "omni", "en", img_rel, verdad, _imread(t / img_rel)))
    return out


def _xfund_docs(idioma: str) -> tuple[list[dict], zipfile.ZipFile]:
    xf = _env("LEGERE_DESCARGAS") / "xfund"
    docs = json.loads((xf / f"{idioma}.val.json").read_text(encoding="utf8"))["documents"]
    return docs, zipfile.ZipFile(xf / f"{idioma}.val.zip")


def _img_zip(z: zipfile.ZipFile, fname: str):
    for n in z.namelist():
        if Path(n).name == fname and ".." not in n:
            return cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
    raise FileNotFoundError(fname)


def banco_xfund_deg(t: Path) -> list[dict]:
    degradar = _degradador()
    out = []
    for idioma in ("es", "de"):
        docs, z = _xfund_docs(idioma)
        for k, doc in enumerate(docs[:N_XF_DEG]):
            ident = f"xfd_{idioma}{k:02d}"
            img = degradar(_img_zip(z, doc["img"]["fname"]), "fuerte")
            _guardar_png(img, t / f"img/{ident}.png")
            texto = "\n".join(s["text"] for s in doc["document"] if s["text"].strip())
            out.append(_item(t, ident, "T1", "xfund_deg", idioma, f"img/{ident}.png", {"texto": texto, "todo": texto}, img))
    return out


def banco_xfund_kv(t: Path) -> list[dict]:
    out = []
    for idioma in ("es", "de"):
        docs, z = _xfund_docs(idioma)
        for k, doc in enumerate(docs[:N_XF_KV]):
            ident = f"xfk_{idioma}{k:02d}"
            img = _img_zip(z, doc["img"]["fname"])
            _guardar_png(img, t / f"img/{ident}.png")
            seg = {s["id"]: s for s in doc["document"]}
            pares = []
            for s in doc["document"]:
                for a, b in s.get("linking", []):
                    if seg[a]["label"] == "question" and seg[b]["label"] == "answer" and a == s["id"]:
                        pares.append([seg[a]["text"], seg[b]["text"]])
            texto = "\n".join(s["text"] for s in doc["document"] if s["text"].strip())
            out.append(_item(t, ident, "T2", "xfund_kv", idioma, f"img/{ident}.png", {"pares": pares, "todo": texto}, img))
    return out


def banco_cord(t: Path) -> list[dict]:
    import pyarrow.parquet as pq
    ruta = _env("LEGERE_DESCARGAS") / "cord_v2" / "test-00000-of-00001-9c204eb3f4e11791.parquet"
    if hashlib.sha256(ruta.read_bytes()).hexdigest() != SHA256_CORD:
        sys.exit("sha256 inesperado del parquet de CORD")
    out = []
    for i, fila in enumerate(pq.read_table(ruta).to_pylist()[:100]):
        ident = f"cord{i:03d}"
        datos = fila["image"]["bytes"]
        ext = ".png" if datos[1:4] == b"PNG" else ".jpg"
        (t / "img").mkdir(exist_ok=True)
        (t / f"img/{ident}{ext}").write_bytes(datos)
        g = json.loads(fila["ground_truth"])
        palabras = [w["text"] for b in g["valid_line"] for w in b["words"]]
        verdad = {"hojas": comun.aplanar(g["gt_parse"]), "todo": " ".join(palabras)}
        out.append(_item(t, ident, "T2", "cord", "id", f"img/{ident}{ext}", verdad, _imread(t / f"img/{ident}{ext}")))
    return out


def _item(t: Path, ident: str, tarea: str, banco: str, idioma: str, img_rel: str, verdad: dict, img) -> dict:
    alto, ancho = img.shape[:2]
    wv, hv = preparar_vlm(img, t / f"vlm/{ident}.jpg")
    (t / "verdad").mkdir(exist_ok=True)
    (t / f"verdad/{ident}.json").write_text(json.dumps(verdad, ensure_ascii=False), encoding="utf8")
    return {"id": ident, "tarea": tarea, "banco": banco, "idioma": idioma, "img": img_rel, "vlm": f"vlm/{ident}.jpg",
            "w": ancho, "h": alto, "w_vlm": wv, "h_vlm": hv}


def main() -> None:
    t = comun.trabajo()
    t.mkdir(parents=True, exist_ok=True)
    man = banco_omni(t) + banco_xfund_deg(t) + banco_cord(t) + banco_xfund_kv(t)
    (t / "manifiesto.json").write_text(json.dumps(man, ensure_ascii=False, indent=0), encoding="utf8")
    from collections import Counter
    print("paginas por banco:", dict(Counter(m["banco"] for m in man)))


if __name__ == "__main__":
    main()

"""Banco público con verdad para medir las SALIDAS de Legere contra su techo.

Cada página del banco trae su verdad normalizada, en píxeles de la imagen de entrada:
``palabras`` [{t, c}], ``lineas`` [{t, c, p}] (p = índices de palabras), ``bloques`` (OmniDocBench),
``tablas`` (sintético), ``texto`` (orden de lectura) y ``orden_fiable``.

Fuentes (todas públicas o sintéticas; nada del corpus real):
  omni      OmniDocBench local (``muestra.json``, 30 páginas de tipos variados): bloques con caja y texto.
  xfund     XFUND val: cajas de palabra y de segmento.
  cord      CORD v2 test: cajas de palabra y fila.
  foto      SmartDoc-QA (verdad de texto) y UVDoc (sin verdad de texto): fotos de celular.
  sint      las 24 páginas sintéticas de la comparativa (12 documentos, limpio y degradado), posiciones exactas.

Variables de entorno (sin valor por defecto con ruta del servidor):
  LEGERE_DESCARGAS        carpeta local de datos públicas (xfund, cord_v2, smartdoc_qa, uvdoc_benchmark)
  LEGERE_REPO_PRINCIPAL    raíz del repo que tiene los datos gitignorados (por defecto, este repo)
  LEGERE_BANCO_IMAGENES    dónde guardar las imágenes extraídas de CORD
Uso: ``python -I -X utf8 banco.py --salida DIR`` escribe ``DIR/manifiesto.json`` y ``DIR/verdad/<id>.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
RAIZ_DATOS = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or RAIZ)
SINT_DOCS = ["oficio_logos", "oficio_sello", "acta", "acta_tamanos", "formulario", "formulario_tabla",
             "tabla_reglada", "tabla_sin_reglas", "tabla_mixta", "dos_columnas", "horizontal",
             "oficio_sello_firma"]
SINT_DPI = 200
N_XFUND = 10
N_CORD = 5
N_SMARTDOC = 3
N_UVDOC = 2


def particion(clave: str) -> str:
    """``ajuste`` o ``prueba`` por hash del nombre (misma regla que ``benchmark/markdown``)."""
    return "prueba" if hashlib.sha1(clave.encode("utf8")).digest()[-1] & 1 else "ajuste"


def _descargas() -> Path:
    v = os.environ.get("LEGERE_DESCARGAS")
    if not v:
        sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos públicas).")
    return Path(v)


# ------------------------------------------------------------------ agrupar palabras en renglones
def agrupar_lineas(palabras: list[dict], hueco: float = 2.0) -> list[dict]:
    """Renglones visuales de una lista de palabras: misma fila (centros a menos de media altura) y sin hueco
    mayor que ``hueco`` alturas (dos columnas o dos celdas no se unen). Devuelve [{t, c, p}]."""
    if not palabras:
        return []
    idx = sorted(range(len(palabras)), key=lambda i: (palabras[i]["c"][1] + palabras[i]["c"][3]) / 2)
    filas: list[list[int]] = []
    centros: list[float] = []
    alturas: list[float] = []
    for i in idx:
        c = palabras[i]["c"]
        cy, h = (c[1] + c[3]) / 2, max(c[3] - c[1], 1.0)
        for k, f in enumerate(filas):
            if abs(cy - centros[k]) <= 0.5 * min(h, alturas[k]):
                f.append(i)
                n = len(f)
                centros[k] += (cy - centros[k]) / n
                alturas[k] += (h - alturas[k]) / n
                break
        else:
            filas.append([i])
            centros.append(cy)
            alturas.append(h)
    grupos = []
    for f in filas:
        f.sort(key=lambda i: palabras[i]["c"][0])
        grupo = [f[0]]
        for i in f[1:]:
            prev = palabras[grupo[-1]]["c"]
            h = max(prev[3] - prev[1], palabras[i]["c"][3] - palabras[i]["c"][1], 1.0)
            if palabras[i]["c"][0] - prev[2] > hueco * h:
                grupos.append(grupo)
                grupo = [i]
            else:
                grupo.append(i)
        grupos.append(grupo)
    grupos.sort(key=lambda g: (min(palabras[i]["c"][1] for i in g), min(palabras[i]["c"][0] for i in g)))
    return [{"t": " ".join(palabras[i]["t"] for i in g), "p": g,
             "c": [min(palabras[i]["c"][0] for i in g), min(palabras[i]["c"][1] for i in g),
                   max(palabras[i]["c"][2] for i in g), max(palabras[i]["c"][3] for i in g)]} for g in grupos]


def _pagina(id_: str, banco: str, imagen: Path, ancho: int, alto: int, **kw) -> dict:
    return {"id": id_, "banco": banco, "imagen": str(imagen), "ancho": ancho, "alto": alto,
            "palabras": kw.get("palabras"), "lineas": kw.get("lineas"), "bloques": kw.get("bloques"),
            "tablas": kw.get("tablas"), "texto": kw.get("texto"), "orden_fiable": kw.get("orden_fiable", False),
            "variante": kw.get("variante"), "verdad_cajas": kw.get("palabras") is not None,
            "pt_por_px": kw.get("pt_por_px"), "pdf_origen": kw.get("pdf_origen"),
            "particion": particion(kw.get("clave_particion") or id_)}


# ------------------------------------------------------------------ fuentes
def paginas_omni() -> list[dict]:
    base = Path(os.environ.get("LEGERE_OMNI_BASE") or RAIZ_DATOS / "benchmark" / "externos" / "datos" / "omnidocbench")
    gt = {p["page_info"]["image_path"]: p for p in json.loads((base / "OmniDocBench.json").read_text("utf8"))}
    salida = []
    for k, nombre in enumerate(json.loads((base / "muestra.json").read_text("utf8"))):
        p = gt[nombre]
        info = p["page_info"]
        bloques, textos = [], []
        for d in sorted(p["layout_dets"], key=lambda d: int(d.get("order") or 10 ** 6)):
            xs, ys = d["poly"][0::2], d["poly"][1::2]
            b = {"tipo": d["category_type"], "c": [min(xs), min(ys), max(xs), max(ys)],
                 "t": d.get("text") or "", "ignorar": str(d.get("ignore")) not in ("False", "None", "")}
            if d.get("html"):
                b["html"] = d["html"]
            bloques.append(b)
            if b["tipo"] in ("text_block", "title", "list_group", "code_txt") and b["t"]:
                textos.append(b["t"])
        attr = info["page_attribute"]
        salida.append(_pagina(f"omni_{k:02d}", "omni", base / "images" / nombre, info["width"], info["height"],
                              bloques=bloques, texto="\n".join(textos), orden_fiable=True,
                              variante=attr.get("data_source"), clave_particion=nombre))
        salida[-1]["nombre_original"] = nombre
    return salida


def paginas_xfund() -> list[dict]:
    cu = _descargas() / "xfund"
    imgs = _descargas() / "xfund_x"
    salida = []
    por_idioma = max(N_XFUND // 5, 1)
    for lang in ("es", "pt", "fr", "it", "de"):
        d = json.loads((cu / f"{lang}.val.json").read_text("utf8"))
        for doc in d["documents"][:por_idioma]:
            palabras, lineas = [], []
            for seg in doc["document"]:
                ids = []
                for w in seg["words"]:
                    if w["text"].strip():
                        ids.append(len(palabras))
                        palabras.append({"t": w["text"], "c": [float(v) for v in w["box"]]})
                if ids:
                    cs = [palabras[i]["c"] for i in ids]
                    lineas.append({"t": " ".join(palabras[i]["t"] for i in ids), "p": ids,
                                   "c": [min(c[0] for c in cs), min(c[1] for c in cs),
                                         max(c[2] for c in cs), max(c[3] for c in cs)]})
            f = doc["img"]["fname"]
            salida.append(_pagina(f"xfund_{f.rsplit('.', 1)[0]}", "xfund", imgs / f, doc["img"]["width"],
                                  doc["img"]["height"], palabras=palabras, lineas=lineas, variante=lang,
                                  texto=" ".join(p["t"] for p in palabras)))
    return salida


def paginas_cord() -> list[dict]:
    import pyarrow.parquet as pq
    from PIL import Image
    ruta = next((_descargas() / "cord_v2").glob("test-*.parquet"))
    tabla = pq.read_table(ruta)
    salida = []
    destino = os.environ.get("LEGERE_BANCO_IMAGENES")
    if not destino:
        sys.exit("Falta LEGERE_BANCO_IMAGENES (carpeta donde guardar las imágenes de CORD).")
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    paso = max(tabla.num_rows // N_CORD, 1)
    for k in range(N_CORD):
        fila = tabla.slice(k * paso, 1).to_pylist()[0]
        g = json.loads(fila["ground_truth"])
        img = Image.open(io.BytesIO(fila["image"]["bytes"])).convert("RGB")
        ruta_img = destino / f"cord_{k:02d}.png"
        img.save(ruta_img)
        palabras, filas = [], {}
        for ln in g["valid_line"]:
            for w in ln["words"]:
                if not w["text"].strip():
                    continue
                q = w["quad"]
                xs = [q["x1"], q["x2"], q["x3"], q["x4"]]
                ys = [q["y1"], q["y2"], q["y3"], q["y4"]]
                filas.setdefault(w["row_id"], []).append(len(palabras))
                palabras.append({"t": w["text"], "c": [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]})
        lineas = []
        for ids in filas.values():
            ids.sort(key=lambda i: palabras[i]["c"][0])
            cs = [palabras[i]["c"] for i in ids]
            lineas.append({"t": " ".join(palabras[i]["t"] for i in ids), "p": ids,
                           "c": [min(c[0] for c in cs), min(c[1] for c in cs), max(c[2] for c in cs), max(c[3] for c in cs)]})
        lineas.sort(key=lambda ln: (ln["c"][1], ln["c"][0]))
        salida.append(_pagina(f"cord_{k:02d}", "cord", ruta_img, img.width, img.height, palabras=palabras,
                              lineas=lineas, texto="\n".join(ln["t"] for ln in lineas), orden_fiable=True))
    return salida


def paginas_fotos() -> list[dict]:
    from PIL import Image
    cu = _descargas()
    salida = []
    man = json.loads((cu / "smartdoc_qa" / "manifest.json").read_text("utf8"))
    for m in man[::max(len(man) // N_SMARTDOC, 1)][:N_SMARTDOC]:
        ruta = cu / "smartdoc_qa" / "img" / m["img"]
        txt = cu / "smartdoc_qa" / "gt" / f"page_{m['D']}.txt"
        with Image.open(ruta) as im:
            w, h = im.size
        salida.append(_pagina(f"foto_smartdoc_{m['D']}", "foto", ruta, w, h, variante="smartdoc",
                              texto=txt.read_text("utf-8-sig") if txt.exists() else None))
    uv = cu / "uvdoc_benchmark" / "x" / "UVDoc_benchmark" / "img"
    for n in sorted(p.stem for p in uv.glob("*.png"))[::25][:N_UVDOC]:
        with Image.open(uv / f"{n}.png") as im:
            w, h = im.size
        salida.append(_pagina(f"foto_uvdoc_{n}", "foto", uv / f"{n}.png", w, h, variante="uvdoc"))
    return salida


def paginas_sintetico() -> list[dict]:
    base = RAIZ_DATOS / "benchmark" / "validacion" / "word_excel_sintetico"
    man = {m["id"]: m for m in json.loads((base / "manifiesto.json").read_text("utf8"))}
    salida = []
    for id_ in SINT_DOCS:
        m = man[id_]
        v = json.loads(Path(m["verdad"]).read_text("utf8"))
        pg = v["paginas"][0]
        esc = SINT_DPI / 72.0
        palabras = [{"t": w["t"], "c": [x * esc for x in w["caja"]], "tam": w.get("tam"), "negrita": w.get("negrita")}
                    for w in pg["palabras"] if w["t"].strip()]
        lineas = agrupar_lineas(palabras)
        for var, clave in (("limpio", "limpio"), ("deg", "degradado")):
            p = _pagina(f"sint_{id_}_{var}", "sint", Path(m[clave]), round(pg["ancho"] * esc), round(pg["alto"] * esc),
                        palabras=palabras if var == "limpio" else None, lineas=lineas if var == "limpio" else None,
                        tablas=v.get("tablas"), texto=" ".join(w["t"] for w in palabras), orden_fiable=True,
                        variante=var, pt_por_px=1 / esc, pdf_origen=m["pdf"], clave_particion=id_)
            # la verdad en pt del PDF vale para las dos variantes: el degradado se mide normalizando la página
            p["palabras_pt"] = [{"t": w["t"], "c": w["caja"]} for w in pg["palabras"] if w["t"].strip()]
            p["imagenes_pt"] = pg.get("imagenes")
            p["dims_pt"] = [pg["ancho"], pg["alto"]]
            salida.append(p)
    return salida


def construir() -> list[dict]:
    return paginas_sintetico() + paginas_xfund() + paginas_cord() + paginas_fotos() + paginas_omni()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, default=os.environ.get("LEGERE_BANCO_TRABAJO"))
    a = ap.parse_args()
    if not a.salida:
        sys.exit("Falta --salida o LEGERE_BANCO_TRABAJO")
    (a.salida / "verdad").mkdir(parents=True, exist_ok=True)
    paginas = construir()
    resumen = []
    for p in paginas:
        (a.salida / "verdad" / f"{p['id']}.json").write_text(json.dumps(p, ensure_ascii=False), "utf-8")
        resumen.append({k: p[k] for k in ("id", "banco", "particion", "imagen", "ancho", "alto", "variante", "verdad_cajas")})
    (a.salida / "manifiesto.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1), "utf-8")
    por: dict = {}
    for p in paginas:
        por[(p["banco"], p["particion"])] = por.get((p["banco"], p["particion"]), 0) + 1
    print(len(paginas), "páginas;", {f"{b}/{q}": n for (b, q), n in sorted(por.items())})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

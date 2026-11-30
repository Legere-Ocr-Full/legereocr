r"""Mide el PDF TRANSCRITO de fotos (tickets) antes/despues de las piezas de ``mejora-tickettrans``.

    LEGERE_DESCARGAS=<descargas> LEGERE_MODELOS=<modelos> .venv\Scripts\python.exe -I -X utf8 \
        benchmark\fotos\medir_tickettrans.py --banco wr_ajuste --salida r.jsonl [--n 200]

Bancos: ``wr_ajuste`` / ``wr_prueba`` (WildReceipt, indices pares / impares, muestra con semilla 20261024),
``cord`` (parquet de prueba), ``cord_train`` (ajuste de espacios), ``smartdoc``, ``uvdoc``. Por imagen corre dos
variantes INTERCALADAS (el orden alterna): ``antes`` (todas las piezas apagadas por variable de entorno) y ``despues``
(defecto). Cada una escribe el PDF transcrito, lo mide con pdfium y lo borra. Una linea JSON por imagen.

Metricas por PDF: area de imagenes incrustadas (fraccion de la pagina) y su numero; palabras visibles, las de letra
< 0.6x la mediana de la pagina; digitos sueltos con aspecto de superindice; CER del texto; espacios omitidos y sobrantes
contra la verdad (solo CORD, que trae espacios); renglones TECLEADOS (fuera de toda imagen incrustada) con CER >= 0.5.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

APAGADO = {"LEGERE_PAPEL_FUERA": "0", "LEGERE_PAPEL_CROMA": "0", "LEGERE_TOPE_MISMA_FILA": "0",
           "LEGERE_SUELTOS_ALINEAR": "0"}
VARIANTES = {   # nombre -> variables que se fijan sobre APAGADO; None = quitar la variable (defecto de la rama)
    "h1": {"LEGERE_PAPEL_FUERA": "1", "LEGERE_PAPEL_CROMA": "1", "LEGERE_PAPEL_MASCARA": "0",
           "LEGERE_TOPE_MISMA_FILA": "1", "LEGERE_SUELTOS_ALINEAR": None},     # H1: casco por pixeles
    "h1b": {"LEGERE_PAPEL_FUERA": "1", "LEGERE_PAPEL_CROMA": "1", "LEGERE_PAPEL_MASCARA": None,
            "LEGERE_TOPE_MISMA_FILA": "1", "LEGERE_SUELTOS_ALINEAR": None},    # H1b: mascara de la correccion de foto
}
ENCENDIDO = {"LEGERE_PAPEL_FUERA": "1", "LEGERE_PAPEL_CROMA": "1"}     # las dos piezas opt-in, activas en «despues»


def _cuar() -> Path:
    v = os.environ.get("LEGERE_DESCARGAS")
    if not v:
        sys.exit("Falta LEGERE_DESCARGAS (carpeta local de datos escaneados).")
    return Path(v)


def banco(nombre: str, n: int) -> list[dict]:
    cu = _cuar()
    out: list[dict] = []
    if nombre.startswith("wr_"):
        base = cu / "wildreceipt_verif" / "ext" / "wildreceipt"
        filas = []
        for f in ("train.txt", "test.txt"):
            for linea in (base / f).read_text(encoding="utf-8").splitlines():
                if linea.strip():
                    filas.append(json.loads(linea))
        if nombre == "wr_nueva":        # PRUEBA nueva (semilla 2411): ni AJUSTE ni PRUEBA de las vueltas anteriores
            usados = set()
            for pr in (0, 1):
                ix = [i for i in range(len(filas)) if i % 2 == pr]
                usados |= set(random.Random(20261024).sample(ix, min(200, len(ix))))
            idx = [i for i in range(len(filas)) if i not in usados]
            elegidos = sorted(random.Random(2411).sample(idx, min(n, len(idx))))
        else:
            par = 0 if nombre == "wr_ajuste" else 1
            idx = [i for i in range(len(filas)) if i % 2 == par]
            elegidos = sorted(random.Random(20261024).sample(idx, min(n, len(idx))))
        for i in elegidos:
            d = filas[i]
            lineas = [a["text"] for a in d["annotations"]]
            out.append({"id": f"wr_{i:04d}", "img": str(base / d["file_name"]), "gt": "".join(lineas),
                        "gt_lineas": lineas, "espacios": False})
    elif nombre.startswith("cord"):
        import pyarrow.parquet as pq
        from medir_cord import texto_gt
        pq_ruta = (cu / "cord_v2_train" / "train0.parquet") if nombre in ("cord_train", "cord_nueva") else next(
            (cu / "cord_v2").glob("test-*.parquet"))
        tmp = Path(tempfile.mkdtemp(prefix="cord_"))
        filas_cord = pq.read_table(pq_ruta).to_pylist()
        if nombre == "cord_nueva":      # PRUEBA nueva: 100 de las 200 de train con semilla 2411
            filas_cord = [filas_cord[i] for i in sorted(random.Random(2411).sample(range(len(filas_cord)), min(n, len(filas_cord))))]
        for i, fila in enumerate(filas_cord[:n]):
            d = fila["image"]["bytes"]
            p = tmp / f"cord_{i:03d}{'.png' if d[1:4] == b'PNG' else '.jpg'}"
            p.write_bytes(d)
            g = texto_gt(fila["ground_truth"])
            out.append({"id": f"cord_{i:03d}", "img": str(p), "gt": " ".join(g.split("\n")),
                        "gt_lineas": g.split("\n"), "espacios": True})
    elif nombre == "smartdoc":
        sd = cu / "smartdoc_qa"
        for it in json.loads((sd / "manifest.json").read_text(encoding="utf-8"))[:n]:
            g = (sd / "gt" / f"page_{it['D']}.txt").read_text(encoding="utf-8", errors="replace")
            out.append({"id": f"sd_{it['D']:02d}", "img": str(sd / "img" / it["img"]), "gt": " ".join(g.split()),
                        "gt_lineas": [x for x in g.splitlines() if x.strip()], "espacios": True})
    elif nombre == "uvdoc":
        uv = cu / "uvdoc_benchmark" / "x" / "UVDoc_benchmark"
        from legereocr import Legere
        leg = Legere(perfil="maximo", modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
        for i in range(25, 50)[:n]:
            nn = f"{i:05d}"
            g = leg.texto(uv / "texture_sample" / f"{nn}.png")
            out.append({"id": f"uv_{nn}", "img": str(uv / "img" / f"{nn}.png"), "gt": " ".join(g.split()),
                        "gt_lineas": [x for x in g.splitlines() if x.strip()], "espacios": True})
    else:
        sys.exit(f"banco desconocido: {nombre}")
    return out


# ------------------------------- metricas del PDF ---------------------------------------------------------------


_RENDER: dict = {}


def _render(pag):
    """Render a escala 0.6 de la pagina (una sola vez por PDF; lo comparten el negro y el papel)."""
    import numpy as np
    if "r" not in _RENDER:
        _RENDER["r"] = np.array(pag.render(scale=0.6).to_pil().convert("RGB"))
    return _RENDER["r"]


def _de_papel_e_islitas(pag, imagenes, palabras, w, h) -> tuple:
    """(delta E76 medio del papel de las imagenes contra blanco, islitas): una islita es una imagen con ancho < 1.5x su alto
    con texto tecleado visible en su mismo renglon a menos de 4 alturas. Papel de una imagen = mediana de su mitad mas clara."""
    import cv2
    import numpy as np
    esc = 0.6
    rgb = _render(pag)
    des = []
    isl = 0
    for (l, b, r, t) in imagenes:
        x0, x1 = int(l * esc), int(r * esc) + 1
        y0, y1 = int((h - t) * esc), int((h - b) * esc) + 1
        z = rgb[max(0, y0):y1, max(0, x0):x1]
        if z.size < 30:
            continue
        gris = z.mean(axis=2)
        claro = z[gris >= np.percentile(gris, 50)]
        med = np.median(claro, axis=0).astype(np.uint8).reshape(1, 1, 3)
        lab = cv2.cvtColor(med, cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
        lab = np.array([lab[0] * 100 / 255, lab[1] - 128, lab[2] - 128])
        des.append(float(np.linalg.norm(lab - np.array([100.0, 0.0, 0.0]))))
        ah, an = t - b, r - l
        if an < 1.5 * ah:
            for _tx, _tam, (l2, b2, r2, t2) in palabras:
                ov = min(t, t2) - max(b, b2)
                gap = max(l2 - r, l - r2)
                if ov >= 0.5 * min(ah, t2 - b2) and gap < 4 * ah:
                    isl += 1
                    break
    return (round(float(np.mean(des)), 2) if des else None), isl


def _negro_grande(pag) -> float:
    """Fraccion de la pagina renderizada ocupada por manchas casi negras GRANDES y compactas (triangulos del vacio del
    desabombado, borde de la mesa): una letra o una barra de codigo no llegan al 0.3 % del area."""
    import cv2
    import numpy as np
    g = (_render(pag) @ np.array([0.299, 0.587, 0.114])).astype(np.uint8)
    b = (g < 45).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(b, 8)
    tot = 0
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a > 0.003 * g.size and a > 0.35 * w * h:
            tot += a
    return round(tot / g.size, 4)


def _cajas_dud(ruta: str) -> list:
    """Cajas (l, b, r, t) en pt de los recortes de renglon dudoso/inestable (XObject ``/Dud<N>``, dibujados con ``/GSMul gs``)."""
    import re

    import pikepdf
    out = []
    with pikepdf.open(ruta) as pdf:
        c = pdf.pages[0].Contents
        cuerpo = c.read_bytes() if not isinstance(c, pikepdf.Array) else b"".join(x.read_bytes() for x in c)
    for m in re.finditer(rb"/GSMul gs ([-\d.]+) 0 0 ([-\d.]+) ([-\d.]+) ([-\d.]+) cm /Dud\d+ Do", cuerpo):
        w, h, x, y = (float(v) for v in m.groups())
        out.append((x, y, x + w, y + h))
    return out


def medir_pdf(ruta: str) -> dict:
    import ctypes

    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    _RENDER.clear()
    pdf = pdfium.PdfDocument(ruta)
    pag = pdf[0]
    w, h = pag.get_size()
    tp = pag.get_textpage()
    imagenes, palabras = [], []
    for obj in pag.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE, raw.FPDF_PAGEOBJ_TEXT]):
        l, b, r, t = obj.get_bounds()
        if obj.type == raw.FPDF_PAGEOBJ_IMAGE:
            imagenes.append((l, b, r, t))
            continue
        if raw.FPDFTextObj_GetTextRenderMode(obj.raw) != 0:      # invisible (capa OCR sobre imagen)
            continue
        tam = ctypes.c_float(0)
        raw.FPDFTextObj_GetFontSize(obj.raw, ctypes.byref(tam))
        txt = tp.get_text_bounded(l - 0.5, b - 0.5, r + 0.5, t + 0.5).strip()
        if txt:
            palabras.append((txt, float(tam.value), (l, b, r, t)))
    negro = _negro_grande(pag)
    dud = _cajas_dud(ruta)
    de_papel, islitas = _de_papel_e_islitas(pag, dud, palabras, w, h)
    pdf.close()
    med = statistics.median(p[1] for p in palabras) if palabras else 0.0
    chicas = [p for p in palabras if med and p[1] < 0.6 * med]
    sup = 0
    for txt, tam, (l, b, r, t) in palabras:
        if not (txt.isdigit() and len(txt) <= 2):
            continue
        for txt2, tam2, (l2, b2, r2, t2) in palabras:
            if txt2 is txt or len(txt2) < 2 or tam >= 0.8 * tam2:
                continue
            if 0 <= l2 - r <= 3 * tam2 and abs((t + b) / 2 - (t2 + b2) / 2) < tam2 and b - b2 > 0.15 * tam2:
                sup += 1
                break
    area = sum((r - l) * (t - b) for l, b, r, t in imagenes) / max(1.0, w * h)
    return {"n_img": len(imagenes), "area_img": round(area, 4), "n_pal": len(palabras), "n_chicas": len(chicas),
            "n_super": sup, "negro": negro, "de_papel": de_papel, "islitas": islitas, "med_tam": round(med, 2), "imgs": [[round(v, 1) for v in c] for c in imagenes],
            "dim_pt": [w, h]}


def _sin_esp(t: str) -> str:
    return "".join(t.split())


def espacios_vs_verdad(gt: str, out: str) -> tuple[int, int, int]:
    """(omitidos, sobrantes, espacios de la verdad) alineando los caracteres sin espacio de ambos textos."""
    def marcas(t):
        s, esp = [], []
        for ch in " ".join(t.split()):
            if ch == " ":
                if esp:
                    esp[-1] = True
            else:
                s.append(ch.lower())
                esp.append(False)
        return "".join(s), esp
    a, ea = marcas(gt)
    b, eb = marcas(out)
    om = ex = 0
    for i, j, n in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(n - 1):                       # dentro del bloque, ambos vecinos emparejados
            if ea[i + k] and not eb[j + k]:
                om += 1
            elif eb[j + k] and not ea[i + k]:
                ex += 1
    return om, ex, sum(ea[:-1])


CONTEO = {"en_img_ok": 0}
DETALLE: list = []     # --detalle: una fila por renglon tecleado (para calibrar la regla de imagen por confianza)


def renglones_tecleados(doc, imgs, gt_lineas, esc) -> tuple[int, int]:
    """(tecleados, inventados): renglones fuera de toda imagen incrustada; inventado = CER aprox >= 0.5 contra todos los
    renglones de la verdad."""
    from rapidfuzz import fuzz
    pag = doc.paginas[0]
    alto_pt = imgs["dim_pt"][1]
    cajas = imgs["imgs"]
    verdad = [_sin_esp(x).lower() for x in gt_lineas if x.strip()]
    tecl = inv = 0
    for ln in pag.lineas:
        t = _sin_esp(ln.texto).lower()
        if not t or (ln.confianza < 0.4 and len(t) <= 3):
            continue
        cx, cy = (ln.caja[0] + ln.caja[2]) / 2 * esc, alto_pt - (ln.caja[1] + ln.caja[3]) / 2 * esc
        if any(l <= cx <= r and b <= cy <= tt for l, b, r, tt in cajas):
            if 1.0 - max((fuzz.partial_ratio(t, g) for g in verdad), default=0) / 100.0 < 0.5:
                CONTEO["en_img_ok"] += 1             # renglon correcto que quedo dentro de una imagen
            continue
        tecl += 1
        mejor = max((fuzz.partial_ratio(t, g) for g in verdad), default=0) / 100.0
        if 1.0 - mejor >= 0.5:
            inv += 1
        if True:
            pc = [p.confianza for p in (ln.palabras or [])]
            DETALLE.append({"t": ln.texto[:40], "conf": round(ln.confianza, 4), "n": len(t),
                            "pmin": round(min(pc), 3) if pc else None,
                            "pbaja": round(sum(c < 0.8 for c in pc) / len(pc), 3) if pc else None,
                            "alto": round(ln.caja[3] - ln.caja[1], 1), "ancho": round(ln.caja[2] - ln.caja[0], 1),
                            "cer": round(1.0 - mejor, 3)})
    return tecl, inv


def _filas_relectura(pag, gt_lineas) -> list:
    """Por renglon releido: confianza, distancias entre lecturas y CER contra la verdad (para el AUC de la senal)."""
    from rapidfuzz import fuzz
    verdad = [_sin_esp(x).lower() for x in gt_lineas if x.strip()]
    out = []
    for f in (pag.diagnostico or {}).get("foto_relectura") or []:
        for ln in pag.lineas:
            if all(abs(a - b) <= 2.0 for a, b in zip(ln.caja, f[:4])):
                t = _sin_esp(ln.texto).lower()
                mejor = max((fuzz.partial_ratio(t, g) for g in verdad), default=0) / 100.0
                out.append({"t": t[:30], "n": len(t), "conf": f[5], "pun": f[4], "d": f[7], "dm": f[6], "cer": round(1.0 - mejor, 3),
                            "ancho": round(ln.caja[2] - ln.caja[0], 1), "alto": round(ln.caja[3] - ln.caja[1], 1)})
                break
    return out


def fijar_variante(variante: str) -> tuple:
    """Fija las variables de entorno de la variante; devuelve ``(base, viejo)`` para ``restaurar``."""
    import re
    base_v = variante.split("_")[0]
    fich = variante.split("_")[1:]
    conf = next((f[1:] for f in fich if re.fullmatch(r"c\d+", f)), "")
    mv = re.search(r"_v(\d+)_(\d+)", variante)
    rel = next((f[1:] for f in fich if re.fullmatch(r"r\d+", f)), "")      # r25 = LEGERE_FOTO_RELECTURA=0.25
    blanco = "1" if "B" in fich else ("local" if "L" in fich else "")          # H2: B = papel del anillo, L = papel local
    islas = "I" in fich                                                        # H3
    sufijo = conf
    NUEVAS = ["LEGERE_FOTO_RELECTURA", "LEGERE_FOTO_ISLITAS", "LEGERE_FOTO_IMAGEN_BLANCO"]
    viejo = {k: os.environ.get(k) for k in list(APAGADO) + ["LEGERE_PAPEL_MASCARA", "LEGERE_FOTO_IMAGEN_CONF",
                                                  "LEGERE_FOTO_IMAGEN_VECINAS"] + NUEVAS}
    if True:
        os.environ["LEGERE_FOTO_ISLITAS"] = "1" if islas else "0"
        os.environ["LEGERE_FOTO_IMAGEN_BLANCO"] = blanco or "0"
        if rel:
            os.environ["LEGERE_FOTO_RELECTURA"] = "0.%s" % rel
        else:
            os.environ["LEGERE_FOTO_RELECTURA"] = "0"
        if mv:
            os.environ["LEGERE_FOTO_IMAGEN_VECINAS"] = f"0.{mv.group(1)}:0.{mv.group(2)}"
        else:
            os.environ.pop("LEGERE_FOTO_IMAGEN_VECINAS", None)
        if sufijo:
            os.environ["LEGERE_FOTO_IMAGEN_CONF"] = "0.%s" % sufijo
        elif base_v == "despues":
            os.environ.pop("LEGERE_FOTO_IMAGEN_CONF", None)
        else:
            os.environ["LEGERE_FOTO_IMAGEN_CONF"] = "0"
        variante = base_v
        for k, v in (VARIANTES.get(variante) or {}).items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for k, v in ({} if variante in VARIANTES else APAGADO).items():
            if variante == "antes":
                os.environ[k] = v
            elif k in ENCENDIDO:
                os.environ[k] = ENCENDIDO[k]
            else:
                os.environ.pop(k, None)
    return base_v, viejo


def restaurar(viejo: dict) -> None:
    for k, v in viejo.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def una(leg, it: dict, variante: str, tmp: Path, cache: dict) -> dict:
    import metricas
    from legereocr.salidas.pdf_transcrito import _factor_pt, pdf_transcrito
    try:
        base_v, viejo = None, {}
        base_v, viejo = fijar_variante(variante)
        variante = base_v
        clave = os.environ.get("LEGERE_PAPEL_FUERA", "") == "1"     # el documento solo depende de la rejilla de papel
        if clave not in cache:
            # la senal de relectura se calcula UNA vez por imagen (todas las distancias: el umbral se aplica al escribir)
            ant = os.environ.get("LEGERE_FOTO_RELECTURA")
            os.environ["LEGERE_FOTO_RELECTURA"] = "0.01"
            t_doc = time.perf_counter()
            try:
                cache[clave] = leg._doc_e_imagenes(it["img"], None, None, con_figuras=True)
            finally:
                os.environ["LEGERE_FOTO_RELECTURA"] = ant if ant is not None else "0"
            cache[("t", clave)] = time.perf_counter() - t_doc
        doc, imagenes = cache[clave]
        salida = tmp / f"{it['id']}_{variante}.pdf"
        t0 = time.perf_counter()
        pdf_transcrito(doc, salida, imagenes=imagenes or None, idioma=leg._idioma, dominio=leg._dominio)
        seg = time.perf_counter() - t0
    finally:
        for k, v in viejo.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    m = medir_pdf(str(salida))
    pag = doc.paginas[0]
    texto = " ".join(ln.texto for ln in pag.lineas)
    gt = it["gt"]
    if it["espacios"]:
        m["cer"] = metricas.cer(gt, texto)
        om, ex, tot = espacios_vs_verdad(gt, texto)
        m.update(esp_omit=om, esp_sobr=ex, esp_tot=tot)
    else:
        m["cer"] = metricas.cer(_sin_esp(gt), _sin_esp(texto))
    DETALLE.clear()
    CONTEO["en_img_ok"] = 0
    m["tecl"], m["inventadas"] = renglones_tecleados(doc, m, it["gt_lineas"], _factor_pt(pag))
    m["en_img_ok"] = CONTEO["en_img_ok"]
    m["foto"] = bool((pag.diagnostico or {}).get("foto") or (pag.diagnostico or {}).get("foto_correccion"))
    if os.environ.get("MEDIR_DETALLE") == "1":
        m["det"] = list(DETALLE)
    m["seg"] = round(seg, 2)                       # solo el escritor del PDF
    _tm = (pag.diagnostico or {}).get("tiempos_ms") or {}
    m["seg_rel"] = round(float(_tm.get("foto_relectura", 0.0)) / 1000.0, 2)
    m["seg_doc"] = round(cache.get(("t", clave), 0.0) - m["seg_rel"], 2)
    m["n_rel"] = len((pag.diagnostico or {}).get("foto_relectura") or [])
    if os.environ.get("MEDIR_REL") == "1" and variante == "antes":
        m["rel"] = _filas_relectura(pag, it["gt_lineas"])
    m["fuera_papel"] = (pag.diagnostico or {}).get("figuras_fuera_papel", 0)
    try:
        salida.unlink()
    except OSError:
        pass
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--variantes", default="antes,despues", help="nombres separados por coma: antes,despues,h1,h1b; sufijo _cNN fija LEGERE_FOTO_IMAGEN_CONF=0.NN")
    ap.add_argument("--desde", type=int, default=0, help="reanudar: salta las primeras N imagenes")
    a = ap.parse_args()
    from legereocr import Legere
    leg = Legere(modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
    items = banco(a.banco, a.n)
    tmp = Path(tempfile.mkdtemp(prefix="tt_"))
    modo = "a" if a.desde else "w"
    with open(a.salida, modo, encoding="utf-8") as f:
        for k, it in enumerate(items):
            if k < a.desde:
                continue
            vs = a.variantes.split(",")
            orden = vs if k % 2 == 0 else vs[::-1]
            fila = {"id": it["id"]}
            cache: dict = {}
            try:
                for v in orden:
                    fila[v] = una(leg, it, v, tmp, cache)
            except Exception as exc:                         # noqa: BLE001
                import traceback
                fila["error"] = f"{type(exc).__name__}: {exc}"[:200]
                fila["traza"] = traceback.format_exc()[-400:]
            for _d, _im in (v for k, v in cache.items() if not isinstance(k, tuple)):
                try:
                    _im.__exit__(None, None, None)
                except Exception:      # noqa: BLE001
                    pass
            f.write(json.dumps(fila, ensure_ascii=False) + "\n")
            f.flush()
            print(k, it["id"], fila.get("error", ""), flush=True)
    leg.cerrar()


if __name__ == "__main__":
    main()

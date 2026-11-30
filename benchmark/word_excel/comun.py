"""Utilidades comunes del arnés de métricas de Word/Excel.

Aquí viven: puente a LibreOffice en WSL, extracción de palabras/imágenes de un PDF
(pypdfium2), normalización de texto, emparejamiento de palabras y las métricas puras
(sin WSL ni modelos), para que ``tests/test_arnes_word_excel.py`` las pruebe rápido.
"""
from __future__ import annotations

import ctypes
import difflib
import hashlib
import re
import statistics
import subprocess
import unicodedata
from pathlib import Path

WSL = r"C:\Program Files\WSL\wsl.exe"
DISTRO = "Ubuntu"
RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "benchmark" / "validacion" / "word_excel_sintetico"
MUESTRA_REAL = RAIZ / "benchmark" / "validacion" / "word-excel-2026-10-18"
DPI = 200


# ----------------------------------------------------------------- LibreOffice / WSL
def a_wsl(p: Path) -> str:
    p = Path(p).resolve()
    return "/mnt/" + p.drive[0].lower() + p.as_posix()[2:]


def wsl(script: str, timeout: int = 1800) -> subprocess.CompletedProcess:
    return subprocess.run(
        [WSL, "-d", DISTRO, "--", "bash", "-c", script],
        capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace",
    )


def convertir_a_pdf(origenes: list[Path], destino: Path, reutilizar: bool = True) -> dict[str, Path | None]:
    """Convierte docx/xlsx a PDF con LibreOffice (un soffice por archivo). Devuelve {stem: pdf|None}."""
    destino.mkdir(parents=True, exist_ok=True)
    lineas = ["export HOME=/tmp/lo_home_arnes; mkdir -p $HOME"]
    resultado: dict[str, Path | None] = {}
    pendientes = 0
    for f in origenes:
        pdf = destino / (f.stem + ".pdf")
        resultado[f.stem] = pdf
        if reutilizar and pdf.is_file() and pdf.stat().st_mtime >= f.stat().st_mtime:
            continue
        pendientes += 1
        lineas.append(f"rm -f '{a_wsl(pdf)}'")
        lineas.append(
            "timeout 240 soffice --headless --norestore -env:UserInstallation=file:///tmp/lo_prof_arnes "
            f"--convert-to pdf --outdir '{a_wsl(destino)}' '{a_wsl(f)}' >/dev/null 2>&1")
    if pendientes:
        wsl("\n".join(lineas))
    return {k: (v if v and v.is_file() else None) for k, v in resultado.items()}


# ------------------------------------------------------------------------ texto
def normalizar(texto: str) -> str:
    """Minúsculas, sin tildes ni puntuación de borde: para emparejar palabras."""
    t = unicodedata.normalize("NFKD", texto).lower()
    t = "".join(c for c in t if not unicodedata.combining(c))
    return t.strip(".,;:()[]\"'«»")


def distancia_edicion(a: str, b: str) -> int:
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:
        previa = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            act = [i]
            for j, cb in enumerate(b, 1):
                act.append(min(previa[j] + 1, act[j - 1] + 1, previa[j - 1] + (ca != cb)))
            previa = act
        return previa[-1]


def cer(ref: str, hip: str) -> float:
    ref = " ".join(ref.split())
    hip = " ".join(hip.split())
    if not ref:
        return 0.0 if not hip else 1.0
    return distancia_edicion(ref, hip) / len(ref)


# ------------------------------------------------------------ extracción de un PDF
def _info_fuente(tp, i: int) -> tuple[str, int]:
    import pypdfium2.raw as raw
    buf = ctypes.create_string_buffer(256)
    flags = ctypes.c_int(0)
    n = raw.FPDFText_GetFontInfo(tp, i, buf, 256, ctypes.byref(flags))
    nombre = buf.value.decode("latin-1") if n else ""
    peso = raw.FPDFText_GetFontWeight(tp, i)
    return nombre, int(peso)


def es_negrita(nombre: str, peso: int) -> bool:
    n = nombre.lower()
    return peso >= 600 or "bold" in n or "black" in n or n.endswith("-bd")


def extraer_pdf(ruta: Path) -> dict:
    """Palabras (pt, origen arriba-izq), imágenes y tamaño de cada página de un PDF."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    pdf = pdfium.PdfDocument(str(ruta))
    paginas = []
    try:
        for ip in range(len(pdf)):
            pag = pdf[ip]
            W, H = pag.get_size()
            tp = pag.get_textpage()
            n = tp.count_chars()
            texto = tp.get_text_range(0, n) if n else ""
            palabras: list[dict] = []
            actual: list[int] = []

            def cerrar() -> None:
                if not actual:
                    return
                cajas = [tp.get_charbox(i) for i in actual]   # l,b,r,t (y hacia arriba)
                x0 = min(c[0] for c in cajas)
                x1 = max(c[2] for c in cajas)
                yb = min(c[1] for c in cajas)
                yt = max(c[3] for c in cajas)
                tam = statistics.median(raw.FPDFText_GetFontSize(tp, i) for i in actual)
                nom, peso = _info_fuente(tp, actual[0])
                palabras.append({
                    "t": "".join(texto[i] for i in actual),
                    "caja": [x0, H - yt, x1, H - yb],
                    "tam": round(float(tam), 2),
                    "negrita": es_negrita(nom, peso),
                    "fuente": nom,
                })
                actual.clear()

            for i in range(len(texto)):
                c = texto[i]
                if c.isspace() or c in "\ufffe\uffff":
                    cerrar()
                else:
                    actual.append(i)
            cerrar()
            imagenes = []
            for obj in pag.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE], max_depth=4):
                l, b, r, t = (obj.get_bounds() if hasattr(obj, "get_bounds") else obj.get_pos())
                imagenes.append([l, H - t, r, H - b])
            paginas.append({"ancho": W, "alto": H, "palabras": palabras, "imagenes": imagenes})
            pag.close()
    finally:
        pdf.close()
    return {"paginas": paginas}


# ----------------------------------------------------------------- emparejamiento
def emparejar_palabras(ref: list[dict], hip: list[dict]) -> list[tuple[int, int]]:
    """Pares (i_ref, i_hip) por texto normalizado.

    Primero ``difflib`` sobre las secuencias (respeta el orden de lectura); lo que
    queda sin pareja se une con el vecino más cercano de igual texto (tolera tablas
    leídas en otro orden).
    """
    a = [normalizar(p["t"]) for p in ref]
    b = [normalizar(p["t"]) for p in hip]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    pares = []
    usados_a, usados_b = set(), set()
    for bl in sm.get_matching_blocks():
        for k in range(bl.size):
            pares.append((bl.a + k, bl.b + k))
            usados_a.add(bl.a + k)
            usados_b.add(bl.b + k)
    libres_b: dict[str, list[int]] = {}
    for j, t in enumerate(b):
        if j not in usados_b and t:
            libres_b.setdefault(t, []).append(j)
    for i, t in enumerate(a):
        if i in usados_a or not t or not libres_b.get(t):
            continue
        cx, cy = _centro(ref[i]["caja"])
        mejor = min(libres_b[t], key=lambda j: (_centro(hip[j]["caja"])[0] - cx) ** 2
                    + (_centro(hip[j]["caja"])[1] - cy) ** 2)
        libres_b[t].remove(mejor)
        pares.append((i, mejor))
    return sorted(pares)


def _centro(c) -> tuple[float, float]:
    return (c[0] + c[2]) / 2, (c[1] + c[3]) / 2


def percentil(valores: list[float], q: float) -> float | None:
    if not valores:
        return None
    v = sorted(valores)
    k = (len(v) - 1) * q
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def error_posicion(ref: list[dict], hip: list[dict], pares, dims_ref: list, dims_hip: list) -> list[float]:
    """Distancia (pt, en la escala de la página de referencia) entre esquinas sup-izq.

    Cada palabra lleva su página en ``p`` (0 si falta). Una pareja en páginas distintas
    cuenta como el alto de la página de referencia (error máximo razonable).
    """
    out = []
    for i, j in pares:
        r, h = ref[i]["caja"], hip[j]["caja"]
        pr, ph = ref[i].get("p", 0), hip[j].get("p", 0)
        dr = dims_ref[pr]
        if pr != ph or ph >= len(dims_hip):
            out.append(float(dr[1]))
            continue
        dh = dims_hip[ph]
        sx, sy = dr[0] / dh[0], dr[1] / dh[1]
        out.append(((r[0] - h[0] * sx) ** 2 + (r[1] - h[1] * sy) ** 2) ** 0.5)
    return out


def f1_binario(ref: list[bool], hip: list[bool]) -> float | None:
    tp = sum(1 for r, h in zip(ref, hip) if r and h)
    fp = sum(1 for r, h in zip(ref, hip) if not r and h)
    fn = sum(1 for r, h in zip(ref, hip) if r and not h)
    if tp + fp + fn == 0:
        return None
    return 2 * tp / (2 * tp + fp + fn)


def iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def emparejar_imagenes(ref: list, hip: list, dim_ref, dim_hip) -> list[float]:
    """IoU por imagen de referencia (0 si no hay pareja), asignación voraz por IoU."""
    sx, sy = dim_ref[0] / dim_hip[0], dim_ref[1] / dim_hip[1]
    h = [[c[0] * sx, c[1] * sy, c[2] * sx, c[3] * sy] for c in hip]
    cand = sorted(((iou(r, q), i, j) for i, r in enumerate(ref) for j, q in enumerate(h)), reverse=True)
    ious = [0.0] * len(ref)
    ui, uj = set(), set()
    for v, i, j in cand:
        if v <= 0 or i in ui or j in uj:
            continue
        ious[i] = v
        ui.add(i)
        uj.add(j)
    return ious


# ------------------------------------------------------------------ números es-CO
_NUM_ES = re.compile(r"^\(?-?\s*\$?\s*-?\d{1,3}(?:\.\d{3})+(?:,\d+)?\s*%?\)?$|^\(?-?\s*\$?\s*-?\d+(?:,\d+)?\s*%?\)?$")


def parece_numero(texto: str) -> bool:
    t = str(texto).strip()
    return bool(t) and bool(_NUM_ES.match(t)) and any(c.isdigit() for c in t)


def a_numero(texto: str) -> float | None:
    """'$ 1.234.567' -> 1234567.0 ; '12,5%' -> 12.5 ; None si no es número."""
    if not parece_numero(texto):
        return None
    t = str(texto).strip()
    neg = t.startswith("(") or "-" in t
    t = re.sub(r"[^\d.,]", "", t)
    if "," in t:
        t = t.replace(".", "").replace(",", ".")
    elif t.count(".") >= 1 and re.fullmatch(r"\d{1,3}(\.\d{3})+", t):
        t = t.replace(".", "")
    v = float(t)
    return -v if neg else v


_FECHA_DMY = re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})$")
_FECHA_ISO = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_NUM_EN = re.compile(r"^\(?-?\s*[$€£]?\s*-?\d{1,3}(?:,\d{3})+(?:\.\d+)?\s*%?\)?$|^\(?-?\s*[$€£]?\s*-?\d+\.\d+\s*%?\)?$")


def _clave_fecha(valor) -> str | None:
    """'@AAAA-MM-DD' para una fecha (objeto o texto dd/mm/aaaa, aaaa-mm-dd); None si no lo es."""
    import datetime as dt
    if isinstance(valor, dt.datetime):
        valor = valor.date()
    if isinstance(valor, dt.date):
        return f"@{valor.isoformat()}"
    t = str(valor).strip()
    try:
        m = _FECHA_ISO.match(t)
        if m:
            return "@" + dt.date(int(m[1]), int(m[2]), int(m[3])).isoformat()
        m = _FECHA_DMY.match(t)
        if m:
            return "@" + dt.date(int(m[3]), int(m[2]), int(m[1])).isoformat()
    except ValueError:
        return None
    return None


def valor_numerico(texto: str) -> float | None:
    """Valor canónico de un texto numérico: moneda, paréntesis, miles es (1.234,5) o en (1,234.5);
    un porcentaje se devuelve como FRACCIÓN ('30%' -> 0.3), igual que lo guarda Excel."""
    t = str(texto).strip()
    if _NUM_EN.match(t) and any(c.isdigit() for c in t) and (
            "," in t and "." in t and t.rfind(".") > t.rfind(",") or t.count(",") > 1
            or re.search(r"\d\.(?!\d{3}(?!\d))\d+", t) and "," not in t):
        neg = t.startswith("(") or "-" in t
        v = float(re.sub(r"[^\d.]", "", t.replace(",", "")) or "nan")
        v = -v if neg else v
    else:
        v = a_numero(t)
        if v is None:
            return None
    return round(v / 100, 12) if t.rstrip(")").rstrip().endswith("%") else v


def clave_celda(valor) -> str:
    """Clave comparable de una celda: número canónico (porcentaje como fracción), fecha o texto normalizado."""
    if isinstance(valor, bool):
        return normalizar(str(valor))
    if isinstance(valor, (int, float)):
        return f"#{float(valor):g}"
    if valor is None:
        return ""
    f = _clave_fecha(valor)
    if f:
        return f
    t = str(valor)
    n = valor_numerico(t)
    if n is not None:
        return f"#{n:g}"
    return " ".join(normalizar(w) for w in t.split() if normalizar(w))


def f1_conjuntos(ref: list, hip: list) -> float | None:
    """F1 de multiconjuntos (celdas no vacías)."""
    from collections import Counter
    a, b = Counter(ref), Counter(hip)
    if not a and not b:
        return None
    tp = sum((a & b).values())
    p = tp / sum(b.values()) if b else 0.0
    r = tp / sum(a.values()) if a else 0.0
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def tabla_a_html(filas: list[list[dict]]) -> str:
    """filas = [[{texto,rowspan,colspan}, ...]] -> HTML para TEDS."""
    import html as _h
    out = ["<table>"]
    for fila in filas:
        out.append("<tr>")
        for c in fila:
            at = ""
            if c.get("rowspan", 1) > 1:
                at += f' rowspan="{c["rowspan"]}"'
            if c.get("colspan", 1) > 1:
                at += f' colspan="{c["colspan"]}"'
            out.append(f"<td{at}>{_h.escape(' '.join(str(c.get('texto', '')).split()))}</td>")
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)


def huella(ruta: Path) -> str:
    h = hashlib.sha1()
    h.update(Path(ruta).read_bytes())
    return h.hexdigest()[:12]

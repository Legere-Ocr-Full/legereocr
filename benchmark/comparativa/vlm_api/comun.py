"""Piezas comunes del arnés VLM-por-API vs Legere+LLM: rutas, pilas, prompts, precios, métricas, bootstrap.

Biblioteca estándar salvo ``rapidfuzz`` (solo en las métricas). Sin rutas fijas: todo viene de variables de
entorno (``VLM_TRABAJO`` es la carpeta de trabajo, fuera del repo; ``VLM_ENV`` el archivo con las claves).
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import statistics
import sys
import unicodedata
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ / "benchmark" / "comparativa"))
from costo_pagina import (INSTR_A, LADO_LARGO_PULG, MAX_PIX_DEFECTO, PRECIOS,  # noqa: E402,F401
                          tokens_imagen)

TOPE_USD = 15.0
DPI_VLM = 150
LADO_LARGO_VLM = round(LADO_LARGO_PULG * DPI_VLM)        # 1753 px: el lado largo de un A4 a 150 DPI

# --------------------------------------------------------------------------------------------------
# Pilas. ``modalidad``: "texto" = salida de Legere en el prompt; "imagen" = la página.
# ``extra`` = parámetros propios del proveedor para apagar el modo thinking (verificar en la prueba de humo).
# --------------------------------------------------------------------------------------------------
PILAS = {
    "a_legere": {"modelo": None, "modalidad": "texto", "tareas": ("T1",)},
    "b_legere_qwen37": {"modelo": "qwen3.7-plus", "proveedor": "dashscope", "modalidad": "texto",
                        "extra": {"enable_thinking": False}},
    "c_legere_mimo": {"modelo": "mimo-v2.6-pro", "proveedor": "mimo", "modalidad": "texto",
                      "extra": {"thinking": {"type": "disabled"}}},
    "d_vl_plus": {"modelo": "qwen3-vl-plus", "proveedor": "dashscope", "modalidad": "imagen",
                  "extra": {"enable_thinking": False}},
    "e_qwen37_img": {"modelo": "qwen3.7-plus", "proveedor": "dashscope", "modalidad": "imagen",
                     "extra": {"enable_thinking": False}},
}
PILAS_API = [k for k, v in PILAS.items() if v["modelo"]]
PROVEEDORES = {"dashscope": ("DASHSCOPE_API_KEY", "DASHSCOPE_BASE_URL"), "mimo": ("MIMO_API_KEY", "MIMO_BASE_URL")}
MAX_TOKENS = {"T1": 4096, "T2": 1800}

# --------------------------------------------------------------------------------------------------
# Prompts: UNA instrucción por tarea; solo cambia la frase de modalidad.
# --------------------------------------------------------------------------------------------------
MODALIDAD = {
    "imagen": "The page is given as an image.",
    "texto": ("The page is given as machine OCR text (it may contain misreads; fix a misread only when the context "
              "makes the correct text certain)."),
}
INSTRUCCION = {
    "T1": ("{mod} Transcribe all the text of the page in natural reading order. Return only the text, plain, with no "
           "commentary and no Markdown markup. Do not translate, summarize or add anything that is not on the page."),
    "T2cord": ("{mod} It is a shop receipt. Extract its data as JSON with exactly this structure, omitting any key "
               "that does not appear on the receipt: "
               '{{"menu":[{{"nm":item name,"cnt":quantity,"price":line price,"unitprice":unit price,'
               '"discountprice":discount,"sub":[{{"nm":..,"cnt":..,"price":..}}]}}],'
               '"sub_total":{{"subtotal_price":..,"tax_price":..,"service_price":..,"discount_price":..,"etc":..}},'
               '"total":{{"total_price":..,"cashprice":..,"changeprice":..,"creditcardprice":..,"emoneyprice":..,'
               '"menuqty_cnt":..}}}}. Copy every value exactly as printed (as strings); do not compute, infer or '
               "invent values. Return only the JSON."),
    "T2xfund": ("{mod} It is a filled-in form. List every field label printed on the form together with the value "
                "written for it, as JSON: "
                '{{"pares":[{{"key":label text,"value":filled-in text}}]}}. Copy the text exactly as it appears; '
                "include only labels that have a value; do not infer or invent values. Return only the JSON."),
}
PREFIJO_OCR = "\n\nOCR text of the page:\n<ocr>\n"
SUFIJO_OCR = "\n</ocr>"


def prompt(tarea: str, banco: str, modalidad: str, ocr_texto: str | None = None) -> str:
    clave = "T1" if tarea == "T1" else ("T2cord" if banco == "cord" else "T2xfund")
    p = INSTRUCCION[clave].format(mod=MODALIDAD[modalidad])
    if modalidad == "texto":
        p += PREFIJO_OCR + (ocr_texto or "") + SUFIJO_OCR
    return p


def ocr_entrada(tarea: str, ocr: dict) -> str:
    """Texto de Legere que entra al LLM: Markdown en T1 (orden de lectura de columnas), layout-texto en T2."""
    return ocr["md"] if tarea == "T1" else ocr["lay"]


# --------------------------------------------------------------------------------------------------
def trabajo() -> Path:
    v = os.environ.get("VLM_TRABAJO")
    if not v:
        sys.exit("falta la variable de entorno VLM_TRABAJO (carpeta de trabajo fuera del repo)")
    return Path(v)


def cargar_manifiesto(t: Path) -> list[dict]:
    return json.loads((t / "manifiesto.json").read_text(encoding="utf8"))


def leer_json(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf8"))


def usd_de_usage(modelo: str, usage: dict) -> float:
    p = PRECIOS[modelo]
    return ((usage.get("prompt_tokens") or 0) * p["in"] + (usage.get("completion_tokens") or 0) * p["out"]) / 1e6


# --------------------------------------------------------------------------------------------------
# Normalización y métricas
# --------------------------------------------------------------------------------------------------
# comillas y rayas tipográficas -> ASCII, igual para todas las pilas (un VLM escribe “así” donde la verdad trae "así")
_TIPOGRAFIA = str.maketrans({"“": '"', "”": '"', "„": '"', "″": '"', "‘": "'", "’": "'",
                             "‚": "'", "′": "'", "–": "-", "—": "-", "−": "-"})


def norm_plano(s: str) -> str:
    """Sin espacios ni saltos, NFC y tipografía ASCII (el ajuste de línea no es parte de la lectura que se mide)."""
    return "".join(unicodedata.normalize("NFC", s).translate(_TIPOGRAFIA).split())


def cer(gt: str, hip: str) -> float:
    from rapidfuzz.distance import Levenshtein
    g, h = norm_plano(gt), norm_plano(hip)
    return Levenshtein.distance(g, h) / max(1, len(g))


def palabras(s: str, minimo: int = 1) -> list[str]:
    s = unicodedata.normalize("NFKC", s).lower()
    return [w for w in re.findall(r"\w+", s) if len(w) >= minimo]


def f1_bolsa(gt: str, hip: str) -> dict:
    """P/R/F1 de palabras como multiconjunto (independiente del orden)."""
    from collections import Counter
    g, h = Counter(palabras(gt)), Counter(palabras(hip))
    c = sum((g & h).values())
    p = c / max(1, sum(h.values()))
    r = c / max(1, sum(g.values()))
    return {"p": p, "r": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def tasa_invento_palabras(salida: str, permitido: set[str]) -> tuple[int, int]:
    """(palabras inventadas, palabras evaluadas): palabras de >= 3 caracteres que no están en la verdad ni en el OCR."""
    ws = palabras(salida, 3)
    return sum(1 for w in ws if w not in permitido), len(ws)


def norm_clave(s) -> str:
    s = unicodedata.normalize("NFKC", str(s)).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


def norm_valor_cord(v) -> str:
    return "".join(unicodedata.normalize("NFKC", str(v)).lower().split())


def alfanum(v) -> str:
    return re.sub(r"[\W_]", "", norm_valor_cord(v))


def aplanar(d, ruta: str = "") -> list[tuple[str, str]]:
    """Hojas (ruta sin índices, valor) de un JSON anidado, como el F1 de campos de Donut/CORD."""
    if isinstance(d, dict):
        return [x for k, v in d.items() for x in aplanar(v, f"{ruta}/{k}")]
    if isinstance(d, list):
        return [x for v in d for x in aplanar(v, ruta)]
    if d is None or str(d).strip() == "":
        return []
    return [(ruta, str(d))]


def prf(coinciden: int, n_pred: int, n_gt: int) -> dict:
    p = coinciden / n_pred if n_pred else (1.0 if not n_gt else 0.0)
    r = coinciden / n_gt if n_gt else (1.0 if not n_pred else 0.0)
    return {"p": p, "r": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def f1_cord(gt_hojas: list[tuple[str, str]], pred_json) -> dict:
    """F1 micro por página de pares (campo, valor): estricto (espacios/caja) y laxo (solo alfanuméricos)."""
    from collections import Counter
    out = {}
    pred = aplanar(pred_json) if pred_json is not None else []
    for nombre, f in (("estricto", norm_valor_cord), ("laxo", alfanum)):
        g = Counter((k, f(v)) for k, v in gt_hojas)
        h = Counter((k, f(v)) for k, v in pred)
        out[nombre] = prf(sum((g & h).values()), sum(h.values()), sum(g.values()))
    return out


def f1_pares(gt: list[tuple[str, str]], pred: list[tuple[str, str]], umbral: float) -> dict:
    """Empareja pares (clave, valor) uno a uno de forma voraz; coincide si ambos textos normalizados tienen
    similitud >= umbral (1.0 = exacto tras normalizar)."""
    from rapidfuzz import fuzz
    g = [(norm_clave(k), norm_clave(v)) for k, v in gt]
    h = [(norm_clave(k), norm_clave(v)) for k, v in pred]
    cand = []
    for i, (gk, gv) in enumerate(g):
        for j, (hk, hv) in enumerate(h):
            s = min(fuzz.ratio(gk, hk), fuzz.ratio(gv, hv)) / 100
            if s >= umbral - 1e-9:
                cand.append((s, i, j))
    cand.sort(reverse=True)
    ui, uj, n = set(), set(), 0
    for _, i, j in cand:
        if i not in ui and j not in uj:
            ui.add(i)
            uj.add(j)
            n += 1
    return prf(n, len(h), len(g))


def extraer_json(texto: str):
    """Primer objeto/arreglo JSON del texto (tolera cercas ```json y comentario alrededor); None si no hay."""
    t = texto.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    for i, c in enumerate(t):
        if c in "{[":
            try:
                return json.JSONDecoder().raw_decode(t[i:])[0]
            except ValueError:
                continue
    return None


def pares_de_salida(js) -> list[tuple[str, str]]:
    if isinstance(js, dict):
        js = js.get("pares", js.get("pairs", []))
    out = []
    if isinstance(js, list):
        for x in js:
            if isinstance(x, dict) and "key" in x and "value" in x:
                out.append((str(x["key"]), str(x["value"])))
    return out


# --------------------------------------------------------------------------------------------------
# Estadística
# --------------------------------------------------------------------------------------------------
def percentil(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def ic95_pareado(a: list[float], b: list[float], reps: int = 10000, semilla: int = 7) -> dict:
    """Bootstrap pareado de la diferencia media a - b. ``signif`` = el IC95 no contiene 0."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    if n == 0:
        return {"n": 0}
    rng = random.Random(semilla)
    medias = sorted(statistics.fmean(rng.choices(d, k=n)) for _ in range(reps))
    lo, hi = medias[int(0.025 * reps)], medias[int(0.975 * reps) - 1]
    return {"n": n, "dif": statistics.fmean(d), "lo": lo, "hi": hi, "signif": lo > 0 or hi < 0}

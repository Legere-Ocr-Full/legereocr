"""Costo por página de la pila completa: Legere (CPU) + LLM de texto, frente a VLM por imagen y a GPU citado.

Tres pasos, todos locales (NO se llama a ninguna API ni se envía ningún documento):

1. ``generar``  (python del repo, bajo ``benchmark/con_tope.py``): corre Legere sobre páginas de bancos públicos
   (OmniDocBench partición ``prueba`` en inglés y XFUND val es+de) y guarda el Markdown y el layout-texto de cada
   página en la carpeta de trabajo, más el tamaño en píxeles de cada imagen.
2. ``contar``   (cualquier python con ``tokenizers``, con ``-I``): cuenta los tokens de esos textos con los
   tokenizadores públicos descargados (Qwen, MiMo). Solo guarda conteos.
3. ``costo``    (biblioteca estándar): aplica precios públicos y produce las tablas y la sensibilidad.

Variables de entorno (sin valor por defecto con ruta interna):
    LEGERE_OMNI_BASE      carpeta de OmniDocBench (con ``images/``), solo para ``generar``
    LEGERE_DESCARGAS     carpeta con ``xfund/<idioma>.val.zip``, solo para ``generar``
    COSTO_TRABAJO         carpeta de trabajo (textos intermedios; fuera del repo)
    COSTO_TOKENIZADORES   carpeta con ``qwen36/``, ``qwen3/`` y ``mimo/`` (``tokenizer.json``), solo para ``contar``

Los precios y tiempos están en las constantes de abajo con su fuente y fecha; para otro precio, editar la tabla.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "benchmark" / "comparativa" / "resultados" / "costo_pagina_oct22.json"

# --------------------------------------------------------------------------------------------------
# Constantes con fuente (consultadas el 22-oct-2026)
# --------------------------------------------------------------------------------------------------
# Tiempo de Legere: docs/COMPARATIVA-PADDLEOCR.md, última re-medición con la máquina "quieta" (21-oct, tarde):
# mediana de 5 rondas sobre 20 páginas, 8 núcleos físicos, `equilibrado` ORT; con carga ajena 0 -> 0.96.
S_PAG_LEGERE = {"equilibrado ORT (mediana)": 1.06, "equilibrado ORT (carga ajena 0)": 0.96,
                "equilibrado + rapido (mediana)": 1.03, "con tablas (+0.9 s, techo)": 1.06 + 0.9}
S_PAG_BASE = "equilibrado ORT (mediana)"

# VM de CPU equivalente: AWS EC2 c7a.2xlarge (8 vCPU = 8 núcleos físicos AMD EPYC 9R14, 16 GiB), on-demand Linux.
# Fuente: instances.vantage.sh/aws/ec2/c7a.2xlarge, consultada 22-oct-2026 (página "Updated 10/23/2026").
USD_HORA_CPU = 0.41056
# GPU: AWS p4d.24xlarge (8 x A100 40 GB) 21.958 USD/h -> por GPU. Fuente: instances.vantage.sh/aws/ec2/p4d.24xlarge.
USD_HORA_A100 = 21.958 / 8

# Precios por millón de tokens (USD), tarifa internacional.
PRECIOS = {
    # Alibaba Cloud Model Studio, Singapur, página model-pricing, actualizada 22-oct-2026 (≤ 256K de entrada).
    "qwen3.7-plus": {"in": 0.40, "out": 1.60},
    # Misma página: qwen3-vl-plus (≤ 32K de entrada), el VLM de pago con precio oficial listado.
    "qwen3-vl-plus": {"in": 0.20, "out": 1.60},
    # Xiaomi MiMo, mimo.mi.com/docs/en-US/price/pay-as-you-go (tarifa overseas), confirmado 22-oct-2026.
    "mimo-v2.6-pro": {"in": 0.435, "out": 0.87},
}

# Tokens de imagen de Qwen3-VL en la API (Model Studio, "Image limits"): 1 token por 32x32 px (parche 16, fusión 2x2,
# preprocessor_config de Qwen3-VL/3.6), +2 marcadores; tope por defecto max_pixels = 2 621 440 (2 560 tokens);
# con vl_high_resolution_images el tope es 16 384 tokens; mínimo 4 tokens.
FACTOR = 32
MAX_PIX_DEFECTO = 2_621_440
MAX_PIX_ALTA = 16_777_216
MIN_PIX = 4 * FACTOR * FACTOR
MARCADORES = 2
LADO_LARGO_PULG = 11.69      # normalización: el lado largo de la página mide lo de un A4

# Escenarios (supuestos propios, declarados en el informe)
INSTR_A = 100                # tokens de la instrucción, escenario A
INSTR_B = 200                # tokens de la instrucción con la lista de campos, escenario B
SALIDA_B = 300               # tokens de salida de la extracción de campos (JSON de ~20 campos)

# Cifras PUBLICADAS de GPU (no medidas aquí)
GPU_CITADO = [
    ("olmOCR en L40S (0.79 USD/h)", 176 / 1e6, "olmOCR, arXiv 2502.18443, tabla 6 (incluye 12 % de reintentos)"),
    ("olmOCR en H100 (2.69 USD/h)", 178 / 1e6, "olmOCR, arXiv 2502.18443, tabla 6"),
    ("PaddleOCR-VL en A100 (FastDeploy, 1.6184 pág/s)", USD_HORA_A100 / (1.6184 * 3600),
     "PaddleOCR-VL, arXiv 2510.14528, tabla 13 (OmniDocBench, 1 A100); USD/h de p4d por GPU"),
    ("PaddleOCR-VL en A100 (vLLM, 1.3453 pág/s)", USD_HORA_A100 / (1.3453 * 3600), "misma tabla 13"),
    ("MinerU2.5 en A100 (vLLM, 1.0574 pág/s)", USD_HORA_A100 / (1.0574 * 3600), "misma tabla 13"),
    ("Mistral OCR (API, 2025)", 1000 / 1e6, "olmOCR, tabla 6 (1 000 USD por millón de páginas)"),
    ("Gemini Flash 2 (API, 2025)", 499 / 1e6, "olmOCR, tabla 6"),
    ("GPT-4o (API, 2025)", 12480 / 1e6, "olmOCR, tabla 6"),
]

TOKENIZADORES = {"qwen36": "Qwen3.6 (vocab de la familia 3.5/3.6/3.7)", "qwen3": "Qwen3", "mimo": "MiMo-V2.6"}


# --------------------------------------------------------------------------------------------------
def _env(nombre: str) -> Path:
    v = os.environ.get(nombre)
    if not v:
        sys.exit(f"falta la variable de entorno {nombre} (ver la cabecera del script)")
    return Path(v)


def _impar(n: str) -> bool:        # misma partición ajuste/prueba que benchmark/markdown/analizar.py
    return bool(hashlib.sha1(n.encode("utf8")).digest()[-1] & 1)


def paginas_banco(trabajo: Path) -> list[tuple[str, str, Path]]:
    base = _env("LEGERE_OMNI_BASE")
    omni = sorted(p for p in (base / "images").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    out = [("omnidocbench-prueba", f"o{i:03d}", p) for i, p in enumerate(q for q in omni if _impar(q.name))]
    xf = _env("LEGERE_DESCARGAS") / "xfund"
    for idioma in ("es", "de"):
        dest = trabajo / "xfund_img" / idioma
        if not dest.exists():
            dest.mkdir(parents=True)
            with zipfile.ZipFile(xf / f"{idioma}.val.zip") as z:
                for n in z.namelist():
                    if n.lower().endswith((".jpg", ".png")) and ".." not in n and not n.startswith("/"):
                        (dest / Path(n).name).write_bytes(z.read(n))
        for p in sorted(dest.iterdir()):
            out.append((f"xfund-{idioma}", p.stem, p))
    return out


def generar(args) -> None:
    import numpy as np
    import cv2
    from legereocr import Legere
    from legereocr.salidas.layout_texto import layout_texto
    from legereocr.salidas.markdown import markdown

    trabajo = _env("COSTO_TRABAJO")
    (trabajo / "textos").mkdir(parents=True, exist_ok=True)
    paginas = paginas_banco(trabajo)
    if args.limite:
        paginas = paginas[: args.limite]
    meta = []
    with Legere() as ocr:
        for banco, ident, ruta in paginas:
            img = cv2.imdecode(np.fromfile(str(ruta), dtype=np.uint8), cv2.IMREAD_COLOR)
            alto, ancho = img.shape[:2]
            doc = ocr.analizar(ruta, regiones=True)
            md = markdown(doc)
            lay = layout_texto(doc)
            carpeta = trabajo / "textos" / banco
            carpeta.mkdir(parents=True, exist_ok=True)
            (carpeta / f"{ident}.md").write_text(md, encoding="utf8")
            (carpeta / f"{ident}.lay.txt").write_text(lay, encoding="utf8")
            meta.append({"banco": banco, "id": ident, "w": ancho, "h": alto})
            print(banco, ident, alto, ancho, len(md), len(lay), flush=True)
    (trabajo / "paginas.json").write_text(json.dumps(meta), encoding="utf8")


def contar(args) -> None:
    from tokenizers import Tokenizer

    trabajo = _env("COSTO_TRABAJO")
    tk_dir = _env("COSTO_TOKENIZADORES")
    toks = {k: Tokenizer.from_file(str(tk_dir / k / "tokenizer.json")) for k in TOKENIZADORES}
    meta = json.loads((trabajo / "paginas.json").read_text(encoding="utf8"))
    for m in meta:
        for formato, ext in (("md", ".md"), ("lay", ".lay.txt")):
            texto = (trabajo / "textos" / m["banco"] / (m["id"] + ext)).read_text(encoding="utf8")
            m[formato + "_chars"] = len(texto)
            for k, tk in toks.items():
                m[f"{formato}_{k}"] = len(tk.encode(texto, add_special_tokens=False).ids)
    (trabajo / "tokens.json").write_text(json.dumps(meta), encoding="utf8")
    print("paginas", len(meta))


# --------------------------------------------------------------------------------------------------
def tokens_imagen(w: float, h: float, max_pix: int = MAX_PIX_DEFECTO) -> int:
    """smart_resize de Qwen-VL con factor 32 y tokens = píxeles / 1024 (+2 marcadores)."""
    hb = max(FACTOR, round(h / FACTOR) * FACTOR)
    wb = max(FACTOR, round(w / FACTOR) * FACTOR)
    if hb * wb > max_pix:
        beta = math.sqrt(h * w / max_pix)
        hb = max(FACTOR, math.floor(h / beta / FACTOR) * FACTOR)
        wb = max(FACTOR, math.floor(w / beta / FACTOR) * FACTOR)
    elif hb * wb < MIN_PIX:
        beta = math.sqrt(MIN_PIX / (h * w))
        hb = math.ceil(h * beta / FACTOR) * FACTOR
        wb = math.ceil(w * beta / FACTOR) * FACTOR
    return hb * wb // (FACTOR * FACTOR) + MARCADORES


def tokens_imagen_dpi(w: int, h: int, dpi: int, max_pix: int) -> int:
    """Página con el lado largo de un A4 renderizada a ``dpi``, conservando la proporción de la imagen del banco."""
    largo = LADO_LARGO_PULG * dpi
    esc = largo / max(w, h)
    return tokens_imagen(w * esc, h * esc, max_pix)


def usd(tin: float, tout: float, p: dict, f: float = 1.0) -> float:
    return f * (tin * p["in"] + tout * p["out"]) / 1e6


def med(xs):
    return statistics.mean(xs)


def costo(args) -> None:
    trabajo = _env("COSTO_TRABAJO")
    meta = json.loads((trabajo / "tokens.json").read_text(encoding="utf8"))
    bancos = sorted({m["banco"] for m in meta})
    grupos = {"todas": meta, "omnidocbench-prueba": [m for m in meta if m["banco"] == "omnidocbench-prueba"],
              "xfund (es+de)": [m for m in meta if m["banco"].startswith("xfund")]}

    res: dict = {"n_paginas": len(meta), "bancos": {b: sum(1 for m in meta if m["banco"] == b) for b in bancos},
                 "supuestos": {"INSTR_A": INSTR_A, "INSTR_B": INSTR_B, "SALIDA_B": SALIDA_B,
                               "S_PAG_LEGERE": S_PAG_LEGERE, "USD_HORA_CPU": USD_HORA_CPU,
                               "USD_HORA_A100": USD_HORA_A100, "PRECIOS": PRECIOS}}

    # 1) tokens de texto por página
    tx = {}
    for g, ms in grupos.items():
        tx[g] = {}
        for k in TOKENIZADORES:
            for f in ("md", "lay"):
                v = [m[f"{f}_{k}"] for m in ms]
                tx[g][f"{f}_{k}"] = {"media": med(v), "mediana": statistics.median(v), "p90": sorted(v)[int(.9 * len(v))],
                                     "maximo": max(v)}
    res["tokens_texto"] = tx

    # 2) tokens de imagen por página
    im = {}
    for g, ms in grupos.items():
        im[g] = {}
        for dpi in (150, 200):
            for etiqueta, mp in (("tope2560", MAX_PIX_DEFECTO), ("alta16384", MAX_PIX_ALTA)):
                im[g][f"{dpi}_{etiqueta}"] = med([tokens_imagen_dpi(m["w"], m["h"], dpi, mp) for m in ms])
        im[g]["nativo_tope2560"] = med([tokens_imagen(m["w"], m["h"], MAX_PIX_DEFECTO) for m in ms])
    # A4 fijo (referencia)
    im["A4_fijo"] = {f"{dpi}_{e}": tokens_imagen(8.27 * dpi, 11.69 * dpi, mp)
                     for dpi in (150, 200) for e, mp in (("tope2560", MAX_PIX_DEFECTO), ("alta16384", MAX_PIX_ALTA))}
    res["tokens_imagen"] = im

    # 3) costo por página, por grupo y escenario
    cpu = {k: USD_HORA_CPU / 3600 * v for k, v in S_PAG_LEGERE.items()}
    res["cpu_usd_pag"] = cpu
    res["gpu_citado_usd_pag"] = [{"pila": n, "usd_pag": v, "fuente": s} for n, v, s in GPU_CITADO]

    def filas(g: str, k_tok: str, fmt: str, factor_precio: float = 1.0, factor_cpu: float = 1.0,
              dpi: int = 150, alta: bool = False, salida_b: int = SALIDA_B):
        T = tx[g][f"{fmt}_{k_tok}"]["media"]          # tokens del texto de Legere = también longitud de la transcripción
        cpu_p = cpu[S_PAG_BASE] * factor_cpu
        ti = im[g][f"{dpi}_{'alta16384' if alta else 'tope2560'}"]
        r = {}
        for modelo_txt in ("qwen3.7-plus", "mimo-v2.6-pro"):
            p = PRECIOS[modelo_txt]
            r[f"A_legere_solo"] = cpu_p
            r[f"A_legere+{modelo_txt}"] = cpu_p + usd(T + INSTR_A, T, p, factor_precio)
            r[f"B_legere+{modelo_txt}"] = cpu_p + usd(T + INSTR_B, salida_b, p, factor_precio)
        for modelo_vlm in ("qwen3-vl-plus", "qwen3.7-plus (si leyera imagen)", "mimo-v2.6-pro (si leyera imagen)"):
            p = PRECIOS[modelo_vlm.split(" ")[0]]
            r[f"A_vlm_{modelo_vlm}"] = usd(ti + INSTR_A, T, p, factor_precio)
            r[f"B_vlm_{modelo_vlm}"] = usd(ti + INSTR_B, salida_b, p, factor_precio)
        return r

    base = {}
    for g in grupos:
        base[g] = filas(g, "qwen36", "md")
    res["costo_base_md_qwen36_150dpi"] = base
    # variantes (grupo "todas")
    var = {}
    for dpi in (150, 200):
        for alta in (False, True):
            var[f"{dpi}dpi_{'alta' if alta else 'tope2560'}"] = filas("todas", "qwen36", "md", dpi=dpi, alta=alta)
    var["layout-texto_150dpi"] = filas("todas", "qwen36", "lay")
    var["md_tokenizador_mimo_150dpi"] = filas("todas", "mimo", "md")
    res["variantes_todas"] = var

    # 4) sensibilidad: precios x0.5 y x2 (tokens), CPU x1/x3, salida B x1/x3
    sens = {}
    for fp in (0.5, 1.0, 2.0):
        for fc in (1.0, 3.0):
            sens[f"precio_x{fp}_cpu_x{fc}"] = filas("todas", "qwen36", "md", factor_precio=fp, factor_cpu=fc)
    for sb in (100, 300, 1000):
        sens[f"salidaB_{sb}"] = filas("todas", "qwen36", "md", salida_b=sb)
    res["sensibilidad_todas"] = sens

    # 5) hipótesis
    T = tx["todas"]["md_qwen36"]["media"]
    p = PRECIOS["qwen3.7-plus"]
    a_sal = T * p["out"] / 1e6
    a_ent_t = (T + INSTR_A) * p["in"] / 1e6
    ti = im["todas"]["150_tope2560"]
    pv = PRECIOS["qwen3-vl-plus"]
    res["hipotesis"] = {
        "H1_A_qwen3.7-plus_salida_usd": a_sal, "H1_A_entrada_texto_usd": a_ent_t,
        "H1_A_entrada_imagen_qwen3-vl-plus_usd": (ti + INSTR_A) * pv["in"] / 1e6,
        "H1_A_salida_qwen3-vl-plus_usd": T * pv["out"] / 1e6,
        "H3_cpu_sobre_total_A_legere+qwen": cpu[S_PAG_BASE] / base["todas"]["A_legere+qwen3.7-plus"],
        "H3_cpu_sobre_total_B_legere+qwen": cpu[S_PAG_BASE] / base["todas"]["B_legere+qwen3.7-plus"],
        "H2_razon_B_vlm_qwen-vl-plus_sobre_legere+qwen3.7-plus":
            base["todas"]["B_vlm_qwen3-vl-plus"] / base["todas"]["B_legere+qwen3.7-plus"],
        "H2_razon_B_vlm_qwen3.7-plus_sobre_legere+qwen3.7-plus":
            base["todas"]["B_vlm_qwen3.7-plus (si leyera imagen)"] / base["todas"]["B_legere+qwen3.7-plus"],
    }
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf8")
    print("escrito", SALIDA.relative_to(RAIZ))
    imprimir(res)


def imprimir(res: dict) -> None:
    t = res["tokens_texto"]["todas"]
    print("tokens de texto/pág (todas):", {k: round(v["media"]) for k, v in t.items()})
    print("tokens de imagen/pág:", {g: {k: round(v) for k, v in d.items()} for g, d in res["tokens_imagen"].items()})
    for k, v in res["costo_base_md_qwen36_150dpi"]["todas"].items():
        print(f"{k:55s} {v * 1e6:10.1f} USD/millón")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generar")
    g.add_argument("--limite", type=int, default=0)
    g.set_defaults(f=generar)
    sub.add_parser("contar").set_defaults(f=contar)
    sub.add_parser("costo").set_defaults(f=costo)
    sub.add_parser("md").set_defaults(f=md)
    a = ap.parse_args()
    a.f(a)



def tablas_md(res: dict) -> str:
    """Tablas del informe en Markdown (USD por MILLÓN de páginas), para pegar en RESULTADOS-costo-pagina-oct22.md."""
    M = lambda v: f"{v * 1e6:,.0f}"          # noqa: E731
    out = []
    t = res["tokens_texto"]
    out += ["| grupo (n) | tokenizador | Markdown media / mediana / p90 | layout-texto media |", "|---|---|---|---|"]
    n = {"todas": res["n_paginas"], "omnidocbench-prueba": res["bancos"]["omnidocbench-prueba"],
         "xfund (es+de)": res["bancos"].get("xfund-es", 0) + res["bancos"].get("xfund-de", 0)}
    for g in t:
        for k, nom in TOKENIZADORES.items():
            a, b = t[g][f"md_{k}"], t[g][f"lay_{k}"]
            out.append(f"| {g} ({n[g]}) | {nom} | {a['media']:.0f} / {a['mediana']:.0f} / {a['p90']} | {b['media']:.0f} |")
    out += ["", "| grupo | 150 DPI | 200 DPI (tope 2 560) | 200 DPI (alta resolución, tope 16 384) | imagen nativa del banco (tope 2 560) |",
            "|---|---|---|---|---|"]
    for g, d in res["tokens_imagen"].items():
        if g == "A4_fijo":
            g = "A4 fijo (8.27x11.69 in)"
        out.append(f"| {g} | {d['150_tope2560']:.0f} | {d['200_tope2560']:.0f} | {d['200_alta16384']:.0f} | "
                   f"{d.get('nativo_tope2560', float('nan')):.0f} |")
    cols = ["A_legere_solo", "A_legere+qwen3.7-plus", "A_legere+mimo-v2.6-pro", "A_vlm_qwen3-vl-plus",
            "A_vlm_qwen3.7-plus (si leyera imagen)", "A_vlm_mimo-v2.6-pro (si leyera imagen)",
            "B_legere+qwen3.7-plus", "B_legere+mimo-v2.6-pro", "B_vlm_qwen3-vl-plus",
            "B_vlm_qwen3.7-plus (si leyera imagen)", "B_vlm_mimo-v2.6-pro (si leyera imagen)"]
    def tabla(titulo_filas: dict[str, dict]):
        o = ["| " + " | ".join(["caso"] + [c.replace("_", " ") for c in cols]) + " |", "|" + "---|" * (len(cols) + 1)]
        for nom, f in titulo_filas.items():
            o.append("| " + " | ".join([nom] + [M(f[c]) for c in cols]) + " |")
        return o
    out += [""] + tabla({"base (150 DPI)": res["costo_base_md_qwen36_150dpi"]["todas"],
                         "OmniDocBench": res["costo_base_md_qwen36_150dpi"]["omnidocbench-prueba"],
                         "XFUND": res["costo_base_md_qwen36_150dpi"]["xfund (es+de)"]})
    out += [""] + tabla({k: v for k, v in res["variantes_todas"].items()})
    out += [""] + tabla({k: v for k, v in res["sensibilidad_todas"].items()})
    out += ["", "| pila | USD por millón de páginas | fuente |", "|---|---|---|"]
    out += [f"| {g['pila']} | {M(g['usd_pag'])} | {g['fuente']} |" for g in res["gpu_citado_usd_pag"]]
    out += ["", "| CPU de Legere | USD por millón de páginas |", "|---|---|"]
    out += [f"| {k} ({S_PAG_LEGERE[k]:.2f} s/pág) | {M(v)} |" for k, v in res["cpu_usd_pag"].items()]
    h = res["hipotesis"]
    out += ["", "```", *[f"{k}: {v:.6g}" for k, v in h.items()], "```"]
    return "\n".join(out)


def md(args) -> None:
    print(tablas_md(json.loads(SALIDA.read_text(encoding="utf8"))))


if __name__ == "__main__":
    main()

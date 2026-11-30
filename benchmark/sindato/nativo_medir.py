"""A.6: mide Legere (capa de texto nativa y OCR) y Paddle (OCR) sobre el banco de ``nativo_banco.py``.

    # 1) imágenes a 200 dpi (lo que ve Paddle, y el OCR de Legere de control)
    python -I -X utf8 benchmark/sindato/nativo_medir.py rasterizar --banco CARPETA
    # 2) Legere sobre los PDF (usa la capa nativa) y sobre las imágenes (OCR); salida JSONL en --salida
    python -I -X utf8 benchmark/sindato/nativo_medir.py legere --banco CARPETA --entrada pdf|png --salida X.jsonl
    # 3) Paddle sobre las imágenes (venv de Paddle; ver nativo_paddle.py)
    # 4) puntuación
    python -I -X utf8 benchmark/sindato/nativo_medir.py puntuar --banco CARPETA --motores nombre=archivo.jsonl ...

Métricas por página: CER con orden (distancia de edición / largo de la verdad, espacios normalizados), CER de bolsa
(palabras ordenadas: no mira el orden) y orden = LCS de palabras / palabras en común. Tiempos: ``con carga``.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
DPI = 200


def rasterizar(banco: Path) -> None:
    import pypdfium2 as pdfium
    (banco / "png").mkdir(exist_ok=True)
    for pdf in sorted(banco.glob("*.pdf")):
        doc = pdfium.PdfDocument(str(pdf))
        for i in range(len(doc)):
            doc[i].render(scale=DPI / 72).to_pil().convert("RGB").save(banco / "png" / f"{pdf.stem}_{i:02d}.png")
        doc.close()
        print(pdf.stem, "ok", flush=True)


def _texto_md(p) -> str:
    """Markdown de la página sin la sintaxis (títulos, escapes): lo que lee un LLM, para medir el desguionado."""
    from legereocr.salidas.markdown import markdown_pagina
    md = markdown_pagina(p)
    md = re.sub(r"^#+\s*", "", md, flags=re.M)
    return md.replace("\\", "")


def correr_legere(banco: Path, entrada: str, salida: Path, casos: list[str], formato: str = "texto") -> None:
    sys.path.insert(0, str(RAIZ))
    import legereocr
    from legereocr import Legere
    from legereocr.api import _texto_pagina
    if formato == "md":
        _texto_pagina = _texto_md  # noqa: F811
    print("legereocr en", Path(legereocr.__file__).parent.parent.name, flush=True)
    verdad = json.loads((banco / "verdad.json").read_text(encoding="utf8"))
    with Legere() as lg, salida.open("w", encoding="utf8") as fh:
        for caso in verdad:
            if casos and caso not in casos:
                continue
            if entrada == "pdf":
                t0 = time.perf_counter()
                paginas = list(lg.iterar(banco / f"{caso}.pdf"))
                dt = (time.perf_counter() - t0) / max(1, len(paginas))
                for i, p in enumerate(paginas):
                    fh.write(json.dumps({"caso": caso, "pagina": i, "texto": _texto_pagina(p), "origen": p.origen_texto,
                                         "seg": round(dt, 4)}, ensure_ascii=False) + "\n")
            else:
                for i in range(len(verdad[caso]["paginas"])):
                    t0 = time.perf_counter()
                    p = list(lg.iterar(banco / "png" / f"{caso}_{i:02d}.png"))[0]
                    fh.write(json.dumps({"caso": caso, "pagina": i, "texto": _texto_pagina(p), "origen": p.origen_texto,
                                         "seg": round(time.perf_counter() - t0, 3)}, ensure_ascii=False) + "\n")
            fh.flush()
            print(caso, "ok", flush=True)


# ------------------------------------------------------------------ puntuación
def norm(t: str) -> str:
    t = unicodedata.normalize("NFKC", t).replace("­", "")
    return re.sub(r"\s+", " ", t).strip()


def metricas(gt: str, pred: str) -> dict:
    from rapidfuzz.distance import LCSseq, Levenshtein
    g, p = norm(gt), norm(pred)
    gw, pw = g.split(), p.split()
    cer = Levenshtein.distance(g, p) / max(1, len(g))
    cer_bolsa = Levenshtein.distance(" ".join(sorted(gw)), " ".join(sorted(pw))) / max(1, len(" ".join(gw)))
    comunes = sum((_cnt(gw) & _cnt(pw)).values())
    lcs = LCSseq.similarity(gw, pw)
    return {"cer": cer, "cer_bolsa": cer_bolsa, "recall_pal": comunes / max(1, len(gw)),
            "orden": lcs / max(1, comunes)}


def _cnt(xs):
    from collections import Counter
    return Counter(xs)


def puntuar(banco: Path, motores: dict[str, Path]) -> dict:
    verdad = json.loads((banco / "verdad.json").read_text(encoding="utf8"))
    datos = {m: {(r["caso"], r["pagina"]): r for r in map(json.loads, f.read_text(encoding="utf8").splitlines()) if r} for m, f in motores.items()}
    tabla: dict = {}
    por_pagina: dict = {m: {} for m in motores}
    for caso, v in verdad.items():
        for i, gt in enumerate(v["paginas"]):
            for m in motores:
                r = datos[m].get((caso, i))
                if r is None:
                    continue
                por_pagina[m][(caso, i)] = {**metricas(gt, r["texto"]), "seg": r.get("seg", 0.0), "origen": r.get("origen")}
    for caso in verdad:
        fila = {}
        for m in motores:
            xs = [x for (c, _), x in por_pagina[m].items() if c == caso]
            if not xs:
                continue
            fila[m] = {k: round(sum(x[k] for x in xs) / len(xs), 4) for k in ("cer", "cer_bolsa", "orden", "seg")}
            fila[m]["n"] = len(xs)
            fila[m]["nativas"] = sum(1 for x in xs if x["origen"] == "nativo")
        tabla[caso] = fila
    return {"por_caso": tabla, "pagina": {m: {f"{c}|{i}": x for (c, i), x in d.items()} for m, d in por_pagina.items()}}


def bootstrap(a: dict, b: dict, clave: str = "cer", n: int = 5000) -> tuple[float, float, float]:
    ks = sorted(set(a) & set(b))
    d = [b[k][clave] - a[k][clave] for k in ks]
    rng = random.Random(3)
    m = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), m[int(0.025 * n)], m[int(0.975 * n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["rasterizar", "legere", "puntuar"])
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--entrada", choices=["pdf", "png"], default="pdf")
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--casos", default="")
    ap.add_argument("--formato", choices=["texto", "md"], default="texto")
    ap.add_argument("--motores", nargs="*", default=[])
    a = ap.parse_args()
    if a.modo == "rasterizar":
        rasterizar(a.banco)
    elif a.modo == "legere":
        correr_legere(a.banco, a.entrada, a.salida, [c for c in a.casos.split(",") if c], a.formato)
    else:
        mot = {k: Path(v) for k, v in (s.split("=", 1) for s in a.motores)}
        r = puntuar(a.banco, mot)
        for caso, fila in r["por_caso"].items():
            print(caso)
            for m, x in fila.items():
                print(f"   {m:<14} cer={x['cer']:.4f} bolsa={x['cer_bolsa']:.4f} orden={x['orden']:.3f} seg/pág={x['seg']:.3f} nativas={x['nativas']}/{x['n']}")
        if a.salida:
            a.salida.write_text(json.dumps(r), encoding="utf8")


if __name__ == "__main__":
    main()

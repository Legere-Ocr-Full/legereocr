"""Verificación de la capa nativa: extrae el texto nativo (sin OCR) de un banco de PDF y lo puntúa en pares.

    # extraer (REPO = repo o worktree; CFG apaga cada cambio de la capa nativa en el código NUEVO)
    python -I -X utf8 ver_nativo_medir.py extraer --repo REPO --banco CARPETA --salida X.jsonl [--sin col,rot]
         variables de entorno: LEGERE_CAPA_SIN_UNICODE=1 / LEGERE_NATIVO_DESGUIONAR=0 (apagan (a) y (c))
         --sin col  apaga (d) columnas; --sin rot  apaga (b) hoja de lado
    # puntuar: A y B son jsonl; diferencia B-A por página con IC95 (bootstrap pareado)
    python -I -X utf8 ver_nativo_medir.py puntuar --banco CARPETA A.jsonl B.jsonl [--por tipo]

Métricas por página (sobre ``verdad.json``): CER con orden, CER de bolsa (palabras ordenadas) y orden (1 - LCS/palabras).
Una página que la capa nueva manda a OCR (``texto`` null) no puntúa: se cuenta aparte.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path


def extraer(repo: Path, banco: Path, salida: Path, sin: set[str]) -> None:
    sys.path.insert(0, str(repo))
    import legereocr
    from legereocr.api import _pagina_nativa, _texto_pagina
    from legereocr.ingesta import orden_nativo, pdf
    if "col" in sin and hasattr(orden_nativo, "_columnas"):
        orden_nativo._columnas = lambda palabras: [palabras]
    if "rot" in sin and hasattr(pdf, "_mas_horizontal"):
        pdf._mas_horizontal = lambda a, b: False
        pdf._flujo_invertido = lambda l: False
    print("legereocr en", Path(legereocr.__file__).parent.parent, "sin", sorted(sin), flush=True)
    if banco.suffix == ".txt":          # lista de rutas (corpus real): en la salida solo un número, nunca el nombre
        rutas = [Path(l.strip()) for l in banco.read_text(encoding="utf8").splitlines() if l.strip()]
        nombres = {r: f"real{i:03d}" for i, r in enumerate(rutas)}
    else:
        rutas = sorted(banco.rglob("*.pdf")) if banco.is_dir() else [banco]
        nombres = {r: r.name for r in rutas}
    with salida.open("w", encoding="utf8") as fh:
        for r in rutas:
            try:
                crudas = list(pdf.iterar_paginas_pdf(r))
            except Exception:
                continue
            for cruda in crudas:
                try:
                    txt = _texto_pagina(_pagina_nativa(cruda, {})) if cruda.texto_nativo else None
                except Exception:
                    txt = None
                fh.write(json.dumps({"pdf": nombres[r], "pag": cruda.indice, "texto": txt}, ensure_ascii=False) + "\n")


def _norm(t: str) -> list[str]:
    return t.split()


def metricas(verdad: str, texto: str) -> tuple[float, float, float]:
    from rapidfuzz.distance import Levenshtein, Indel
    v, t = _norm(verdad), _norm(texto)
    vs, ts = " ".join(v), " ".join(t)
    n = max(1, len(vs))
    cer = Levenshtein.distance(vs, ts) / n
    vb, tb = " ".join(sorted(v)), " ".join(sorted(t))
    bolsa = Levenshtein.distance(vb, tb) / max(1, len(vb))
    # orden: Indel sobre listas de palabras (LCS)
    lcs = (len(v) + len(t) - Indel.distance(v, t)) / 2
    comunes = max(1.0, min(len(v), len(t)))
    return cer, bolsa, 1.0 - lcs / comunes


def cargar(ruta: Path) -> dict:
    d = {}
    for ln in ruta.read_text(encoding="utf8").splitlines():
        if ln.startswith("{"):
            r = json.loads(ln)
            d[(r["pdf"], r["pag"])] = r["texto"]
    return d


def ic95(difs: list[float], rng=random.Random(40001), n=2000) -> tuple[float, float, float]:
    if not difs:
        return 0.0, 0.0, 0.0
    m = sum(difs) / len(difs)
    ms = sorted(sum(rng.choice(difs) for _ in difs) / len(difs) for _ in range(n))
    return m, ms[int(0.025 * n)], ms[int(0.975 * n)]


def puntuar(banco: Path, a: Path, b: Path, por: str | None) -> None:
    verdad = json.loads((banco / "verdad.json").read_text(encoding="utf8"))
    meta = json.loads((banco / "meta.json").read_text(encoding="utf8")) if (banco / "meta.json").exists() else {}
    A, B = cargar(a), cargar(b)
    filas = []
    ocr_a = ocr_b = 0
    for (pdf, pag), ta in A.items():
        tb = B.get((pdf, pag))
        if pdf not in verdad:
            continue
        ocr_a += ta is None
        ocr_b += tb is None
        if ta is None or tb is None:
            continue
        v = verdad[pdf][pag]
        filas.append((pdf, metricas(v, ta), metricas(v, tb)))
    print(f"páginas comparables {len(filas)}; a OCR: A={ocr_a} B={ocr_b}")

    def resumen(titulo, fs):
        if not fs:
            return
        out = [f"{titulo:28s} n={len(fs):3d}"]
        for i, nom in enumerate(("CER", "bolsa", "orden")):
            ma = sum(f[1][i] for f in fs) / len(fs)
            mb = sum(f[2][i] for f in fs) / len(fs)
            m, lo, hi = ic95([f[2][i] - f[1][i] for f in fs])
            sig = "*" if (lo > 0 or hi < 0) else " "
            out.append(f"{nom} {ma:.4f}->{mb:.4f} d={m:+.4f}[{lo:+.4f},{hi:+.4f}]{sig}")
        print("  ".join(out))

    resumen("TODO", filas)
    if por:
        grupos: dict[str, list] = {}
        for f in filas:
            grupos.setdefault(str(meta.get(f[0], {}).get(por, "?")), []).append(f)
        for k in sorted(grupos):
            resumen(f"{por}={k}", grupos[k])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extraer")
    e.add_argument("--repo", required=True)
    e.add_argument("--banco", required=True)
    e.add_argument("--salida", required=True)
    e.add_argument("--sin", default="")
    p = sp.add_parser("puntuar")
    p.add_argument("--banco", required=True)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--por")
    a = ap.parse_args()
    if a.cmd == "extraer":
        extraer(Path(a.repo), Path(a.banco), Path(a.salida), {s for s in a.sin.split(",") if s})
    else:
        puntuar(Path(a.banco), Path(a.a), Path(a.b), a.por)

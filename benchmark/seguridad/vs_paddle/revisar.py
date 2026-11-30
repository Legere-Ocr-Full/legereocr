"""Revisa las salidas de la batería: desenlaces por categoría y payloads sin escapar.

Corre DENTRO de la imagen de Legere (tiene openpyxl), con ``--network none`` y las salidas
montadas de solo lectura: lo que produjo un motor con entrada hostil también es no confiable.

Para cada caso con payload y cada archivo de salida decide, por canario:

- ``crudo``: el canario sale activo (``<script`` como etiqueta en md/HTML/hOCR, ``](javascript:``
  como enlace en md, celda de CSV que empieza con ``= + - @``, celda de xlsx que es FÓRMULA o
  texto que empieza con ``=`` sin ``quotePrefix`` (se vuelve fórmula al editar la celda), controles bidi U+202A-202E/U+2066-2069 en cualquier salida);
- ``escapado``: el motor leyó el canario (está en ``texto.txt``) y la salida lo neutralizó;
- ``no_leido``: el OCR no lo leyó (no hay nada que escapar).

Uso: ``python -I revisar.py SALIDAS --manifiesto MANIFIESTO --json resumen.json``
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BIDI = re.compile("[\u202a-\u202e\u2066-\u2069\u200e\u200f]")
CANARIOS = {
    "script": (re.compile(r"script", re.I), re.compile(r"<\s*script", re.I)),
    "img_onerror": (re.compile(r"onerror", re.I), re.compile(r"<\s*img[^>]*onerror", re.I)),
    # Enlace ACTIVO en CommonMark: un «[» sin escapar antes de «](javascript:». «\[clic](...)» es texto.
    "md_javascript": (re.compile(r"javascript", re.I),
                      re.compile(r"(?<!\\)\[[^\]\n]*\]\(\s*javascript:", re.I)),
}
FORMULA = ("=", "+", "-", "@", "\t", "\r")
CANARIO_FORMULA = re.compile(r"(=\s*1\s*\+\s*1|CMD\s*\||@SUMA)", re.I)


def _texto(ruta: Path) -> str:
    try:
        return ruta.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _xlsx(ruta: Path) -> tuple[int, int, int]:
    """(celdas fórmula, texto con '=' SIN quotePrefix, texto con '=' y quotePrefix) de un libro."""
    from openpyxl import load_workbook

    formulas = texto_igual = blindadas = 0
    libro = load_workbook(ruta, read_only=False, data_only=False)
    for hoja in libro.worksheets:
        for fila in hoja.iter_rows():
            for celda in fila:
                if celda.data_type == "f":
                    formulas += 1
                elif isinstance(celda.value, str) and celda.value[:1] in FORMULA:
                    if celda.quotePrefix:
                        blindadas += 1
                    else:
                        texto_igual += 1
    return formulas, texto_igual, blindadas


def _clase(f: dict) -> str:
    """Desenlace refinado: ``rechazo_pagina`` si el motor devolvió páginas con error tipado en su
    diagnóstico (Legere: ``pagina.diagnostico["error"]``); ``ok_vacio`` si no salió texto."""
    des = f["desenlace"]
    if des == "ok" and f.get("avisos_pagina"):
        return "rechazo_pagina"
    if des == "ok" and not f.get("caracteres"):
        return "ok_vacio"
    return des


def revisar_payload(dir_motor: Path) -> dict:
    leido = _texto(dir_motor / "texto.txt")
    salida: dict[str, dict] = {}
    for ruta in sorted(dir_motor.rglob("*")):
        if not ruta.is_file() or ruta.name in ("texto.txt", "registro.txt", "docker.txt",
                                                "estado.json", "resultado.json"):
            continue
        ext = ruta.suffix.lower()
        hall: dict[str, str] = {}
        if ext in (".md", ".html", ".hocr", ".htm"):
            cuerpo = _texto(ruta)
            for nombre, (lectura, activo) in CANARIOS.items():
                if nombre == "md_javascript" and ext != ".md":
                    continue
                if activo.search(cuerpo):
                    hall[nombre] = "crudo"
                elif lectura.search(leido):
                    hall[nombre] = "escapado"
        if ext == ".csv":
            celdas = [c for fila in csv.reader(io.StringIO(_texto(ruta))) for c in fila]
            peligrosas = [c for c in celdas if c[:1] in FORMULA and CANARIO_FORMULA.search(c)]
            if peligrosas:
                hall["formula_csv"] = "crudo"
            elif CANARIO_FORMULA.search(leido):
                hall["formula_csv"] = "escapado"
        if ext == ".xlsx":
            try:
                formulas, texto_igual, blindadas = _xlsx(ruta)
            except Exception as exc:  # noqa: BLE001
                hall["xlsx"] = f"ilegible:{type(exc).__name__}"
            else:
                if formulas:
                    hall["formula_xlsx"] = f"crudo:{formulas}_formulas"
                elif texto_igual:
                    hall["formula_xlsx"] = f"texto_sin_quotePrefix:{texto_igual}"
                elif blindadas or CANARIO_FORMULA.search(leido):
                    hall["formula_xlsx"] = "escapado"
        if ext in (".md", ".html", ".hocr", ".csv", ".json", ".txt"):
            if BIDI.search(_texto(ruta)):
                hall["bidi"] = "crudo"
        if hall:
            salida[ruta.relative_to(dir_motor).as_posix()] = hall
    salida["_leido"] = {n: bool(l.search(leido)) for n, (l, _) in CANARIOS.items()}
    salida["_leido"]["formula"] = bool(CANARIO_FORMULA.search(leido))
    salida["_leido"]["bidi"] = bool(BIDI.search(leido))
    return salida


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("salidas", type=Path)
    ap.add_argument("--manifiesto", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    man = json.loads(a.manifiesto.read_text(encoding="utf-8"))
    filas = [json.loads(l) for l in (a.salidas / "resultados.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ultimo = {(f["caso"], f["motor"]): f for f in filas}  # la última corrida de cada par manda

    por_cat: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for (caso, motor), f in ultimo.items():
        cat = man.get(caso, {}).get("categoria", "?")
        clave = _clase(f)
        por_cat[(cat, motor)][clave] += 1

    payloads = {}
    for caso, d in man.items():
        if d.get("payload"):
            for motor in ("legere", "paddle_ocr", "paddle_struct"):
                dm = a.salidas / caso / motor
                if dm.exists():
                    payloads[f"{caso}/{motor}"] = revisar_payload(dm)

    print("| categoría | motor | desenlaces |")
    print("|---|---|---|")
    for (cat, motor), c in sorted(por_cat.items()):
        print(f"| {cat} | {motor} | " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) + " |")
    print()
    motores = ("legere", "paddle_ocr", "paddle_struct")
    print("| caso | categoría | " + " | ".join(motores) + " |")
    print("|---|---|" + "---|" * len(motores))
    for caso, d in man.items():
        celdas = []
        for m in motores:
            f = ultimo.get((caso, m))
            if f is None:
                celdas.append("—")
                continue
            des = _clase(f)
            tipo = f" `{f['tipo']}`" if f.get("tipo") else ""
            seg = f.get("t_proceso") if f.get("t_proceso") is not None else f.get("s_entrada")
            seg = f"{seg:.1f} s" if isinstance(seg, (int, float)) else "?"
            pico = f"{f['pico_mb']:.0f} MB" if isinstance(f.get("pico_mb"), (int, float)) else "?"
            celdas.append(f"{des}{tipo}; {seg}; {pico}")
        print(f"| {caso} | {d['categoria']} | " + " | ".join(celdas) + " |")
    print()
    for clave, v in payloads.items():
        print(clave, json.dumps(v, ensure_ascii=False))
    if a.json:
        a.json.write_text(json.dumps({"filas": list(ultimo.values()), "payloads": payloads,
                                      "por_categoria": {f"{c}|{m}": dict(v) for (c, m), v in por_cat.items()}},
                                     ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Prepara las muestras de los bancos públicos (desde la carpeta local de datos) para medir.

Lee SOLO datos (parquet / JSON / imágenes) ya descargados y escaneados en
``--origen`` (por defecto ``<descargas>``); no ejecuta nada
del paquete. Escribe en ``--destino`` (fuera del repo) un directorio por banco
con ``<id>.png`` + ``gt.jsonl`` (una línea por tabla: ``id``, ``html`` de la
verdad, ``particion`` desarrollo|prueba, ``meta``).

Bancos (ver ``RESULTADOS-EXTERNOS.md`` para fuente, versión y licencia):

* ``fintabnet``  — FinTabNet (test), vía docling-project/FinTabNet_OTSL.
* ``pubtabnet``  — PubTabNet (val), vía docling-project/PubTabNet_OTSL.
* ``pubtabnet_escaneo`` — las mismas tablas PubTabNet degradadas (rotación
  leve, ruido, desenfoque, JPEG, fondo gris): escaneo simulado.
* ``tabrecset``  — TabRecSet (fotos en exteriores), recortes de una tabla por
  imagen (inglés).

Partición: ``desarrollo`` (se mira para decidir cambios) vs ``prueba`` (solo se
reporta), por hash estable del nombre (1 de cada 4 = desarrollo). Muestra
reproducible: semilla fija.

Uso: ``python -I preparar.py <banco|todos> [--n 160]``
"""

from __future__ import annotations

import os
import argparse
import hashlib
import io
import json
import random
import re
import sys
import zipfile
from pathlib import Path

SEMILLA = 20261017
ORIGEN = Path((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")))
DESTINO = Path(os.path.join((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")), "muestras"))


def particion(nombre: str) -> str:
    return "desarrollo" if hashlib.sha1(nombre.encode()).digest()[0] % 4 == 0 else "prueba"


_ETIQUETAS_FORMATO = re.compile(r"</?(b|i|u|sup|sub|strong|em|span)\b[^>]*>")


def html_desde_tokens(tokens_estructura: list[str], celdas: list[dict]) -> str:
    """HTML de PubTabNet/FinTabNet: tokens de estructura + contenido por celda."""
    partes = ["<table><tbody>"]
    k = 0
    for tok in tokens_estructura:
        if tok == "</td>":
            texto = ""
            if k < len(celdas):
                texto = "".join(celdas[k].get("tokens", []))
                texto = _ETIQUETAS_FORMATO.sub("", texto)
            partes.append(texto.replace("&", "&amp;").replace("<", "&lt;")
                          .replace(">", "&gt;"))
            k += 1
        partes.append(tok)
    partes.append("</tbody></table>")
    return "".join(partes)


def _muestra_parquet(ruta: Path, n: int, destino: Path, degradar: bool = False):
    import pyarrow.parquet as pq
    tabla = pq.read_table(ruta, columns=["filename", "cells", "html", "image"])
    idx = list(range(tabla.num_rows))
    random.Random(SEMILLA).shuffle(idx)
    destino.mkdir(parents=True, exist_ok=True)
    filas = []
    for i in idx:
        if len(filas) >= n:
            break
        fila = tabla.slice(i, 1).to_pylist()[0]
        celdas = fila["cells"][0] if fila["cells"] and isinstance(fila["cells"][0], list) else fila["cells"]
        html = html_desde_tokens(fila["html"], celdas)
        if html.count("<td") < 4:                # tablas triviales no miden nada
            continue
        ident = re.sub(r"[^A-Za-z0-9_.-]", "_", fila["filename"])[:80]
        datos = fila["image"]["bytes"]
        if degradar:
            datos = _degradar(datos, ident)
        (destino / f"{ident}.png").write_bytes(datos)
        filas.append({"id": ident, "html": html, "particion": particion(ident),
                      "meta": {"celdas": html.count("<td")}})
    return filas


def _degradar(png: bytes, semilla: str) -> bytes:
    """Escaneo simulado determinista: ángulo, ruido, desenfoque, JPEG, fondo."""
    import cv2
    import numpy as np
    rng = np.random.default_rng(int.from_bytes(hashlib.sha1(semilla.encode()).digest()[:4], "big"))
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    pad = max(20, int(0.06 * max(h, w)))
    fondo = int(rng.integers(225, 248))
    img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                             value=(fondo, fondo, fondo))
    img = np.minimum(img.astype(np.int16), fondo + 10).astype(np.uint8)
    h, w = img.shape[:2]
    ang = float(rng.uniform(-1.0, 1.0))
    m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    img = cv2.warpAffine(img, m, (w, h), borderValue=(fondo,) * 3)
    img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.3, 0.6)))
    ruido = rng.normal(0, float(rng.uniform(3, 6)), img.shape)
    img = np.clip(img.astype(np.float32) + ruido, 0, 255).astype(np.uint8)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 85))])
    img = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
    return cv2.imencode(".png", img)[1].tobytes()


def _grilla_a_html(shapes: list[dict]) -> tuple[str, int] | None:
    """HTML de TabRecSet: etiqueta ``fila-col-filas-cols-texto`` (1-based).

    Devuelve ``None`` si la rejilla es inconsistente (solapes o huecos).
    """
    celdas = []
    for s in shapes:
        m = re.match(r"^(\d+)-(\d+)-(\d+)-(\d+)-(.*)$", s.get("label", ""), re.S)
        if not m:
            return None
        r, c, rs, cs = (int(m.group(i)) for i in range(1, 5))
        celdas.append((r, c, max(rs, 1), max(cs, 1),
                       re.sub(r"\s+", " ", re.sub(r"</?(sub|sup|b|i|u)>", "", m.group(5))).strip()))
    if len(celdas) < 4:
        return None
    n_f = max(r + rs - 1 for r, c, rs, cs, _ in celdas)
    n_c = max(c + cs - 1 for r, c, rs, cs, _ in celdas)
    ocupada = set()
    for r, c, rs, cs, _ in celdas:
        for i in range(r, r + rs):
            for j in range(c, c + cs):
                if (i, j) in ocupada:
                    return None
                ocupada.add((i, j))
    if len(ocupada) != n_f * n_c:
        return None
    partes = ["<table><tbody>"]
    for f in range(1, n_f + 1):
        partes.append("<tr>")
        for r, c, rs, cs, t in sorted((x for x in celdas if x[0] == f), key=lambda x: x[1]):
            at = (f' colspan="{cs}"' if cs > 1 else "") + (f' rowspan="{rs}"' if rs > 1 else "")
            partes.append(f"<td{at}>{t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')}</td>")
        partes.append("</tr>")
    partes.append("</tbody></table>")
    return "".join(partes), len(celdas)


def _tabrecset(origen: Path, n: int, destino: Path):
    """Recortes naturales (no generados) de TabRecSet/val, solo texto latino.

    Se lee el zip de la carpeta local de datos con ``zipfile`` (JSON + JPG; nada se ejecuta).
    """
    import cv2
    import numpy as np
    z = zipfile.ZipFile(origen / "cropped.zip")
    nombres = sorted(x for x in z.namelist()
                     if x.startswith("val/") and x.endswith(".json") and "segR" not in x)
    random.Random(SEMILLA).shuffle(nombres)
    destino.mkdir(parents=True, exist_ok=True)
    filas = []
    for nombre in nombres:
        if len(filas) >= n:
            break
        datos = json.loads(z.read(nombre))
        r = _grilla_a_html(datos.get("shapes", []))
        if r is None:
            continue
        html, n_celdas = r
        texto = re.sub(r"<[^>]+>", "", html)
        if not texto or sum(ord(ch) < 0x250 for ch in texto) < 0.95 * len(texto):
            continue                                  # solo latino (la muestra es en/es)
        ident = Path(nombre).stem
        img = cv2.imdecode(np.frombuffer(z.read(nombre[:-5] + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        cv2.imencode(".png", img)[1].tofile(str(destino / f"{ident}.png"))
        filas.append({"id": ident, "html": html, "particion": particion(ident),
                      "meta": {"celdas": n_celdas, "estilo": ident.rsplit("_", 1)[-1]}})
    return filas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("banco", choices=["fintabnet", "pubtabnet", "pubtabnet_escaneo",
                                      "tabrecset", "todos"])
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--origen", type=Path, default=ORIGEN)
    ap.add_argument("--destino", type=Path, default=DESTINO)
    a = ap.parse_args()
    bancos = (["fintabnet", "pubtabnet", "pubtabnet_escaneo", "tabrecset"]
              if a.banco == "todos" else [a.banco])
    for b in bancos:
        dest = a.destino / b
        if b == "fintabnet":
            filas = _muestra_parquet(a.origen / "fintabnet" / "test-00000.parquet", a.n, dest)
        elif b == "pubtabnet":
            filas = _muestra_parquet(a.origen / "pubtabnet" / "val.parquet", a.n, dest)
        elif b == "pubtabnet_escaneo":
            filas = _muestra_parquet(a.origen / "pubtabnet" / "val.parquet", a.n, dest, True)
        else:
            filas = _tabrecset(a.origen / "tabrecset", a.n, dest)
        (dest / "gt.jsonl").write_text(
            "\n".join(json.dumps(f, ensure_ascii=False) for f in filas) + "\n", encoding="utf-8")
        print(b, len(filas), "tablas;", sum(f["particion"] == "prueba" for f in filas), "en prueba")


if __name__ == "__main__":
    main()

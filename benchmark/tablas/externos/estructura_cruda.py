"""TEDS-struct de los modelos de estructura SOLOS (sin OCR, sin consenso, sin alineación).

Aísla el techo de cada modelo (SLANet-plus, SLANeXt wired/wireless, y el clasificador
wired/wireless que elige) frente a lo que entrega el pipeline completo de Legere.
Solo cifras; ``--salida`` es un jsonl reanudable con el HTML de estructura de cada tabla.

    python -I -X utf8 estructura_cruda.py --modelos plus nexw nexl --salida r.jsonl
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
MUESTRAS = Path(os.path.join((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")), "muestras"))
OFICIALES = Path(os.path.join((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")), "paddlex_v3", "official_models"))


def vocabulario_yml(ruta: Path) -> list[str]:
    """``character_dict`` de un inference.yml de PaddleX (lista YAML plana)."""
    lineas = ruta.read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(lineas) if l.strip() == "character_dict:")
    out = []
    for l in lineas[i + 1:]:
        if not l.strip().startswith("- "):
            break
        v = l.strip()[2:]
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        out.append(v)
    return out


def html_de_rejilla(rej) -> str:
    por_fila: dict[int, list] = {}
    for c in rej.celdas:
        por_fila.setdefault(c.fila, []).append(c)
    p = ["<table><tbody>"]
    for f in range(rej.n_filas):
        p.append("<tr>")
        for c in sorted(por_fila.get(f, []), key=lambda c: c.columna):
            at = (f' colspan="{c.colspan}"' if c.colspan > 1 else "") + \
                 (f' rowspan="{c.rowspan}"' if c.rowspan > 1 else "")
            p.append(f"<td{at}></td>")
        p.append("</tr>")
    p.append("</tbody></table>")
    return "".join(p)


def cargar(clave: str):
    from legereocr.tablas.estructura import EstructuraSLANet
    if clave == "plusrt":      # el slanet_plus.onnx de modelos/ (conversión RapidTable), el que usa Legere hoy
        return EstructuraSLANet(RAIZ / "modelos" / "slanet_plus.onnx")
    if clave == "plus":
        return EstructuraSLANet(OFICIALES / "SLANet_plus_onnx" / "inference.onnx",
                                vocabulario=vocabulario_yml(OFICIALES / "SLANet_plus_onnx" / "inference.yml"))
    d = {"nexw": "SLANeXt_wired_onnx", "nexl": "SLANeXt_wireless_onnx"}[clave]
    return EstructuraSLANet(OFICIALES / d / "inference.onnx",
                            vocabulario=vocabulario_yml(OFICIALES / d / "inference.yml"), lado=512,
                            bbox_por_eje=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bancos", nargs="+", default=["fintabnet", "pubtabnet", "pubtabnet_escaneo", "tabrecset"])
    ap.add_argument("--modelos", nargs="+", default=["plus", "nexw", "nexl"])
    ap.add_argument("--particion", default="prueba")
    ap.add_argument("--max", type=int, default=60, help="tope por banco (0 = todas)")
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    import cv2
    import numpy as np
    from teds import teds
    modelos = {m: cargar(m) for m in a.modelos}
    res = []
    for banco in a.bancos:
        carpeta = MUESTRAS / banco
        items = [json.loads(x) for x in (carpeta / "gt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        items = [i for i in items if i["particion"] == a.particion]
        if a.max:
            items = items[: a.max]
        for it in items:
            img = cv2.imdecode(np.fromfile(str(carpeta / (it["id"] + ".png")), np.uint8), cv2.IMREAD_COLOR)
            if max(img.shape[:2]) < 1100:
                img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            r = {"banco": banco, "id": it["id"], "html_gt": it["html"]}
            for m, est in modelos.items():
                t0 = time.perf_counter()
                rej = est.rejilla(img)
                r["s_" + m] = round(time.perf_counter() - t0, 3)
                h = html_de_rejilla(rej)
                r["h_" + m] = h
                r["conf_" + m] = round(rej.confianza, 4)
                r["dims_" + m] = [rej.n_filas, rej.n_columnas]
                r["tok_" + m] = len(rej.tokens)
                r["st_" + m] = teds(h, it["html"], True)
            res.append(r)
        g = [r for r in res if r["banco"] == banco]
        print(banco, len(g), {m: round(sum(r["st_" + m] for r in g) / len(g), 4) for m in a.modelos}, flush=True)
    a.salida.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in res), encoding="utf-8")


if __name__ == "__main__":
    main()

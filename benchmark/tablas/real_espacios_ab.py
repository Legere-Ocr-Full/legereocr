"""A/B de LEGERE_ESPACIOS en tablas de documentos REALES (solo conteos; el contenido solo se compara en memoria).

  python -I -X utf8 real_espacios_ab.py --salida s.json [--max-docs 20] [--paginas 6] [--umbral 1.5]
Variable LEGERE_CORPUS_REAL_B (carpeta con ``extraido/*.pdf``) obligatoria; solo lectura.

Mismo documento, mismo proceso, apagada y encendida; las tablas se emparejan por IoU >= 0.5 de la región (como
``real_consenso_ab.py``). Cuenta: tablas, celdas que cambian, celdas numéricas que cambian, tablas cuya aritmética
cuadra (relaciones de total) mejor/peor, tablas dudosas que cambian de estado y la etiqueta de consenso.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
MODELOS = Path(os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    u = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / u if u > 0 else 0.0


def _firma(t):
    return {(c.fila, c.columna): c.texto for c in t.celdas}


def _patron(s: str) -> str:
    """Forma sin contenido: letras -> a, dígitos -> 9, el resto igual."""
    return "".join("9" if c.isdigit() else "a" if c.isalpha() else c for c in (s or ""))


def _clase_cambio(a: str, b: str) -> str:
    """Solo forma: ``solo_espacios:LL,DD`` (clases de los dos caracteres que rodean cada espacio nuevo; L letra, D dígito,
    P otro) o ``distinto`` si, quitados los espacios, el texto no es el mismo."""
    if a.replace(" ", "") != b.replace(" ", ""):
        return "distinto"
    def front(s):
        k, out = 0, set()
        for ch in s:
            if ch == " ":
                out.add(k)
            else:
                k += 1
        return out
    cls = lambda c: "D" if c.isdigit() else "L" if c.isalpha() else "P"  # noqa: E731
    sin = b.replace(" ", "")
    nuevas = sorted(front(b) - front(a))
    quitadas = front(a) - front(b)
    pares = [cls(sin[k - 1]) + cls(sin[k]) for k in nuevas if 0 < k < len(sin)]
    return "solo_espacios:" + ",".join(pares) + (f";quitados={len(quitadas)}" if quitadas else "")


def _numerica(s: str) -> bool:
    return any(ch.isdigit() for ch in s or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--max-docs", type=int, default=20)
    ap.add_argument("--paginas", type=int, default=6)
    ap.add_argument("--umbral", default="1.5")
    ap.add_argument("--control", action="store_true", help="el brazo «on» también va apagado: mide el ruido propio de la corrida")
    ap.add_argument("--dir-pliegos", type=Path,
                    default=Path(os.environ["LEGERE_CORPUS_REAL_B"]) / "extraido" if "LEGERE_CORPUS_REAL_B" in os.environ else None)
    a = ap.parse_args()
    if a.dir_pliegos is None:
        raise SystemExit("falta LEGERE_CORPUS_REAL_B")
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in (
            "LEGERE_MODELOS", "LEGERE_MODELOS_DIR", "LEGERE_CORPUS_REAL_B", "LEGERE_CORPUS_REAL")]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    from legereocr.api import Legere
    ocr = Legere(perfil="auto", modelos_dir=MODELOS)
    pdfs = sorted(a.dir_pliegos.rglob("*.pdf"))[: a.max_docs]
    cnt = collections.Counter()
    patrones: list = []
    seg = {"off": 0.0, "on": 0.0}
    consenso = {"off": collections.Counter(), "on": collections.Counter()}
    for n, ruta in enumerate(pdfs):
        res = {}
        orden = ("off", "on") if n % 2 == 0 else ("on", "off")
        for brazo in orden:
            os.environ["LEGERE_ESPACIOS"] = "0" if (brazo == "off" or a.control) else a.umbral
            t0 = time.perf_counter()
            try:
                doc = ocr.analizar(ruta, paginas=slice(0, a.paginas), tablas=True)
                res[brazo] = [list(p.tablas or []) for p in doc.paginas]
            except Exception:
                res[brazo] = None
            seg[brazo] += time.perf_counter() - t0
        if not all(res.values()):
            cnt["docs_con_fallo"] += 1
            continue
        cnt["docs"] += 1
        for brazo in res:
            for pg in res[brazo]:
                for t in pg:
                    consenso[brazo][(t.verificacion or {}).get("consenso", "?")] += 1
        for pa, pn in zip(res["off"], res["on"]):
            cnt["tablas_off"] += len(pa)
            cnt["tablas_on"] += len(pn)
            usados = set()
            for ta in pa:
                mejor = max(((i, _iou(ta.region, tn.region)) for i, tn in enumerate(pn) if i not in usados),
                            key=lambda x: x[1], default=(None, 0))
                if mejor[1] < 0.5:
                    cnt["sin_pareja"] += 1
                    continue
                usados.add(mejor[0])
                tn = pn[mejor[0]]
                cnt["pares"] += 1
                fa, fn = _firma(ta), _firma(tn)
                claves = set(fa) | set(fn)
                camb = [k for k in claves if fa.get(k) != fn.get(k)]
                cnt["celdas"] += len(claves)
                cnt["celdas_cambian"] += len(camb)
                cnt["celdas_numericas_cambian"] += sum(1 for k in camb if _numerica(fa.get(k, "")) or _numerica(fn.get(k, "")))
                cnt["tablas_con_cambio"] += int(bool(camb))
                for k in camb:
                    patrones.append(_clase_cambio(fa.get(k, ""), fn.get(k, "")))
                if (ta.n_filas, ta.n_columnas) != (tn.n_filas, tn.n_columnas):
                    cnt["dims_distintas"] += 1
                aa = len((ta.verificacion or {}).get("aritmetica") or [])
                an = len((tn.verificacion or {}).get("aritmetica") or [])
                cnt["arit_mejor"] += int(an > aa)
                cnt["arit_peor"] += int(an < aa)
                cnt["dudosa_off_no_on_si"] += int((not ta.dudosa) and tn.dudosa)
                cnt["dudosa_off_si_on_no"] += int(ta.dudosa and not tn.dudosa)
    out = {"conteos": dict(cnt), "patrones_de_celdas_cambiadas": patrones, "segundos": {k: round(v, 1) for k, v in seg.items()},
           "consenso_off": dict(consenso["off"]), "consenso_on": dict(consenso["on"])}
    a.salida.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

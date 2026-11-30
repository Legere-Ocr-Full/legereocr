"""Mide el banco: nivel 0 (OCR de Legere), oráculo clásico y, si existe, PP-Chart2Table. Solo cifras a stdout/JSON.

    python benchmark/graficos/medir.py [--banco DIR] [--json salida.json]

Requiere cache/ocr.json (ocr_banco.py) y opcionalmente cache/paddle_c2t.json (paddle_chart2table.py).
Todo con IC95 por bootstrap sobre los gráficos; las comparaciones entre métodos son pareadas.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import clasica  # noqa: E402
import nivel0  # noqa: E402
import puntuar as P  # noqa: E402


def parsear_markdown(texto: str) -> list[list]:
    """Tabla de PP-Chart2Table (filas «a | b | c», con o sin pipes de borde) -> celdas [categoria, serie, valor]."""
    filas = [ln.strip() for ln in texto.splitlines() if ln.strip() and not re.fullmatch(r"[\s|:\-]+", ln.strip())]
    if len(filas) < 2:
        return []
    if all(f.startswith("|") for f in filas):
        filas = [f[1:] for f in filas]
    if all(f.endswith("|") for f in filas):
        filas = [f[:-1] for f in filas]
    filas = [[c.strip() for c in f.split("|")] for f in filas]
    cabecera = filas[0]
    celdas = []
    solo_numeros = len(cabecera) > 1 and all(P.parse_numero(c) is not None for c in cabecera[1:])
    datos = filas if solo_numeros else filas[1:]
    for f in datos:
        for j, c in enumerate(f[1:], 1):
            v = P.parse_numero(c)
            if v is not None:
                serie = "" if (solo_numeros or len(cabecera) <= 2) else (cabecera[j] if j < len(cabecera) else "")
                celdas.append([f[0], serie, v])
    return celdas


def mejor_escala(pred: list[tuple], ver: list[tuple]) -> list[tuple]:
    """Generosa (usa la verdad): la potencia de 10 por gráfico que más sube el RMS-F1. Aísla el defecto de escala."""
    mejor, fm = pred, P.rms_f1(pred, ver)
    for k in (-3, -2, -1, 1, 2, 3):
        cand = [(c, s, v * 10 ** k) for c, s, v in pred]
        f = P.rms_f1(cand, ver)
        if f > fm:
            mejor, fm = cand, f
    return mejor


def tabla_ver(e: dict) -> list[tuple]:
    return [tuple(c) for c in e["tabla"]]


def correr(banco_dir: Path, ocr_ruta: Path) -> dict:
    banco = json.loads((banco_dir / "verdad.json").read_text(encoding="utf8"))
    ocr = json.loads(ocr_ruta.read_text(encoding="utf8"))
    pad_ruta = AQUI / "cache" / "paddle_c2t.json" if banco_dir.name == "banco" else AQUI / "cache" / "no_existe.json"
    pad = json.loads(pad_ruta.read_text(encoding="utf8")) if pad_ruta.exists() else {}
    filas = []
    for e in banco:
        ver = tabla_ver(e)
        n0 = nivel0.extraer(ocr[e["id"]])
        img = cv2.imdecode(np.fromfile(str(banco_dir / e["archivo"]), np.uint8), cv2.IMREAD_COLOR)
        cl = clasica.leer(img, e)
        fila = {"id": e["id"], "tipo": e["tipo"], "imprime": e["imprime_valores"], "deg": e["degradacion"],
                "disposicion": n0["disposicion"]}
        fila["nivel0"] = P.puntuar_grafico([tuple(c) for c in n0["tabla"]], ver)
        fila["clasica"] = P.puntuar_grafico([tuple(c) for c in cl], ver)
        cd = clasica.leer(img, e, perturbar=True)
        fila["clasica_debil"] = P.puntuar_grafico([tuple(c) for c in cd], ver)
        # techo del nivel 0 (oráculo): todo gráfico que imprime valores sale perfecto
        fila["techo_n0"] = P.puntuar_grafico(ver, ver) if e["imprime_valores"] else P.puntuar_grafico([], ver)
        if e["id"] in pad:
            pt = [tuple(c) for c in parsear_markdown(pad[e["id"]]["texto"])]
            fila["paddle"] = P.puntuar_grafico(pt, ver)
            fila["paddle_escala"] = P.puntuar_grafico(mejor_escala(pt, ver), ver)
            fila["paddle_s"] = pad[e["id"]]["segundos"]
        filas.append(fila)
    return {"filas": filas}


def resumen(filas: list[dict], metodo: str, filtro=lambda f: True) -> dict | None:
    fs = [f for f in filas if filtro(f) and metodo in f]
    if not fs:
        return None
    r = P.agregar([f[metodo] for f in fs])
    m, lo, hi = P.ic95([f[metodo]["rms_f1"] for f in fs])
    r["rms_ic"] = (round(lo, 3), round(hi, 3))
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", default=str(AQUI / "banco"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--ocr", default=str(AQUI / "cache" / "ocr.json"))
    a = ap.parse_args()
    res = correr(Path(a.banco), Path(a.ocr))
    filas = res["filas"]
    cortes = {"todos": lambda f: True, "imprimen": lambda f: f["imprime"], "no imprimen": lambda f: not f["imprime"]}
    for t in sorted({f["tipo"] for f in filas}):
        cortes[t] = (lambda t: lambda f: f["tipo"] == t)(t)
    out = {}
    for nombre, filtro in cortes.items():
        out[nombre] = {}
        for met in ("nivel0", "clasica", "clasica_debil", "techo_n0", "paddle", "paddle_escala"):
            r = resumen(filas, met, filtro)
            if r:
                out[nombre][met] = r
                print(f"{nombre:12s} {met:9s} n={r['n']:3d} RMS-F1={r['rms_f1']:.3f} IC95={r['rms_ic']} "
                      f"RNSS={r['rnss']:.3f} ok90={r['pct_ok90']:.1f}% inventado={r['pct_inventado']:.1f}%")
    # pareado en la submuestra de Paddle
    sub = [f for f in filas if "paddle" in f]
    if sub:
        for met in ("clasica", "clasica_debil", "nivel0", "paddle_escala"):
            m, lo, hi = P.ic95_dif([f[met]["rms_f1"] for f in sub], [f["paddle"]["rms_f1"] for f in sub])
            print(f"pareado submuestra n={len(sub)}: {met} - paddle = {m:+.3f} IC95 [{lo:+.3f}, {hi:+.3f}]")
            out[f"dif_{met}_paddle"] = [round(m, 3), round(lo, 3), round(hi, 3)]
        out["paddle_s_mediana"] = float(np.median([f["paddle_s"] for f in sub]))
    if a.json:
        Path(a.json).write_text(json.dumps({"resumen": out, "filas": filas}, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()

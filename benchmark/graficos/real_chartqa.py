"""Banco REAL de gráficos: test de ChartQA (tablas de verdad publicadas). Mide el lector F2 (graficos=True).

El conjunto se baja por HTTPS a la carpeta local de datos y se lee con ``python -I``. Aquí solo
se guardan CONTEOS y métricas; los gráficos y sus tablas se quedan en la carpeta local de datos.

    python -I benchmark/graficos/real_chartqa.py preparar --raiz CARPETA_test   # elige y escribe verdad.json
    python benchmark/graficos/real_chartqa.py ocr   --raiz CARPETA_test         # pesado: bajo con_tope.py
    python benchmark/graficos/real_chartqa.py medir --raiz CARPETA_test [--json sal.json] [--paddle paddle.json]

``CARPETA_test`` contiene ``png/``, ``tables/`` y ``annotations/`` del split test. La muestra es determinista:
todos los sectores y una muestra fija de barras verticales y horizontales (semilla 7).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI))

N_V, N_H = 200, 122                  # barras verticales y horizontales; sectores: todos (78)
TIPOS = {"v_bar": "barras_v", "h_bar": "barras_h", "pie": "sectores"}


def _tabla(ruta: Path) -> list[list]:
    import puntuar as P
    with open(ruta, encoding="utf8", newline="") as f:
        filas = list(csv.reader(f))
    if len(filas) < 2 or len(filas[0]) < 2:
        return []
    cab = filas[0]
    out = []
    for fila in filas[1:]:
        for j in range(1, min(len(fila), len(cab))):
            v = P.parse_numero(fila[j])
            if v is not None:
                out.append([fila[0], "" if len(cab) == 2 else cab[j], v])
    return out


def preparar(raiz: Path) -> None:
    rnd = random.Random(7)
    por_tipo: dict[str, list[str]] = {}
    for a in sorted((raiz / "annotations").glob("*.json")):
        t = json.loads(a.read_text(encoding="utf8")).get("type")
        if t in TIPOS:
            por_tipo.setdefault(t, []).append(a.stem)
    elegidos = []
    for t, n in (("pie", 10 ** 6), ("v_bar", N_V), ("h_bar", N_H)):
        ids = por_tipo.get(t, [])
        rnd.shuffle(ids)
        elegidos += [(t, i) for i in sorted(ids[:n])]
    banco = []
    for t, i in elegidos:
        tab = _tabla(raiz / "tables" / f"{i}.csv")
        if tab:
            banco.append({"id": i, "tipo": TIPOS[t], "archivo": f"png/{i}.png", "degradacion": "ninguna",
                          "tabla": tab})
    rnd.shuffle(banco)                  # el submuestreo ``--cada`` de Paddle queda mezclado entre tipos
    (raiz / "verdad.json").write_text(json.dumps(banco, ensure_ascii=False), encoding="utf8")
    cuenta = {}
    for e in banco:
        cuenta[e["tipo"]] = cuenta.get(e["tipo"], 0) + 1
    print("elegidos:", len(banco), cuenta)


def _leer_img(ruta: Path):
    import cv2
    import numpy as np
    return cv2.imdecode(np.fromfile(str(ruta), np.uint8), cv2.IMREAD_COLOR)


def ocr(raiz: Path, salida: Path, perfil: str) -> None:
    from legereocr import Legere
    banco = json.loads((raiz / "verdad.json").read_text(encoding="utf8"))
    out = json.loads(salida.read_text(encoding="utf8")) if salida.exists() else {}
    with Legere(perfil=perfil) as leg:
        for i, e in enumerate(banco):
            if e["id"] in out:
                continue
            img = _leer_img(raiz / e["archivo"])
            lineas = leg._ocr_recorte_grafico(img)
            out[e["id"]] = {"ancho": img.shape[1], "alto": img.shape[0], "lineas": [
                {"texto": ln.texto, "caja": [float(c) for c in ln.caja],
                 "palabras": [{"texto": w.texto, "caja": [float(c) for c in w.caja]} for w in (ln.palabras or [])]}
                for ln in lineas]}
            if i % 25 == 0:
                print(i, flush=True)
                salida.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
    salida.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
    print("listo", len(out))


def medir(raiz: Path, ocr_ruta: Path, json_sal: Path | None, paddle: Path | None) -> None:
    import numpy as np
    import puntuar as P
    from medir_f2 import escalar
    from legereocr.graficos import leer_grafico
    banco = json.loads((raiz / "verdad.json").read_text(encoding="utf8"))
    oc = json.loads(ocr_ruta.read_text(encoding="utf8"))
    pad = json.loads(paddle.read_text(encoding="utf8")) if paddle and paddle.exists() else {}
    filas = []
    for e in banco:
        img = _leer_img(raiz / e["archivo"])
        t0 = time.perf_counter()
        g = leer_grafico(img, escalar(oc[e["id"]], img))
        seg = time.perf_counter() - t0
        ver = [tuple(c) for c in e["tabla"]]
        f = {"id": e["id"], "tipo": e["tipo"], "tipo_leido": g.tipo, "escala": g.escala, "seg": seg,
             "origenes": sorted({v.origen for v in g.valores}), "origenes_ok": sorted({v.origen for v in g.valores if not v.dudoso}), "n_ok": len(g.tabla()), "n_todo": len(g.tabla(True)), "conf": g.confianza, "avisos": g.avisos, "n_ver": len(ver),
             "f2": P.puntuar_grafico([tuple(c) for c in g.tabla()], ver),
             "f2_todo": P.puntuar_grafico([tuple(c) for c in g.tabla(True)], ver)}
        if e["id"] in pad:
            import medir as M
            pt = [tuple(c) for c in M.parsear_markdown(pad[e["id"]]["texto"])]
            f["paddle"] = P.puntuar_grafico(pt, ver)
            f["paddle_escala"] = P.puntuar_grafico(M.mejor_escala(pt, ver), ver)
            f["paddle_s"] = pad[e["id"]]["segundos"]
        filas.append(f)
    out = {}

    def corte(nombre, filtro, mets=("f2", "f2_todo", "paddle", "paddle_escala")):
        fs = [f for f in filas if filtro(f)]
        out[nombre] = {}
        for m in mets:
            sub = [f for f in fs if m in f]
            if not sub:
                continue
            r = P.agregar([f[m] for f in sub])
            _, lo, hi = P.ic95([f[m]["rms_f1"] for f in sub])
            out[nombre][m] = {**r, "rms_ic": [round(lo, 3), round(hi, 3)]}
            print(f"{nombre:18s} {m:14s} n={r['n']:3d} RMS-F1={r['rms_f1']:.3f} IC95=({lo:.3f}, {hi:.3f}) "
                  f"ok90={r['pct_ok90']:.1f}% inventado={r['pct_inventado']:.1f}%")

    corte("todos", lambda f: True)
    for t in ("barras_v", "barras_h", "sectores"):
        corte(t, lambda f, t=t: f["tipo"] == t)
    corte("con impresos", lambda f: "impreso" in f["origenes"])
    corte("sin impresos", lambda f: "impreso" not in f["origenes"])
    corte("sin salida", lambda f: not f["origenes"], ("f2",))
    sub = [f for f in filas if "paddle" in f]
    if sub:
        for met in ("f2", "f2_todo"):
            m, lo, hi = P.ic95_dif([f[met]["rms_f1"] for f in sub], [f["paddle"]["rms_f1"] for f in sub])
            print(f"pareado n={len(sub)}: {met} - paddle = {m:+.3f} IC95 [{lo:+.3f}, {hi:+.3f}]")
            out[f"dif_{met}_paddle"] = [round(m, 3), round(lo, 3), round(hi, 3)]
        out["paddle_s_mediana"] = float(np.median([f["paddle_s"] for f in sub]))
        corte("pareada (n del Paddle)", lambda f: "paddle" in f)
    segs = [f["seg"] for f in filas]
    out["segundos"] = {"mediana": float(np.median(segs)), "p95": float(np.percentile(segs, 95))}
    ok = sum((f["tipo_leido"].startswith("barras") and f["tipo"].startswith("barras"))
             or (f["tipo_leido"] == "sectores" and f["tipo"] == "sectores") for f in filas)
    out["tipo_ok"] = [ok, len(filas)]
    print(f"tiempo por gráfico: mediana {out['segundos']['mediana']:.3f} s, p95 {out['segundos']['p95']:.3f} s; "
          f"tipo leído correcto {ok}/{len(filas)}")
    if json_sal:
        json_sal.write_text(json.dumps({"resumen": out, "filas": filas}, ensure_ascii=False, indent=1),
                            encoding="utf8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=("preparar", "ocr", "medir"))
    ap.add_argument("--raiz", required=True)
    ap.add_argument("--ocr", default=str(AQUI / "cache" / "ocr_chartqa.json"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--paddle", default=None)
    ap.add_argument("--perfil", default="auto")
    a = ap.parse_args()
    raiz = Path(a.raiz)
    if a.orden == "preparar":
        preparar(raiz)
    elif a.orden == "ocr":
        ocr(raiz, Path(a.ocr), a.perfil)
    else:
        medir(raiz, Path(a.ocr), Path(a.json) if a.json else None, Path(a.paddle) if a.paddle else None)


if __name__ == "__main__":
    main()

"""G4: tablas pareadas Legere (F2 / modelo / híbrido) frente a Paddle nativo y al techo, y afinado de la puerta.

    python -I benchmark/graficos/g4_medir.py tabla --conjunto s50001 [--puerta 1,0,0.5] [--umbral 0.0]
    python -I benchmark/graficos/g4_medir.py afinar            # rejilla de puertas y umbrales en AJUSTE (sintético)
    python -I benchmark/graficos/g4_medir.py todo [--json sal.json]

Entradas en ``cache/``: ``f2_*.json`` (filas de ``medir_f2.py``/``real_chartqa.py`` con ``f2``, ``n_ok``, ``n_todo``,
``conf``, ``tipo_leido``, ``seg``), ``g4_*.json`` (salida de ``g4_correr.py``) y ``paddle_g4_*.json`` (salida de
``paddle_chart2table.py``; id -> {texto, segundos}). La partición del sintético es fija por posición en ``verdad.json``:
pares = AJUSTE, impares = PRUEBA. IC95 por bootstrap pareado sobre los gráficos.

Métricas: RMS-F1 de ``puntuar.py`` (claves categoría y serie comparadas por texto); en LÍNEAS de PlotQA real, donde la
verdad etiqueta las categorías por índice, además
  * POSICIONAL (generosa): fila r = índice r, columna j = j-ésima serie de la verdad (ignora los nombres);
  * ESTRICTA: fila r = índice r, la serie con el nombre que el modelo escribió (debe coincidir con la verdad; una
    serie única sin nombre en la cabecera es neutra), y se cuentan celdas dentro del 5 % y la forma exacta (mismo
    número de filas y de series).
El techo es el oráculo que elige, por gráfico y con la verdad, lo mejor entre F2 y el modelo.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI))
import puntuar as P  # noqa: E402

from legereocr.graficos.chart2table import celdas_de_texto  # noqa: E402
from legereocr.graficos.hibrido import PUERTA_F2, UMBRAL_MODELO, f2_basta  # noqa: E402

DESCARGAS = Path(__import__("os").environ.get("LEGERE_DESCARGAS", ""))
CONJUNTOS = {
    # nombre: (banco, filas f2, modelo, paddle)
    "s50001": ("banco_s50001", "f2_s50001", "g4_s50001", "paddle_g4_s50001"),
    "plotqa_b": ("plotqa_v/banco/barras", "f2_plotqa_b", "g4_plotqa_b", "paddle_g4_plotqa_b"),
    "plotqa_l": ("plotqa_v/banco/lineas", "f2_plotqa_l", "g4_plotqa_l", "paddle_g4_plotqa_l"),
    "val": ("chartqa_f2_val/ChartQA Dataset/val", "f2_val", "g4_val", "paddle_g4_val"),
}


def ruta_banco(rel: str) -> Path:
    return AQUI / rel if rel.startswith("banco_") else DESCARGAS / rel


def cargar_json(nombre: str):
    p = AQUI / "cache" / f"{nombre}.json"
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else {}


def tabla_modelo(texto: str, pc=None, umbral: float = 0.0) -> list[tuple]:
    return [(c.categoria, c.serie, c.valor) for c in celdas_de_texto(texto, pc) if c.p_valor >= umbral]


# --------------------------------------------------------------------------------------------------- líneas
def celdas_posicional(texto: str, ver: list[tuple]) -> list[tuple]:
    """Fila r = índice r; columna j = j-ésima serie de la verdad (cota generosa)."""
    series = list(dict.fromkeys(c[1] for c in ver))
    filas = _filas(texto)
    out = []
    for r, f in enumerate(filas[1:]):
        for j, c in enumerate(f[1:]):
            x = P.parse_numero(c)
            if x is not None and j < len(series):
                out.append((str(r), series[j], x))
    return out


def _filas(texto: str) -> list[list[str]]:
    import re
    fs = [ln.strip().strip("|") for ln in texto.replace("<0x0A>", "\n").splitlines()]
    return [[c.strip() for c in f.split("|")] for f in fs if f.strip() and not re.fullmatch(r"[\s|:\-]+", f)]


def celdas_estricta(texto: str) -> tuple[list[tuple], int, int]:
    """Fila r = índice r; serie = nombre de la cabecera (vacío si hay una sola). Devuelve (celdas, filas, series)."""
    filas = _filas(texto)
    if len(filas) < 2:
        return [], 0, 0
    cab = filas[0]
    out, nfil = [], 0
    for r, f in enumerate(filas[1:]):
        hubo = False
        for j, c in enumerate(f[1:], 1):
            x = P.parse_numero(c)
            if x is not None:
                serie = "" if len(cab) <= 2 else (cab[j] if j < len(cab) else "")
                out.append((str(r), serie, x))
                hubo = True
        nfil += hubo
    nser = max(0, len(cab) - 1)
    return out, nfil, nser


def puntuar_lineas(texto: str, ver: list[tuple]) -> dict:
    series_ver = list(dict.fromkeys(c[1] for c in ver))
    n_ver = len({c[0] for c in ver})
    pos = P.puntuar_grafico(celdas_posicional(texto, ver), ver)
    cel, nfil, nser = celdas_estricta(texto)
    est = P.puntuar_grafico(cel, ver)
    return {"pos": pos, "est": est, "forma_exacta": bool(nfil == n_ver and nser == len(series_ver))}


# --------------------------------------------------------------------------------------------------- filas
def cargar_conjunto(nombre: str, particion: str = "todo", solo_con_modelo: bool = True) -> list[dict]:
    rb, rf, rm, rp = CONJUNTOS[nombre]
    banco = json.loads((ruta_banco(rb) / "verdad.json").read_text(encoding="utf8"))
    pos = {e["id"]: i for i, e in enumerate(banco)}
    ver = {e["id"]: e for e in banco}
    f2 = {f["id"]: f for f in cargar_json(rf).get("filas", [])}
    mod = cargar_json(rm)
    pad = cargar_json(rp)
    filas = []
    for i, m in mod.items():
        if i not in f2 or i not in ver:
            continue
        if nombre == "s50001" and particion != "todo" and (pos[i] % 2 == 0) != (particion == "ajuste"):
            continue
        v = [tuple(c) for c in ver[i]["tabla"]]
        fa = f2[i]
        fila = {"id": i, "tipo": ver[i]["tipo"], "ver": v, "fa": fa, "f2": fa["f2"], "seg_f2": fa["seg"],
                "texto": m["texto"], "pc": m.get("pc"), "seg_m": m["segundos"], "fichas": m.get("fichas"),
                "motivo": m.get("motivo"), "ws": m.get("ws_pico_mb", 0)}
        if i in pad:
            fila["texto_p"] = pad[i]["texto"]
            fila["seg_p"] = pad[i]["segundos"]
        filas.append(fila)
    return filas


def puntuar_modelo(f: dict, umbral: float) -> dict:
    return P.puntuar_grafico(tabla_modelo(f["texto"], f["pc"], umbral), f["ver"])


def hibrido(f: dict, puerta, umbral: float) -> tuple[dict, float, bool]:
    """(resultado, segundos, usó el modelo). Misma lógica que ``legereocr.graficos.hibrido.leer_hibrido``."""
    fa = f["fa"]
    if fa["tipo_leido"] != "desconocido" and f2_basta(fa["n_ok"], fa["n_todo"], fa["conf"], puerta):
        return f["f2"], f["seg_f2"], False
    tm = tabla_modelo(f["texto"], f["pc"], 0.0)
    if not tm:
        return f["f2"], f["seg_f2"] + f["seg_m"], True
    return puntuar_modelo(f, umbral), f["seg_f2"] + f["seg_m"], True


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else 0.0


def fila_resumen(nombre: str, filas: list[dict], puerta, umbral, con_paddle: bool = True) -> dict:
    if not filas:
        return {}
    ag = P.agregar
    h = [hibrido(f, puerta, umbral) for f in filas]
    hib = [x[0] for x in h]
    seg_h = [x[1] for x in h]
    base = [f["f2"]["rms_f1"] for f in filas]
    mod = [puntuar_modelo(f, umbral) for f in filas]
    out = {"n": len(filas),
           "f2": round(ag([f["f2"] for f in filas])["rms_f1"], 3),
           "f2_inv": round(ag([f["f2"] for f in filas])["pct_inventado"], 1),
           "modelo": round(ag(mod)["rms_f1"], 3), "modelo_inv": round(ag(mod)["pct_inventado"], 1),
           "hibrido": round(ag(hib)["rms_f1"], 3), "hibrido_inv": round(ag(hib)["pct_inventado"], 1),
           "hibrido_menos_f2": [round(x, 3) for x in P.ic95_dif([x["rms_f1"] for x in hib], base)],
           "modelo_menos_f2": [round(x, 3) for x in P.ic95_dif([x["rms_f1"] for x in mod], base)],
           "frac_modelo": round(float(np.mean([x[2] for x in h])), 3),
           "techo": round(float(np.mean([max(a, b["rms_f1"]) for a, b in zip(base, mod)])), 3),
           "seg_f2_p50": round(pct([f["seg_f2"] for f in filas], 50), 2),
           "seg_modelo_p50": round(pct([f["seg_m"] for f in filas], 50), 1),
           "seg_modelo_p95": round(pct([f["seg_m"] for f in filas], 95), 1),
           "seg_hib_media": round(float(np.mean(seg_h)), 1), "seg_hib_p50": round(pct(seg_h, 50), 1),
           "seg_hib_p95": round(pct(seg_h, 95), 1),
           "ws_pico_mb": max((f["ws"] for f in filas), default=0)}
    if "orac" in filas[0]["fa"]:
        pass
    orac = [f["fa"].get("oraculo") for f in filas]
    if all(orac):
        out["oraculo_clasico"] = round(ag(orac)["rms_f1"], 3)
    pf = [f for f in filas if "texto_p" in f] if con_paddle else []
    if pf:
        pp = [P.puntuar_grafico(tabla_modelo(f["texto_p"]), f["ver"]) for f in pf]
        hp = [hibrido(f, puerta, umbral) for f in pf]
        out["paddle"] = {"n": len(pf), "rms_f1": round(ag(pp)["rms_f1"], 3), "inv": round(ag(pp)["pct_inventado"], 1),
                         "seg_media": round(float(np.mean([f["seg_p"] for f in pf])), 1),
                         "seg_p50": round(pct([f["seg_p"] for f in pf], 50), 1),
                         "seg_p95": round(pct([f["seg_p"] for f in pf], 95), 1),
                         "legere_hibrido": round(ag([x[0] for x in hp])["rms_f1"], 3),
                         "legere_hibrido_inv": round(ag([x[0] for x in hp])["pct_inventado"], 1),
                         "hibrido_menos_paddle": [round(x, 3) for x in P.ic95_dif(
                             [x[0]["rms_f1"] for x in hp], [x["rms_f1"] for x in pp])],
                         "modelo_menos_paddle": [round(x, 3) for x in P.ic95_dif(
                             [puntuar_modelo(f, umbral)["rms_f1"] for f in pf], [x["rms_f1"] for x in pp])],
                         "f2": round(ag([f["f2"] for f in pf])["rms_f1"], 3),
                         "techo_legere_paddle": round(float(np.mean([max(x[0]["rms_f1"], y["rms_f1"])
                                                                     for x, y in zip(hp, pp)])), 3)}
    return out


def resumen_lineas(filas: list[dict], umbral: float) -> dict:
    """Líneas de PlotQA real: posicional y estricta para el modelo (y Paddle si hay)."""
    out = {}
    for clave, texto in (("modelo", "texto"), ("paddle", "texto_p")):
        fs = [f for f in filas if texto in f]
        if not fs:
            continue
        r = [puntuar_lineas(f[texto], f["ver"]) for f in fs]
        pos = P.agregar([x["pos"] for x in r])
        est = P.agregar([x["est"] for x in r])
        out[clave] = {"n": len(fs), "pos_rms_f1": round(pos["rms_f1"], 3),
                      "pos_ic": [round(v, 3) for v in P.ic95([x["pos"]["rms_f1"] for x in r])[1:]],
                      "pos_ok90": round(pos["pct_ok90"], 1), "pos_inv": round(pos["pct_inventado"], 1),
                      "est_rms_f1": round(est["rms_f1"], 3),
                      "est_ic": [round(v, 3) for v in P.ic95([x["est"]["rms_f1"] for x in r])[1:]],
                      "est_ok90": round(est["pct_ok90"], 1), "est_inv": round(est["pct_inventado"], 1),
                      "est_celdas_5pct": round(100 * float(np.mean([x["est"]["celdas_ok"] for x in r])), 1),
                      "forma_exacta_pct": round(100 * float(np.mean([x["forma_exacta"] for x in r])), 1)}
    return out


# --------------------------------------------------------------------------------------------------- afinar
def rejilla(filas: list[dict]):
    res = []
    for mo in (1, 2, 3, 4):
        for mc in (0.0, 0.5, 0.7, 0.85, 0.9, 0.95):
            for md in (0.0, 0.1, 0.25, 0.5, 1.0):
                hib = [hibrido(f, (mo, mc, md), 0.0) for f in filas]
                r = P.agregar([x[0] for x in hib])
                res.append(((mo, mc, md), r["rms_f1"], r["pct_inventado"], float(np.mean([x[1] for x in hib])),
                            float(np.mean([x[2] for x in hib]))))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=("tabla", "afinar", "todo"))
    ap.add_argument("--conjunto", default="s50001")
    ap.add_argument("--particion", default="todo", choices=("todo", "ajuste", "prueba"))
    ap.add_argument("--puerta", default=",".join(str(x) for x in PUERTA_F2))
    ap.add_argument("--umbral", type=float, default=UMBRAL_MODELO)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    puerta = tuple(float(x) for x in a.puerta.split(","))
    if a.modo == "tabla":
        filas = cargar_conjunto(a.conjunto, a.particion)
        alc = [f for f in filas if f["tipo"] not in ("lineas", "linea")]
        print(json.dumps({"alcance": fila_resumen("a", alc, puerta, a.umbral),
                          "lineas": fila_resumen("l", [f for f in filas if f not in alc], puerta, a.umbral)},
                         ensure_ascii=False, indent=1))
    elif a.modo == "afinar":
        filas = [f for f in cargar_conjunto("s50001", "ajuste") if f["tipo"] != "lineas"]
        for u in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
            m = [puntuar_modelo(f, u) for f in filas]
            print("umbral", u, "modelo", round(P.agregar(m)["rms_f1"], 3), "inv", round(P.agregar(m)["pct_inventado"], 1))
        res = rejilla(filas)
        res.sort(key=lambda x: -x[1])
        for r in res[:12]:
            print(r)
    else:
        out = {}
        for c in CONJUNTOS:
            filas = cargar_conjunto(c)
            if not filas:
                continue
            alc = [f for f in filas if f["tipo"] not in ("lineas", "linea")]
            out[c] = {"alcance": fila_resumen(c, alc, puerta, a.umbral),
                      "lineas": fila_resumen(c, [f for f in filas if f not in alc], puerta, a.umbral)}
            if c == "plotqa_l":
                out[c]["lineas_estrictas"] = resumen_lineas(filas, a.umbral)
        print(json.dumps(out, ensure_ascii=False, indent=1))
        if a.json:
            Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()

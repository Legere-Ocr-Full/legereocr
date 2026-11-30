"""Tabla por banco de F3b: F2, híbrido (F2 y, si sale vacío o dudoso, PP-Chart2Table), modelo solo, techo y Paddle.

    python -I benchmark/graficos/f3b_medir.py --banco CARPETA --filas f2.json --modelo c2t.json \
        [--paddle paddle.json] [--particion todo|ajuste|prueba] [--puerta min_ok,min_conf,max_dudosos] [--afinar]

``--filas``: JSON de ``medir_f2.py --json`` o ``real_chartqa.py medir --json``. ``--modelo``: salida de ``f3b_correr.py``.
Partición fija por posición en ``verdad.json``: pares = AJUSTE, impares = PRUEBA. Puerta del híbrido: F2 se queda si
emite >= min_ok valores no dudosos, su confianza >= min_conf y la fracción de dudosos <= max_dudosos; si no va el modelo.
Techo = para cada gráfico, el mejor de F2 y modelo (elección con la verdad); en el sintético se añade el oráculo
clásico (geometría de la verdad). Segundos = F2 + modelo si se usa (CON CARGA salvo que se diga otra cosa).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import medir as M  # noqa: E402
import puntuar as P  # noqa: E402


def se_queda(f, puerta) -> bool:
    min_ok, min_conf, max_dud = puerta
    tot = f.get("n_todo", f["n_ok"])
    dud = 1 - f["n_ok"] / tot if tot else 1.0
    return f["n_ok"] >= min_ok and f.get("conf", 1.0) >= min_conf and dud <= max_dud


def cargar(a):
    banco = json.loads((Path(a.banco) / "verdad.json").read_text(encoding="utf8"))
    pos = {e["id"]: i for i, e in enumerate(banco)}
    ver = {e["id"]: e for e in banco}
    f2 = {f["id"]: f for f in json.loads(Path(a.filas).read_text(encoding="utf8"))["filas"]}
    mod = json.loads(Path(a.modelo).read_text(encoding="utf8"))
    pad = json.loads(Path(a.paddle).read_text(encoding="utf8")) if a.paddle else {}
    filas = []
    for i, m in mod.items():
        if i not in f2 or i not in ver:
            continue
        if a.particion != "todo" and (pos[i] % 2 == 0) != (a.particion == "ajuste"):
            continue
        v = [tuple(c) for c in ver[i]["tabla"]]
        pt = [tuple(c) for c in M.parsear_markdown(m["texto"].replace("<0x0A>", "\n"))]
        fa = f2[i]
        fila = {"id": i, "tipo": ver[i]["tipo"], "m": P.puntuar_grafico(pt, v), "f2": fa["f2"], "fa": fa,
                "seg_m": m["segundos"], "seg_f2": fa["seg"], "fichas": m.get("fichas")}
        if "oraculo" in fa:
            fila["orac"] = fa["oraculo"]
        if i in pad:
            pp = [tuple(c) for c in M.parsear_markdown(pad[i]["texto"])]
            fila["paddle"] = P.puntuar_grafico(pp, v)
            fila["seg_p"] = pad[i]["segundos"]
        filas.append(fila)
    return filas


def hibrido(filas, puerta):
    quedan = [se_queda({**f["fa"]}, puerta) for f in filas]
    res = [f["f2"] if q else f["m"] for f, q in zip(filas, quedan)]
    seg = [f["seg_f2"] + (0 if q else f["seg_m"]) for f, q in zip(filas, quedan)]
    return res, seg, [not q for q in quedan]


def fila_tabla(nombre, filas, puerta, imprimir=True):
    if not filas:
        return None
    ag = lambda L: P.agregar(L)                                            # noqa: E731
    hib, seg, usa = hibrido(filas, puerta)
    base = [f["f2"]["rms_f1"] for f in filas]
    d = P.ic95_dif([x["rms_f1"] for x in hib], base)
    dm = P.ic95_dif([f["m"]["rms_f1"] for f in filas], base)
    techo = [max(f["f2"]["rms_f1"], f["m"]["rms_f1"]) for f in filas]
    out = {"n": len(filas), "f2": round(ag([f["f2"] for f in filas])["rms_f1"], 3),
           "f2_inv": round(ag([f["f2"] for f in filas])["pct_inventado"], 1),
           "hib": round(ag(hib)["rms_f1"], 3), "hib_inv": round(ag(hib)["pct_inventado"], 1),
           "hib_menos_f2": [round(x, 3) for x in d], "frac_modelo": round(float(np.mean(usa)), 3),
           "hib_seg_media": round(float(np.mean(seg)), 1), "hib_seg_p95": round(float(np.percentile(seg, 95)), 1),
           "modelo": round(ag([f["m"] for f in filas])["rms_f1"], 3),
           "modelo_inv": round(ag([f["m"] for f in filas])["pct_inventado"], 1),
           "modelo_menos_f2": [round(x, 3) for x in dm],
           "modelo_seg_media": round(float(np.mean([f["seg_m"] for f in filas])), 1),
           "modelo_seg_p95": round(float(np.percentile([f["seg_m"] for f in filas], 95)), 1),
           "techo_eleccion": round(float(np.mean(techo)), 3)}
    if all("orac" in f for f in filas):
        out["techo_clasico"] = round(ag([f["orac"] for f in filas])["rms_f1"], 3)
    pf = [f for f in filas if "paddle" in f]
    if pf:
        out["paddle_n"] = len(pf)
        out["paddle"] = round(ag([f["paddle"] for f in pf])["rms_f1"], 3)
        out["paddle_inv"] = round(ag([f["paddle"] for f in pf])["pct_inventado"], 1)
        out["paddle_seg_media"] = round(float(np.mean([f["seg_p"] for f in pf])), 1)
        out["modelo_en_paddle"] = round(ag([f["m"] for f in pf])["rms_f1"], 3)
    if imprimir:
        print(nombre, json.dumps(out, ensure_ascii=False))
    return out


def afinar(filas, objetivo_seg):
    """Rejilla de puertas en AJUSTE: mejor híbrido con segundos medios <= objetivo; desempata por menos inventado."""
    mejor = None
    for mo in (1, 2, 3, 4):
        for mc in (0.0, 0.3, 0.5, 0.7, 0.85):
            for md in (0.0, 0.25, 0.5, 1.0):
                hib, seg, _ = hibrido(filas, (mo, mc, md))
                r = P.agregar(hib)
                if np.mean(seg) <= objetivo_seg and (mejor is None or r["rms_f1"] > mejor[0]):
                    mejor = (r["rms_f1"], (mo, mc, md), float(np.mean(seg)))
    return mejor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--filas", required=True)
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--paddle", default=None)
    ap.add_argument("--particion", default="todo", choices=("todo", "ajuste", "prueba"))
    ap.add_argument("--puerta", default="1,0,1")
    ap.add_argument("--afinar", type=float, default=None, help="segundos medios máximos; imprime la mejor puerta")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    puerta = tuple(float(x) for x in a.puerta.split(","))
    filas = cargar(a)
    alc = [f for f in filas if f["tipo"] != "lineas"]
    fuera = [f for f in filas if f["tipo"] == "lineas"]
    res = {"alcance F2": fila_tabla(f"[{a.particion}] alcance F2", alc, puerta),
           "fuera de alcance (lineas)": fila_tabla(f"[{a.particion}] fuera de alcance", fuera, puerta)}
    for t in sorted({f["tipo"] for f in alc}):
        res[t] = fila_tabla(f"[{a.particion}] {t}", [f for f in alc if f["tipo"] == t], puerta)
    if a.afinar is not None:
        print("mejor puerta", afinar(alc, a.afinar))
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()

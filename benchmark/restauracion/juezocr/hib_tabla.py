r"""Tabla por imagen para el modo híbrido (L0 + juez OCR solo donde paga): UNA vez por imagen se calculan los puntajes del juez (4 y 8
iteraciones) y el CER de todas las salidas candidatas (crudo, L0 de ``aplicar``, L0 con el núcleo del juez a 6/8 its, ganador del juez
a 8 its y segundo), más las señales de enrutado (tipo, aniso, fz, trayectoria). Las reglas del híbrido se simulan después sin volver a
correr el modelo (``hib_reglas.py``). JSONL reanudable.
Uso (bajo tope): python -I -X utf8 hib_tabla.py --banco B/banco.json --salida t.jsonl [--conjunto prueba] [--conds a,b] [--max N]"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or AQUI.parents[2])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI.parent / "fotometria"))
import cadenas  # noqa: E402
from legereocr.pre import deconvolucion as D, desenfoque as DS, juez_ocr as J  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--conjunto", default="")
    ap.add_argument("--conds", default="")
    ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    items = json.loads(a.banco.read_text(encoding="utf-8"))
    if a.conjunto:
        items = [i for i in items if i["conjunto"] == a.conjunto]
    if a.conds:
        items = [i for i in items if i["cond"] in set(a.conds.split(","))]
    if a.max:
        items = items[:a.max]
    hechos = set()
    if a.salida.exists():
        hechos = {json.loads(l)["id"] for l in a.salida.read_text(encoding="utf-8").splitlines() if l.strip()}
    lector = cadenas.Lector(pre=False)
    detector, reconocedor = lector.legere._asegurar_motores()[:2]
    os.environ["LEGERE_DESENFOQUE"] = "0"

    def leer(out, gt):
        r = lector.leer(out, gt)
        return {"cer": r["cer"], "dist": r["dist"], "n": r["n"], "conf": r["conf"], "sumconf": r["sumconf"]}

    with a.salida.open("a", encoding="utf-8") as fh:
        for it in items:
            if it["id"] in hechos:
                continue
            g = cv2.imdecode(np.fromfile(it["img"], np.uint8), cv2.IMREAD_GRAYSCALE)
            reg = {"id": it["id"], "cond": it["cond"], "base": it["base"], "conjunto": it["conjunto"]}
            try:
                f = min(1.0, D.LADO_TRABAJO / max(g.shape))
                gt_ = g if f >= 1.0 else cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
                wt = D.a_w(gt_)
                c = D.compuerta(wt, gt_)
                reg["compuerta"] = {k: c.get(k) for k in ("propia", "calibrada", "abre", "sigma_borde", "anisotropia", "medios", "motivo")}
                out = {"crudo": leer(g, it["gt"])}
                t0 = time.perf_counter()
                o, info = DS.aplicar(g)
                reg["seg_l0"] = round(time.perf_counter() - t0, 2)
                reg["l0_info"] = info
                out["l0"] = leer(o, it["gt"]) if o is not g else out["crudo"]
                # --- juez (idéntico a D._deconvolver_juez, pero exponiendo los puntajes) ---
                t0 = time.perf_counter()
                juez = J.JuezOCR(detector, reconocedor, gt_, D.sigma_borde(wt), k_tramos=D.K_TRAMOS_JUEZ, ancho_seg=D.ANCHO_SEG_JUEZ)
                diag = dict(c)
                cands = D.candidatos_juez(gt_, wt, diag)
                try:
                    _k0, pinfo = DS.estimar_psf(gt_, 1.0)
                except Exception:                                                     # noqa: BLE001
                    pinfo = {}
                reg["psf_info"] = pinfo
                if D.TRAYECTORIA_JUEZ and c.get("anisotropia", 1.0) <= D.ANISOTROPIA_TRAYECTORIA and "mov_largo" in pinfo:
                    par, kt, _dt = J.buscar_trayectoria(juez, max(float(pinfo["mov_largo"]) - 1.6, 3.0), float(pinfo["mov_ang"]), its=D.ITS_JUEZ)
                    cands["traj"] = kt
                    reg["trayectoria"] = list(par)
                reg["seg_traj"] = round(time.perf_counter() - t0, 2)
                nombre, k, _dj = J.elegir_psf(juez, cands, refinar=True, its=D.ITS_JUEZ)
                reg["seg_juez"] = round(time.perf_counter() - t0, 2)
                reg["ganador"] = nombre
                reg["tramos"] = len(juez.tramos)
                p4 = {n: J.agregar(v) for n, v in juez.cache.items()}
                reg["p4"] = {n: round(v, 1) for n, v in p4.items()}
                rest = [n for n in cands if n not in (nombre, "l0")]
                segundo = max(rest, key=lambda n: p4.get(n, 0.0)) if rest else None
                reg["segundo"] = segundo
                # puntajes a 8 its (cache nueva)
                juez.cache = {}
                n8 = {"crudo": None}
                if "l0" in cands:
                    n8["l0"] = cands["l0"]
                if nombre is not None and nombre != "l0":
                    n8["w"] = k
                t1 = time.perf_counter()
                r8 = juez.puntuar_nucleos(n8, D.ITS_FINAL_JUEZ)
                reg["seg_p8"] = round(time.perf_counter() - t1, 2)
                reg["p8"] = {n: round(J.agregar(v), 1) for n, v in r8.items()}
                # --- salidas ---
                t1 = time.perf_counter()
                if "l0" in cands:
                    kf = D._escalar_k(cands["l0"], f)
                    s8 = time.perf_counter()
                    o8 = DS.deconvolucionar(g, kf, iteraciones=8)
                    reg["seg_l0_final8"] = round(time.perf_counter() - s8, 2)
                    out["l0k8"] = leer(o8, it["gt"])
                if nombre is not None:
                    out["jwin8"] = out["l0k8"] if nombre == "l0" and "l0k8" in out else leer(
                        DS.deconvolucionar(g, D._escalar_k(k, f), iteraciones=8), it["gt"])
                reg["cer"] = out
                reg["seg_salidas"] = round(time.perf_counter() - t1, 2)
            except Exception as e:                                                    # noqa: BLE001
                reg["error"] = type(e).__name__ + str(e)[:120]
            fh.write(json.dumps(reg, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            print(it["id"], reg.get("error", ""), flush=True)


if __name__ == "__main__":
    main()

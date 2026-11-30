r"""Comparación PAREADA en un solo proceso de variantes de concurrencia/lote del reconocedor (mejora-reccon).

  python -I -X utf8 benchmark/velocidad/pareado_reccon.py LISTA.json SALIDA.json --variantes c1,c3,c4b16 \
         [--pasadas 3] [--modo seq|lote] [--workers 3 --intra 3] [--afinidad 0x5555]

Variante = ``c<K>`` (``Perfil.rec_conc`` = K) con ``b<B>`` opcional (tamaño de lote del rec). La primera es la base.
Cada imagen (modo ``seq``: una página por llamada a ``analizar``) o cada pasada (modo ``lote``: ``analizar_lote``) se
mide con TODAS las variantes seguidas, en orden alterno (A-B-B-A) y sobre la misma sesión caliente, así la carga ajena del
servidor afecta casi igual a todas. Informa razón de reloj y de CPU (media geométrica, IC95 bootstrap pareado) y cuántas
páginas dan texto idéntico a la base (hash de texto + cajas + confianza por página).
LISTA = lista de rutas de ``benchmark/comparativa/preparar_muestra.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from perfil_etapas import cargar_trabajo, fijar_afinidad, limpiar_entorno  # noqa: E402


def analizar_variante(v: str) -> tuple[int, int]:
    m = re.fullmatch(r"c(\d+)(?:b(\d+))?", v)
    if not m:
        raise SystemExit(f"variante invalida: {v}")
    return int(m.group(1)), int(m.group(2) or 0)


def aplicar(lg, v: str, lote_base: int) -> None:
    conc, lote = analizar_variante(v)
    lg.perfil.rec_conc = conc
    lg._asegurar_motores()[1]._lote = lote or lote_base


def huella(doc) -> list[str]:
    out = []
    for p in doc.paginas:
        h = hashlib.sha256()
        for ln in p.lineas:
            h.update(repr((ln.texto, tuple(round(c, 2) for c in ln.caja), round(ln.confianza, 5), ln.orden)).encode())
        out.append(h.hexdigest()[:16])
    return out


def ic95(razones: list[float], n_boot: int = 2000) -> tuple[float, float, float]:
    ls = [math.log(r) for r in razones]
    rnd = random.Random(1)
    medias = sorted(sum(rnd.choice(ls) for _ in ls) / len(ls) for _ in range(n_boot))
    return math.exp(sum(ls) / len(ls)), math.exp(medias[int(0.025 * n_boot)]), math.exp(medias[int(0.975 * n_boot)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("lista")
    ap.add_argument("salida")
    ap.add_argument("--variantes", required=True)
    ap.add_argument("--pasadas", type=int, default=3)
    ap.add_argument("--modo", choices=["seq", "lote"], default="seq")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--intra", type=int, default=3)
    ap.add_argument("--perfil", default="equilibrado")
    ap.add_argument("--afinidad", default="0x5555")
    ap.add_argument("--env", default="")
    ap.add_argument("--limite", type=int, default=0)
    a = ap.parse_args()
    fijar_afinidad(a.afinidad)
    limpiar_entorno(a.workers, a.intra, "", dict(p.split("=", 1) for p in a.env.split(";") if p))
    sys.path.insert(0, str(RAIZ))
    import legereocr
    from legereocr import Legere
    assert Path(legereocr.__file__).resolve().is_relative_to(RAIZ), "el paquete no es el del worktree"
    kw = {"perfil": a.perfil}
    if os.environ.get("LEGERE_MODELOS"):
        kw["modelos_dir"] = os.environ["LEGERE_MODELOS"]
    lg = Legere(**kw)
    rutas = cargar_trabajo(a.lista, a.limite)
    variantes = a.variantes.split(",")
    lote_base = lg._asegurar_motores()[1]._lote
    print("workers", lg.perfil.workers, "intra", lg.perfil.intra_op, "lote", lote_base, flush=True)
    for v in variantes:                                  # calentamiento de cada forma
        aplicar(lg, v, lote_base)
        lg.analizar(rutas[0])
    reg = []                                             # (pasada, unidad, variante, reloj, cpu, huellas)

    def medir(v, pasada, unidad, rs):
        aplicar(lg, v, lote_base)
        c0, t0 = time.process_time(), time.perf_counter()
        if a.modo == "seq":
            doc = lg.analizar(rs[0])
            hs = huella(doc)
            n = len(doc.paginas)
        else:
            res = lg.analizar_lote(rs)
            hs = [h for r in res if r.documento is not None for h in huella(r.documento)]
            n = len(hs)
        reg.append({"pasada": pasada, "unidad": unidad, "variante": v, "reloj": time.perf_counter() - t0,
                    "cpu": time.process_time() - c0, "n": n, "huellas": hs})

    for pasada in range(a.pasadas):
        unidades = [(i, [r]) for i, r in enumerate(rutas)] if a.modo == "seq" else [(0, rutas)]
        for i, rs in unidades:
            orden = variantes if (pasada + i) % 2 == 0 else list(reversed(variantes))
            for v in orden:
                medir(v, pasada, i, rs)
        print("pasada", pasada, "ok", flush=True)
    lg.cerrar()
    Path(a.salida).write_text(json.dumps({"args": vars(a), "reg": reg}), encoding="utf-8")
    base = variantes[0]
    por = {}
    for r in reg:
        por.setdefault((r["pasada"], r["unidad"]), {})[r["variante"]] = r
    print(f"\n{'variante':10s} {'reloj x base (IC95)':26s} {'CPU x base (IC95)':26s} texto igual")
    for v in variantes:
        rr = [d[v]["reloj"] / d[base]["reloj"] for d in por.values()]
        rc = [d[v]["cpu"] / d[base]["cpu"] for d in por.values()]
        igual = sum(d[v]["huellas"] == d[base]["huellas"] for d in por.values())
        m1, l1, h1 = ic95(rr)
        m2, l2, h2 = ic95(rc)
        print(f"{v:10s} {m1:.3f} ({l1:.3f}-{h1:.3f})".ljust(38) + f"{m2:.3f} ({l2:.3f}-{h2:.3f})".ljust(28) + f"{igual}/{len(por)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

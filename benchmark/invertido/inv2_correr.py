"""A/B INTERCALADO de VARIAS variantes en un proceso (segunda vuelta de la regla continua).

  python -I benchmark/invertido/inv2_correr.py TRABAJO.json PREFIJO "base=LEGERE_REGLA_CONTINUA=0" "h2=LEGERE_EXP_RC=h2" ...
         [--limite N] [--pares] [--impares]

La primera variante es la base ("antes"). Por cada otra variante escribe PREFIJO.<nombre>.jsonl con el formato de
``verif_correr.py`` ({clave, banco, antes, despues}), asi ``verif_puntuar.py`` se usa tal cual. Una variante con valor
vacio ("v0=") corre con el defecto del codigo. Reanudable. Tiempos CON CARGA: solo relativos.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trabajo", type=Path)
    ap.add_argument("prefijo", type=Path)
    ap.add_argument("variantes", nargs="+", help="nombre=K=V;K2=V2 (la primera es la base)")
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--pares", action="store_true", help="solo posiciones pares de la lista")
    ap.add_argument("--impares", action="store_true", help="solo posiciones impares de la lista")
    ap.add_argument("--perfil", default="auto")
    ap.add_argument("--rapido", action="store_true",
                    help="corre el pipeline solo con la base y repite una variante solo en las paginas donde SU ajuste_vertical "
                         "da otro recorte que el de la base en algun renglon (el resto de la pagina es identico por construccion)")
    ap.add_argument("--paquete", type=Path, default=None, help="raiz del arbol de legereocr a medir")
    a = ap.parse_args()
    permitidas = ("LEGERE_MODELOS", "LEGERE_MODELOS_DIR")
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in permitidas]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    var = {}
    for v in a.variantes:
        nombre, _, resto = v.partition("=")
        var[nombre] = dict(p.split("=", 1) for p in resto.split(";") if p)
    nombres = list(var)
    base = nombres[0]
    todas = {k for v in var.values() for k in v}
    if a.paquete:
        sys.path.insert(0, str(a.paquete.resolve()))
    import legereocr
    import legereocr.api as api_mod
    import legereocr.motores.vistas as vistas_mod
    from legereocr import Legere
    print("paquete:", Path(legereocr.__file__).parent, flush=True)
    acum = {"t": 0.0, "n": 0}
    orig = api_mod.ajustar_vertical

    def medido(*args, **kw):
        t = time.perf_counter()
        try:
            return orig(*args, **kw)
        finally:
            acum["t"] += time.perf_counter() - t
            acum["n"] += 1
    difiere: dict[str, bool] = {}
    var_ref = {"actual": nombres[0]}

    def aplicar(nombre, rc):
        for k in todas:
            os.environ.pop(k, None)
        os.environ.update(var[nombre])
        try:
            return orig(rc)
        finally:
            for k in todas:
                os.environ.pop(k, None)

    def evaluador(rc, *args, **kw):
        t = time.perf_counter()
        sal = {n: aplicar(n, rc) for n in nombres}
        acum["t"] += time.perf_counter() - t
        acum["n"] += 1
        for n in nombres[1:]:
            if sal[n].shape != sal[base].shape or not np.array_equal(sal[n], sal[base]):
                difiere[n] = True
        return sal[var_ref["actual"]]
    api_mod.ajustar_vertical = evaluador if a.rapido else medido
    vistas_mod.ajustar_vertical = evaluador if a.rapido else medido

    trabajo = json.loads(a.trabajo.read_text(encoding="utf-8"))
    if a.pares:
        trabajo = trabajo[0::2]
    if a.impares:
        trabajo = trabajo[1::2]
    if a.limite:
        trabajo = trabajo[: a.limite]
    destinos = {n: Path(f"{a.prefijo}.{n}.jsonl") for n in nombres[1:]}
    hechas = None
    for d in destinos.values():
        c = set()
        if d.exists():
            for ln in d.read_text(encoding="utf-8").splitlines():
                try:
                    c.add(json.loads(ln)["clave"])
                except (json.JSONDecodeError, KeyError):
                    pass
        hechas = c if hechas is None else hechas & c
    hechas = hechas or set()
    kw = {"perfil": a.perfil}
    if os.environ.get("LEGERE_MODELOS"):
        kw["modelos_dir"] = os.environ["LEGERE_MODELOS"]
    lg = Legere(**kw)
    pend = [t for t in trabajo if t["clave"] not in hechas]
    if pend:
        lg.analizar(pend[0]["ruta"], paginas=slice(pend[0].get("pagina", 0), pend[0].get("pagina", 0) + 1))
    def correr(it, v):
        for k in todas:
            os.environ.pop(k, None)
        os.environ.update(var[v])
        var_ref["actual"] = v
        acum["t"], acum["n"] = 0.0, 0
        t = time.perf_counter()
        try:
            pag = (lg.analizar(it["ruta"], paginas=slice(it["pagina"], it["pagina"] + 1)) if "pagina" in it
                   else lg.analizar(it["ruta"])).paginas[0]
            r = {"ancho": pag.ancho, "alto": pag.alto,
                 "lineas": [{"t": ln.texto, "c": round(float(ln.confianza), 4),
                             "b": [round(float(x), 1) for x in ln.caja]} for ln in pag.lineas if ln.texto]}
        except Exception as exc:  # noqa: BLE001
            r = {"error": f"{type(exc).__name__}: {exc}"}
        r["ms"] = round((time.perf_counter() - t) * 1000, 1)
        r["ms_ajuste"] = round(acum["t"] * 1000, 2)
        r["n_ajuste"] = acum["n"]
        for k in todas:
            os.environ.pop(k, None)
        return r

    fh = {n: d.open("a", encoding="utf-8") for n, d in destinos.items()}
    for i, it in enumerate(pend):
        res = {}
        difiere.clear()
        orden = nombres[i % len(nombres):] + nombres[:i % len(nombres)]
        if a.rapido:
            orden = [base]
        for v in orden:
            res[v] = correr(it, v)
        if a.rapido:
            for v in nombres[1:]:
                res[v] = correr(it, v) if difiere.get(v) else dict(res[base], ms=0.0, ms_ajuste=0.0, igual_a_base=True)
        for k in todas:
            os.environ.pop(k, None)
        for n in nombres[1:]:
            fh[n].write(json.dumps({"clave": it["clave"], "banco": it.get("banco", ""), "antes": res[base],
                                    "despues": res[n]}, ensure_ascii=False) + "\n")
            fh[n].flush()
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(pend)}", flush=True)
    print("fin", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())


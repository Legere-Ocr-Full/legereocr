"""A/B INTERCALADO en un solo proceso: defecto de la rama frente a una variante de entorno, mismas paginas.

  python -I benchmark/invertido/verif_correr.py TRABAJO.json SALIDA.jsonl [--env LEGERE_REGLA_CONTINUA=0] [--limite N]
         [--paquete DIR]

Por pagina corre las dos variantes (el orden se alterna para repartir el sesgo de cache/carga) y guarda, por variante,
las lineas (texto, confianza, caja), el tiempo de pagina y el tiempo gastado en ``ajustar_vertical`` (envoltura de
medicion, mismo codigo). Reanudable por clave. Los tiempos se toman CON CARGA (máquina compartida): solo valen en relativo.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trabajo", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--env", default="LEGERE_REGLA_CONTINUA=0", help="K=V;K2=V2 de la variante 'antes'")
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--paquete", type=Path, default=None)
    ap.add_argument("--perfil", default="auto")
    a = ap.parse_args()
    permitidas = ("LEGERE_MODELOS", "LEGERE_MODELOS_DIR")
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in permitidas]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    antes = dict(p.split("=", 1) for p in a.env.split(";") if p)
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
    api_mod.ajustar_vertical = medido
    vistas_mod.ajustar_vertical = medido

    trabajo = json.loads(a.trabajo.read_text(encoding="utf-8"))
    if a.limite:
        trabajo = trabajo[: a.limite]
    hechas = set()
    if a.salida.exists():
        for ln in a.salida.read_text(encoding="utf-8").splitlines():
            try:
                hechas.add(json.loads(ln)["clave"])
            except (json.JSONDecodeError, KeyError):
                pass
    kw = {"perfil": a.perfil}
    if os.environ.get("LEGERE_MODELOS"):
        kw["modelos_dir"] = os.environ["LEGERE_MODELOS"]
    lg = Legere(**kw)
    pend = [t for t in trabajo if t["clave"] not in hechas]
    if pend:
        lg.analizar(pend[0]["ruta"], paginas=slice(pend[0].get("pagina", 0), pend[0].get("pagina", 0) + 1))  # calentamiento
    with a.salida.open("a", encoding="utf-8") as fh:
        for i, it in enumerate(pend):
            reg = {"clave": it["clave"], "banco": it.get("banco", "")}
            orden = ("antes", "despues") if i % 2 == 0 else ("despues", "antes")
            for v in orden:
                for k in antes:
                    if v == "antes":
                        os.environ[k] = antes[k]
                    else:
                        os.environ.pop(k, None)
                acum["t"], acum["n"] = 0.0, 0
                t = time.perf_counter()
                try:
                    pag = (lg.analizar(it["ruta"], paginas=slice(it["pagina"], it["pagina"] + 1)) if "pagina" in it
                           else lg.analizar(it["ruta"])).paginas[0]
                    reg[v] = {"ancho": pag.ancho, "alto": pag.alto,
                              "lineas": [{"t": ln.texto, "c": round(float(ln.confianza), 4),
                                          "b": [round(float(x), 1) for x in ln.caja]} for ln in pag.lineas if ln.texto]}
                except Exception as exc:  # noqa: BLE001
                    reg[v] = {"error": f"{type(exc).__name__}: {exc}"}
                reg[v]["ms"] = round((time.perf_counter() - t) * 1000, 1)
                reg[v]["ms_ajuste"] = round(acum["t"] * 1000, 2)
                reg[v]["n_ajuste"] = acum["n"]
            for k in antes:
                os.environ.pop(k, None)
            fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
            fh.flush()
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(pend)}", flush=True)
    print("fin", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

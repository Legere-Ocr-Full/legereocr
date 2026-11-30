r"""Verificación independiente del rescate fotométrico: costo en páginas reales (SOLO conteos y tiempos; textos a un JSONL externo).

Corre cada página escaneada del corpus (solo lectura) con el rescate encendido y apagado, INTERCALADO (pares impares
empiezan apagado), en el mismo proceso. No imprime nombres ni contenido.
  python -I verif_costo_real.py --codigo <raiz del código> --raiz <corpus> --salida <jsonl> [--n 150] [--semilla 95001]
        [--extra-disparadas 40]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--codigo", type=Path, required=True)
ap.add_argument("--raiz", type=Path, required=True)
ap.add_argument("--salida", type=Path, required=True)
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--semilla", type=int, default=95001)
ap.add_argument("--solo-indices", default="")      # lista de "i" (posición en el catálogo) a correr
ap.add_argument("--catalogo", type=Path, default=None)
ap.add_argument("--modo", choices=["ab", "on"], default="ab", help="ab: intercala apagado/encendido; on: solo encendido")
ap.add_argument("--completo", action="store_true", help="E0: lee las 5 recetas aunque la página no rinda (sin corte temprano)")
ap.add_argument("--parche", action="append", default=[], help="modulo.atributo=valor (constante numerica) aplicado tras importar, p. ej. legereocr.pre.rescate.LADO_SONDEO=1280")
ap.add_argument("--env", action="append", default=[], help="K=V aplicado al encendido (variante a medir)")
a = ap.parse_args()
sys.path.insert(0, str(a.codigo))
for k in [k for k in os.environ if k.startswith("LEGERE_") and k != "LEGERE_MODELOS"]:
    del os.environ[k]
os.environ["LEGERE_ARENA"] = "0"
for kv in a.env:
    k, v = kv.split("=", 1)
    os.environ[k] = v
import legereocr  # noqa: E402
from legereocr import Legere  # noqa: E402
from legereocr.ingesta import iterar_paginas  # noqa: E402

if a.completo:
    from legereocr.pre import rescate as _r
    _r.CANDIDATAS_SIN_EXITO = 99
import importlib  # noqa: E402
for pa in a.parche:
    ruta, val = pa.split("=", 1)
    mod, attr = ruta.rsplit(".", 1)
    setattr(importlib.import_module(mod), attr, type(getattr(importlib.import_module(mod), attr))(val) if not isinstance(getattr(importlib.import_module(mod), attr), bool) else val == "1")
assert Path(legereocr.__file__).resolve().is_relative_to(a.codigo.resolve()), "no corre el código pedido"


def catalogo():
    """[(archivo, indice_pagina)] de páginas NO nativas, en orden estable."""
    cat = []
    for f in sorted(a.raiz.rglob("*")):
        if not f.is_file():
            continue
        s = f.suffix.lower()
        try:
            if s in (".pdf", ".jpg", ".jpeg", ".png"):
                for i, p in enumerate(iterar_paginas(f)):
                    if p.texto_nativo is None:
                        cat.append((str(f), i))
        except Exception:                      # noqa: BLE001
            continue
    return cat


def cruda(f, i):
    for j, p in enumerate(iterar_paginas(f)):
        if j == i:
            return p


cat = catalogo()
if a.solo_indices:
    idx = [int(x) for x in a.solo_indices.split(",")]
else:
    idx = sorted(random.Random(a.semilla).sample(range(len(cat)), min(a.n, len(cat))))
print("catalogo", len(cat), "elegidas", len(idx), flush=True)
hechos = set()
if a.salida.exists():
    hechos = {json.loads(l)["i"] for l in a.salida.read_text(encoding="utf-8").splitlines() if l.strip()}
leg = Legere(perfil="auto", modelos_dir=os.environ.get("LEGERE_MODELOS"))


def una(f, i, on):
    os.environ["LEGERE_FOTOMETRIA_RESCATE"] = "1" if on else "0"
    os.environ["LEGERE_RESCATE_VARIANTE"] = os.environ.get("LEGERE_RESCATE_VARIANTE", "")
    c = cruda(f, i)
    t = time.perf_counter()
    pag, _ = leg._procesar_pagina(c, devolver_imagen=True)
    seg = time.perf_counter() - t
    d = pag.diagnostico
    txt = "\n".join(l.texto for l in pag.lineas if l.texto)
    return seg, txt, {k: d.get(k) for k in ("rescate_intentado", "rescate_receta", "rescate_lecturas", "rescate_puntaje_previo",
                                           "contraste_tinta", "oscura", "tinta_tenue", "iluminacion_desigual",
                                           "prop_conf_baja", "nivel2_intentado", "nivel2_gano", "rescate_motivo", "rescate_puntajes", "orientacion_grados", "error",
                                           "sombra", "brillo_medio", "bajo_contraste", "lavada", "rescate_masas", "rescate_masa_base",
                                           "rescate_masa_primera", "rescate_ms_sondeo", "rescate_sondeadas")}


with a.salida.open("a", encoding="utf-8") as fh:
    for k, i in enumerate(idx):
        if i in hechos:
            continue
        f, pg = cat[i]
        orden = ([True, False] if k % 2 == 0 else [False, True]) if a.modo == "ab" else [True]
        res = {}
        for on in orden:
            try:
                res[on] = una(f, pg, on)
            except Exception as e:                  # noqa: BLE001
                res[on] = (0.0, "", {"error": type(e).__name__})
        off = res.get(False, (0.0, "", {}))
        fh.write(json.dumps({"i": i, "seg_on": round(res[True][0], 2), "seg_off": round(off[0], 2),
                             "txt_on": res[True][1], "txt_off": off[1], "d_on": res[True][2], "d_off": off[2]},
                            ensure_ascii=False) + "\n")
        fh.flush()
        print(k, i, round(res[True][0], 1), round(off[0], 1), flush=True)

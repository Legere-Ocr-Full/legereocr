"""Mide el idioma automático por página sobre una lista de trabajo (la misma de ``idioma_e0.py``).

    LEGERE_MODELOS=<modelos> python benchmark/idiomas/idioma_auto_medir.py LISTA.json SALIDA.jsonl --modo latino|auto|zh
           [--grupos g1,g2] [--tope N]

Modos: ``latino`` = ``LEGERE_IDIOMA_AUTO=0`` (lo de antes); ``auto`` = el nuevo defecto; ``zh`` = ``idioma="zh"`` explícito
(el techo del idioma). Por página: CER ordenado y de bolsa de caracteres contra la verdad (sin espacios, NFC), hash del
texto, si disparó la compuerta, idioma detectado y milisegundos. ``--pareado`` corre latino y auto página a página en el
mismo proceso (intercalado) para medir el costo relativo sin que la carga de la máquina lo confunda. Reanudable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


def _norm(t: str) -> str:
    return "".join(unicodedata.normalize("NFC", t or "").split())


def metricas(gt: str | None, hip: str) -> dict:
    if not gt:
        return {}
    from rapidfuzz.distance import Levenshtein
    g, h = _norm(gt), _norm(hip)
    if not g:
        return {}
    cg, ch = Counter(g), Counter(h)
    return {"cer": Levenshtein.distance(g, h) / len(g), "bolsa": 1 - sum((cg & ch).values()) / len(g), "n": len(g)}


def texto_pagina(pagina) -> str:
    return "\n".join(ln.texto for ln in pagina.lineas)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("lista", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--modo", choices=["latino", "auto", "zh"], default="auto")
    ap.add_argument("--pareado", action="store_true", help="latino y auto intercalados en el mismo proceso")
    ap.add_argument("--grupos", default="")
    ap.add_argument("--tope", type=int, default=0, help="máximo de páginas por grupo")
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_NIVEL2")]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    sys.path.insert(0, str(RAIZ))
    import legereocr
    from legereocr import Legere
    from legereocr.ingesta import iterar_paginas
    print("paquete:", Path(legereocr.__file__).parent.parent.name, flush=True)
    modelos = os.environ.get("LEGERE_MODELOS")
    lista = json.loads(a.lista.read_text(encoding="utf-8"))
    if a.grupos:
        gs = set(a.grupos.split(","))
        lista = [i for i in lista if i["grupo"] in gs]
    if a.tope:
        cuenta: dict[str, int] = {}
        nueva = []
        for i in lista:
            cuenta[i["grupo"]] = cuenta.get(i["grupo"], 0) + 1
            if cuenta[i["grupo"]] <= a.tope:
                nueva.append(i)
        lista = nueva
    motores: dict[str, Legere] = {}

    def motor(modo: str) -> Legere:
        if modo not in motores:
            os.environ["LEGERE_IDIOMA_AUTO"] = "0" if modo == "latino" else "1"
            motores[modo] = Legere(idioma="zh", modelos_dir=modelos) if modo == "zh" else Legere(modelos_dir=modelos)
        return motores[modo]

    modos = ["latino", "auto"] if a.pareado else [a.modo]
    hechas = set()
    if a.salida.exists():
        hechas = {json.loads(r)["clave"] for r in a.salida.read_text(encoding="utf-8").splitlines() if r.strip()}
    for m in modos:
        motor(m)
    t0 = time.perf_counter()
    with a.salida.open("a", encoding="utf-8") as fs:
        for it in lista:
            for pg in it.get("pagina") or [None]:
                clave = f"{it['grupo']}|{it['nombre']}" + ("" if pg is None else f"|p{pg}")
                if clave in hechas:
                    continue
                fila = {"clave": clave, "grupo": it["grupo"]}
                try:
                    for m in (modos if not a.pareado or int(hashlib.sha1(clave.encode()).digest()[0]) % 2 == 0 else modos[::-1]):
                        lg = motor(m)
                        d0 = lg._n_idioma_disparos
                        t = time.perf_counter()
                        crudas = list(iterar_paginas(it["ruta"], paginas=None if pg is None else slice(pg, pg + 1)))
                        doc_paginas = []
                        for cruda in crudas:
                            doc_paginas.append(lg._procesar_pagina(cruda))
                        ms = (time.perf_counter() - t) * 1000
                        txt = "\n".join(texto_pagina(p) for p in doc_paginas)
                        fila[m] = {**metricas(it.get("gt"), txt), "hash": hashlib.sha1(txt.encode("utf-8")).hexdigest(),
                                   "ms": round(ms), "disparos": lg._n_idioma_disparos - d0,
                                   "idioma": next((p.idioma_detectado for p in doc_paginas if p.idioma_detectado), None),
                                   "lineas": sum(len(p.lineas) for p in doc_paginas),
                                   "angulo": next((p.diagnostico.get("orientacion_grados") for p in doc_paginas), None)}
                    fs.write(json.dumps(fila, ensure_ascii=False) + "\n")
                    fs.flush()
                except Exception as exc:  # noqa: BLE001
                    print("ERROR", clave, type(exc).__name__, str(exc)[:100], flush=True)
            print(f"{clave[:50]} {time.perf_counter() - t0:.0f}s", flush=True)
    for lg in motores.values():
        lg.cerrar()
    return 0


if __name__ == "__main__":
    sys.exit(main())

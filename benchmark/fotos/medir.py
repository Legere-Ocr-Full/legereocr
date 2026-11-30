"""Mide Legere sobre FOTOS frente a Legere sobre el escaneo plano de referencia.

Protocolo (el de los trabajos de rectificación de documentos, p. ej. DocUNet/UVDoc,
con OCR): GT = texto de Legere sobre la referencia plana; hipótesis = texto de
Legere sobre la foto. ED/CER = Levenshtein(caracteres) / largo de la referencia.

Banco: UVDoc benchmark (50 renders con perspectiva, curvatura, fondo e iluminación y su
textura plana), descargado y escaneado en la carpeta local de datos (ver RESULTADOS-FOTOS.md).
Particiones deterministas: ajuste = muestras 0-24, prueba = 25-49.

Uso: python -I -X utf8 benchmark/fotos/medir.py --banco RUTA/UVDoc_benchmark --salida r.json
     [--particion prueba|ajuste|todo] [--perfil maximo] [--referencias cache.json]
Las variables LEGERE_FOTO*=0 apagan cada pieza (se miden por ablación).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))

import metricas  # noqa: E402  (benchmark/fase0/metricas.py)

from legereocr import Legere  # noqa: E402

PARTICIONES = {"ajuste": range(0, 25), "prueba": range(25, 50), "todo": range(50)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--particion", default="prueba", choices=PARTICIONES)
    ap.add_argument("--perfil", default="maximo")
    ap.add_argument("--referencias", default=None,
                    help="JSON con el texto de la referencia plana (se crea si falta)")
    a = ap.parse_args()
    banco = Path(a.banco)
    refs_ruta = Path(a.referencias) if a.referencias else None
    refs = json.loads(refs_ruta.read_text(encoding="utf-8")) if refs_ruta and refs_ruta.exists() else {}

    legere = Legere(perfil=a.perfil, modelos_dir=os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
    filas = []
    for i in PARTICIONES[a.particion]:
        nombre = f"{i:05d}"
        if nombre not in refs:
            refs[nombre] = legere.texto(banco / "texture_sample" / f"{nombre}.png")
            if refs_ruta:
                refs_ruta.write_text(json.dumps(refs, ensure_ascii=False), encoding="utf-8")
        t = time.perf_counter()
        pagina = next(iter(legere.iterar(banco / "img" / f"{nombre}.png")))
        seg = time.perf_counter() - t
        texto = _texto(pagina)
        filas.append({
            "muestra": nombre, "cer": metricas.cer(refs[nombre], texto),
            "wer": metricas.wer(refs[nombre], texto), "seg": seg,
            "foto": pagina.diagnostico.get("foto"),
            "foto_correccion": pagina.diagnostico.get("foto_correccion"),
        })
        print(nombre, f"cer={filas[-1]['cer']:.4f}", f"{seg:.1f}s", filas[-1]["foto"], flush=True)
    n = len(filas)
    resumen = {"particion": a.particion, "n": n,
               "cer_medio": sum(f["cer"] for f in filas) / n,
               "wer_medio": sum(f["wer"] for f in filas) / n,
               "seg_medio": sum(f["seg"] for f in filas) / n}
    Path(a.salida).write_text(json.dumps({"resumen": resumen, "filas": filas},
                                         ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(resumen))
    legere.cerrar()


def _texto(pagina) -> str:
    from legereocr.api import _texto_pagina
    return _texto_pagina(pagina)


if __name__ == "__main__":
    main()

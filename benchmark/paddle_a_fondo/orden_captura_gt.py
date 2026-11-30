"""Captura, sobre el corpus GT de la compuerta, las lineas ANTES de ordenar y las regiones de PP-DocLayoutV3.

Corre el pipeline real (perfil auto, LEGERE_NIVEL2=1, igual que la compuerta del 18-oct) con
``Legere._ordenar_lineas`` envuelto: en cada llamada guarda las lineas buenas (texto, confianza, caja), las
regiones de la red y el tamano de la pagina, y devuelve el orden heuristico (el pipeline queda igual). Con eso
``orden_variantes.py`` reordena offline con cualquier variante sin volver a hacer OCR.

Salida JSONL (una linea por imagen): id, variante, texto (del producto), llamadas[{lineas, regiones, ancho, alto,
t_red_ms}]. Contiene texto de documentos: vive FUERA del repo (carpeta local de datos), nunca se versiona.

Uso: python -I benchmark/paddle_a_fondo/orden_captura_gt.py SALIDA.jsonl [--n BASES]
(pesado: bajo benchmark/con_tope.py --gb 8)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))

for k in [k for k in os.environ if k.startswith("LEGERE_") and k != "LEGERE_MODELOS_DIR"]:
    del os.environ[k]
os.environ["LEGERE_NIVEL2"] = "1"
os.environ["LEGERE_ARENA"] = "0"

import correr_legere as cl  # noqa: E402
from legereocr import Legere, post  # noqa: E402
from legereocr.post import orden_red  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("salida", type=Path)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--desde", type=int, default=0, help="primera base (para repartir la corrida en dos procesos)")
    a = ap.parse_args()
    manifest = json.loads((cl.DIR_CORPUS / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["items"][a.desde: (a.desde + a.n) if a.n else None]
    legere = Legere(perfil="auto", modelos_dir=cl.MODELOS)
    sesion = orden_red.abrir_sesion(cl.MODELOS, legere._perfil)
    llamadas: list[dict] = []

    def envuelta(self, lineas, img, ancho, alto):
        t = time.perf_counter()
        regiones = orden_red.detectar_regiones(img, sesion) if len(lineas) > 1 else []
        llamadas.append({
            "ancho": ancho, "alto": alto, "t_red_ms": round((time.perf_counter() - t) * 1000, 1),
            "lineas": [[l.texto, round(float(l.confianza), 4), [float(v) for v in l.caja]] for l in lineas],
            "regiones": [[r.clase, r.confianza, list(r.caja), r.orden] for r in regiones]})
        return post.ordenar(lineas, ancho, alto)

    Legere._ordenar_lineas = envuelta
    legere.analizar(cl.DIR_CORPUS / items[0]["variantes"]["limpia"]["archivo"])   # calentamiento
    with a.salida.open("w", encoding="utf-8") as f:
        for item in items:
            for variante in cl.VARIANTES:
                llamadas.clear()
                r = cl.medir_imagen(legere, item, variante)
                f.write(json.dumps({"id": item["id"], "variante": variante, "fuente": item["fuente"],
                                    "texto": r["texto"], "n_lineas": r["n_lineas"],
                                    "llamadas": list(llamadas)}, ensure_ascii=False) + "\n")
                f.flush()
        print("fin", flush=True)


if __name__ == "__main__":
    main()

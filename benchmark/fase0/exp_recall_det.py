"""Experimento fase 6.5 — recall de detección en degradadas (media+fuerte, 86 imágenes).

Corre Legere sobre el subconjunto media+fuerte del corpus GT fase 0 con
variaciones del DETECTOR y guarda registros con el MISMO formato y protocolo
de ``correr_legere.py`` (entorno saneado + ``LEGERE_NIVEL2=0``, perfil base
resuelto una vez, calentamiento no registrado, JSONL incremental reanudable).
El CER y la cobertura GT los calcula ``evaluar_recall.py`` (las funciones de
``sintetizar.py``/``metricas.py`` — mismas condiciones que la síntesis fase 0).

Candidatos (RESULTADOS-FASE0 §4: el espejo a 2200 px cubre 71.4 % del GT en
fuerte; legere a ~1752 px/150 DPI cubre 66.5 %; resolución completa cae a
65.4 % — hay un punto dulce):

  det1600/det2000/det2200  lado de detección FIJO vía LEGERE_DET_DPI=1 +
                           LEGERE_DET_LADO=N (dosis-respuesta del lado)
  slow###                  score del polígono exacto del contorno (score_mode
                           "slow") con umbral_caja recalibrado (### = umbral
                           ×100), vía overrides del perfil

Uso (siempre el python del venv; por tandas, foreground)::

  .venv\\Scripts\\python.exe benchmark\\fase0\\exp_recall_det.py --configs det1600 --n 22
  .venv\\Scripts\\python.exe benchmark\\fase0\\exp_recall_det.py --configs det1600 --reanudar

Salidas (gitignoradas): ``benchmark/fase0/recall_<config>.jsonl``.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
if str(AQUI) not in sys.path:
    sys.path.insert(0, str(AQUI))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import correr_legere as cl                     # noqa: E402  (protocolo fase 0)
from legereocr import Legere                   # noqa: E402
from legereocr.perfiles import resolver_perfil  # noqa: E402

VARIANTES_DEG = ("media", "fuerte")

# nombre → {"env": palancas LEGERE_*, "overrides": campos del Perfil}
CONFIGS: dict[str, dict] = {
    # baseline del paquete medido (adaptativo 150 DPI ≈ lado 1700-1750): el
    # repo cambió post/orden.py DESPUÉS de la corrida fase 0 (fase 6.5 orden), así
    # que el CER baseline se re-mide con el MISMO paquete que los candidatos.
    "base": {},
    # (a) dosis-respuesta del lado de detección (fijo, pre-adaptativo)
    "det1600": {"env": {"LEGERE_DET_DPI": "1", "LEGERE_DET_LADO": "1600"}},
    "det2000": {"env": {"LEGERE_DET_DPI": "1", "LEGERE_DET_LADO": "2000"}},
    "det2200": {"env": {"LEGERE_DET_DPI": "1", "LEGERE_DET_LADO": "2200"}},
    # (b) score slow (polígono exacto del contorno) con umbral recalibrado
    "slow060": {"overrides": {"det_score_modo": "slow"}},
    "slow050": {"overrides": {"det_score_modo": "slow", "det_umbral_caja": 0.5}},
    # combos (a)+(b)
    "det2000slow060": {"env": {"LEGERE_DET_DPI": "1", "LEGERE_DET_LADO": "2000"},
                       "overrides": {"det_score_modo": "slow"}},
    "det2200slow060": {"env": {"LEGERE_DET_DPI": "1", "LEGERE_DET_LADO": "2200"},
                       "overrides": {"det_score_modo": "slow"}},
    # (c) multi-escala NO se implementó: (b) solo ya superó la meta de
    # cobertura/CER en fuerte (ver RESULTADOS-FASE0.md §fase 6.5).
}


def _previos(ruta: Path) -> dict[tuple[str, str], dict]:
    previos: dict[tuple[str, str], dict] = {}
    if not ruta.exists():
        return previos
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if not linea:
            continue
        try:
            r = json.loads(linea)
            previos[(r["id"], r["variante"])] = r
        except (json.JSONDecodeError, KeyError):
            continue
    return previos


def correr(nombre: str, items: list[dict], perfil_base: str,
           reanudar: bool, variantes: tuple[str, ...]) -> None:
    cfg = CONFIGS[nombre]
    cl._sanear_entorno(cfg.get("env", {}))
    ruta = AQUI / f"recall_{nombre}.jsonl"
    previos = _previos(ruta) if reanudar else {}
    pendientes = [(item, v) for item in items for v in variantes
                  if (item["id"], v) not in previos]
    print(f"== {nombre}: {len(pendientes)} pendientes "
          f"({len(previos)} previas) env={cfg.get('env', {})} "
          f"overrides={cfg.get('overrides', {})} ==", flush=True)
    if not pendientes:
        return
    legere = Legere(perfil=perfil_base, modelos_dir=cl.MODELOS,
                    **cfg.get("overrides", {}))
    # calentamiento no registrado (carga de sesiones + optimización de grafo)
    legere.analizar(cl.DIR_CORPUS / items[0]["variantes"][variantes[0]]["archivo"])
    t0 = time.perf_counter()
    with open(ruta, "a" if reanudar and previos else "w",
              encoding="utf-8") as f:
        for n, (item, variante) in enumerate(pendientes, start=1):
            registro = cl.medir_imagen(legere, item, variante)
            f.write(json.dumps({"config": nombre, **registro},
                               ensure_ascii=False) + "\n")
            f.flush()
            print(f"  [{n:3d}/{len(pendientes)}] {registro['id']}__{variante:6s} "
                  f"lineas={registro['n_confiables']:3d}/{registro['n_lineas']:3d} "
                  f"{registro['tiempo_ms']:7.0f} ms", flush=True)
    print(f"-- {nombre}: {len(pendientes)} imágenes en "
          f"{time.perf_counter() - t0:.0f} s → {ruta.name}", flush=True)
    del legere
    gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--configs", required=True,
                    help="subconjunto de configs separado por comas")
    ap.add_argument("--n", type=int, default=0,
                    help="cuántas bases del manifest (0 = las 43)")
    ap.add_argument("--reanudar", action="store_true")
    ap.add_argument("--variantes", default=",".join(VARIANTES_DEG),
                    help="variantes a correr (p. ej. limpia,leve para medir "
                         "no-regresión de un candidato)")
    # YA procesada por correr_legere en su import (su pre-parser lee sys.argv):
    # aquí solo se declara para que argparse no la rechace. Obligatoria en las
    # corridas de verdad: otro flujo de trabajo edita legereocr/ en paralelo.
    ap.add_argument("--paquete", type=Path, default=None,
                    help="carpeta cuyo legereocr/ se importa (copia congelada)")
    args = ap.parse_args()
    if args.paquete:
        assert str(Path(cl.RUTA_PAQUETE).resolve()).startswith(
            str(args.paquete.resolve())), \
            f"--paquete no surtió efecto: se importó {cl.RUTA_PAQUETE}"

    nombres = [n.strip() for n in args.configs.split(",") if n.strip()]
    desconocidas = [n for n in nombres if n not in CONFIGS]
    if desconocidas:
        sys.exit(f"configs desconocidas: {desconocidas}; válidas: {list(CONFIGS)}")

    manifest = json.loads((cl.DIR_CORPUS / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["items"][:args.n] if args.n else manifest["items"]
    variantes = tuple(v.strip() for v in args.variantes.split(",") if v.strip())

    cl._sanear_entorno({})
    perfil_base = resolver_perfil("auto", modelos_dir=cl.MODELOS).nombre
    print(f"subconjunto: {len(items)} bases × {variantes}; "
          f"perfil auto → {perfil_base}; paquete: {cl.RUTA_PAQUETE} "
          f"(hash {cl._hash_codigo()})", flush=True)
    for nombre in nombres:
        correr(nombre, items, perfil_base, args.reanudar, variantes)


if __name__ == "__main__":
    main()

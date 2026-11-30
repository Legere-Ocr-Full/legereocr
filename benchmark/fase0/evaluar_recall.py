"""Evalúa CER + cobertura GT de corridas legere (recall de detección, fase 6.5).

Reutiliza las MISMAS funciones de la síntesis fase 0 (``sintetizar.filas_config``,
``sintetizar.agregados_config``, ``sintetizar.analisis_por_linea`` →
``metricas.alinear_lineas``): mismas condiciones de medición para baseline y
candidatos. Acepta el consolidado de ``correr_legere.py`` (resultados_legere.json,
filtrando por config) y los JSONL incrementales de ``exp_recall_det.py``.

Uso::

  .venv\\Scripts\\python.exe benchmark\\fase0\\evaluar_recall.py \
      baseline=benchmark/fase0/resultados_legere.json::legere-default \
      det1600=benchmark/fase0/recall_det1600.jsonl \
      --variantes media,fuerte

Salida: tabla candidato × (variante, cer_micro, cer_macro, cobertura_gt,
cer_linea, emitidas) por stdout + JSON opcional (--salida).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
if str(AQUI) not in sys.path:
    sys.path.insert(0, str(AQUI))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import sintetizar  # noqa: E402


def cargar_registros(ruta: Path, config: str | None) -> dict[str, dict]:
    """``clave(id__variante) → registro`` desde .json consolidado o .jsonl."""
    if ruta.suffix == ".jsonl":
        registros: dict[str, dict] = {}
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            linea = linea.strip()
            if not linea:
                continue
            try:
                r = json.loads(linea)
            except json.JSONDecodeError:
                continue  # corte a mitad de escritura: la reanudación la rehízo
            if config and r.get("config") != config:
                continue
            registros[f"{r['id']}__{r['variante']}"] = r  # el último gana
        return registros
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    return {f"{r['id']}__{r['variante']}": r for r in datos["resultados"]
            if not config or r.get("config") == config}


def evaluar(corpus: dict, registros: dict[str, dict],
            variantes: tuple[str, ...]) -> dict:
    """CER (filas/agregados de sintetizar) + por-línea, solo variantes pedidas."""
    presentes = {k: v for k, v in registros.items()
                 if k.rsplit("__", 1)[-1] in variantes}
    filas = [f for f in sintetizar.filas_config(corpus, presentes)
             if f["variante"] in variantes]
    por_linea = sintetizar.analisis_por_linea(corpus, presentes)
    salida: dict = {"n_registros": len(presentes)}
    for v in variantes:
        fv = [f for f in filas if f["variante"] == v]
        salida[v] = {**sintetizar._resumen(fv), "por_linea": por_linea.get(v, {})}
    fd = [f for f in filas if f["variante"] in ("media", "fuerte")]
    if fd:
        salida["degradadas"] = sintetizar._resumen(fd)
    return salida


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("entradas", nargs="+",
                    help="etiqueta=ruta[::config] (config solo para .json consolidado)")
    ap.add_argument("--variantes", default="media,fuerte")
    ap.add_argument("--salida", default=None)
    args = ap.parse_args()
    variantes = tuple(v.strip() for v in args.variantes.split(",") if v.strip())

    corpus = sintetizar.cargar_corpus()
    resultados: dict[str, dict] = {}
    for entrada in args.entradas:
        etiqueta, _, resto = entrada.partition("=")
        ruta_txt, _, config = resto.partition("::")
        registros = cargar_registros(Path(ruta_txt), config or None)
        resultados[etiqueta] = evaluar(corpus, registros, variantes)

    enc = (f"{'candidato':16s} {'variante':8s} {'n':>3s} {'cer_micro':>9s} "
           f"{'cer_macro':>9s} {'cobertura':>9s} {'cer_linea':>9s} {'emitidas':>8s}")
    print(enc)
    for etiqueta, res in resultados.items():
        for v in variantes:
            r = res.get(v) or {}
            if not r.get("n"):
                continue
            pl = r["por_linea"]
            print(f"{etiqueta:16s} {v:8s} {r['n']:3d} {r['cer_micro']:9.4f} "
                  f"{r['cer_macro']:9.4f} "
                  f"{(pl.get('cobertura_gt') if pl else None) or float('nan'):9.4f} "
                  f"{(pl.get('cer_linea_medio') if pl else None) or float('nan'):9.4f} "
                  f"{pl.get('lineas_emitidas', 0) if pl else 0:8d}")
        if "degradadas" in res:
            d = res["degradadas"]
            print(f"{etiqueta:16s} {'m+f':8s} {d['n']:3d} {d['cer_micro']:9.4f} "
                  f"{d['cer_macro']:9.4f}")
    if args.salida:
        Path(args.salida).write_text(
            json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nsalida: {args.salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

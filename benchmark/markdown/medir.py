"""Paso 2 del arnés de Markdown: genera el .md de cada página y lo mide con el evaluador OFICIAL de OmniDocBench.

    # Legere (variante = nombre de una función de ``variantes.py``) sobre el caché de ``analizar.py``
    .venv\Scripts\python.exe -I -X utf8 benchmark\markdown\medir.py legere --variante base --particion ajuste
    # Paddle: evalúa los .md que dejó benchmark/comparativa/paddle_estructura.py
    .venv\Scripts\python.exe -I -X utf8 benchmark\markdown\medir.py paddle --carpeta RUTA --particion ajuste

Escribe ``resultados/<etiqueta>.json`` junto a este archivo (solo cifras agregadas, sin texto de documentos).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "benchmark" / "externos"))
import analizar  # noqa: E402
import evaluador_aislado  # noqa: E402

BASE = analizar.BASE
ENTORNOS = evaluador_aislado._entornos()


def evaluar(etiqueta: str, carpeta_pred: Path, nombres: list[str]) -> dict:
    """Evalúa ``carpeta_pred`` en una copia propia del evaluador (``evaluador_aislado``): sin carpetas compartidas."""
    gt = json.loads((BASE / "OmniDocBench.json").read_text(encoding="utf8"))
    ns = set(nombres)
    paginas = [p for p in gt if p["page_info"]["image_path"] in ns]
    cfg = """end2end_eval:
  metrics:
    text_block:
      metric:
      - Edit_dist
    display_formula:
      metric:
      - Edit_dist
    table:
      metric:
      - TEDS
      - Edit_dist
      teds_workers: 4
      timeout_sec: 0
    reading_order:
      metric:
      - Edit_dist
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: {GT}
    prediction:
      data_path: {PRED}
    match_method: quick_match
    match_workers: 4
    quick_match_truncated_timeout_sec: 7200
    match_timeout_sec: 14400
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
"""
    m = evaluador_aislado.correr(cfg, carpeta_pred, paginas, destino=BASE / "resultados" / f"md_{etiqueta}")
    if m.get("__teds_timeouts__"):
        print(f"AVISO: {m['__teds_timeouts__']} pares de tabla agotaron el tiempo del TEDS (puntuan 0): la cifra de TEDS no vale")
    por_fuente = m["text_block"]["page"]["Edit_dist"]
    r = {
        "etiqueta": etiqueta, "paginas": len(paginas),
        "texto_edit": m["text_block"]["all"]["Edit_dist"]["ALL_page_avg"],
        "orden_edit": m["reading_order"]["all"]["Edit_dist"]["ALL_page_avg"],
        "teds": m.get("table", {}).get("all", {}).get("TEDS", {}).get("all", float("nan")),
        "teds_estructura": m.get("table", {}).get("all", {}).get("TEDS_structure_only", {}).get("all", float("nan")),
        "texto_por_fuente": {k.split(":", 1)[1]: round(v, 3) for k, v in por_fuente.items() if k.startswith("data_source:")},
    }
    (AQUI / "resultados").mkdir(exist_ok=True)
    (AQUI / "resultados" / f"{etiqueta}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf8")
    return r


def resumen(r: dict) -> str:
    return (f"{r['etiqueta']:<28} n={r['paginas']:<4} texto={r['texto_edit']:.4f} orden={r['orden_edit']:.4f} "
            f"TEDS={r['teds']*(100 if r['teds'] <= 1 else 1):.1f} TEDSest={r['teds_estructura']*(100 if r['teds_estructura'] <= 1 else 1):.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("motor", choices=["legere", "paddle"])
    ap.add_argument("--variante", default="base")
    ap.add_argument("--carpeta", type=Path, default=None, help="paddle: carpeta con los .md")
    ap.add_argument("--particion", choices=["ajuste", "prueba"], default=None)
    ap.add_argument("--etiqueta", default=None)
    a = ap.parse_args()
    nombres = analizar.paginas_locales(a.particion)
    sufijo = a.particion or "todo"
    if a.motor == "legere":
        import variantes
        fn = getattr(variantes, a.variante)
        etiqueta = a.etiqueta or f"legere_{a.variante}_{sufijo}"
        # nombre corto (en Windows algunos nombres de OmniDocBench rozan los 260) y único por corrida (etiqueta + pid)
        pred = evaluador_aislado.carpeta_pred_unica(Path(os.environ.get("LEGERE_PM") or ENTORNOS / "pm"), f"{a.variante}_{sufijo[:2]}")
        if pred.exists():
            shutil.rmtree(pred)
        pred.mkdir(parents=True)
        for n in nombres:
            c = analizar.cargar(n)
            (pred / (Path(n).stem + ".md")).write_text(fn(c["pagina"], n), encoding="utf8")
    else:
        etiqueta = a.etiqueta or f"paddle_{sufijo}"
        pred = a.carpeta.resolve()
    try:
        r = evaluar(etiqueta, pred, nombres)
    finally:
        if a.motor == "legere":
            shutil.rmtree(pred, ignore_errors=True)   # lo que escribió esta corrida; el Markdown se regenera del caché
    print(resumen(r))


if __name__ == "__main__":
    main()

"""Medición del módulo de tablas contra el ground truth sintético: cell-F1.

Métrica principal — **cell-F1**: una celda predicha es correcta si su POSICIÓN
LÓGICA (fila, columna ancla) y su CONTENIDO normalizado (minúsculas, espacios
colapsados) coinciden con la verdad. Las celdas vacías en ambos lados no
puntúan (inflarían el F1 sin medir nada). Errores de OCR cuentan EN CONTRA:
la métrica es end-to-end (detección de región + estructura + cruce + OCR).

Métrica secundaria — **estructura (Jaccard de posiciones)**: |celdas ∩| / |∪|
sobre los conjuntos de posiciones lógicas; TEDS simplificado a la parte que
este benchmark puede juzgar sin árbol HTML completo.

Corte por categorías: con_borde / sin_borde y simple / fusionada — la meta del
WF es F1 >= 0.85 en con_borde y simple; lo demás se reporta tal cual.

Uso: ``.venv\\Scripts\\python.exe benchmark\\tablas\\medir.py [--salida r.json]``
(genera los datos si faltan).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
MODELOS = Path(__import__("os").environ.get("LEGERE_MODELOS") or RAIZ / "modelos")

CARPETA = Path(__file__).resolve().parent / "datos"


def _normalizar(texto: str) -> str:
    return re.sub(r"\s+", " ", texto.strip().lower())


def _celdas_verdad(tabla_gt: dict) -> dict[tuple[int, int], str]:
    return {(c["fila"], c["col"]): _normalizar(c["texto"])
            for c in tabla_gt["celdas"] if _normalizar(c["texto"])}


def _celdas_predichas(tabla) -> dict[tuple[int, int], str]:
    return {(c.fila, c.columna): _normalizar(c.texto)
            for c in tabla.celdas if _normalizar(c.texto)}


def cell_f1(predichas: dict, verdad: dict) -> tuple[float, float, float, int]:
    """(precision, recall, f1, aciertos) sobre celdas NO vacías."""
    aciertos = sum(1 for pos, texto in predichas.items()
                   if verdad.get(pos) == texto)
    precision = aciertos / len(predichas) if predichas else 0.0
    recall = aciertos / len(verdad) if verdad else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return precision, recall, f1, aciertos


def jaccard_posiciones(predichas: dict, tabla_gt: dict) -> float:
    """Estructura sin contenido: Jaccard de las posiciones lógicas ancla."""
    pos_pred = set(predichas)
    pos_gt = {(c["fila"], c["col"]) for c in tabla_gt["celdas"]}
    union = pos_pred | pos_gt
    return len(pos_pred & pos_gt) / len(union) if union else 0.0


def medir(salida: Path | None = None) -> dict:
    if not (CARPETA / "verdad.json").exists():
        from benchmark.tablas.generar import generar
        generar()
    verdad = json.loads((CARPETA / "verdad.json").read_text(encoding="utf-8"))

    import legereocr.tablas as mod_tablas
    from legereocr import ingesta
    from legereocr.api import Legere

    ocr = Legere(perfil=__import__("os").environ.get("PERFIL_TABLAS", "minimo"), modelos_dir=MODELOS)
    resultados = []
    for tabla_gt in verdad["tablas"]:
        ruta = CARPETA / tabla_gt["archivo"]
        t0 = time.perf_counter()
        cruda = next(iter(ingesta.iterar_paginas(ruta)))
        pagina, imagen = ocr._procesar_pagina(cruda, devolver_imagen=True)
        t_ocr = time.perf_counter() - t0
        t0 = time.perf_counter()
        tablas = mod_tablas.extraer_tablas(pagina, imagen,
                                           modelos_dir=MODELOS)
        t_tablas = time.perf_counter() - t0

        gt = _celdas_verdad(tabla_gt)
        if tablas:
            # Con varias regiones detectadas gana la de mejor F1 (no pasa en
            # este corpus de una tabla por página, pero no castiga dobles).
            mejores = max(
                ((t, *cell_f1(_celdas_predichas(t), gt)) for t in tablas),
                key=lambda x: x[3])
            tabla, precision, recall, f1, aciertos = mejores
            predichas = _celdas_predichas(tabla)
            registro = {
                "archivo": tabla_gt["archivo"],
                "estilo": tabla_gt["estilo"],
                "tamano": tabla_gt["tamano"],
                "fusionada": tabla_gt["fusionada"],
                "detectada": True,
                "n_tablas_detectadas": len(tablas),
                "filas": [tabla.n_filas, tabla_gt["n_filas"]],
                "columnas": [tabla.n_columnas, tabla_gt["n_columnas"]],
                "celdas_pred": len(predichas), "celdas_gt": len(gt),
                "aciertos": aciertos,
                "precision": round(precision, 4), "recall": round(recall, 4),
                "f1": round(f1, 4),
                "estructura_jaccard": round(jaccard_posiciones(predichas,
                                                               tabla_gt), 4),
                "dudosa": tabla.dudosa, "motivo_dudosa": tabla.motivo_dudosa,
                "s_ocr": round(t_ocr, 2), "s_tablas": round(t_tablas, 2),
            }
        else:
            registro = {"archivo": tabla_gt["archivo"],
                        "estilo": tabla_gt["estilo"],
                        "tamano": tabla_gt["tamano"],
                        "fusionada": tabla_gt["fusionada"],
                        "detectada": False, "precision": 0.0, "recall": 0.0,
                        "f1": 0.0, "estructura_jaccard": 0.0, "dudosa": None,
                        "s_ocr": round(t_ocr, 2), "s_tablas": round(t_tablas, 2)}
        resultados.append(registro)
        print(f"{registro['archivo']} [{registro['estilo']}/{registro['tamano']}"
              f"{'/fusionada' if registro['fusionada'] else ''}] "
              f"F1={registro['f1']:.3f} jac={registro['estructura_jaccard']:.3f}"
              f" dudosa={registro['dudosa']}", flush=True)

    def _agregado(filtro) -> dict:
        grupo = [r for r in resultados if filtro(r)]
        if not grupo:
            return {}
        return {"n": len(grupo),
                "f1_medio": round(sum(r["f1"] for r in grupo) / len(grupo), 4),
                "jaccard_medio": round(sum(r["estructura_jaccard"]
                                           for r in grupo) / len(grupo), 4),
                "detectadas": sum(1 for r in grupo if r["detectada"]),
                "dudosas": sum(1 for r in grupo if r.get("dudosa"))}

    agregados = {
        "con_borde_simple": _agregado(
            lambda r: r["estilo"] == "con_borde" and not r["fusionada"]),
        "sin_borde_simple": _agregado(
            lambda r: r["estilo"] == "sin_borde" and not r["fusionada"]),
        "fusionadas": _agregado(lambda r: r["fusionada"]),
        "global": _agregado(lambda r: True),
    }
    informe = {"semilla": verdad["semilla"], "agregados": agregados,
               "tablas": resultados}
    print(json.dumps(agregados, ensure_ascii=False, indent=1))
    if salida:
        salida.write_text(json.dumps(informe, ensure_ascii=False, indent=1) + "\n",
                          encoding="utf-8", newline="\n")
        print(f"informe -> {salida}")
    return informe


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--salida", type=Path, default=None)
    medir(parser.parse_args().salida)

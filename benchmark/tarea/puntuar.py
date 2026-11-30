"""Puntúa extracciones CIEGAS de la prueba de tarea contra ``campos_gt.json``.

Entrada: las respuestas de un extractor (LLM/humano/script) que trabajó SOLO
sobre ``ciego/doc_NN/L*.txt`` + ``solicitud.json``. Formato aceptado:

  * un JSON único:   {"doc_01": {"L1": {campo: valor, ...}, "L2": {...}}, ...}
  * o una carpeta con ``doc_NN.json`` cada uno ``{"L1": {...}, ...}``.

``valor: null`` (o ausente) cuenta como campo NO extraído (falla, y se reporta
aparte como "ausente"). Este script junta el mapeo ciego (``mapeo.json``) con
la verdad (``campos_gt.json``) y calcula EXACTITUD por carril real (A-D), por
documento, por tipo de campo y por origen (sintético/derivado fase0).

Normalización ANTES de comparar (igual a ambos lados — no castiga formato):

  * todos: NFKC, guiones unificados, espacios colapsados;
  * ``texto``: sin tildes y sin mayúsculas/minúsculas (valores no sensibles);
  * ``codigo``: sin espacios, sin tildes, casefold (la puntuación interna
    — puntos/guiones — SÍ cuenta: es parte del código);
  * ``fecha``: a ISO ``aaaa-mm-dd`` (acepta dd/mm/aaaa, dd-mm-aa, aaaa-mm-dd,
    "12 de mayo de 2026", "a los 20 días del mes de agosto de 2020");
  * ``monto``: a número (quita $/COP; puntos de miles y coma decimal).

Uso:
    .venv\\Scripts\\python.exe benchmark\\tarea\\puntuar.py EXTRACCIONES.json [--salida r.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

TAREA = Path(__file__).resolve().parent

_MESES = {"enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5,
          "junio": 6, "julio": 7, "agosto": 8, "septiembre": 9, "setiembre": 9,
          "octubre": 10, "noviembre": 11, "diciembre": 12}
_GUIONES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")

_RE_FECHA_NUM = re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})$")
_RE_FECHA_ISO = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_RE_FECHA_TXT = re.compile(
    r"^(?:a\s+los\s+)?(\d{1,2})\s*(?:dias?\s+del\s+mes\s+)?de\s+([a-z]+)\s+"
    r"(?:de[l]?\s+)?(\d{4})$")


def _base(valor) -> str:
    texto = unicodedata.normalize("NFKC", str(valor)).translate(_GUIONES)
    return re.sub(r"\s+", " ", texto).strip()


def _sin_tildes(texto: str) -> str:
    descompuesto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in descompuesto if unicodedata.category(c) != "Mn")


def _fecha_iso(texto: str) -> str | None:
    limpio = _sin_tildes(_base(texto)).casefold().strip(". ")
    m = _RE_FECHA_ISO.match(limpio)
    if m:
        anio, mes, dia = (int(g) for g in m.groups())
        return f"{anio:04d}-{mes:02d}-{dia:02d}" if 1 <= mes <= 12 else None
    m = _RE_FECHA_NUM.match(limpio)
    if m:
        dia, mes, anio = (int(g) for g in m.groups())
        if anio < 100:
            anio += 2000
        return f"{anio:04d}-{mes:02d}-{dia:02d}" if 1 <= mes <= 12 else None
    m = _RE_FECHA_TXT.match(limpio)
    if m and m.group(2) in _MESES:
        return f"{int(m.group(3)):04d}-{_MESES[m.group(2)]:02d}-{int(m.group(1)):02d}"
    return None


def _monto_numero(texto: str) -> float | None:
    limpio = _base(texto).replace("$", " ")
    limpio = re.sub(r"(?i)\b(cop|pesos|m/cte|mcte)\b\.?", " ", limpio)
    limpio = re.sub(r"\s+", "", limpio)
    if not re.fullmatch(r"[\d.,]+", limpio or ""):
        return None
    if "," in limpio and "." in limpio:
        decimal = limpio[max(limpio.rfind(","), limpio.rfind("."))]
        miles = "." if decimal == "," else ","
        limpio = limpio.replace(miles, "").replace(decimal, ".")
    elif "," in limpio:
        entero, _, frac = limpio.rpartition(",")
        limpio = (entero.replace(",", "") + "." + frac
                  if len(frac) <= 2 else limpio.replace(",", ""))
    elif "." in limpio:
        entero, _, frac = limpio.rpartition(".")
        # punto de miles (grupo de 3) o decimal (1-2 dígitos)
        limpio = (entero.replace(".", "") + "." + frac
                  if len(frac) <= 2 else limpio.replace(".", ""))
    try:
        return float(limpio)
    except ValueError:
        return None


def normalizar(valor, tipo: str):
    """Forma comparable de un valor según el tipo de campo; None = sin valor."""
    if valor is None:
        return None
    crudo = _base(valor)
    if not crudo or crudo.casefold() in ("null", "none", "n/a", "-"):
        return None
    if tipo == "fecha":
        iso = _fecha_iso(crudo)
        if iso:
            return ("fecha", iso)
        return ("texto", _sin_tildes(crudo).casefold())
    if tipo == "monto":
        numero = _monto_numero(crudo)
        if numero is not None:
            return ("monto", numero)
        return ("texto", _sin_tildes(crudo).casefold())
    if tipo == "codigo":
        return ("codigo", re.sub(r"\s+", "", _sin_tildes(crudo)).casefold().strip("."))
    return ("texto", _sin_tildes(crudo).casefold().strip(" ."))


def cargar_extracciones(ruta: Path) -> dict:
    """{"doc_NN": {"L1": {campo: valor}}} desde archivo único o carpeta."""
    if ruta.is_dir():
        datos = {}
        for archivo in sorted(ruta.glob("doc_*.json")):
            datos[archivo.stem] = json.loads(archivo.read_text(encoding="utf-8"))
        if not datos:
            raise SystemExit(f"sin doc_*.json en {ruta}")
        return datos
    return json.loads(ruta.read_text(encoding="utf-8"))


def puntuar(extracciones: dict, gt: dict, mapeo: dict) -> dict:
    """Compara y agrega: por carril, carril×tipo, carril×origen, doc×carril."""
    por_carril = defaultdict(lambda: {"total": 0, "aciertos": 0, "ausentes": 0})
    por_tipo = defaultdict(lambda: defaultdict(lambda: {"total": 0, "aciertos": 0}))
    por_origen = defaultdict(lambda: defaultdict(lambda: {"total": 0, "aciertos": 0}))
    por_doc = defaultdict(dict)
    detalles = []
    for doc in gt["documentos"]:
        doc_id = doc["id"]
        etiquetas = mapeo.get(doc_id)
        respuestas_doc = extracciones.get(doc_id)
        if not etiquetas or respuestas_doc is None:
            continue
        origen = "sintetico" if doc["origen"].startswith("sintetico") else "fase0"
        for etiqueta, carril in etiquetas.items():
            respuestas = respuestas_doc.get(etiqueta) or {}
            aciertos = 0
            for campo in doc["campos"]:
                esperado = normalizar(campo["valor"], campo["tipo"])
                obtenido = normalizar(respuestas.get(campo["nombre"]), campo["tipo"])
                acierto = obtenido is not None and obtenido == esperado
                aciertos += acierto
                por_carril[carril]["total"] += 1
                por_carril[carril]["aciertos"] += acierto
                por_carril[carril]["ausentes"] += obtenido is None
                por_tipo[carril][campo["tipo"]]["total"] += 1
                por_tipo[carril][campo["tipo"]]["aciertos"] += acierto
                por_origen[carril][origen]["total"] += 1
                por_origen[carril][origen]["aciertos"] += acierto
                if not acierto:
                    detalles.append({"doc": doc_id, "carril": carril,
                                     "campo": campo["nombre"],
                                     "tipo": campo["tipo"],
                                     "esperado": campo["valor"],
                                     "obtenido": respuestas.get(campo["nombre"])})
            por_doc[doc_id][carril] = round(aciertos / len(doc["campos"]), 3)
    return {"por_carril": {c: dict(v) for c, v in sorted(por_carril.items())},
            "por_carril_tipo": {c: {t: dict(v) for t, v in tipos.items()}
                                for c, tipos in sorted(por_tipo.items())},
            "por_carril_origen": {c: {o: dict(v) for o, v in origenes.items()}
                                  for c, origenes in sorted(por_origen.items())},
            "por_documento": dict(por_doc),
            "fallos": detalles}


def _pct(d: dict) -> str:
    return f"{d['aciertos'] / d['total']:.3f}" if d.get("total") else "-"


def imprimir(resultado: dict, nombres_carril: dict) -> None:
    print("\nEXACTITUD POR CARRIL")
    for carril, d in resultado["por_carril"].items():
        print(f"  {carril} ({nombres_carril.get(carril, '?')}):")
        print(f"      exactitud {_pct(d)}  ({d['aciertos']}/{d['total']}; "
              f"{d['ausentes']} sin extraer)")
    print("\nPOR TIPO DE CAMPO (exactitud)")
    tipos = sorted({t for tt in resultado["por_carril_tipo"].values() for t in tt})
    print("  carril  " + "  ".join(f"{t:>8}" for t in tipos))
    for carril, por_tipo in resultado["por_carril_tipo"].items():
        celdas = [f"{_pct(por_tipo.get(t, {})):>8}" for t in tipos]
        print(f"  {carril:<6}  " + "  ".join(celdas))
    print("\nPOR ORIGEN (exactitud)")
    for carril, por_origen in resultado["por_carril_origen"].items():
        partes = [f"{origen} {_pct(d)}" for origen, d in sorted(por_origen.items())]
        print(f"  {carril}: " + " | ".join(partes))
    print("\nPOR DOCUMENTO (fracción de campos correctos)")
    carriles = sorted(resultado["por_carril"])
    print("  doc     " + "  ".join(f"{c:>5}" for c in carriles))
    for doc_id, por_carril in sorted(resultado["por_documento"].items()):
        celdas = [f"{por_carril.get(c, '-'):>5}" for c in carriles]
        print(f"  {doc_id}  " + "  ".join(str(c) for c in celdas))
    print(f"\nfallos detallados: {len(resultado['fallos'])} "
          "(--salida los guarda completos)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("extracciones", help="JSON único o carpeta con doc_NN.json")
    parser.add_argument("--gt", default=str(TAREA / "campos_gt.json"))
    parser.add_argument("--mapeo", default=str(TAREA / "mapeo.json"))
    parser.add_argument("--salida", default=None, help="JSON con el desglose completo")
    args = parser.parse_args()

    gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    mapeo_doc = json.loads(Path(args.mapeo).read_text(encoding="utf-8"))
    extracciones = cargar_extracciones(Path(args.extracciones))
    resultado = puntuar(extracciones, gt, mapeo_doc["mapeo"])
    imprimir(resultado, mapeo_doc.get("carriles", {}))
    if args.salida:
        Path(args.salida).write_text(
            json.dumps(resultado, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8", newline="\n")
        # "->" ASCII: en consolas Windows cp1252 la flecha unicode revienta el print
        print(f"desglose completo -> {args.salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

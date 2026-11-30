"""Benchmark sintético de la capa relacional: genera páginas con GT
perfecto y mide precisión/recall de ``detectar_campos`` + sanidad de bloques.

Geometría sintética PURA (sin modelos, sin imágenes): cada página es una lista
de ``Linea`` con cajas en píxeles, construida con verdad conocida — los pares
etiqueta/valor de los formularios, las líneas de cada párrafo, los títulos.
El recorrido reproduce el del pipeline real río abajo del OCR: las líneas se
BARAJAN, pasan por ``post.ordenar`` (el orden de lectura real, con sus
limitaciones) y de ahí a ``relaciones.agrupar`` + ``detectar_campos`` — así la
medición incluye el acople con el orden de lectura, no un caso de laboratorio.

Corpus (semilla 42, reproducible):

- 10 páginas FORMULARIO, 12 campos conocidos c/u, alternando alineaciones por
  campo: mismo renglón con ``:``, valor debajo, dos pares por fila, rejilla
  sin ``:`` e inline en una sola caja (con cajas de palabra).
- 5 páginas MULTICOLUMNA (2 columnas de párrafos + título): 0 campos de GT —
  todo campo detectado es un falso positivo — y los párrafos no deben
  partirse.
- 5 páginas MIXTAS: título + párrafos + bloque de 4 campos + lista.

Métricas: P/R de campos por categoría (match: etiqueta normalizada exacta +
valor exacto), párrafos no partidos (todas sus líneas en UN bloque) y títulos
tipados ``titulo``. METAS del diseño (docs/DISENO.md) / tarea: P >= 0.85 y R >= 0.75 en
formularios; las mixtas se reportan sin maquillar.

Resultado vigente (semilla 42): formularios P=1.000 R=1.000 (120/120),
mixtas P=1.000 R=1.000 (20/20), multicolumna 0 campos falsos y 25/27
párrafos enteros — los 2 partidos vienen de ``post.ordenar`` (límite
documentado del valle X consistente: dos párrafos de columnas vecinas
desfasados en vertical con solape 0.69 < 0.70 caen a fila-mayor; el corte
no es de esta capa y la protección de campos aguanta: 0 FP también ahí).

Uso:
    .venv\\Scripts\\python.exe benchmark\\relaciones\\generar.py [--salida r.json]

Etiquetas y valores 100 %% sintéticos (ids tipo 202600000926) — nada del
corpus de la carpeta local de datos.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from legereocr.post import ordenar  # noqa: E402
from legereocr.relaciones import agrupar, detectar_campos  # noqa: E402
from legereocr.tipos import Linea, Palabra  # noqa: E402

SEMILLA = 42
ANCHO, ALTO = 1240, 1754          # A4 a ~150 dpi
FRACCION_ANCHO_CHAR = 0.55        # ancho de carácter ~ 0.55 * alto de línea

ETIQUETAS = ["Nombre", "Fecha", "Codigo", "Referencia", "Cantidad", "Ciudad",
             "Telefono", "Categoria", "Estado", "Numero", "Folio", "Serie",
             "Zona", "Nivel", "Turno", "Lote", "Area", "Sector", "Registro",
             "Modelo", "Color", "Peso", "Unidad", "Sede"]
VALORES = ["202600000926", "AB-1234", "12/05/2026", "42", "$1.234.567",
           "Maria Lopez", "X-77-Q", "Norte 4", "verde", "1.500 kg",
           "Bloque 9", "C/4422", "07:30", "Activo", "99-KQ-21", "Modelo K2"]

PALABRAS_RELLENO = ("documento texto general contenido registro datos parte "
                    "seccion pagina linea valor numero forma punto detalle "
                    "grupo orden tipo caso nivel zona menta lugar tiempo "
                    "cosa modo serie clase rango").split()


def _ancho_texto(texto: str, alto: int) -> float:
    return max(len(texto), 1) * FRACCION_ANCHO_CHAR * alto


def _linea(rng: random.Random, texto: str, x: float, y: float, alto: int,
           con_palabras: bool = False) -> Linea:
    x1 = x + _ancho_texto(texto, alto)
    conf = rng.uniform(0.9, 0.995)
    palabras = []
    if con_palabras:
        cursor = x
        ancho_char = FRACCION_ANCHO_CHAR * alto
        for token in texto.split():
            fin = cursor + len(token) * ancho_char
            palabras.append(Palabra(token, (cursor, y, fin, y + alto), conf))
            cursor = fin + ancho_char
    return Linea(texto=texto, caja=(x, y, x1, y + alto), confianza=conf,
                 palabras=palabras)


def _frase(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(PALABRAS_RELLENO) for _ in range(n))


def _parrafo(rng: random.Random, x: float, y: float, ancho_col: float,
             n_lineas: int, alto: int = 26, pitch: int = 36) -> list[Linea]:
    """Párrafo justificado sintético: líneas que llenan la columna (la última corta)."""
    lineas = []
    chars = int(ancho_col / (FRACCION_ANCHO_CHAR * alto))
    for i in range(n_lineas):
        ultima = i == n_lineas - 1
        n_chars = rng.randint(int(chars * 0.45), int(chars * 0.7)) if ultima else chars
        texto = ""
        while len(texto) < n_chars:
            texto += (" " if texto else "") + rng.choice(PALABRAS_RELLENO)
        lineas.append(_linea(rng, texto, x, y + i * pitch, alto))
    return lineas


# ------------------------------- generadores -------------------------------


def generar_formulario(rng: random.Random) -> tuple[list[Linea], list[tuple[str, str]], dict]:
    """Página de formulario: título + 12 campos (alineaciones variadas) + pie."""
    lineas: list[Linea] = []
    gt: list[tuple[str, str]] = []
    titulo = "FICHA " + rng.choice(["GENERAL", "TECNICA", "DE REGISTRO", "BASE"])
    lineas.append(_linea(rng, titulo, rng.uniform(300, 480), 60, 44))
    titulos_gt = [titulo]

    etiquetas = rng.sample(ETIQUETAS, 12)
    y = 180.0
    alto = 28
    i = 0
    while i < 12:
        etiqueta = etiquetas[i]
        valor = rng.choice(VALORES)
        variante = rng.choice(["renglon", "debajo", "doble", "rejilla", "inline"])
        jitter = rng.uniform(-4, 4)
        if variante == "doble" and i + 1 < 12:
            otra, valor2 = etiquetas[i + 1], rng.choice(VALORES)
            lineas.append(_linea(rng, f"{etiqueta}:", 100, y, alto))
            lineas.append(_linea(rng, valor, 280, y + jitter, alto))
            lineas.append(_linea(rng, f"{otra}:", 660, y, alto))
            lineas.append(_linea(rng, valor2, 840, y + jitter, alto))
            gt += [(etiqueta, valor), (otra, valor2)]
            i += 2
        elif variante == "debajo":
            lineas.append(_linea(rng, f"{etiqueta}:", 100, y, alto))
            lineas.append(_linea(rng, valor, 100 + rng.uniform(0, 8),
                                 y + alto + rng.uniform(6, 12), alto))
            gt.append((etiqueta, valor))
            y += alto + 18
            i += 1
        elif variante == "rejilla":
            lineas.append(_linea(rng, etiqueta, 100, y, alto))
            lineas.append(_linea(rng, valor, 460, y + jitter, alto))
            gt.append((etiqueta, valor))
            i += 1
        elif variante == "inline":
            lineas.append(_linea(rng, f"{etiqueta}: {valor}", 100, y, alto,
                                 con_palabras=True))
            gt.append((etiqueta, valor))
            i += 1
        else:                                  # mismo renglón con ":"
            lineas.append(_linea(rng, f"{etiqueta}:", 100, y, alto))
            lineas.append(_linea(rng, valor, 100 + rng.uniform(280, 480),
                                 y + jitter, alto))
            gt.append((etiqueta, valor))
            i += 1
        y += rng.uniform(52, 70)

    pie = _parrafo(rng, 100, y + 80, 1000, 3)
    lineas += pie
    extras = {"titulos": titulos_gt, "parrafos": [[ln.texto for ln in pie]]}
    return lineas, gt, extras


def generar_multicolumna(rng: random.Random) -> tuple[list[Linea], list[tuple[str, str]], dict]:
    """Dos columnas de párrafos + título: 0 campos de GT."""
    lineas: list[Linea] = []
    titulo = "INFORME " + rng.choice(["ANUAL", "GENERAL", "RESUMIDO", "BASE"])
    lineas.append(_linea(rng, titulo, rng.uniform(320, 460), 60, 42))
    parrafos: list[list[str]] = []
    # medianil >= ~2.7 alturas (real en maquetación a 2 columnas): col 1 en
    # [100, 540], col 2 desde 700 — un medianil de ~1 altura es inseparable
    # por proyección para CUALQUIER XY-cut y no mide nada útil
    for x in (100, 700):
        y = 170.0
        for _ in range(rng.randint(2, 3)):
            cuerpo = _parrafo(rng, x, y, 440, rng.randint(5, 8))
            lineas += cuerpo
            parrafos.append([ln.texto for ln in cuerpo])
            y = cuerpo[-1].caja[3] + rng.uniform(60, 90)
    return lineas, [], {"titulos": [titulo], "parrafos": parrafos}


def generar_mixta(rng: random.Random) -> tuple[list[Linea], list[tuple[str, str]], dict]:
    """Título + párrafo + bloque de 4 campos + lista + párrafo."""
    lineas: list[Linea] = []
    gt: list[tuple[str, str]] = []
    titulo = "ACUERDO " + rng.choice(["MARCO", "GENERAL", "BASE", "TIPO"])
    lineas.append(_linea(rng, titulo, rng.uniform(320, 480), 60, 42))

    p1 = _parrafo(rng, 100, 170, 1000, rng.randint(4, 6))
    lineas += p1
    y = p1[-1].caja[3] + 70

    alto = 28
    for etiqueta in rng.sample(ETIQUETAS, 4):
        valor = rng.choice(VALORES)
        lineas.append(_linea(rng, f"{etiqueta}:", 100, y, alto))
        lineas.append(_linea(rng, valor, 100 + rng.uniform(300, 460),
                             y + rng.uniform(-4, 4), alto))
        gt.append((etiqueta, valor))
        y += rng.uniform(52, 68)

    y += 60
    items = [f"{i + 1}. {_frase(rng, rng.randint(4, 7))}" for i in range(4)]
    for i, item in enumerate(items):
        lineas.append(_linea(rng, item, 130, y + i * 38, 26))
    y += 4 * 38 + 70

    p2 = _parrafo(rng, 100, y, 1000, rng.randint(3, 5))
    lineas += p2
    return lineas, gt, {"titulos": [titulo],
                        "parrafos": [[ln.texto for ln in p1],
                                     [ln.texto for ln in p2]]}


# -------------------------------- medición --------------------------------


def _normalizar(texto: str) -> str:
    return " ".join(texto.replace(":", " ").split()).casefold()


def medir_pagina(lineas: list[Linea], gt: list[tuple[str, str]],
                 extras: dict, rng: random.Random) -> dict:
    """Baraja → ordena → agrupa → detecta; compara contra el GT de la página."""
    barajadas = list(lineas)
    rng.shuffle(barajadas)
    ordenadas = ordenar(barajadas, ANCHO, ALTO)
    bloques = agrupar(ordenadas, ANCHO, ALTO)
    detectados = detectar_campos(bloques)

    esperados = {(_normalizar(e), _normalizar(v)) for e, v in gt}
    vistos = {(_normalizar(c.etiqueta), _normalizar(c.valor)) for c in detectados}
    tp = len(esperados & vistos)
    fp = len(vistos - esperados)
    fn = len(esperados - vistos)

    # sanidad de bloques: párrafos no partidos y títulos tipados
    texto_a_bloque: dict[int, int] = {}
    for i, bloque in enumerate(bloques):
        for linea in bloque.lineas:
            texto_a_bloque[id(linea)] = i
    por_texto = {}
    for linea in ordenadas:
        por_texto.setdefault(linea.texto, []).append(linea)
    parrafos_ok = 0
    for parrafo in extras.get("parrafos", []):
        indices = set()
        for texto in parrafo:
            for linea in por_texto.get(texto, []):
                indices.add(texto_a_bloque.get(id(linea), -1))
        parrafos_ok += int(len(indices) == 1 and -1 not in indices)
    titulos_ok = 0
    for titulo in extras.get("titulos", []):
        for linea in por_texto.get(titulo, []):
            bloque = bloques[texto_a_bloque[id(linea)]]
            titulos_ok += int(bloque.tipo == "titulo")
    return {"tp": tp, "fp": fp, "fn": fn,
            "fp_detalle": sorted(vistos - esperados)[:6],
            "fn_detalle": sorted(esperados - vistos)[:6],
            "parrafos": len(extras.get("parrafos", [])),
            "parrafos_ok": parrafos_ok,
            "titulos": len(extras.get("titulos", [])),
            "titulos_ok": titulos_ok}


def _agregar(resultados: list[dict]) -> dict:
    tp = sum(r["tp"] for r in resultados)
    fp = sum(r["fp"] for r in resultados)
    fn = sum(r["fn"] for r in resultados)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {"paginas": len(resultados), "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4) if precision is not None else None,
            "recall": round(recall, 4) if recall is not None else None,
            "parrafos": sum(r["parrafos"] for r in resultados),
            "parrafos_ok": sum(r["parrafos_ok"] for r in resultados),
            "titulos": sum(r["titulos"] for r in resultados),
            "titulos_ok": sum(r["titulos_ok"] for r in resultados)}


def correr() -> dict:
    rng = random.Random(SEMILLA)
    categorias = {
        "formulario": [generar_formulario(rng) for _ in range(10)],
        "multicolumna": [generar_multicolumna(rng) for _ in range(5)],
        "mixta": [generar_mixta(rng) for _ in range(5)],
    }
    informe: dict = {"semilla": SEMILLA}
    for nombre, paginas in categorias.items():
        resultados = [medir_pagina(lineas, gt, extras, rng)
                      for lineas, gt, extras in paginas]
        agregado = _agregar(resultados)
        agregado["detalle_fp"] = [d for r in resultados for d in r["fp_detalle"]][:10]
        agregado["detalle_fn"] = [d for r in resultados for d in r["fn_detalle"]][:10]
        informe[nombre] = agregado
    return informe


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--salida", metavar="SALIDA.json", default=None)
    args = parser.parse_args()

    informe = correr()
    for nombre in ("formulario", "multicolumna", "mixta"):
        r = informe[nombre]
        p = "n/a" if r["precision"] is None else f"{r['precision']:.3f}"
        rec = "n/a" if r["recall"] is None else f"{r['recall']:.3f}"
        print(f"{nombre:13s} ({r['paginas']:2d} pág): P={p} R={rec} "
              f"tp={r['tp']} fp={r['fp']} fn={r['fn']} | "
              f"párrafos enteros {r['parrafos_ok']}/{r['parrafos']} | "
              f"títulos tipados {r['titulos_ok']}/{r['titulos']}")
        if r["detalle_fp"]:
            print(f"  FP: {r['detalle_fp']}")
        if r["detalle_fn"]:
            print(f"  FN: {r['detalle_fn']}")
    form = informe["formulario"]
    meta = (form["precision"] is not None and form["precision"] >= 0.85
            and form["recall"] is not None and form["recall"] >= 0.75)
    print(f"META formularios (P>=0.85, R>=0.75): {'CUMPLIDA' if meta else 'NO CUMPLIDA'}")

    if args.salida:
        Path(args.salida).write_text(
            json.dumps(informe, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8")
        print(f"informe escrito en {args.salida}")
    return 0 if meta else 1


if __name__ == "__main__":
    sys.exit(main())

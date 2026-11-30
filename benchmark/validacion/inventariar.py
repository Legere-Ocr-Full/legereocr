"""Inventario rápido de la carpeta local de datos y muestra estratificada para fase 4.

Recorre las 51 carpetas de contratos (SOLO LECTURA, jamás escribe allí),
clasifica cada PDF con pypdfium2 SIN renderizar nada (nº de páginas + chars de
texto nativo de las dos primeras páginas) y selecciona una muestra
estratificada reproducible (semilla fija) repartida entre el máximo de
carpetas distintas.

Categorías de PDF (umbral del contrato de ingesta: 50 chars):
- nativo:         >50 chars no-blancos por página en las páginas sondeadas
- escaneado:      <=50 chars en todas las sondeadas
- hibrido:        mezcla (solo posible con >=2 páginas)
- error_apertura: corrupto, cifrado o con 0 páginas

Rasgos raros registrados (oro para robustez): cifrado, sin_paginas,
gigante (>50 MB), pagina_ilegible.

Salidas (en esta carpeta, gitignorada — los nombres de archivo del corpus
son datos sensibles y no se versionan):
- inventario.json : radiografía completa por archivo y por carpeta
- muestra.json    : muestra estratificada + resumen global del inventario

Uso:
    .venv\\Scripts\\python.exe benchmark\\validacion\\inventariar.py [--raiz RUTA] [--reusar]
    (la raíz del corpus real también sale de LEGERE_CORPUS_REAL; sin ninguna, falla)

``--reusar`` re-muestrea desde un inventario.json existente sin re-escanear.
"""

import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pypdfium2 as pdfium

VAR_CORPUS_REAL = "LEGERE_CORPUS_REAL"
# Sin ruta cableada: el corpus real nunca viaja con el repo. Se indica con la
# variable de entorno o con --raiz (una carpeta propia de documentos).
_crudo_corpus = os.environ.get(VAR_CORPUS_REAL, "").strip()
RAIZ_DESCARGAS = Path(_crudo_corpus) if _crudo_corpus else None
DIR_SALIDA = Path(__file__).resolve().parent

EXT_PDF = {".pdf"}
EXT_IMAGEN = {".jpg", ".jpeg", ".png"}

# Umbral del contrato de ingesta: una página con más de esto tiene texto útil.
UMBRAL_CHARS = 50
# Páginas sondeadas por PDF (las primeras): suficiente para clasificar rápido.
PAGINAS_SONDA = 2
GIGANTE_BYTES = 50 * 1024 * 1024

SEMILLA = 42
# Cuotas de la muestra. "raro" = error_apertura o con rasgos (cifrado,
# sin_paginas, gigante...). Los déficits se rellenan con escaneados.
CUOTAS = {"escaneado": 12, "nativo": 8, "hibrido": 5, "raro": 3, "imagen": 4}


# ---------------------------------------------------------------- inventario

def _chars_no_blancos(texto: str) -> int:
    """Caracteres no-blancos: inmune a capas de texto que son puro espacio."""
    return len("".join(texto.split()))


def _texto_pagina(doc: pdfium.PdfDocument, indice: int) -> int:
    """Chars no-blancos de la capa de texto de una página; -1 si es ilegible."""
    try:
        pagina = doc[indice]
    except Exception:
        return -1
    try:
        textpage = pagina.get_textpage()
        try:
            return _chars_no_blancos(textpage.get_text_bounded() or "")
        finally:
            textpage.close()
    except Exception:
        return -1
    finally:
        pagina.close()


def clasificar_pdf(ruta: Path, tamano: int) -> dict:
    """Clasificación rápida de un PDF: solo metadatos y texto, cero render."""
    info = {"categoria": "error_apertura", "n_paginas": None,
            "chars_paginas": [], "rasgos": [], "error": None}
    if tamano > GIGANTE_BYTES:
        info["rasgos"].append("gigante")
    try:
        doc = pdfium.PdfDocument(ruta)
    except Exception as exc:
        mensaje = str(exc)
        if "password" in mensaje.lower() or "contrase" in mensaje.lower():
            info["rasgos"].append("cifrado")
        info["error"] = mensaje
        return info
    try:
        n_paginas = len(doc)
        info["n_paginas"] = n_paginas
        if n_paginas == 0:
            info["rasgos"].append("sin_paginas")
            info["error"] = "el PDF no tiene páginas"
            return info
        chars = [_texto_pagina(doc, i) for i in range(min(PAGINAS_SONDA, n_paginas))]
        info["chars_paginas"] = chars
        if any(c < 0 for c in chars):
            info["rasgos"].append("pagina_ilegible")
            info["error"] = "alguna página sondeada es ilegible"
            return info
        con_texto = [c > UMBRAL_CHARS for c in chars]
        if all(con_texto):
            info["categoria"] = "nativo"
        elif not any(con_texto):
            info["categoria"] = "escaneado"
        else:
            info["categoria"] = "hibrido"
        return info
    except Exception as exc:
        info["error"] = str(exc)
        return info
    finally:
        try:
            doc.close()
        except Exception:
            pass


def _listar_archivos(raiz: Path) -> list[tuple[Path, str]]:
    """(ruta, carpeta_raiz) de todos los .pdf e imágenes, en orden estable."""
    archivos = []
    for ruta in sorted(raiz.rglob("*")):
        if not ruta.is_file():
            continue
        ext = ruta.suffix.lower()
        if ext not in EXT_PDF | EXT_IMAGEN:
            continue
        rel = ruta.relative_to(raiz)
        carpeta = rel.parts[0] if len(rel.parts) > 1 else "(raiz)"
        archivos.append((ruta, carpeta))
    return archivos


def inventariar(raiz: Path) -> list[dict]:
    """Inventario completo del corpus: un dict por archivo (PDF o imagen)."""
    archivos = _listar_archivos(raiz)
    n_pdfs = sum(1 for r, _ in archivos if r.suffix.lower() in EXT_PDF)
    print(f"Inventariando {len(archivos)} archivos ({n_pdfs} PDFs) en {raiz} ...",
          flush=True)
    inventario, procesados, t0 = [], 0, time.perf_counter()
    for ruta, carpeta in archivos:
        try:
            tamano = ruta.stat().st_size
        except OSError as exc:
            tamano = -1
            item = {"categoria": "error_apertura", "n_paginas": None,
                    "chars_paginas": [], "rasgos": [], "error": f"stat: {exc}"}
        else:
            if ruta.suffix.lower() in EXT_PDF:
                item = clasificar_pdf(ruta, tamano)
            else:
                item = {"categoria": "imagen", "n_paginas": 1,
                        "chars_paginas": [], "rasgos": [], "error": None}
                if tamano > GIGANTE_BYTES:
                    item["rasgos"].append("gigante")
        item.update({
            "ruta": str(ruta),
            "carpeta": carpeta,
            "tipo": "pdf" if ruta.suffix.lower() in EXT_PDF else "imagen",
            "extension": ruta.suffix.lower(),
            "tamano_bytes": tamano,
        })
        inventario.append(item)
        procesados += 1
        if procesados % 200 == 0:
            print(f"  {procesados}/{len(archivos)} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    print(f"Inventario completo en {time.perf_counter() - t0:.1f}s", flush=True)
    return inventario


def resumir(inventario: list[dict], raiz: Path, duracion_s: float) -> dict:
    """Radiografía global del corpus: totales, categorías y desglose por carpeta."""
    pdfs = [it for it in inventario if it["tipo"] == "pdf"]
    imagenes = [it for it in inventario if it["tipo"] == "imagen"]
    por_carpeta: dict[str, dict] = defaultdict(lambda: {
        "pdfs": 0, "imagenes": 0, "escaneado": 0, "nativo": 0, "hibrido": 0,
        "error_apertura": 0, "paginas": 0, "mb": 0.0})
    for it in inventario:
        c = por_carpeta[it["carpeta"]]
        c["pdfs" if it["tipo"] == "pdf" else "imagenes"] += 1
        if it["tipo"] == "pdf":
            c[it["categoria"]] += 1
            c["paginas"] += it["n_paginas"] or 0
        c["mb"] += max(it["tamano_bytes"], 0) / 1e6
    for c in por_carpeta.values():
        c["mb"] = round(c["mb"], 1)
    rasgos = Counter(r for it in pdfs for r in it["rasgos"])
    return {
        "raiz": str(raiz),
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duracion_s": round(duracion_s, 1),
        "umbral_chars_pagina": UMBRAL_CHARS,
        "paginas_sondeadas_por_pdf": PAGINAS_SONDA,
        "pdfs": {
            "total": len(pdfs),
            "por_categoria": dict(Counter(it["categoria"] for it in pdfs)),
            "rasgos": dict(rasgos),
            "paginas_totales": sum(it["n_paginas"] or 0 for it in pdfs),
            "mb_totales": round(sum(max(it["tamano_bytes"], 0) for it in pdfs) / 1e6, 1),
        },
        "imagenes": {
            "total": len(imagenes),
            "por_extension": dict(Counter(it["extension"] for it in imagenes)),
        },
        "carpetas": len(por_carpeta),
        "por_carpeta": {k: dict(v) for k, v in sorted(por_carpeta.items())},
    }


# ------------------------------------------------------------------ muestra

def _repartir(candidatos: list[dict], cuota: int,
              carpetas_usadas: set[str]) -> list[dict]:
    """Elige ``cuota`` items repartidos entre el máximo de carpetas distintas.

    Round-robin por carpeta, visitando primero las carpetas aún no usadas por
    estratos anteriores. Determinista bajo la semilla global de ``random``.
    """
    por_carpeta: dict[str, list[dict]] = defaultdict(list)
    for it in candidatos:
        por_carpeta[it["carpeta"]].append(it)
    for lista in por_carpeta.values():
        random.shuffle(lista)
    nuevas = sorted(c for c in por_carpeta if c not in carpetas_usadas)
    repetidas = sorted(c for c in por_carpeta if c in carpetas_usadas)
    random.shuffle(nuevas)
    random.shuffle(repetidas)
    orden = nuevas + repetidas
    elegidos: list[dict] = []
    while len(elegidos) < cuota and any(por_carpeta[c] for c in orden):
        for carpeta in orden:
            if len(elegidos) >= cuota:
                break
            if por_carpeta[carpeta]:
                elegidos.append(por_carpeta[carpeta].pop())
    carpetas_usadas.update(it["carpeta"] for it in elegidos)
    return elegidos


def _tipo_raro(it: dict) -> str:
    for rasgo in ("cifrado", "sin_paginas", "pagina_ilegible", "gigante"):
        if rasgo in it["rasgos"]:
            return rasgo
    return "error_apertura"


def _elegir_raros(candidatos: list[dict], cuota: int,
                  carpetas_usadas: set[str]) -> list[dict]:
    """Prioriza variedad de rasgo (cifrado, 0 páginas, ilegible, gigante, error)."""
    cubos: dict[str, list[dict]] = defaultdict(list)
    for it in candidatos:
        cubos[_tipo_raro(it)].append(it)
    for lista in cubos.values():
        lista.sort(key=lambda it: it["ruta"])
        random.shuffle(lista)
    orden_tipos = ["cifrado", "sin_paginas", "pagina_ilegible",
                   "error_apertura", "gigante"]
    elegidos: list[dict] = []
    while len(elegidos) < cuota and any(cubos.values()):
        for tipo in orden_tipos:
            if len(elegidos) >= cuota:
                break
            if cubos[tipo]:
                elegidos.append(cubos[tipo].pop())
    carpetas_usadas.update(it["carpeta"] for it in elegidos)
    return elegidos


def seleccionar_muestra(inventario: list[dict], semilla: int = SEMILLA) -> list[dict]:
    """Muestra estratificada reproducible repartida entre carpetas distintas."""
    random.seed(semilla)
    inventario = sorted(inventario, key=lambda it: it["ruta"])
    elegidas: set[str] = set()
    carpetas_usadas: set[str] = set()
    muestra: list[dict] = []

    def _marcar(items: list[dict], estrato: str) -> None:
        for it in items:
            entrada = dict(it)
            entrada["estrato"] = estrato
            entrada["tamano_mb"] = round(max(it["tamano_bytes"], 0) / 1e6, 2)
            muestra.append(entrada)
            elegidas.add(it["ruta"])

    # 1) Raros primero: son escasos y oro para robustez; que nadie los consuma.
    raros = [it for it in inventario if it["tipo"] == "pdf"
             and (it["categoria"] == "error_apertura" or it["rasgos"])]
    _marcar(_elegir_raros(raros, CUOTAS["raro"], carpetas_usadas), "raro")

    # 2) Estratos restantes ordenados por escasez de carpetas (ascendente):
    #    los que viven en pocas carpetas eligen primero, para que los
    #    abundantes no les quiten carpetas nuevas y el total de carpetas
    #    distintas de la muestra sea máximo.
    def _pool(nombre: str) -> list[dict]:
        if nombre == "imagen":
            return [it for it in inventario
                    if it["tipo"] == "imagen" and it["ruta"] not in elegidas]
        return [it for it in inventario if it["tipo"] == "pdf"
                and it["categoria"] == nombre and it["ruta"] not in elegidas]

    estratos = sorted(
        ("escaneado", "nativo", "hibrido", "imagen"),
        key=lambda nombre: (len({it["carpeta"] for it in _pool(nombre)}), nombre))
    for nombre in estratos:
        pool, cuota = _pool(nombre), CUOTAS[nombre]
        if nombre == "imagen":
            # Si hay PNG (formato minoritario del corpus), garantizar uno.
            pngs = sorted((it for it in pool if it["extension"] == ".png"),
                          key=lambda it: it["ruta"])
            if pngs and cuota > 0:
                _marcar(pngs[:1], "imagen")
                carpetas_usadas.add(pngs[0]["carpeta"])
                cuota -= 1
                pool = [it for it in pool if it["ruta"] not in elegidas]
        _marcar(_repartir(pool, cuota, carpetas_usadas), nombre)

    # 4) Déficit de cualquier estrato → rellenar con escaneados (regla del plan).
    objetivo = sum(CUOTAS.values())
    if len(muestra) < objetivo:
        pool = [it for it in inventario if it["tipo"] == "pdf"
                and it["categoria"] == "escaneado" and it["ruta"] not in elegidas]
        _marcar(_repartir(pool, objetivo - len(muestra), carpetas_usadas),
                "escaneado_relleno")
    return muestra


# --------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raiz", type=Path, default=RAIZ_DESCARGAS,
                        help="raíz de la carpeta local de datos (solo lectura)")
    parser.add_argument("--salida", type=Path, default=DIR_SALIDA,
                        help="carpeta de salida de inventario.json y muestra.json")
    parser.add_argument("--semilla", type=int, default=SEMILLA)
    parser.add_argument("--reusar", action="store_true",
                        help="re-muestrear desde inventario.json sin re-escanear")
    args = parser.parse_args(argv)

    ruta_inventario = args.salida / "inventario.json"
    ruta_muestra = args.salida / "muestra.json"
    args.salida.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if args.reusar and ruta_inventario.exists():
        datos = json.loads(ruta_inventario.read_text(encoding="utf-8"))
        inventario, resumen = datos["archivos"], datos["resumen"]
        print(f"Inventario reutilizado: {len(inventario)} archivos", flush=True)
    else:
        if args.raiz is None or not args.raiz.is_dir():
            print(f"ERROR: indique la raíz del corpus real con --raiz o la variable "
                  f"{VAR_CORPUS_REAL} (dada: {args.raiz})", file=sys.stderr)
            return 2
        inventario = inventariar(args.raiz)
        resumen = resumir(inventario, args.raiz, time.perf_counter() - t0)
        ruta_inventario.write_text(
            json.dumps({"resumen": resumen, "archivos": inventario},
                       ensure_ascii=False, indent=1),
            encoding="utf-8")
        print(f"Escrito {ruta_inventario}", flush=True)

    print("\nDistribución de PDFs por categoría:")
    for cat, n in sorted(resumen["pdfs"]["por_categoria"].items()):
        print(f"  {cat:15s} {n:5d}")
    if resumen["pdfs"]["rasgos"]:
        print("Rasgos raros:", resumen["pdfs"]["rasgos"])
    print(f"Imágenes: {resumen['imagenes']['total']} "
          f"{resumen['imagenes']['por_extension']}")
    print(f"Páginas totales: {resumen['pdfs']['paginas_totales']} | "
          f"{resumen['pdfs']['mb_totales']} MB en {resumen['carpetas']} carpetas")

    muestra = seleccionar_muestra(inventario, args.semilla)
    estadisticas = {
        "n": len(muestra),
        "por_estrato": dict(Counter(it["estrato"] for it in muestra)),
        "por_categoria": dict(Counter(it["categoria"] for it in muestra)),
        "carpetas_distintas": len({it["carpeta"] for it in muestra}),
        "paginas_totales": sum(it["n_paginas"] or 0 for it in muestra),
        "mb_totales": round(sum(it["tamano_mb"] for it in muestra), 1),
    }
    ruta_muestra.write_text(
        json.dumps({
            "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "semilla": args.semilla,
            "cuotas": CUOTAS,
            "estadisticas_muestra": estadisticas,
            "muestra": muestra,
            "resumen_inventario": resumen,
        }, ensure_ascii=False, indent=1),
        encoding="utf-8")

    print(f"\nMuestra: {estadisticas['n']} items "
          f"({estadisticas['carpetas_distintas']} carpetas distintas, "
          f"{estadisticas['paginas_totales']} páginas, "
          f"{estadisticas['mb_totales']} MB)")
    print("Por estrato:", estadisticas["por_estrato"])
    print(f"Escrito {ruta_muestra}")
    return 0


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(errors="replace")
    sys.exit(main())

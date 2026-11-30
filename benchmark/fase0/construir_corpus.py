"""Construye el corpus fase 0 con ground truth: nativos renderizados + sintéticos.

Dos fuentes de pares (imagen, gt_texto), todas con id sintético ``gt_NNN``:

1. **Nativas (GT gratis)**: páginas de PDFs nativos del inventario de la carpeta local de datos
   (``benchmark/validacion/inventario.json``) con >300 caracteres de capa de
   texto. El texto nativo ES el ground truth, PERO reconstruido en ORDEN
   VISUAL (``extraer_gt_visual``): el orden del stream de contenido de los
   PDFs de oficina no es el orden de lectura (medido: 23/28 páginas daban CER
   0.17-1.04 con OCR esencialmente correcto). La página se renderiza a 300 DPI
   con pypdfium2 (reutilizando la ingesta de la librería). PRIVACIDAD: ni el
   nombre ni la ruta real aparecen en NINGÚN artefacto — cada página se
   identifica por ``origen_hash`` (sha1 truncado de ruta|página, irreversible);
   la ruta real solo se LEE del inventario (carpeta gitignorada).
2. **Sintéticas (GT perfecto)**: páginas PIL con texto español controlado
   (párrafos contractuales, tabla simple, listas, cifras/fechas/NITs FICTICIOS,
   9 familias tipográficas y varios tamaños). El GT es exactamente lo dibujado.

Sobre cada base se generan 4 variantes: ``limpia`` (render intacto) y tres
degradaciones augraphy reproducibles (``leve``/``media``/``fuerte``) con
efectos realistas de oficina: inclinación hasta ±3°, brillo, sombras de
escáner, ruido de fotocopia, tinta pobre, dobleces y artefactos JPEG. La
semilla de cada variante deriva de (SEMILLA, id, nivel) — re-ejecutar produce
bytes idénticos. Las degradadas se guardan en escala de grises (una fotocopia
no tiene color y el PNG pesa 3x menos); la limpia conserva el color del render.

Salidas (todo bajo ``benchmark/fase0/corpus/``, carpeta gitignorada):

- ``imagenes/gt_NNN__<nivel>.png``
- ``gt/gt_NNN.txt`` (UTF-8)
- ``manifest.json``: registro completo de pares, pipelines y parámetros —
  sin un solo nombre/ruta real.

Reposición de GT sucio: ``validar_corpus.py --marcar-exclusiones`` apunta los
``origen_hash`` malos en ``exclusiones.json``; re-ejecutar este script los
salta y toma deterministamente los siguientes candidatos.

Uso:
  .venv\\Scripts\\python.exe benchmark\\fase0\\construir_corpus.py            # todo
  ... construir_corpus.py --fase render                                       # solo bases + GT
  ... construir_corpus.py --fase degradar                                     # solo degradaciones
  ... construir_corpus.py --solo-sinteticas                                   # sin corpus real

Sin ``benchmark/validacion/inventario.json`` (un clon sin el corpus real) se construye
solo la parte sintética: sirve para correr la compuerta, pero sus cifras NO son
comparables con las de referencia, que incluyen las 28 bases nativas.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import time
import unicodedata
import warnings
import zlib
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RAIZ = Path(__file__).resolve().parents[2]
AQUI = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from legereocr.ingesta import pdf as ingesta_pdf          # noqa: E402
from legereocr.ingesta.pdf import IngestaError            # noqa: E402

SEMILLA = 42
N_PDFS = 25                 # PDFs nativos distintos como máximo en la 1ª pasada
BASES_NATIVAS = 28          # páginas nativas objetivo (1-2 por PDF)
N_SINTETICAS = 15
CHARS_MIN_PAGINA = 300      # exigencia de GT por página nativa
DPI = 300
LADO_MAX_RENDER_PX = 4600   # legal a 300 DPI; páginas más grandes (planos) se saltan
MAX_PAGINAS_SONDEO = 20     # páginas exploradas por PDF al elegir
NIVELES = ("limpia", "leve", "media", "fuerte")
TOPE_CORPUS_MB = 800        # tope DURO del enunciado
SINTETICO_PX = (2550, 3300)  # carta a 300 DPI

INVENTARIO = RAIZ / "benchmark" / "validacion" / "inventario.json"
DIR_CORPUS = AQUI / "corpus"
ARCHIVO_EXCLUSIONES = AQUI / "exclusiones.json"


# ----------------------------- utilidades comunes -----------------------------


def hash_origen(ruta: str, pagina: int) -> str:
    """Identificador irreversible de una página real: jamás se guarda la ruta."""
    return hashlib.sha1(f"{ruta}|{pagina}".encode("utf-8")).hexdigest()[:12]


def semilla_variante(gt_id: str, nivel: str) -> int:
    """Semilla determinista por (SEMILLA global, item, nivel)."""
    return zlib.crc32(f"{SEMILLA}|{gt_id}|{nivel}".encode("utf-8")) & 0xFFFFFFFF


def guardar_png(ruta: Path, imagen: np.ndarray) -> int:
    """PNG vía imencode+tofile (rutas unicode en Windows); devuelve bytes escritos."""
    if imagen.dtype != np.uint8:
        imagen = np.clip(imagen, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", imagen)
    if not ok:
        raise RuntimeError(f"no se pudo codificar {ruta.name}")
    buf.tofile(str(ruta))
    return buf.size


def leer_png(ruta: Path) -> np.ndarray:
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    img = cv2.imdecode(datos, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"no se pudo decodificar {ruta}")
    return img


# --------------------------- GT nativo: saneo/filtro ---------------------------

# Además de alfanuméricos (que ya cubren tildes y ñ), puntuación habitual de
# documentos administrativos en español. Páginas con >5 % fuera de esto suelen
# ser fuentes con ToUnicode roto o contenido no textual: GT no confiable.
_PUNTUACION_TIPICA = set(" \n.,;:()[]{}<>-–—_/\\$%&\"'`´¿?¡!ºª°#@*+=|·•…™®©§\t")


def sanear_gt_nativo(texto: str) -> str | None:
    """GT saneado de una capa nativa, o ``None`` si la página no sirve.

    Filtros baratos (el caro es la validación OCR posterior): longitud mínima,
    casi nada de caracteres de control/privados/U+FFFD, ≥95 % de caracteres
    típicos del español administrativo y pocas líneas ultracortas.

    El filtro de líneas ultracortas (<3 chars) caza FORMULARIOS de casillas:
    sus marcas "X" salen del stream en un orden que no es el orden visual de
    lectura (medido: CER 0.43 en una página así con OCR perfecto) — GT inútil.
    """
    texto = unicodedata.normalize("NFC", texto.replace("\r\n", "\n").replace("\r", "\n"))
    lineas = [linea.strip() for linea in texto.split("\n")]
    lineas = [linea for linea in lineas if linea]
    texto = "\n".join(lineas)
    contenido = texto.replace("\n", " ")
    if len(contenido) <= CHARS_MIN_PAGINA:
        return None
    if sum(1 for linea in lineas if len(linea) < 3) > 0.12 * len(lineas):
        return None
    raros = tipicos = 0
    for c in texto:
        cat = unicodedata.category(c)
        if c == "�" or cat in ("Co", "Cs", "Cn") or (cat == "Cc" and c not in "\n\t"):
            raros += 1
        elif c.isalnum() or c in _PUNTUACION_TIPICA:
            tipicos += 1
    if raros / len(texto) > 0.005:
        return None
    if tipicos / len(texto) < 0.95:
        return None
    return texto


# ------------------------- selección de páginas nativas ------------------------


def ordenar_candidatos(inventario: dict, rng: random.Random) -> list[dict]:
    """PDFs nativos prometedores en orden round-robin por carpeta (variedad)."""
    candidatos = [a for a in inventario["archivos"]
                  if a.get("tipo") == "pdf" and a.get("categoria") == "nativo"
                  and not a.get("error")
                  and max(a.get("chars_paginas") or [0]) > CHARS_MIN_PAGINA]
    por_carpeta: dict[str, list[dict]] = {}
    for cand in candidatos:
        por_carpeta.setdefault(cand["carpeta"], []).append(cand)
    for grupo in por_carpeta.values():
        grupo.sort(key=lambda a: a["ruta"])     # base estable antes de barajar
        rng.shuffle(grupo)
    carpetas = sorted(por_carpeta)
    rng.shuffle(carpetas)
    orden: list[dict] = []
    while any(por_carpeta[c] for c in carpetas):
        for c in carpetas:
            if por_carpeta[c]:
                orden.append(por_carpeta[c].pop())
    return orden


def extraer_gt_visual(pagina_pdf) -> str | None:
    """Texto de la página en ORDEN VISUAL: rects de pdfium agrupados en líneas.

    El stream de contenido de los PDFs de oficina (Word + membretes en tabla)
    trae el texto en un orden que NO es el orden de lectura — medido en la
    validación: 23/28 páginas nativas con GT en orden de stream daban CER
    0.17-1.04 con OCR esencialmente correcto. Aquí se reconstruye el orden
    que un lector (y el XY-cut) sigue: fragmentos (``count_rects``) agrupados
    por solape vertical en líneas, líneas de arriba hacia abajo y fragmentos
    de izquierda a derecha. Páginas multicolumna reales seguirán cayendo en
    la validación (XY-cut las lee por columnas) y se descartan: correcto.
    """
    try:
        textpage = pagina_pdf.get_textpage()
    except Exception:
        return None
    try:
        frags = []
        for i in range(textpage.count_rects()):
            izq, abajo, der, arriba = textpage.get_rect(i)
            if der > izq and arriba > abajo:
                frags.append((izq, abajo, der, arriba))
        if not frags:
            return None

        # 1. Agrupar los rects en líneas por solape vertical (>45 % de la
        #    altura menor). Hay PDFs que emiten un rect POR GLIFO: por eso los
        #    rects NO se usan para el texto, solo para delimitar las líneas.
        frags.sort(key=lambda f: (-(f[1] + f[3]) / 2, f[0]))
        lineas: list[list] = []                    # [arriba, abajo, [frags]]
        for frag in frags:
            _, abajo, _, arriba = frag
            for linea in lineas:
                solape = min(linea[0], arriba) - max(linea[1], abajo)
                if solape > 0.45 * min(arriba - abajo, linea[0] - linea[1]):
                    linea[2].append(frag)
                    linea[0] = max(linea[0], arriba)
                    linea[1] = min(linea[1], abajo)
                    break
            else:
                lineas.append([arriba, abajo, [frag]])
        lineas.sort(key=lambda ln: -(ln[0] + ln[1]) / 2)   # arriba hacia abajo

        # 2. El texto de cada línea lo da el PROPIO pdfium sobre la banda
        #    horizontal de la línea (su heurística de espacios sintéticos es
        #    la buena; reconstruir espacios desde cajas de tinta por glifo es
        #    ambiguo). Bandas recortadas al punto medio entre centros de
        #    líneas vecinas para no capturar caracteres de la línea de al lado
        #    (pdfium incluye un carácter si su CENTRO cae en la banda).
        centros = [(ln[0] + ln[1]) / 2 for ln in lineas]
        filas = []
        for i, linea in enumerate(lineas):
            arriba, abajo = linea[0], linea[1]
            if i > 0:
                arriba = min(arriba, (centros[i - 1] + centros[i]) / 2)
            if i < len(lineas) - 1:
                abajo = max(abajo, (centros[i] + centros[i + 1]) / 2)
            izq = min(f[0] for f in linea[2]) - 1.0
            der = max(f[2] for f in linea[2]) + 1.0
            texto = textpage.get_text_bounded(left=izq, bottom=abajo,
                                              right=der, top=arriba)
            if texto and texto.strip():
                filas.append(" ".join(texto.split()))
        return "\n".join(filas) if filas else None
    except Exception:
        return None
    finally:
        textpage.close()


def sondear_pdf(ruta: str) -> list[dict]:
    """Páginas elegibles de un PDF: GT saneado y tamaño de render razonable.

    Reutiliza los criterios EXACTOS de la ingesta (texto útil + página no
    híbrida) sobre las primeras ``MAX_PAGINAS_SONDEO`` páginas. El GT se
    reconstruye en orden visual (``extraer_gt_visual``); si la reconstrucción
    falla se usa el texto del stream tal cual.
    """
    elegibles: list[dict] = []
    with ingesta_pdf._BLOQUEO_PDFIUM:
        doc = ingesta_pdf._abrir(Path(ruta), None)
        try:
            for i in range(min(len(doc), MAX_PAGINAS_SONDEO)):
                try:
                    pagina = doc[i]
                except Exception:
                    continue
                try:
                    ancho_pt, alto_pt = pagina.get_size()
                    if max(ancho_pt, alto_pt, 1.0) * DPI / 72.0 > LADO_MAX_RENDER_PX:
                        continue
                    texto = ingesta_pdf._extraer_texto(pagina)
                    if not ingesta_pdf._texto_util(texto):
                        continue
                    if ingesta_pdf._hibrida_por_imagen(pagina, ancho_pt, alto_pt):
                        continue
                    gt = sanear_gt_nativo(extraer_gt_visual(pagina) or texto)
                    if gt is None:
                        continue
                    elegibles.append({"pagina": i, "gt": gt})
                finally:
                    pagina.close()
        finally:
            doc.close()
    return elegibles


def renderizar_pagina(ruta: str, indice: int) -> np.ndarray:
    """Render BGR a 300 DPI de UNA página, por la ingesta oficial."""
    for pagina in ingesta_pdf.iterar_paginas_pdf(ruta, dpi=DPI,
                                                 paginas=slice(indice, indice + 1)):
        return pagina.cargar_imagen()
    raise IngestaError(f"página {indice} fuera de rango")


def elegir_paginas_nativas(exclusiones: set[str]) -> list[dict]:
    """~25 PDFs variados, 1-2 páginas c/u, saltando exclusiones, hasta 28 bases.

    Devuelve dicts ``{ruta, pagina, gt, origen_hash}`` (la ruta se usa solo en
    memoria para renderizar; NUNCA se escribe).

    Estabilidad bajo exclusiones: el orden de candidatos sale de un RNG propio
    (las exclusiones no lo tocan) y la elección de página DENTRO de cada PDF
    sale de un RNG sembrado por (SEMILLA, ruta). Excluir una página solo cambia
    el pick de SU PDF (toma la siguiente elegible del mismo documento) y, si el
    PDF se queda sin páginas, entra el siguiente candidato del orden — el resto
    del corpus no se mueve entre iteraciones de descarte/reposición.
    """
    inventario = json.loads(INVENTARIO.read_text(encoding="utf-8"))
    orden = ordenar_candidatos(inventario, random.Random(SEMILLA))
    print(f"  candidatos nativos en inventario: {len(orden)}")

    def rng_pdf(ruta: str) -> random.Random:
        return random.Random(f"{SEMILLA}|pagina|{ruta}")

    def tomar(elegibles: list[dict], ruta: str, rng: random.Random) -> list[dict]:
        """Elige una página, la registra y devuelve las sobrantes del PDF."""
        eleccion = rng.choice(elegibles)
        tomadas.append({"ruta": ruta, "pagina": eleccion["pagina"],
                        "gt": eleccion["gt"],
                        "origen_hash": hash_origen(ruta, eleccion["pagina"])})
        return [e for e in elegibles if e["pagina"] != eleccion["pagina"]]

    def elegibles_de(cand: dict) -> list[dict]:
        try:
            elegibles = sondear_pdf(cand["ruta"])
        except Exception:
            return []                 # PDF roto/cifrado: probar el siguiente
        return [e for e in elegibles
                if hash_origen(cand["ruta"], e["pagina"]) not in exclusiones]

    tomadas: list[dict] = []
    extras: list[tuple[dict, list[dict], random.Random]] = []
    pdfs_usados = 0
    restantes = list(orden)
    while restantes and pdfs_usados < N_PDFS and len(tomadas) < BASES_NATIVAS:
        cand = restantes.pop(0)
        elegibles = elegibles_de(cand)
        if not elegibles:
            continue
        rng = rng_pdf(cand["ruta"])
        sobrantes = tomar(elegibles, cand["ruta"], rng)
        pdfs_usados += 1
        if sobrantes:
            extras.append((cand, sobrantes, rng))

    # Segunda página de algunos PDFs hasta completar el objetivo, en un orden
    # pseudoaleatorio ESTABLE (hash de la ruta, no draws compartidos).
    extras.sort(key=lambda t: hashlib.sha1(t[0]["ruta"].encode("utf-8")).hexdigest())
    for cand, sobrantes, rng in extras:
        if len(tomadas) >= BASES_NATIVAS:
            break
        tomar(sobrantes, cand["ruta"], rng)

    # Si las exclusiones dejaron corto el objetivo: más PDFs (1 página c/u).
    while restantes and len(tomadas) < BASES_NATIVAS:
        cand = restantes.pop(0)
        elegibles = elegibles_de(cand)
        if not elegibles:
            continue
        tomar(elegibles, cand["ruta"], rng_pdf(cand["ruta"]))
        pdfs_usados += 1

    print(f"  páginas nativas elegidas: {len(tomadas)} de {pdfs_usados} PDFs")
    return tomadas


# ----------------------------- páginas sintéticas ------------------------------

# (regular, negrita) verificadas en C:\Windows\Fonts; el generador filtra las
# que falten en otra máquina.
_FUENTES = [("arial.ttf", "arialbd.ttf"), ("times.ttf", "timesbd.ttf"),
            ("cour.ttf", "courbd.ttf"), ("calibri.ttf", "calibrib.ttf"),
            ("verdana.ttf", "verdanab.ttf"), ("georgia.ttf", "georgiab.ttf"),
            ("tahoma.ttf", "tahomabd.ttf"), ("segoeui.ttf", "segoeuib.ttf"),
            ("cambria.ttc", "cambriab.ttf")]

ENTIDADES = [
    "ALCALDÍA MUNICIPAL DE VILLAEJEMPLO",
    "SECRETARÍA DE EDUCACIÓN DEL DISTRITO FICTICIO",
    "INSTITUTO NACIONAL DE PRUEBAS TÉCNICAS",
    "EMPRESA DE SERVICIOS PÚBLICOS DEL NORTE S.A. E.S.P.",
    "FUNDACIÓN EJEMPLO PARA EL DESARROLLO SOCIAL",
    "CORPORACIÓN AUTÓNOMA DE LOS RÍOS FICTICIOS",
]
CONTRATISTAS = [
    "SUMINISTROS Y SERVICIOS DEL CARIBE S.A.S.",
    "CONSTRUCTORA LOS ANDES FICTICIA LTDA.",
    "JUAN PÉREZ GÓMEZ",
    "MARÍA RODRÍGUEZ LÓPEZ",
    "COMERCIALIZADORA EL PORVENIR S.A.S.",
    "INGENIERÍA Y PROYECTOS DEL SUR S.A.",
]
OBJETOS = [
    "prestación de servicios profesionales de apoyo a la gestión documental",
    "suministro de elementos de papelería y útiles de oficina",
    "mantenimiento preventivo y correctivo de los equipos de cómputo",
    "interventoría técnica, administrativa y financiera de la obra civil",
    "construcción de la cubierta del polideportivo municipal",
    "capacitación en seguridad y salud en el trabajo para el personal de planta",
]
CIUDADES = ["Bogotá D.C.", "Medellín", "Cali", "Barranquilla", "Bucaramanga",
            "Villaejemplo"]
NOMBRES = ["CARLOS ANDRÉS MARTÍNEZ RUEDA", "LUISA FERNANDA OSPINA DUARTE",
           "JORGE ELIÉCER RAMÍREZ PEÑA", "ÁNGELA PATRICIA MUÑOZ CASTAÑO"]
CARGOS = ["Representante Legal", "Supervisor del Contrato",
          "Secretaria General", "Director Administrativo y Financiero"]
# Cifra y su versión en letras SIEMPRE consistentes (GT verosímil).
VALORES = [
    ("$25.000.000", "VEINTICINCO MILLONES DE PESOS M/CTE"),
    ("$8.450.000", "OCHO MILLONES CUATROCIENTOS CINCUENTA MIL PESOS M/CTE"),
    ("$112.300.500", "CIENTO DOCE MILLONES TRESCIENTOS MIL QUINIENTOS PESOS M/CTE"),
    ("$3.600.000", "TRES MILLONES SEISCIENTOS MIL PESOS M/CTE"),
    ("$47.980.250", "CUARENTA Y SIETE MILLONES NOVECIENTOS OCHENTA MIL DOSCIENTOS CINCUENTA PESOS M/CTE"),
]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]

PLANTILLAS_PARRAFO = [
    "Entre los suscritos, {entidad}, identificada con NIT {nit}, representada legalmente por {nombre}, "
    "y {contratista}, identificado(a) con NIT {nit2}, se celebra el presente contrato cuyo objeto es la "
    "{objeto}, el cual se regirá por las cláusulas siguientes y, en lo no previsto en ellas, por las "
    "normas civiles y comerciales vigentes.",
    "CLÁUSULA PRIMERA. OBJETO: El contratista se obliga para con la entidad a ejecutar la {objeto}, "
    "de conformidad con la propuesta presentada el {fecha}, documento que hace parte integral del "
    "presente contrato para todos los efectos legales.",
    "CLÁUSULA SEGUNDA. VALOR Y FORMA DE PAGO: El valor del presente contrato asciende a la suma de "
    "{valor} ({valor_letras}), incluidos todos los impuestos, tasas y contribuciones a que haya lugar, "
    "que la entidad pagará en {n} cuotas mensuales iguales previa certificación de cumplimiento "
    "expedida por el supervisor.",
    "CLÁUSULA TERCERA. PLAZO DE EJECUCIÓN: El plazo de ejecución del presente contrato será de {n} "
    "meses contados a partir de la suscripción del acta de inicio, previa expedición del registro "
    "presupuestal No. {registro} del {fecha}.",
    "El supervisor designado verificará el cumplimiento de las obligaciones pactadas y dejará "
    "constancia escrita de las actividades ejecutadas durante el período comprendido entre el {fecha} "
    "y el {fecha2}, conforme al cronograma aprobado por las partes.",
    "La presente certificación se expide a solicitud del interesado en {ciudad}, el {fecha}, para los "
    "trámites administrativos a que haya lugar, y no compromete responsabilidad adicional alguna de "
    "la entidad ni de sus funcionarios.",
    "Que de conformidad con el artículo 209 de la Constitución Política, la función administrativa "
    "está al servicio de los intereses generales y se desarrolla con fundamento en los principios de "
    "igualdad, moralidad, eficacia, economía, celeridad, imparcialidad y publicidad.",
    "Para constancia de lo anterior, se firma el presente documento en la ciudad de {ciudad}, a los "
    "{dia} días del mes de {mes} de {anio}, en dos ejemplares del mismo tenor y valor probatorio, "
    "con destino a las partes que en él intervienen.",
    "El contratista declara bajo la gravedad del juramento que no se encuentra incurso en ninguna de "
    "las causales de inhabilidad o incompatibilidad previstas en la ley, y que los recursos que "
    "percibe no provienen de actividades ilícitas.",
]
ITEMS_LISTA = [
    "Verificar el cumplimiento del cronograma de actividades aprobado.",
    "Presentar informe mensual de ejecución física y financiera.",
    "Acreditar el pago de aportes al sistema de seguridad social integral.",
    "Entregar los productos pactados en los plazos establecidos.",
    "Atender las observaciones formuladas por la supervisión.",
    "Mantener vigentes las garantías exigidas durante la ejecución.",
    "Custodiar la documentación generada durante la vigencia del contrato.",
]
CONCEPTOS_TABLA = [
    "Honorarios profesionales", "Papelería y útiles", "Equipos de cómputo",
    "Transporte y viáticos", "Material didáctico", "Servicios de impresión",
    "Licencias de software", "Mantenimiento general",
]


def _fuentes_disponibles() -> list[tuple[str, str]]:
    base = Path(r"C:\Windows\Fonts")
    pares = [(r, b) for r, b in _FUENTES if (base / r).exists() and (base / b).exists()]
    if not pares:
        raise SystemExit("no hay fuentes TTF disponibles para las páginas sintéticas")
    return pares


def _nit(rng: random.Random) -> str:
    return (f"9{rng.randint(0, 9)}{rng.randint(0, 9)}."
            f"{rng.randint(0, 999):03d}.{rng.randint(0, 999):03d}-{rng.randint(0, 9)}")


def _fecha(rng: random.Random) -> str:
    return f"{rng.randint(1, 28)} de {rng.choice(MESES)} de {rng.randint(2020, 2026)}"


def _rellenar(plantilla: str, rng: random.Random) -> str:
    valor, valor_letras = rng.choice(VALORES)
    return plantilla.format(
        entidad=rng.choice(ENTIDADES), contratista=rng.choice(CONTRATISTAS),
        objeto=rng.choice(OBJETOS), ciudad=rng.choice(CIUDADES),
        nombre=rng.choice(NOMBRES), nit=_nit(rng), nit2=_nit(rng),
        fecha=_fecha(rng), fecha2=_fecha(rng), valor=valor,
        valor_letras=valor_letras, n=rng.randint(2, 11),
        registro=f"{rng.randint(2020, 2026)}-{rng.randint(100, 9999)}",
        dia=rng.randint(1, 28), mes=rng.choice(MESES), anio=rng.randint(2020, 2026))


class _Lienzo:
    """Página sintética: dibuja y acumula el GT exacto línea a línea."""

    MARGEN_X = 280
    MARGEN_SUP = 280
    MARGEN_INF = 300

    def __init__(self, fuente_regular: str, fuente_negrita: str, cuerpo_px: int):
        self.img = Image.new("RGB", SINTETICO_PX, (255, 255, 255))
        self.draw = ImageDraw.Draw(self.img)
        base = Path(r"C:\Windows\Fonts")
        self._regular = lambda px: ImageFont.truetype(str(base / fuente_regular), px)
        self._negrita = lambda px: ImageFont.truetype(str(base / fuente_negrita), px)
        self.cuerpo_px = cuerpo_px
        self.y = self.MARGEN_SUP
        self.lineas_gt: list[str] = []
        self.ancho_util = SINTETICO_PX[0] - 2 * self.MARGEN_X

    def cabe(self, alto_px: int) -> bool:
        return self.y + alto_px <= SINTETICO_PX[1] - self.MARGEN_INF

    def _linea(self, texto: str, fuente, centrar: bool = False, x: int | None = None):
        ancho = self.draw.textlength(texto, font=fuente)
        if x is None:
            x = (SINTETICO_PX[0] - ancho) // 2 if centrar else self.MARGEN_X
        self.draw.text((x, self.y), texto, fill=(15, 15, 15), font=fuente)
        self.lineas_gt.append(texto)
        self.y += int(fuente.size * 1.55)

    def espacio(self, px: int):
        self.y += px

    def _envolver(self, texto: str, fuente) -> list[str]:
        palabras, lineas, actual = texto.split(), [], ""
        for palabra in palabras:
            tentativa = f"{actual} {palabra}".strip()
            if self.draw.textlength(tentativa, font=fuente) <= self.ancho_util:
                actual = tentativa
            else:
                if actual:
                    lineas.append(actual)
                actual = palabra
        if actual:
            lineas.append(actual)
        return lineas

    def titulo(self, texto: str, px: int):
        self._linea(texto, self._negrita(px), centrar=True)

    def parrafo(self, texto: str, px: int | None = None, negrita: bool = False):
        fuente = self._negrita(px or self.cuerpo_px) if negrita \
            else self._regular(px or self.cuerpo_px)
        for linea in self._envolver(texto, fuente):
            if not self.cabe(int(fuente.size * 1.6)):
                return
            self._linea(linea, fuente)

    def lista(self, items: list[str]):
        fuente = self._regular(self.cuerpo_px)
        for i, item in enumerate(items, start=1):
            for j, linea in enumerate(self._envolver(f"{i}. {item}", fuente)):
                if not self.cabe(int(fuente.size * 1.6)):
                    return
                self._linea(linea, fuente, x=self.MARGEN_X + (0 if j == 0 else 60))

    def tabla(self, filas: list[list[str]], px: int):
        """Tabla con rejilla; el GT de cada fila son sus celdas unidas por espacio."""
        fuente = self._regular(px)
        fuente_neg = self._negrita(px)
        relleno = 26
        anchos = []
        for c in range(len(filas[0])):
            anchos.append(int(max(self.draw.textlength(f[c], font=fuente_neg)
                                  for f in filas) + 2 * relleno))
        total = sum(anchos)
        if total > self.ancho_util:                  # comprime proporcionalmente
            anchos = [int(a * self.ancho_util / total) for a in anchos]
        alto_fila = int(px * 2.0)
        if not self.cabe(alto_fila * len(filas)):
            return
        x0 = self.MARGEN_X
        y0 = self.y
        for i, fila in enumerate(filas):
            x = x0
            f = fuente_neg if i == 0 else fuente
            for c, celda in enumerate(fila):
                self.draw.rectangle([x, y0 + i * alto_fila,
                                     x + anchos[c], y0 + (i + 1) * alto_fila],
                                    outline=(15, 15, 15), width=3)
                self.draw.text((x + relleno, y0 + i * alto_fila + int(px * 0.45)),
                               celda, fill=(15, 15, 15), font=f)
                x += anchos[c]
            self.lineas_gt.append(" ".join(fila))
        self.y = y0 + len(filas) * alto_fila + int(px * 0.8)


def generar_pagina_sintetica(rng: random.Random,
                             fuentes: list[tuple[str, str]]) -> tuple[np.ndarray, str, dict]:
    """Una página sintética (BGR), su GT y los metadatos de composición."""
    regular, negrita = rng.choice(fuentes)
    cuerpo = rng.choice([38, 42, 46, 50])
    tipo = rng.choice(["contrato", "certificacion", "informe_tabla", "acta", "resolucion"])
    lienzo = _Lienzo(regular, negrita, cuerpo)

    entidad = rng.choice(ENTIDADES)
    lienzo.titulo(entidad, cuerpo + 14)
    lienzo._linea(f"NIT {_nit(rng)}", lienzo._regular(cuerpo - 4), centrar=True)
    lienzo.espacio(40)

    if tipo == "contrato":
        # 202600000926: ÚNICO número de contrato permitido en sintéticos (política).
        lienzo.titulo("CONTRATO DE PRESTACIÓN DE SERVICIOS No. 202600000926", cuerpo + 6)
        lienzo.espacio(30)
        for plantilla in rng.sample(PLANTILLAS_PARRAFO[:5], k=4):
            lienzo.parrafo(_rellenar(plantilla, rng))
            lienzo.espacio(26)
    elif tipo == "certificacion":
        lienzo.titulo("CERTIFICACIÓN DE CUMPLIMIENTO", cuerpo + 8)
        lienzo.espacio(36)
        lienzo.parrafo(f"EL SUSCRITO {rng.choice(CARGOS).upper()} DE {entidad}", negrita=True)
        lienzo.espacio(20)
        lienzo.titulo("CERTIFICA:", cuerpo + 2)
        lienzo.espacio(20)
        for plantilla in rng.sample(PLANTILLAS_PARRAFO[4:], k=3):
            lienzo.parrafo(_rellenar(plantilla, rng))
            lienzo.espacio(26)
    elif tipo == "informe_tabla":
        lienzo.titulo(f"INFORME DE EJECUCIÓN PRESUPUESTAL — {_fecha(rng)}", cuerpo + 4)
        lienzo.espacio(30)
        lienzo.parrafo(_rellenar(rng.choice(PLANTILLAS_PARRAFO[4:7]), rng))
        lienzo.espacio(34)
        filas = [["Concepto", "Cantidad", "Valor unitario", "Valor total"]]
        for concepto in rng.sample(CONCEPTOS_TABLA, k=rng.randint(3, 5)):
            cantidad = rng.randint(1, 40)
            unitario = rng.randint(35, 4_000) * 1000
            filas.append([concepto, str(cantidad), f"${unitario:,}".replace(",", "."),
                          f"${cantidad * unitario:,}".replace(",", ".")])
        lienzo.tabla(filas, max(34, cuerpo - 8))
        lienzo.parrafo(_rellenar(rng.choice(PLANTILLAS_PARRAFO[5:]), rng))
    elif tipo == "acta":
        lienzo.titulo(f"ACTA DE SUPERVISIÓN No. {rng.randint(1, 99):03d}", cuerpo + 6)
        lienzo.espacio(30)
        lienzo.parrafo(_rellenar(PLANTILLAS_PARRAFO[4], rng))
        lienzo.espacio(24)
        lienzo.parrafo("Obligaciones verificadas en el período:", negrita=True)
        lienzo.espacio(12)
        lienzo.lista(rng.sample(ITEMS_LISTA, k=rng.randint(4, 6)))
        lienzo.espacio(26)
        lienzo.parrafo(_rellenar(PLANTILLAS_PARRAFO[7], rng))
    else:  # resolucion
        numero = f"{rng.randint(100, 999)} de {rng.randint(2020, 2026)}"
        lienzo.titulo(f"RESOLUCIÓN No. {numero}", cuerpo + 8)
        lienzo.espacio(24)
        lienzo.parrafo(f"Por la cual se ordena la apertura del proceso de selección para la "
                       f"{rng.choice(OBJETOS)}.", negrita=True)
        lienzo.espacio(24)
        lienzo.parrafo("CONSIDERANDO:", negrita=True)
        lienzo.espacio(12)
        lienzo.parrafo(_rellenar(PLANTILLAS_PARRAFO[6], rng))
        lienzo.espacio(24)
        lienzo.parrafo("RESUELVE:", negrita=True)
        lienzo.espacio(12)
        lienzo.lista(rng.sample(ITEMS_LISTA, k=rng.randint(3, 4)))

    lienzo.espacio(60)
    if lienzo.cabe(int(lienzo.cuerpo_px * 5)):
        lienzo.parrafo("Atentamente,")
        lienzo.espacio(50)
        lienzo.parrafo(rng.choice(NOMBRES), negrita=True)
        lienzo.parrafo(rng.choice(CARGOS))

    imagen = cv2.cvtColor(np.asarray(lienzo.img), cv2.COLOR_RGB2BGR)
    meta = {"plantilla": tipo, "tipografia": regular, "cuerpo_px": cuerpo}
    return imagen, "\n".join(lienzo.lineas_gt), meta


# ------------------------- degradaciones augraphy ------------------------------

# Cada nivel es una secuencia declarativa (clase, params) aplicada EN ORDEN:
# defectos de tinta -> papel/copia -> inclinación del escaneo -> iluminación ->
# ruido -> brillo -> compresión JPEG. Los rangos son la ESPECIFICACIÓN; el
# valor concreto lo decide la semilla de la variante (reproducible).
ESPEC_NIVELES: dict[str, list[tuple[str, dict]]] = {
    "leve": [
        ("Geometric", {"rotate_range": (-1, 1)}),
        ("Brightness", {"brightness_range": (0.95, 1.08)}),
        ("SubtleNoise", {"subtle_range": 6}),
        ("Jpeg", {"quality_range": (88, 95)}),
    ],
    "media": [
        ("InkBleed", {"intensity_range": (0.3, 0.5), "kernel_size": (3, 3),
                      "severity": (0.2, 0.3)}),
        ("LowInkPeriodicLines", {"count_range": (1, 3), "period_range": (20, 40),
                                 "noise_probability": 0.05, "p": 0.5}),
        ("Geometric", {"rotate_range": (-2, 2)}),
        ("ShadowCast", {"shadow_side": "random", "shadow_width_range": (0.2, 0.5),
                        "shadow_height_range": (0.2, 0.5),
                        "shadow_opacity_range": (0.15, 0.35),
                        "shadow_iterations_range": (1, 1),
                        "shadow_blur_kernel_range": (151, 301)}),
        ("NoiseTexturize", {"sigma_range": (2, 5), "turbulence_range": (2, 3)}),
        ("Brightness", {"brightness_range": (0.88, 1.06)}),
        ("Jpeg", {"quality_range": (72, 88)}),
    ],
    "fuerte": [
        ("InkBleed", {"intensity_range": (0.5, 0.8), "kernel_size": (5, 5),
                      "severity": (0.3, 0.5)}),
        ("LowInkRandomLines", {"count_range": (3, 8), "p": 0.5}),
        # fold_noise DEBE ser 0.0: el moteado del pliegue corre en numba
        # parallel con random.random() por hilo (inseedeable -> no reproducible).
        # El pliegue geométrico + su gradiente sí son deterministas.
        ("Folding", {"fold_count": 2, "fold_noise": 0.0,
                     "gradient_width": (0.1, 0.2), "gradient_height": (0.005, 0.015),
                     "p": 0.6}),
        ("Geometric", {"rotate_range": (-3, 3)}),
        ("ShadowCast", {"shadow_side": "random", "shadow_width_range": (0.3, 0.6),
                        "shadow_height_range": (0.3, 0.6),
                        "shadow_opacity_range": (0.25, 0.45),
                        "shadow_iterations_range": (1, 1),
                        "shadow_blur_kernel_range": (101, 251), "p": 0.7}),
        ("LightingGradient", {"max_brightness": 255, "min_brightness": 64, "p": 0.5}),
        ("BadPhotoCopy", {"noise_type": 1, "noise_iteration": (1, 1),
                          "noise_size": (1, 2), "noise_value": (60, 120),
                          "noise_sparsity": (0.4, 0.6),
                          "noise_concentration": (0.1, 0.3),
                          "blur_noise": 0, "wave_pattern": 0, "edge_effect": 1}),
        ("NoiseTexturize", {"sigma_range": (3, 8), "turbulence_range": (2, 4)}),
        ("Brightness", {"brightness_range": (0.80, 1.00)}),
        ("Jpeg", {"quality_range": (58, 75)}),
    ],
}


def aplicar_degradacion(imagen: np.ndarray, nivel: str, semilla: int) -> np.ndarray:
    """Aplica el pipeline del nivel con semilla fija; salida en gris (fotocopia)."""
    import augraphy

    random.seed(semilla)
    np.random.seed(semilla)
    salida = imagen
    for clase, params in ESPEC_NIVELES[nivel]:
        aug = getattr(augraphy, clase)(**params)
        resultado = aug(salida)
        if isinstance(resultado, tuple):
            resultado = resultado[0]
        if resultado is not None:                  # None = p no disparó
            salida = resultado
    if salida.dtype != np.uint8:
        salida = np.clip(salida, 0, 255).astype(np.uint8)
    if salida.ndim == 3:
        salida = cv2.cvtColor(salida, cv2.COLOR_BGR2GRAY)
    return salida


# ----------------------------------- fases -------------------------------------


def fase_render(dir_corpus: Path, exclusiones: set[str],
                solo_sinteticas: bool = False) -> dict:
    """Bases limpias + GT + manifest (sin variantes degradadas todavía)."""
    if dir_corpus.exists():
        shutil.rmtree(dir_corpus)
    (dir_corpus / "imagenes").mkdir(parents=True)
    (dir_corpus / "gt").mkdir()

    items: list[dict] = []

    print("[1/2] páginas nativas (GT = capa de texto en orden visual, render 300 DPI)…")
    if solo_sinteticas:
        print("  omitido (--solo-sinteticas o sin inventario): corpus 100 % sintético")
        nativas = []
    else:
        nativas = elegir_paginas_nativas(exclusiones)
    for pagina in nativas:
        gt_id = f"gt_{len(items) + 1:03d}"
        imagen = renderizar_pagina(pagina["ruta"], pagina["pagina"])
        nombre = f"imagenes/{gt_id}__limpia.png"
        nbytes = guardar_png(dir_corpus / nombre, imagen)
        (dir_corpus / "gt" / f"{gt_id}.txt").write_text(pagina["gt"], encoding="utf-8")
        items.append({
            "id": gt_id, "fuente": "nativo", "origen_hash": pagina["origen_hash"],
            "chars_gt": len(pagina["gt"]),
            "gt": f"gt/{gt_id}.txt",
            "variantes": {"limpia": {"archivo": nombre,
                                     "px": [imagen.shape[1], imagen.shape[0]],
                                     "bytes": nbytes}},
        })
        print(f"  {gt_id}  nativo  origen={pagina['origen_hash']}  "
              f"{len(pagina['gt'])} chars")

    print("[2/2] páginas sintéticas (GT exacto)…")
    # RNG propio: las sintéticas no se mueven aunque cambien las nativas.
    rng = random.Random(SEMILLA + 1)
    fuentes = _fuentes_disponibles()
    for _ in range(N_SINTETICAS):
        gt_id = f"gt_{len(items) + 1:03d}"
        imagen, gt, meta = generar_pagina_sintetica(rng, fuentes)
        nombre = f"imagenes/{gt_id}__limpia.png"
        nbytes = guardar_png(dir_corpus / nombre, imagen)
        (dir_corpus / "gt" / f"{gt_id}.txt").write_text(gt, encoding="utf-8")
        items.append({
            "id": gt_id, "fuente": "sintetico", "composicion": meta,
            "chars_gt": len(gt), "gt": f"gt/{gt_id}.txt",
            "variantes": {"limpia": {"archivo": nombre,
                                     "px": [imagen.shape[1], imagen.shape[0]],
                                     "bytes": nbytes}},
        })
        print(f"  {gt_id}  sintetico  {meta['plantilla']}  {meta['tipografia']}  "
              f"{len(gt)} chars")

    manifest = _manifest_base()
    manifest["items"] = items
    _guardar_manifest(dir_corpus, manifest)
    return manifest


def fase_degradar(dir_corpus: Path, lote: slice | None = None) -> dict:
    """Genera las variantes leve/media/fuerte de cada base del manifest.

    ``lote``: slice opcional sobre los items (corridas por tramos; el manifest
    se relee y guarda en cada corrida, así dos tramos consecutivos se suman).
    """
    warnings.filterwarnings("ignore")              # augraphy es ruidoso con numba
    import augraphy

    manifest = json.loads((dir_corpus / "manifest.json").read_text(encoding="utf-8"))
    manifest["augraphy_version"] = augraphy.__version__
    pendientes = manifest["items"][lote] if lote else manifest["items"]
    t0 = time.perf_counter()
    for n, item in enumerate(pendientes, start=1):
        gt_id = item["id"]
        limpia = leer_png(dir_corpus / item["variantes"]["limpia"]["archivo"])
        if limpia.ndim == 2:
            limpia = cv2.cvtColor(limpia, cv2.COLOR_GRAY2BGR)
        for nivel in ("leve", "media", "fuerte"):
            semilla = semilla_variante(gt_id, nivel)
            degradada = aplicar_degradacion(limpia, nivel, semilla)
            nombre = f"imagenes/{gt_id}__{nivel}.png"
            nbytes = guardar_png(dir_corpus / nombre, degradada)
            item["variantes"][nivel] = {
                "archivo": nombre,
                "px": [degradada.shape[1], degradada.shape[0]],
                "bytes": nbytes, "semilla_efecto": semilla,
            }
        transcurrido = time.perf_counter() - t0
        print(f"  [{n}/{len(pendientes)}] {gt_id} degradada "
              f"({transcurrido:.0f} s acumulados)")
    _guardar_manifest(dir_corpus, manifest)
    return manifest


def _manifest_base() -> dict:
    return {
        "_nota": ("Corpus fase 0 con ground truth. Los items 'nativo' derivan de "
                  "documentos REALES de la carpeta local de datos: por política de privacidad "
                  "este manifest solo guarda origen_hash (sha1 truncado e "
                  "irreversible de ruta|página), jamás nombres ni rutas."),
        "semilla": SEMILLA,
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parametros": {
            "n_pdfs_objetivo": N_PDFS, "bases_nativas_objetivo": BASES_NATIVAS,
            "n_sinteticas": N_SINTETICAS, "chars_min_pagina": CHARS_MIN_PAGINA,
            "dpi": DPI, "lado_max_render_px": LADO_MAX_RENDER_PX,
            "niveles": list(NIVELES),
            "nota_grises": "las variantes degradadas se guardan en escala de grises",
        },
        "pipelines_degradacion": {
            nivel: [{"clase": clase, "params": {k: list(v) if isinstance(v, tuple) else v
                                                for k, v in params.items()}}
                    for clase, params in espec]
            for nivel, espec in ESPEC_NIVELES.items()
        },
        "items": [],
    }


def _guardar_manifest(dir_corpus: Path, manifest: dict) -> None:
    tmp = dir_corpus / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(dir_corpus / "manifest.json")


def _leer_exclusiones(ruta: Path) -> set[str]:
    if not ruta.exists():
        return set()
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    return set(datos.get("excluidos", []))


def _resumen_final(dir_corpus: Path, manifest: dict) -> None:
    total_bytes = sum(v["bytes"] for item in manifest["items"]
                      for v in item["variantes"].values())
    n_imagenes = sum(len(item["variantes"]) for item in manifest["items"])
    n_nativos = sum(1 for i in manifest["items"] if i["fuente"] == "nativo")
    n_sint = len(manifest["items"]) - n_nativos
    mb = total_bytes / 1e6
    niveles_hechos = max(len(item["variantes"]) for item in manifest["items"])
    print(f"\nCorpus: {len(manifest['items'])} bases ({n_nativos} nativas + "
          f"{n_sint} sintéticas) x {niveles_hechos} variantes = {n_imagenes} imágenes")
    print(f"Tamaño total: {mb:.0f} MB (tope duro {TOPE_CORPUS_MB} MB)")
    if mb > TOPE_CORPUS_MB:
        raise SystemExit(f"ERROR: el corpus excede el tope de {TOPE_CORPUS_MB} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fase", choices=("todo", "render", "degradar"), default="todo")
    parser.add_argument("--lote", default=None,
                        help="tramo de items a degradar, formato i:j (p. ej. 0:22)")
    parser.add_argument("--dir", type=Path, default=DIR_CORPUS)
    parser.add_argument("--exclusiones", type=Path, default=ARCHIVO_EXCLUSIONES)
    parser.add_argument("--solo-sinteticas", action="store_true",
                        help="no usa el inventario del corpus real: solo las páginas "
                             "sintéticas (se activa solo si falta el inventario)")
    args = parser.parse_args()

    solo_sinteticas = args.solo_sinteticas or not INVENTARIO.exists()
    exclusiones = _leer_exclusiones(args.exclusiones)
    if exclusiones:
        print(f"exclusiones activas: {len(exclusiones)} páginas descartadas por GT sucio")

    lote = None
    if args.lote:
        inicio, fin = args.lote.split(":")
        lote = slice(int(inicio) if inicio else None, int(fin) if fin else None)
    if args.fase in ("todo", "render"):
        manifest = fase_render(args.dir, exclusiones, solo_sinteticas)
    if args.fase in ("todo", "degradar"):
        manifest = fase_degradar(args.dir, lote)
    _resumen_final(args.dir, manifest)


if __name__ == "__main__":
    main()

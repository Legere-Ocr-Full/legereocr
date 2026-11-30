"""PDF transcrito: la página RECONSTRUIDA solo con texto real visible.

Tercer modo de PDF, complementario a los dos de ``pdf_buscable``:

- **fiel**: escaneo original intacto + capa de texto invisible (archivo probatorio).
- **presentable**: imagen corregida/limpiada + capa invisible (lectura cómoda).
- **transcrito** (este módulo): página en blanco con cada palabra del canónico
  colocada en su posición con una fuente real — el resultado se ve y se comporta
  como un documento nacido digital ("exportado de Word"). Los títulos que la capa
  relacional tipó como ``titulo`` salen en negrita; si la página trae tablas del
  nivel 3 (``analizar(tablas=True)`` → ``pagina.tablas``), sus celdas se dibujan
  con bordes. Si se pasa la imagen corregida de la página y esta trae FIGURAS
  detectadas (``pagina.figuras``: fotos, gráficos, sellos/firmas, membretes),
  cada una se recorta de la imagen y se reinserta como JPEG en su posición —
  y el texto-ruido que el OCR leyó DENTRO de la figura se omite (la imagen ya
  lo lleva). Una región de pocas palabras sin tinta propia no es un gráfico y
  se transcribe. Así la reconstrucción conserva lo gráfico sin reproducir el
  escaneo entero.

Convención geométrica (la de ``--presentable``: SIN mapeo inverso): la página
vive en el espacio de la imagen CORREGIDA; px → pt con ``72 / dpi_efectivo``
(el ``dpi_efectivo`` del diagnóstico ya incorpora ``escala_carga``; respaldo:
derivarlo de ``ancho_pt`` o asumir 150). Volteo Y al sistema PDF.

Tipografía: Helvetica/Helvetica-Bold **base-14 sin embeber** (todo visor las
trae por especificación; los PDFs quedan de KB). El ancho se ajusta por palabra
con ``Tz`` usando las métricas AFM reales, así el texto cae sobre la huella de
la palabra original. Limitaciones deliberadas (documentadas en el CLI): NO apto
PDF/A (fuente sin embeber: las figuras JPEG sí, pero la fuente no) y transcribe
fielmente lo que el OCR leyó. Sin imagen corregida ni figuras detectadas el
resultado es texto puro (compatibilidad: ``pdf_transcrito(doc, salida)``).
"""
from __future__ import annotations
from .. import _entorno

import os
import re
import unicodedata
from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import median

import pikepdf

from legereocr.salidas._comun import ATRIBUTO_ORIGINAL, linea_original, pagina_en_blanco, pagina_original, renglones_de
from legereocr.salidas._origen import comprobar_imagenes_de_anonimizado, comprobar_no_es_origen
from legereocr.salidas.indice_pdf import aplicar_indice, indice_activo
from legereocr.tipos import Documento, Linea, Pagina
from legereocr.salidas.uniformidad import anclas, holguras, negritas_de_grupo

__all__ = ["pdf_transcrito"]

DPI_RESPALDO = 150.0
CARTA_PT = (612.0, 792.0)   # hoja de una página con error cuando la ingesta no midió su tamaño
TAM_MIN_PT = 4.0          # tamaño mínimo de fuente legible
TZ_MIN, TZ_MAX = 35.0, 160.0   # compresión/expansión horizontal acotada
GROSOR_BORDE_PT = 0.6
# Calidad JPEG de las figuras recortadas: muy alta (se pidió fidelidad —
# "lo más fiel posible, idealmente idéntica"); siguen siendo recortes pequeños
# (logos/sellos de pocos KB), así que el peso no importa.
_JPEG_CALIDAD_FIGURA = 95
# Margen alrededor de la caja de la figura, en fracción de su lado mayor: las
# cajas del layout a veces rasuran el borde exterior (corta el filo del sello o
# del logo). Se recorta a la imagen, así que nunca sale del lienzo.
_MARGEN_FIGURA = 0.02
_MARGEN_FIGURA_MIN_PX = 3

# --- Reconstrucción de recuadros/tablas como LÍNEAS VECTORIALES (born-digital) ---
# En vez de pegar la tabla como imagen, se detectan las líneas REALES de los
# recuadros (morfología sobre la imagen) y se dibujan como vectores nítidos con
# el texto encima: queda "hecho en PC" y el texto sigue siendo seleccionable.
_REGLA_MIN_FRAC = 0.03          # largo mínimo de línea = 3% del lado (filtra marcas)
_REGLA_GROSOR_MAX_PX = 8        # grosor máximo (descarta manchas/bloques sólidos)
_REGLA_GROSOR_PT = 0.6          # grosor del trazo vectorial dibujado
_PAD_CELDA_PT = 2.0             # margen interno del texto dentro de la celda
# Tokens cortos por debajo de esta confianza = RUIDO (manchas de escáner en una
# página casi en blanco se leen como caracteres sueltos basura): se omiten.
_CONF_RUIDO_MIN = 0.40
# Una hoja EN BLANCO se delata por POCO texto Y baja confianza (su "texto" son
# manchas de escáner leídas como caracteres sueltos): se deja en blanco. El
# gate de confianza evita blanquear una página corta pero legítima.
_MIN_TEXTO_PAGINA = 60
_CONF_PAGINA_BLANCA = 0.6
# Decisión imagen-vs-vector por región candidata: una región con POCAS palabras
# es un gráfico puro (logo/foto/sello) → imagen. Una con muchas palabras es una
# tabla/formulario → líneas+texto, SALVO que tras quitar texto y líneas quede
# tinta residual (trazos a mano: FIRMA o sello sobre texto) → imagen.
_MAX_PALABRAS_GRAFICO = 12
# Fracción de tinta no explicada por texto/líneas que delata trazos a mano
# (firma/sello). Medido jun 2026: cuerpo de formulario ~0.013, bloque de firmas
# ~0.074 → 0.04 los separa con margen.
_RESIDUAL_TINTA_MIN = 0.040
# Un gráfico de pocas palabras necesita tinta propia: el layout marca a veces
# regiones `image` que son papel en blanco con alguna fila de texto (medido
# oct-2026: 0.0013 en una de esas; una firma da ~0.074). Sin este piso se
# incrustaba el papel como JPEG y su texto se omitía con él.
_TINTA_MIN_GRAFICO = 0.003

# Firmas/rúbricas a mano que el layout no marcó como figura: tinta sin texto
# OCR ni reglas, agrupada por dilatación (fracciones del lado mayor de la página).
_TRAZO_UNION_FRAC = 0.025        # dilatación que une los trazos de una firma
_TRAZO_MIN_LADO_FRAC = 0.04      # ancho mínimo del grupo (≈ 0.8 in a 200 dpi)
_TRAZO_MIN_ALTO_FRAC = 0.012     # alto mínimo: descarta puntos guía y subrayados
_TRAZO_MIN_TINTA_FRAC = 0.00012  # tinta mínima (fracción de la página): descarta motas
_TRAZO_ASPECTO_MAX = 12.0        # más alargado que esto = regla/borde, no firma
_TRAZO_MAX_PALABRAS = 2          # palabras OCR toleradas dentro (p. ej. «Firma:»)
_TRAZO_MAX_AREA_FRAC = 0.35      # más grande que esto = sombra/borde, no firma
_TRAZO_CONTRASTE_MIN = 60.0      # papel − tinta (gris): por debajo es el borde de una sombra, no tinta
# Manuscrito / página que el OCR lee mal: con la MEDIANA de confianza de la página por debajo de
# este umbral, las líneas con confianza < _CONF_LINEA_DUDOSA no se transcriben como texto (saldría
# basura minúscula y casi invisible): se pegan como recorte de la imagen corregida (se ve la carta)
# y su texto OCR queda como capa invisible. Medido: páginas limpias y degradadas con mediana >= 0.97,
# la carta manuscrita 0.77.
_CONF_PAGINA_MANUSCRITA = 0.85
_CONF_LINEA_DUDOSA = 0.95
# Foto de ticket: el renglon que el OCR lee con confianza baja (letra a mano, logo, sello) se deja como RECORTE de la
# imagen corregida, en su sitio y a su tamano, con su texto como capa invisible, en vez de teclear una lectura inventada.
# ``LEGERE_FOTO_IMAGEN_CONF`` = umbral de confianza del renglon (0 o sin fijar: apagado);
# ``LEGERE_FOTO_IMAGEN_BLOQUES=0`` deja cada renglon como tira suelta (por defecto los contiguos forman UN bloque).
_FOTO_IMAGEN_CONF_DEFECTO = 0.0
_JPEG_CALIDAD_DUDOSA = 70       # los recortes de línea son anchos: calidad media para no inflar el PDF
# Métricas AFM (milésimas de em) de Helvetica y Helvetica-Bold, ASCII 32..126.
_ANCHOS_HELV = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278,
    278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584,
    584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556,
    833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278,
    278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222,
    500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500,
    500, 334, 260, 334, 584]
_ANCHOS_HELV_BOLD = [
    278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278,
    278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584,
    584, 611, 975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611,
    833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333,
    278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278,
    556, 278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556,
    500, 389, 280, 389, 584]
# Latín extendido frecuente → (ancho regular, ancho bold); resto cae al ancho
# medio (el Tz por palabra absorbe el error residual).
_ANCHOS_EXTRA = {
    "á": (556, 556), "é": (556, 556), "í": (278, 278), "ó": (556, 611),
    "ú": (556, 611), "ñ": (556, 611), "ü": (556, 611), "ç": (500, 556),
    "Á": (667, 722), "É": (667, 667), "Í": (278, 278), "Ó": (778, 778),
    "Ú": (722, 722), "Ñ": (722, 722), "Ü": (722, 722), "Ç": (722, 722),
    "°": (400, 400), "º": (365, 365), "ª": (370, 370), "¿": (611, 611),
    "¡": (333, 333), "€": (556, 556), "–": (556, 556), "—": (1000, 1000),
    "·": (278, 278),
}
_ANCHO_MEDIO = (556, 611)


def _ancho_milesimas(texto: str, negrita: bool) -> float:
    """Ancho AFM del texto en milésimas de em."""
    tabla = _ANCHOS_HELV_BOLD if negrita else _ANCHOS_HELV
    indice = 1 if negrita else 0
    total = 0.0
    for c in texto:
        o = ord(c)
        if 32 <= o <= 126:
            total += tabla[o - 32]
        else:
            total += _ANCHOS_EXTRA.get(c, _ANCHO_MEDIO)[indice]
    return total


def _literal(texto: str) -> bytes:
    """Literal PDF en WinAnsi (cp1252) con sus escapes; lo irrepresentable → '?'.

    Antes de caer al «?» se prueba el equivalente tipográfico (``_a_winansi``)."""
    texto = "".join("?" if (w := _a_winansi(c)) is None else w for c in texto)
    return _escapar(texto.encode("cp1252", errors="replace"))


def _escapar(crudo: bytes) -> bytes:
    return crudo.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


# --- Codificación por carácter: WinAnsi → equivalente → Symbol (base-14) → glyphless ---
# Equivalentes de lo que Helvetica/WinAnsi no trae pero tiene un gemelo visual claro (por punto de código).
_EQUIV = {
    0x03BC: "µ",                                        # μ griega → µ micro (Latin-1 B5)
    0x223C: "~", 0x02DC: "~", 0x301C: "~", 0xFF5E: "~",      # ∼ ˜ 〜 ～
    0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2212: "-", 0xFE63: "-", 0xFF0D: "-", 0x00AD: "-",
    0x2032: "'", 0x2035: "'", 0x2033: '"', 0x02BA: '"',
    0x00A0: " ", 0x2002: " ", 0x2003: " ", 0x2009: " ", 0x202F: " ", 0x3000: " ",
    0x200B: "", 0x200C: "", 0x200D: "", 0xFEFF: "",
    0x2217: "*", 0x2219: "·", 0x22C5: "·", 0x2027: "·", 0x25CF: "•", 0x25E6: "°",
    0x2024: ".", 0x2215: "/", 0x2044: "/", 0x2236: ":",
}
# Punto de código → código en la codificación propia de la fuente base-14 Symbol (griego y matemáticas).
_SYMBOL = {
    0x0391: 0x41, 0x0392: 0x42, 0x03A7: 0x43, 0x0394: 0x44, 0x0395: 0x45, 0x03A6: 0x46, 0x0393: 0x47,
    0x0397: 0x48, 0x0399: 0x49, 0x03D1: 0x4A, 0x039A: 0x4B, 0x039B: 0x4C, 0x039C: 0x4D, 0x039D: 0x4E,
    0x039F: 0x4F, 0x03A0: 0x50, 0x0398: 0x51, 0x03A1: 0x52, 0x03A3: 0x53, 0x03A4: 0x54, 0x03A5: 0x55,
    0x03C2: 0x56, 0x03A9: 0x57, 0x039E: 0x58, 0x03A8: 0x59, 0x0396: 0x5A,
    0x03B1: 0x61, 0x03B2: 0x62, 0x03C7: 0x63, 0x03B4: 0x64, 0x03B5: 0x65, 0x03C6: 0x66, 0x03B3: 0x67,
    0x03B7: 0x68, 0x03B9: 0x69, 0x03D5: 0x6A, 0x03BA: 0x6B, 0x03BB: 0x6C, 0x03BC: 0x6D, 0x03BD: 0x6E,
    0x03BF: 0x6F, 0x03C0: 0x70, 0x03B8: 0x71, 0x03C1: 0x72, 0x03C3: 0x73, 0x03C4: 0x74, 0x03C5: 0x75,
    0x03D6: 0x76, 0x03C9: 0x77, 0x03BE: 0x78, 0x03C8: 0x79, 0x03B6: 0x7A,
    0x2200: 0x22, 0x2203: 0x24, 0x220B: 0x27, 0x2217: 0x2A, 0x2212: 0x2D, 0x2245: 0x40, 0x22A5: 0x5E,
    0x223C: 0x7E, 0x03D2: 0xA1, 0x2264: 0xA3, 0x221E: 0xA5, 0x0192: 0xA6,
    0x2663: 0xA7, 0x2666: 0xA8, 0x2665: 0xA9, 0x2660: 0xAA, 0x2194: 0xAB, 0x2190: 0xAC, 0x2191: 0xAD,
    0x2192: 0xAE, 0x2193: 0xAF, 0x2265: 0xB3, 0x221D: 0xB5, 0x2202: 0xB6, 0x2260: 0xB9, 0x2261: 0xBA,
    0x2248: 0xBB, 0x2135: 0xC0, 0x2111: 0xC1, 0x211C: 0xC2, 0x2118: 0xC3, 0x2297: 0xC4, 0x2295: 0xC5,
    0x2205: 0xC6, 0x2229: 0xC7, 0x222A: 0xC8, 0x2283: 0xC9, 0x2287: 0xCA, 0x2284: 0xCB, 0x2282: 0xCC,
    0x2286: 0xCD, 0x2208: 0xCE, 0x2209: 0xCF, 0x2220: 0xD0, 0x2207: 0xD1, 0x220F: 0xD5, 0x221A: 0xD6,
    0x22C5: 0xD7, 0x00AC: 0xD8, 0x2227: 0xD9, 0x2228: 0xDA, 0x21D4: 0xDB, 0x21D0: 0xDC, 0x21D1: 0xDD,
    0x21D2: 0xDE, 0x21D3: 0xDF, 0x25CA: 0xE0, 0x2211: 0xE5, 0x222B: 0xF2,
}
_ANCHO_SYMBOL = 600.0          # milésimas de em, promedio de Symbol (el Tz absorbe el resto)


def _a_winansi(c: str) -> str | None:
    """El carácter (o su equivalente) si WinAnsi lo representa; None si no."""
    try:
        c.encode("cp1252")
        return c
    except UnicodeEncodeError:
        pass
    e = _EQUIV.get(ord(c))
    if e is None:
        e = unicodedata.normalize("NFKC", c)
        if e == c:
            return None
    try:
        e.encode("cp1252")
        return e
    except UnicodeEncodeError:
        return None


def _corridas(texto: str, extra: bool) -> list[tuple[str, str]]:
    """Parte ``texto`` en corridas ``(clase, texto)``: ``b`` WinAnsi, ``s`` Symbol, ``g`` glyphless.

    Sin ``extra`` todo es ``b`` y lo irrepresentable sale '?' (compatibilidad con quien no declara F3/F4)."""
    if not extra:
        return [("b", texto)] if texto else []
    corridas: list[tuple[str, str]] = []
    for i, c in enumerate(texto):
        if c == "­" and i < len(texto) - 1:
            continue    # guion blando medial: invisible por definición; dibujado inventaría «auto-mático»
        w = _a_winansi(c)
        if w is not None:
            clase, t = "b", w
        elif ord(c) in _SYMBOL:
            clase, t = "s", c
        elif c.isprintable() and not c.isspace():
            clase, t = "g", c
        else:
            continue
        if t == "":
            continue
        if corridas and corridas[-1][0] == clase:
            corridas[-1] = (clase, corridas[-1][1] + t)
        else:
            corridas.append((clase, t))
    return corridas


def _ancho_familia(texto: str, negrita: bool = False, familia: str = "sans", cursiva: bool = False) -> float:
    """Ancho AFM (milésimas de em) en la familia base-14 de la página: Helvetica, Times o Courier."""
    if familia == "serif":
        from legereocr.salidas.tipografia import ancho_times
        return ancho_times(texto, negrita, cursiva)
    if familia == "mono":
        from legereocr.salidas.tipografia import ancho_courier
        return ancho_courier(texto)
    return _ancho_milesimas(texto, negrita)


def _ancho_corridas(corridas: list[tuple[str, str]], negrita: bool, familia: str = "sans",
                    cursiva: bool = False) -> float:
    """Ancho en milésimas de em de las corridas (Symbol promedio; glyphless a DW 500)."""
    total = 0.0
    for clase, t in corridas:
        if clase == "b":
            total += _ancho_familia(t, negrita, familia, cursiva)
        elif clase == "s":
            total += _ANCHO_SYMBOL * len(t)
        else:
            total += 500.0 * len(t)
    return total


def _tj_corridas(corridas: list[tuple[str, str]], fuente: bytes, tam: float) -> bytes:
    """``Tf``/``Tj`` de cada corrida; la fuente base se restablece tras una corrida de otra clase."""
    partes = []
    actual = None
    for clase, t in corridas:
        if clase == "b":
            f, dato = fuente, b"(" + _literal(t) + b")"
        elif clase == "s":
            f, dato = b"/F3", b"(" + _escapar(bytes(_SYMBOL[ord(c)] for c in t)) + b")"
        else:
            f, dato = b"/F4", b"<" + t.encode("utf-16-be").hex().encode("ascii") + b">"
        if f != actual:
            partes.append(b"%s %.2f Tf " % (f, tam))
            actual = f
        partes.append(dato + b" Tj ")
    return b"".join(partes)


# Recurso de página de cada (familia, negrita, cursiva). F1/F2 (Helvetica y su negrita) son los de siempre y van en
# toda página; el resto se declara solo si la página lo usa (sans: F5 F6; serif: F7..F10; mono: F11..F14).
_FUENTES_ESTILO: dict[tuple[str, bool, bool], bytes] = {}
_BASE14_RECURSO: dict[bytes, str] = {}


def _tabla_fuentes() -> None:
    from legereocr.salidas.tipografia import base14

    numeros = {("sans", False, False): 1, ("sans", True, False): 2, ("sans", False, True): 5, ("sans", True, True): 6}
    sig = 7
    for fam in ("serif", "mono"):
        for n, c in ((False, False), (True, False), (False, True), (True, True)):
            numeros[(fam, n, c)] = sig
            sig += 1
    for clave, num in numeros.items():
        nombre = b"/F%d" % num
        _FUENTES_ESTILO[clave] = nombre
        _BASE14_RECURSO[nombre] = base14(*clave)


_tabla_fuentes()


def _clave_caja(caja) -> tuple:
    return tuple(round(float(v), 1) for v in caja)


def _estilos_de_pagina(pagina: Pagina, imagen, esc: float) -> tuple[dict, str]:
    """``({caja de palabra: (negrita, cursiva)}, familia)`` de la página.

    La familia (``sans`` | ``serif`` | ``mono``) elige Helvetica, Times o Courier base-14. Nunca falla: ante
    cualquier problema, la tipografía de siempre."""
    from legereocr.salidas import tipografia

    if not tipografia.activa():
        return {}, "sans"
    try:
        return tipografia.estimar_pagina(pagina, imagen, esc)
    except Exception:  # noqa: BLE001 - la tipografía es un extra: nunca tumba la página
        return {}, "sans"


def _factor_pt(pagina: Pagina) -> float:
    """px de la imagen corregida → pt (la convención del modo presentable)."""
    diag = pagina.diagnostico or {}
    dpi = float(diag.get("dpi_efectivo") or 0.0)
    if not dpi > 0 or dpi == float("inf"):       # 0, negativo, NaN o inf: el respaldo, no un factor NaN
        ancho_pt = float(diag.get("ancho_pt") or 0.0)
        dpi = (pagina.ancho * 72.0 / ancho_pt) if ancho_pt > 0 else DPI_RESPALDO
    return 72.0 / dpi


def _es_titulo(linea: Linea, pagina: Pagina) -> bool:
    """¿El centro de la línea cae dentro de un bloque relacional 'titulo'?"""
    cx = (linea.caja[0] + linea.caja[2]) / 2.0
    cy = (linea.caja[1] + linea.caja[3]) / 2.0
    return any(b.tipo == "titulo"
               and b.caja[0] <= cx <= b.caja[2] and b.caja[1] <= cy <= b.caja[3]
               for b in pagina.bloques)


def _topes_de_fuente(lineas: list[Linea], esc: float) -> dict[int, float]:
    """Tope de tamaño de fuente por línea (pt) = espaciado real al vecino.

    Las cajas de DBNet vienen INFLADAS por el unclip (más altas que los glifos
    y que el interlineado real): tomar la fuente de la altura de caja hace que
    una línea con caja alta invada las vecinas (solapamiento medido jun 2026).
    El interlineado SÍ es fiel, así que se acota la fuente a la distancia entre
    centros del vecino más cercano que comparte columna (solape horizontal).
    Una línea aislada (título, sin vecino en su columna) no se acota.
    Un trozo corto de la MISMA fila (el «1» de cantidad de un ticket, cuya caja se monta sobre el renglón) no es
    vecino ni encima ni debajo: se salta. Un renglón largo en la misma fila (fórmula, otra columna solapada) sigue
    contando. OPT-IN: ``LEGERE_TOPE_MISMA_FILA=1`` lo enciende (apagado por defecto: sus solapes nuevos en OmniDoc/XFUND y su
    ganancia no significativa en tickets no pagan el cambio; benchmark/fotos/RESULTADOS-tickettrans3-oct24.md).
    """
    saltar = _tope_misma_fila_activo()
    topes: dict[int, float] = {}
    for linea in lineas:
        x0, _, x1, _ = linea.caja
        cy = (linea.caja[1] + linea.caja[3]) / 2.0
        corta = len(linea.texto.strip()) <= _SUELTO_MAX_CHARS
        room = float("inf")
        for otra in lineas:
            if otra is linea or not otra.texto.strip():
                continue                                # una caja sin texto leído no es vecina (acotaba la fuente a 1 pt)
            ox0, _, ox1, _ = otra.caja
            if min(x1, ox1) - max(x0, ox0) <= 0:        # otra columna: no estorba
                continue
            ocy = (otra.caja[1] + otra.caja[3]) / 2.0
            otra_corta = len(otra.texto.strip()) <= _SUELTO_MAX_CHARS
            if (saltar and (corta != otra_corta or (corta and _TOPE_SALTA_PAR_CORTO))
                    and _misma_fila_geo(linea.caja, otra.caja)):
                continue                                # trozo corto a su lado (otro trozo del renglon), no encima ni debajo
            room = min(room, abs(ocy - cy))
        # fuente ≈ interlineado (cap-height ~0.7·fuente deja aire al vecino)
        topes[id(linea)] = room * esc if room != float("inf") else float("inf")
    return topes


_TOPE_SALTA_PAR_CORTO = True  # dos trozos cortos de la misma fila tambien se saltan entre si (False: solo corto con largo)
_SUELTO_MAX_CHARS = 3        # un trozo suelto de renglon (cantidad «1», viñeta) mide a lo mas esto
_SUELTO_ALTO_REL = 0.8       # ...y su caja es mas baja que la de la linea vecina
_SUELTO_ELEVACION_MAX = 0.2  # centro por encima del de la vecina: hasta esta fraccion de su alto NO es superindice
_SUELTO_GAP_MAX = 3.0        # distancia a la vecina, en altos de la vecina
_SUELTO_BASE_TOL = 0.12      # su borde inferior coincide con la base de la vecina dentro de esta fraccion de SU alto
_SUELTO_VECINA_MAX_REL = 1.5  # la vecina no es un renglon torcido: su alto <= esto x la mediana de la pagina
_SUELTO_CRECE_MAX = 1.6      # el tamano no crece mas de esto respecto del propio
_SUELTO_DESCENDENTES = set("gjpqyQ,;()[]{}")
_SUELTO_DESCENSO = 0.2       # parte de la caja de la vecina bajo la linea de base cuando trae descendentes


def _sueltos_alinear_activo() -> bool:
    import os
    return _entorno.booleano("LEGERE_SUELTOS_ALINEAR", False)


def _tope_misma_fila_activo() -> bool:
    import os
    return _entorno.booleano("LEGERE_TOPE_MISMA_FILA", False)


def _base_de_linea(linea: Linea) -> float:
    """Borde inferior de la caja menos la parte de descendentes (estimada: la medida de trazo no esta disponible aqui)."""
    c = linea.caja
    if any(ch in _SUELTO_DESCENDENTES for ch in linea.texto):
        return c[3] - _SUELTO_DESCENSO * (c[3] - c[1])
    return float(c[3])


def _alinear_trozos_sueltos(lineas: list[Linea], originales: dict | None = None) -> tuple[list[Linea], dict[int, int]]:
    """Un trozo corto de renglon (el «1» de cantidad de un ticket) sale del detector como linea aparte con la caja
    de su tinta, mas baja que la del renglon: se escribia chico y con la base elevada, como un superindice falso.
    Se alinea con la linea vecina de la misma fila SOLO si su borde inferior coincide con la LINEA BASE de la vecina
    (dentro de ``_SUELTO_BASE_TOL`` de su alto): un subindice (mas abajo) o un superindice / llamada de nota (mas arriba)
    no se tocan. Toma el tamano vertical de la vecina y conserva su ancho; no se alinea si la vecina es un renglon
    torcido (alto > 1.5x la mediana de la pagina) ni si el tamano creceria mas de 1.6x. ``originales`` recibe
    ``id(trozo alineado) -> caja original`` (``_es_vertical`` se decide con ella). OPT-IN: ``LEGERE_SUELTOS_ALINEAR=1`` lo enciende
    (apagado por defecto: en la verificacion perdio un renglon en GT 172 y agrando cantidades por encima de su tinta)."""
    from dataclasses import replace
    from statistics import median
    if not _sueltos_alinear_activo():
        return lineas, {}
    altos = [ln.caja[3] - ln.caja[1] for ln in lineas if len(ln.texto.strip()) > _SUELTO_MAX_CHARS]
    med = median(altos) if altos else 0.0
    salida = list(lineas)
    alineadas: dict[int, int] = {}      # id(trozo alineado) -> id(la linea vecina de la que toma el tamano)
    for i, ln in enumerate(lineas):
        texto = ln.texto.strip()
        if not texto or len(texto) > _SUELTO_MAX_CHARS:
            continue
        x0, y0, x1, y1 = ln.caja
        h = y1 - y0
        cy = (y0 + y1) / 2.0
        mejor = None
        for otra in lineas:
            if otra is ln or len(otra.texto.strip()) <= _SUELTO_MAX_CHARS:
                continue
            o = otra.caja
            ho = o[3] - o[1]
            if h >= _SUELTO_ALTO_REL * ho or not _misma_fila_geo(ln.caja, o):
                continue
            gap = max(o[0] - x1, x0 - o[2], 0.0)
            if gap > _SUELTO_GAP_MAX * ho:
                continue
            if (o[1] + o[3]) / 2.0 - cy > _SUELTO_ELEVACION_MAX * ho:
                continue                            # elevado sobre la vecina: superindice real
            if abs(y1 - _base_de_linea(otra)) > _SUELTO_BASE_TOL * max(h, 1.0):
                continue                            # su base no es la de la vecina: subindice o llamada de nota
            if med > 0 and ho > _SUELTO_VECINA_MAX_REL * med:
                continue                            # renglon torcido / caja enorme: no es referencia fiable
            if ho > _SUELTO_CRECE_MAX * max(h, 1.0):
                continue
            if mejor is None or gap < mejor[0]:
                mejor = (gap, o, otra)
        if mejor is not None:
            salida[i] = replace(ln, caja=(x0, mejor[1][1], x1, mejor[1][3]))
            alineadas[id(salida[i])] = id(mejor[2])
            if originales is not None:
                originales[id(salida[i])] = ln.caja
    return salida, alineadas


def _misma_fila_geo(a, b) -> bool:
    """Dos cajas con el centro vertical a menos de 0.35 de la menor altura: son el MISMO renglon (un trozo suelto, p. ej.
    un «1» de cantidad mal leido), no vecinas de arriba o abajo."""
    menor = max(1.0, min(a[3] - a[1], b[3] - b[1]))
    return abs((a[1] + a[3]) / 2.0 - (b[1] + b[3]) / 2.0) <= 0.35 * menor


def _misma_fila(a, b) -> bool:
    """``_misma_fila_geo`` con el interruptor de H2' (compatibilidad); H3' ya no depende de el."""
    return _tope_misma_fila_activo() and _misma_fila_geo(a, b)


_SNAP_TAM = 1.12            # tamaños dentro de ±12 % se consideran el mismo (cuerpo de texto)
_SNAP_ITERACIONES = 3       # pasadas máximas del agrupamiento por mediana
_SNAP_MIN_VECINAS = 3       # líneas hermanas mínimas para fijar el tamaño al del grupo
_ANCHO_MIN_CHARS = 8        # líneas más cortas no dan una medida de ancho fiable
_RAZON_CAJA_INFLADA = 0.90  # razón mediana tamaño-por-ancho / altura de caja bajo la cual la caja está inflada (foto borrosa)
_TZ_LINEA = (85.0, 115.0)   # compresión/expansión horizontal de TODA la línea
_TZ_PALABRA_REL = 0.04      # cada palabra puede desviarse ±4 % del Tz de su línea
_GAP_TRAMO_EM = 1.5         # un hueco así (en em) entre palabras abre un tramo nuevo (salto de columna); menos, se compone seguido
_RESYNC_EM = 0.5            # una palabra cuyo sitio natural se aleja más de esto (em) de su caja se re-ancla a ella
_BANDA_TZ = 0.12            # el Tz de una línea queda a ±12 % del Tz mediano de la página
_BANDA_TZ_CORTA = 0.08      # ±8 % para textos cortos (< _ANCHO_MIN_CHARS): su caja ajustada a la tinta no mide su ancho
_EXTRA_HUECO_EM = (0.10, 0.35)  # holgura por espacio de un tramo: hasta -0.10 em (cerrar) y +0.35 em (abrir)
_HUECO_PALABRAS = 0.20      # separación mínima visible entre palabras vecinas (fracción del tamaño; el espacio AFM es 0.278)


_NEGRITA_MIN_CHARS = 4      # un token de 1-3 caracteres (número de lista, viñeta) no da altura fiable: regular
_NEGRITA_MIN_RATIO = 1.12   # un «título» solo sale en negrita si su letra es >= 12 % mayor que la del cuerpo


def _extremos_x(linea: Linea) -> tuple[float, float]:
    """Inicio y fin horizontal del TEXTO de la línea: de la primera a la última palabra.

    La caja del detector puede incluir tinta que no se leyó (la casilla «☐» tras «COPIA SIMPLE»): medir el
    ancho con ella estiraba el texto hasta pisar la casilla."""
    cajas = [p.caja for p in (linea.palabras or []) if p.texto.strip()]
    if cajas:
        return min(c[0] for c in cajas), max(c[2] for c in cajas)
    return linea.caja[0], linea.caja[2]


def _linea_medida(ln: Linea, estilos: dict | None) -> bool:
    """¿Alguna palabra de la línea tiene estilo medido en la imagen (``tipografia.estimar_pagina``)?"""
    if estilos is None:
        return False
    puntajes = getattr(estilos, "puntajes", None) or {}     # ``Estilos`` solo guarda las True; las medidas van en ``puntajes``
    return any(_clave_caja(p.caja) in puntajes or _clave_caja(p.caja) in estilos
               for p in (ln.palabras or []) if p.texto.strip())


def _negritas_de_pagina(lineas: list[Linea], pagina: Pagina, esc: float, estilos: dict | None = None) -> set[int]:
    """``id`` de las líneas que de verdad van en negrita.

    La capa relacional tipa ``titulo`` por la altura de la CAJA contra la mediana, y esa caja
    engaña: una línea des-guionada que ocupa DOS renglones (caja doble) o una caja inflada
    por el unclip daban «título» a dos renglones de cuerpo. Aquí el título se confirma con el
    renglón ya partido: su altura o su tamaño por ancho AFM deben superar en
    ``_NEGRITA_MIN_RATIO`` a la mediana de la página; si no, es cuerpo y sale en regular.

    Esta regla es solo el RESPALDO: ser más grande no hace negrita. Si la línea tiene estilo medido en la imagen
    (``estilos``: grosor de trazo por palabra, normalizado por la altura de la letra), manda la medida y la línea no
    es candidata; la negrita medida entra por palabra y por grupo."""
    candidatas = [ln for ln in lineas if len(ln.texto.strip()) >= _NEGRITA_MIN_CHARS and _es_titulo(ln, pagina)
                  and not _linea_medida(ln, estilos)]
    if not candidatas:
        return set()
    alturas, anchos = [], {}
    for ln in lineas:
        texto = ln.texto.strip()
        if not texto:
            continue
        _, y0, _, y1 = ln.caja
        x0, x1 = _extremos_x(ln)
        alturas.append(y1 - y0)
        est = _ancho_milesimas(texto, False) / 1000.0
        if len(texto) >= _ANCHO_MIN_CHARS and est > 0 and x1 > x0:
            anchos[id(ln)] = (x1 - x0) * esc / est
    mh = median(alturas)
    mw = median(anchos.values()) if anchos else 0.0
    return {id(ln) for ln in candidatas
            if (ln.caja[3] - ln.caja[1]) >= _NEGRITA_MIN_RATIO * mh
            or (mw > 0 and anchos.get(id(ln), 0.0) >= _NEGRITA_MIN_RATIO * mw)}


def _ancho_linea_em(ln: Linea, texto: str, neg: bool, familia: str, estilos: dict | None) -> float:
    """Ancho AFM (em) de la línea: palabra a palabra con su estilo si se estimó; si no, el texto entero."""
    pals = [p for p in (ln.palabras or []) if p.texto]
    if estilos and pals:
        total = 0.0
        for p in pals:
            n, c = estilos.get(_clave_caja(p.caja), (False, False))
            total += _ancho_corridas(_corridas(p.texto, True), neg or n, familia, c)
        return (total + _ancho_familia(" ", False, familia) * (len(pals) - 1)) / 1000.0
    return _ancho_corridas(_corridas(texto, True), neg, familia) / 1000.0


def _tamanos_de_linea(lineas: list[Linea], pagina: Pagina, esc: float,
                      negritas: set[int] | None = None, familia: str = "sans",
                      estilos: dict | None = None) -> dict[int, float]:
    """Tamaño de letra (pt) por línea, estable de renglón a renglón.

    La altura de la caja del OCR es ruidosa (depende de si la línea tiene ascendentes
    o descendentes y del unclip: 12–16 pt para el mismo cuerpo); el ANCHO de la línea
    contra su ancho AFM es mucho más estable. Se parte del tamaño por ancho (acotado a
    0.8–1.3× el de altura) y las líneas con tamaño parecido (±12 %) toman la mediana de
    su grupo: el cuerpo sale de UN tamaño y los títulos/notas conservan el suyo."""
    crudos: dict[int, float] = {}
    cortas: list[tuple[int, float]] = []
    razones: list[float] = []
    for ln in lineas:
        texto = ln.texto.strip()
        if not texto:
            continue
        _, y0, _, y1 = ln.caja
        x0, x1 = _extremos_x(ln)
        h = (y1 - y0) * esc * 0.96
        neg = (id(ln) in negritas) if negritas is not None else (_es_titulo(ln, pagina) and not _linea_medida(ln, estilos))
        est = _ancho_linea_em(ln, texto, neg, familia, estilos)
        tam = h
        if len(texto) >= _ANCHO_MIN_CHARS and est > 0 and h > 0 and x1 > x0:
            tam = min(max((x1 - x0) * esc / est, 0.8 * h), 1.3 * h)
            razones.append(tam / h)
        elif h > 0:
            cortas.append((id(ln), h))
        crudos[id(ln)] = tam
    # en una foto borrosa la caja es más alta que la letra: las líneas largas (que miden por ancho) salen más chicas
    # que sus alumnas cortas (cantidades, códigos), que solo tienen la caja. Se les aplica la razón ancho/alto de la
    # página; si es ~1 (documento limpio) no se toca nada.
    if len(razones) >= _SNAP_MIN_VECINAS and cortas:
        k = median(razones)
        if k < _RAZON_CAJA_INFLADA:
            for clave, h in cortas:
                crudos[clave] = h * max(k, 0.8)
    # mean-shift por la mediana: cada línea salta a la mediana de las de tamaño parecido, y se repite
    # hasta que los grupos se asientan (una sola pasada deja 12.1/12.7/12.2 en el mismo cuerpo)
    salida = dict(crudos)
    for _ in range(_SNAP_ITERACIONES):
        orden = sorted(salida.values())
        nuevo: dict[int, float] = {}
        for clave, tam in salida.items():
            a = bisect_left(orden, tam / _SNAP_TAM)
            b = bisect_right(orden, tam * _SNAP_TAM)
            nuevo[clave] = median(orden[a:b]) if b - a >= _SNAP_MIN_VECINAS else tam
        if nuevo == salida:
            break
        salida = nuevo
    return salida


def _uniforme_activo() -> bool:
    """``LEGERE_PDF_UNIFORME=0`` apaga la regularidad tipográfica (anclas, negrita por grupo, banda de Tz, holguras)."""
    return _entorno.booleano("LEGERE_PDF_UNIFORME", True)


def _dx_pt(ancla, esc: float) -> float:
    return ancla[1] * esc if ancla else 0.0


def _destino_pt(ancla, esc: float):
    return ancla[2] * esc if ancla else None


def _holgura_pt(h, esc: float):
    return (h[0] * esc, h[1] * esc) if h else None


def _tz_ref_pagina(lineas: list[Linea], tams: dict[int, float], esc: float, negritas: set[int], familia: str,
                   estilos: dict | None) -> float | None:
    """Tz mediano de las líneas largas de la página (ancho de caja contra ancho AFM al tamaño elegido): la referencia
    a la que se acota el Tz de TODA línea, para que un texto corto no salga estirado frente a sus vecinos."""
    tzs = []
    for ln in lineas:
        texto = ln.texto.strip()
        t0, t1 = _extremos_x(ln)
        tam = tams.get(id(ln))
        if len(texto) < _ANCHO_MIN_CHARS or not tam or t1 <= t0:
            continue
        est = _ancho_linea_em(ln, texto, id(ln) in negritas, familia, estilos)
        if est > 0:
            tzs.append(100.0 * (t1 - t0) * esc / (est * tam))
    return median(tzs) if len(tzs) >= _SNAP_MIN_VECINAS else None


def _ops_texto(linea: Linea, pagina: Pagina, esc: float, alto_pt: float,
               tope_tam: float = float("inf"), banda: tuple = (None, None),
               invisible: bool = False, tam_base: float | None = None,
               extra_fuentes: bool = False, negrita: bool | None = None,
               estilos: dict | None = None, familia: str = "sans",
               ancho_libre: bool = False, dx_pt: float = 0.0, modo: str = "izq",
               tz_ref: float | None = None, holgura: tuple | None = None,
               destino_pt: float | None = None) -> bytes:
    """Operadores BT..ET de una línea: una sección por palabra, Tz a medida.

    UN tamaño por línea (``tam_base`` si el escritor lo calculó con ``_tamanos_de_linea``;
    si no, desde la altura de la caja) y un Tz de LÍNEA que encaja su ancho; cada palabra
    se desvía como mucho ±10 % de ese Tz para caer en su caja, sin pasar de la palabra
    vecina (las cajas CTC por palabra son ruidosas: con Tz libre salían «con» diminuta
    e «is» enorme). La línea base es la de la línea, no la de cada palabra.

    Si ``banda`` (y_sup, y_inf en px) acota la línea entre dos reglas
    horizontales, la fuente y la línea base se ENCAJAN dentro de la banda: el
    texto queda DENTRO de su celda y nunca cruza una línea de la tabla.
    ``invisible=True`` emite el texto con modo de render 3 (capa OCR invisible
    sobre una imagen: seleccionable/buscable pero no se ve).
    ``extra_fuentes=True`` declara que la página trae F3 (Symbol) y F4 (glyphless): los
    caracteres que WinAnsi no tiene salen en Symbol (griego/matemáticas) o como texto
    invisible y copiable, en vez de «?»."""
    x0, y0, x1, y1 = linea.caja
    alto_linea = (y1 - y0) * esc
    tam = max(TAM_MIN_PT, min(tam_base if tam_base else alto_linea * 0.96, tope_tam))
    # el modo de render Tr PERSISTE en el estado gráfico (no lo resetea BT/ET):
    # hay que fijarlo SIEMPRE explícito, si no el texto tras una capa invisible
    # (encabezado/tabla-imagen) heredaría el 3 y desaparecería
    tr = b"3 Tr " if invisible else b"0 Tr "
    y_sup, y_inf = banda
    by_banda = None
    # SOLO encajar/centrar si la banda es de ~UNA línea (fila real de tabla): en
    # una celda alta multilínea, centrar todas las líneas las colapsaría — ahí
    # manda la línea base normal y el tope por interlineado.
    if (y_sup is not None and y_inf is not None
            and 1 < (y_inf - y_sup) <= 1.8 * (y1 - y0)):
        banda_pt = (y_inf - y_sup) * esc
        tam = max(TAM_MIN_PT, min(tam, banda_pt * 0.80))      # cabe en la banda
        centro_pt = alto_pt - (y_sup + y_inf) / 2.0 * esc     # cap-height centrada
        by_banda = centro_pt - 0.72 * tam / 2.0
    if negrita is None:
        negrita = _es_titulo(linea, pagina) and not _linea_medida(linea, estilos)
    # sin posiciones CTC por palabra, la línea entera ocupa su propia caja
    palabras = linea.palabras or [type("_P", (), {"texto": linea.texto,
                                                  "caja": linea.caja})()]
    visibles = [p for p in palabras if p.texto]
    if not visibles:
        return b""
    corr = [_corridas(p.texto, extra_fuentes) for p in visibles]
    # estilo de cada palabra: la negrita de línea (título confirmado) manda; si no, lo estimado de la imagen
    original = getattr(linea, ATRIBUTO_ORIGINAL, None)
    colores = getattr(estilos, "colores", None) or {}      # color de tinta estimado por palabra (``tipografia.colorear``)
    est_pal = []
    color_linea = None
    if original is not None:
        # traducida: las palabras nuevas no tienen caja medida; la línea toma el estilo (y color) de la mayoría de las originales
        previas = [(estilos or {}).get(_clave_caja(p.caja), (False, False)) for p in original[1] if p.texto]
        n_lin = bool(previas) and sum(1 for n, _ in previas if n) * 2 > len(previas)
        c_lin = bool(previas) and sum(1 for _, c in previas if c) * 2 > len(previas)
        est_pal = [(bool(negrita) or n_lin, c_lin)] * len(visibles)
        color_linea = next((colores[_clave_caja(p.caja)] for p in original[1] if _clave_caja(p.caja) in colores), None)
    else:
        for p in visibles:
            n, c = (estilos or {}).get(_clave_caja(p.caja), (False, False))
            est_pal.append((bool(negrita) or n, c))
    anchos = [_ancho_corridas(c, n, familia, cu) / 1000.0 for c, (n, cu) in zip(corr, est_pal)]   # em, sin espacio
    ancho_texto_em = sum(anchos) + _ancho_familia(" ", False, familia) / 1000.0 * (len(visibles) - 1)
    traducida = bool(getattr(linea, "traducida", False))
    sp_em = _ancho_familia(" ", False, familia) / 1000.0
    t0, t1 = _extremos_x(linea)
    if traducida:
        # texto traducido: se escribe al tamaño de la letra original con su ancho natural (Tz 100, sin estirar). Si no cabe
        # en la caja, primero se AMPLÍA hacia el espacio libre (centrado: simétrico; derecha: hacia la izquierda; nunca fuera
        # de los márgenes ni sobre otra línea) y solo después se REDUCE la letra
        ancho_caja_pt = (x1 - x0) * esc
        if holgura is not None:
            izq_pt, der_pt = holgura
            ancho_caja_pt += 2.0 * min(izq_pt, der_pt) if modo == "cen" else (izq_pt if modo == "der" else der_pt)
        ancho_texto_pt = ancho_texto_em * tam
        if ancho_caja_pt > 0 and ancho_texto_pt > ancho_caja_pt:
            tam = max(TAM_MIN_PT, tam * ancho_caja_pt / ancho_texto_pt)
        tramos = [list(range(len(visibles)))]
        tz_linea = 100.0
        extra_hueco = [0.0]
        ancho_pt = ancho_texto_em * tam
        if modo == "cen":
            inicio = [(destino_pt if destino_pt is not None else ((x0 + x1) / 2.0) * esc) - ancho_pt / 2.0]
        elif modo == "der":
            inicio = [(destino_pt if destino_pt is not None else x1 * esc) - ancho_pt]
        else:
            inicio = [destino_pt if destino_pt is not None else x0 * esc]
    else:
        corta_con_base = bool(tam_base) and len(linea.texto.strip()) < _ANCHO_MIN_CHARS
        if ancho_texto_em > 0 and t1 > t0 and not ancho_libre and not corta_con_base:
            # la letra nunca pasa de lo que admite el ancho de la línea con el Tz mínimo: una caja alta (el detector mezcló un
            # logo detrás del renglón) daba una fuente tal que el texto se salía de la página (membrete de sd_11)
            tam = max(TAM_MIN_PT, min(tam, (t1 - t0) * esc / (ancho_texto_em * _TZ_LINEA[0] / 100.0)))
        hueco_tramo = _GAP_TRAMO_EM * tam
        # tramos: las palabras de un renglón se componen seguidas con el espacio natural de la fuente; solo un hueco grande
        # (salto de columna) abre un tramo nuevo, anclado a su caja
        tramos = [[0]]
        for k in range(1, len(visibles)):
            if (visibles[k].caja[0] - visibles[k - 1].caja[2]) * esc >= hueco_tramo:
                tramos.append([k])
            else:
                tramos[-1].append(k)
        span = sum((visibles[t[-1]].caja[2] - visibles[t[0]].caja[0]) * esc for t in tramos)
        natural = sum(sum(anchos[k] for k in t) + sp_em * (len(t) - 1) for t in tramos)
        # (un texto corto con tamaño de página ya fijado no se acota por su ancho: la caja ajustada a la tinta de «10» es más
        # angosta que su avance AFM; el Tz de la línea absorbe la diferencia, pero acotado a una banda del Tz de la página)
        tz_linea = 100.0
        if natural > 0 and span > 0:
            ajuste = 100.0 * span / (natural * tam)
            if tz_ref:
                b = _BANDA_TZ_CORTA if len(linea.texto.strip()) < _ANCHO_MIN_CHARS else _BANDA_TZ
                tz_linea = max(TZ_MIN, min(TZ_MAX, max(tz_ref * (1 - b), min(tz_ref * (1 + b), ajuste))))
            else:
                tz_linea = max(_TZ_LINEA[0], min(_TZ_LINEA[1], ajuste))
        # holgura por hueco: lo que el Tz acotado no cubre de la caja del tramo se reparte POR IGUAL entre sus espacios (huecos
        # parejos en el renglón y el tramo termina en su caja), dentro de un margen para no abrir ni cerrar de más
        extra_hueco = [0.0] * len(tramos)
        if len(visibles) > 1:
            for i, t in enumerate(tramos):
                if len(t) > 1:
                    caja_pt = (visibles[t[-1]].caja[2] - visibles[t[0]].caja[0]) * esc
                    nat_pt = (sum(anchos[k] for k in t) + sp_em * (len(t) - 1)) * tam * tz_linea / 100.0
                    extra_hueco[i] = max(-_EXTRA_HUECO_EM[0] * tam, min(_EXTRA_HUECO_EM[1] * tam, (caja_pt - nat_pt) / (len(t) - 1)))
        if not _uniforme_activo():
            extra_hueco = [0.0] * len(tramos)
        inicio = [visibles[t[0]].caja[0] * esc + dx_pt for t in tramos]
        if len(tramos) == 1:
            ancho_pt = natural * tam * tz_linea / 100.0 + extra_hueco[0] * (len(tramos[0]) - 1)
            if modo == "der":
                inicio = [t1 * esc + dx_pt - ancho_pt]
            elif modo == "cen":
                inicio = [((t0 + t1) / 2.0) * esc - ancho_pt / 2.0]
    # línea base única: fondo de la caja + descender (o la de la banda)
    by = by_banda if by_banda is not None else alto_pt - y1 * esc + 0.18 * alto_linea
    partes = []
    fin_previo = None
    resync = _RESYNC_EM * tam
    for t, bx0, extra in zip(tramos, inicio, extra_hueco):
        desfase = bx0 - visibles[t[0]].caja[0] * esc          # corrimiento del tramo (ancla, alineación): lo que lleva cada caja a su sitio
        secciones: list[tuple[float, list[int]]] = []
        nat = bx0 if fin_previo is None else max(bx0, fin_previo + 0.2 * tam)
        secciones.append((nat, [t[0]]))
        for prev, k in zip(t, t[1:]):
            fin_prev = nat + anchos[prev] * tam * tz_linea / 100.0
            nat += (anchos[prev] + sp_em) * tam * tz_linea / 100.0 + extra
            objetivo = visibles[k].caja[0] * esc + desfase
            if not traducida and abs(nat - objetivo) > resync:
                nat = max(objetivo, fin_prev + 0.1 * tam)               # se re-ancla a su caja: el temblor grande no se acumula
            secciones.append((nat, [k]))                                # una sección BT por palabra (cada Tj es una palabra)
        for bx, ks in secciones:
            cuerpo = []
            for k in ks:
                if not corr[k]:
                    continue
                p = visibles[k]
                # espacio explícito tras cada palabra salvo la última: sin él, cajas contiguas (CTC) se extraen pegadas («DEINICIO»)
                salida = _corridas(p.texto + (" " if k < len(visibles) - 1 else ""), extra_fuentes)
                rgb = color_linea if original is not None else colores.get(_clave_caja(p.caja))
                relleno, resto = (b"%.3f %.3f %.3f rg " % tuple(v / 255.0 for v in rgb), b"0 g ") if rgb else (b"", b"")
                cuerpo.append(relleno + _tj_corridas(salida, _FUENTES_ESTILO[(familia, *est_pal[k])], tam) + resto)
            if cuerpo:
                partes.append(b"BT %s%.1f Tz %.2f %.2f Td %sET\n" % (tr, tz_linea, bx, by, b"".join(cuerpo)))
        fin_previo = nat + (anchos[t[-1]] + sp_em) * tam * tz_linea / 100.0
    return b"".join(partes)


def _fronteras(tabla) -> tuple[list[float], list[float]]:
    """Fronteras consensuadas de la rejilla (en px de la página).

    Las cajas de celda de SLANet son aproximadas: celdas vecinas no comparten
    el borde exactamente y dibujarlas tal cual monta líneas dobles. Aquí cada
    frontera lógica (columna j / fila i, spans incluidos) se fija a la MEDIANA
    de los bordes de las celdas que empiezan o terminan en ella; los extremos
    caen a la región si ninguna celda los aporta.
    """
    import statistics

    cols: dict[int, list[float]] = {}
    filas: dict[int, list[float]] = {}
    for c in tabla.celdas:
        x0, y0, x1, y1 = c.caja
        cols.setdefault(c.columna, []).append(x0)
        cols.setdefault(c.columna + c.colspan, []).append(x1)
        filas.setdefault(c.fila, []).append(y0)
        filas.setdefault(c.fila + c.rowspan, []).append(y1)
    rx0, ry0, rx1, ry1 = tabla.region

    def _ejes(crudos: dict[int, list[float]], n: int, a: float, b: float) -> list[float]:
        ejes = []
        for i in range(n + 1):
            if crudos.get(i):
                ejes.append(statistics.median(crudos[i]))
            else:                       # frontera sin celdas: interpolar la región
                ejes.append(a + (b - a) * i / n)
        ejes[0], ejes[n] = min(ejes[0], a), max(ejes[n], b)
        return ejes

    return (_ejes(cols, tabla.n_columnas, rx0, rx1),
            _ejes(filas, tabla.n_filas, ry0, ry1))


def _cubierta_por_regla(reglas, horizontal: bool, pos: float, a: float, b: float,
                        tol: float = 8.0) -> bool:
    """¿Una regla detectada ya dibuja esta arista (misma orientación, a ``tol`` px, solapando)?"""
    for x0, y0, x1, y1 in reglas or []:
        if horizontal and abs(y0 - y1) < 1.5 and abs(y0 - pos) <= tol and min(x1, b) - max(x0, a) > 0.5 * (b - a):
            return True
        if not horizontal and abs(x0 - x1) < 1.5 and abs(x0 - pos) <= tol and min(y1, b) - max(y0, a) > 0.5 * (b - a):
            return True
    return False


def _ops_bordes_tablas(pagina: Pagina, esc: float, alto_pt: float, imagen=None,
                       reglas=None) -> bytes:
    """Bordes de tabla del nivel 3 contra la rejilla consensuada (los bordes
    compartidos coinciden → una sola línea visual).

    Sin imagen no hay con qué contrastar: un rectángulo por celda. CON imagen solo se
    dibujan las aristas que EXISTEN en ella (cobertura de las máscaras de líneas, como
    ``tablas_doc``) y que ninguna regla detectada dibuje ya: las cajas de SLANet son
    aproximadas y en una tabla sin reglas de fila el rectángulo de cada celda TACHABA
    el texto de la primera columna."""
    tablas = getattr(pagina, "tablas", None) or []
    masks = None
    if imagen is not None:
        from legereocr.salidas.estructura_tabla import mascaras_lineas
        from legereocr.salidas.tablas_doc import _bordes_de
        try:
            masks = mascaras_lineas(imagen)
        except Exception:
            masks = None
        if masks is None:
            return b""
    partes = []
    vistas: set = set()
    for tabla in tablas:
        if not tabla.celdas:
            continue
        ejes_x, ejes_y = _fronteras(tabla)
        for c in tabla.celdas:
            x0 = ejes_x[c.columna]
            x1 = ejes_x[min(c.columna + c.colspan, tabla.n_columnas)]
            y0 = ejes_y[c.fila]
            y1 = ejes_y[min(c.fila + c.rowspan, tabla.n_filas)]
            if masks is None:
                partes.append(b"%.2f %.2f %.2f %.2f re S\n"
                              % (x0 * esc, alto_pt - y1 * esc,
                                 (x1 - x0) * esc, (y1 - y0) * esc))
                continue
            reales = _bordes_de((x0, y0, x1, y1), masks)
            for clave, horizontal, pos, a, b in (("arriba", True, y0, x0, x1), ("abajo", True, y1, x0, x1),
                                                 ("izq", False, x0, y0, y1), ("der", False, x1, y0, y1)):
                marca = (horizontal, round(pos), round(a), round(b))
                if not reales[clave] or marca in vistas or _cubierta_por_regla(reglas, horizontal, pos, a, b):
                    continue
                vistas.add(marca)
                if horizontal:
                    partes.append(b"%.2f %.2f m %.2f %.2f l S\n" % (a * esc, alto_pt - pos * esc, b * esc, alto_pt - pos * esc))
                else:
                    partes.append(b"%.2f %.2f m %.2f %.2f l S\n" % (pos * esc, alto_pt - a * esc, pos * esc, alto_pt - b * esc))
    if not partes:
        return b""
    return (b"q 0 0 0 RG %.2f w\n" % GROSOR_BORDE_PT) + b"".join(partes) + b"Q\n"


def _fuente_base14(nombre: str) -> pikepdf.Dictionary:
    return pikepdf.Dictionary(
        Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
        BaseFont=pikepdf.Name("/" + nombre),
        Encoding=pikepdf.Name.WinAnsiEncoding)


def _centro_en_figura(caja, figuras) -> bool:
    """¿El centro de ``caja`` cae dentro de alguna figura embebida?"""
    cx = (caja[0] + caja[2]) / 2.0
    cy = (caja[1] + caja[3]) / 2.0
    return any(f.caja[0] <= cx <= f.caja[2] and f.caja[1] <= cy <= f.caja[3]
               for f in figuras)


def _blanquear_papel_local(recorte, imagen, caja):
    """Recorte con el papel en blanco y la tinta con su color: se divide por el papel del ANILLO que rodea la caja (mediana de
    lo claro; ΔE medio del papel contra el blanco de la pagina 1.1 en WildReceipt, antes 8-11). ``LEGERE_FOTO_IMAGEN_BLANCO=local``
    estima ademas el papel local por dilatacion (ΔE 1.9: no mejora)."""
    import cv2
    import numpy as np
    from legereocr.salidas.figuras_doc import _blanquear, _papel_alrededor
    anillo = np.asarray(_papel_alrededor(imagen, caja), dtype=np.float32)
    if os.environ.get("LEGERE_FOTO_IMAGEN_BLANCO", "").strip().lower() != "local":
        return _blanquear(recorte, anillo)
    h, w = recorte.shape[:2]
    k = int(min(51, max(15, 0.8 * min(h, w)))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    papel = cv2.GaussianBlur(cv2.dilate(recorte, kernel), (0, 0), k / 4.0).astype(np.float32)
    papel = np.where(papel >= 0.75 * anillo, papel, anillo)
    papel = np.maximum(papel, 120.0)
    r = np.clip(recorte.astype(np.float32) * 255.0 / papel * (255.0 / 232.0), 0, 255)
    return r.astype(np.uint8)


def _incrustar_cajas(pdf, cajas, imagen, esc: float, alto_pt: float,
                     xobjetos: pikepdf.Dictionary, prefijo: str,
                     margen_frac: float = 0.0, multiplicar: bool = False,
                     calidad: int = _JPEG_CALIDAD_FIGURA, blanquear: bool = False) -> bytes:
    """Recorta cada caja de ``imagen`` (BGR), la embebe como JPEG y la dibuja.

    Genérico: lo usan las figuras (logos/fotos/firmas) y las tablas COMPLEJAS
    que van como imagen. ``prefijo`` nombra los XObject (``/Fig0``, ``/Tab0``).
    """
    from legereocr.salidas.pdf_buscable import _jpeg_de_imagen, _xobjeto_jpeg

    alto_img, ancho_img = imagen.shape[:2]
    partes: list[bytes] = []
    for i, caja in enumerate(cajas):
        x0, y0, x1, y1 = caja
        margen = (max(_MARGEN_FIGURA_MIN_PX, int(max(x1 - x0, y1 - y0) * margen_frac))
                  if margen_frac else 0)
        cx0 = max(0, int(round(x0)) - margen)
        cy0 = max(0, int(round(y0)) - margen)
        cx1 = min(ancho_img, int(round(x1)) + margen)
        cy1 = min(alto_img, int(round(y1)) + margen)
        if cx1 - cx0 < 2 or cy1 - cy0 < 2:
            continue
        recorte = imagen[cy0:cy1, cx0:cx1]
        if blanquear and imagen.ndim == 3:        # el papel del recorte = el de la página tecleada (blanco)
            recorte = _blanquear_papel_local(recorte, imagen, (cx0, cy0, cx1, cy1))
        datos, modo = _jpeg_de_imagen(recorte, calidad)
        nombre = f"/{prefijo}{i}"
        xobjetos[nombre] = pdf.make_indirect(
            _xobjeto_jpeg(pdf, datos, modo, cx1 - cx0, cy1 - cy0))
        ancho = (cx1 - cx0) * esc
        alto = (cy1 - cy0) * esc
        px = cx0 * esc
        py = alto_pt - cy1 * esc           # esquina inferior izquierda en pt
        modo = b"/GSMul gs " if multiplicar else b""
        partes.append(b"q %s%.2f 0 0 %.2f %.2f %.2f cm %s Do Q\n"
                      % (modo, ancho, alto, px, py, nombre.encode("ascii")))
    return b"".join(partes)


def _incrustar_figuras(pdf, figuras, imagen, esc: float, alto_pt: float,
                       xobjetos: pikepdf.Dictionary) -> bytes:
    """Figuras (logos/fotos/firmas) como imagen JPEG, con margen para no rasurar."""
    return _incrustar_cajas(pdf, [f.caja for f in figuras], imagen, esc, alto_pt,
                            xobjetos, "Fig", margen_frac=_MARGEN_FIGURA)


def _cajas_palabras_render(lineas) -> list[tuple]:
    """Cajas de las palabras OCR (o de la línea si no trae palabras)."""
    cajas: list[tuple] = []
    for linea in lineas or []:
        if linea.palabras:
            cajas.extend(p.caja for p in linea.palabras if p.texto.strip())
        elif linea.texto.strip():
            cajas.append(linea.caja)
    return cajas


def _binarizar(gris):
    """Ink (255) / papel (0) por Otsu global — limpio en áreas planas.

    El umbral ADAPTATIVO genera ruido de sal en los grandes blancos del papel
    (cada microvariación cruza el umbral local), inflando la "tinta": para
    detectar líneas y medir tinta residual se usa Otsu, que separa ink/papel
    por un único corte de histograma sin inventar ruido en el fondo.
    """
    import cv2

    _, binaria = cv2.threshold(gris, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binaria


def _detectar_reglas(imagen) -> list[tuple]:
    """Líneas rectas (horizontales y verticales) DIBUJADAS en la imagen.

    Morfología: una apertura con un kernel largo deja solo los trazos continuos
    de al menos ``_REGLA_MIN_FRAC`` del lado, y se descartan los componentes más
    gruesos que ``_REGLA_GROSOR_MAX_PX`` (manchas/sólidos). Devuelve segmentos
    ``(x0, y0, x1, y1)`` en px de la imagen corregida — las líneas reales de los
    recuadros/tablas del documento, para redibujarlas como vectores.
    """
    import cv2

    gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    binaria = _binarizar(gris)
    alto, ancho = binaria.shape
    segmentos: list[tuple] = []
    for eje, largo_min in (("h", max(12, int(ancho * _REGLA_MIN_FRAC))),
                           ("v", max(12, int(alto * _REGLA_MIN_FRAC)))):
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (largo_min, 1) if eje == "h" else (1, largo_min))
        morf = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel)
        n, _, stats, _ = cv2.connectedComponentsWithStats(morf, 8)
        for i in range(1, n):
            x, y, w, h, _area = stats[i]
            if eje == "h" and w >= largo_min and h <= _REGLA_GROSOR_MAX_PX:
                yc = y + h / 2.0
                segmentos.append((float(x), yc, float(x + w), yc))
            elif eje == "v" and h >= largo_min and w <= _REGLA_GROSOR_MAX_PX:
                xc = x + w / 2.0
                segmentos.append((xc, float(y), xc, float(y + h)))
    return segmentos


_REGLA_MIN_ALTOS = 2.5      # una regla real mide >= 2.5 alturas de palabra (ruido/foto: 0.5-1.6; reglas: 6+)
_REGLA_MIN_TOPE_FRAC = 0.25 # ...pero nunca se exige más del 25 % del lado de la página


def _filtrar_reglas_ruido(segmentos, cajas_palabras, ancho: int, alto: int):
    """Descarta las rayas cortas que son ruido: bordes de glifo, pliegues y manchas de foto.

    La morfología deja pasar trazos de solo ~3 % del lado (12 px en una foto chica): en un
    ticket salían «=», «|» y «+» sueltos junto a los dígitos. Una regla de recuadro, de
    tabla o de subrayado mide varias alturas de palabra; el mínimo es ``_REGLA_MIN_ALTOS`` ×
    la altura mediana de las palabras OCR (acotado a una fracción del lado de la página).
    Sin palabras no hay con qué medir y se conservan."""
    alturas = [c[3] - c[1] for c in cajas_palabras if c[3] > c[1]]
    if not alturas:
        return list(segmentos)
    minimo = min(_REGLA_MIN_ALTOS * median(alturas), _REGLA_MIN_TOPE_FRAC * max(ancho, alto))
    return [s for s in segmentos if max(abs(s[2] - s[0]), abs(s[3] - s[1])) >= minimo]


_BORDE_PAPEL_FRAC = 0.02    # una raya paralela al borde y a menos del 2 % del lado es el borde del papel o de la mesa


def _quitar_bordes_de_papel(segmentos, cajas_palabras, ancho: int, alto: int):
    """Descarta las rayas pegadas al borde de la página (borde del papel o de la mesa que quedó tras aplanar una
    foto): paralelas a ese borde, a menos de ``_BORDE_PAPEL_FRAC`` del lado y sin ninguna palabra OCR entre ellas
    y el borde. Un recuadro real del documento queda más adentro o deja texto por fuera."""
    if not segmentos:
        return list(segmentos)
    res = []
    for s in segmentos:
        x0, y0, x1, y1 = s
        borde = False
        if abs(x1 - x0) < 1e-6:
            m = _BORDE_PAPEL_FRAC * ancho
            if x0 <= m:
                borde = not any(c[0] < x0 for c in cajas_palabras)
            elif x0 >= ancho - m:
                borde = not any(c[2] > x0 for c in cajas_palabras)
        elif abs(y1 - y0) < 1e-6:
            m = _BORDE_PAPEL_FRAC * alto
            if y0 <= m:
                borde = not any(c[1] < y0 for c in cajas_palabras)
            elif y0 >= alto - m:
                borde = not any(c[3] > y0 for c in cajas_palabras)
        if not borde:
            res.append(s)
    return res


def _ops_reglas(segmentos: list[tuple], esc: float, alto_pt: float) -> bytes:
    """Dibuja los segmentos detectados como trazos vectoriales (volteo Y)."""
    if not segmentos:
        return b""
    partes = [b"q 0 0 0 RG %.2f w\n" % _REGLA_GROSOR_PT]
    for x0, y0, x1, y1 in segmentos:
        partes.append(b"%.2f %.2f m %.2f %.2f l S\n"
                      % (x0 * esc, alto_pt - y0 * esc, x1 * esc, alto_pt - y1 * esc))
    partes.append(b"Q\n")
    return b"".join(partes)


def _es_vertical(caja, texto: str) -> bool:
    """¿La línea es texto VERTICAL/rotado? (caja mucho más alta que ancha).

    El OCR de un rótulo de margen rotado da una caja alta y angosta; transcrito
    en horizontal saldría como basura encimada. General (no por documento): se
    omite si la caja es >2.5× más alta que ancha y tiene varios caracteres."""
    w = caja[2] - caja[0]
    h = caja[3] - caja[1]
    return w > 0 and h > 2.5 * w and len(texto.strip()) >= 3


_CONF_VERTICAL_MIN = 0.85         # un rótulo girado solo se escribe si el reconocimiento está firme (el resto sigue omitido)
_CONF_FIRMA_MAX = 0.80            # una lectura de baja confianza sobre una firma es el garabato leído como letras
_FIRMA_SOLAPE_MIN = 0.30          # fracción de la firma que la caja de la línea debe cubrir


_VERTICAL_ALNUM_MIN = 4           # un rótulo vertical real trae al menos un token alfanumérico de este largo
_VERTICAL_DIVERSIDAD_MIN = 3      # y al menos tantos caracteres distintos (una racha «mmmmmmm» es una columna de marcas)


def _vertical_legible(linea) -> bool:
    """Un rótulo girado solo se escribe si el reconocimiento está firme Y parece texto: no una racha de un mismo
    carácter (la columna de «E» del margen de un ticket sale como «mmmmmmm» con confianza 0.98) y con algún token
    alfanumérico de largo suficiente (un número de serie, una palabra)."""
    if linea.confianza < _CONF_VERTICAL_MIN:
        return False
    texto = linea.texto.strip()
    if len({c for c in texto if not c.isspace()}) < _VERTICAL_DIVERSIDAD_MIN:
        return False
    return re.search(r"[0-9A-Za-zÀ-ÿ]{%d}" % _VERTICAL_ALNUM_MIN, texto) is not None


def _ops_texto_vertical(linea: Linea, esc: float, alto_pt: float) -> bytes:
    """Línea vertical (el reconocimiento la tumba con ``rot90``: se lee de ARRIBA a ABAJO, letras con la cabeza a la
    derecha) escrita girada -90 grados dentro de su caja. Se dibuja como línea horizontal virtual y se gira con ``cm``."""
    x0, y0, x1, y1 = linea.caja
    largo, grueso = y1 - y0, x1 - x0
    virtual = Linea(texto=linea.texto, caja=(0.0, 0.0, float(largo), float(grueso)),
                    confianza=linea.confianza, palabras=[])
    cuerpo = _ops_texto(virtual, None, esc, grueso * esc, negrita=False, extra_fuentes=True)
    if not cuerpo:
        return b""
    return b"q 0 -1 1 0 %.2f %.2f cm %s Q\n" % (x0 * esc, alto_pt - y0 * esc, cuerpo)


def _umbral_foto_imagen() -> float:
    """Umbral de confianza bajo el cual un renglon de una foto va como imagen (0 = apagado)."""
    v = os.environ.get("LEGERE_FOTO_IMAGEN_CONF", "").strip()
    try:
        return float(v) if v else _FOTO_IMAGEN_CONF_DEFECTO
    except ValueError:
        return _FOTO_IMAGEN_CONF_DEFECTO


_FOTO_IMAGEN_SIMBOLOS = 0.5      # renglon de mas de la mitad de simbolos (rayas ====, ****) con confianza < 0.97
_FOTO_IMAGEN_SIMBOLOS_CONF = 0.97


def _va_como_imagen_foto(linea, umbral: float) -> bool:
    """Renglon de una foto que se queda como imagen: confianza < ``umbral`` (letra a mano, logo, sello) o una raya de
    simbolos que el OCR deletrea (``====``, ``****``) con confianza no perfecta. Calibrado en WildReceipt AJUSTE."""
    if linea.confianza < umbral:
        return True
    t = "".join(linea.texto.split())
    if len(t) >= 2 and linea.confianza < _FOTO_IMAGEN_SIMBOLOS_CONF:
        return sum(not c.isalnum() for c in t) / len(t) > _FOTO_IMAGEN_SIMBOLOS
    return False


def _vecinas_foto() -> tuple[float, float]:
    """``LEGERE_FOTO_IMAGEN_VECINAS=semilla:tope`` (p. ej. ``0.88:0.93``; sin fijar o ``0``: apagado): la letra a mano viene en
    bloques; un renglon con confianza < ``tope`` pegado a uno con confianza < ``semilla`` se queda tambien como imagen."""
    v = os.environ.get("LEGERE_FOTO_IMAGEN_VECINAS", "").strip()
    try:
        a, b = (float(x) for x in v.split(":"))
        return a, b
    except ValueError:
        return 0.0, 0.0


def _ids_con_vecinas(lineas: list, ids: set, semilla: float, tope: float) -> set:
    """Amplia ``ids`` con los renglones de confianza < ``tope`` contiguos (hueco vertical < 0.6 alturas y solape en x) a uno
    ya elegido o de confianza < ``semilla``. Un solo paso: no encadena."""
    base = [ln for ln in lineas if id(ln) in ids or ln.confianza < semilla]
    out = set(ids) | {id(ln) for ln in base}
    for ln in lineas:
        if id(ln) in out or ln.confianza >= tope:
            continue
        for sd in base:
            alto = min(ln.caja[3] - ln.caja[1], sd.caja[3] - sd.caja[1])
            hueco = max(ln.caja[1] - sd.caja[3], sd.caja[1] - ln.caja[3])
            solape = min(ln.caja[2], sd.caja[2]) - max(ln.caja[0], sd.caja[0])
            if hueco < 0.6 * alto and solape > 0:
                out.add(id(ln))
                break
    return out


_RELECTURA_UMBRAL_DEFECTO = 0.88      # el valor ``1`` de la variable; el medido y recomendado es 0.80


def _umbral_relectura() -> float:
    """``LEGERE_FOTO_RELECTURA=<umbral>`` (0 o sin fijar: apagado; ``1`` = umbral por defecto): puntaje de relectura (media de las
    confianzas de varias lecturas del recorte) por debajo del cual el renglón de una foto no es fiable y se queda como imagen."""
    v = os.environ.get("LEGERE_FOTO_RELECTURA", "").strip()
    try:
        x = float(v) if v else 0.0
    except ValueError:
        return 0.0
    return _RELECTURA_UMBRAL_DEFECTO if x >= 1.0 else max(0.0, x)


def _inestabilidad_de_lineas(lineas: list, filas) -> dict:
    """``{id(linea): puntaje}`` emparejando por caja las entradas ``[x0,y0,x1,y1,puntaje,...]`` de ``foto_relectura``."""
    out: dict = {}
    for ln in lineas:
        for f in filas or []:
            if all(abs(a - b) <= 2.0 for a, b in zip(ln.caja, f[:4])):
                out[id(ln)] = float(f[4])
                break
    return out


def _es_trozo_corto(linea) -> bool:
    ancho = linea.caja[2] - linea.caja[0]
    alto = max(1.0, linea.caja[3] - linea.caja[1])
    return len("".join(linea.texto.split())) <= 3 or ancho < 1.5 * alto


def _resolver_islitas(lineas: list, ids: set, inest: dict, umbral_rel: float) -> set:
    """Un trozo corto que iria solo a imagen DENTRO de un renglon tecleado (islita): segun la senal del renglon entero, o va
    todo el renglon a imagen (alguno inestable, d >= ``umbral_rel``) o el trozo se teclea. Sin senal de relectura, se teclea."""
    out = set(ids)
    for ln in lineas:
        if id(ln) not in ids or not _es_trozo_corto(ln):
            continue
        alto = max(1.0, ln.caja[3] - ln.caja[1])
        fila = []
        for o in lineas:
            if o is ln or id(o) in ids:
                continue
            ov = min(ln.caja[3], o.caja[3]) - max(ln.caja[1], o.caja[1])
            if ov < 0.5 * min(alto, max(1.0, o.caja[3] - o.caja[1])):
                continue
            hueco = max(o.caja[0] - ln.caja[2], ln.caja[0] - o.caja[2])
            if hueco < 4 * alto:
                fila.append(o)
        if not fila:
            continue                    # no esta rodeado de texto tecleado: es un trozo de imagen legitimo
        if umbral_rel and min([inest.get(id(o), 1.0) for o in fila] + [inest.get(id(ln), 1.0)]) < umbral_rel:
            out.update(id(o) for o in fila)
        else:
            out.discard(id(ln))
    return out


def _es_pagina_de_foto(pagina) -> bool:
    diag = getattr(pagina, "diagnostico", None) or {}
    return bool(diag.get("foto") or diag.get("foto_correccion"))


def _unir_cajas_contiguas(cajas: list[tuple], lineas: list, huecos_max: float = 0.6) -> list[tuple]:
    """Renglones seguidos que van a imagen -> UN bloque (no un mosaico de tiras). Dos cajas se unen si su hueco vertical
    es menor que ``huecos_max`` alturas de renglon y el bloque resultante no cubre el centro de un renglon que SI va
    tecleado (``lineas`` = los renglones tecleados)."""
    if len(cajas) < 2:
        return list(cajas)
    orden = sorted(cajas, key=lambda c: (c[1] + c[3]) / 2)
    bloques = [list(orden[0])]
    for c in orden[1:]:
        b = bloques[-1]
        alto = min(b[3] - b[1], c[3] - c[1])
        union = (min(b[0], c[0]), min(b[1], c[1]), max(b[2], c[2]), max(b[3], c[3]))
        hueco = c[1] - b[3]
        solapa_x = min(b[2], c[2]) - max(b[0], c[0]) > 0
        tapa = any(union[0] <= (ln.caja[0] + ln.caja[2]) / 2 <= union[2]
                   and union[1] <= (ln.caja[1] + ln.caja[3]) / 2 <= union[3] for ln in lineas)
        if solapa_x and hueco < huecos_max * alto and not tapa:
            bloques[-1] = list(union)
        else:
            bloques.append(list(c))
    return [tuple(b) for b in bloques]


def _guarda_foto(linea: Linea, dudosas: list) -> bool:
    """Renglón que la guarda de la segunda lectura de fotos marcó como dudoso (``diagnostico["foto_lineas_dudosas"]``):
    va como recorte aunque la página se lea bien."""
    return bool(dudosas) and any(all(abs(a - b) <= 2.0 for a, b in zip(linea.caja, c)) for c in dudosas)


def _es_lectura_de_firma(linea, embebibles) -> bool:
    """¿Es la lectura OCR (baja confianza) de una firma que ya va como imagen? Su caja cubre buena parte del trazo
    aunque su centro caiga fuera (la detección mezcla el garabato con trazos vecinos)."""
    if not embebibles or linea.confianza >= _CONF_FIRMA_MAX:
        return False
    for fig in embebibles:
        if getattr(fig, "clase", "") != "firma":
            continue
        fx0, fy0, fx1, fy1 = fig.caja
        area = (fx1 - fx0) * (fy1 - fy0)
        if area <= 0:
            continue
        ix = min(linea.caja[2], fx1) - max(linea.caja[0], fx0)
        iy = min(linea.caja[3], fy1) - max(linea.caja[1], fy0)
        if ix > 0 and iy > 0 and ix * iy / area >= _FIRMA_SOLAPE_MIN:
            return True
    return False


def _en_regiones(caja, regiones) -> bool:
    """¿El centro de ``caja`` cae dentro de alguna región ``(x0,y0,x1,y1)``?"""
    cx = (caja[0] + caja[2]) / 2.0
    cy = (caja[1] + caja[3]) / 2.0
    return any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in regiones)


def _tabla_compleja(tabla, alto_pagina: float) -> bool:
    """¿La tabla es densa/compleja (→ imagen + OCR invisible) o simple (→ vectorial)?

    Compleja si: tiene >= 4 columnas, o celdas COMBINADAS (spans), o está en la
    franja de CABECERA (arriba del 18 % de la página). Estas no se reconstruyen
    fieles con texto vectorial; se dejan como imagen recortada (idéntica) con
    una capa de texto invisible para que sigan siendo seleccionables/buscables."""
    if tabla.n_columnas >= 4:
        return True
    if any(c.colspan > 1 or c.rowspan > 1 for c in tabla.celdas):
        return True
    if alto_pagina and tabla.caja[1] < 0.18 * alto_pagina:
        return True
    return False


def _fronteras_dedup(tabla) -> tuple:
    """Fronteras (x, y) de la tabla con las casi-pegadas FUSIONADAS.

    Las líneas gruesas dejan dos fronteras y el detector inventa columnas/filas
    finas; se fusionan con tolerancia proporcional al tamaño (sin tocar las
    columnas reales, mucho más anchas)."""
    def _dedup(vals, tol):
        salida = []
        for v in sorted(vals):
            if salida and v - salida[-1] <= tol:
                salida[-1] = (salida[-1] + v) / 2.0
            else:
                salida.append(v)
        return salida

    cx, cy = tabla.fronteras_x, tabla.fronteras_y
    aw = (cx[-1] - cx[0]) if len(cx) >= 2 else 0
    ah = (cy[-1] - cy[0]) if len(cy) >= 2 else 0
    return _dedup(cx, max(14.0, 0.025 * aw)), _dedup(cy, max(10.0, 0.02 * ah))


def _ops_tabla_rejilla(fx, fy, esc: float, alto_pt: float) -> bytes:
    """Dibuja SOLO la rejilla consensuada de la tabla (una línea por frontera).

    El texto de las celdas NO se dibuja aquí: lo pone el motor del cuerpo
    (``_ops_texto``) con la MISMA fuente que el resto, acotado a su fila por
    estas fronteras — así las letras de la tabla son idénticas a las de fuera."""
    if len(fx) < 2 or len(fy) < 2:
        return b""
    partes = [b"q 0 0 0 RG %.2f w\n" % _REGLA_GROSOR_PT]
    x_izq, x_der = fx[0] * esc, fx[-1] * esc
    y_sup, y_inf = alto_pt - fy[0] * esc, alto_pt - fy[-1] * esc
    for x in fx:
        partes.append(b"%.2f %.2f m %.2f %.2f l S\n"
                      % (x * esc, y_sup, x * esc, y_inf))
    for y in fy:
        yy = alto_pt - y * esc
        partes.append(b"%.2f %.2f m %.2f %.2f l S\n" % (x_izq, yy, x_der, yy))
    partes.append(b"Q\n")
    return b"".join(partes)


def _envolver(texto: str, tam: float, ancho_util: float) -> list[str]:
    """Parte ``texto`` en líneas que caben en ``ancho_util`` (pt) a tamaño ``tam``."""
    lineas, actual = [], ""
    for palabra in texto.split():
        cand = (actual + " " + palabra).strip()
        if not actual or _ancho_milesimas(cand, False) / 1000.0 * tam <= ancho_util:
            actual = cand
        else:
            lineas.append(actual)
            actual = palabra
    if actual:
        lineas.append(actual)
    return lineas


def _ops_tabla_texto(tabla, esc: float, alto_pt: float) -> bytes:
    """Texto de la tabla: por celda, con la fuente del CUERPO (tamaño de las
    palabras OCR de la celda) y **ajuste de línea** dentro de la celda — el
    texto largo se ENVUELVE en varias líneas (como el original), no se comprime;
    el bloque va centrado en la celda y la fuente se encoge si no cabe."""
    from statistics import median

    partes = []
    for c in tabla.celdas:
        texto = c.texto().strip()
        if not texto:
            continue
        x0, y0, x1, y1 = c.caja
        ancho_util = (x1 - x0) * esc - 2 * _PAD_CELDA_PT
        alto_celda = (y1 - y0) * esc
        if ancho_util <= 1:
            continue
        alturas = [p.caja[3] - p.caja[1] for p in c.palabras if p.texto.strip()
                   and p.caja[3] > p.caja[1]]
        tam = max(TAM_MIN_PT, min((median(alturas) if alturas else (y1 - y0)) * esc
                                  * 0.96, alto_celda * 0.85))
        renglones = _envolver(texto, tam, ancho_util)
        inter = tam * 1.18
        # si el bloque no cabe de alto, encoger la fuente (y re-envolver)
        while len(renglones) * inter > alto_celda - 2 and tam > TAM_MIN_PT + 0.5:
            tam *= 0.88
            inter = tam * 1.18
            renglones = _envolver(texto, tam, ancho_util)
        centro = alto_pt - (y0 + y1) / 2.0 * esc            # centro vertical (pt)
        tope = centro + len(renglones) * inter / 2.0        # tope del bloque
        bx = x0 * esc + _PAD_CELDA_PT
        for i, renglon in enumerate(renglones):
            by = tope - (i + 0.78) * inter
            estimado = _ancho_milesimas(renglon, False) / 1000.0 * tam
            tz = 100.0
            if estimado > ancho_util and estimado > 0:      # palabra suelta larga
                tz = max(TZ_MIN, 100.0 * ancho_util / estimado)
            partes.append(b"BT 0 Tr /F1 %.2f Tf %.1f Tz %.2f %.2f Td (%s) Tj ET\n"
                          % (tam, tz, bx, by, _literal(renglon)))
    return b"".join(partes)


def _quitar_reglas_de_tablas(segmentos, tablas_vis, tol: float = 32.0):
    """Descarta las líneas crudas que pertenecen a una tabla reconstruida.

    Una línea cruda sobra si (a) se ALINEA con una línea de la rejilla consensuada
    de la tabla (misma orientación, a <= ``tol`` y con extensión solapada) — así
    no se duplica con la rejilla limpia, aunque la cruda sobresalga del marco —, o
    (b) su centro cae dentro de la región de la tabla (marcas internas)."""
    if not tablas_vis:
        return segmentos
    vert, horz, regiones = [], [], []
    for t in tablas_vis:
        fx, fy = t.fronteras_x, t.fronteras_y
        if len(fx) < 2 or len(fy) < 2:
            continue
        for x in fx:
            vert.append((x, fy[0], fy[-1]))
        for y in fy:
            horz.append((y, fx[0], fx[-1]))
        regiones.append(t.caja)
    salida = []
    for s in segmentos:
        x0, y0, x1, y1 = s
        if abs(y0 - y1) < 1.5 and any(
                abs(y0 - hy) <= tol and min(x1, hx1) - max(x0, hx0) > -tol
                for hy, hx0, hx1 in horz):
            continue
        if abs(x0 - x1) < 1.5 and any(
                abs(x0 - vx) <= tol and min(y1, vy1) - max(y0, vy0) > -tol
                for vx, vy0, vy1 in vert):
            continue
        if _en_regiones(s, regiones):
            continue
        salida.append(s)
    return salida


def _quitar_lineas_sobre_texto(reglas, cajas_palabras):
    """Omite las líneas que ATRAVIESAN el texto: dobleces de la hoja, rayones y
    marcas del escaneo cruzan las palabras; una línea de tabla/recuadro real
    bordea celdas, NO pasa por encima de las letras. Un SUBRAYADO (al pie del
    glifo) se conserva. Limpia el documento de esas marcas."""
    salida = []
    for s in reglas:
        x0, y0, x1, y1 = s
        cruza = False
        if abs(y0 - y1) < 1.5:                       # horizontal
            for px0, py0, px1, py1 in cajas_palabras:
                h = py1 - py0
                if px0 < x1 and x0 < px1 and py0 + 0.15 * h <= y0 <= py1 - 0.12 * h:
                    cruza = True
                    break
        elif abs(x0 - x1) < 1.5:                      # vertical
            for px0, py0, px1, py1 in cajas_palabras:
                w = px1 - px0
                if py0 < y1 and y0 < py1 and px0 + 0.15 * w <= x0 <= px1 - 0.15 * w:
                    cruza = True
                    break
        if not cruza:
            salida.append(s)
    return salida


def _reglas_horizontales(segmentos) -> list[tuple]:
    """De los segmentos, los horizontales como ``(y, x0, x1)`` ordenados por y."""
    hs = [(s[1], min(s[0], s[2]), max(s[0], s[2]))
          for s in segmentos if abs(s[1] - s[3]) < 1.5]
    hs.sort()
    return hs


def _banda_de_linea(caja, reglas_h) -> tuple:
    """Banda vertical (y_sup, y_inf) entre las reglas horizontales que encierran
    la línea (solapando su rango x). ``None`` en un lado si no hay regla cerca."""
    x0, y0, x1, y1 = caja
    cy = (y0 + y1) / 2.0
    arriba = abajo = None
    for y, rx0, rx1 in reglas_h:
        if min(x1, rx1) - max(x0, rx0) <= 0:        # no solapa en x: no aplica
            continue
        if y <= y0 and (arriba is None or y > arriba):
            arriba = y
        elif y >= y1 and (abajo is None or y < abajo):
            abajo = y
    return arriba, abajo


def _palabras_en(caja, cajas_palabras) -> int:
    x0, y0, x1, y1 = caja
    n = 0
    for px0, py0, px1, py1 in cajas_palabras:
        if x0 <= (px0 + px1) / 2 <= x1 and y0 <= (py0 + py1) / 2 <= y1:
            n += 1
    return n


def _fraccion_tinta_residual(caja, imagen, cajas_palabras, segmentos) -> float:
    """Fracción de tinta de ``caja`` que NO es texto OCR ni línea detectada.

    Trazos a mano (firma) o un sello sobre texto dejan tinta tras borrar las
    cajas de palabras y las líneas: esa fracción distingue un bloque de FIRMAS
    (alta) de una tabla/formulario de puro texto (≈0, va como líneas+texto).
    """
    import cv2

    x0 = max(0, int(round(caja[0]))); y0 = max(0, int(round(caja[1])))
    x1 = min(imagen.shape[1], int(round(caja[2])))
    y1 = min(imagen.shape[0], int(round(caja[3])))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0
    recorte = imagen[y0:y1, x0:x1]
    gris = recorte if recorte.ndim == 2 else cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
    binaria = _binarizar(gris)
    for px0, py0, px1, py1 in cajas_palabras:               # borrar texto (margen)
        ix0 = int(max(px0 - 2, x0) - x0); iy0 = int(max(py0 - 2, y0) - y0)
        ix1 = int(min(px1 + 2, x1) - x0); iy1 = int(min(py1 + 2, y1) - y0)
        if ix1 > ix0 and iy1 > iy0:
            binaria[iy0:iy1, ix0:ix1] = 0
    for sx0, sy0, sx1, sy1 in segmentos:                   # borrar líneas
        cv2.line(binaria, (int(sx0 - x0), int(sy0 - y0)),
                 (int(sx1 - x0), int(sy1 - y0)), 0, 9)
    # abrir para quitar motas/restos finos: un trazo a mano (firma) sobrevive,
    # el ruido suelto y los bordes de glifo no
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    residual = int((binaria > 0).sum())
    return residual / float((y1 - y0) * (x1 - x0))


def _sin_fondo_de_foto(imagen, cajas=None):
    """``imagen`` con lo que cae FUERA del papel de una foto (mesa estirada por el desabombado) en blanco: ahi no
    hay documento, y sus rayas se tomaban por reglas, tablas y figuras. Sin papel que recortar (escaneo, PDF) devuelve
    la misma imagen. OPT-IN: ``LEGERE_PAPEL_FUERA=1``."""
    return _blanquear_fuera_del_papel(imagen, _papel_de_foto(imagen, cajas))


def _linea_fuera_del_papel(caja, papel) -> bool:
    from legereocr.salidas.figuras_doc import caja_fuera_del_papel
    return caja_fuera_del_papel(caja, papel)


def _blanquear_fuera_del_papel(imagen, papel):
    """``imagen`` con lo de fuera del casco ``papel`` en blanco (la misma imagen si no hay casco)."""
    if papel is None:
        return imagen
    import cv2
    import numpy as np
    alto, ancho = imagen.shape[:2]
    casco = cv2.resize(papel[0].astype(np.float32), (ancho, alto), interpolation=cv2.INTER_LINEAR)
    fuera = casco < 0.5
    if not fuera.any():
        return imagen
    copia = imagen.copy()
    copia[fuera] = 255
    return copia


def _losa_oscura(imagen, caja, frac: float = 0.40, tope: int = 60) -> bool:
    """Region casi toda negra (banda del marco o de la mesa de una foto): ni logo, ni sello, ni firma. Solo se aplica con
    ``LEGERE_PAPEL_FUERA=1`` (cuando hay casco del papel)."""
    import cv2
    x0, y0, x1, y1 = (int(v) for v in caja)
    alto, ancho = imagen.shape[:2]
    m = 0.02 * max(alto, ancho)
    if not (x0 <= m or y0 <= m or x1 >= ancho - m or y1 >= alto - m):
        return False                                    # una losa de marco toca el borde de la foto; un logo negro no
    zona = imagen[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    if zona.size == 0:
        return False
    g = zona if zona.ndim == 2 else cv2.cvtColor(zona, cv2.COLOR_BGR2GRAY)
    return float((g < tope).mean()) >= frac


def papel_desde_poligono(poligono, forma, lado: float = 640.0):
    """Casco ``(mascara float32 reducida, escala)`` (el formato de ``casco_papel``) desde el contorno del papel que dejo
    la correccion de foto (px de la imagen corregida de tamano ``forma``). ``None`` sin contorno."""
    if not poligono or len(poligono) < 3:
        return None
    import cv2
    import numpy as np
    alto, ancho = forma[:2]
    esc = min(1.0, lado / max(alto, ancho))
    m = np.zeros((max(1, int(round(alto * esc))), max(1, int(round(ancho * esc)))), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poligono, np.float64) * esc).astype(np.int32)], 1)
    return m.astype(np.float32), esc


def _papel_de_foto(imagen, cajas=None, poligono=None):
    """Casco del papel si la imagen es una foto con fondo (``None`` si no, o sin ``LEGERE_PAPEL_FUERA=1``).
    Con ``poligono`` (el papel que midio la correccion de foto) manda sobre el casco por pixeles."""
    import os
    if (not _entorno.booleano("LEGERE_PAPEL_FUERA", False)):
        return None
    if poligono and _entorno.booleano("LEGERE_PAPEL_MASCARA", True):
        return papel_desde_poligono(poligono, imagen.shape)
    from legereocr.salidas.figuras_doc import casco_papel
    try:
        return casco_papel(imagen, cajas)
    except Exception:                                   # noqa: BLE001 - un fallo del casco no tumba el PDF
        return None


def _detectar_trazos_a_mano(imagen, cajas_palabras, segmentos, excluidas) -> list:
    """Cajas de tinta SIN texto reconocible ni línea de formulario (firmas, rúbricas).

    El layout no siempre marca una firma garabateada como figura; si se omitiera,
    el transcrito la perdería (el OCR no la lee y no es una regla). Se binariza,
    se borra lo explicado (palabras OCR con margen, reglas detectadas, regiones
    ya embebidas) y se agrupa la tinta restante por dilatación. Un grupo es
    firma si es lo bastante grande y denso en trazos; se descartan los puntos
    guía (muy bajos), los bordes de escáner (tocan el borde) y las motas.
    Devuelve objetos con ``.caja`` (como ``Figura``) en px de la imagen.
    """
    import cv2
    import numpy as np

    gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    alto, ancho = gris.shape[:2]
    binaria = _binarizar(gris)
    tinta_cruda = binaria.copy()
    for px0, py0, px1, py1 in cajas_palabras:
        binaria[max(0, int(py0) - 3):max(0, int(py1) + 3),
                max(0, int(px0) - 3):max(0, int(px1) + 3)] = 0
    for sx0, sy0, sx1, sy1 in segmentos:
        cv2.line(binaria, (int(sx0), int(sy0)), (int(sx1), int(sy1)), 0, 9)
    for ex0, ey0, ex1, ey1 in excluidas:
        binaria[max(0, int(ey0)):max(0, int(ey1)), max(0, int(ex0)):max(0, int(ex1))] = 0
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    lado = max(ancho, alto)
    k = max(9, int(lado * _TRAZO_UNION_FRAC)) | 1
    unida = cv2.dilate(binaria, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(unida, 8)
    cajas = []
    for i in range(1, n):
        x, y, w, h, _a = stats[i]
        pts = cv2.findNonZero(binaria[y:y + h, x:x + w])
        if pts is None:
            continue
        # medidas sobre la tinta real (sin el halo de la dilatación)
        bx, by, bw, bh = cv2.boundingRect(pts)
        bx += x
        by += y
        tinta = int((binaria[by:by + bh, bx:bx + bw] > 0).sum())
        if (bw < lado * _TRAZO_MIN_LADO_FRAC or bh < lado * _TRAZO_MIN_ALTO_FRAC
                or tinta < ancho * alto * _TRAZO_MIN_TINTA_FRAC
                or max(bw, bh) > min(bw, bh) * _TRAZO_ASPECTO_MAX
                or bw * bh > _TRAZO_MAX_AREA_FRAC * ancho * alto
                or bx <= 2 or by <= 2 or bx + bw >= ancho - 2 or by + bh >= alto - 2):
            continue
        if _palabras_en((bx, by, bx + bw, by + bh), cajas_palabras) > _TRAZO_MAX_PALABRAS:
            continue        # grupo que abarca texto leído: no es una firma suelta
        zona = gris[by:by + bh, bx:bx + bw]
        papel = zona[tinta_cruda[by:by + bh, bx:bx + bw] == 0]
        if papel.size and (float(np.median(papel)) - float(np.median(zona[binaria[by:by + bh, bx:bx + bw] > 0]))
                           < _TRAZO_CONTRASTE_MIN):
            continue        # borde de una sombra o del papel en una foto: degradado, no trazo de tinta
        cajas.append(type("_Trazo", (), {"caja": (float(bx), float(by),
                                                  float(bx + bw), float(by + bh)),
                                         "clase": "firma"})())
    return cajas


def _sin_texto_escrito(imagen, trazos, lineas, embebidas):
    """Copia de ``imagen`` con las palabras que se ESCRIBEN como texto borradas dentro de los trazos.

    Un grupo de tinta suelta (casillas, una rúbrica) roza renglones que van como texto: pegar su recorte
    tal cual repetía esas letras encima del texto escrito («AUTORIZADA» con «ZADA» dos veces).
    """
    copia = imagen.copy()
    alto, ancho = imagen.shape[:2]
    for linea in lineas:
        if _centro_en_figura(linea.caja, embebidas):
            continue                        # no se escribe: la muestra el recorte
        if linea.confianza < _CONF_RUIDO_MIN and len(linea.texto.strip()) <= 3:
            continue                        # ruido que no se escribe (puede ser parte de la rúbrica)
        for px0, py0, px1, py1 in _cajas_palabras_render([linea]):
            for t in trazos:
                x0, y0, x1, y1 = t.caja
                m = max(_MARGEN_FIGURA_MIN_PX, int(max(x1 - x0, y1 - y0) * _MARGEN_FIGURA))
                bx0 = max(int(px0) - 2, int(x0) - m, 0); bx1 = min(int(px1) + 3, int(x1) + m, ancho)
                by0 = max(int(py0) - 2, int(y0) - m, 0); by1 = min(int(py1) + 3, int(y1) + m, alto)
                if bx1 > bx0 and by1 > by0:
                    copia[by0:by1, bx0:bx1] = 255
    return copia


def _regiones_a_embeber(figuras, lineas, imagen, segmentos) -> list:
    """De las regiones candidatas, las que van como IMAGEN (no líneas+texto).

    Un gráfico puro (pocas palabras: logo/foto) si tiene tinta propia; una
    región con mucho texto solo si tiene tinta residual (firma/sello a mano)
    sobre el umbral.
    """
    cajas_palabras = _cajas_palabras_render(lineas)
    embeber = []
    for fig in figuras:
        residual = _fraccion_tinta_residual(fig.caja, imagen, cajas_palabras, segmentos)
        if _palabras_en(fig.caja, cajas_palabras) <= _MAX_PALABRAS_GRAFICO:
            if residual >= _TINTA_MIN_GRAFICO:
                embeber.append(fig)
        elif residual > _RESIDUAL_TINTA_MIN:
            embeber.append(fig)
    return embeber


def _anotaciones_enlaces(pdf, lineas: list[Linea], esc: float, alto_pt: float) -> list:
    """Anotaciones ``Link`` (URI) de las URL y correos del texto visible: el rectangulo es el tramo de la caja de la
    palabra que ocupan sus caracteres."""
    from legereocr.salidas.tipografia import partir_enlaces

    anots = []
    for ln in lineas:
        palabras = [p for p in (ln.palabras or []) if p.texto]
        if not palabras or " ".join(p.texto for p in palabras) != ln.texto:
            palabras = [type("_P", (), {"texto": ln.texto, "caja": ln.caja})()]
        for p in palabras:
            trozos = partir_enlaces(p.texto)
            if all(d is None for _, d in trozos):
                continue
            n = max(1, len(p.texto))
            x0, y0, x1, y1 = p.caja
            pos = 0
            for trozo, destino in trozos:
                a, b = pos, pos + len(trozo)
                pos = b
                if destino is None:
                    continue
                rx0, rx1 = x0 + (x1 - x0) * a / n, x0 + (x1 - x0) * b / n
                anots.append(pdf.make_indirect(pikepdf.Dictionary(
                    Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Link,
                    Rect=[rx0 * esc, alto_pt - y1 * esc, rx1 * esc, alto_pt - y0 * esc],
                    Border=[0, 0, 0], F=4,
                    A=pikepdf.Dictionary(S=pikepdf.Name.URI, URI=pikepdf.String(destino)))))
    return anots


def pdf_transcrito(doc: Documento, salida: str | Path,
                   imagenes: dict[int, "object"] | None = None, *,
                   indice: bool | None = None, idioma: str | None = None,
                   dominio: str | None = None, cifrado=None) -> None:
    """Escribe el PDF transcrito (texto real visible) en ``salida``.

    ``cifrado``: ``pikepdf.Encryption`` de la salida (la fachada pasa el equivalente al del origen
    cifrado, ``pdf_buscable.cifrado_del_origen``); None la escribe sin cifrar.

    ``imagenes`` (opcional): ``{indice_de_pagina: ndarray BGR corregido}``. Si
    se pasa y la página trae ``pagina.figuras``, cada figura se recorta de su
    imagen y se reinserta como JPEG, y el texto OCR contenido en ella se omite.
    Sin ``imagenes`` (o sin figuras) el resultado es texto puro — el contrato
    histórico ``pdf_transcrito(doc, salida)`` no cambia.

    ``indice`` (por defecto activo; ``LEGERE_PDF_INDICE=0`` lo apaga): marcadores jerárquicos con los
    títulos del documento y metadatos básicos (``salidas.indice_pdf``); ``idioma`` y ``dominio`` los afinan.
    """
    comprobar_no_es_origen(getattr(doc, "ruta", None), [salida])
    comprobar_imagenes_de_anonimizado(doc, imagenes)
    from legereocr.salidas.word import _cajas_finitas      # una caja NaN/inf no aborta la salida (como pdf_vectorial)
    doc = _cajas_finitas(doc)
    por_indice = imagenes or {}
    pdf = pikepdf.Pdf.new()
    fuente_glyphless = None        # F4: una por documento, solo si una página la necesita
    for pagina in doc.paginas:
        if pagina.ancho <= 0 or pagina.alto <= 0:
            # página con error (ancho=alto=0): hoja en blanco para no tumbar el documento
            diag = pagina.diagnostico or {}
            pagina_en_blanco(pdf, float(diag.get("ancho_pt") or 0.0) or CARTA_PT[0],
                             float(diag.get("alto_pt") or 0.0) or CARTA_PT[1])
            continue
        esc = _factor_pt(pagina)
        ancho_pt = pagina.ancho * esc
        alto_pt = pagina.alto * esc
        # hoja EN BLANCO (poco texto Y baja confianza = manchas de escáner): vacía
        lineas_txt = [ln for ln in pagina.lineas if ln.texto.strip()]
        if (lineas_txt
                and sum(len(ln.texto.strip()) for ln in lineas_txt) < _MIN_TEXTO_PAGINA
                and median(ln.confianza for ln in lineas_txt) < _CONF_PAGINA_BLANCA):
            pagina_en_blanco(pdf, ancho_pt, alto_pt)
            continue
        lineas_pag = renglones_de(pagina.lineas)     # una línea des-guionada por fusión ocupa DOS renglones
        cajas_orig_sueltos: dict[int, tuple] = {}
        lineas_pag, sueltos = _alinear_trozos_sueltos(lineas_pag, cajas_orig_sueltos)
        imagen = por_indice.get(pagina.indice)
        papel_foto = None
        if imagen is not None:
            papel_foto = _papel_de_foto(imagen, [ln.caja for ln in pagina.lineas if ln.texto.strip()],
                                        (getattr(pagina, "diagnostico", None) or {}).get("foto_papel"))
            imagen = _blanquear_fuera_del_papel(imagen, papel_foto)
        figuras = list(getattr(pagina, "figuras", None) or [])
        # líneas reales de los recuadros/tablas (para dibujarlas como vectores)
        segmentos = _detectar_reglas(imagen) if imagen is not None else []
        # TABLAS reconstruidas como estructura (celdas) → se dibujan LIMPIAS
        # (rectángulo por celda + texto dentro), no con líneas crudas + texto suelto
        tablas_vis = []
        if imagen is not None:
            from legereocr.salidas.estructura_tabla import construir_tablas
            pals = [p for ln in lineas_pag for p in (ln.palabras or [])
                    if p.texto.strip()]
            try:
                tablas_vis = construir_tablas(imagen, pals)
            except Exception:
                tablas_vis = []
        # HÍBRIDO: tabla SIMPLE → reconstruida vectorial (texto editable); tabla
        # COMPLEJA/cabecera → imagen recortada (idéntica) + capa de texto OCR
        # INVISIBLE (seleccionable). El texto corrido siempre transcrito.
        tablas_simples = [t for t in tablas_vis if not _tabla_compleja(t, pagina.alto)]
        tablas_compl = [t for t in tablas_vis if _tabla_compleja(t, pagina.alto)]
        regiones_simple = [t.caja for t in tablas_simples]
        # las cajas de celda quedan METIDAS del borde real: se expande la región
        # de la tabla-imagen para que el recorte cubra los bordes y NADA de su
        # texto/líneas se dibuje visible ENCIMA de la imagen
        _M = 22
        franja_cab = 0.18 * pagina.alto
        regiones_compl = [(t.caja[0] - _M, t.caja[1] - _M, t.caja[2] + _M,
                           t.caja[3] + _M)
                          for t in tablas_compl if t.caja[1] >= franja_cab]
        # CABECERA: una sola banda de ANCHO COMPLETO desde el tope hasta el final
        # de la(s) tabla(s) de cabecera — captura el LOGO (a la izquierda) y los
        # recuadros (código/versión), que la caja de la tabla deja fuera
        cab = [t for t in tablas_compl if t.caja[1] < franja_cab]
        if cab:
            regiones_compl.append((0.0, 0.0, float(pagina.ancho),
                                   max(t.caja[3] for t in cab) + _M))
        fronteras_simple = [_fronteras_dedup(t) for t in tablas_simples]
        # de las regiones candidatas, cuáles van como imagen (logo/foto/firma)
        embebibles = (_regiones_a_embeber(figuras, lineas_pag, imagen, segmentos)
                      if (imagen is not None and figuras) else [])
        trazos = []
        if imagen is not None:
            # firmas a mano que el layout no marcó: tinta sin texto ni reglas
            trazos = _detectar_trazos_a_mano(
                imagen, _cajas_palabras_render(lineas_pag), segmentos,
                [f.caja for f in embebibles] + regiones_simple + regiones_compl)
            embebibles = embebibles + trazos
        if embebibles and imagen is not None and papel_foto is not None:
            embebibles = [f for f in embebibles if not _losa_oscura(imagen, f.caja)]

        hoja = pagina_en_blanco(pdf, ancho_pt, alto_pt)
        xobjetos = pikepdf.Dictionary()
        contenido = [b"0 0 0 rg\n"]
        if embebibles:
            contenido.append(_incrustar_figuras(
                pdf, embebibles,
                _sin_texto_escrito(imagen, trazos, lineas_pag, embebibles) if trazos else imagen,
                esc, alto_pt, xobjetos))
        # tablas complejas/cabecera como imagen (fidelidad total)
        if tablas_compl and imagen is not None:
            contenido.append(_incrustar_cajas(pdf, regiones_compl, imagen, esc,
                                              alto_pt, xobjetos, "Tab"))
        # tablas simples = rejilla limpia + un texto por celda (editable)
        for (fx, fy), tabla in zip(fronteras_simple, tablas_simples):
            contenido.append(_ops_tabla_rejilla(fx, fy, esc, alto_pt))
            contenido.append(_ops_tabla_texto(tabla, esc, alto_pt))
        # reglas vectoriales fuera de figuras, de tablas simples (su rejilla
        # limpia) y de tablas-imagen (la imagen ya trae sus líneas)
        reglas = [s for s in segmentos
                  if not _centro_en_figura((s[0], s[1], s[2], s[3]), embebibles)
                  and not _en_regiones((s[0], s[1], s[2], s[3]), regiones_compl)]
        reglas = _quitar_reglas_de_tablas(reglas, tablas_simples)
        # LIMPIEZA: quitar dobleces/rayones/marcas que cruzan el texto
        reglas = _quitar_lineas_sobre_texto(reglas, _cajas_palabras_render(lineas_pag))
        reglas = _filtrar_reglas_ruido(reglas, _cajas_palabras_render(lineas_pag), pagina.ancho, pagina.alto)
        reglas = _quitar_bordes_de_papel(reglas, _cajas_palabras_render(lineas_pag), pagina.ancho, pagina.alto)
        contenido.append(_ops_reglas(reglas, esc, alto_pt))
        if not tablas_vis:
            contenido.append(_ops_bordes_tablas(pagina, esc, alto_pt, imagen, reglas))
        # una página traducida se mide con lo ORIGINAL (la tipografía real del papel): familia, negritas, tamaños y topes
        orig_de = {id(ln): linea_original(ln) for ln in lineas_pag}
        con_traduccion = any(orig_de[id(ln)] is not ln for ln in lineas_pag)
        lineas_med = [orig_de[id(ln)] for ln in lineas_pag] if con_traduccion else lineas_pag
        pagina_med = pagina_original(pagina) if con_traduccion else pagina
        topes = _topes_de_fuente(lineas_med, esc)
        estilos, familia = _estilos_de_pagina(pagina_med, imagen, esc)
        negritas = _negritas_de_pagina(lineas_med, pagina_med, esc, estilos)
        alturas_med = [ln.caja[3] - ln.caja[1] for ln in lineas_med if ln.texto.strip()]
        em_aprox = 0.75 * median(alturas_med) if alturas_med else 0.0
        if em_aprox > 0 and _uniforme_activo():
            negritas = negritas | negritas_de_grupo(lineas_med, estilos, _clave_caja, em_aprox)
        tams = _tamanos_de_linea(lineas_med, pagina_med, esc, negritas, familia, estilos)
        em_px = (median(tams.values()) / esc) if tams else 0.0
        anclas_pag: dict = {}
        holgura_pag: dict = {}
        tz_ref = None
        if em_px > 0 and _uniforme_activo():
            anclas_pag = anclas(lineas_med, em_px, pagina_med.ancho)
            if con_traduccion:
                holgura_pag = holguras(lineas_med, pagina_med.ancho, em_px)
            else:
                tz_ref = _tz_ref_pagina(lineas_med, tams, esc, negritas, familia, estilos)
        if con_traduccion:
            def _a_traducida(d):
                return {id(ln): d[id(orig_de[id(ln)])] for ln in lineas_pag if id(orig_de[id(ln)]) in d}
            topes, tams = _a_traducida(topes), _a_traducida(tams)
            anclas_pag, holgura_pag = _a_traducida(anclas_pag), _a_traducida(holgura_pag)
            negritas = {id(ln) for ln in lineas_pag if id(orig_de[id(ln)]) in negritas}
        reglas_h = _reglas_horizontales(reglas)      # bandas de fila (fuera de tablas)
        # página mal leída (manuscrito): sus líneas dudosas van como recorte, no como texto
        es_manuscrita = (imagen is not None and bool(lineas_txt)
                         and median(ln.confianza for ln in lineas_txt) < _CONF_PAGINA_MANUSCRITA)
        cajas_dudosas: list[tuple] = []
        dudosas_foto = (getattr(pagina, "diagnostico", None) or {}).get("foto_lineas_dudosas") or []
        visibles_enlace: list[Linea] = []
        es_foto = imagen is not None and _es_pagina_de_foto(pagina)
        umbral_foto = _umbral_foto_imagen() if es_foto else 0.0
        umbral_rel = _umbral_relectura() if es_foto else 0.0
        cajas_conf: list[tuple] = []
        ids_foto: set = set()
        if umbral_foto or umbral_rel:
            if umbral_foto:
                ids_foto = {id(ln) for ln in lineas_pag if _va_como_imagen_foto(ln, umbral_foto)}
                sem, tope = _vecinas_foto()
                if tope:
                    ids_foto = _ids_con_vecinas(lineas_pag, ids_foto, sem, tope)
            inest = {}
            if umbral_rel:
                inest = _inestabilidad_de_lineas(lineas_pag, (getattr(pagina, "diagnostico", None) or {}).get("foto_relectura"))
                ids_foto |= {k for k, p in inest.items() if p < umbral_rel}
            if _entorno.booleano("LEGERE_FOTO_ISLITAS", True):
                ids_foto = _resolver_islitas(lineas_pag, ids_foto, inest, umbral_rel)
        for linea in lineas_pag:
            if (linea.confianza < _CONF_RUIDO_MIN
                    and len(linea.texto.strip()) <= 3):
                continue                    # ruido: token corto de muy baja confianza
            if papel_foto is not None and _linea_fuera_del_papel(linea.caja, papel_foto):
                continue                    # texto leido sobre la mesa de una foto: no es del documento
            if embebibles and _centro_en_figura(linea.caja, embebibles):
                continue                    # el texto-ruido vive en la figura
            if _es_lectura_de_firma(linea, embebibles):
                continue                    # el OCR leyó un garabato: la firma ya va como imagen, su «texto» no se teclea
            if _es_vertical(cajas_orig_sueltos.get(id(linea), linea.caja), linea.texto):
                if (_vertical_legible(linea) and not _en_regiones(linea.caja, regiones_simple)
                        and not _en_regiones(linea.caja, regiones_compl)):
                    contenido.append(_ops_texto_vertical(linea, esc, alto_pt))
                continue                    # rótulo vertical/rotado de baja confianza: omitir (no basura)
            if _en_regiones(linea.caja, regiones_simple):
                continue                    # va DENTRO de la tabla simple (por celda)
            if _en_regiones(linea.caja, regiones_compl):
                # tabla-imagen: el texto va como capa OCR INVISIBLE (seleccionable)
                contenido.append(_ops_texto(linea, pagina, esc, alto_pt,
                                            invisible=True, tam_base=tams.get(id(linea)),
                                            extra_fuentes=True, negrita=id(linea) in negritas,
                                            estilos=estilos, familia=familia))
                continue
            if (es_manuscrita and linea.confianza < _CONF_LINEA_DUDOSA) or _guarda_foto(linea, dudosas_foto):
                cajas_dudosas.append(linea.caja)
                contenido.append(_ops_texto(linea, pagina, esc, alto_pt, invisible=True,
                                            tam_base=tams.get(id(linea)), extra_fuentes=True))
                continue
            if id(linea) in ids_foto:
                cajas_conf.append(linea.caja)       # letra a mano / logo / sello: se queda como imagen, no se inventa
                contenido.append(_ops_texto(linea, pagina, esc, alto_pt, invisible=True,
                                            tam_base=tams.get(id(linea)), extra_fuentes=True))
                continue
            visibles_enlace.append(linea)
            contenido.append(_ops_texto(linea, pagina, esc, alto_pt,
                                        topes.get(id(linea), float("inf")),
                                        _banda_de_linea(linea.caja, reglas_h),
                                        tam_base=tams.get(sueltos.get(id(linea), id(linea))), extra_fuentes=True,
                                        negrita=id(linea) in negritas, estilos=estilos, familia=familia,
                                        ancho_libre=id(linea) in sueltos, tz_ref=tz_ref,
                                        modo=anclas_pag.get(id(linea), ("izq",))[0],
                                        dx_pt=_dx_pt(anclas_pag.get(id(linea)), esc),
                                        destino_pt=_destino_pt(anclas_pag.get(id(linea)), esc),
                                        holgura=_holgura_pt(holgura_pag.get(id(linea)), esc)))

        if cajas_conf:
            if _entorno.booleano("LEGERE_FOTO_IMAGEN_BLOQUES", True):
                cajas_conf = _unir_cajas_contiguas(cajas_conf, visibles_enlace)
            cajas_dudosas.extend(cajas_conf)
        if cajas_dudosas:
            contenido.append(_incrustar_cajas(pdf, cajas_dudosas, imagen, esc, alto_pt, xobjetos,
                                              "Dud", margen_frac=0.0, multiplicar=True,
                                              calidad=_JPEG_CALIDAD_DUDOSA,
                                              blanquear=es_foto and (umbral_foto > 0 or umbral_rel > 0)
                                              and _entorno.booleano("LEGERE_FOTO_IMAGEN_BLANCO", True)))
        cuerpo = b"".join(contenido)
        fuentes = pikepdf.Dictionary(F1=_fuente_base14("Helvetica"),
                                     F2=_fuente_base14("Helvetica-Bold"))
        for nombre, base in _BASE14_RECURSO.items():       # Oblique, Times, Courier: solo los que la página usa
            if nombre not in (b"/F1", b"/F2") and nombre + b" " in cuerpo:
                fuentes[nombre.decode()] = _fuente_base14(base)
        if b"/F3 " in cuerpo:                       # griego/matemáticas: Symbol base-14
            fuentes.F3 = pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                                            BaseFont=pikepdf.Name("/Symbol"))
        if b"/F4 " in cuerpo:                       # sin glifo en ninguna: texto invisible copiable
            if fuente_glyphless is None:
                from legereocr.salidas.pdf_buscable import _crear_fuente
                fuente_glyphless = _crear_fuente(pdf)
            fuentes.F4 = fuente_glyphless
        recursos = pikepdf.Dictionary(Font=fuentes)
        if b"/GSMul gs" in cuerpo:
            recursos.ExtGState = pikepdf.Dictionary(GSMul=pikepdf.Dictionary(
                Type=pikepdf.Name.ExtGState, BM=pikepdf.Name.Multiply))
        if len(xobjetos.keys()):
            recursos.XObject = xobjetos
        hoja.Contents = pdf.make_stream(cuerpo)
        hoja.Resources = recursos
        enlaces = _anotaciones_enlaces(pdf, visibles_enlace, esc, alto_pt)
        if enlaces:
            hoja.Annots = pikepdf.Array(enlaces)
    if indice_activo(indice):
        from legereocr import __version__
        aplicar_indice(pdf, doc.paginas, dominio=dominio, idioma=idioma,
                       productor=f"LegereOCR {__version__}", diagnostico=doc.diagnostico)
    pdf.save(str(salida), encryption=cifrado or False)

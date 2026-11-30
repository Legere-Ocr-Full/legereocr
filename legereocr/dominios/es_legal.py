"""Dominio es-legal: contratación estatal colombiana.

Primer paquete de dominio enchufable. Tres piezas, todas PURAS (sin estado,
sin modelos, sin I/O) para que la capa relacional y la decodificación
con hotwords (F4) las consuman desde fuera del pipeline:

1. VALIDADORES de campos típicos de un contrato estatal colombiano:
   ``nit_valido`` (dígito de verificación DIAN), ``fecha_es`` (numérica y
   "30 de diciembre de 2020"), ``monto_cop`` (cifras con formato colombiano),
   ``monto_en_letras`` (cardinales en español hasta miles de millones) y
   ``cdp_rp`` (consecutivos de disponibilidad/registro presupuestal).
2. CORRECTOR contextual ``corregir_campo``: confusiones OCR reversibles
   (O→0, l/I→1, S→5, B→8) aplicadas SOLO a tokens que quedan numéricos y SOLO
   dentro de un tipo de campo conocido; la corrección entra únicamente si el
   resultado VALIDA. Texto libre jamás se toca (tipo desconocido = ValueError).
3. HOTWORDS: ``hotwords_es_legal()`` (términos base de contratación) y
   ``extraer_hotwords(texto_previo)`` (entidades de páginas ya leídas —
   nombres propios repetidos y números largos de contrato/CDP — para
   retroalimentar las páginas siguientes del mismo documento).
4. RUTAS DEL LM: ``rutas_lm(modelos_dir)`` apunta al KenLM es-legal entrenado
   en el entrenamiento (``lm/es_legal_4gram.bin`` + unigramas) si está instalado bajo esa
   carpeta — la vía por la que ``Legere(dominio="es-legal")`` activa el LM
   (el núcleo jamás lo adopta solo). Solo rutas: no carga nada.

Convención de validadores: reciben el TEXTO DEL CAMPO (pueden traer etiqueta
compacta tipo "NIT" o "CDP No."), jamás lanzan ante entrada basura — devuelven
False/None. Los que parsean devuelven el valor canónico (los montos, ``int``
si no hay decimales y ``float`` si los hay) para la validación cruzada
letras ↔ números de la capa relacional.
"""

from __future__ import annotations

import datetime as _dt
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

from legereocr.dominios import Correccion

NOMBRE = "es-legal"
IDIOMA = "es"          # lengua de los documentos del dominio (metadatos del PDF)
# Rótulos bajo o junto a los que va una firma en un documento legal (ranura opcional ``ROTULOS_FIRMA``)
ROTULOS_FIRMA = ("representante legal", "contratista", "contratante", "supervisor", "interventor",
                 "ordenador del gasto", "secretario", "notario", "testigo", "el suscrito")

# =========================================================================
# NIT — dígito de verificación DIAN
# =========================================================================

# Pesos oficiales DIAN (Orden 4 de 1989), aplicados de DERECHA a IZQUIERDA
# sobre el cuerpo del NIT: dv = residuo de (Σ dígito·peso) mod 11, y si el
# residuo es ≥ 2, dv = 11 − residuo. Los ejemplos de las pruebas son
# sintéticos con el dígito calculado con esta regla (901234567-7).
PESOS_DIAN = (3, 7, 13, 17, 19, 23, 29, 37, 41, 43, 47, 53, 59, 67, 71)

# Cuerpo del NIT: cédulas antiguas usadas como NIT bajan a 5 dígitos; los
# pesos DIAN cubren hasta 15.
_NIT_DIGITOS_MIN = 5
_NIT_DIGITOS_MAX = 15

# Etiqueta compacta opcional + cuerpo (puntos de miles BIEN formados o tirada
# de dígitos) + separador opcional + UN dígito de verificación obligatorio.
_RX_NIT = re.compile(
    r"""^\s*
        (?:n\.?\s*i\.?\s*t\.?\s*[.:°º]?\s*)?            # etiqueta "NIT"/"N.I.T.:"
        (?P<cuerpo>\d{1,3}(?:[.\s]\d{3})+|\d+)          # 901.234.567 ó 901234567
        \s*[-–—.]?\s*
        (?P<dv>\d)
        \s*$""",
    re.IGNORECASE | re.VERBOSE)


def digito_verificacion(cuerpo: str) -> int:
    """Dígito de verificación DIAN del cuerpo del NIT (solo dígitos, sin DV).

    Lanza ``ValueError`` si ``cuerpo`` no es una tirada de 1..15 dígitos ASCII
    (este es el único helper que lanza: es de cálculo, no de validación).
    """
    cuerpo = str(cuerpo).strip()
    if not (cuerpo.isascii() and cuerpo.isdigit()) or not 1 <= len(cuerpo) <= len(PESOS_DIAN):
        raise ValueError(f"cuerpo de NIT inválido: {cuerpo!r} (1..15 dígitos)")
    suma = sum(int(d) * p for d, p in zip(reversed(cuerpo), PESOS_DIAN))
    residuo = suma % 11
    return residuo if residuo < 2 else 11 - residuo


def nit_valido(texto: str) -> bool:
    """True si ``texto`` es un NIT con dígito de verificación DIAN correcto.

    Acepta puntos de miles bien formados, etiqueta "NIT" opcional y el DV
    pegado o separado por guion/punto/espacio ("901.234.567-7", "NIT
    9012345677"). El DV es OBLIGATORIO: un NIT sin él no se puede verificar
    y aquí cuenta como inválido. Cuerpo de 5 a 15 dígitos.
    """
    if not isinstance(texto, str):
        return False
    m = _RX_NIT.match(texto)
    if m is None:
        return False
    cuerpo = re.sub(r"[.\s]", "", m.group("cuerpo"))
    if not cuerpo.isascii():         # dígitos arábigos u otros Unicode: ``\d`` los acepta, el cálculo DIAN no (antes lanzaba)
        return False
    if not _NIT_DIGITOS_MIN <= len(cuerpo) <= _NIT_DIGITOS_MAX:
        return False
    return digito_verificacion(cuerpo) == int(m.group("dv"))


# =========================================================================
# Fechas en español
# =========================================================================

MESES_ES = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
    "julio": 7, "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10,
    "noviembre": 11, "diciembre": 12,
}

# Años plausibles en documentos contractuales; fuera de esto es casi seguro
# un error de OCR y el validador debe rechazarlo para que el corrector actúe.
_ANIO_MIN, _ANIO_MAX = 1900, 2099

# dd/mm/aaaa o dd-mm-aaaa con el MISMO separador en ambas posiciones.
_RX_FECHA_NUM = re.compile(
    r"^\s*(\d{1,2})\s*([/-])\s*(\d{1,2})\s*\2\s*(\d{4})\s*$")
# "30 de diciembre de 2020" (ya normalizado: sin acentos, minúsculas).
# Tolera "1º/1°/1ro/1er", "del 2020" y el segundo "de" ausente.
_RX_FECHA_LETRAS = re.compile(
    r"^\s*(\d{1,2})\s*(?:º|°|ro|er|o)?\s+de\s+([a-zñ]+)(?:\s+del?)?\s+(\d{4})\s*$")


def _sin_acentos(texto: str) -> str:
    # NFD (no NFKD: "º" debe seguir siendo "º", no volverse "o") + quitar marcas.
    return "".join(c for c in unicodedata.normalize("NFD", texto)
                   if unicodedata.category(c) != "Mn")


def fecha_es(texto: str) -> _dt.date | None:
    """Parsea una fecha en español; ``datetime.date`` o ``None`` si no valida.

    Formatos: "30/12/2020", "30-12-2020" (mismo separador en ambas posiciones,
    año SIEMPRE de 4 cifras) y "30 de diciembre de 2020" (mayúsculas/acentos
    indiferentes; tolera "1º", "del 2020" y "setiembre"). Valida el calendario
    real (29/02 solo en bisiestos) y el rango 1900-2099.
    """
    if not isinstance(texto, str) or not texto.strip():
        return None
    m = _RX_FECHA_NUM.match(texto)
    if m:
        dia, _, mes, anio = m.groups()
        return _fecha_valida(int(anio), int(mes), int(dia))
    normal = _sin_acentos(texto).lower()
    m = _RX_FECHA_LETRAS.match(normal)
    if m:
        dia, mes_nombre, anio = m.groups()
        mes = MESES_ES.get(mes_nombre)
        if mes is None:
            return None
        return _fecha_valida(int(anio), mes, int(dia))
    return None


def _fecha_valida(anio: int, mes: int, dia: int) -> _dt.date | None:
    if not _ANIO_MIN <= anio <= _ANIO_MAX:
        return None
    try:
        return _dt.date(anio, mes, dia)
    except ValueError:
        return None


# =========================================================================
# Montos en cifras (formato colombiano)
# =========================================================================

# Palabras que pueden rodear la cifra en el campo de valor sin invalidarla
# (ya normalizadas: minúsculas y sin acentos).
_PALABRAS_MONEDA = {
    "cop", "col", "de", "pesos", "peso", "m/cte", "mcte", "m/l", "ml", "mda",
    "cte", "moneda", "corriente", "legal", "colombiana", "colombianos",
    "colombiano", "m", "l", "mte", "exactos",
}


def monto_cop(texto: str) -> int | float | None:
    """Valor numérico de un monto en pesos colombianos, o ``None`` si no valida.

    Maneja "$", puntos de miles ("$45.000.000" → 45000000), decimales con coma
    ("1.234,56" → 1234.56), apóstrofo de millones ("$1'500.000"), la notación
    contractual ",oo"/".oo" (= ",00") y palabras de moneda alrededor ("COP",
    "PESOS M/CTE"). También tolera el estilo anglo tecleado ("45,000,000" y
    "1,234,567.89"): con punto y coma a la vez decide el separador MÁS A LA
    DERECHA como decimal; una coma única seguida de exactamente 3 dígitos se
    lee como miles (COP no usa 3 decimales). Devuelve ``int`` sin parte
    decimal y ``float`` con ella. Grupos de miles mal formados → ``None``.
    """
    if not isinstance(texto, str):
        return None
    t = texto.strip()
    while t.startswith("(") and t.endswith(")"):
        t = t[1:-1].strip()
    # ",oo" / ".oo" al final de la cifra = centavos en cero ("$2.500.000,oo").
    t = re.sub(r"[.,]\s*oo\b", ",00", t, flags=re.IGNORECASE)
    t = t.replace("$", " ")
    tokens = t.split()
    nucleo = None
    for token in tokens:
        limpio = token.lstrip("();:").rstrip("().,;:")      # «.5» no es 5: el punto inicial no es puntuación
        if any(c.isdigit() for c in limpio):
            if nucleo is not None:          # dos tiradas de dígitos: ambiguo
                return None
            nucleo = limpio
        elif _sin_acentos(limpio).lower() not in _PALABRAS_MONEDA:
            return None                     # palabra ajena al campo de valor
    if nucleo is None:
        return None
    return _parsear_cifra(nucleo)


def _parsear_cifra(nucleo: str) -> int | float | None:
    """'45.000.000,50' → 45000000.5 — separadores colombianos y anglos. Una cifra de miles de dígitos (entrada
    hostil: ``int`` la rechaza con ``ValueError``) no es un monto: ``None``."""
    try:
        return _parsear_cifra_sin_tope(nucleo)
    except ValueError:
        return None


def _parsear_cifra_sin_tope(nucleo: str) -> int | float | None:
    # El apóstrofo de millones es un separador de miles más ("1'500.000"):
    # se homologa al punto para que la validación de grupos lo cubra.
    nucleo = nucleo.replace("'", ".").replace("’", ".")
    if not re.fullmatch(r"\d[\d.,]*", nucleo):
        return None
    con_punto, con_coma = "." in nucleo, "," in nucleo
    if con_punto and con_coma:
        decimal, miles = (",", ".") if nucleo.rfind(",") > nucleo.rfind(".") else (".", ",")
        if nucleo.count(decimal) != 1:
            return None
        entero, dec = nucleo.split(decimal)
        if not _entero_con_miles(entero, miles) or not (dec.isdigit() and 1 <= len(dec) <= 2):
            return None
        return int(entero.replace(miles, "")) + int(dec) / 10 ** len(dec)
    if con_coma:
        partes = nucleo.split(",")
        if len(partes) == 2 and partes[0].isdigit() and partes[1].isdigit() \
                and 1 <= len(partes[1]) <= 2:
            return int(partes[0]) + int(partes[1]) / 10 ** len(partes[1])
        if _entero_con_miles(nucleo, ","):  # "45,000" / "45,000,000" (anglo)
            return int(nucleo.replace(",", ""))
        return None
    if con_punto:
        partes = nucleo.split(".")
        if len(partes[-1]) == 3:            # punto de miles colombiano
            if _entero_con_miles(nucleo, "."):
                return int(nucleo.replace(".", ""))
            return None
        if 1 <= len(partes[-1]) <= 2 and partes[-1].isdigit():
            entero = ".".join(partes[:-1])
            if _entero_con_miles(entero, "."):
                return int(entero.replace(".", "")) + int(partes[-1]) / 10 ** len(partes[-1])
        return None
    return int(nucleo)


def _entero_con_miles(texto: str, sep: str) -> bool:
    """Parte entera bien formada: un solo grupo, o grupos de miles exactos."""
    grupos = texto.split(sep)
    if len(grupos) == 1:
        return texto.isdigit()
    if not 1 <= len(grupos[0]) <= 3 or grupos[0].startswith("0"):
        return False                        # «0,500»/«0.500» no es 500: un grupo de miles no empieza en cero
    return all(g.isdigit() for g in grupos) and all(len(g) == 3 for g in grupos[1:])


# =========================================================================
# Montos en letras (cardinales en español, hasta miles de millones)
# =========================================================================

_CARDINALES = {
    "cero": 0, "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4,
    "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10,
    "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15,
    "dieciseis": 16, "diecisiete": 17, "dieciocho": 18, "diecinueve": 19,
    "veinte": 20, "veintiun": 21, "veintiuno": 21, "veintiuna": 21,
    "veintidos": 22, "veintitres": 23, "veinticuatro": 24, "veinticinco": 25,
    "veintiseis": 26, "veintisiete": 27, "veintiocho": 28, "veintinueve": 29,
    "treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60,
    "setenta": 70, "ochenta": 80, "noventa": 90,
    "cien": 100, "ciento": 100,
    "doscientos": 200, "doscientas": 200, "trescientos": 300, "trescientas": 300,
    "cuatrocientos": 400, "cuatrocientas": 400, "quinientos": 500, "quinientas": 500,
    "seiscientos": 600, "seiscientas": 600, "setecientos": 700, "setecientas": 700,
    "ochocientos": 800, "ochocientas": 800, "novecientos": 900, "novecientas": 900,
}

# Relleno que acompaña al monto en la cláusula de valor (ya sin acentos).
_RELLENO_LETRAS = _PALABRAS_MONEDA | {"la", "suma"}


def monto_en_letras(texto: str) -> int | float | None:
    """Valor numérico de un monto escrito en letras, o ``None`` si no parsea.

    "CUARENTA Y CINCO MILLONES DE PESOS M/CTE" → 45000000. Cubre cardinales
    en español hasta MILES DE MILLONES ("DOS MIL TRESCIENTOS MILLONES" →
    2.3e9; "BILLÓN" queda fuera y devuelve ``None``), mayúsculas/acentos
    indiferentes, femeninos ("QUINIENTAS"), "UN MIL" notarial, centavos
    ("... CON CINCUENTA CENTAVOS" suma 0.50) y descarta un paréntesis con la
    cifra ("(... $45.000.000)"). Una palabra ajena al monto → ``None``
    (validador estricto: no adivina). ``int``, o ``float`` solo con centavos.
    """
    if not isinstance(texto, str) or not texto.strip():
        return None
    t = _sin_acentos(texto).lower()
    t = re.sub(r"\([^)]*\)", " ", t)        # "(... $45.000.000)" fuera
    if any(c.isdigit() for c in t):
        return None                          # dígitos sueltos: esto no es letras
    t = re.sub(r"[$.,;:]", " ", t)
    centavos = None
    m = re.search(r"\bcon\b(?P<letras>.*?)\bcentavos?\b", t)
    if m:
        centavos = _parsear_cardinal([w for w in m.group("letras").split()
                                      if w not in _RELLENO_LETRAS and w != "y"])
        if centavos is None or not 0 <= centavos <= 99:
            return None
        t = t[:m.start()] + " " + t[m.end():]
    tokens = [w for w in t.split() if w not in _RELLENO_LETRAS]
    valor = _parsear_cardinal(tokens)
    if valor is None:
        return None
    return valor + centavos / 100 if centavos is not None else valor


def _parsear_cardinal(tokens: list[str]) -> int | None:
    """Lista de palabras (normalizadas) → entero; ``None`` si algo no cuadra.

    Acumulador clásico de tres niveles: ``grupo`` (< 1000), ``bloque``
    (grupo·1000 acumulado, < 1e6) y ``total`` (tras MILLÓN/MILLONES, una sola
    vez — "MIL MILLONES" llega por el bloque). Guardas: token desconocido,
    "MILLONES" sin cantidad, "MIL MIL" y componentes no decrecientes dentro
    del grupo ("CINCO CINCO", "VEINTE CIENTO") invalidan.
    """
    if not tokens:
        return None
    total = bloque = grupo = 0
    ultimo: int | None = None
    hubo_millon = False
    for tok in tokens:
        if tok == "y":
            continue
        if tok in ("millon", "millones"):
            base = bloque + grupo
            if base == 0 or hubo_millon:
                return None
            total += base * 1_000_000
            bloque = grupo = 0
            ultimo, hubo_millon = None, True
        elif tok == "mil":
            if bloque > 0:                   # "mil mil", "dos mil trescientos mil": un solo MIL por millón
                return None
            if grupo == 0:
                grupo = 1                    # "mil quinientos" = 1500
            bloque += grupo * 1000
            grupo, ultimo = 0, None
        elif tok in _CARDINALES:
            v = _CARDINALES[tok]
            if ultimo is not None and v >= ultimo:
                return None
            grupo += v
            ultimo = v
        else:
            return None
    return total + bloque + grupo


# =========================================================================
# CDP / RP — consecutivos presupuestales
# =========================================================================

# Etiqueta compacta opcional (CDP/RP/No.) + número con separadores internos.
_RX_CDP = re.compile(
    r"""^\s*
        (?:(?:c\.?\s*d\.?\s*p\.?|r\.?\s*p\.?)\s*)?      # CDP / R.P.
        (?:n(?:o|ro|º|°)?\.?\s*)?                        # "No." / "Nº"
        [:#]?\s*
        (?P<num>\d(?:[\d.\-/ ]*\d)?)
        \s*$""",
    re.IGNORECASE | re.VERBOSE)


def cdp_rp(texto: str) -> bool:
    """True si ``texto`` parece un número de CDP o de registro presupuestal.

    Patrones numéricos de 3 a 20 dígitos con separadores opcionales
    ("202600000926", "CDP No. 2345", "123-2026", "2026-000123"). Una fecha
    válida ("30/12/2020") NO cuenta como CDP/RP aunque sea numérica — es el
    error de campo más probable y el validador no debe bendecirlo.
    """
    if not isinstance(texto, str):
        return False
    if fecha_es(texto) is not None:
        return False
    m = _RX_CDP.match(texto)
    if m is None:
        return False
    digitos = re.sub(r"[.\-/ ]", "", m.group("num"))
    return digitos.isdigit() and 3 <= len(digitos) <= 20


# =========================================================================
# Corrector contextual de campos
# =========================================================================

# Confusiones OCR reversibles letra→dígito (las cuatro familias clásicas del
# impreso + la pleca). SOLO se aplican a tokens que quedan completamente
# numéricos (ver _sustituir_numerico): "PESOS" o "DICIEMBRE" jamás se tocan.
_CONFUSIONES = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1",
                              "S": "5", "s": "5", "B": "8"})
# Caracteres no-dígito admisibles dentro de un token numérico corregido.
_SEPARADORES_NUMERICOS = set("$.,;:-–—/()'’º°# ")


def _sustituir_numerico(texto: str) -> str:
    """Aplica las confusiones token a token, solo si el token QUEDA numérico."""
    piezas = []
    for trozo in re.split(r"(\s+)", texto):
        if not trozo or trozo.isspace():
            piezas.append(trozo)
            continue
        candidato = trozo.translate(_CONFUSIONES)
        if candidato != trozo and any(c.isdigit() for c in candidato) and \
                all(c.isdigit() or c in _SEPARADORES_NUMERICOS for c in candidato):
            piezas.append(candidato)
        else:
            piezas.append(trozo)
    return "".join(piezas)


def _validar_nit(t: str) -> tuple[bool, object]:
    return nit_valido(t), None


def _validar_fecha(t: str) -> tuple[bool, object]:
    fecha = fecha_es(t)
    return fecha is not None, fecha


def _validar_monto(t: str) -> tuple[bool, object]:
    # En cifras primero; si no, en letras (el campo "valor" trae cualquiera
    # de las dos formas). La sustitución numérica nunca toca las letras.
    valor = monto_cop(t)
    if valor is None:
        valor = monto_en_letras(t)
    return valor is not None, valor


def _validar_cdp(t: str) -> tuple[bool, object]:
    return cdp_rp(t), None


_CAMPOS = {
    "nit": _validar_nit,
    "fecha": _validar_fecha,
    "monto": _validar_monto,
    "cdp": _validar_cdp,
    "rp": _validar_cdp,
    "cdp_rp": _validar_cdp,
}


def tipo_de_etiqueta(etiqueta: str) -> str | None:
    """Tipo de campo ("nit", "fecha", "monto", "cdp", "rp") de una etiqueta, o ``None``.

    Reconoce la etiqueta por su palabra clave tras quitar acentos y signos; lo
    ambiguo (p. ej. "valor del objeto") devuelve ``None``: jamás se adivina.
    """
    t = _sin_acentos(str(etiqueta)).lower()
    palabras = set(re.findall(r"[a-z]+", t))
    if "nit" in palabras:
        return "nit"
    if "fecha" in palabras:
        return "fecha"
    if "cdp" in palabras or "disponibilidad" in palabras:
        return "cdp"
    if "rp" in palabras or ("registro" in palabras and "presupuestal" in palabras):
        return "rp"
    if palabras & {"monto", "valor", "honorarios", "anticipo"} and not palabras & {
            "objeto", "contrato", "letras"}:
        return "monto"
    return None


def corregir_campo(tipo: str, texto: str) -> Correccion:
    """Corrige confusiones OCR reversibles dentro de un campo de tipo conocido.

    ``tipo``: "nit", "fecha", "monto", "cdp", "rp" o "cdp_rp". La corrección
    (O→0, l/I→1, S→5, B→8, solo en tokens que quedan numéricos) entra
    ÚNICAMENTE si el texto corregido VALIDA — p. ej. el NIT con el dígito
    restituido pasa la verificación DIAN; si ni el original ni el corregido
    validan, devuelve el original INTACTO con ``valido=False``. Un tipo
    desconocido lanza ``ValueError``: el corrector jamás opera sobre texto
    libre (ahí esas sustituciones no son reversibles).
    """
    clave = str(tipo).strip().lower().replace("-", "_")
    if clave not in _CAMPOS:
        raise ValueError(
            f"tipo de campo desconocido: {tipo!r} (válidos: {sorted(_CAMPOS)}). "
            "El corrector no opera sobre texto libre.")
    validar = _CAMPOS[clave]
    texto = str(texto)
    valido, valor = validar(texto)
    if valido:
        return Correccion(texto=texto, valido=True, corregido=False, valor=valor)
    candidato = _sustituir_numerico(texto)
    if candidato != texto:
        valido, valor = validar(candidato)
        if valido:
            return Correccion(texto=candidato, valido=True, corregido=True, valor=valor)
    return Correccion(texto=texto, valido=False, corregido=False, valor=None)


# =========================================================================
# Hotwords del dominio
# =========================================================================

# Términos base de contratación estatal colombiana para el hotword boosting
# de la decodificación (el boosting funciona incluso sin KenLM).
# Todos existen en el charset del reconocedor (mayúsculas acentuadas
# incluidas, modelos/rec_latin_charset.txt).
_HOTWORDS_BASE = (
    "CONTRATO", "CONTRATISTA", "CONTRATANTE", "CONTRATACIÓN", "PRESTACIÓN",
    "SERVICIOS", "SERVICIO", "APOYO", "GESTIÓN", "MUNICIPIO", "ALCALDÍA",
    "ALCALDE", "GOBERNACIÓN", "DEPARTAMENTO", "SECRETARÍA", "ENTIDAD",
    "REPÚBLICA", "COLOMBIA", "SUPERVISOR", "SUPERVISIÓN", "INTERVENTOR",
    "INTERVENTORÍA", "PÓLIZA", "GARANTÍA", "CUMPLIMIENTO", "ASEGURADORA",
    "AMPARO", "VIGENCIA", "ANTICIPO", "ACTA", "INICIO", "RECIBO",
    "SATISFACCIÓN", "LIQUIDACIÓN", "TERMINACIÓN", "SUSPENSIÓN", "PRÓRROGA",
    "ADICIÓN", "OTROSÍ", "MODIFICACIÓN", "CLÁUSULA", "CLÁUSULAS", "MINUTA",
    "OBJETO", "ALCANCE", "OBLIGACIONES", "PLAZO", "EJECUCIÓN", "VALOR",
    "PESOS", "MILLONES", "PRESUPUESTO", "PRESUPUESTAL", "DISPONIBILIDAD",
    "CERTIFICADO", "REGISTRO", "RUBRO", "TESORERÍA", "PAGO", "DESEMBOLSO",
    "NIT", "RUT", "CÉDULA", "CIUDADANÍA", "REPRESENTANTE", "LEGAL",
    "PROPONENTE", "PROPUESTA", "OFERTA", "ADJUDICACIÓN", "LICITACIÓN",
    "SELECCIÓN", "ABREVIADA", "MÍNIMA", "CUANTÍA", "DIRECTA", "CONVOCATORIA",
    "SECOP", "ESTATUTO", "ESTATAL", "LEY", "DECRETO", "RESOLUCIÓN",
    "ARTÍCULO", "PARÁGRAFO", "NUMERAL", "EXPEDIENTE", "RADICADO",
    "PERFECCIONAMIENTO", "LEGALIZACIÓN", "APROBACIÓN", "SEGURIDAD", "SOCIAL",
    "SALUD", "PENSIÓN", "RIESGOS", "LABORALES", "PARAFISCALES", "ESTAMPILLA",
    "RETENCIÓN", "IMPUESTOS", "DIAN", "BANCARIA", "CUENTA", "INFORME",
    "COMPRAVENTA", "SUMINISTRO", "OBRA", "CONSULTORÍA", "ARRENDAMIENTO",
    "CONVENIO", "INTERADMINISTRATIVO",
)

# Conectores y artículos que parten una secuencia de nombre propio.
_PALABRAS_VACIAS = {
    "DE", "DEL", "LA", "EL", "LOS", "LAS", "Y", "EN", "A", "AL", "POR",
    "PARA", "CON", "SIN", "SE", "QUE", "NO", "SU", "SUS", "UN", "UNA", "O",
    "U", "E", "ES", "SON", "COMO", "ENTRE", "SOBRE", "DESDE", "HASTA",
    "SEGUN", "ANTE", "BAJO",
}
_BASE_NORMALIZADA = {_sin_acentos(p) for p in _HOTWORDS_BASE}

# Una palabra "de nombre": MAYÚSCULAS sostenidas o Capitalizada, ≥ 3 letras.
_RX_PALABRA = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+")
# Números largos de contrato/CDP (≥ 5 dígitos: deja fuera años y días).
_RX_NUMERO_LARGO = re.compile(r"\b\d{5,20}\b")

# Repeticiones mínimas para promover una entidad a hotword.
_MIN_REPETICIONES_SECUENCIA = 2
_MIN_REPETICIONES_SUELTA = 3
_MAX_HOTWORDS_EXTRAIDOS = 40


def hotwords_es_legal() -> list[str]:
    """Lista base de términos de contratación estatal (copia nueva por llamada)."""
    return list(_HOTWORDS_BASE)


def extraer_hotwords(texto_previo: str, maximo: int = _MAX_HOTWORDS_EXTRAIDOS) -> list[str]:
    """Entidades de un texto YA leído para retroalimentar las páginas siguientes.

    Extrae (a) secuencias de nombre propio (2-5 palabras capitalizadas o en
    mayúscula sostenida) repetidas ≥ 2 veces, (b) palabras de nombre sueltas
    repetidas ≥ 3 veces (municipios, apellidos) y (c) números largos de 5-20
    dígitos (contratos, CDP/RP) aunque aparezcan UNA vez — el número de
    contrato de la página 1 se repite en todas las siguientes. Los términos
    base del dominio y los conectores no cuentan como nombre. Devuelve a lo
    sumo ``maximo`` términos: secuencias y sueltas por frecuencia, luego
    números en orden de aparición.
    """
    if not isinstance(texto_previo, str) or not texto_previo.strip():
        return []
    secuencias: Counter[str] = Counter()
    sueltas: Counter[str] = Counter()
    for linea in texto_previo.splitlines():
        corrida: list[str] = []
        for palabra in _RX_PALABRA.findall(linea):
            if _es_palabra_de_nombre(palabra):
                corrida.append(palabra)
            else:
                _cerrar_corrida(corrida, secuencias, sueltas)
                corrida = []
        _cerrar_corrida(corrida, secuencias, sueltas)

    resultado: list[str] = []
    for grupo, minimo in ((secuencias, _MIN_REPETICIONES_SECUENCIA),
                          (sueltas, _MIN_REPETICIONES_SUELTA)):
        for termino, n in grupo.most_common():
            if n >= minimo and termino not in resultado:
                resultado.append(termino)
    numeros = []
    for numero in _RX_NUMERO_LARGO.findall(texto_previo):
        if numero not in numeros:
            numeros.append(numero)
    resultado.extend(numeros)
    return resultado[:max(0, maximo)]


def _es_palabra_de_nombre(palabra: str) -> bool:
    if len(palabra) < 3:
        return False
    clave = _sin_acentos(palabra).upper()
    if clave in _PALABRAS_VACIAS or clave in _BASE_NORMALIZADA:
        return False
    return palabra.isupper() or (palabra[0].isupper() and palabra[1:].islower())


def _cerrar_corrida(corrida: list[str], secuencias: Counter, sueltas: Counter) -> None:
    if 2 <= len(corrida) <= 5:
        secuencias[" ".join(corrida)] += 1
    elif len(corrida) == 1:
        sueltas[corrida[0]] += 1


# =========================================================================
# Rutas del LM del dominio (KenLM es-legal)
# =========================================================================

# Artefactos relativos a la carpeta de modelos: 4-gram de 51 MB (manifest con
# sha256 al lado) y su whitelist top-50k de unigramas (el .bin no los trae y
# pyctcdecode degrada sin ellos). modelos/ está
# gitignorado: en una instalación sin el extra es-legal no existen y
# rutas_lm devuelve (None, None) — el dominio entonces no aporta LM.
_LM_BIN = "lm/es_legal_4gram.bin"
_LM_UNIGRAMAS = "lm/es_legal_unigramas.txt"
# SHA-256 fijados en código (los del manifest del LM): el motor los exige antes
# de cargar (``decodificacion.fijar_sha256_lm``); un .bin alterado no se carga.
SHA256_LM_BIN = "0612151555ca8ae02f4ceaa48e83cc7c0824d874f9fe9b70a176dcbda1b35ae7"
SHA256_LM_UNIGRAMAS = "71cea0ecb756d79765cf6528b3009851ac5e04fc2b53458d2acd0eb79b68e1cd"


def rutas_lm(modelos_dir: str | os.PathLike = "modelos") -> tuple[str | None, str | None]:
    """Rutas ``(lm, unigramas)`` del KenLM es-legal bajo ``modelos_dir``, si existe.

    Contrato opcional del paquete de dominio (``dominios/__init__.py``): SOLO
    resuelve rutas (``is_file``) — la carga perezosa del .bin es de
    ``api._asegurar_beam``. Sin el .bin devuelve ``(None, None)``; con el .bin
    pero sin unigramas, ``(ruta, None)`` (el beam funciona, degradado). Deja
    fijados sus SHA-256 en el motor: la carga los exige.
    """
    from legereocr.motores.decodificacion import fijar_sha256_lm

    carpeta = Path(modelos_dir)
    lm = carpeta / _LM_BIN
    if not lm.is_file():
        return None, None
    unigramas = carpeta / _LM_UNIGRAMAS
    fijar_sha256_lm(lm, SHA256_LM_BIN)
    fijar_sha256_lm(unigramas, SHA256_LM_UNIGRAMAS)
    return str(lm), (str(unigramas) if unigramas.is_file() else None)


# =========================================================================
# Contrato del paquete de dominio (ver legereocr/dominios/__init__.py)
# =========================================================================

# Alias genérico del contrato: el consumidor no necesita conocer el nombre
# "de marca" del dominio para pedirle sus términos.
hotwords = hotwords_es_legal

VALIDADORES = {
    "nit": nit_valido,
    "fecha": fecha_es,
    "monto": monto_cop,
    "monto_letras": monto_en_letras,
    "cdp": cdp_rp,
    "rp": cdp_rp,
}

# Detectores de anonimización del dominio (``legereocr.anonimizar``): se suman a los genéricos del núcleo
# cuando la instancia declara este dominio. Devuelven tramos ``(inicio, fin)`` del texto.
_RE_NIT_ANON = re.compile(r"(?<![\d.])\d{1,3}(?:\.\d{3}){1,4} ?[-.]? ?\d(?![\d.])|(?<![\d.])\d{5,15} ?- ?\d(?!\d)")


def detectar_nit(texto: str) -> list[tuple[int, int]]:
    """NIT con dígito de verificación DIAN válido (``nit_valido``); sin DV no se puede afirmar que lo sea."""
    return [m.span() for m in _RE_NIT_ANON.finditer(texto) if nit_valido(m.group())]


DETECTORES_ANONIMIZACION = {"nit": detectar_nit}

__all__ = [
    "NOMBRE", "PESOS_DIAN", "MESES_ES", "VALIDADORES", "Correccion",
    "digito_verificacion", "nit_valido", "fecha_es", "monto_cop",
    "monto_en_letras", "cdp_rp", "corregir_campo", "hotwords",
    "hotwords_es_legal", "extraer_hotwords", "rutas_lm", "glosario_traduccion",
]


# =========================================================================
# Jerarquía de títulos (ranura opcional ``profundidad_titulo`` del contrato)
# =========================================================================

# Estructura normativa: LIBRO/TÍTULO/CAPÍTULO > SECCIÓN > ARTÍCULO/CLÁUSULA > PARÁGRAFO. Es una jerarquía de
# convención jurídica, no de geometría: «CAPÍTULO I» y «ARTÍCULO 1» salen a la misma altura y sin numeración
# jerárquica, así que solo el dominio sabe que el segundo cuelga del primero.
_PROFUNDIDAD_TITULO = (
    (("libro", "titulo", "capitulo"), 1),
    (("seccion", "subseccion"), 2),
    (("articulo", "clausula"), 3),
    (("paragrafo", "numeral", "literal"), 4),
)
_RX_TITULO_NORMATIVO = re.compile(r"^\s*([^\W\d_]+)(?:[\s.:]+([^\s].*))?$", re.DOTALL)


def profundidad_titulo(texto: str) -> int:
    """Profundidad (1 = la más alta) de un título normativo por su palabra inicial; 0 si no lo es."""
    m = _RX_TITULO_NORMATIVO.match(texto)
    # lo que sigue a la palabra debe ser número, romano u ordinal (mayúscula/cifra): «Título del contrato» no
    if not m or (m.group(2) and not (m.group(2)[0].isdigit() or m.group(2)[0].isupper())):
        return 0
    palabra = _sin_acentos(m.group(1)).lower()
    for palabras, profundidad in _PROFUNDIDAD_TITULO:
        if palabra in palabras:
            return profundidad
    return 0


def glosario_traduccion(origen: str = "en", destino: str = "es") -> dict:
    """Glosario de contratación estatal para ``Legere.traducir`` (ranura opcional del dominio; solo en->es).

    Ver ``dominios/es_legal_traduccion.py``. Importa perezoso: sin traducir no se carga."""
    from legereocr.dominios.es_legal_traduccion import glosario_traduccion as _g
    return _g(origen, destino)

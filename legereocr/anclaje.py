"""Anclaje de valores: ¿está este dato en el documento y dónde?

Un LLM puesto sobre la salida de Legere puede inventar o alterar cifras. ``ubicar`` toma un ``Documento``
ya analizado y un valor (texto, número, fecha, código) y devuelve DÓNDE está —página, línea, palabras, caja en
px de la imagen corregida y en puntos del PDF original, confianza del OCR— o que NO está. Las cajas salen
siempre del OCR o de la geometría nativa, nunca del LLM: el LLM da el valor, no las coordenadas.

Estados (``Anclaje.estado``):

* ``exacto``: el valor aparece tal cual, salvo formato (separadores de miles es/en, espacios, mayúsculas,
  tildes, guion de fin de línea, orden día/mes inequívoco). Puntaje >= 0.98.
* ``aproximado``: parecido pero NO verificado: error típico de OCR (O/0, l/1, S/5, B/8, Z/2), formato ambiguo
  (1.234 es 1234 en es y 1.234 en en), un dígito distinto en cifras largas, subcadena de una palabra mayor,
  letras distintas en un texto, o coincidencia solo en una línea dudosa. Quien audita lo trata como «revisar».
* ``ausente``: nada con puntaje >= ``umbral`` (0.80 por defecto). ``mejor`` conserva el candidato más cercano.

``ambiguo`` avisa de que el anclaje no es único: más de una ocurrencia exacta o un valor tan corto (< 3 dígitos,
< 4 letras) que coincidiría por azar.

Núcleo puro: sin palabras ni formatos de dominio. Las comparaciones son genéricas (números es/en, fechas
numéricas y con nombre de mes es/en, texto plegado a minúsculas sin tildes, códigos alfanuméricos).
"""

from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from datetime import date

from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

_log = logging.getLogger("legereocr.anclaje")

TIPOS = ("texto", "numero", "fecha", "codigo")
UMBRAL_DEFECTO = 0.80
PUNTAJE_EXACTO = 0.98
CONF_SEGURA = 0.93         # confianza del OCR desde la que una diferencia de dígito/letra se atribuye al valor, no al OCR
MAX_CARACTERES_VALOR = 2000
MAX_ENTRADAS_LOTE = 5000
MAX_COINCIDENCIAS = 5
_MAX_DIGITOS = 40
_MAX_FUZZY = 80            # patrón más largo que esto: solo exacto o contención de n-gramas
_SENTINELA = "\x00"        # separa líneas confiables de dudosas: ninguna coincidencia lo cruza
_IGNORADOS = {"­", "​", "‌", "‍", "﻿"}
_GUIONES_FIN = ("-", "‐", "‑")
_CONFUSION = {"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "S": "5", "B": "8", "Z": "2"}
_CONFUSION_MIN = str.maketrans({"o": "0", "i": "1", "l": "1", "s": "5", "b": "8", "z": "2"})

_MESES = {
    "enero": 1, "ene": 1, "january": 1, "jan": 1,
    "febrero": 2, "feb": 2, "february": 2,
    "marzo": 3, "mar": 3, "march": 3,
    "abril": 4, "abr": 4, "april": 4, "apr": 4,
    "mayo": 5, "may": 5,
    "junio": 6, "jun": 6, "june": 6,
    "julio": 7, "jul": 7, "july": 7,
    "agosto": 8, "ago": 8, "august": 8, "aug": 8,
    "septiembre": 9, "setiembre": 9, "sep": 9, "sept": 9, "set": 9, "september": 9,
    "octubre": 10, "oct": 10, "october": 10,
    "noviembre": 11, "nov": 11, "november": 11,
    "diciembre": 12, "dic": 12, "december": 12, "dec": 12,
}

_RE_RUN_CONF = re.compile(r"(?<![A-Za-z])[0-9OoIl|SBZ][0-9OoIl|SBZ.,/\-]*(?![A-Za-z])")
_RE_NUM = re.compile(
    r"(?<![\w.,/])(?<!\d-)(?P<sig>[-−–])?(?P<mon>[$€£]\s?)?"
    r"(?P<n>\d{1,3}(?:[   ']\d{3})+(?:[.,]\d+)*|\d+(?:[.,]\d+)*)"
    r"(?![\w/])(?![.,]\d)(?!-\d)")
_RE_FECHA_NUM = re.compile(
    r"(?<![\d/.\-])(\d{4})[/.\-](\d{1,2})[/.\-](\d{1,2})(?![\d/])"
    r"|(?<![\d/.\-])(\d{1,2})\s?[/.\-]\s?(\d{1,2})\s?[/.\-]\s?(\d{4}|\d{2})(?![\d/])")
_RE_FECHA_ES = re.compile(
    r"(?<!\d)(\d{1,2})(?:\s*(?:de|del))?\s+([^\W\d_]{3,10})\.?(?:\s*(?:de|del))?\s*,?\s*(\d{4})(?!\d)")
_RE_FECHA_EN = re.compile(
    r"(?<![\w])([^\W\d_]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{4})(?!\d)")
_RE_SOLO_NUM = re.compile(r"[\s$€£]*[-−–(]?[\s$€£]*\d[\d .,  ']*\)?\s*%?\s*"
                          r"(?:[A-Za-z]{2,4})?\s*")


# ------------------------------------------------------------------ tipos públicos


@dataclass
class Coincidencia:
    """Un sitio del documento donde está (o casi está) el valor."""

    pagina: int                       # Pagina.indice (0-based)
    linea: int                        # índice en Pagina.lineas de la primera línea implicada
    lineas: list[int]
    palabras: list[tuple[int, int]]   # (línea, índice de palabra) solapadas; [] si la línea no tiene palabras
    texto_leido: str                  # lo que el OCR leyó en ese sitio
    puntaje: float                    # 0-1
    motivo: str                       # exacto | formato_ambiguo | confusion_ocr | digito_distinto | subcadena | difuso
    confianza_ocr: float | None       # mínima de las palabras (o líneas) implicadas
    dudosa: bool                      # en una línea dudosa del OCR
    caja: tuple[float, float, float, float] | None      # px de la imagen CORREGIDA
    caja_pdf: tuple[float, float, float, float] | None  # pt del PDF original (origen abajo-izquierda)


@dataclass
class Anclaje:
    valor: str
    tipo: str
    estado: str                       # exacto | aproximado | ausente
    puntaje: float                    # el de la mejor coincidencia (0.0 si no hay candidato)
    coincidencias: list[Coincidencia] = field(default_factory=list)
    n_exactas: int = 0
    ambiguo: bool = False
    mejor: Coincidencia | None = None   # solo si estado == "ausente": el candidato más cercano (< umbral)
    error: str | None = None

    def a_dict(self) -> dict:
        return _a_dict(self)


@dataclass
class ResultadoAnclaje:
    """Resultado por lote: clave (ruta con puntos) → ``Anclaje``."""

    resultados: dict[str, Anclaje]

    def resumen(self) -> dict:
        cuenta = {"exacto": 0, "aproximado": 0, "ausente": 0}
        for a in self.resultados.values():
            cuenta[a.estado] += 1
        return {"total": len(self.resultados), **cuenta}

    def a_dict(self) -> dict:
        return {"resumen": self.resumen(),
                "resultados": {k: a.a_dict() for k, a in self.resultados.items()}}


def _a_dict(obj):
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _a_dict(getattr(obj, k)) for k in obj.__dataclass_fields__}
    if isinstance(obj, (list, tuple)):
        return [_a_dict(x) for x in obj]
    if isinstance(obj, float):
        return round(obj, 4) if math.isfinite(obj) else None
    return obj


# ------------------------------------------------------------------ índice del documento


@dataclass
class _Pag:
    pagina: Pagina
    flujo: str
    lin: list[int]            # índice de línea por carácter del flujo (-1 en separadores)
    off: list[int]            # offset en linea.texto por carácter del flujo
    dudosas: set[int]
    esq: str                  # esqueleto: alfanuméricos plegados (minúsculas, sin tildes)
    sk2f: list[int]           # posición del flujo por carácter del esqueleto
    ntrad: str                # flujo con las confusiones de OCR traducidas (misma longitud)
    offs_palabras: dict[int, list[tuple[int, int]] | None] = field(default_factory=dict)
    errores_reparto: dict[int, tuple[float, float]] = field(default_factory=dict)
    tokens_num: list | None = None
    tokens_fecha: list | None = None


class IndiceDocumento:
    """Texto de cada página preparado para buscar; se construye una vez y sirve a muchas consultas."""

    def __init__(self, documento: Documento):
        self.documento = documento
        self.paginas = [_indexar_pagina(p) for p in documento.paginas]
        self.locale = _locale_documento(self)


def indexar(documento: Documento) -> IndiceDocumento:
    return documento if isinstance(documento, IndiceDocumento) else IndiceDocumento(documento)


def _plegar(c: str) -> str:
    out = []
    for d in unicodedata.normalize("NFKD", c):
        if unicodedata.combining(d):
            continue
        d = d.casefold()
        if d.isalnum():
            out.append(d)
    return "".join(out)


def _indexar_pagina(pag: Pagina) -> _Pag:
    lineas = [(i, ln) for i, ln in enumerate(pag.lineas) if (ln.texto or "").strip()]
    if lineas and all(ln.orden >= 0 for _, ln in lineas):
        lineas.sort(key=lambda t: (t[1].orden, t[0]))
    try:
        n_dud = int((pag.diagnostico or {}).get("n_dudosas", 0) or 0)
    except (TypeError, ValueError):
        n_dud = 0
    dudosas = set(range(max(len(pag.lineas) - n_dud, 0), len(pag.lineas))) if n_dud > 0 else set()
    # confiables primero, dudosas al final (la política del pipeline: están al final de la lista)
    lineas = [t for t in lineas if t[0] not in dudosas] + [t for t in lineas if t[0] in dudosas]

    flujo: list[str] = []
    lin: list[int] = []
    off: list[int] = []
    unir = False
    previa_dudosa = False
    for k, (i, ln) in enumerate(lineas):
        texto = ln.texto
        if k:
            if (i in dudosas) != previa_dudosa:
                sep = _SENTINELA
            elif unir:
                sep = ""
            else:
                sep = "\n"
            if sep:
                flujo.append(sep)
                lin.append(-1)
                off.append(-1)
        previa_dudosa = i in dudosas
        cuerpo = texto.rstrip()
        # des-guionado conservador (misma regla que Bloque.texto): «con-» + «trato» → «contrato»
        sig = lineas[k + 1][1].texto.lstrip() if k + 1 < len(lineas) else ""
        unir = (len(cuerpo) >= 2 and cuerpo.endswith(_GUIONES_FIN) and cuerpo[-2].isalpha()
                and bool(sig) and sig[0].isalpha() and sig[0].islower()
                and ((lineas[k + 1][0] in dudosas) == (i in dudosas)))
        fin = len(cuerpo) - 1 if unir else len(cuerpo)
        for j in range(fin):
            c = cuerpo[j]
            if c in _IGNORADOS:
                continue
            flujo.append(c)
            lin.append(i)
            off.append(j)
    s = "".join(flujo)
    esq: list[str] = []
    sk2f: list[int] = []
    for idx, c in enumerate(s):
        if c.isalnum():
            p = _plegar(c)
            for d in p:
                esq.append(d)
                sk2f.append(idx)
    return _Pag(pagina=pag, flujo=s, lin=lin, off=off, dudosas=dudosas, esq="".join(esq), sk2f=sk2f,
                ntrad=_traducir_confusiones(s))


def _traducir_confusiones(s: str) -> str:
    """O→0, l→1, S→5, B→8, Z→2 dentro de rachas numéricas (con >= un dígito real y mayoría de dígitos)."""
    def sub(m: re.Match) -> str:
        t = m.group(0)
        d = sum(c.isdigit() for c in t)
        if d == 0 or (d * 2 < len(t) and len(t) < 4):
            return t
        return "".join(_CONFUSION.get(c, c) for c in t)
    return _RE_RUN_CONF.sub(sub, s)


# ------------------------------------------------------------------ números


def _lz(digitos: str) -> bool:
    return len(digitos) > 1 and digitos.startswith("0") and "." not in digitos and "," not in digitos


def _decimal(txt: str) -> Decimal | None:
    if len(txt.replace(".", "")) > _MAX_DIGITOS:
        return None
    try:
        return Decimal(txt)
    except InvalidOperation:
        return None


# «1'500.000» y «1'500.000,50»: apóstrofo de millones seguido de miles con el MISMO separador y, opcional, decimales
# con el otro. «1'234'567.50» (apóstrofo como separador de miles) no encaja y sigue al quitado de apóstrofos.
_RE_APOSTROFO_MILLONES = re.compile(r"(\d{1,3})['’](\d{3}([.,])\d{3}(?:\3\d{3})*(?:(?!\3)[.,]\d+)?)")


def _parse_cuerpo(n: str, pref: str) -> list[tuple[Decimal, bool]]:
    """Cuerpo numérico (sin signo ni moneda) → [(valor primario, ambiguo), (alternativo, True)?]."""
    m_mill = _RE_APOSTROFO_MILLONES.fullmatch(n)
    if m_mill:                      # «1'500.000» es 1.500.000 (apóstrofo de millones), no 1500
        n = m_mill.group(1) + m_mill.group(3) + m_mill.group(2)
    n = re.sub(r"[   ']", "", n)
    if not n or len(n) > _MAX_DIGITOS + 12:
        return []
    miles_pref, dec_pref = ("." if pref == "es" else ","), ("," if pref == "es" else ".")
    seps = [c for c in n if c in ".,"]
    if not seps:
        d = _decimal(n)
        return [(d, False)] if d is not None else []
    # ambos separadores: el último es el decimal
    if "." in n and "," in n:
        dec = n[max(n.rfind("."), n.rfind(","))]
        mil = "," if dec == "." else "."
        cuerpo = n.split(dec)
        if len(cuerpo) != 2:
            return []
        ent, frac = cuerpo
        grupos = ent.split(mil)
        if not (1 <= len(grupos[0]) <= 3 and all(len(g) == 3 for g in grupos[1:])) or not frac.isdigit():
            return []
        d = _decimal("".join(grupos) + "." + frac)
        return [(d, False)] if d is not None else []
    sep = seps[0]
    partes = n.split(sep)
    if len(partes) > 2:                       # repetido: separador de miles
        if not (1 <= len(partes[0]) <= 3 and all(len(g) == 3 for g in partes[1:]) and partes[0] != "0"):
            return []
        d = _decimal("".join(partes))
        return [(d, False)] if d is not None else []
    ent, frac = partes
    if not ent or not frac:
        return []
    if len(frac) == 3 and 1 <= len(ent) <= 3 and ent != "0":     # ambiguo: 1.234
        miles = _decimal(ent + frac)
        deci = _decimal(ent + "." + frac)
        if miles is None or deci is None:
            return []
        primario, alterno = (miles, deci) if sep == miles_pref else (deci, miles)
        return [(primario, True), (alterno, True)]
    d = _decimal(ent + "." + frac)
    return [(d, False)] if d is not None else []


def _locale_documento(indice: "IndiceDocumento") -> str:
    es = en = 0
    for pg in indice.paginas:
        t = pg.flujo
        es += len(re.findall(r"\d{1,3}(?:\.\d{3})+,\d", t)) * 2 + len(re.findall(r"\d,\d{1,2}(?!\d)", t))
        en += len(re.findall(r"\d{1,3}(?:,\d{3})+\.\d", t)) * 2 + len(re.findall(r"\d\.\d{1,2}(?!\d)", t))
        if es + en > 200:
            break
    return "en" if en > es else "es"


# «… PESOS M/CTE ($ 78.450.000)» / «five hundred dollars ($500)»: la cifra entre paréntesis REPITE en número un monto
# escrito en letras, no es la notación contable de negativos. Se reconoce por la moneda en letras justo antes.
_RE_MONEDA_ANTES = re.compile(r"(?:pesos|m\s*/\s*cte|mcte|m\s*/\s*l|moneda\s+(?:corriente|legal)|d[oó]lares|dollars|euros"
                              r"|usd|cop|eur)\.?\s*$", re.IGNORECASE)


def _tokens_num(pg: _Pag, pref: str) -> list[dict]:
    if pg.tokens_num is not None:
        return pg.tokens_num
    out = []
    tr = pg.ntrad
    for m in _RE_NUM.finditer(tr):
        cands = _parse_cuerpo(m.group("n"), pref)
        if not cands:
            continue
        a, b = m.start("n"), m.end("n")
        neg = bool(m.group("sig"))
        if not neg:
            pre = a - (len(m.group("mon")) if m.group("mon") else 0)
            neg = (pre > 0 and tr[pre - 1] == "(" and b < len(tr) and tr[b] == ")"
                   and not _RE_MONEDA_ANTES.search(tr[max(0, pre - 49):pre - 1]))
        crudo = pg.flujo[a:b]
        out.append({"a": m.start(), "b": m.end(), "cands": cands, "neg": neg,
                    "digitos": re.sub(r"\D", "", m.group("n")), "trad": crudo != tr[a:b],
                    "pura": bool(re.fullmatch(r"\d+", m.group("n")))})
    pg.tokens_num = out
    return out


def _valor_numerico(valor: str, pref: str) -> dict | None:
    s = valor.strip()
    if not _RE_SOLO_NUM.fullmatch(s) or sum(c.isdigit() for c in s) == 0:
        return None
    neg = bool(re.match(r"[\s$€£]*[-−–(]", s))
    n = re.search(r"\d[\d .,  ']*\d|\d", s).group(0)
    n = n.strip()
    cands = _parse_cuerpo(n, pref)
    if not cands:
        return None
    return {"cands": cands, "neg": neg, "digitos": re.sub(r"\D", "", n), "pura": bool(re.fullmatch(r"\d+", n))}


def _damerau1(a: str, b: str) -> bool:
    """¿a y b difieren en exactamente una sustitución, inserción, borrado o transposición adyacente?"""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        d = [i for i in range(la) if a[i] != b[i]]
        if len(d) == 1:
            return True
        return len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]]
    c, l = (a, b) if la < lb else (b, a)
    i = 0
    while i < len(c) and c[i] == l[i]:
        i += 1
    return c[i:] == l[i + 1:]


def _digitos_canon(d: Decimal) -> str:
    return re.sub(r"\D", "", format(d.normalize(), "f")).lstrip("0") or "0"


def _comparar_num(v: dict, t: dict) -> tuple[float, str] | None:
    vp, tp = v["cands"][0][0], t["cands"][0][0]
    if v["neg"] == t["neg"] or vp == 0:
        if vp == tp:
            if (_lz(v["digitos"]) or _lz(t["digitos"])) and v["digitos"] != t["digitos"] and v["pura"] and t["pura"]:
                return None
            if t["trad"]:
                return 0.90, "confusion_ocr"
            return 1.0, "exacto"
        for x, _ in v["cands"]:
            for y, _ in t["cands"]:
                if x == y:
                    return (0.85 if t["trad"] else 0.92), "formato_ambiguo"
        a, b = _digitos_canon(vp), _digitos_canon(tp)
        if (min(len(a), len(b)) >= 6 and _damerau1(a, b)
                and vp.as_tuple().exponent == tp.as_tuple().exponent):
            return min(0.85, 1 - 1 / max(len(a), len(b))), "digito_distinto"
    return None


# ------------------------------------------------------------------ fechas


def _mes(nombre: str) -> int | None:
    return _MESES.get(_plegar(nombre))


def _fecha_ok(y: int, m: int, d: int) -> tuple[int, int, int] | None:
    if y < 100:
        y += 2000 if y <= 49 else 1900      # «15/03/98» es 1998, no 2098 (una fecha del futuro inventada)
    try:
        date(y, m, d)
    except ValueError:
        return None
    return (y, m, d)


def _fechas_de_match(m: re.Match) -> list[tuple[int, int, int]]:
    """Interpretaciones de un match de fecha: la primaria (día primero) y, si es ambigua, la alterna."""
    g = m.groups()
    if m.re is _RE_FECHA_NUM:
        if g[0] is not None:                                   # ISO aaaa-mm-dd
            f = _fecha_ok(int(g[0]), int(g[1]), int(g[2]))
            return [f] if f else []
        a, b, y = int(g[3]), int(g[4]), int(g[5])
        out = []
        for dd, mm in ((a, b), (b, a)):
            f = _fecha_ok(y, mm, dd)
            if f and f not in out:
                out.append(f)
        return out
    if m.re is _RE_FECHA_ES:
        mes = _mes(g[1])
        f = _fecha_ok(int(g[2]), mes, int(g[0])) if mes else None
        return [f] if f else []
    mes = _mes(g[0])
    f = _fecha_ok(int(g[2]), mes, int(g[1])) if mes else None
    return [f] if f else []


def _tokens_fecha(pg: _Pag) -> list[dict]:
    if pg.tokens_fecha is not None:
        return pg.tokens_fecha
    out = []
    for rx in (_RE_FECHA_NUM, _RE_FECHA_ES, _RE_FECHA_EN):
        for m in rx.finditer(pg.ntrad):
            c = _fechas_de_match(m)
            if c:
                out.append({"a": m.start(), "b": m.end(), "cands": c, "trad": pg.flujo[m.start():m.end()] != m.group(0)})
    pg.tokens_fecha = out
    return out


def _valor_fecha(valor: str) -> list | None:
    s = valor.strip()
    for rx in (_RE_FECHA_NUM, _RE_FECHA_ES, _RE_FECHA_EN):
        m = rx.search(s)
        if m and m.start() <= 2 and len(s) - m.end() <= 1:
            c = _fechas_de_match(m)
            if c:
                return c
    return None


def _comparar_fecha(v: list, t: dict) -> tuple[float, str] | None:
    if v[0] == t["cands"][0]:
        return (0.90, "confusion_ocr") if t["trad"] else (1.0, "exacto")
    if v[0] in t["cands"] or t["cands"][0] in v or any(x in v for x in t["cands"]):
        return (0.85 if t["trad"] else 0.92), "formato_ambiguo"
    return None


# ------------------------------------------------------------------ texto y códigos


def _frontera_ok(s: str, a: int, b: int, estricta: bool) -> bool:
    """El tramo s[a:b] empieza y termina en frontera de token (no a medias de una palabra/cifra mayor)."""
    ant = s[a - 1] if a > 0 else " "
    sig = s[b] if b < len(s) else " "
    if ant.isalnum() or sig.isalnum():
        return False
    if estricta:
        if ant in ".,-/" and a >= 2 and s[a - 2].isalnum():
            return False
        if sig in ".,-/" and b + 1 < len(s) and s[b + 1].isalnum():
            return False
    return True


def _sellers(p: str, t: str, k: int, todas: bool = False) -> list[tuple[int, int, int]]:
    """Mejor ocurrencia aproximada de ``p`` en ``t`` (distancia de edición <= k): [(inicio, fin, distancia)].

    ``todas``: cada ocurrencia que no se solape con otra mejor (no solo la mejor de la ventana).
    """
    m = len(p)
    cost = list(range(m + 1))
    start = [0] * (m + 1)
    mejor: tuple[int, int, int] | None = None
    candidatas: list[tuple[int, int, int]] = []
    for j, tc in enumerate(t, 1):
        nc = [0] * (m + 1)
        ns = [j] * (m + 1)
        for i in range(1, m + 1):
            sub = cost[i - 1] + (p[i - 1] != tc)
            ins = cost[i] + 1
            dele = nc[i - 1] + 1
            if sub <= ins and sub <= dele:
                nc[i], ns[i] = sub, start[i - 1]
            elif dele <= ins:
                nc[i], ns[i] = dele, ns[i - 1]
            else:
                nc[i], ns[i] = ins, start[i]
        cost, start = nc, ns
        if todas and cost[m] <= k:
            candidatas.append((start[m], j, cost[m]))
        if cost[m] <= k and (mejor is None or (cost[m], -(j - start[m])) < (mejor[2], -(mejor[1] - mejor[0]))):
            mejor = (start[m], j, cost[m])
    if not todas:
        return [mejor] if mejor else []
    elegidas: list[tuple[int, int, int]] = []
    for c in sorted(candidatas, key=lambda c: (c[2], -(c[1] - c[0]), c[0])):
        if all(c[1] <= e[0] or c[0] >= e[1] for e in elegidas):
            elegidas.append(c)
    return sorted(elegidas)


def _ventanas(p: str, esq: str, k: int, q: int = 3) -> list[tuple[int, int]]:
    grams = {p[i:i + q] for i in range(len(p) - q + 1)}
    if not grams:
        return []
    ancho = len(p) + k
    cand = []
    for i in range(len(esq) - q + 1):
        if esq[i:i + q] in grams:
            cand.append((max(0, i - ancho), min(len(esq), i + ancho + q)))
    fus: list[list[int]] = []
    for a, b in cand:
        if fus and a <= fus[-1][1]:
            fus[-1][1] = max(fus[-1][1], b)
        else:
            fus.append([a, b])
    return [(a, b) for a, b in fus]


def _buscar_texto(pg: _Pag, patron: str, estricta: bool, conf: bool,
                  exhaustivo: bool = False) -> list[tuple[int, int, float, str]]:
    """Coincidencias de ``patron`` (esqueleto) en la página: [(inicio_flujo, fin_flujo, puntaje, motivo)].

    ``exhaustivo``: la pasada aproximada corre aunque la página ya tenga coincidencias exactas.
    """
    esq = pg.esq.translate(_CONFUSION_MIN) if conf else pg.esq
    pat = patron.translate(_CONFUSION_MIN) if conf else patron
    m = len(pat)
    out: list[tuple[int, int, float, str]] = []

    def tramo(a: int, b: int) -> tuple[int, int] | None:
        sa, sb = pg.sk2f[a], pg.sk2f[b - 1] + 1
        if _SENTINELA in pg.flujo[sa:sb]:
            return None
        return sa, sb

    pos = esq.find(pat)
    while pos != -1:
        t = tramo(pos, pos + m)
        if t is not None:
            if _frontera_ok(pg.flujo, t[0], t[1], estricta):
                motivo, pun = ("confusion_ocr", 0.90) if conf else ("exacto", 1.0)
            elif pat.isdigit():
                motivo = None                               # cifras dentro de otra cifra mayor: nunca
            else:
                motivo, pun = "subcadena", 0.85
            if motivo is None:
                pass
            elif conf and pg.esq[pos:pos + m] == patron:
                pass                                        # ya cubierto por la búsqueda sin plegar
            else:
                out.append((t[0], t[1], pun, motivo))
        pos = esq.find(pat, pos + 1)
    if (out and not exhaustivo) or conf:
        return out
    # aproximado
    if m < 5:
        return out
    if m > _MAX_FUZZY:
        return _aprox_larga(pg, pat, esq)
    k = min(int(0.15 * m + 0.5), 1 if estricta else 4)      # identificadores: a lo sumo un carácter distinto
    for a, b in _ventanas(pat, esq, k):
        for ini, fin, d in _sellers(pat, esq[a:b], k, todas=exhaustivo):
            if fin - ini < 1 or d == 0:
                continue                      # d == 0 es una subcadena exacta: ya tratada arriba
            t = tramo(a + ini, a + fin)
            if t is None:
                continue
            out.append((t[0], t[1], min(0.95, 1 - d / m), "difuso"))
    return out


def _aprox_larga(pg: _Pag, pat: str, esq: str, q: int = 4) -> list[tuple[int, int, float, str]]:
    grams = {pat[i:i + q] for i in range(len(pat) - q + 1)}
    if not grams:
        return []
    pos = sorted(i for i in range(len(esq) - q + 1) if esq[i:i + q] in grams)
    if not pos:
        return []
    ancho = int(len(pat) * 1.3)
    mejor = (0, 0, 0)
    j = 0
    for i, p0 in enumerate(pos):
        while pos[j] < p0 - ancho:
            j += 1
        n = len({esq[x:x + q] for x in pos[j:i + 1]})
        if n > mejor[0]:
            mejor = (n, pos[j], pos[i] + q)
    cobertura = mejor[0] / len(grams)
    if cobertura < 0.9:
        return []
    a, b = mejor[1], mejor[2]
    sa, sb = pg.sk2f[a], pg.sk2f[b - 1] + 1
    if _SENTINELA in pg.flujo[sa:sb]:
        return []
    return [(sa, sb, min(0.9, cobertura * 0.95), "difuso")]


# ------------------------------------------------------------------ geometría


def _offsets_palabras(pg: _Pag, i: int) -> list[tuple[int, int]] | None:
    """Offsets [ini, fin) de cada palabra dentro de ``Linea.texto``; None si no encajan con el texto."""
    if i in pg.offs_palabras:
        return pg.offs_palabras[i]
    ln = pg.pagina.lineas[i]
    res = None
    if ln.palabras:
        res = []
        cur = 0
        for p in ln.palabras:
            if not p.texto:
                res = None
                break
            k = ln.texto.find(p.texto, cur)
            if k < 0:
                res = None
                break
            res.append((k, k + len(p.texto)))
            cur = k + len(p.texto)
    pg.offs_palabras[i] = res
    return res


def _caja_valida(c) -> bool:
    try:
        return c is not None and len(c) == 4 and all(math.isfinite(v) for v in c) and c[2] > c[0] and c[3] > c[1]
    except TypeError:
        return False


def _ancho_hasta(texto: str, k: int, proporcional: bool) -> float:
    """Ancho de ``texto[:k]``: AFM de Helvetica si la letra es proporcional; si no, uno por carácter."""
    if not proporcional:
        return float(k)
    from legereocr.salidas.pdf_transcrito import _ancho_milesimas
    return _ancho_milesimas(texto[:k], False)


def _sub_caja(caja, texto: str, a: int, b: int, proporcional: bool = False):
    """Tramo [a, b) de ``texto`` dentro de ``caja``: horizontal, repartido por anchos de letra; vertical (uno por
    carácter) si la caja es alta."""
    x0, y0, x1, y1 = caja
    n = max(len(texto), 1)
    if (y1 - y0) > 1.5 * (x1 - x0) and n > 3:
        return (x0, y0 + a / n * (y1 - y0), x1, y0 + b / n * (y1 - y0))
    total = _ancho_hasta(texto, len(texto), proporcional)
    if total <= 0:
        total, proporcional = float(n), False
    fa, fb = _ancho_hasta(texto, a, proporcional) / total, _ancho_hasta(texto, b, proporcional) / total
    return (x0 + fa * (x1 - x0), y0, x0 + fb * (x1 - x0), y1)


def _errores_reparto(pg: _Pag, li: int) -> tuple[float, float]:
    """Error (uno por carácter, AFM) al reproducir desde la caja de la línea las cajas de sus palabras."""
    if li in pg.errores_reparto:
        return pg.errores_reparto[li]
    ln = pg.pagina.lineas[li]
    pals = _offsets_palabras(pg, li)
    err = [0.0, 0.0]
    if pals and len(pals) >= 2 and all(_caja_valida(w.caja) for w in ln.palabras):
        x0, x1 = ln.palabras[0].caja[0], ln.palabras[-1].caja[2]
        tramo = ln.texto[pals[0][0]:pals[-1][1]]
        for (p0, p1), w in zip(pals, ln.palabras):
            for k, prop in enumerate((False, True)):
                c = _sub_caja((x0, 0.0, x1, 0.0), tramo, p0 - pals[0][0], p1 - pals[0][0], prop)
                err[k] += abs(c[0] - w.caja[0]) + abs(c[2] - w.caja[2])
    pg.errores_reparto[li] = (err[0], err[1])
    return pg.errores_reparto[li]


def _letra_proporcional(pg: _Pag, li: int) -> bool:
    """Si una caja se reparte por anchos AFM (letra proporcional) o uno por carácter (máquina de escribir, ancho fijo).

    Decide el reparto que mejor reproduce las cajas de las palabras de la misma línea; sin dos palabras con caja, la
    suma de la página. Medido con 10 921 palabras (ejemplos, olmOCR-bench, FUNSD/XFUND): error de borde medio 0.569 →
    0.413 altos de línea frente a uno por carácter; AFM solo (0.468) perdía en máquina de escribir."""
    e_n, e_afm = _errores_reparto(pg, li)
    if e_n == 0 and e_afm == 0:
        e_n = sum(_errores_reparto(pg, j)[0] for j in range(len(pg.pagina.lineas)))
        e_afm = sum(_errores_reparto(pg, j)[1] for j in range(len(pg.pagina.lineas)))
    return e_afm <= e_n


def _union(cajas):
    cajas = [c for c in cajas if c is not None]
    if not cajas:
        return None
    return (min(c[0] for c in cajas), min(c[1] for c in cajas), max(c[2] for c in cajas), max(c[3] for c in cajas))


def _geometria(pg: _Pag, sa: int, sb: int):
    """(líneas, palabras, caja px, confianza, texto) del tramo [sa, sb) del flujo."""
    por_linea: dict[int, list[int]] = {}
    for idx in range(sa, sb):
        li = pg.lin[idx]
        if li >= 0:
            por_linea.setdefault(li, []).append(pg.off[idx])
    lineas, palabras, cajas, confs = [], [], [], []
    for li, offs in por_linea.items():
        ln: Linea = pg.pagina.lineas[li]
        lineas.append(li)
        o0, o1 = min(offs), max(offs) + 1
        pals = _offsets_palabras(pg, li)
        usadas = False
        if pals:
            for pi, (p0, p1) in enumerate(pals):
                if p1 <= o0 or p0 >= o1:
                    continue
                w: Palabra = ln.palabras[pi]
                palabras.append((li, pi))
                confs.append(w.confianza)
                usadas = True
                if _caja_valida(w.caja):
                    cajas.append(_sub_caja(w.caja, ln.texto[p0:p1], max(o0, p0) - p0, min(o1, p1) - p0,
                                           _letra_proporcional(pg, li)))
        if not usadas:
            confs.append(ln.confianza)
            if _caja_valida(ln.caja):
                cajas.append(_sub_caja(ln.caja, ln.texto, o0, o1, _letra_proporcional(pg, li)))
    texto = pg.flujo[sa:sb].replace("\n", " ").replace(_SENTINELA, " ")
    conf = min(confs) if confs else None
    return sorted(lineas), palabras, _union(cajas), conf, texto


def _caja_pdf(caja, pagina: Pagina):
    if caja is None or not getattr(pagina.transformacion, "invertible", True):
        return None
    try:
        from legereocr.salidas.pdf_buscable import mapear_caja
        return tuple(mapear_caja(caja, pagina))
    except Exception as exc:                       # pragma: no cover - geometría degenerada: sin caja PDF
        _log.debug("caja PDF no disponible en la página %d: %s", pagina.indice, exc)
        return None


def _coincidencia(pg: _Pag, sa: int, sb: int, puntaje: float, motivo: str) -> Coincidencia:
    lineas, palabras, caja, conf, texto = _geometria(pg, sa, sb)
    dudosa = any(li in pg.dudosas for li in lineas)
    if dudosa and puntaje > 0.90:
        puntaje, motivo = 0.90, "linea_dudosa"
    caja = tuple(float(v) for v in caja) if caja else None
    return Coincidencia(pagina=pg.pagina.indice, linea=lineas[0] if lineas else -1, lineas=lineas, palabras=palabras,
                        texto_leido=texto, puntaje=puntaje, motivo=motivo, confianza_ocr=conf, dudosa=dudosa,
                        caja=caja, caja_pdf=_caja_pdf(caja, pg.pagina))


# ------------------------------------------------------------------ API


def inferir_tipo(valor: str) -> str:
    """``fecha`` | ``numero`` | ``codigo`` (alfanumérico con dígitos, sin espacios) | ``texto``."""
    s = valor.strip()
    if _valor_fecha(s):
        return "fecha"
    if _valor_numerico(s, "es"):
        return "numero"
    if (any(c.isdigit() for c in s) and any(c.isalpha() for c in s) and " " not in s) or (
            any(c.isdigit() for c in s) and re.search(r"[-/]", s) and " " not in s):
        return "codigo"
    return "texto"


def _texto_valor(valor) -> str:
    if isinstance(valor, bool) or valor is None:
        raise ValueError("el valor debe ser texto o número")
    if isinstance(valor, float):
        if not math.isfinite(valor):
            raise ValueError("el valor no es finito")
        valor = format(Decimal(repr(valor)), "f")
    s = str(valor)
    if len(s) > MAX_CARACTERES_VALOR:
        raise ValueError(f"el valor supera {MAX_CARACTERES_VALOR} caracteres")
    return s


def ubicar(documento: Documento | IndiceDocumento, valor, tipo: str | None = None, *,
           umbral: float = UMBRAL_DEFECTO, max_coincidencias: int = MAX_COINCIDENCIAS,
           conf_segura: float = CONF_SEGURA, exhaustivo: bool = False) -> Anclaje:
    """Dónde está ``valor`` en ``documento`` (o que no está). Ver el docstring del módulo.

    ``exhaustivo``: la búsqueda difusa corre aunque ya haya coincidencias exactas (una segunda aparición mal
    leída también se devuelve) y el tope de candidatos sube a ``max_coincidencias``. La usa la anonimización.

    ``conf_segura``: confianza del OCR desde la cual un dígito o una letra distinta (``digito_distinto``,
    ``difuso``) se toma como OTRO valor (queda ``ausente`` con ``mejor``) y no como error de lectura.
    ``tipo``: ``texto`` | ``numero`` | ``fecha`` | ``codigo``; ``None`` lo infiere del valor. Un valor vacío o
    sin alfanuméricos queda ``ausente`` con ``error``. Lanza ``ValueError`` si el valor no es texto/número
    o supera ``MAX_CARACTERES_VALOR``, o si ``tipo`` es desconocido.
    """
    if tipo is not None and tipo not in TIPOS:
        raise ValueError(f"tipo debe ser uno de {TIPOS}, no {tipo!r}")
    if not 0.0 < umbral <= 1.0:
        raise ValueError("umbral debe estar en (0, 1]")
    s = _texto_valor(valor)
    indice = indexar(documento)
    if tipo is None:
        tipo = inferir_tipo(s)
    patron = "".join(_plegar(c) for c in s if c.isalnum() and c not in _IGNORADOS)
    if not patron:
        return Anclaje(valor=s, tipo=tipo, estado="ausente", puntaje=0.0, error="el valor no tiene letras ni dígitos")

    encontradas: list[tuple[_Pag, int, int, float, str]] = []
    corto = False
    if tipo == "fecha":
        v = _valor_fecha(s)
        if v is None:
            return Anclaje(valor=s, tipo=tipo, estado="ausente", puntaje=0.0, error="el valor no es una fecha reconocible")
        for pg in indice.paginas:
            for t in _tokens_fecha(pg):
                r = _comparar_fecha(v, t)
                if r:
                    encontradas.append((pg, t["a"], t["b"], r[0], r[1]))
    elif tipo == "numero":
        v = _valor_numerico(s, indice.locale)
        if v is None:
            return Anclaje(valor=s, tipo=tipo, estado="ausente", puntaje=0.0, error="el valor no es un número reconocible")
        corto = len(v["digitos"]) < 3
        for pg in indice.paginas:
            for t in _tokens_num(pg, indice.locale):
                r = _comparar_num(v, t)
                if r:
                    encontradas.append((pg, t["a"], t["b"], r[0], r[1]))
        if v["pura"] and len(v["digitos"]) >= 8 and (exhaustivo or not any(e[3] >= PUNTAJE_EXACTO
                                                                          for e in encontradas)):
            # identificador largo partido por espacios o saltos de línea: el esqueleto lo encuentra
            for pg in indice.paginas:
                for a, b, p, mot in _buscar_texto(pg, v["digitos"], True, False):
                    if mot == "exacto":
                        encontradas.append((pg, a, b, 0.99, "exacto"))
    else:
        estricta = tipo == "codigo" or any(c.isdigit() for c in patron)
        corto = len(patron) < 4 and not any(c.isdigit() for c in patron)
        corto = corto or (any(c.isdigit() for c in patron) and sum(c.isdigit() for c in patron) < 3 and len(patron) < 4)
        for pg in indice.paginas:
            for a, b, p, mot in _buscar_texto(pg, patron, estricta, False, exhaustivo):
                encontradas.append((pg, a, b, p, mot))
        if (estricta or len(patron) >= 5) and (exhaustivo or not any(e[3] >= PUNTAJE_EXACTO for e in encontradas)):
            for pg in indice.paginas:
                for a, b, p, mot in _buscar_texto(pg, patron, estricta, True):
                    encontradas.append((pg, a, b, p, mot))

    # se coloca cada candidato (cajas, confianza) ANTES de elegir entre caminos que dieron la misma zona
    encontradas.sort(key=lambda e: (-e[3], e[0].pagina.indice, e[1]))
    cand = []
    for pg, a, b, p, mot in encontradas[:max(80, max_coincidencias) if exhaustivo else 80]:
        c = _coincidencia(pg, a, b, p, mot)
        # un dígito o una letra distinta con el OCR SEGURO de lo que leyó no es un error de OCR: es otro valor
        if c.motivo in ("digito_distinto", "difuso") and (c.confianza_ocr is None or c.confianza_ocr >= conf_segura):
            c.puntaje = min(c.puntaje, 0.6)
        cand.append((pg, a, b, c))
    cand.sort(key=lambda e: (-e[3].puntaje, e[3].pagina, e[1]))
    finales = []
    for e in cand:
        if any(f[0] is e[0] and e[1] < f[2] and f[1] < e[2] for f in finales):
            continue                                       # misma zona hallada por dos caminos: gana la de más puntaje
        finales.append(e)
    colocadas = [e[3] for e in finales]
    n_exactas = sum(1 for c in colocadas if c.puntaje >= PUNTAJE_EXACTO)
    sobre = [c for c in colocadas if c.puntaje >= umbral][:max(max_coincidencias, 1)]
    if sobre:
        top = sobre[0].puntaje
        estado = "exacto" if top >= PUNTAJE_EXACTO else "aproximado"
        return Anclaje(valor=s, tipo=tipo, estado=estado, puntaje=top, coincidencias=sobre, n_exactas=n_exactas,
                       ambiguo=n_exactas > 1 or corto)
    mejor = colocadas[0] if colocadas else None
    return Anclaje(valor=s, tipo=tipo, estado="ausente", puntaje=mejor.puntaje if mejor else 0.0, mejor=mejor)


def aplanar_extraccion(extraccion, prefijo: str = "") -> list[tuple[str, object]]:
    """JSON de extracción (dicts/listas anidados) → [(ruta con puntos, valor escalar)]; omite nulos y booleanos."""
    out: list[tuple[str, object]] = []

    def rec(x, ruta: str, nivel: int) -> None:
        if nivel > 32:
            raise ValueError("la extracción está anidada a más de 32 niveles")
        if isinstance(x, dict):
            for k, v in x.items():
                rec(v, f"{ruta}.{k}" if ruta else str(k), nivel + 1)
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                rec(v, f"{ruta}[{i}]", nivel + 1)
        elif x is None or isinstance(x, bool):
            return
        else:
            out.append((ruta, x))
        if len(out) > MAX_ENTRADAS_LOTE:
            raise ValueError(f"la extracción tiene más de {MAX_ENTRADAS_LOTE} valores")

    rec(extraccion, prefijo, 0)
    return out


def ubicar_lote(documento: Documento | IndiceDocumento, extraccion, *, tipos: dict | None = None,
                umbral: float = UMBRAL_DEFECTO) -> ResultadoAnclaje:
    """Ancla cada valor de un JSON de extracción (clave → valor, anidado permitido) con un solo índice.

    ``tipos``: {ruta: tipo} para forzar el tipo de alguna clave. Un valor inválido (demasiado largo, vacío)
    queda ``ausente`` con ``error`` sin tumbar el lote.
    """
    indice = indexar(documento)
    res: dict[str, Anclaje] = {}
    for ruta, valor in aplanar_extraccion(extraccion):
        try:
            res[ruta] = ubicar(indice, valor, (tipos or {}).get(ruta), umbral=umbral)
        except ValueError as exc:
            res[ruta] = Anclaje(valor=str(valor)[:80], tipo="texto", estado="ausente", puntaje=0.0, error=str(exc))
    return ResultadoAnclaje(res)


# ------------------------------------------------------------------ Documento desde el JSON canónico


def _caja_json(c) -> tuple[float, float, float, float]:
    if not isinstance(c, (list, tuple)) or len(c) != 4:
        raise ValueError("caja inválida en el JSON del documento")
    v = tuple(float(x) for x in c)
    if not all(math.isfinite(x) for x in v):
        raise ValueError("caja no finita en el JSON del documento")
    return v


def documento_desde_dict(datos: dict) -> Documento:
    """Reconstruye lo que ``ubicar`` necesita de un JSON canónico (``legere ocr --json``). Valida tipos y topes.

    Todo JSON malformado lanza ``ValueError`` (los llamadores solo capturan ese y ``OSError``).
    """
    try:
        return _documento_desde_dict(datos)
    except (TypeError, AttributeError, OverflowError, KeyError) as exc:
        raise ValueError(f"JSON del documento inválido: {type(exc).__name__}") from exc


def _documento_desde_dict(datos: dict) -> Documento:
    from legereocr import limites
    if isinstance(datos, dict) and "pages" in datos and "paginas" not in datos:   # salida de --json-keys en
        from legereocr._ingles import claves_a_espanol_json
        datos = claves_a_espanol_json(datos)
    if not isinstance(datos, dict) or not isinstance(datos.get("paginas"), list):
        raise ValueError("no es un JSON canónico de Legere (falta «paginas»)")
    limites.verificar_paginas(len(datos["paginas"]), origen="JSON del documento")
    paginas = []
    for k, p in enumerate(datos["paginas"]):
        if not isinstance(p, dict) or not isinstance(p.get("lineas"), list):
            raise ValueError(f"página {k} inválida en el JSON del documento")
        lineas = []
        for ln in p["lineas"]:
            if not isinstance(ln, dict) or not isinstance(ln.get("texto"), str):
                raise ValueError(f"línea inválida en la página {k}")
            pals = [Palabra(texto=str(w["texto"]), caja=_caja_json(w["caja"]), confianza=float(w.get("confianza", 0.0)))
                    for w in (ln.get("palabras") or []) if isinstance(w, dict) and "texto" in w and "caja" in w]
            lineas.append(Linea(texto=ln["texto"], caja=_caja_json(ln.get("caja", (0, 0, 0, 0))),
                                confianza=float(ln.get("confianza", 0.0)), palabras=pals, orden=int(ln.get("orden", -1))))
        t = p.get("transformacion") or {}
        tr = Transformacion(rotacion=int(t.get("rotacion", 0)), deskew_grados=float(t.get("deskew_grados", 0.0)),
                            escala=float(t.get("escala", 1.0)), invertible=bool(t.get("invertible", True)))
        diag = p.get("diagnostico") if isinstance(p.get("diagnostico"), dict) else {}
        paginas.append(Pagina(indice=int(p.get("indice", k)), ancho=int(p.get("ancho", 0)), alto=int(p.get("alto", 0)),
                              lineas=lineas, transformacion=tr, origen_texto=str(p.get("origen_texto", "ocr")),
                              diagnostico=diag))
    return Documento(paginas=paginas, ruta=str(datos.get("ruta", "")), version_pipeline=str(datos.get("version_pipeline", "")),
                     diagnostico=datos.get("diagnostico") if isinstance(datos.get("diagnostico"), dict) else {})


def cargar_documento_json(ruta) -> Documento:
    """Lee un JSON canónico de disco con el tope de bytes de ``limites``."""
    from pathlib import Path
    from legereocr import limites
    r = Path(ruta)
    limites.verificar_bytes(r.stat().st_size, origen="JSON del documento")
    return documento_desde_dict(json.loads(r.read_text(encoding="utf-8")))

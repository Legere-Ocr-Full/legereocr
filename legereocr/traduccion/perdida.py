"""Salvaguarda contra la pérdida silenciosa: palabras de contenido de la fuente sin contraparte en la traducción.

El modelo a veces suelta un tramo («del mes de marzo») sin que ninguna cifra protegida cambie. Aquí se comprueban
las palabras de contenido que se verifican SIN modelo: meses, días de la semana y números escritos con letra
(es <-> en). Cada una debe reaparecer (como su equivalente, o como su cifra) en la traducción. También se marca
una razón de longitud fuera de banda. Es solo una señal: decide el traductor (otra hipótesis, o aviso).
"""
from __future__ import annotations

import re
import unicodedata

_RX_PALABRA = re.compile(r"[^\W\d_]+")

_MESES_ES = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
             "octubre", "noviembre", "diciembre")
_MESES_EN = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
             "november", "december")
_DIAS_ES = ("lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo")
_DIAS_EN = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

_NUM_ES = {"tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10,
           "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15, "dieciseis": 16, "diecisiete": 17,
           "dieciocho": 18, "diecinueve": 19, "veinte": 20, "treinta": 30, "cuarenta": 40, "cincuenta": 50,
           "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90, "cien": 100, "ciento": 100}
_NUM_EN = {"three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
           "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
           "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
           "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100}

# ordinales ingleses: solo como contraparte («los quince días» -> «the fifteenth day»), nunca como fuente
_ORD_EN = {"third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
           "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
           "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20,
           "thirtieth": 30, "fortieth": 40, "fiftieth": 50, "hundredth": 100}

BANDA_LONGITUD = (0.45, 2.4)        # palabras de la salida / palabras de la fuente, para fuentes de 6+ palabras
MIN_PALABRAS_BANDA = 6


def _plano(palabra: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", palabra.lower()) if unicodedata.category(c) != "Mn")


def _tablas(origen: str, destino: bool = False):
    es = origen == "es"
    meses = {m: i for i, m in enumerate(_MESES_ES if es else _MESES_EN)}
    if es:
        meses["setiembre"] = 8
    dias = {d: i for i, d in enumerate(_DIAS_ES if es else _DIAS_EN)}
    return meses, dias, (_NUM_ES if es else ({**_NUM_EN, **_ORD_EN} if destino else _NUM_EN))


def contenido_perdido(fuente: str, salida: str, origen: str = "es", destino: str = "en") -> list[str]:
    """Palabras de contenido de ``fuente`` (meses, días, números en letra) sin contraparte en ``salida``, más
    ``"longitud"`` si la razón de palabras sale de ``BANDA_LONGITUD``. Vacío = sin sospecha."""
    if origen not in ("es", "en") or destino not in ("es", "en") or origen == destino:
        return []
    m_o, d_o, n_o = _tablas(origen)
    m_d, d_d, n_d = _tablas(destino, destino=True)
    pal_o = _RX_PALABRA.findall(fuente)
    pal_d = [_plano(p) for p in _RX_PALABRA.findall(salida)]
    cifras_d = {int(x) for x in re.findall(r"\d+", salida) if len(x) < 6}
    set_d = set(pal_d)
    faltan: list[str] = []
    for crudo in pal_o:
        p = _plano(crudo)
        # en inglés solo cuentan con mayúscula, y «may» nunca (verbo modal)
        if p in m_o and not (origen == "en" and (p == "may" or not crudo[0].isupper())):
            idx = m_o[p]
            if not any(m_d.get(w) == idx for w in set_d if w in m_d):
                faltan.append(crudo)
        elif p in d_o and not (origen == "en" and not crudo[0].isupper()):
            if not any(d_d.get(w) == d_o[p] for w in set_d if w in d_d):
                faltan.append(crudo)
        elif p in n_o:
            v = n_o[p]
            if not (v in cifras_d or any(n_d.get(w) == v for w in set_d if w in n_d)):
                faltan.append(crudo)
    if len(pal_o) >= MIN_PALABRAS_BANDA:
        r = len(pal_d) / len(pal_o)
        if not (BANDA_LONGITUD[0] <= r <= BANDA_LONGITUD[1]):
            faltan.append("longitud")
    return faltan

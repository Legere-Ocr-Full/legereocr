"""Lectura de números tal como los imprime un gráfico («1.234,5», «12,5 %», «-3», «1 500»).

Un texto como «1.500» es ambiguo (mil quinientos a la española, uno coma cinco a la inglesa): ``candidatos``
devuelve las lecturas posibles y quien calibra elige la que cuadra con el resto de marcas del eje.
"""
from __future__ import annotations

import re

_SOLO_NUMERO = re.compile(r"^-?\d[\d.,]*$")
_MILES_ESPACIO = re.compile(r"^\d{1,3}( \d{3})+([.,]\d+)?$")


def _limpiar(texto: str) -> str | None:
    t = texto.strip().replace("−", "-").replace("–", "-").replace("—", "-")
    t = re.sub(r"[\s\-_|:;]+$", "", t)                 # la marca del eje que el OCR leyó como «100 -»
    t = re.sub(r"^[\$€£]\s*", "", t)
    t = re.sub(r"\s*(%|[€\$£])$", "", t)
    if _MILES_ESPACIO.match(t):
        t = t.replace(" ", "")
    t = t.replace(" ", "")
    return t if _SOLO_NUMERO.match(t) else None


def estilo_de(textos) -> str:
    """Convención de miles/decimales que usan los números de un gráfico: ``"es"`` (1.234,5) o ``"en"`` (1,234.5).
    Evidencia: «1,000» con coma y tres dígitos o «1,234.5» es inglesa; una coma con 1-2 decimales, «1.234,5» o
    «1.234.567» es española. Sin evidencia: ``"es"`` (un «7.000» se lee como siete mil)."""
    es = en = 0
    for t in textos:
        c = _limpiar(str(t))
        if c is None:
            continue
        c = c.lstrip("-")
        if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", c) and "," in c:
            en += 1
        elif re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?", c) and (c.count(".") >= 2 or "," in c):
            es += 1
        elif re.fullmatch(r"\d+,\d{1,2}", c):
            es += 1
        elif re.fullmatch(r"[1-9]\d{0,2}\.\d{3}", c):
            es += 0.4                  # indicio débil: tres decimales exactos casi siempre son miles
    return "en" if en > es else "es"


def candidatos(texto: str, estilo: str | None = None) -> list[float]:
    """Lecturas numéricas posibles del texto (vacía si no es un número). Con ``estilo`` ("es"/"en") se resuelve
    la ambigüedad de «1.500»/«1,500»; sin él se devuelven las dos lecturas."""
    t = _limpiar(texto)
    if t is None:
        return []
    signo = -1.0 if t.startswith("-") else 1.0
    t = t.lstrip("-")
    if not t[0].isdigit() or t[-1] in ".,":
        return []
    res: list[float] = []
    nc, npunto = t.count(","), t.count(".")
    try:
        if nc and npunto:
            dec = "," if t.rfind(",") > t.rfind(".") else "."
            mil = "." if dec == "," else ","
            if t.count(dec) == 1:
                res = [float(t.replace(mil, "").replace(dec, "."))]
        elif nc or npunto:
            sep = "," if nc else "."
            partes = t.split(sep)
            cola = partes[-1]
            if len(partes) > 2:
                if all(len(p) == 3 for p in partes[1:]):
                    res = [float("".join(partes))]                       # 1.234.567
                elif sep == "." and all(len(p) == 3 for p in partes[1:-1]):
                    res = [float("".join(partes[:-1]) + "." + cola)]     # 8.176.2: el OCR cambió la coma por punto
            elif len(cola) == 3 and partes[0] not in ("0", "00"):
                miles, dec = float("".join(partes)), float(partes[0] + "." + cola)
                if estilo is None:
                    res = [miles, dec]
                elif (estilo == "es") == (sep == "."):
                    res = [miles]                    # es+punto o en+coma: separador de miles
                else:
                    res = [dec]
            else:
                res = [float(partes[0] + "." + cola)]
        else:
            res = [float(t)]
    except ValueError:
        return []
    out = [signo * v for v in res]
    if signo < 0:
        out += [-v for v in out]       # un guion delante puede ser basura del OCR: también la lectura sin signo
    return out


def es_numero(texto: str) -> bool:
    return bool(candidatos(texto))

"""Puerta de ANCLAJE de la lectura del modelo (opt-in): ¿lo que el modelo leyó está impreso en la imagen?

PP-Chart2Table devuelve SIEMPRE una tabla, también para una foto o un párrafo. En un gráfico real casi todas las
etiquetas que emite (categorías, series) están impresas y el OCR del propio recorte las ve; en una imagen que no es
un gráfico, el modelo las inventa o las toma de otro lado. La puerta mide qué fracción de las etiquetas aparece en
ese OCR (coincidencia difusa; números y años normalizados). Sin dependencias nuevas (``difflib``).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

from .chart2table import Celda, parsear_numero

_NUM = re.compile(r"-?\d[\d.,]*")


def normalizar(s: str) -> str:
    """Minúsculas, sin acentos ni signos ni espacios: solo letras y dígitos."""
    t = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in t if c.isalnum())


def numeros_de(textos: list[str]) -> set[float]:
    out: set[float] = set()
    for t in textos:
        for m in _NUM.findall(t):
            v = parsear_numero(m)
            if v is not None:
                out.add(v)
            if "," in m and "." not in m:     # «2,000» es un decimal a la española y un millar a la inglesa
                try:
                    out.add(float(m.replace(",", "")))
                except ValueError:
                    pass
    return out


_ANIO_OCR = re.compile(r"(?<!\d)\d{4}(?!\d)")


def anios_de(textos: list[str]) -> set[str]:
    """Números de exactamente 4 dígitos que el OCR leyó (candidatos a año del eje)."""
    return {m.group(0) for t in textos for m in _ANIO_OCR.finditer(t)}


def contar_numeros(textos: list[str]) -> int:
    """Cuántos números DISTINTOS imprimió el recorte (marcas de eje, rótulos de datos, porcentajes)."""
    return len({re.sub(r"[.,]", "", m) for t in textos for m in _NUM.findall(t)})


def _a_un_digito(y: str, candidatos: set[str]) -> bool:
    return any(len(c) == len(y) and sum(p != q for p, q in zip(y, c)) <= 1 for c in candidatos)


def etiquetas_de(celdas: list[Celda]) -> list[str]:
    """Etiquetas únicas que emitió el modelo: categorías y series (no los valores)."""
    vistas: dict[str, None] = {}
    for c in celdas:
        for e in (c.categoria, c.serie):
            if e and e.strip():
                vistas.setdefault(e.strip())
    return list(vistas)


MAX_LINEA_DIFUSA = 160          # caracteres: una línea más larga solo se compara de forma exacta (costo acotado)
MAX_COMPARACIONES = 40_000      # ventanas difusas por lectura; agotadas, solo coincidencia exacta (entrada hostil)


def _aproximada(n: str, linea: str, minimo: float, presupuesto: list[int]) -> bool:
    """¿``n`` aparece en ``linea`` con un error pequeño? (ventanas de largo n-1..n+1)"""
    if n in linea:
        return True
    if len(n) < 4 or len(linea) > MAX_LINEA_DIFUSA:
        return False
    for ancho in (len(n), len(n) - 1, len(n) + 1):
        for i in range(0, len(linea) - ancho + 1):
            if presupuesto[0] <= 0:
                return False
            presupuesto[0] -= 1
            if SequenceMatcher(None, n, linea[i:i + ancho]).ratio() >= minimo:
                return True
    return False


def esta_anclada(etiqueta: str, lineas_norm: list[str], numeros: set[float], minimo: float = 0.8,
                 presupuesto: list[int] | None = None, anios_ocr: set[str] | None = None) -> bool | None:
    """``True``/``False``; ``None`` si la etiqueta no tiene letras ni dígitos (no cuenta).
    ``anios_ocr`` (opcional): un año de 4 dígitos también ancla si el OCR trae uno a un dígito de diferencia."""
    v = parsear_numero(etiqueta)
    if v is not None:
        if v in numeros:
            return True
        if anios_ocr is not None and v == int(v) and 1000 <= v <= 9999:
            return _a_un_digito(str(int(v)), anios_ocr)
        return False
    n = normalizar(etiqueta)
    if not n:
        return None
    if presupuesto is None:
        presupuesto = [MAX_COMPARACIONES]
    return any(_aproximada(n, ln, minimo, presupuesto) for ln in lineas_norm)


@dataclass
class Anclaje:
    n_etiquetas: int
    n_ancladas: int
    fraccion: float          # 1.0 si no hay etiquetas que medir
    no_ancladas: list[str]
    n_lineas: int = 0        # líneas del OCR del recorte
    palabras_mediana: float = 0.0   # mediana de palabras por línea OCR: >> 1 es prosa, no rótulos de un gráfico
    n_numeros: int = 0       # números distintos que imprimió el recorte (OCR)
    n_valores: int = 0       # valores distintos que emitió el modelo
    valores_ancla: float = 1.0      # fracción de esos valores que el OCR también trae impresos


def _valor_impreso(v: float, nums: set[float]) -> bool:
    return v in nums or round(v) in nums or (abs(v) < 1 and round(v * 100) in nums)


def medir_anclaje(celdas: list[Celda], textos_ocr: list[str], minimo: float = 0.8, *,
                  tolerancia_anios: bool = False, textos_extra: list[str] | None = None) -> Anclaje:
    """``textos_extra``: otra lectura del OCR del mismo recorte (p. ej. ampliada ×2); una etiqueta ancla si CUALQUIERA
    de las dos la trae. La prosa se mide solo con ``textos_ocr``."""
    todos = list(textos_ocr) + list(textos_extra or [])
    lineas = [normalizar(t) for t in todos]
    lineas = [ln for ln in lineas if ln]
    nums = numeros_de(todos)
    anios = anios_de(todos) if tolerancia_anios else None
    presupuesto = [MAX_COMPARACIONES]
    n = ok = 0
    mal: list[str] = []
    for e in etiquetas_de(celdas):
        r = esta_anclada(e, lineas, nums, minimo, presupuesto, anios)
        if r is None:
            continue
        n += 1
        if r:
            ok += 1
        else:
            mal.append(e)
    valores = {round(c.valor, 6) for c in celdas if c.valor is not None}
    v_ok = sum(1 for v in valores if _valor_impreso(v, nums))
    pal = sorted(len(t.split()) for t in textos_ocr if t.strip())
    mediana = (pal[len(pal) // 2] if len(pal) % 2 else (pal[len(pal) // 2 - 1] + pal[len(pal) // 2]) / 2) if pal else 0.0
    return Anclaje(n, ok, ok / n if n else 1.0, mal, len(pal), float(mediana), contar_numeros(todos), len(valores),
                   v_ok / len(valores) if valores else 1.0)


@dataclass(frozen=True)
class Regla:
    """Condiciones para creer la lectura del modelo (ver ``RESULTADOS-g4-puerta-oct22.md``)."""
    umbral: float = 0.5          # fracción mínima de etiquetas ancladas en el OCR del recorte
    min_etiquetas: int = 3       # menos etiquetas distintas no bastan para fiarse de un gráfico
    max_palabras: float = 3.0    # mediana de palabras por línea OCR por encima de la cual es prosa
    lado_min: int = 64           # px del lado menor por debajo del cual no se llama al modelo
    min_numeros: int = 3         # números distintos impresos en el recorte: un gráfico trae marcas de eje o rótulos; un diagrama no
    min_valores: float = 0.0     # fracción mínima de los valores del modelo que el OCR también trae (0 = no se exige)
    tolerancia_anios: bool = True  # un año de 4 dígitos ancla con un dígito de diferencia contra el OCR
    ampliar_lado: int = 0        # SOLO para el arnés de benchmark/graficos/puerta2 (H3, OCR ×2, refutada): la biblioteca no reintenta


def juzgar(a: Anclaje, regla: Regla) -> str:
    """"" si la lectura pasa la puerta; si no, el motivo (texto para ``Grafico.avisos``)."""
    if a.palabras_mediana > regla.max_palabras:
        return f"el texto del recorte es prosa (mediana {a.palabras_mediana:g} palabras por línea)"
    if a.n_etiquetas < regla.min_etiquetas:
        return f"solo {a.n_etiquetas} etiqueta(s) distinta(s) (mínimo {regla.min_etiquetas})"
    if a.fraccion < regla.umbral:
        return f"solo {a.n_ancladas}/{a.n_etiquetas} etiquetas impresas en el recorte (mínimo {regla.umbral:.0%})"
    if a.n_numeros < regla.min_numeros:
        return f"solo {a.n_numeros} número(s) impreso(s) en el recorte (mínimo {regla.min_numeros})"
    if regla.min_valores > 0 and a.valores_ancla < regla.min_valores:
        return f"solo {a.valores_ancla:.0%} de los valores están impresos en el recorte (mínimo {regla.min_valores:.0%})"
    return ""

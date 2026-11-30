"""Leyenda: muestras de color (rectángulos pequeños con un texto al lado) emparejadas con su texto OCR."""
from __future__ import annotations

from dataclasses import dataclass

from .etiquetas import Etiqueta
from .formas import Rect
from .numeros import es_numero


@dataclass
class Entrada:
    muestra: Rect
    etiqueta: Etiqueta

    @property
    def color(self) -> int:
        return self.muestra.color


def _texto_a_la_derecha(r: Rect, etqs: list[Etiqueta]) -> Etiqueta | None:
    corto = min(r.ancho, r.alto)
    mejor, dmejor = None, 1e9
    for e in etqs:
        hueco = e.x0 - r.x1
        if hueco < -3 or hueco > 2.6 * max(corto, e.alto) + 8:
            continue
        if abs(e.cy - r.cy) > 0.75 * max(corto, e.alto):
            continue
        if hueco < dmejor:
            mejor, dmejor = e, hueco
    return mejor


def separar_muestras(rects: list[Rect], etqs: list[Etiqueta]) -> tuple[list[Entrada], list[Rect]]:
    """(entradas de leyenda, rectángulos restantes). Una muestra es pequeña, no muy alargada y tiene texto a su
    derecha (un número pegado a una barra corta NO la vuelve muestra: exige que la muestra sea chica)."""
    entradas: list[Entrada] = []
    resto: list[Rect] = []
    for r in rects:
        largo, corto = max(r.ancho, r.alto), min(r.ancho, r.alto)
        e = _texto_a_la_derecha(r, etqs) if largo <= 4.2 * corto else None
        if e is not None and largo <= 3.6 * max(e.alto, 8):
            if not es_numero(e.texto) or largo <= 2.4 * max(e.alto, 8):
                entradas.append(Entrada(r, e))
                continue
        resto.append(r)
    entradas.sort(key=lambda en: (round(en.muestra.cy / 6), en.muestra.cx))
    return entradas, resto

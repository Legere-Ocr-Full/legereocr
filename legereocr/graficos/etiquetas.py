"""Etiquetas de texto (marcas de eje, categorías, leyenda, valores) a partir de las líneas del OCR."""
from __future__ import annotations

import re
from dataclasses import dataclass

_NUM = re.compile(r"^[-−]?\d[\d.,]*%?$")


@dataclass
class Etiqueta:
    texto: str
    x0: float
    y0: float
    x1: float
    y1: float
    estilo: str = "es"          # convención numérica del gráfico (la fija el lector)

    @property
    def valores(self) -> list[float]:
        from .numeros import candidatos
        return candidatos(self.texto, self.estilo)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def alto(self) -> float:
        return self.y1 - self.y0

    @property
    def ancho(self) -> float:
        return self.x1 - self.x0


_GRUPO_MILES = re.compile(r"^\d{3}([.,]\d+)?%?$")
_ANTES_MILES = re.compile(r"^[-+$€]?\d{1,3}$")


def _es_miles(previo: str, siguiente: str) -> bool:
    """«10» seguido de «000»: un número con espacio de miles, no dos etiquetas."""
    return bool(_ANTES_MILES.match(previo) and _GRUPO_MILES.match(siguiente))


def etiquetas_de(lineas, hueco: float = 0.9) -> list[Etiqueta]:
    """Una etiqueta por línea del OCR; una línea con un hueco entre palabras mayor que ``hueco`` x alto se parte
    (el OCR junta «Enero Febrero Marzo» de un eje en una sola línea). Acepta objetos con ``texto``, ``caja`` y
    ``palabras`` opcional (``Linea``) o dicts con las mismas claves."""
    def g(o, k, d=None):
        return o.get(k, d) if isinstance(o, dict) else getattr(o, k, d)

    out: list[Etiqueta] = []
    for ln in lineas:
        texto, caja = str(g(ln, "texto", "")).strip(), g(ln, "caja")
        if not texto or caja is None:
            continue
        x0, y0, x1, y1 = (float(c) for c in caja)
        pals = [p for p in (g(ln, "palabras") or []) if str(g(p, "texto", "")).strip() and g(p, "caja") is not None]
        if len(pals) >= 2:
            cajas = [[float(c) for c in g(p, "caja")] for p in pals]
            orden = sorted(range(len(pals)), key=lambda i: cajas[i][0])
            h = max(1.0, y1 - y0)
            grupo = [orden[0]]
            grupos = []
            for i in orden[1:]:
                if cajas[i][0] - cajas[grupo[-1]][2] > hueco * h and not (
                        cajas[i][0] - cajas[grupo[-1]][2] <= 2.0 * h
                        and _es_miles(str(g(pals[grupo[-1]], "texto")).strip(), str(g(pals[i], "texto")).strip())):
                    grupos.append(grupo)
                    grupo = [i]
                else:
                    grupo.append(i)
            grupos.append(grupo)
            if len(grupos) > 1:
                for gr in grupos:
                    bb = [cajas[i] for i in gr]
                    out.append(Etiqueta(" ".join(str(g(pals[i], "texto")).strip() for i in gr),
                                        min(b[0] for b in bb), min(b[1] for b in bb),
                                        max(b[2] for b in bb), max(b[3] for b in bb)))
                continue
        partes = []
        for t in texto.split():
            if partes and _es_miles(partes[-1].split(" ")[-1], t):
                partes[-1] += " " + t
            else:
                partes.append(t)
        if len(partes) >= 2 and all(_NUM.match(t) for t in partes):
            # varios números en una línea sin cajas de palabra: reparte la caja según el largo de cada uno
            total = sum(len(t) for t in partes) + (len(partes) - 1)
            pos = x0
            for t in partes:
                ancho = (x1 - x0) * len(t) / total
                out.append(Etiqueta(t, pos, y0, pos + ancho, y1))
                pos += ancho + (x1 - x0) / total
            continue
        out.append(Etiqueta(texto, x0, y0, x1, y1))
    return out

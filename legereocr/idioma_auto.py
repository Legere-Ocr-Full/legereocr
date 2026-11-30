"""Idioma automático por página (escritura CJK): compuerta barata + verificador.

El reconocedor por defecto es latino: una página china sale basura (CER ~1.0). Tras la PRIMERA pasada latina, sin
re-inferir nada, una compuerta mira las líneas ya leídas (confianza); si dispara, el reconocedor CJK lee unas pocas
cajas y, solo si su puntaje (confianza x largo) gana por margen, la página entera se re-procesa como ``zh``.
Una página latina jamás cambia: el verificador solo LEE, y si pierde (o falla) se conserva la primera pasada.

``LEGERE_IDIOMA_AUTO=0`` lo apaga; ``=1`` lo fuerza.
"""
from __future__ import annotations
from . import _entorno

import os

# Valores fijados con E0 (benchmark/idiomas/RESULTADOS-idioma-auto-oct21.md).
UMBRAL_CAR_PROPORCION = 1.40  # compuerta: caracteres por proporción de caja, por debajo (1.20 hasta oct-21; ver textofor2)
MAX_CAJAS = 8                 # el verificador lee las N cajas más anchas
MARGEN = 1.5                  # el puntaje CJK debe superar al latino por este factor
PISO_PUNTAJE = 20.0           # y por al menos esto en valor absoluto (confianza x caracteres)
MIN_LINEAS = 1


def activo() -> bool:
    return _entorno.booleano("LEGERE_IDIOMA_AUTO", True)


def car_por_proporcion(lineas) -> float | None:
    """Caracteres leídos por unidad de proporción (ancho/alto) de caja.

    El latín emite ~2.5 caracteres por cada alto de caja de ancho; un ideograma ocupa un cuadrado (~1 por alto) y el rec
    latino, al leerlo, emite pocos o ninguno: el cociente cae muy por debajo.
    """
    util = [ln for ln in lineas if ln.caja[2] - ln.caja[0] > 4 and ln.caja[3] - ln.caja[1] > 0]
    if len(util) < MIN_LINEAS:
        return None
    proporcion = sum((ln.caja[2] - ln.caja[0]) / (ln.caja[3] - ln.caja[1]) for ln in util)
    return sum(len((ln.texto or "").strip()) for ln in util) / max(proporcion, 1e-9)


def dispara(lineas) -> bool:
    """Compuerta: la primera pasada latina emitió muy pocos caracteres para el ancho de sus cajas."""
    c = car_por_proporcion(lineas)
    return c is not None and c < UMBRAL_CAR_PROPORCION


def cajas_a_verificar(lineas) -> list:
    """Las ``MAX_CAJAS`` líneas más anchas (y altas >= 5 px) de la primera pasada."""
    util = [ln for ln in lineas if ln.caja[2] - ln.caja[0] > 4 and ln.caja[3] - ln.caja[1] >= 5]
    util.sort(key=lambda ln: -(ln.caja[2] - ln.caja[0]))
    return util[:MAX_CAJAS]


def puntaje(textos_y_confianzas) -> float:
    return float(sum(c * len((t or "").strip()) for t, c in textos_y_confianzas))


def _es_cjk(c: str) -> bool:
    o = ord(c)
    return (0x3000 <= o <= 0x30FF or 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF
            or 0xF900 <= o <= 0xFAFF or 0xFF00 <= o <= 0xFFEF or 0x20000 <= o <= 0x2FA1F)


def puntaje_cjk(textos_y_confianzas) -> float:
    """Puntaje de la lectura CJK contando SOLO los caracteres de escritura CJK (ideogramas, kana, puntuación CJK).

    El rec CJK lee cirílico, griego o hebreo como letras latinas parecidas, con confianza alta: su puntaje total
    ganaba el verificador y la página se re-procesaba como ``zh`` con texto inventado. Exigir ``PISO_PUNTAJE`` de
    ESTE puntaje lo evita sin recortar el puntaje total que se compara con el latino (los formularios CJK llenos de
    cifras y latín siguen detectándose).
    """
    return float(sum(c * sum(1 for ch in (t or "") if _es_cjk(ch)) for t, c in textos_y_confianzas))


def gana_cjk(lat: float, cjk: float, cjk_escritura: float | None = None) -> bool:
    """El puntaje CJK supera al latino por ``MARGEN`` y el rec CJK leyó escritura CJK de verdad (``puntaje_cjk`` >= piso).

    ``cjk_escritura`` None = sin ese requisito (compatibilidad).
    """
    if cjk_escritura is not None and cjk_escritura < PISO_PUNTAJE:
        return False
    return cjk >= PISO_PUNTAJE and cjk > lat * MARGEN

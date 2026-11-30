"""Negrita y cursiva por palabra para el Markdown (títulos por estilo), sin la familia serif/sans.

Usa los mismos estimadores que el Word y el PDF transcrito (``salidas.tipografia``), pero:

* no calcula la familia (el Markdown no la usa: ahorra la regresión de remates);
* mide a resolución completa: reducir la página a 1600 px (0.12 s) cambió demasiado la negrita medida
  (de 192 líneas enteras en negrita, 100 coincidían y 64 eran nuevas), porque el trazo se mide en píxeles.

El resultado es ``{caja de palabra (redondeada a 0.1): (negrita, cursiva)}`` con las cajas del ANÁLISIS (no las reducidas),
y se pasa a ``OpcionesMd(estilos=...)``. Nunca falla: ante cualquier problema devuelve ``{}``.
"""
from __future__ import annotations

from statistics import median


def _clave(caja) -> tuple:
    return tuple(round(float(v), 1) for v in caja)


def _medidor_trazo(imagen, mascara, tam_ref: float):
    """``tipografia.Medidor`` que no mide la cursiva: ``inclinacion`` da ``None``.

    Hereda los mapas del ``Medidor`` (por franjas de renglones) en vez de copiarlos: una copia de sus internos se
    quedó vieja cuando cambiaron y la excepción, tragada, dejaba el Markdown sin negritas."""
    from legereocr.salidas import tipografia

    class _MedidorTrazo(tipografia.Medidor):
        def inclinacion(self, caja):
            return None

        def inclinacion_texto(self, caja, texto, mono=False):
            return None, 0.0

    return _MedidorTrazo(imagen, mascara, tam_ref=tam_ref)


def estilos_de_pagina(pagina, imagen, cursiva: bool = False) -> dict:
    """Estilos por palabra de ``pagina`` medidos sobre ``imagen`` (BGR o gris, la imagen corregida de la página).

    Con ``cursiva=False`` (lo que usa el Markdown por defecto) solo se mide el trazo: sin los mapas de gradientes."""
    try:
        return _estilos(pagina, imagen, cursiva)
    except Exception:  # noqa: BLE001 - la tipografía es un extra: nunca tumba el Markdown
        return {}


def _estilos(pagina, imagen, cursiva: bool) -> dict:
    import cv2

    from legereocr.salidas import tipografia
    from legereocr.salidas.maqueta import _es_monoespaciada, _fragmentos, _rellenar_em, _suavizar_em, _tinta

    if imagen is None or not tipografia.activa():
        return {}
    if tuple(imagen.shape[:2]) != (pagina.alto, pagina.ancho):
        imagen = cv2.resize(imagen, (pagina.ancho, pagina.alto), interpolation=cv2.INTER_AREA)
    mono = _es_monoespaciada(pagina, imagen)
    b = _tinta(imagen)
    frags = _fragmentos(pagina, [], b, 0.36, frozenset(), (), mono)
    if not frags:
        return {}
    em0 = median(f.em for f in frags)
    frags = [f for f in frags if not (f.em < 0.55 * em0 and len(f.texto.replace(" ", "")) <= 8)]
    _rellenar_em(frags)
    _suavizar_em(frags)
    tam_ref = median(f.em for f in frags)
    medidor = tipografia.Medidor(imagen, b, tam_ref=tam_ref) if cursiva else _medidor_trazo(imagen, b, tam_ref)
    tipografia.marcar(frags, medidor)
    estilos = {}
    for f in frags:
        for (t, caja), n, c in zip(f.palabras, f.negrita, f.cursiva):
            if n or c:
                estilos[_clave(caja)] = (bool(n), bool(c))
    return estilos

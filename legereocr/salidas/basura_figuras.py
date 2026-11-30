"""Texto que el OCR inventa sobre un dibujo: rayados, sombreados y manchas leídos como letras.

Una línea del OCR que cae en una región de figura del layout (imagen, gráfico, sello) y es dudosa no se escribe como texto
—saldría «NOTNETENNELELILELIOCE» en letra grande sobre el motor dibujado— sino como recorte de la imagen con la lectura de
texto alternativo (lo que el Word ya hace con las líneas dudosas de una página manuscrita). Sin diccionario ni dominio.
Dudosa es: la que el pipeline ya marcó dudosa, o confianza < ``CONF_DUDOSA_FIGURA``, o texto de letras improbable (rachas sin
vocal, repeticiones tipo ``ELELIL``) con confianza < 0.9, o tinta que no es letra (caja casi en blanco o una sola mancha con
símbolos). ``LEGERE_BASURA_FIGURA=0`` lo apaga, ``1`` lo enciende; sin variable manda ``_DEFECTO``.
En Markdown no hay recorte: omitir la línea pierde el rótulo que el OCR leyó a medias (verificación del 27-oct: «£432», «1 895.9» en infografías y gráficos), así que ahí es opt-in con ``LEGERE_BASURA_FIGURA_MD=1``.
"""
from __future__ import annotations

import os
import re
import unicodedata

_DEFECTO = True
_DEFECTO_MD = False
CONF_DUDOSA_FIGURA = 0.60
_CONF_MAX_IMPROBABLE = 0.90
_TINTA_BLANCA = 0.012
_VOCALES = "aeiouáéíóúüy"


def _bandera(nombre: str, defecto: bool) -> bool:
    v = os.environ.get(nombre, "").strip().lower()
    if v in ("0", "false", "no", "off"):
        return False
    if v in ("1", "true", "si", "on"):
        return True
    return defecto


def basura_figura_activa() -> bool:
    return _bandera("LEGERE_BASURA_FIGURA", _DEFECTO)


def basura_figura_md_activa() -> bool:
    return basura_figura_activa() and _bandera("LEGERE_BASURA_FIGURA_MD", _DEFECTO_MD)


def _latina(ch: str) -> bool:
    return ch.isascii() or "LATIN" in unicodedata.name(ch, "")


def racha_improbable(texto: str) -> bool:
    """Letras que no parecen lenguaje: vocales imposibles, rachas largas sin vocal o repeticiones periódicas.
    Solo para escritura latina: el cirílico, el griego, el CJK o el árabe no tienen estas vocales y no son basura."""
    letras = "".join(ch for ch in texto if ch.isalpha()).casefold()
    n = len(letras)
    if n < 6 or n < 0.8 * len("".join(texto.split())):         # solo texto de letras: una fórmula con cifras y signos no es lenguaje
        return False
    if not all(_latina(ch) for ch in letras):
        return False
    voc = sum(ch in _VOCALES for ch in letras) / n
    if voc < 0.15 or voc > 0.75:
        return True
    palabras = [w.casefold() for w in re.findall(r"[^\W\d_]+", texto)]
    # por palabra, sin unir palabras; 8 deja pasar los compuestos alemanes («Durchschnitt» tiene 7 seguidas)
    if any(re.search(r"[^aeiouáéíóúüy\W\d_]{8,}", w) for w in palabras):
        return True
    return any(re.search(r"(..+?)\1{2,}", w) for w in palabras)


def _tinta(gris, caja, lado: int):
    """``(fracción de tinta, manchas)`` en la caja; ``None`` si es vacía."""
    import cv2
    import numpy as np

    x0, y0, x1, y1 = (int(v) for v in caja)
    r = gris[max(0, y0):max(0, y1) + 1, max(0, x0):max(0, x1) + 1]
    if r.size < 4:
        return None
    fondo = float(np.median(r))
    mascara = np.abs(r.astype(np.float32) - fondo) > 25          # tinta oscura sobre claro o clara sobre oscuro; 25 incluye el texto pálido
    _, _, st, _ = cv2.connectedComponentsWithStats(mascara.astype(np.uint8), connectivity=8)
    area_min = max(3, int(3 * (lado / 1025.0) ** 2))
    return float(mascara.mean()), int(sum(1 for s in st[1:] if s[4] >= area_min))


def _no_es_letra(tinta, texto: str) -> bool:
    if tinta is None:
        return False
    frac, manchas = tinta
    if frac < _TINTA_BLANCA and manchas <= 1:
        return True
    return manchas == 1 and len(texto.strip()) <= 2 and not any(ch.isalnum() for ch in texto)


def _dentro(caja, region) -> bool:
    cx, cy = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def lineas_de_basura(pagina, imagen, regiones, cajas_excluir=(), figuras_previas=()) -> list:
    """Líneas de ``pagina`` que son tinta de dibujo leída como texto. ``regiones``: cajas de figura del layout.
    Sin ``imagen`` (Markdown) no se mide la tinta: solo confianza y texto improbable."""
    from legereocr.post.confianza import lineas_confiables

    if not regiones:
        return []
    firmes = {id(ln) for ln in lineas_confiables(pagina)}
    gris = None
    lado = max(imagen.shape[:2]) if imagen is not None else 0
    out = []
    for ln in pagina.lineas:
        texto = ln.texto.strip()
        if not texto or not any(_dentro(ln.caja, r) for r in regiones):
            continue
        if any(_dentro(ln.caja, t) for t in cajas_excluir) or any(_dentro(ln.caja, f.caja) for f in figuras_previas):
            continue
        dudosa = id(ln) not in firmes or not ln.confianza >= CONF_DUDOSA_FIGURA
        if not dudosa and ln.confianza < _CONF_MAX_IMPROBABLE and racha_improbable(texto):
            dudosa = True
        if not dudosa and imagen is not None:
            if gris is None:
                import cv2

                gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY) if imagen.ndim == 3 else imagen
            dudosa = _no_es_letra(_tinta(gris, ln.caja, lado), texto)
        if dudosa:
            out.append(ln)
    return out

"""«¿Está firmado? ¿Tiene sello?» como dato de la página (firmas y sellos VISUALES, no digitales).

Pasa a la salida canónica (``Pagina.diagnostico["firmas_visuales"]``, que viaja en el JSON) lo que hasta
ahora solo usaba el Word: las figuras clasificadas ``firma|sello`` de ``salidas.figuras_doc`` por la forma de
la tinta, el texto de los sellos leídos (``legereocr.sellos``, opt-in) y, con la capa relacional, la figura
más cercana a cada RÓTULO de firma con un estado ``si|no|dudoso``.

Estructura (todo opcional; la página sin rótulos ni figuras no deja nada)::

    {"figuras": [{"clase": "firma", "caja": [x0, y0, x1, y1], "texto": ""}, ...],   # solo firma|sello
     "rotulos": [{"texto": "Firma:", "caja": [...], "estado": "si", "figura": 0}, ...],
     "firmado": "si"}          # resumen: si | no | dudoso (solo si hay rótulos)

Estados de un rótulo: ``si`` = hay una figura de clase firma encima o a su derecha en la misma fila;
``dudoso`` = no hay figura firma pero sí tinta sin explicar (otra figura que no es sello, o manchas) en la
zona; ``no`` = la zona está limpia. Un sello cerca del rótulo NO es una firma: no cambia el estado.

El núcleo no lleva palabras de dominio: los rótulos genéricos (``ROTULOS_GENERICOS``) son configurables
(``rotulos=`` o ``LEGERE_ROTULOS_FIRMA`` separados por ``|``) y los de un dominio entran por su atributo
opcional ``ROTULOS_FIRMA``.

Opt-in (``Legere(firmas_visuales=True)`` o ``LEGERE_FIRMAS_VISUALES=1``): cuesta el análisis de figuras por
página (ver ``docs/DISENO.md``). Un fallo nunca tumba la página.
"""
from __future__ import annotations
from . import _entorno


import logging
import os
import re
import unicodedata

import numpy as np

__all__ = ["ROTULOS_GENERICOS", "firmas_visuales_activas", "rotulos_efectivos", "anotar_pagina",
           "analizar_figuras", "estado_de_rotulos"]

_log = logging.getLogger("legereocr.firmado")

ROTULOS_GENERICOS = ("firma", "firmas", "firmado", "firmado por", "firmante", "signature", "signed",
                     "signed by", "signatory", "sign here", "firma y sello")
CLASES_REPORTADAS = ("firma", "sello")
_MAX_CHARS_ROTULO = 44          # una frase larga que menciona «firma» es prosa, no un rótulo
_MAX_ROTULOS = 40
_ARRIBA_ALTURAS = 8.0           # zona de la firma encima del rótulo, en alturas de línea
_DERECHA_FRAC = 0.35            # y a su derecha en la misma fila, como fracción del ancho de página
LADO_ANALISIS = 2000            # lado mayor (px) al que se reduce la página para buscar figuras
FUSION_SELLO = 0.35             # trozos de sello a menos de esta fracción de su tamaño se funden en uno
_MAX_LETRAS_GARABATO = 3        # una lectura de tantas letras o menos dentro de la zona de la firma puede ser rúbrica
_CONF_GARABATO = 0.60
_ALTO_TRAZO_LEIDO = 2.0         # una lectura corta tan alta como esto (en alturas del rótulo) es un trazo leído como letra
_ANCHO_TRAZO_LEIDO = 8.0        # y no más ancha que esto (en alturas del rótulo): más ancha es texto
_HUECO_TRAZO_LEIDO = 2.5        # el trazo leído termina como mucho a esta distancia (en alturas) por encima del rótulo
_TINTA_DUDOSA = 0.012           # fracción de píxeles oscuros sin explicar en la zona a partir de la cual es «dudoso»


def firmas_visuales_activas(parametro: bool = False) -> bool:
    return bool(parametro) or _entorno.booleano("LEGERE_FIRMAS_VISUALES", False)


def _norm(texto: str) -> str:
    t = unicodedata.normalize("NFD", str(texto).lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return " ".join(re.sub(r"[^\w]+", " ", t).split())


def rotulos_efectivos(extra: list[str] | None = None, dominio: str | None = None) -> list[str]:
    """Rótulos genéricos + ``LEGERE_ROTULOS_FIRMA`` + ``extra`` + los del dominio (``ROTULOS_FIRMA``)."""
    lista = list(ROTULOS_GENERICOS)
    entorno = os.environ.get("LEGERE_ROTULOS_FIRMA", "")
    lista += [r for r in entorno.split("|") if r.strip()]
    lista += [str(r) for r in (extra or []) if str(r).strip()]
    if dominio:
        from legereocr import dominios                      # perezoso: sin dominio el núcleo no lo carga
        lista += [str(r) for r in getattr(dominios.obtener(dominio), "ROTULOS_FIRMA", ()) if str(r).strip()]
    vistos, salida = set(), []
    for r in lista:
        n = _norm(r)
        if n and n not in vistos:
            vistos.add(n)
            salida.append(n)
    return salida


def _regex(rotulos: list[str]):
    alternativas = "|".join(re.escape(r) for r in sorted(rotulos, key=len, reverse=True))
    return re.compile(rf"(?:^| )(?:{alternativas})(?: |$)") if alternativas else None


def _contenida(caja, otra, frac: float = 0.6) -> bool:
    w = min(caja[2], otra[2]) - max(caja[0], otra[0])
    h = min(caja[3], otra[3]) - max(caja[1], otra[1])
    area = max(1.0, (caja[2] - caja[0]) * (caja[3] - caja[1]))
    return w > 0 and h > 0 and (w * h) / area >= frac


def _ensanchada(caja, frac: float = 0.15):
    mx, my = (caja[2] - caja[0]) * frac, (caja[3] - caja[1]) * frac
    return (caja[0] - mx, caja[1] - my, caja[2] + mx, caja[3] + my)


def _centro(caja):
    return ((caja[0] + caja[2]) / 2.0, (caja[1] + caja[3]) / 2.0)


def _dentro(punto, zona) -> bool:
    return zona[0] <= punto[0] <= zona[2] and zona[1] <= punto[1] <= zona[3]


def analizar_figuras(pagina, imagen, *, modelos_dir="modelos", perfil=None, con_layout: bool = False):
    """Figuras de la página (todas las clases, para decidir «dudoso») con el texto de los sellos leídos.

    Sin el modelo de layout por omisión: medido sobre el sintético, el layout etiqueta la firma suelta como
    «image» (queda como logo) y la forma de la tinta la clasifica mejor."""
    from legereocr.salidas.figuras_doc import figuras_de_pagina
    pag_r, img_r, k = _reducir(pagina, imagen)
    figs = figuras_de_pagina(pag_r, img_r, [], modelos_dir=modelos_dir, perfil=perfil, con_layout=con_layout,
                            entera=False)     # novena vuelta: la figura entera no cambia lo que firmado cuenta
    if k != 1.0:
        for f in figs:
            f.caja = tuple(v / k for v in f.caja)
            f.png = b""                                       # el recorte reducido no se usa y no se retiene
    figs = _fusionar_sellos(figs)
    sellos = (pagina.diagnostico or {}).get("sellos") or []
    textos = {}
    if sellos:
        from legereocr.sellos import texto_alternativo
        for i, f in enumerate(figs):
            if f.clase == "sello":
                textos[i] = texto_alternativo(sellos, f.caja).removeprefix("Sello: ")
    return figs, textos


def _reducir(pagina, imagen, lado: int = LADO_ANALISIS):
    """Copia de la página e imagen con el lado mayor a ``lado`` px (el análisis de figuras cuesta ~O(px))."""
    import cv2
    from dataclasses import replace
    h, w = imagen.shape[:2]
    k = min(1.0, lado / float(max(h, w)))
    if k >= 0.999:
        return pagina, imagen, 1.0

    def caja(c):
        return tuple(v * k for v in c)

    lineas = [replace(ln, caja=caja(ln.caja),
                      palabras=[replace(p, caja=caja(p.caja)) for p in (ln.palabras or [])])
              for ln in pagina.lineas]
    chica = cv2.resize(imagen, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
    return (replace(pagina, lineas=lineas, ancho=int(pagina.ancho * k), alto=int(pagina.alto * k),
                    diagnostico={}), chica, k)


def _cruzan(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _fusionar_sellos(figs):
    """Un sello de anillos se parte en trozos al reducir la página: se funden los trozos cercanos en uno solo
    y se absorben las figuras sueltas (logo, gráfico) cuyo centro cae en él."""
    from dataclasses import replace
    grupos = [[f] for f in figs if f.clase == "sello"]
    if not grupos:
        return figs

    def caja_g(g):
        return (min(f.caja[0] for f in g), min(f.caja[1] for f in g),
                max(f.caja[2] for f in g), max(f.caja[3] for f in g))

    def holgada(g):
        c = caja_g(g)
        m = FUSION_SELLO * max(c[2] - c[0], c[3] - c[1])
        return (c[0] - m, c[1] - m, c[2] + m, c[3] + m)

    cambio = True
    while cambio:
        cambio = False
        for i in range(len(grupos)):
            for j in range(i + 1, len(grupos)):
                if _cruzan(holgada(grupos[i]), holgada(grupos[j])):
                    grupos[i] += grupos.pop(j)
                    cambio = True
                    break
            if cambio:
                break
    salida, absorbidas = [], set()
    for g in grupos:
        c = caja_g(g)
        for i, f in enumerate(figs):
            if f.clase not in ("sello", "firma") and _dentro(_centro(f.caja), _ensanchada(c, 0.2)):
                absorbidas.add(i)
                c = (min(c[0], f.caja[0]), min(c[1], f.caja[1]), max(c[2], f.caja[2]), max(c[3], f.caja[3]))
        salida.append(replace(g[0], caja=c))
    resto = [f for i, f in enumerate(figs) if f.clase != "sello" and i not in absorbidas]
    return sorted(salida + resto, key=lambda f: (f.caja[1], f.caja[0]))


def _sin_reglas(oscuro: np.ndarray) -> np.ndarray:
    """Quita las reglas rectas largas (bordes de tabla y de campo): no son firma ni mancha."""
    import cv2
    m = oscuro.astype(np.uint8)
    h, w = m.shape
    largo_h, largo_v = max(15, int(0.12 * w)), max(15, int(0.25 * h))
    horiz = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (largo_h, 1)))
    vert = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, largo_v)))
    regla = cv2.dilate(horiz | vert, np.ones((3, 3), np.uint8))
    return oscuro & (regla == 0)


def _tinta_sin_explicar(imagen, zona, cajas) -> float:
    """Fracción de píxeles oscuros de la zona que no caen dentro de líneas de texto OCR."""
    h, w = imagen.shape[:2]
    x0, y0 = max(0, int(zona[0])), max(0, int(zona[1]))
    x1, y1 = min(w, int(zona[2])), min(h, int(zona[3]))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0
    gris = imagen if imagen.ndim == 2 else imagen.mean(axis=2)
    recorte = gris[y0:y1, x0:x1]
    oscuro = recorte < max(60.0, float(np.median(recorte)) - 60.0)
    oscuro = _sin_reglas(oscuro)
    for c in cajas:
        a0, b0 = int(c[0]) - x0, int(c[1]) - y0
        a1, b1 = int(c[2]) - x0, int(c[3]) - y0
        oscuro[max(0, b0):max(0, b1), max(0, a0):max(0, a1)] = False
    return float(oscuro.mean())


def _parece_garabato(linea) -> bool:
    """Una lectura OCR que no parece texto: pocas letras o poca confianza (rúbrica, iniciales, una X)."""
    letras = sum(c.isalnum() for c in linea.texto)
    return letras <= _MAX_LETRAS_GARABATO or float(getattr(linea, "confianza", 1.0) or 0.0) < _CONF_GARABATO


def _lectura_de_trazo(texto: str) -> bool:
    """Una lectura corta puede ser una firma leída como letra solo si parece una letra manuscrita: los folios y
    números de página (solo dígitos) y las siglas con puntos (C.C., T.P.) son tinta impresa o rótulos, no una firma.
    La «X» sí cuenta: un garabato en aspa se lee como X (medido en real) y no se distingue de la X de una casilla."""
    t = texto.strip()
    return any(c.isalpha() for c in t) and "." not in t


def estado_de_rotulos(pagina, imagen, figuras, rotulos) -> list[dict]:
    """Para cada línea-rótulo, el estado y la figura firma más cercana. ``figuras``: ``FiguraDoc`` de la página."""
    rx = _regex(rotulos)
    if rx is None:
        return []
    ancho = float(getattr(pagina, "ancho", 0) or imagen.shape[1])
    cajas_texto = [ln.caja for ln in pagina.lineas if ln.texto.strip()]
    # la tinta de un sello (y los anillos que el detector parte en trozos) queda explicada por el sello
    cajas_sello = [f.caja for f in figuras if f.clase in ("sello", "firma")]
    cajas_texto += [_ensanchada(c) for c in cajas_sello] + [
        f.caja for f in figuras if f.clase not in ("sello", "firma") and any(_contenida(f.caja, c) for c in cajas_sello)]
    filas_rotulo = [(o.caja[0], (o.caja[1] + o.caja[3]) / 2, o) for o in pagina.lineas
                    if o.texto.strip() and len(o.texto.strip()) <= _MAX_CHARS_ROTULO and rx.search(_norm(o.texto))]
    salida = []
    for ln in pagina.lineas:
        texto = ln.texto.strip()
        if not texto or len(texto) > _MAX_CHARS_ROTULO or not rx.search(_norm(texto)):
            continue
        x0, y0, x1, y1 = ln.caja
        h = max(1.0, y1 - y0)
        # el bloque de al lado (otro rótulo en la misma fila) tiene su propia zona: la mía termina antes de él
        vecinos = [o.caja[0] for o in pagina.lineas if o is not ln and o.caja[0] > x1 and abs((o.caja[1] + o.caja[3]) / 2 - (y0 + y1) / 2) < 2 * h
                   and o.texto.strip() and len(o.texto.strip()) <= _MAX_CHARS_ROTULO and rx.search(_norm(o.texto))]
        tope = min(vecinos) - 2 * h if vecinos else ancho
        arriba = (x0 - 2 * h, y0 - _ARRIBA_ALTURAS * h, min(tope, ancho, max(x1, x0 + 10 * h) + _DERECHA_FRAC * ancho), y1)
        derecha = (x1, y0 - 2 * h, min(tope, ancho, x1 + _DERECHA_FRAC * ancho), y1 + 2 * h)
        mejor, dist = None, None
        otros_x0 = [r_[0] for r_ in filas_rotulo if r_[2] is not ln and abs(r_[1] - (y0 + y1) / 2) < 2 * h]
        for i, f in enumerate(figuras):
            if f.clase != "firma":
                continue
            c = _centro(f.caja)
            if _dentro(c, arriba) or _dentro(c, derecha):
                d = abs(c[0] - (x0 + x1) / 2.0) + abs(c[1] - (y0 + y1) / 2.0)
                if dist is None or d < dist:
                    mejor, dist = i, d
        leido = None
        if mejor is None:
            # la firma que el OCR leyó como una letra suelta, alta y ancha como un garabato: la figura nunca la ve
            # (es "texto"). Solo cuenta si empieza a la derecha de este rótulo y antes de cualquier otro de la fila
            # (si no, es de la firma del bloque de al lado) y no está dentro de un sello
            for o in pagina.lineas:
                if o is ln or not o.texto.strip() or any(_contenida(o.caja, _ensanchada(c)) for c in cajas_sello):
                    continue
                ho, wo = o.caja[3] - o.caja[1], o.caja[2] - o.caja[0]
                if not _lectura_de_trazo(o.texto):
                    continue
                if (ho < _ALTO_TRAZO_LEIDO * h or wo > _ANCHO_TRAZO_LEIDO * h
                        or sum(c.isalnum() for c in o.texto) > _MAX_LETRAS_GARABATO
                        or o.caja[3] < y0 - _HUECO_TRAZO_LEIDO * h
                        or not (_dentro(_centro(o.caja), arriba) or _dentro(_centro(o.caja), derecha))):
                    continue
                if o.caja[0] + 2 * h < x0 or any(x0 < ox <= o.caja[0] + 2 * h for ox in otros_x0):
                    continue
                leido = o
                break
        if mejor is not None or leido is not None:
            estado = "si"
        else:
            otras = [f for f in figuras if f.clase not in ("firma", "sello")
                     and not any(_contenida(f.caja, c) for c in cajas_sello)
                     and (_dentro(_centro(f.caja), arriba) or _dentro(_centro(f.caja), derecha))]
            # las lecturas cortas o dudosas dentro de la zona suelen ser rúbricas e iniciales que el OCR tomó por
            # letras: su tinta no queda explicada por el texto
            garabatos = [o.caja for o in pagina.lineas if o is not ln and _parece_garabato(o)
                         and (_dentro(_centro(o.caja), arriba) or _dentro(_centro(o.caja), derecha))]
            explicadas = [c for c in cajas_texto if not any(c is g or tuple(c) == tuple(g) for g in garabatos)]
            tinta = max(_tinta_sin_explicar(imagen, arriba, explicadas), _tinta_sin_explicar(imagen, derecha, explicadas))
            estado = "dudoso" if (otras or tinta >= _TINTA_DUDOSA) else "no"
        salida.append({"texto": texto[:_MAX_CHARS_ROTULO], "caja": [int(v) for v in ln.caja],
                       "estado": estado, "figura": mejor})
        if len(salida) >= _MAX_ROTULOS:
            break
    return salida


def anotar_pagina(pagina, imagen, *, modelos_dir="modelos", perfil=None, rotulos: list[str] | None = None,
                  con_layout: bool = False) -> None:
    """Rellena ``pagina.diagnostico["firmas_visuales"]``; un fallo no tumba la página. ``rotulos`` ya normalizados."""
    try:
        figs, textos = analizar_figuras(pagina, imagen, modelos_dir=modelos_dir, perfil=perfil, con_layout=con_layout)
        lista = estado_de_rotulos(pagina, imagen, figs, rotulos if rotulos is not None else rotulos_efectivos())
    except Exception as exc:                                 # noqa: BLE001
        _log.debug("página %s: firmas visuales omitidas: %s", getattr(pagina, "indice", "?"), exc)
        return
    # los índices de ``figura`` de cada rótulo se reasignan al listado reportado (solo firma|sello)
    reportadas, nuevo_indice = [], {}
    for i, f in enumerate(figs):
        if f.clase in CLASES_REPORTADAS:
            nuevo_indice[i] = len(reportadas)
            reportadas.append({"clase": f.clase, "caja": [int(v) for v in f.caja], "texto": textos.get(i, "")})
    for r in lista:
        r["figura"] = nuevo_indice.get(r["figura"]) if r["figura"] is not None else None
    if not reportadas and not lista:
        return
    res: dict = {"figuras": reportadas, "rotulos": lista}
    if lista:
        estados = {r["estado"] for r in lista}
        res["firmado"] = "si" if "si" in estados else ("dudoso" if "dudoso" in estados else "no")
    pagina.diagnostico["firmas_visuales"] = res

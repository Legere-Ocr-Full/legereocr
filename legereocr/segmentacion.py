"""Partir un lote escaneado en sus documentos (ver docs/DISENO.md).

Un PDF de cientos de páginas con varios documentos pegados se PROPONE partir en tramos: la salida son cortes con
puntaje y la lista de señales que los motivan, para revisión humana. Este módulo nunca parte ni escribe el original.

Sin entrenar nada: cada frontera entre dos páginas de contenido suma evidencia (log-odds) de señales que ya existen
en el repo, y el corte se propone si la probabilidad pasa el umbral:

* ``folio``      foliación (``foliacion.py``): «1 de N», reinicio, cierre de «n de N», continuidad.
* ``blanco``     página en blanco (``calidad.py``) o página separadora con un código (``codigos.py``).
* ``codigo``     QR o código de rótulo que cambia, se repite o aparece.
* ``membrete``   franja superior (imagen y texto) parecida a la de las primeras páginas ya seguras; se aprende del
                 propio lote (una cabecera que sale en TODAS las páginas no aporta nada).
* ``titulo``     título grande en la parte alta de la página.
* ``formato``    cambio brusco de orientación o de proporción de la hoja.
* ``papel``      cambio de tono del papel.
* ``llenado``    la página anterior llega hasta el pie (el texto sigue) o termina a medias (fin de documento).
* ``union``     el párrafo o la tabla de la página viene de la anterior (``post.union_paginas``): mismo documento.
* ``estilo``    cambia la altura de letra o los márgenes del texto.
* ``densidad``   cambio brusco de la cantidad de texto.
* ``anexo``      el título empieza con «Anexo/Apéndice/Adjunto» o la página anterior anuncia un anexo: reinicia la
                 numeración pero es del mismo documento (vocabulario configurable, ver ``VOCABULARIO``).
* ``carta``      la página abre como documento nuevo (Asunto, Señores...): documentos sin título, membrete ni folio.
* ``dominio``    reglas opcionales del paquete de dominio (``REGLAS_LOTE`` en ``dominios/<modulo>_lote.py``).

El núcleo no lleva palabras de dominio. Interruptores: ``LEGERE_LOTE_UMBRAL``, ``LEGERE_LOTE_DPI`` y
``LEGERE_LOTE_SENALES_OFF`` (grupos separados por coma, para ablaciones), ``LEGERE_LOTE_ANEXO``,
``LEGERE_LOTE_APERTURAS`` (vocabulario).
"""
from __future__ import annotations
from . import _entorno

import importlib
import logging
import math
import os
import re
import statistics
import time
import unicodedata
from dataclasses import dataclass, field

import numpy as np

_log = logging.getLogger("legereocr.segmentacion")

UMBRAL_DEFECTO = 0.5
PISO_DUDOSO = 0.25                 # entre PISO_DUDOSO y el umbral el corte se lista como «dudoso»
DPI_RASGOS = 60
ITERACIONES_EM = 4
ALFA_EM = 0.5
MAX_REFERENCIAS = 64               # plantillas de membrete comparadas por página (acota el costo en lotes enormes)

SESGO = -2.0                       # sin ninguna señal, una frontera no es un corte (p ≈ 0.1)
PESOS: dict[str, float] = {
    "folio_uno": 4.4, "folio_uno_total": 0.8, "folio_reinicio": 1.6, "folio_continuo": -2.95,
    "folio_salto_corto": -1.0, "reinicio_sin_apertura": -0.5, "serie_cerrada": 1.5, "serie_incompleta": -2.2,
    "folio_ausente": 3.5, "folio_otra_serie": 0.0, "en_blanco_entre": 2.7, "separadora_codigo": 3.0, "codigo_distinto": 3.0,
    "codigo_igual": -1.8, "codigo_nuevo": 1.0, "titulo": 0.6, "membrete_max": 2.5, "arranque_neg": 3.5,
    "blanco_adyacente": 0.45, "parrafo_continua": -2.0, "tabla_continua": -3.0, "estilo": 1.0,
    "pagina_corta": 1.2, "pagina_llena": -1.0, "orientacion": 2.5, "formato_hoja": 1.8, "papel": 1.8,
    "densidad": 0.5, "anexo_titulo": -7.0, "anexo_anunciado": -2.0, "apertura_nueva": 2.5, "titulo_nuevo": 1.8,
}
GRUPOS = ("folio", "blanco", "codigo", "membrete", "titulo", "formato", "papel", "llenado", "union", "estilo",
          "densidad", "anexo", "carta", "dominio")

# Vocabulario configurable (español genérico, sin palabras de dominio): ``LEGERE_LOTE_ANEXO``,
# ``LEGERE_LOTE_APERTURAS`` (listas separadas por coma) o ``vocabulario=`` de
# ``proponer_cortes``. Se comparan sin tildes y sin mayúsculas.
VOCABULARIO: dict[str, tuple[str, ...]] = {
    "anexo": ("anexo", "anexos", "apendice", "apendices", "adjunto", "adjuntos"),
    "aperturas": ("asunto", "senor", "senores", "senora", "referencia"),
}
_VARIABLES_VOCABULARIO = {"anexo": "LEGERE_LOTE_ANEXO", "aperturas": "LEGERE_LOTE_APERTURAS"}
_CUE_ANUNCIO = r"\b(?:ver|vease|consultar?|adjunt\w*|acompan\w*|presenta\w*|incluid\w*|anexad\w*)\b"

_RE_REMITE = re.compile(r"(?:a|al)\b")
_RATIO_TITULO = 1.4
_RATIO_ROTULO = 1.12
_ALTO_ROTULO = 0.25
_MIN_LINEAS_TITULO = 5
_ALTO_FRANJA = 0.14                # fracción superior de la página tratada como franja de membrete
_NCC_ALTA = 0.80
_JACCARD_ALTA = 0.60
_LLENADO_CORTA = 0.72
_LLENADO_LLENA = 0.86
_TONO_PAPEL = 14                   # diferencia de tono (niveles) que cuenta como otro papel
_LADO_TIRA = (64, 10)


# --------------------------------------------------------------------------- tipos de salida

@dataclass
class Senal:
    nombre: str
    peso: float                    # contribución a los log-odds (positivo empuja al corte)
    grupo: str
    detalle: str = ""

    def a_dict(self) -> dict:
        return {"nombre": self.nombre, "peso": round(self.peso, 3), "grupo": self.grupo, "detalle": self.detalle}


@dataclass
class Corte:
    """Frontera propuesta: ``pagina`` es la PRIMERA página (``Pagina.indice``) del documento nuevo."""

    pagina: int
    puntaje: float                 # probabilidad 0-1
    senales: list[Senal] = field(default_factory=list)
    separadoras: list[int] = field(default_factory=list)   # hojas separadoras justo antes del corte

    def a_dict(self) -> dict:
        return {"pagina": self.pagina, "puntaje": self.puntaje, "separadoras": list(self.separadoras),
                "senales": [s.a_dict() for s in self.senales]}


@dataclass
class Tramo:
    desde: int                     # Pagina.indice, inclusive
    hasta: int

    def a_dict(self) -> dict:
        return {"desde": self.desde, "hasta": self.hasta}


@dataclass
class PropuestaLote:
    """Propuesta de partición: nunca se aplica sola. ``cortes`` pasan el umbral; ``dudosos`` quedan por debajo."""

    n_paginas: int
    umbral: float
    cortes: list[Corte] = field(default_factory=list)
    dudosos: list[Corte] = field(default_factory=list)
    tramos: list[Tramo] = field(default_factory=list)
    separadoras: list[int] = field(default_factory=list)
    tiempo_ms: float = 0.0

    def indices_de_corte(self) -> list[int]:
        return [c.pagina for c in self.cortes]

    def a_dict(self) -> dict:
        return {"n_paginas": self.n_paginas, "umbral": self.umbral, "propuesta": True,
                "cortes": [c.a_dict() for c in self.cortes], "dudosos": [c.a_dict() for c in self.dudosos],
                "tramos": [t.a_dict() for t in self.tramos], "separadoras": list(self.separadoras),
                "tiempo_ms": round(self.tiempo_ms, 1)}


# --------------------------------------------------------------------------- configuración

def umbral_configurado(umbral: float | None = None) -> float:
    if umbral is not None:
        return float(umbral)
    crudo = os.environ.get("LEGERE_LOTE_UMBRAL", "").strip()
    try:
        valor = float(crudo) if crudo else UMBRAL_DEFECTO
    except ValueError:
        return UMBRAL_DEFECTO
    return valor if 0.0 < valor < 1.0 else UMBRAL_DEFECTO


def _dpi_rasgos() -> int:
    try:
        v = _entorno.entero("LEGERE_LOTE_DPI", DPI_RASGOS)
    except ValueError:
        return DPI_RASGOS
    return v if 20 <= v <= 150 else DPI_RASGOS


def _grupos_apagados(extra=()) -> set[str]:
    crudo = os.environ.get("LEGERE_LOTE_SENALES_OFF", "")
    return {g.strip().lower() for g in crudo.split(",") if g.strip()} | {str(g).lower() for g in extra}


# --------------------------------------------------------------------------- rasgos de imagen

def rasgos_imagen(img: np.ndarray, rotacion: int = 0) -> dict:
    """Rasgos baratos de una página (imagen de baja resolución): tira de la franja superior y tono del papel.

    ``rotacion``: giro horario que el pipeline aplicó a la página (0/90/180/270), para que la franja sea la de
    arriba de la página ya corregida. No lanza ante imágenes raras: devuelve ``{}``.
    """
    import cv2
    try:
        if img is None or getattr(img, "size", 0) == 0:
            return {}
        if img.ndim == 2:
            g, color = img, None
        elif img.shape[2] == 4:
            g, color = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY), img[:, :, :3]
        else:
            g, color = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), img
        giro = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(
            int(rotacion) % 360)
        if giro is not None:
            g = cv2.rotate(g, giro)
        if g.dtype != np.uint8:
            g = np.clip(g, 0, 255).astype(np.uint8)
        h, w = g.shape[:2]
        franja = g[: max(2, int(h * _ALTO_FRANJA)), int(w * 0.04): max(int(w * 0.04) + 2, int(w * 0.96))]
        tira = cv2.resize(franja, _LADO_TIRA, interpolation=cv2.INTER_AREA).astype(np.float32)
        tira = 255.0 - tira                                   # la tinta pesa; el papel es 0
        tira -= tira.mean()
        norma = float(np.linalg.norm(tira))
        vector = (tira / norma).ravel() if norma > 25.0 else None
        mh, mw = int(h * 0.08), int(w * 0.08)
        centro = (color if color is not None else g)
        centro = centro[mh:h - mh, mw:w - mw] if h > 2 * mh + 8 and w > 2 * mw + 8 else centro
        tono = np.percentile(centro.reshape(-1, centro.shape[-1]) if centro.ndim == 3 else centro.reshape(-1, 1),
                             90.0, axis=0)
        return {"tira": vector, "tono": [float(t) for t in np.atleast_1d(tono)]}
    except Exception as exc:
        _log.debug("rasgos de imagen omitidos: %s", exc)
        return {}


# --------------------------------------------------------------------------- rasgos de página

_RE_PALABRA = re.compile(r"[^\W_]{2,}", re.UNICODE)


def _tokens(texto: str) -> frozenset:
    return frozenset(m.group(0).lower() for m in _RE_PALABRA.finditer(texto))


@dataclass
class _R:
    pos: int
    indice: int
    ancho: int
    alto: int
    n_lineas: int
    blanco: bool
    codigos: frozenset
    folio: dict | None
    numerada: bool                 # trae en el margen una marca «etiqueta + número» que la foliación no leyó
    union_parrafo: bool            # el párrafo viene de la página anterior (post.union_paginas)
    union_tabla: bool
    estilo: tuple | None           # (altura de línea, margen izquierdo, ancho del bloque), relativos a la página
    llenado: float | None          # hasta dónde llega el texto de la página (fracción del alto)
    n_grandes: int                 # líneas de letra grande en el tercio superior (0-3)
    franja: frozenset
    cabecera: str
    cola: str
    tira: np.ndarray | None
    tono: list | None
    anexo_titulo: bool = False     # un título de la parte alta empieza con una palabra de anexo (Anexo, Apéndice...)
    anuncia: bool = False          # sus últimas líneas anuncian un anexo («ver anexo», «se adjunta»)
    abre: bool = False             # sus primeras líneas traen una apertura de carta (Asunto, Señores...)
    titulo_txt: frozenset = frozenset()   # palabras del rótulo de la parte alta (letra algo mayor o toda en mayúsculas)


def _sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto.lower()) if unicodedata.category(c) != "Mn")


def _vocabulario(extra: dict | None = None) -> dict:
    """Vocabulario efectivo (defecto < variables de entorno < ``extra``) ya compilado a expresiones regulares."""
    voc = {k: tuple(v) for k, v in VOCABULARIO.items()}
    for clave, var in _VARIABLES_VOCABULARIO.items():
        crudo = os.environ.get(var, "").strip()
        if crudo:
            voc[clave] = tuple(x.strip() for x in crudo.split(",") if x.strip())
    for clave, palabras in (extra or {}).items():
        if clave in voc:
            voc[clave] = tuple(palabras)
    sal: dict = {}
    for clave, palabras in voc.items():
        alt = "|".join(re.escape(_sin_tildes(str(x)).strip()) for x in palabras if str(x).strip())
        sal[clave] = re.compile(r"\b(?:" + alt + r")\b") if alt else None
    sal["anuncio_cue"] = re.compile(_CUE_ANUNCIO)
    return sal


_MARGEN_MARCA = 0.10
_RE_MARCA_NUMERICA = re.compile(r"[^\W\d_]{3,}[\s\w]{0,12}?[\s\-–—.:/]+\d{1,4}\s*$", re.UNICODE)


def _rasgos_pagina(pos: int, p, rasgos: dict | None, voc: dict | None = None) -> _R:
    ancho, alto = int(getattr(p, "ancho", 0) or 0), int(getattr(p, "alto", 0) or 0)
    d = getattr(p, "diagnostico", None) or {}
    n_dud = int(d.get("n_dudosas", 0) or 0)
    lineas = list(getattr(p, "lineas", None) or [])
    buenas = lineas[: len(lineas) - n_dud] if 0 < n_dud < len(lineas) else lineas
    cal = getattr(p, "calidad", None) or {}
    blanco = bool(cal.get("en_blanco")) if cal else not lineas
    n_grandes = 0
    llenado = None
    estilo = None
    franja: list[str] = []
    if alto > 0 and buenas:
        alturas = [max(0.0, l.caja[3] - l.caja[1]) for l in buenas]
        if len(buenas) >= _MIN_LINEAS_TITULO:
            med = statistics.median(alturas)
            for l, h in zip(buenas, alturas):
                cy = (l.caja[1] + l.caja[3]) / 2
                texto = l.texto.strip()
                if (med > 0 and h >= _RATIO_TITULO * med and cy < 0.35 * alto and 3 <= len(texto)
                        and len(texto.split()) <= 14 and sum(c.isalpha() for c in texto) >= 3):
                    n_grandes += 1
        for l in buenas:
            if (l.caja[1] + l.caja[3]) / 2 < _ALTO_FRANJA * alto:
                franja.append(l.texto)
        cuerpo_y = [l.caja[3] for l in buenas if (l.caja[1] + l.caja[3]) / 2 < 0.90 * alto]
        if len(buenas) >= 3 and cuerpo_y:
            llenado = max(cuerpo_y) / alto
        if len(buenas) >= 6 and ancho > 0:
            x0 = sorted(l.caja[0] for l in buenas)
            x1 = sorted(l.caja[2] for l in buenas)
            q = lambda v, f: v[min(len(v) - 1, int(f * len(v)))]       # noqa: E731
            estilo = (statistics.median(alturas) / alto, q(x0, 0.10) / ancho, (q(x1, 0.90) - q(x0, 0.10)) / ancho)
    numerada = alto > 0 and any(
        (((l.caja[1] + l.caja[3]) / 2 < _MARGEN_MARCA * alto) or ((l.caja[1] + l.caja[3]) / 2 > (1 - _MARGEN_MARCA) * alto))
        and len(l.texto.strip()) <= 30 and _RE_MARCA_NUMERICA.search(l.texto.strip()) is not None
        for l in lineas)
    titulo_txt = _palabras_titulo(buenas, alto)
    codigos = frozenset(str(c.get("texto", ""))[:200] for c in (d.get("codigos") or [])[:8] if c.get("texto"))
    folio = d.get("folio") if isinstance(d.get("folio"), dict) else None
    r = rasgos or {}
    anexo_titulo = anuncia = abre = False
    voc = voc if voc is not None else _vocabulario()
    if buenas and alto > 0:
        rx_a, rx_p = voc.get("anexo"), voc.get("aperturas")
        if rx_a is not None:
            med_h = statistics.median([l.caja[3] - l.caja[1] for l in buenas])
            for l in buenas[:6]:
                t = _sin_tildes(l.texto).strip()
                m = rx_a.match(re.sub(r"^\W+", "", t))
                grande = med_h > 0 and (l.caja[3] - l.caja[1]) >= 1.15 * med_h
                if m and _RE_REMITE.match(re.sub(r"^\W+", "", t)[m.end():].strip()):
                    m = None   # «Anexo a la resolución...»: nombra un documento aparte, no rotula un anexo
                if m and (l.caja[1] + l.caja[3]) / 2 < 0.35 * alto and (grande or len(t.split()) <= 3)                         and len(t.split()) <= 6:
                    anexo_titulo = True
                    break
            anuncia = any(rx_a.search(_sin_tildes(l.texto)) and voc["anuncio_cue"].search(_sin_tildes(l.texto))
                          for l in buenas[-5:])
        if rx_p is not None:
            abre = any(rx_p.match(re.sub(r"^\W+", "", _sin_tildes(l.texto))) for l in buenas[:4])
    return _R(pos=pos, indice=int(getattr(p, "indice", pos)), ancho=ancho, alto=alto, n_lineas=len(buenas),
              blanco=blanco, codigos=codigos, folio=folio, numerada=numerada, estilo=estilo, llenado=llenado,
              union_parrafo=bool((((d.get('union') or {}).get('parrafo')) or {}).get('continua_de')),
              union_tabla=any(t.get('continua_de') for t in ((d.get('union') or {}).get('tablas') or []) if isinstance(t, dict)), n_grandes=min(n_grandes, 3), franja=_tokens(" ".join(franja)),
              cabecera="\n".join(l.texto for l in buenas[:6]),
              cola="\n".join(l.texto for l in buenas[-4:]), tira=r.get("tira"), tono=r.get("tono"),
              anexo_titulo=anexo_titulo, anuncia=anuncia, abre=abre, titulo_txt=titulo_txt)


def _palabras_titulo(buenas: list, alto: int) -> frozenset:
    """Palabras del rótulo de la parte alta: líneas contiguas desde arriba que son algo más altas que el cuerpo
    (``_RATIO_ROTULO``) o van enteras en mayúsculas. Sirve para ver si el texto del título CAMBIA de una página a la
    siguiente (un título nuevo) o se repite (cabecera corrida)."""
    if alto <= 0 or not buenas:
        return frozenset()
    med = statistics.median([l.caja[3] - l.caja[1] for l in buenas]) if len(buenas) >= _MIN_LINEAS_TITULO else 0.0
    palabras: list[str] = []
    h0 = 0.0
    for l in sorted(buenas, key=lambda x: x.caja[1]):
        if (l.caja[1] + l.caja[3]) / 2 >= _ALTO_ROTULO * alto:
            break
        t = l.texto.strip()
        letras = [c for c in t if c.isalpha()]
        mayus = len(letras) >= 6 and sum(c.isupper() for c in letras) >= 0.9 * len(letras)
        h = l.caja[3] - l.caja[1]
        grande = med > 0 and h >= _RATIO_ROTULO * med and (h0 == 0.0 or h >= 0.9 * h0)
        if not (mayus or grande) or len(t.split()) > 14:
            if palabras:
                break
            continue
        h0 = h0 or h
        palabras += re.findall(r"[a-z]{3,}", _sin_tildes(t))
    return frozenset(palabras) if len(palabras) >= 2 else frozenset()


def _es_separadora(r: _R) -> bool:
    return r.blanco or (bool(r.codigos) and r.n_lineas <= 4)


# --------------------------------------------------------------------------- señales por frontera

def _folio_signals(a: _R, b: _R, pesos) -> list[Senal]:
    out: list[Senal] = []
    fa, fb = a.folio, b.folio
    if fb:
        va, vb = (fa or {}).get("valor"), fb.get("valor")
        if vb == 1:
            out.append(Senal("folio_uno", pesos["folio_uno"], "folio", "la página trae el folio 1"))
            if fb.get("total"):
                out.append(Senal("folio_uno_total", pesos["folio_uno_total"], "folio",
                                 f"«1 de {fb['total']}»"))
        elif fa and va is not None and fa.get("numeracion") == fb.get("numeracion"):
            if vb == va + 1:
                if not (fa.get("total") and fb.get("total") and fa["total"] != fb["total"]):
                    out.append(Senal("folio_continuo", pesos["folio_continuo"], "folio", f"folio {va} -> {vb}"))
            elif vb < va:
                out.append(Senal("folio_reinicio", pesos["folio_reinicio"], "folio", f"folio {va} -> {vb}"))
            elif va < vb <= va + 3 and (fa.get("total") == fb.get("total") or not fb.get("total")):
                out.append(Senal("folio_salto_corto", pesos["folio_salto_corto"], "folio",
                                 f"folio {va} -> {vb} (faltan páginas)"))
        if fa and va is not None and vb == 1 and fa.get("total") and va < fa["total"]:
            out.append(Senal("serie_incompleta", pesos["serie_incompleta"], "folio",
                             f"reinicia en {va} de {fa['total']}"))
    elif fa and b.numerada:
        out.append(Senal("folio_otra_serie", pesos["folio_otra_serie"], "folio",
                         "la página trae otra numeración (anexo, apéndice) que no se lee como folio"))
    elif fa:
        out.append(Senal("folio_ausente", pesos["folio_ausente"], "folio", "la página anterior tenía folio"))
    if fa and fa.get("total") and fa.get("valor") is not None and fa["valor"] >= fa["total"]:
        if not (fb and fb.get("valor") == fa["valor"] + 1) and not (b.numerada and not fb):
            out.append(Senal("serie_cerrada", pesos["serie_cerrada"], "folio",
                             f"«{fa['valor']} de {fa['total']}» cierra la serie"))
    return out


def _anexo_signals(a: _R, b: _R, anuncia_antes: bool, pesos) -> list[Senal]:
    """Un anexo que reinicia la numeración es del mismo documento: lo rotula su título o lo anuncia el texto previo."""
    out: list[Senal] = []
    if b.anexo_titulo:
        out.append(Senal("anexo_titulo", pesos["anexo_titulo"], "anexo", "el título de la página empieza con Anexo/Apéndice"))
    elif anuncia_antes:
        out.append(Senal("anexo_anunciado", pesos["anexo_anunciado"], "anexo", "el texto anterior anuncia un anexo"))
    return out


def _carta_signals(a: _R, b: _R, pesos) -> list[Senal]:
    """Documentos sin título, membrete ni folio: la página abre con una fórmula de apertura."""
    out: list[Senal] = []
    if b.abre:
        out.append(Senal("apertura_nueva", pesos["apertura_nueva"], "carta", "la página abre como un documento nuevo"))
    return out


def _formato_signals(a: _R, b: _R, pesos) -> list[Senal]:
    out: list[Senal] = []
    if a.ancho > 0 and a.alto > 0 and b.ancho > 0 and b.alto > 0:
        asp_a, asp_b = a.ancho / a.alto, b.ancho / b.alto
        if (asp_a >= 1.0) != (asp_b >= 1.0) and abs(math.log(asp_a / asp_b)) > 0.3:
            out.append(Senal("orientacion", pesos["orientacion"], "formato", "cambia vertical/apaisada"))
        elif abs(math.log(asp_a / asp_b)) > 0.08:
            out.append(Senal("formato_hoja", pesos["formato_hoja"], "formato",
                             f"proporción {asp_a:.2f} -> {asp_b:.2f}"))
    return out


def _union_signals(b: _R, pesos) -> list[Senal]:
    out = []
    if b.union_parrafo:
        out.append(Senal("parrafo_continua", pesos["parrafo_continua"], "union", "el párrafo viene de la página anterior"))
    if b.union_tabla:
        out.append(Senal("tabla_continua", pesos["tabla_continua"], "union", "la tabla viene de la página anterior"))
    return out


def _estilo_signals(a: _R, b: _R, pesos) -> list[Senal]:
    if a.estilo is None or b.estilo is None:
        return []
    (ha, ma, wa), (hb, mb, wb) = a.estilo, b.estilo
    out = []
    if ha > 0 and abs(math.log(hb / ha)) >= 0.18:
        out.append(Senal("estilo_altura", pesos["estilo"], "estilo", f"altura de letra {ha:.4f} -> {hb:.4f}"))
    if abs(mb - ma) >= 0.05 or abs(wb - wa) >= 0.12:
        out.append(Senal("estilo_margenes", pesos["estilo"], "estilo", "cambian los márgenes del texto"))
    return out


def _llenado_signals(a: _R, pesos) -> list[Senal]:
    if a.llenado is None:
        return []
    if a.llenado < _LLENADO_CORTA:
        return [Senal("pagina_corta", pesos["pagina_corta"], "llenado",
                      f"la página anterior termina a {a.llenado:.0%} del alto")]
    if a.llenado >= _LLENADO_LLENA:
        return [Senal("pagina_llena", pesos["pagina_llena"], "llenado", "la página anterior llega hasta el pie")]
    return []


def _papel_signals(a: _R, b: _R, pesos) -> list[Senal]:
    if a.tono and b.tono and len(a.tono) == len(b.tono):
        dif = max(abs(x - y) for x, y in zip(a.tono, b.tono))
        if dif >= _TONO_PAPEL:
            return [Senal("papel", pesos["papel"], "papel", f"tono del papel cambia en {dif:.0f} niveles")]
    return []


def _densidad_signals(a: _R, b: _R, pesos) -> list[Senal]:
    if a.n_lineas >= 4 and b.n_lineas >= 4 and abs(math.log2(a.n_lineas / b.n_lineas)) >= 2.0:
        return [Senal("densidad", pesos["densidad"], "densidad", f"{a.n_lineas} -> {b.n_lineas} líneas")]
    return []


def _codigo_signals(a: _R, b: _R, ultimo: frozenset, pesos, activo: bool) -> list[Senal]:
    if not activo or not b.codigos:
        return []
    if not ultimo:
        return [Senal("codigo_nuevo", pesos["codigo_nuevo"], "codigo", "aparece un código y no había antes")]
    if b.codigos & ultimo:
        return [Senal("codigo_igual", pesos["codigo_igual"], "codigo", "mismo código que la página anterior")]
    return [Senal("codigo_distinto", pesos["codigo_distinto"], "codigo", "el código cambia")]


def _por_pagina_activo(R: list[_R]) -> bool:
    """False si casi todas las páginas llevan un código distinto cada una (sello por hoja, no rótulo de documento)."""
    con = [r for r in R if r.codigos]
    if len(con) < 4 or len(con) < 0.8 * len(R):
        return True
    pares = [(x, y) for x, y in zip(con, con[1:]) if y.pos == x.pos + 1]
    if not pares:
        return True
    distintos = sum(1 for x, y in pares if not (x.codigos & y.codigos))
    return distintos / len(pares) <= 0.9


# --------------------------------------------------------------------------- membrete aprendido del lote

def _sim_alta(R, i: int, j: int) -> bool | None:
    """¿La franja superior de ``i`` se parece a la de ``j``? None si alguna no tiene nada que comparar."""
    a, b = R[i], R[j]
    res: bool | None = None
    if a.tira is not None and b.tira is not None:
        res = bool(float(np.dot(a.tira, b.tira)) >= _NCC_ALTA)
    if len(a.franja) >= 2 and len(b.franja) >= 2:
        jac = len(a.franja & b.franja) / len(a.franja | b.franja)
        alta = jac >= _JACCARD_ALTA
        res = alta if res is None else (res or alta)
    return res


def _espaciado(indices: list[int], tope: int) -> list[int]:
    if len(indices) <= tope:
        return indices
    paso = len(indices) / tope
    return [indices[int(k * paso)] for k in range(tope)]


def _similar_a_aperturas(R: list[_R], anclas: list[int]) -> list[int | None]:
    """Por página: 1 si su franja superior se parece a la de alguna primera página segura (otra), 0 si no, None si no se sabe."""
    refs = _espaciado(anclas, MAX_REFERENCIAS)
    salida: list[int | None] = []
    for b in range(len(R)):
        if R[b].tira is None and len(R[b].franja) < 2:
            salida.append(None)
            continue
        visto = False
        parecida = False
        for j in refs:
            if j == b:
                continue
            s = _sim_alta(R, b, j)
            if s is not None:
                visto = True
                if s:
                    parecida = True
                    break
        salida.append((1 if parecida else 0) if visto else None)
    return salida


def _similar_a_la_previa(R: list[_R]) -> list[int | None]:
    """Por página: 1 si su franja superior se parece a la de la página de contenido anterior (cabecera corrida)."""
    salida: list[int | None] = [None]
    for b in range(1, len(R)):
        r = _sim_alta(R, b, b - 1)
        salida.append(None if r is None else int(r))
    return salida


_NOMBRE_M = {0: "no", 1: "sí", 2: "sin dato"}


def _palabras_texto(texto: str) -> frozenset:
    return frozenset(re.findall(r"[a-z]{3,}", _sin_tildes(texto)))


def _arranque(R: list[_R], prob: list[float], w: dict, off: set, prior_solo: bool = False) -> list[Senal | None]:
    """Cómo «arranca» la página (títulos grandes arriba x franja superior parecida a las aperturas seguras).

    EM blando sobre la categoría conjunta (las dos señales están correlacionadas: contarlas por separado inflaría la
    evidencia): ln P(categoría | apertura) / P(categoría | continuación), con las probabilidades actuales de cada
    página como pesos y suavizado de Laplace. Un rasgo que sale en todas las páginas (cabecera corrida, membrete en
    cada hoja) no aporta nada. Con pocas continuaciones se mezcla con un a priori fijo (``PESOS["titulo"]``).
    """
    n = len(R)
    anclas = [0] + [i for i in range(1, n) if prob[i] >= 0.5]
    similar = _similar_a_aperturas(R, anclas) if "membrete" not in off else [None] * n
    previa = _similar_a_la_previa(R) if "membrete" not in off else [None] * n
    cat: list[int] = []
    nuevo: list[int] = [0] * n
    for b in range(n):
        g = 0 if "titulo" in off else min(R[b].n_grandes, 2)
        m = 2 if similar[b] is None else similar[b]
        sp = 2 if previa[b] is None else previa[b]
        if b > 0 and "titulo" not in off and R[b].titulo_txt and not R[b].anexo_titulo:
            vistas = R[b - 1].titulo_txt | _palabras_texto(" ".join(R[b - 1].franja))
            nuevo[b] = int(len(R[b].titulo_txt & vistas) <= 0.5 * len(R[b].titulo_txt))
        cat.append((g * 3 + m) * 3 + sp)
    K = 27
    ca, cc = [0.0] * K, [0.0] * K
    for j in range(n):
        ca[cat[j]] += prob[j]
        cc[cat[j]] += 1.0 - prob[j]
    ta0, tc0 = sum(ca), sum(cc)
    out: list[Senal | None] = [None] * n
    for b in range(1, n):
        k = cat[b]
        ta, tc = ta0 - prob[b], tc0 - (1.0 - prob[b])
        if ta <= 0.0:
            continue
        pa = (ca[k] - prob[b] + ALFA_EM) / (ta + K * ALFA_EM)
        pc = (cc[k] - (1.0 - prob[b]) + ALFA_EM) / (tc + K * ALFA_EM)
        aprendido = math.log(pa / pc)
        tn = nuevo[b]
        gm, sp = divmod(k, 3)
        g, m = divmod(gm, 3)
        a_priori = ((w["titulo"] if g >= 1 else 0.0) * (1.0 if g >= 2 else 0.6) + (0.5 if m == 1 else 0.0)
                    - (0.8 if sp == 1 else 0.0))
        lam = 0.0 if prior_solo else min(1.0, tc / 6.0)
        peso = lam * aprendido + (1.0 - lam) * a_priori + (w["titulo_nuevo"] if tn else 0.0)
        peso = max(-w["arranque_neg"], min(w["membrete_max"], peso))
        if abs(peso) >= 0.15:
            grupo = "titulo" if (m == 2 or "membrete" in off) else "membrete" if (g == 0 or "titulo" in off) else "titulo"
            out[b] = Senal("arranque", peso, grupo, f"letra grande arriba: {g} línea(s); franja parecida a una "
                           f"apertura segura: {_NOMBRE_M[m]}; igual a la página anterior: {_NOMBRE_M[sp]}"
                           + ("; título con texto nuevo" if tn else ""))
    return out


# --------------------------------------------------------------------------- dominio

def _reglas_dominio(dominio) -> list[dict]:
    """Reglas ``REGLAS_LOTE`` del paquete de dominio: ``dominios/<modulo>_lote.py`` o atributo del propio módulo."""
    if not dominio:
        return []
    try:
        from legereocr import dominios
        modulo = dominio if hasattr(dominio, "__name__") else dominios.obtener(str(dominio))
        reglas = getattr(modulo, "REGLAS_LOTE", None)
        if reglas is None:
            try:
                reglas = importlib.import_module(modulo.__name__ + "_lote").REGLAS_LOTE
            except ImportError:
                reglas = None
        return list(reglas or [])
    except Exception as exc:
        _log.warning("reglas de lote del dominio omitidas: %s", exc)
        return []


def _dominio_signals(a: _R, b: _R, reglas: list[dict]) -> list[Senal]:
    out: list[Senal] = []
    for regla in reglas:
        try:
            donde = a.cola if regla.get("donde") == "fin_anterior" else b.cabecera
            if re.search(regla["patron"], donde, re.IGNORECASE | re.MULTILINE):
                out.append(Senal("dominio:" + str(regla.get("nombre", "regla")), float(regla["peso"]), "dominio",
                                 str(regla.get("nombre", ""))))
        except (KeyError, re.error, TypeError, ValueError):
            continue
    return out


# --------------------------------------------------------------------------- núcleo

def _sigmoide(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def proponer_cortes(paginas, rasgos: list | None = None, *, umbral: float | None = None, dominio=None,
                    desactivar=(), pesos: dict | None = None, sesgo: float | None = None,
                    vocabulario: dict | None = None) -> PropuestaLote:
    """Propone los cortes de un lote a partir de sus páginas ya analizadas.

    ``paginas``: lista de ``Pagina`` (con ``diagnostico["folio"]`` si se corrió la foliación y ``diagnostico
    ["codigos"]`` si se leyeron códigos). ``rasgos``: opcional, uno por página, de ``rasgos_imagen`` (membrete por
    imagen y tono del papel; sin ellos solo se usa el texto). ``desactivar``: grupos de señales a apagar
    (ablación). ``vocabulario``: palabras de anexo/aperturas (ver ``VOCABULARIO``). Devuelve una PROPUESTA:
    no modifica nada.
    """
    from legereocr import limites
    t0 = time.perf_counter()
    paginas = list(paginas)
    n = len(paginas)
    limites.verificar_paginas(n, origen="lote")
    u = umbral_configurado(umbral)
    prop = PropuestaLote(n_paginas=n, umbral=u)
    if n == 0:
        return prop
    w = {**PESOS, **(pesos or {})}
    off = _grupos_apagados(desactivar)
    b0 = SESGO if sesgo is None else sesgo
    rs = rasgos if rasgos is not None and len(rasgos) == n else [None] * n
    voc = _vocabulario(vocabulario)
    R = [_rasgos_pagina(i, p, rs[i], voc) for i, p in enumerate(paginas)]
    sep = [_es_separadora(r) for r in R]
    contenido = [i for i in range(n) if not sep[i]]
    if len(contenido) < 1:
        prop.tramos = [Tramo(R[0].indice, R[-1].indice)]
        prop.tiempo_ms = (time.perf_counter() - t0) * 1000
        return prop
    # pares de contenido consecutivo y las separadoras que quedan entre ellos
    pares = []                                    # (a, b, [posiciones entre])
    for a_, b_ in zip(contenido, contenido[1:]):
        pares.append((a_, b_, list(range(a_ + 1, b_))))
    huecos_con_blanco = sum(1 for _, _, e in pares if e)
    r_blanco = huecos_con_blanco / len(pares) if pares else 0.0
    escala_blanco = min(1.0, 0.5 / r_blanco) if r_blanco > 0 else 1.0
    cod_activo = _por_pagina_activo(R)
    con_blanco = [any(R[e].blanco for e in entre) for _, _, entre in pares]
    reglas = _reglas_dominio(dominio) if "dominio" not in off else []

    def base(a_: int, b_: int, entre: list[int], ultimo: frozenset, k: int) -> list[Senal]:
        a, b = R[a_], R[b_]
        s: list[Senal] = []
        s += _folio_signals(a, b, w)
        if b.n_grandes == 0 and any(x.nombre in ("folio_uno", "folio_reinicio") for x in s):
            s.append(Senal("reinicio_sin_apertura", w["reinicio_sin_apertura"], "folio",
                           "el folio reinicia pero la página no abre con título (¿anexo del mismo documento?)"))
        if entre:
            if any(R[e].blanco for e in entre):
                alterna = (k > 0 and con_blanco[k - 1]) or (k + 1 < len(con_blanco) and con_blanco[k + 1])
                s.append(Senal("en_blanco_entre", w["en_blanco_entre"] * escala_blanco
                               * (w["blanco_adyacente"] if alterna else 1.0), "blanco",
                               f"{sum(R[e].blanco for e in entre)} página(s) en blanco entre las dos"))
            if any((not R[e].blanco) and R[e].codigos for e in entre):
                s.append(Senal("separadora_codigo", w["separadora_codigo"], "blanco", "hoja separadora con código"))
        s += _codigo_signals(a, b, ultimo, w, cod_activo)
        anexo = _anexo_signals(a, b, a.anuncia or (k > 0 and R[pares[k - 1][0]].anuncia), w)
        s += anexo if anexo else _carta_signals(a, b, w)
        s += _union_signals(b, w) + _estilo_signals(a, b, w)
        s += _formato_signals(a, b, w) + _llenado_signals(a, w) + _papel_signals(a, b, w) + _densidad_signals(a, b, w)
        s += _dominio_signals(a, b, reglas)
        return [x for x in s if x.grupo not in off]

    ultimo_cod: frozenset = frozenset()
    if R[contenido[0]].codigos:
        ultimo_cod = R[contenido[0]].codigos
    senales: list[list[Senal]] = []
    for k, (a_, b_, entre) in enumerate(pares):
        for e in entre:
            if R[e].codigos:
                ultimo_cod = R[e].codigos
        senales.append(base(a_, b_, entre, ultimo_cod, k))
        if R[b_].codigos:
            ultimo_cod = R[b_].codigos
    # lo adaptable (membrete, título) se aprende del propio lote a partir de las aperturas y continuaciones seguras
    adaptables = [g for g in ("membrete", "titulo") if g not in off]
    if adaptables and len(contenido) > 1:
        Rc = [R[i] for i in contenido]
        for k, rc in enumerate(Rc):
            rc.pos = k
        fijas = [[x for x in ss] for ss in senales]
        score = [0.0] + [b0 + sum(x.peso for x in ss) for ss in fijas]
        extra0 = _arranque(Rc, [1.0] + [_sigmoide(x) for x in score[1:]], w, off, prior_solo=True)
        score = [0.0] + [b0 + sum(x.peso for x in fijas[k]) + (extra0[k + 1].peso if extra0[k + 1] else 0.0)
                         for k in range(len(fijas))]
        for _ in range(ITERACIONES_EM):
            prob = [1.0] + [_sigmoide(x) for x in score[1:]]
            extra = _arranque(Rc, prob, w, off)
            senales = [fijas[k] + ([extra[k + 1]] if extra[k + 1] is not None else []) for k in range(len(fijas))]
            score = [0.0] + [b0 + sum(x.peso for x in ss) for ss in senales]
    cortes: list[Corte] = []
    dudosos: list[Corte] = []
    inicios = [contenido[0]]
    sep_de_corte: dict[int, list[int]] = {}
    for k, (a_, b_, entre) in enumerate(pares):
        p = _sigmoide(b0 + sum(x.peso for x in senales[k]))
        corte = Corte(pagina=R[b_].indice, puntaje=round(p, 3), senales=senales[k],
                      separadoras=[R[e].indice for e in entre])
        if p >= u:
            cortes.append(corte)
            inicios.append(b_)
            sep_de_corte[b_] = entre
        elif p >= PISO_DUDOSO:
            corte.separadoras = []
            dudosos.append(corte)
    # tramos: las separadoras de un corte quedan fuera de ambos documentos
    lideres = [e for entre in sep_de_corte.values() for e in entre]
    ini_sep = list(range(0, contenido[0]))                 # separadoras previas al primer contenido
    prop.separadoras = [R[e].indice for e in ini_sep + lideres]
    excluidas = set(ini_sep) | set(lideres)
    prop.cortes, prop.dudosos = cortes, dudosos
    arranques = [contenido[0]] + [i for i in inicios[1:]]
    for k, ini in enumerate(arranques):
        fin = (arranques[k + 1] - 1) if k + 1 < len(arranques) else n - 1
        while fin > ini and fin in excluidas:
            fin -= 1
        prop.tramos.append(Tramo(R[ini].indice, R[fin].indice))
    prop.tiempo_ms = (time.perf_counter() - t0) * 1000
    return prop


# --------------------------------------------------------------------------- de archivo a propuesta

def rasgos_de_archivo(ruta, paginas_doc, password: str | None = None) -> list[dict]:
    """Rasgos de imagen de cada página de ``paginas_doc`` (re-renderiza a baja resolución; ~decenas de ms)."""
    from legereocr import ingesta
    rotacion = {p.indice: getattr(p.transformacion, "rotacion", 0) for p in paginas_doc}
    por_indice: dict[int, dict] = {}
    for crudo in ingesta.iterar_paginas(ruta, dpi=_dpi_rasgos(), password=password):
        if crudo.indice not in rotacion:
            continue
        try:
            img = crudo.imagen
        except Exception:
            img = None
        por_indice[crudo.indice] = rasgos_imagen(img, rotacion[crudo.indice]) if img is not None else {}
        crudo.liberar_imagen()
    return [por_indice.get(p.indice, {}) for p in paginas_doc]


def proponer_desde_archivo(legere, ruta, *, password: str | None = None, umbral: float | None = None,
                           paginas: slice | None = None) -> PropuestaLote:
    """OCR del archivo con ``legere`` + rasgos de imagen + ``proponer_cortes`` (con el dominio de la instancia)."""
    doc = legere.analizar(ruta, paginas=paginas, password=password, relaciones=False)
    try:
        from legereocr.post import union_paginas
        union_paginas.anotar_documento(doc)
    except Exception as exc:
        _log.debug("sin unión entre páginas: %s", exc)
    try:
        rasgos = rasgos_de_archivo(ruta, doc.paginas, password)
    except Exception as exc:
        _log.warning("sin rasgos de imagen para el lote: %s", exc)
        rasgos = None
    return proponer_cortes(doc.paginas, rasgos, umbral=umbral, dominio=getattr(legere, "dominio", None))


def resumen_texto(prop: PropuestaLote) -> str:
    """Texto breve para la CLI (índices 1-based, como los ve una persona)."""
    lineas = [f"{prop.n_paginas} página(s): {len(prop.tramos)} documento(s) propuestos "
              f"(umbral {prop.umbral:.2f}; es una PROPUESTA, el original no se toca)"]
    for k, t in enumerate(prop.tramos, 1):
        lineas.append(f"  documento {k}: páginas {t.desde + 1}-{t.hasta + 1}")
    for c in prop.cortes:
        lineas.append(f"  corte antes de la página {c.pagina + 1}  puntaje {c.puntaje:.2f}  "
                      + ", ".join(f"{s.nombre}{s.peso:+.1f}" for s in c.senales))
    for c in prop.dudosos:
        lineas.append(f"  dudoso antes de la página {c.pagina + 1}  puntaje {c.puntaje:.2f}  "
                      + ", ".join(f"{s.nombre}{s.peso:+.1f}" for s in c.senales))
    if prop.separadoras:
        lineas.append("  hojas separadoras: " + ", ".join(str(i + 1) for i in prop.separadoras))
    return "\n".join(lineas)


# --------------------------------------------------------------------------- CLI

def registrar_cli(subcomandos, padres) -> None:
    """Agrega el subcomando ``split`` / ``cortes`` a la CLI (``legere split PATH``)."""
    from legereocr._ingles import opcion_claves_json, opcion_cli, subcomando_cli
    p = subcomando_cli(
        subcomandos, "cortes", parents=padres,
        help="propose where to split a scanned batch into its documents (writes nothing)",
        description="Proposes the cuts of a PDF/TIFF with several documents stuck together, with a score and "
                    "the signals behind each cut, for HUMAN REVIEW. It never splits or modifies the original.")
    p.add_argument("ruta", metavar="PATH", help="multipage PDF or image with the batch")
    p.add_argument("--json", metavar="OUTPUT.json", default=None,
                   help="write the proposal as JSON ('-' = stdout)")
    opcion_claves_json(p)
    opcion_cli(p, "--umbral", type=float, default=None, metavar="P",
               help="minimum probability to propose a cut (0-1; default 0.5 or LEGERE_LOTE_UMBRAL)")
    opcion_cli(p, "--dominio", default=None, metavar="NAME",
               help="domain package with batch rules (e.g. es-legal)")
    p.set_defaults(funcion=_cmd_cortes)


def _cmd_cortes(args) -> int:
    import json
    import sys
    from pathlib import Path

    from legereocr import Legere
    ocr = Legere(perfil=args.perfil, modelos_dir=args.modelos, codigos=True, dominio=args.dominio)
    try:
        prop = proponer_desde_archivo(ocr, args.ruta, password=getattr(args, "password", None), umbral=args.umbral)
    finally:
        ocr.cerrar()
    if args.json:
        from legereocr._ingles import traducir_claves
        contenido = json.dumps(traducir_claves(prop.a_dict(), getattr(args, "json_keys", "es")),
                               ensure_ascii=False, indent=1)
        if args.json == "-":
            print(contenido)
            return 0
        Path(args.json).write_text(contenido + "\n", encoding="utf-8", newline="\n")
        print(f"legere: propuesta escrita en {args.json}", file=sys.stderr)
    print(resumen_texto(prop))
    return 0

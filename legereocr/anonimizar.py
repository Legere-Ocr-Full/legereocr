"""Anonimización verificable (fase 1): quemar zonas, retirar su texto, reconstruir el PDF y buscar residuos.

Mecanismo del núcleo, sin palabras de dominio. Qué se oculta lo decide el llamador:

- ``valores`` (texto, número, fecha, código): se ubican con ``anclaje.ubicar`` y se ocultan TODAS sus
  ocurrencias, también las aproximadas y el candidato cercano de un «ausente» (un dígito mal leído sigue siendo
  el dato de la persona);
- ``anclajes`` ya calculados (``Legere.ubicar``: ``Anclaje``, ``Coincidencia`` o su ``a_dict()``);
- ``cajas`` explícitas ``(pagina, (x0, y0, x1, y1))`` en px de la imagen CORREGIDA (``Pagina.indice``);
- ``detectores`` genéricos opt-in (``DETECTORES``: correo, telefono, identificacion, iban, tarjeta) y los que
  aporte un paquete de dominio en ``DETECTORES_ANONIMIZACION`` (lo propio de un país vive en ``dominios/``).

Garantía POR CONSTRUCCIÓN: el PDF de salida es nuevo (``Pdf.new``). De cada página pasan solo sus píxeles
(re-renderizados del original, o la imagen corregida en modo presentable) con las zonas QUEMADAS —los píxeles se
sustituyen en el bitmap antes de codificarlo, no hay un rectángulo encima— y una capa de texto invisible generada
del ``Documento`` ya anonimizado. Ningún objeto del original se copia: metadatos Info/XMP, anotaciones,
formularios, adjuntos, JavaScript, marcadores, miniaturas, fuentes con su ToUnicode, imágenes en otra resolución,
objetos huérfanos, firmas y revisiones incrementales no pueden sobrevivir. ``verificar_pdf`` lo COMPRUEBA después
sobre el archivo escrito (estructura, huérfanos, revisión única, texto extraído con pypdfium2 y pikepdf, texto
dentro de las zonas, píxeles de las zonas y, si se da un OCR, re-OCR de la salida). Con residuos, la salida no se
publica (``exigir_verificacion``).

Jamás se registran valores: logs, informe y mensajes de error llevan solo índices y conteos. Lo que NO cubre está
en SEGURIDAD.md (VECTOR 6).
"""

from __future__ import annotations

import bisect
import contextlib
import functools
import io
import logging
import math
import os
import re
import secrets as _secrets
import tempfile
import unicodedata
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from legereocr import limites
from legereocr.tipos import Bloque, Campo, Documento, Linea, Pagina, Palabra

_log = logging.getLogger(__name__)

FORMATO = "legere-anonimizacion/1"
MARCADOR = "[ANONIMIZADO]"
MODOS = ("fiel", "presentable")
MAX_VALORES = 10_000
MAX_CAJAS = 100_000
MARGEN_RELATIVO = 0.15          # del alto de la palabra, a cada lado (ascendentes/descendentes fuera de la caja)
MARGEN_MIN_PX = 2.0
UMBRAL_CERCANO = 0.70           # candidato «ausente» desde el que igual se oculta (un dígito mal leído)
MIN_ALNUM_BUSQUEDA = 4          # valores más cortos no se buscan como texto (ambiguos): solo zona y píxeles
DPI_DEFECTO = 200.0
DPI_MIN, DPI_MAX = 72.0, 600.0
DPI_REOCR = 200.0
ID_MIN_DIGITOS, ID_MAX_DIGITOS = 6, 12
_TOL_RELLENO_MEDIA = 14.0       # |píxel - relleno| medio admitido en la zona quemada (JPEG)
_TOL_RELLENO_P99 = 60.0


class AnonimizacionError(Exception):
    """La verificación halló residuos: la salida NO se publicó. ``informe`` trae el detalle (sin valores)."""

    def __init__(self, mensaje: str, informe: dict | None = None):
        super().__init__(mensaje)
        self.informe = informe or {}


@dataclass
class Zona:
    """Rectángulo a quemar, en px de la imagen corregida de ``pagina`` (ya con margen)."""

    pagina: int
    caja: tuple[float, float, float, float]
    origen: str                      # caja | valor | anclaje | detector:<nombre> | pagina
    referencia: int | None = None    # índice del valor/caja/anclaje (nunca el valor)
    base: tuple[float, float, float, float] | None = None   # caja del dato SIN margen (None: caja explícita)


@dataclass
class Plan:
    zonas: list[Zona] = field(default_factory=list)
    secretos: list[str] = field(default_factory=list)   # textos a buscar en la verificación; NUNCA se serializan
    valores: list[dict] = field(default_factory=list)
    detectores: dict = field(default_factory=dict)
    paginas_enteras: list[int] = field(default_factory=list)
    fiel: list[tuple] = field(default_factory=list)       # (página de salida, índice del origen, ancho_pt, alto_pt)
    # página → (px de la página → px del quemado, {índice en ``zonas``: (zona antes, zona quemada)}); lo llena
    # ``escribir_pdf`` y ``anonimizar_documento`` lo usa para que el texto retirado sea el que la imagen tapa
    recortes: dict = field(default_factory=dict)


@dataclass
class ResultadoAnonimizacion:
    documento: Documento             # anonimizado (texto/JSON seguros para compartir o enviar a un LLM)
    informe: dict
    salida: Path | None = None

    @property
    def ok(self) -> bool:
        return bool(self.informe.get("verificacion", {}).get("ok"))


# ------------------------------------------------------------------ texto canónico y búsqueda de secretos


def _plegar(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).casefold()


_RE_ALNUM = re.compile(r"[^\W_]+")
_RE_PARTES = re.compile(r"\d+|[^\W\d_]+")


def _tokens(s: str) -> list[str]:
    """Tokens plegados (sin acentos, minúsculas), partidos también en el cambio letra↔dígito."""
    salida: list[str] = []
    for t in _RE_ALNUM.findall(_plegar(s)):
        salida.extend(_RE_PARTES.findall(t))
    return salida


class _Buscador:
    """Busca secretos en un texto como corrida de caracteres alfanuméricos (tolera espacios y signos distintos).

    Un objetivo de 6 o más caracteres vale pegado a otras letras o dígitos («NombreAna Sintetica PruebaGomez»,
    «RefX202600000926»); uno de 4 o 5 debe empezar y terminar en borde de token (ambiguo dentro de otro).
    """

    def __init__(self, secretos: Iterable[str]):
        self.objetivos: list[tuple[int, str]] = []
        self.cortos = 0
        for i, s in enumerate(secretos):
            objetivo = "".join(_tokens(s))
            if len(objetivo) >= MIN_ALNUM_BUSQUEDA:
                self.objetivos.append((i, objetivo))
            elif objetivo:
                self.cortos += 1

    def coincidencias(self, toks: list[str]) -> list[tuple[int, int, int]]:
        """``(token_inicial, token_final, índice_del_secreto)`` de cada aparición en ``toks``."""
        return [(k0, k1, i) for _, _, k0, k1, i in self.posiciones(toks)]

    def posiciones(self, toks: list[str]) -> list[tuple[int, int, int, int, int]]:
        """``(inicio, fin, token_inicial, token_final, índice)``; inicio/fin en ``"".join(toks)``."""
        if not toks or not self.objetivos:
            return []
        corrida = "".join(toks)
        inicios, pos = [], 0
        for t in toks:
            inicios.append(pos)
            pos += len(t)
        salida = []
        for i, obj in self.objetivos:
            p = corrida.find(obj)
            while p >= 0:
                fin = p + len(obj)
                k0 = bisect.bisect_right(inicios, p) - 1
                k1 = bisect.bisect_right(inicios, fin - 1) - 1
                if len(obj) >= 6 or (inicios[k0] == p and inicios[k1] + len(toks[k1]) == fin):
                    salida.append((p, fin, k0, k1, i))
                p = corrida.find(obj, p + 1)
        return salida

    def hallados(self, texto: str) -> list[int]:
        return sorted({i for _, _, i in self.coincidencias(_tokens(texto))})


# ------------------------------------------------------------------ detectores genéricos (opt-in)

_MONEDA_ANTES = re.compile(r"(?:[$€£¥]|\b(?:usd|eur|cop|mxn|ars|clp|pen|gbp)\.?)\s*$", re.IGNORECASE)
_RE_CORREO = re.compile(
    r"[\w.+-]{1,64} ?@ ?(?:[A-Za-z0-9-]{1,63} ?\. ?){1,8}[A-Za-z]{2,24}(?![A-Za-z0-9-])")
_RE_TELEFONO = re.compile(
    r"(?<![\w+])(?:\+ ?\d{1,3}[ .-]?)?(?:\(\d{1,4}\)[ .-]?)?\d{1,8}(?:[ .-]\d{1,8}){0,5}(?!\w)")
_RE_IDENTIFICACION = re.compile(
    r"(?<![\d.,])(?:\d{1,3}(?:[.,']\d{3}){1,4}|\d{6,12})(?:-\d)?(?!\w|[.,]\d)")
_RE_IBAN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?(?![A-Za-z0-9])")
_RE_CORRIDA_DIGITOS = re.compile(r"(?<!\d)\d(?:[ -]?\d)*(?!\d)")
_RE_MILES = re.compile(r"\d{1,3}(?:\.\d{3})+")


def _con_moneda(texto: str, inicio: int) -> bool:
    return bool(_MONEDA_ANTES.search(texto[max(0, inicio - 6):inicio]))


def detectar_correo(texto: str) -> list[tuple[int, int]]:
    return [m.span() for m in _RE_CORREO.finditer(texto)]


def detectar_telefono(texto: str) -> list[tuple[int, int]]:
    """7 a 15 dígitos con prefijo internacional, paréntesis o grupos; no montos ni formatos de miles."""
    spans = []
    for m in _RE_TELEFONO.finditer(texto):
        s = m.group()
        n = sum(c.isdigit() for c in s)
        if not 7 <= n <= 15 or _con_moneda(texto, m.start()) or _RE_MILES.fullmatch(s.strip()):
            continue
        spans.append(m.span())
    return spans


def detectar_identificacion(texto: str) -> list[tuple[int, int]]:
    """Número de identificación genérico por longitud (6-12 dígitos, miles y dígito de control opcionales).

    No valida un dígito verificador de ningún país (eso es del dominio); excluye montos con símbolo de moneda.
    """
    spans = []
    for m in _RE_IDENTIFICACION.finditer(texto):
        cuerpo = m.group().split("-")[0]
        n = sum(c.isdigit() for c in cuerpo)
        if ID_MIN_DIGITOS <= n <= ID_MAX_DIGITOS and not _con_moneda(texto, m.start()):
            spans.append(m.span())
    return spans


def _iban_valido(s: str) -> bool:
    s = s.replace(" ", "")
    if not 15 <= len(s) <= 34:
        return False
    reordenado = s[4:] + s[:4]
    try:
        numero = "".join(str(int(c, 36)) for c in reordenado)
    except ValueError:
        return False
    return int(numero) % 97 == 1


def detectar_iban(texto: str) -> list[tuple[int, int]]:
    return [m.span() for m in _RE_IBAN.finditer(texto) if _iban_valido(m.group())]


def luhn_valido(digitos: str) -> bool:
    if not digitos.isdigit():
        return False
    total = 0
    for i, c in enumerate(reversed(digitos)):
        d = int(c)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def detectar_tarjeta(texto: str) -> list[tuple[int, int]]:
    """13-19 dígitos (grupos con espacio o guion) con Luhn válido; ventanas de grupos dentro de corridas largas."""
    spans = []
    for m in _RE_CORRIDA_DIGITOS.finditer(texto):
        grupos = [(g.start() + m.start(), g.end() + m.start()) for g in re.finditer(r"\d+", m.group())]
        i = 0
        while i < len(grupos):
            # ventana de grupos contiguos de hasta 19 dígitos (lineal: nunca crece más allá)
            mejor, n, j = None, 0, i
            while j < len(grupos) and n + (grupos[j][1] - grupos[j][0]) <= 19:
                n += grupos[j][1] - grupos[j][0]
                if n >= 13:
                    d = re.sub(r"\D", "", texto[grupos[i][0]:grupos[j][1]])
                    if luhn_valido(d):
                        mejor = j
                j += 1
            if mejor is not None:
                spans.append((grupos[i][0], grupos[mejor][1]))
                i = mejor + 1
            else:
                i += 1
    return spans


DETECTORES: dict[str, Callable[[str], list[tuple[int, int]]]] = {
    "correo": detectar_correo,
    "telefono": detectar_telefono,
    "identificacion": detectar_identificacion,
    "iban": detectar_iban,
    "tarjeta": detectar_tarjeta,
}


def resolver_detectores(nombres: Iterable, extra: dict | None = None) -> dict[str, Callable]:
    """``{nombre: función}`` de los detectores pedidos (nombres del núcleo, de ``extra`` o callables)."""
    disponibles = {**DETECTORES, **(extra or {})}
    salida: dict[str, Callable] = {}
    for d in nombres or ():
        if callable(d):
            salida[getattr(d, "__name__", f"detector_{len(salida)}")] = d
            continue
        nombre = str(d).strip().lower()
        if nombre == "todos":
            salida.update(DETECTORES)
            continue
        if nombre not in disponibles:
            raise ValueError(f"detector desconocido: {nombre!r} (disponibles: {', '.join(sorted(disponibles))})")
        salida[nombre] = disponibles[nombre]
    return salida


# ------------------------------------------------------------------ geometría


def _finita(caja) -> tuple[float, float, float, float] | None:
    try:
        x0, y0, x1, y1 = (float(v) for v in caja)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _intersecta(a, b) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _con_margen(caja, pagina: Pagina, relativo: float, minimo: float = MARGEN_MIN_PX):
    x0, y0, x1, y1 = caja
    m = max(minimo, relativo * (y1 - y0))
    x0, y0, x1, y1 = x0 - m, y0 - m, x1 + m, y1 + m
    if pagina.ancho > 0 and pagina.alto > 0:
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(pagina.ancho), x1), min(float(pagina.alto), y1)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _union(cajas):
    cajas = [c for c in cajas if c is not None]
    if not cajas:
        return None
    return (min(c[0] for c in cajas), min(c[1] for c in cajas), max(c[2] for c in cajas), max(c[3] for c in cajas))


# ------------------------------------------------------------------ plan: qué se oculta


def _texto_con_offsets(linea: Linea) -> tuple[str, list[tuple[int, int, int]]]:
    if linea.palabras:
        partes, offs, pos = [], [], 0
        for k, p in enumerate(linea.palabras):
            if partes:
                pos += 1
            offs.append((pos, pos + len(p.texto), k))
            partes.append(p.texto)
            pos += len(p.texto)
        return " ".join(partes), offs
    return linea.texto, [(0, len(linea.texto), -1)]


def _cajas_coincidencia(pagina: Pagina, coincidencia) -> list:
    """Cajas de palabras ENTERAS de una coincidencia (más seguro que la sub-caja proporcional)."""
    get = coincidencia.get if isinstance(coincidencia, dict) else (lambda k, d=None: getattr(coincidencia, k, d))
    cajas = []
    for par in get("palabras") or []:
        try:
            li, pi = int(par[0]), int(par[1])
            cajas.append(_finita(pagina.lineas[li].palabras[pi].caja))
        except (IndexError, TypeError, ValueError):
            continue
    if not cajas:
        for li in get("lineas") or []:
            try:
                cajas.append(_finita(pagina.lineas[int(li)].caja))
            except (IndexError, TypeError, ValueError):
                continue
    if not cajas and get("caja") is not None:
        cajas.append(_finita(get("caja")))
    return [c for c in cajas if c is not None]


def planificar(doc: Documento, *, valores: Iterable = (), anclajes: Iterable = (), cajas: Iterable = (),
               detectores: Iterable = (), extra_detectores: dict | None = None, umbral: float = 0.80,
               umbral_cercano: float = UMBRAL_CERCANO, margen: float = MARGEN_RELATIVO) -> Plan:
    """Calcula las zonas a quemar y los secretos a verificar. No toca ``doc``."""
    from legereocr import anclaje

    valores, anclajes, cajas = list(valores or ()), list(anclajes or ()), list(cajas or ())
    if len(valores) + len(anclajes) > MAX_VALORES:
        raise ValueError(f"demasiados valores/anclajes (máximo {MAX_VALORES})")
    if len(cajas) > MAX_CAJAS:
        raise ValueError(f"demasiadas cajas (máximo {MAX_CAJAS})")
    funciones = resolver_detectores(detectores, extra_detectores)
    paginas = {p.indice: p for p in doc.paginas}
    plan = Plan()

    def agregar(indice: int, caja, origen: str, ref: int | None, rel: float) -> bool:
        pagina = paginas.get(indice)
        if pagina is None or caja is None:
            return False
        z = _con_margen(caja, pagina, rel, MARGEN_MIN_PX if rel > 0 else 1.0)
        if z is None:
            return False
        if origen == "barrido" and any(e[0] <= z[0] and e[1] <= z[1] and e[2] >= z[2] and e[3] >= z[3]
                                       for e in por_pagina.get(indice, ())):
            return True                          # ya cubierta por otra zona
        plan.zonas.append(Zona(indice, z, origen, ref, None if origen == "caja" else tuple(caja)))
        por_pagina.setdefault(indice, []).append(z)
        return True

    por_pagina: dict[int, list] = {}

    indice_doc = anclaje.indexar(doc) if valores else None
    for i, valor in enumerate(valores):
        estado = {"indice": i, "estado": "no_ubicado", "ocurrencias": 0, "cercanas": 0}
        try:
            texto = anclaje._texto_valor(valor)
            # exhaustivo: una aparición exacta no impide hallar OTRA mal leída («Prueha» junto a «Prueba»); el
            # umbral baja al cercano para quemar todo candidato desde él, no solo el mejor de un «ausente»
            res = anclaje.ubicar(indice_doc, texto, umbral=min(umbral, umbral_cercano),
                                 max_coincidencias=MAX_CAJAS, exhaustivo=True)
        except (ValueError, TypeError):
            estado["estado"] = "invalido"           # sin el mensaje: podría citar el valor
            plan.valores.append(estado)
            continue
        plan.secretos.append(texto)
        candidatas = list(res.coincidencias)
        estado["cercanas"] = sum(1 for c in candidatas if c.puntaje < umbral)
        for c in candidatas:
            pagina = paginas.get(c.pagina)
            if pagina is not None and sum(agregar(c.pagina, cj, "valor", i, margen)
                                          for cj in _cajas_coincidencia(pagina, c)):
                estado["ocurrencias"] += 1
        if estado["ocurrencias"]:
            estado["estado"] = "ubicado"
        plan.valores.append(estado)

    for i, a in enumerate(anclajes):
        get = a.get if isinstance(a, dict) else (lambda k, d=None, a=a: getattr(a, k, d))
        coincidencias = get("coincidencias")
        if coincidencias is None and get("pagina") is not None:
            coincidencias = [a]                    # una Coincidencia suelta
        if get("estado") == "ausente" and get("mejor") is not None:
            coincidencias = [*(coincidencias or []), get("mejor")]
        if isinstance(get("valor"), str) and get("valor"):
            plan.secretos.append(get("valor"))
        n = 0
        for c in coincidencias or []:
            cg = c.get if isinstance(c, dict) else (lambda k, d=None, c=c: getattr(c, k, d))
            try:
                indice = int(cg("pagina"))
            except (TypeError, ValueError):
                continue
            pagina = paginas.get(indice)
            if pagina is not None and sum(agregar(indice, cj, "anclaje", i, margen)
                                          for cj in _cajas_coincidencia(pagina, c)):
                n += 1
        plan.valores.append({"indice": len(valores) + i, "estado": "ubicado" if n else "no_ubicado",
                             "ocurrencias": n, "cercanas": 0, "origen": "anclaje"})

    for i, item in enumerate(cajas):
        try:
            if isinstance(item, dict):
                indice, caja = int(item["pagina"]), item["caja"]
            else:
                indice, caja = int(item[0]), item[1]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"caja #{i} mal formada: se espera (pagina, (x0, y0, x1, y1))") from exc
        if not agregar(indice, _finita(caja), "caja", i, 0.0):
            raise ValueError(f"caja #{i} inválida o fuera del documento (coordenadas finitas, x1 > x0, y1 > y0)")

    for nombre, funcion in funciones.items():
        n = 0
        for pagina in doc.paginas:
            for linea in pagina.lineas:
                texto, offs = _texto_con_offsets(linea)
                for a, b in funcion(texto):
                    tocadas = [k for (oa, ob, k) in offs if ob > a and oa < b]
                    if not tocadas:
                        continue
                    cajas_m = ([_finita(linea.palabras[k].caja) for k in tocadas] if tocadas[0] >= 0
                               else [_finita(linea.caja)])
                    if agregar(pagina.indice, _union(cajas_m), f"detector:{nombre}", None, margen):
                        plan.secretos.append(texto[a:b])
                        n += 1
        plan.detectores[nombre] = n

    # barrido: toda aparición textual de un secreto que ubicar/anclajes/detectores no cubrieron (otro formato,
    # tope de coincidencias, línea con texto distinto de sus palabras) también se quema
    buscador = _Buscador(plan.secretos)
    for pagina in doc.paginas if buscador.objetivos else ():
        for linea in pagina.lineas:
            if linea.palabras:
                toks, duenos = [], []
                for k, p in enumerate(linea.palabras):
                    for t in _tokens(p.texto):
                        toks.append(t)
                        duenos.append(k)
                for a, b, i in buscador.coincidencias(toks):
                    agregar(pagina.indice, _union([_finita(linea.palabras[k].caja) for k in set(duenos[a:b + 1])]),
                            "barrido", i, margen)
                if " ".join(p.texto for p in linea.palabras) == linea.texto:
                    continue
            if buscador.hallados(linea.texto):
                agregar(pagina.indice, _finita(linea.caja), "barrido", None, margen)

    for pagina in doc.paginas:
        if "error" in (pagina.diagnostico or {}) or pagina.ancho <= 0 or pagina.alto <= 0:
            plan.paginas_enteras.append(pagina.indice)   # ilegible: no se puede responder por su contenido
    return plan


# ------------------------------------------------------------------ documento anonimizado (texto / JSON)


def _diag_seguro(diag: dict | None) -> dict:
    """Solo escalares numéricos/booleanos: el diagnóstico puede traer texto del documento o rutas."""
    return {k: v for k, v in (diag or {}).items()
            if isinstance(k, str) and isinstance(v, (bool, int, float)) and not (
                isinstance(v, float) and not math.isfinite(v))}


def anonimizar_documento(doc: Documento, plan: Plan, marcador: str | None = MARCADOR,
                         ruta: str = "", estadisticas: dict | None = None) -> Documento:
    """Copia de ``doc`` sin el texto bajo las zonas (``marcador`` en su lugar; ``None`` = sin rastro).

    Una palabra que toca una zona sale ENTERA; una línea sin palabras que toca una zona sale entera (donde
    ``escribir_pdf`` recortó la zona contra una línea vecina, cuenta la zona quemada: ``_criterio_retiro``). Bloques se
    re-enlazan a las líneas nuevas; campos, etiquetas y fórmulas que tocan una zona o contienen un secreto se
    vacían; tablas, figuras y el diagnóstico de texto NO se copian (solo escalares numéricos).
    """
    buscador = _Buscador(plan.secretos)
    retira = _criterio_retiro(plan)
    enteras = set(plan.paginas_enteras)
    est = estadisticas if estadisticas is not None else {}
    est.setdefault("palabras_retiradas", 0)
    est.setdefault("lineas_retiradas", 0)
    est.setdefault("campos_vaciados", 0)

    paginas = []
    for pagina in doc.paginas:
        toca = functools.partial(retira, pagina.indice)
        nuevas: list[Linea] = []
        mapa: dict[int, Linea] = {}
        for linea in ([] if pagina.indice in enteras else pagina.lineas):
            nueva = _anonimizar_linea(linea, toca, marcador, buscador, est)
            if nueva is not None:
                nuevas.append(nueva)
                mapa[id(linea)] = nueva
        if pagina.indice in enteras:
            est["lineas_retiradas"] += len(pagina.lineas)
        bloques = []
        for b in pagina.bloques:
            ls = [mapa[id(l)] for l in b.lineas if id(l) in mapa]
            if ls:
                bloques.append(Bloque(tipo=b.tipo, caja=b.caja, lineas=ls))
        campos = []
        for c in pagina.campos:
            texto_valor = f"{c.valor} {c.valor_original or ''}"
            vaciar_v = toca(c.caja_valor, texto_valor) or bool(buscador.hallados(texto_valor))
            vaciar_e = toca(c.caja_etiqueta, c.etiqueta) or bool(buscador.hallados(c.etiqueta))
            if vaciar_v or vaciar_e:
                est["campos_vaciados"] += 1
            campos.append(Campo(etiqueta=(marcador or "") if vaciar_e else c.etiqueta,
                                valor=(marcador or "") if vaciar_v else c.valor,
                                caja_etiqueta=c.caja_etiqueta, caja_valor=c.caja_valor, confianza=c.confianza,
                                tipo=c.tipo, valido=None if vaciar_v else c.valido,
                                corregido=False if vaciar_v else c.corregido,
                                valor_original=None if vaciar_v else c.valor_original))
        formulas = [f for f in pagina.formulas if not toca(f.caja, f.latex) and not buscador.hallados(f.latex)]
        paginas.append(Pagina(indice=pagina.indice, ancho=pagina.ancho, alto=pagina.alto, lineas=nuevas,
                              transformacion=pagina.transformacion, origen_texto=pagina.origen_texto,
                              diagnostico=_diag_seguro(pagina.diagnostico), tiempo_ms=pagina.tiempo_ms,
                              bloques=bloques, campos=campos if pagina.indice not in enteras else [],
                              formulas=formulas if pagina.indice not in enteras else [],
                              calidad=_diag_seguro(pagina.calidad)))
    return Documento(paginas=paginas, ruta=ruta, version_pipeline=doc.version_pipeline,
                     diagnostico={"anonimizado": True})


def _criterio_retiro(plan: Plan) -> Callable:
    """``retira(pagina, caja, texto)``: si el texto con esa caja sale del texto anonimizado.

    Sale lo que toca una zona. Donde el quemado recortó la zona contra la tinta de una línea vecina
    (``plan.recortes``), lo que solo toca la franja recortada sigue visible en la imagen y se conserva, salvo que
    sea del dato o quede tapada: su centro cae en la franja de la caja del dato o su caja llega a la mitad de esa
    franja, toca el quemado sin tener el centro del lado recortado, o alguno de sus tokens es de un secreto. Ante
    cualquier duda (caja inválida, mapeo que falla), sale.
    """
    por_pagina: dict[int, list] = {}
    for k, z in enumerate(plan.zonas):
        por_pagina.setdefault(z.pagina, []).append((k, z))
    tokens_secretos = {t for s in plan.secretos for t in _tokens(s)}

    def retira(indice: int, caja, texto) -> bool:
        zs = por_pagina.get(indice)
        if not zs:
            return False
        c = _finita(caja)
        if c is None:
            return True
        mapear, quemadas = plan.recortes.get(indice, (None, {}))
        for k, z in zs:
            if not _intersecta(c, z.caja):
                continue
            recorte, base = quemadas.get(k), _finita(z.base)
            if recorte is None or base is None or mapear is None:
                return True
            antes, q = recorte
            try:
                cm, bm = mapear(c), mapear(base)
                centro, centro_dato = (cm[1] + cm[3]) / 2, (bm[1] + bm[3]) / 2
                if bm[1] <= centro <= bm[3] or cm[1] <= centro_dato <= cm[3]:
                    return True                        # del renglón del dato
                # la caja del OCR viene inflada (unclip) y asoma bajo el quemado aunque su tinta quede fuera: en el
                # lado recortado cuenta su centro, como en el recorte; en el otro, la regla de siempre
                vecina = (q[1] > antes[1] and centro < q[1]) or (q[3] < antes[3] and centro > q[3])
                if _intersecta(cm, q) and not vecina:
                    return True
            except Exception:
                return True
            if tokens_secretos.intersection(_tokens(texto if isinstance(texto, str) else "")):
                return True
        return False

    return retira


def _anonimizar_linea(linea: Linea, toca: Callable, marcador, buscador, est) -> Linea | None:
    if not linea.palabras:
        if toca(linea.caja, linea.texto) or buscador.hallados(linea.texto):
            est["lineas_retiradas"] += 1
            if marcador is None:
                return None
            return Linea(texto=marcador, caja=linea.caja, confianza=1.0,
                         palabras=[Palabra(marcador, linea.caja, 1.0)], orden=linea.orden)
        return linea
    palabras: list[Palabra] = []
    corrida: list = []
    retiradas = 0

    def cerrar_corrida():
        if corrida and marcador is not None:
            palabras.append(Palabra(marcador, _union([_finita(c) for c in corrida]) or corrida[0], 1.0))
        corrida.clear()

    for p in linea.palabras:
        if toca(p.caja, p.texto):
            corrida.append(p.caja)
            retiradas += 1
        else:
            cerrar_corrida()
            palabras.append(p)
    cerrar_corrida()
    texto = " ".join(p.texto for p in palabras)
    if not retiradas and not buscador.hallados(linea.texto) and not buscador.hallados(texto):
        return linea
    if buscador.hallados(texto):
        # el secreto sigue en palabras FUERA de toda zona (defensa en profundidad): fuera la línea entera
        retiradas = len(linea.palabras)
        palabras = [Palabra(marcador, linea.caja, 1.0)] if marcador is not None else []
        texto = marcador or ""
    est["palabras_retiradas"] += retiradas
    if not palabras:
        est["lineas_retiradas"] += 1
        return None
    return Linea(texto=texto, caja=linea.caja, confianza=linea.confianza, palabras=palabras, orden=linea.orden)


def texto_plano(doc: Documento) -> str:
    """Texto del documento anonimizado, página a página (lo que se enviaría a un LLM)."""
    return "\n\n".join("\n".join(l.texto for l in p.lineas) for p in doc.paginas)


# ------------------------------------------------------------------ PDF reconstruido


def _pb():
    """El MÓDULO ``salidas.pdf_buscable`` (el atributo del paquete es la función re-exportada)."""
    import importlib
    return importlib.import_module("legereocr.salidas.pdf_buscable")


def quemar(imagen: np.ndarray, cajas_px: Iterable, relleno=(0, 0, 0)) -> np.ndarray:
    """Copia de ``imagen`` con los rectángulos (x0, y0, x1, y1) SUSTITUIDOS por ``relleno`` (BGR)."""
    salida = np.array(imagen, copy=True)
    alto, ancho = salida.shape[:2]
    valor = (int(round(0.114 * relleno[0] + 0.587 * relleno[1] + 0.299 * relleno[2]))
             if salida.ndim == 2 else tuple(int(v) for v in relleno[:salida.shape[2]]))
    for caja in cajas_px:
        x0, y0 = max(0, int(math.floor(caja[0]))), max(0, int(math.floor(caja[1])))
        x1, y1 = min(ancho, int(math.ceil(caja[2]))), min(alto, int(math.ceil(caja[3])))
        if x1 > x0 and y1 > y0:
            salida[y0:y1, x0:x1] = valor
    return salida


def _bgr(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return np.ascontiguousarray(arr)


# Las cajas de DBNet vienen infladas (unclip): la de una línea se mete en la de su vecina y el margen de la zona
# termina quemando la tinta de la línea de al lado, que no es un dato. El borde de la zona se corre SOLO cuando la
# tinta lo prueba; ante cualquier duda queda la zona entera (tapar de más, nunca filtrar).
TINTA_RECORTE_MIN = 20              # diferencia mínima con el fondo (0-255) que cuenta como tinta al recortar
TINTA_RECORTE_FRACCION = 0.25       # ... o esta fracción del contraste fondo-tinta de la zona, si es mayor


def _borde_superior_libre(gris: np.ndarray, zona, base, vecinas) -> float:
    """Nuevo borde superior de ``zona`` (px) que deja fuera la tinta de una línea vecina de ARRIBA no ocultada.

    Solo se retiran filas de la caja de esa vecina que no pasan la mitad de su solape con la caja del dato
    (``base``; el unclip infla las dos por igual, así que la tinta del dato queda del otro lado), y solo si toda
    su tinta es un trazo que sigue por encima de la zona (la vecina que se mete): el borde nuevo es la primera
    fila sin tinta debajo de ese trazo. Si no, devuelve el borde de hoy.
    """
    x0, x1 = max(0, int(math.floor(zona[0]))), min(gris.shape[1], int(math.ceil(zona[2])))
    r0, r1 = int(math.floor(zona[1])), min(gris.shape[0], int(math.ceil(zona[3])))
    arriba = [l for l in vecinas if min(l[2], zona[2]) > max(l[0], zona[0]) and (l[1] + l[3]) / 2 < base[1]
              and l[3] > zona[1]]
    if x1 <= x0 or r0 < 1 or r1 <= r0 or not arriba:
        return zona[1]
    tope = int(math.floor(max(l[3] if l[3] <= base[1] else (base[1] + l[3]) / 2 for l in arriba)))
    if tope <= r0:
        return zona[1]
    import cv2
    region = gris[r0:r1, x0:x1]
    fondo, oscuro = float(np.percentile(region, 90)), float(np.percentile(region, 1))
    umbral = fondo - max(TINTA_RECORTE_MIN, TINTA_RECORTE_FRACCION * (fondo - oscuro))
    k = min(r0, max(2, tope - r0))                    # filas de contexto encima de la zona
    banda = gris[r0 - k:tope + 1, x0:x1] < umbral
    perfil = banda[k:].any(axis=1)                    # filas r0..tope
    if not perfil[0] or not banda[k - 1].any():
        return zona[1]                                # el borde no corta un trazo que venga de arriba
    vacias = np.flatnonzero(~perfil)
    if not len(vacias):
        return zona[1]
    e = int(vacias[0])
    _, lab = cv2.connectedComponents(banda[:k + e].astype(np.uint8), connectivity=8)
    retirada, contexto = set(np.unique(lab[k:])) - {0}, set(np.unique(lab[:k])) - {0}
    if not retirada <= contexto:
        return zona[1]                                # tinta suelta en las filas a retirar: podría ser del dato
    return float(r0 + e)


def _recortar_a_vecinas(imagen: np.ndarray, zonas: list, bases: list, lineas: list) -> list:
    """Zonas (px de ``imagen``) sin la tinta de las líneas vecinas que el margen se comía.

    ``bases``: la caja del dato de cada zona sin margen (``None`` = no se toca); ``lineas``: las cajas de todas
    las líneas de la página en px de ``imagen``. Solo corre los bordes de arriba y de abajo y solo retira tinta
    que sigue fuera de la zona: la del dato nunca queda fuera. Si la vecina también trae un dato, a ese lo
    cubre su propia zona.
    """
    if imagen is None or not getattr(imagen, "size", 0) or not lineas or all(b is None for b in bases):
        return list(zonas)
    gris = imagen if imagen.ndim == 2 else imagen[:, :, :3].min(axis=2)
    alto = gris.shape[0]
    volteada = gris[::-1]
    lineas_v = [(l[0], alto - l[3], l[2], alto - l[1]) for l in lineas]
    salida = []
    for z, b in zip(zonas, bases):
        if b is None:
            salida.append(z)
            continue
        y0 = _borde_superior_libre(gris, z, b, lineas)
        y1 = alto - _borde_superior_libre(volteada, (z[0], alto - z[3], z[2], alto - z[1]),
                                          (b[0], alto - b[3], b[2], alto - b[1]), lineas_v)
        salida.append((z[0], y0, z[2], y1) if y1 > y0 else z)
    return salida


class _Renderizador:
    """Renderiza páginas del origen con pdfium (PDF, o el PDF base de una imagen), con los límites de entrada."""

    def __init__(self, origen: Path, doc: Documento, password: str | None, pila: contextlib.ExitStack):
        self.origen, self.doc, self.password, self.pila = origen, doc, password, pila
        self._pdf = None

    def _abrir(self):
        if self._pdf is None:
            import pypdfium2 as pdfium
            from legereocr.ingesta import EXTENSIONES_IMAGEN
            from legereocr.ingesta.pdf import _BLOQUEO_PDFIUM

            limites.verificar_bytes(self.origen.stat().st_size, origen="origen a anonimizar")
            ext = self.origen.suffix.lower()
            if ext == ".pdf":
                from legereocr.ingesta.estructura import verificar as verificar_estructura
                verificar_estructura(self.origen)
                self._pdf = pdfium.PdfDocument(str(self.origen), password=self.password)
            elif ext in EXTENSIONES_IMAGEN:
                from legereocr.salidas.pdf_buscable import _pdf_desde_imagen
                diags = {p.indice: p.diagnostico or {} for p in self.doc.paginas}
                with contextlib.ExitStack() as interna:
                    base = _pdf_desde_imagen(self.origen, diags, interna)
                    buf = io.BytesIO()
                    base.save(buf)
                self._pdf = pdfium.PdfDocument(buf.getvalue())
            else:
                raise ValueError(f"origen no soportado para anonimizar: extensión '{ext}'")
            pdf = self._pdf

            def cerrar():
                with _BLOQUEO_PDFIUM:
                    pdf.close()
            self.pila.callback(cerrar)
            limites.verificar_paginas(len(self._pdf), origen="origen a anonimizar")
            if ext == ".pdf":
                # pdfium analiza el contenido al abrir cada página: presupuesto de todas antes
                from legereocr.ingesta.pdf import verificar_contenido
                for i in range(len(self._pdf)):
                    verificar_contenido(self.origen, i, self.password)
        return self._pdf

    def tamano_pt(self, indice: int) -> tuple[float, float]:
        from legereocr.ingesta.pdf import _BLOQUEO_PDFIUM
        with _BLOQUEO_PDFIUM:
            return self._abrir()[indice].get_size()

    def render(self, indice: int, ancho_pt: float, alto_pt: float, dpi: float) -> np.ndarray:
        # pdfium NO es thread-safe: el mismo candado que la ingesta, aunque los documentos sean distintos
        from legereocr.ingesta.pdf import _BLOQUEO_PDFIUM
        with _BLOQUEO_PDFIUM:
            return self._render(indice, ancho_pt, alto_pt, dpi)

    def _render(self, indice: int, ancho_pt: float, alto_pt: float, dpi: float) -> np.ndarray:
        import cv2
        pdf = self._abrir()
        if not 0 <= indice < len(pdf):
            raise ValueError(f"la página {indice} del documento no existe en el origen")
        ancho, alto = max(1, round(ancho_pt * dpi / 72)), max(1, round(alto_pt * dpi / 72))
        limites.verificar_pixeles(ancho, alto, origen=f"página {indice} (render para anonimizar)")
        pagina = pdf[indice]
        w_pt, h_pt = pagina.get_size()
        limites.verificar_pixeles(max(1, round(w_pt * dpi / 72)), max(1, round(h_pt * dpi / 72)),
                                  origen=f"página {indice} (render para anonimizar)")
        from legereocr.ingesta.pdf import _pixeles_imagenes   # tope de imágenes embebidas, como la ingesta
        fuente = (str(self.origen), indice, self.password) if self.origen.suffix.lower() == ".pdf" else None
        limites.verificar_pixeles_pagina(_pixeles_imagenes(pagina, fuente), origen=f"página {indice} (anonimizar)")
        # sin anotaciones: su contenido (notas, sellos, apariencias de formularios) no pasa a la salida
        bitmap = pagina.render(scale=dpi / 72.0, draw_annots=False)
        try:
            arr = _bgr(np.array(bitmap.to_numpy(), copy=True))
        finally:
            bitmap.close()
        if arr.shape[1] != ancho or arr.shape[0] != alto:
            arr = cv2.resize(arr, (ancho, alto), interpolation=cv2.INTER_AREA)
        return arr

    def ampliar_por_tinta(self, indice: int, zonas_pt: list, ancho_pt: float, alto_pt: float,
                          dpi: float) -> list:
        """Agranda cada zona (pt, arriba-izquierda) hasta cubrir la tinta de los caracteres del origen cuyo centro
        cae en ella: el trazo grueso y el glifo Type3 que se sale de su caja quedan dentro de lo quemado."""
        if not zonas_pt or self.origen.suffix.lower() != ".pdf":
            return zonas_pt
        from legereocr.ingesta.pdf import _BLOQUEO_PDFIUM
        zona_de: dict[int, int] = {}

        def marcar(k, caja, ancho, alto):
            cx = (caja[0] + caja[2]) / 2 * ancho_pt / ancho
            cy = (caja[1] + caja[3]) / 2 * alto_pt / alto
            for i, z in enumerate(zonas_pt):
                if z[0] <= cx <= z[2] and z[1] <= cy <= z[3]:
                    zona_de[k] = i
                    return True
            return False

        with _BLOQUEO_PDFIUM:
            pg = self._abrir()[indice]
            tp = pg.get_textpage()
            try:
                xs, ys, ks, ancho, alto = _tinta_marcada(pg, tp, dpi / 72.0, marcar)
            finally:
                tp.close()
        if not len(xs):
            return zonas_pt
        fx, fy = ancho_pt / ancho, alto_pt / alto
        margen = max(2.0 * fx, 0.75)
        de_zona = np.array([zona_de[int(k)] for k in ks], dtype=np.int64)
        nuevas = list(zonas_pt)
        for i in np.unique(de_zona):
            sel = de_zona == i
            z = nuevas[int(i)]
            nuevas[int(i)] = (min(z[0], float(xs[sel].min()) * fx - margen),
                              min(z[1], float(ys[sel].min()) * fy - margen),
                              max(z[2], float(xs[sel].max() + 1) * fx + margen),
                              max(z[3], float(ys[sel].max() + 1) * fy + margen))
        return nuevas


def _pagina_raster(pdf, imagen: np.ndarray, ancho_pt: float, alto_pt: float, cuerpo: str | None,
                   fuente, mrc_lite: bool):
    """Página nueva: SOLO la imagen (ya quemada) a página completa + texto invisible. Devuelve la fuente."""
    from pikepdf import Dictionary, Name, Stream
    pb = _pb()

    alto_px, ancho_px = imagen.shape[:2]
    from legereocr.salidas._comun import pagina_en_blanco
    pagina_pdf = pagina_en_blanco(pdf, ancho_pt, alto_pt)
    xobjetos = Dictionary()
    cm = f"{pb._num(ancho_pt)} 0 0 {pb._num(alto_pt)} 0 0 cm"
    if mrc_lite:
        fondo, tinta = pb._capas_mrc(imagen)
        xobjetos.ImF = pdf.make_indirect(fondo(pdf))
        xobjetos.ImT = pdf.make_indirect(tinta(pdf))
        partes = ["q", f"q {cm} /ImF Do Q", "0 g", f"q {cm} /ImT Do Q", "Q"]
    else:
        datos, modo = pb._jpeg_de_imagen(imagen, pb._JPEG_CALIDAD_PRESENTABLE)
        xobjetos.ImF = pdf.make_indirect(pb._xobjeto_jpeg(pdf, datos, modo, ancho_px, alto_px))
        partes = ["q", f"{cm} /ImF Do", "Q"]
    pagina_pdf.obj.Resources = Dictionary(XObject=xobjetos)
    if cuerpo is not None:
        if fuente is None:
            fuente = pb._crear_fuente(pdf)
        pagina_pdf.add_resource(fuente, Name.Font, name=Name("/fLegere"))
        partes.append(cuerpo)
    pagina_pdf.obj.Contents = pdf.make_indirect(Stream(pdf, ("\n".join(partes) + "\n").encode("ascii")))
    return fuente


def _dpi_render(pagina: Pagina, dpi: float | None) -> float:
    if dpi is None:
        try:
            dpi = float((pagina.diagnostico or {}).get("dpi_efectivo") or DPI_DEFECTO)
        except (TypeError, ValueError):
            dpi = DPI_DEFECTO
    if not math.isfinite(dpi):
        dpi = DPI_DEFECTO
    return min(DPI_MAX, max(DPI_MIN, dpi))


# Tinta de un glifo fuera de su caja de carácter: un trazo grueso (``2 Tr 10 w``) o un glifo Type3 que dibuja
# fuera de su bbox. La caja de pdfium no la ve; se mide en el render.
UMBRAL_TINTA = 48                   # diferencia (0-255, canal máximo) que cuenta como tinta
DPI_VERIFICAR_TINTA = 150.0
SESGO_TINTA_PT = 2.0
_TOPE_ASIGNACION = 50_000_000       # píxeles × caracteres; por encima, toda la tinta cuenta como marcada


def _render_rgb(pg, escala: float) -> np.ndarray:
    bitmap = pg.render(scale=escala, draw_annots=False)
    try:
        return np.array(bitmap.to_numpy()[:, :, :3], dtype=np.int16, copy=True)
    finally:
        bitmap.close()


def _caja_dispositivo(pg, caja, ancho: int, alto: int):
    """Caja ``(l, b, r, t)`` de la página → ``(x0, y0, x1, y1)`` en px de un render ``ancho`` × ``alto``."""
    import ctypes

    import pypdfium2.raw as pdfium_c
    esc = 8                                          # FPDF_PageToDevice devuelve enteros: 1/8 px
    xs, ys = [], []
    for x, y in ((caja[0], caja[1]), (caja[2], caja[3]), (caja[0], caja[3]), (caja[2], caja[1])):
        dx, dy = ctypes.c_int(), ctypes.c_int()
        if not pdfium_c.FPDF_PageToDevice(pg, 0, 0, ancho * esc, alto * esc, 0, x, y,
                                          ctypes.byref(dx), ctypes.byref(dy)):
            return None
        xs.append(dx.value / esc)
        ys.append(dy.value / esc)
    return min(xs), min(ys), max(xs), max(ys)


def _tinta_marcada(pg, tp, escala: float, marcar: Callable) -> tuple:
    """Píxeles de tinta de los caracteres que ``marcar(k, caja_px, ancho, alto)`` elige, en un render a ``escala``.

    Render con y sin los objetos de texto que contienen algún carácter marcado (modo invisible en memoria,
    restaurado al salir). Cada píxel que cambia es tinta de esos objetos y se asigna al carácter de esos objetos
    cuya caja está más cerca: cuenta si ese carácter está marcado. Devuelve ``(xs, ys, k, ancho, alto)``.
    Llamar con ``_BLOQUEO_PDFIUM`` tomado.
    """
    import ctypes

    import pypdfium2.raw as pdfium_c
    con = _render_rgb(pg, escala)
    alto, ancho = con.shape[:2]
    vacio = np.empty(0, dtype=np.int64)
    cajas: dict[int, tuple] = {}
    objetos: dict[int, object] = {}
    for k in range(tp.count_chars()):
        objeto = pdfium_c.FPDFText_GetTextObject(tp, k)
        if not objeto or chr(pdfium_c.FPDFText_GetUnicode(tp, k)).isspace():
            continue                                 # un espacio no tiene tinta propia: no atrae la ajena
        caja = _caja_dispositivo(pg, tp.get_charbox(k), ancho, alto)
        if caja is not None:
            cajas[k], objetos[k] = caja, objeto
    marcados = {k for k, caja in cajas.items() if marcar(k, caja, ancho, alto)}
    if not marcados:
        return vacio, vacio, vacio, ancho, alto

    def direccion(objeto):
        return ctypes.cast(objeto, ctypes.c_void_p).value

    tocados = {direccion(objetos[k]): objetos[k] for k in marcados}
    modos = {d: pdfium_c.FPDFTextObj_GetTextRenderMode(o) for d, o in tocados.items()}
    try:
        for o in tocados.values():
            pdfium_c.FPDFTextObj_SetTextRenderMode(o, pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE)
        sin = _render_rgb(pg, escala)
    finally:
        for d, o in tocados.items():
            pdfium_c.FPDFTextObj_SetTextRenderMode(o, modos[d])
    ys, xs = np.nonzero(np.abs(con - sin).max(axis=2) > UMBRAL_TINTA)
    del con, sin
    alcance = np.array([k for k in cajas if direccion(objetos[k]) in tocados], dtype=np.int64)
    if len(xs) * len(alcance) > _TOPE_ASIGNACION:
        return xs, ys, np.full(len(xs), next(iter(marcados)), dtype=np.int64), ancho, alto
    c = np.array([cajas[int(k)] for k in alcance], dtype=np.float32)
    # la frontera entre un carácter marcado y su vecino se corre hacia el vecino: el halo de un trazo grueso
    # que pasa la mitad del hueco sigue siendo del marcado (se quema de más, nunca de menos)
    sesgo = np.where(np.isin(alcance, np.fromiter(marcados, dtype=np.int64)), SESGO_TINTA_PT * escala, 0.0)
    px, py = xs.astype(np.float32) + 0.5, ys.astype(np.float32) + 0.5
    cercano = np.empty(len(xs), dtype=np.int64)
    paso = max(1, 2_000_000 // max(1, len(alcance)))
    for i in range(0, len(xs), paso):
        x, y = px[i:i + paso, None], py[i:i + paso, None]
        dx = np.maximum(np.maximum(c[None, :, 0] - x, 0), x - c[None, :, 2])
        dy = np.maximum(np.maximum(c[None, :, 1] - y, 0), y - c[None, :, 3])
        cercano[i:i + paso] = alcance[np.argmin(np.sqrt(dx * dx + dy * dy) - sesgo[None, :], axis=1)]
    elegidos = np.isin(cercano, np.fromiter(marcados, dtype=np.int64))
    return xs[elegidos], ys[elegidos], cercano[elegidos], ancho, alto


def escribir_pdf(doc: Documento, doc_texto: Documento, plan: Plan, origen: str | Path, destino: str | Path, *,
                 modo: str = "fiel", imagenes=None, mrc_lite: bool = False, pdfa: bool = False,
                 dpi: float | None = None, relleno=(0, 0, 0), password: str | None = None) -> list[list]:
    """Escribe el PDF anonimizado NUEVO en ``destino``; devuelve las zonas por página de salida en pt (arriba-izq).

    ``doc``: el documento original (geometría); ``doc_texto``: el anonimizado SIN marcador (capa invisible).
    ``imagenes``: ``{indice: imagen corregida}`` (obligatoria por página en presentable; en fiel solo la usan las
    páginas no invertibles). Una página ilegible, o no invertible sin imagen, se quema ENTERA.
    """
    import pikepdf
    pb = _pb()

    if modo not in MODOS:
        raise ValueError(f"modo debe ser uno de {MODOS}")
    if mrc_lite and modo != "presentable":
        raise ValueError("mrc_lite solo se admite con modo='presentable'")
    imagenes = imagenes if imagenes is not None else {}
    zonas: dict[int, list] = {}
    bases: dict[int, list] = {}
    indices: dict[int, list] = {}
    for k, z in enumerate(plan.zonas):
        zonas.setdefault(z.pagina, []).append(z.caja)
        bases.setdefault(z.pagina, []).append(z.base)
        indices.setdefault(z.pagina, []).append(k)
    plan.recortes = {}
    texto_por_indice = {p.indice: p for p in doc_texto.paginas}
    enteras = set(plan.paginas_enteras)
    zonas_pt: list[list] = []

    def recortar(pagina: Pagina, imagen, cajas: list, mapear: Callable) -> list:
        # solo el OCR infla las cajas (unclip de DBNet); las del texto nativo las ajusta ``ampliar_por_tinta``
        if pagina.origen_texto != "ocr" or not cajas:
            return cajas
        lineas = [mapear(c) for c in (_finita(l.caja) for l in pagina.lineas) if c is not None]
        bs = [None if b is None or _finita(b) is None else mapear(_finita(b)) for b in bases.get(pagina.indice, [])]
        try:
            nuevas = _recortar_a_vecinas(imagen, cajas, bs, lineas)
        except Exception:                              # sin recorte, la zona de siempre: tapa de más
            _log.debug("recorte de zonas contra líneas vecinas omitido", exc_info=True)
            return cajas
        cambiadas = {k: (c, n) for k, c, n in zip(indices.get(pagina.indice, []), cajas, nuevas)
                     if max(abs(a - b) for a, b in zip(n, c)) > 1e-3}     # el volteo deja restos de redondeo
        if cambiadas:
            plan.recortes[pagina.indice] = (mapear, cambiadas)
        return nuevas

    def texto_efectivo(pagina: Pagina, ptexto):
        # la capa de texto retira lo que la zona QUEMADA tapa, no lo que tapaba antes del recorte
        if pagina.indice not in plan.recortes:
            return ptexto
        return anonimizar_documento(Documento(paginas=[pagina], ruta="", version_pipeline=doc.version_pipeline), plan,
                                    None).paginas[0]

    with contextlib.ExitStack() as pila:
        render = _Renderizador(Path(origen), doc, password, pila)
        pdf = pila.enter_context(pikepdf.Pdf.new())
        fuente = None
        for pagina in doc.paginas:
            ptexto = texto_por_indice.get(pagina.indice)
            imagen = imagenes.get(pagina.indice) if hasattr(imagenes, "get") else None
            usar_corregida = (imagen is not None and getattr(imagen, "size", 0) > 0
                              and pagina.indice not in enteras
                              and (modo == "presentable" and pagina.origen_texto == "ocr"
                                   or not pagina.transformacion.invertible))
            if pagina.indice in enteras or (not usar_corregida and not pagina.transformacion.invertible):
                if pagina.indice not in enteras:
                    enteras.add(pagina.indice)
                    plan.paginas_enteras.append(pagina.indice)
                try:
                    geo = pb._geometria(pagina) if pagina.ancho > 0 else None
                    w_pt, h_pt = (geo.ancho_pt, geo.alto_pt) if geo else render.tamano_pt(pagina.indice)
                except Exception:                       # página podrida: tamaño carta
                    w_pt, h_pt = 612.0, 792.0
                d = _dpi_render(pagina, 72.0)
                limites.verificar_pixeles(max(1, round(w_pt * d / 72)), max(1, round(h_pt * d / 72)),
                                          origen=f"página {pagina.indice} (quemada entera)")
                lienzo = np.full((max(1, round(h_pt * d / 72)), max(1, round(w_pt * d / 72)), 3),
                                 tuple(int(v) for v in relleno), dtype=np.uint8)
                fuente = _pagina_raster(pdf, lienzo, w_pt, h_pt, None, fuente, mrc_lite)
                zonas_pt.append([(0.0, 0.0, w_pt, h_pt)])
                continue
            if usar_corregida:
                zonas[pagina.indice] = recortar(pagina, imagen, zonas.get(pagina.indice, []), lambda c: c)
                ptexto = texto_efectivo(pagina, ptexto)
                imagen = quemar(imagen, zonas.get(pagina.indice, []), relleno)
                alto_px, ancho_px = imagen.shape[:2]
                factor = pb._geometria(pagina).factor
                w_pt, h_pt = ancho_px * factor, alto_px * factor
                geo = pb._GeoPagina(cos=1.0, sin=0.0, w1=float(ancho_px), h1=float(alto_px), w0=float(ancho_px),
                                    h0=float(alto_px), rotacion=0, factor=factor, ancho_pt=w_pt, alto_pt=h_pt)
                cuerpo = pb._cuerpo_texto(ptexto, geo, "/fLegere") if ptexto is not None else None
                fuente = _pagina_raster(pdf, imagen, w_pt, h_pt, cuerpo, fuente, mrc_lite)
                zonas_pt.append([(c[0] * factor, c[1] * factor, c[2] * factor, c[3] * factor)
                                 for c in zonas.get(pagina.indice, [])])
                del imagen
                continue
            geo = pb._geometria(pagina)
            w_pt, h_pt = geo.ancho_pt, geo.alto_pt
            d = _dpi_render(pagina, dpi)
            raster = render.render(pagina.indice, w_pt, h_pt, d)
            sx, sy = raster.shape[1] / w_pt, raster.shape[0] / h_pt
            zp = []
            for c in zonas.get(pagina.indice, []):
                x0, y0, x1, y1 = pb._mapear_caja_geo(c, geo)          # pt, origen abajo-izquierda
                zp.append((x0, h_pt - y1, x1, h_pt - y0))
            ampliadas = render.ampliar_por_tinta(pagina.indice, zp, w_pt, h_pt, d)
            px = [(a * sx, b * sy, c * sx, e * sy) for a, b, c, e in ampliadas]
            if ampliadas == zp:

                def a_raster(c, geo=geo, h_pt=h_pt, sx=sx, sy=sy):
                    x0, y0, x1, y1 = pb._mapear_caja_geo(c, geo)
                    return x0 * sx, (h_pt - y1) * sy, x1 * sx, (h_pt - y0) * sy
                recortadas = recortar(pagina, raster, px, a_raster)
                ptexto = texto_efectivo(pagina, ptexto)
                zp = [z if r == p else (r[0] / sx, r[1] / sy, r[2] / sx, r[3] / sy)
                      for z, p, r in zip(zp, px, recortadas)]
                px = recortadas
            else:
                zp = ampliadas
            raster = quemar(raster, px, relleno)
            plan.fiel.append((len(zonas_pt), pagina.indice, w_pt, h_pt))
            cuerpo = pb._cuerpo_texto(ptexto, geo, "/fLegere") if ptexto is not None else None
            fuente = _pagina_raster(pdf, raster, w_pt, h_pt, cuerpo, fuente, mrc_lite)
            zonas_pt.append(zp)
            del raster
        if pdfa:
            pb._aplicar_pdfa(pdf)
        if "/Info" in pdf.trailer:
            del pdf.trailer["/Info"]
        Path(destino).parent.mkdir(parents=True, exist_ok=True)
        pdf.save(destino)
    return zonas_pt


# ------------------------------------------------------------------ verificación de residuos


def _alcanzables(pdf) -> set:
    import pikepdf
    vistos: set = set()
    pila = [pdf.trailer]
    while pila:
        obj = pila.pop()
        if isinstance(obj, pikepdf.Object) and obj.is_indirect:
            clave = obj.objgen
            if clave in vistos:
                continue
            vistos.add(clave)
        if isinstance(obj, (pikepdf.Dictionary, pikepdf.Stream)):
            pila.extend(obj.values() if isinstance(obj, pikepdf.Dictionary) else obj.stream_dict.values())
        elif isinstance(obj, pikepdf.Array):
            pila.extend(list(obj))
    return vistos


def contar_huerfanos(pdf) -> int:
    """Objetos indirectos del archivo que nada alcanza desde el trailer (flujos viejos, imágenes sueltas...)."""
    alcanzables = _alcanzables(pdf)
    return sum(1 for o in pdf.objects if o.is_indirect and o.objgen != (0, 0) and o.objgen not in alcanzables)


_RAIZ_PERMITIDA = {"/Type", "/Pages", "/Metadata", "/OutputIntents"}
_PAGINA_PERMITIDA = {"/Type", "/Parent", "/MediaBox", "/Resources", "/Contents"}


_OPERADORES_PERMITIDOS = {"q", "Q", "cm", "Do", "g", "BT", "ET", "Tf", "Tr", "Tm", "Tz", "Td", "TD", "Tj", "TJ",
                          "Tc", "Tw", "TL", "T*"}
_IMAGEN_PERMITIDA = {"/Type", "/Subtype", "/Width", "/Height", "/ColorSpace", "/BitsPerComponent", "/Filter",
                     "/DecodeParms", "/ImageMask", "/Length"}
_FILTROS_PERMITIDOS = {"/DCTDecode", "/CCITTFaxDecode", "/FlateDecode"}
_PARAMS_PERMITIDOS = {"/K", "/Columns", "/Rows", "/BlackIs1"}
_ESPACIOS_PERMITIDOS = {"/DeviceGray", "/DeviceRGB"}


def _decodificaciones(b: bytes) -> list[str]:
    """Lecturas posibles de una cadena PDF: latin-1, UTF-16 (con o sin BOM) y UTF-8."""
    salida = [b.decode("latin-1")]
    le = b[:2] == b"\xff\xfe"
    cuerpo = b[2:] if b[:2] in (b"\xfe\xff", b"\xff\xfe") else b
    if len(cuerpo) % 2 == 0:
        with contextlib.suppress(UnicodeDecodeError):
            salida.append(cuerpo.decode("utf-16-le" if le else "utf-16-be"))
    with contextlib.suppress(UnicodeDecodeError):
        salida.append(b.decode("utf-8"))
    return salida


def _cadenas_de(obj, salida: list[str], profundidad: int = 0) -> None:
    """Todas las cadenas de un operando u objeto directo (arreglos y diccionarios anidados)."""
    import pikepdf
    if profundidad > 32:
        return
    if isinstance(obj, pikepdf.String):
        salida.extend(_decodificaciones(bytes(obj)))
    elif isinstance(obj, pikepdf.Array):
        for it in obj:
            _cadenas_de(it, salida, profundidad + 1)
    elif isinstance(obj, pikepdf.Dictionary):
        for k, v in obj.items():
            salida.append(str(k))
            _cadenas_de(v, salida, profundidad + 1)
    elif isinstance(obj, pikepdf.Name):
        salida.append(str(obj))


def _textos_de_contenido(pagina_pdf, operadores: set | None = None) -> str:
    """Texto de todos los operandos del contenido (también diccionarios de BDC/DP) en sus lecturas posibles.

    ``operadores``: si se da, recibe los operadores usados (una imagen en línea cuenta como ``BI``).
    """
    import pikepdf
    partes: list[str] = []
    for instruccion in pikepdf.parse_content_stream(pagina_pdf):
        if isinstance(instruccion, pikepdf.ContentStreamInlineImage):
            if operadores is not None:
                operadores.add("BI")
            continue
        operandos, operador = instruccion
        if operadores is not None:
            operadores.add(str(operador))
        for op in operandos:
            _cadenas_de(op, partes)
        partes.append(" ")
    return " ".join(partes)


def verificar_pdf(ruta: str | Path, secretos: Iterable[str], zonas_pt: list[list] | None = None, *,
                  relleno=(0, 0, 0), reocr: Callable[[Path], Documento] | None = None,
                  detectores: dict | None = None) -> dict:
    """Busca residuos en un PDF anonimizado. Nunca devuelve valores: solo tipo, página y referencia.

    Comprobaciones: ``revision_unica`` (un solo %%EOF, sin /Prev), ``estructura`` (solo catálogo, páginas, imágenes,
    contenido, la fuente glyphless y, con PDF/A, XMP y OutputIntent), ``huerfanos``, ``metadatos``, ``texto``
    (pypdfium2 + operandos de texto con pikepdf), ``texto_en_zona`` (ningún carácter de la capa cae en una zona),
    ``pixeles`` (las zonas renderizadas son relleno uniforme) y ``reocr`` (si se da ``reocr``: OCR de la salida
    rasterizada; ni secretos, ni palabras sobre una zona, ni hallazgos de ``detectores``).
    """
    import pikepdf
    import pypdfium2 as pdfium
    from legereocr.salidas.pdf_buscable import _bytes_fuente

    ruta = Path(ruta)
    secretos = list(secretos)
    buscador = _Buscador(secretos)
    residuos: list[dict] = []
    comprobaciones: dict[str, str] = {}

    def residuo(tipo, pagina=None, detalle="", ref=None):
        residuos.append({"tipo": tipo, "pagina": pagina, "detalle": detalle, "referencia": ref})

    def correr(nombre, funcion):
        antes = len(residuos)
        try:
            funcion()
        except Exception as exc:                     # la verificación que falla NO aprueba
            residuo(nombre, detalle=f"la comprobación falló ({type(exc).__name__})")
        comprobaciones[nombre] = "ok" if len(residuos) == antes else "fallo"

    datos = ruta.read_bytes()
    limites.verificar_bytes(len(datos), origen="salida anonimizada")

    def revision():
        if datos.count(b"%%EOF") != 1 or datos.count(b"startxref") != 1:
            residuo("revision_unica", detalle="más de una revisión (actualización incremental)")

    correr("revision_unica", revision)
    with pikepdf.open(ruta) as pdf:
        def estructura():
            if "/Prev" in pdf.trailer:
                residuo("estructura", detalle="trailer con /Prev")
            extra = set(pdf.Root.keys()) - _RAIZ_PERMITIDA
            if extra:
                residuo("estructura", detalle=f"claves no permitidas en el catálogo: {sorted(extra)}")
            fuente_ok = _bytes_fuente()
            for n, pg in enumerate(pdf.pages):
                extra = set(pg.obj.keys()) - _PAGINA_PERMITIDA
                if extra:
                    residuo("estructura", n, f"claves no permitidas en la página: {sorted(extra)}")
                recursos = pg.obj.get("/Resources", pikepdf.Dictionary())
                if set(recursos.keys()) - {"/XObject", "/Font"}:
                    residuo("estructura", n, "recursos no permitidos")
                xobjs = recursos.get("/XObject", pikepdf.Dictionary())
                if len(xobjs) > 2:
                    residuo("estructura", n, "más imágenes de las esperadas")
                for _, x in xobjs.items():
                    if x.get("/Subtype") != "/Image" or "/SMask" in x or "/Mask" in x:
                        residuo("estructura", n, "XObject que no es la imagen de la página")
                        continue
                    filtros = x.get("/Filter")
                    filtros = list(filtros) if isinstance(filtros, pikepdf.Array) else [filtros]
                    params = x.get("/DecodeParms")
                    params = list(params) if isinstance(params, pikepdf.Array) else [params]
                    if (set(x.keys()) - _IMAGEN_PERMITIDA or any(str(f) not in _FILTROS_PERMITIDOS for f in filtros)
                            or any(p is not None and (not isinstance(p, pikepdf.Dictionary)
                                                      or set(p.keys()) - _PARAMS_PERMITIDOS) for p in params)
                            or ("/ColorSpace" in x and str(x.ColorSpace) not in _ESPACIOS_PERMITIDOS)):
                        residuo("estructura", n, "imagen con claves, filtros o espacio de color no permitidos")
                operadores: set = set()
                _textos_de_contenido(pg, operadores)
                if operadores - _OPERADORES_PERMITIDOS:
                    residuo("estructura", n, f"operadores no permitidos: {sorted(operadores - _OPERADORES_PERMITIDOS)}")
                for _, f in recursos.get("/Font", pikepdf.Dictionary()).items():
                    try:
                        prog = f.DescendantFonts[0].FontDescriptor.FontFile2.read_bytes()
                    except Exception:
                        prog = b""
                    if prog != fuente_ok:
                        residuo("estructura", n, "fuente distinta de la glyphless de Legere")

        def huerfanos():
            n = contar_huerfanos(pdf)
            if n:
                residuo("huerfanos", detalle=f"{n} objetos no referenciados")

        def metadatos():
            if "/Info" in pdf.trailer and len(pdf.trailer.Info.keys()):
                residuo("metadatos", detalle="diccionario Info presente")
            if "/Metadata" in pdf.Root:
                xmp = pdf.Root.Metadata.read_bytes().decode("utf-8", "replace")
                for i in buscador.hallados(xmp):
                    residuo("metadatos", detalle="secreto en el XMP", ref=i)

        def texto_pikepdf():
            for n, pg in enumerate(pdf.pages):
                for i in buscador.hallados(_textos_de_contenido(pg)):
                    residuo("texto", n, "secreto en los operandos de texto", i)

        def flujos():
            # toda cadena y todo flujo que no sea imagen (XMP, ToUnicode, contenido, diccionarios anidados...)
            fuente_ok = _bytes_fuente()
            for obj in pdf.objects:
                partes: list[str] = []
                if isinstance(obj, pikepdf.Stream):
                    if obj.stream_dict.get("/Subtype") != "/Image":
                        datos_flujo = obj.read_bytes()
                        if datos_flujo != fuente_ok:
                            partes.extend(_decodificaciones(datos_flujo))
                    _cadenas_de(obj.stream_dict, partes)
                else:
                    _cadenas_de(obj, partes)
                for i in buscador.hallados("\n".join(partes)):
                    residuo("flujos", detalle="secreto en un objeto del archivo", ref=i)

        correr("estructura", estructura)
        correr("huerfanos", huerfanos)
        correr("metadatos", metadatos)
        correr("texto_pikepdf", texto_pikepdf)
        correr("flujos", flujos)

    from legereocr.ingesta.pdf import _BLOQUEO_PDFIUM, verificar_contenido
    with _BLOQUEO_PDFIUM:
        documento = pdfium.PdfDocument(str(ruta))
    try:
        with _BLOQUEO_PDFIUM:
            for n in range(len(documento)):           # presupuesto de contenido antes de abrir páginas
                verificar_contenido(ruta, n)
        def texto_pdfium():
            for n in range(len(documento)):
                tp = documento[n].get_textpage()
                try:
                    for i in buscador.hallados(tp.get_text_range()):
                        residuo("texto", n, "secreto en el texto extraído", i)
                finally:
                    tp.close()

        def texto_en_zona():
            for n in range(len(documento)):
                zs = (zonas_pt or [])[n] if zonas_pt and n < len(zonas_pt) else []
                if not zs:
                    continue
                pg = documento[n]
                _, h = pg.get_size()
                tp = pg.get_textpage()
                try:
                    dentro = 0
                    for k in range(tp.count_chars()):
                        if not tp.get_text_range(k, 1).strip():
                            continue
                        l, b, r, t = tp.get_charbox(k)
                        cx, cy = (l + r) / 2, h - (b + t) / 2
                        if any(z[0] < cx < z[2] and z[1] < cy < z[3] for z in zs):
                            dentro += 1
                    if dentro:
                        residuo("texto_en_zona", n, f"{dentro} caracteres de la capa de texto dentro de zonas")
                finally:
                    tp.close()

        def pixeles():
            escala = 2.0
            for n in range(len(documento)):
                zs = (zonas_pt or [])[n] if zonas_pt and n < len(zonas_pt) else []
                if not zs:
                    continue
                bitmap = documento[n].render(scale=escala)
                try:
                    arr = _bgr(np.array(bitmap.to_numpy(), copy=True)).astype(np.int16)
                finally:
                    bitmap.close()
                ref = np.array(relleno[:3], dtype=np.int16)
                for z in zs:
                    m = max(2.0, 0.08 * min(z[2] - z[0], z[3] - z[1]))       # bordes: anillado del JPEG / MRC 2x
                    x0, y0 = int(math.ceil((z[0] + m) * escala)), int(math.ceil((z[1] + m) * escala))
                    x1, y1 = int((z[2] - m) * escala), int((z[3] - m) * escala)
                    if x1 - x0 < 2 or y1 - y0 < 2:
                        continue
                    trozo = arr[y0:y1, x0:x1]
                    dif = np.abs(trozo - (ref if trozo.ndim == 3 else int(ref.mean())))
                    if float(dif.mean()) > _TOL_RELLENO_MEDIA or float(np.percentile(dif, 99)) > _TOL_RELLENO_P99:
                        residuo("pixeles", n, "zona no uniforme: el contenido podría seguir visible")

        with _BLOQUEO_PDFIUM:
            correr("texto_pdfium", texto_pdfium)
            correr("texto_en_zona", texto_en_zona)
            correr("pixeles", pixeles)
        if reocr is not None:
            correr("reocr", lambda: _verificar_reocr(documento, buscador, secretos, zonas_pt, reocr,
                                                     detectores or {}, residuo))
        else:
            comprobaciones["reocr"] = "omitida"
    finally:
        with _BLOQUEO_PDFIUM:
            documento.close()
    return {"ok": not residuos, "comprobaciones": comprobaciones, "residuos": residuos,
            "valores_cortos_sin_busqueda": buscador.cortos}


def _verificar_reocr(documento, buscador, secretos, zonas_pt, reocr, detectores, residuo) -> None:
    """OCR de cada página RASTERIZADA (sin su capa de texto) de la salida."""
    from PIL import Image
    from legereocr import anclaje
    from legereocr.api import marca_tiempo_agotado
    from legereocr.ingesta.pdf import _BLOQUEO_PDFIUM
    from legereocr.salidas.pdf_buscable import mapear_caja

    with tempfile.TemporaryDirectory(prefix="legere-anon-") as tmp:
        for n in range(len(documento)):
            with _BLOQUEO_PDFIUM:
                pg = documento[n]
                _, h_pt = pg.get_size()
                bitmap = pg.render(scale=DPI_REOCR / 72.0)
                try:
                    arr = _bgr(np.array(bitmap.to_numpy(), copy=True))
                finally:
                    bitmap.close()
            ruta_png = Path(tmp) / f"p{n:05d}.png"
            Image.fromarray(arr[:, :, ::-1] if arr.ndim == 3 else arr).save(ruta_png, dpi=(DPI_REOCR, DPI_REOCR))
            del arr
            doc_re = reocr(ruta_png)
            if marca_tiempo_agotado(doc_re):
                residuo("reocr", n, "el re-OCR de verificación quedó incompleto (tiempo agotado)")
            texto = texto_plano(doc_re)
            hallados = buscador.hallados(texto)
            for i in hallados:
                residuo("reocr", n, "secreto legible en los píxeles de la salida", i)
            for i, s in enumerate(secretos):
                if i not in hallados and len("".join(_tokens(s))) >= MIN_ALNUM_BUSQUEDA:
                    with contextlib.suppress(ValueError, TypeError):
                        if anclaje.ubicar(doc_re, s).estado == "exacto":
                            residuo("reocr", n, "secreto legible (otro formato) en los píxeles", i)
            zs = zonas_pt[n] if zonas_pt and n < len(zonas_pt) else []
            for pagina in doc_re.paginas:
                for linea in pagina.lineas:
                    for p in linea.palabras or []:
                        try:
                            x0, y0, x1, y1 = mapear_caja(p.caja, pagina)
                        except Exception:
                            continue
                        # mapear_caja usa el DPI que la ingesta dio al PNG: se lleva al de este render
                        f = float((pagina.diagnostico or {}).get("dpi_efectivo") or DPI_REOCR) / DPI_REOCR
                        cx, cy = (x0 + x1) / 2 * f, h_pt - (y0 + y1) / 2 * f
                        if any(z[0] < cx < z[2] and z[1] < cy < z[3] for z in zs) and any(c.isalnum() for c in p.texto):
                            residuo("reocr", n, "el OCR lee algo dentro de una zona quemada")
                    for nombre, funcion in detectores.items():
                        if funcion(linea.texto):
                            residuo("reocr", n, f"el detector '{nombre}' halla un dato en la salida")


def _tinta_fuera(pg, tp, w: float, h: float, ancho_pt: float, alto_pt: float, zs: list, n: int,
                 marcados: set) -> list[dict]:
    """Residuo ``tinta`` si algún píxel de tinta de los caracteres ``marcados`` (los de un secreto en el texto
    del origen) cae fuera de las zonas quemadas ``zs`` (pt de la salida, arriba-izquierda)."""
    if not marcados:
        return []
    escala = DPI_VERIFICAR_TINTA / 72.0
    limites.verificar_pixeles(max(1, round(w * escala)), max(1, round(h * escala)),
                              origen=f"página {n} (verificación de tinta)")
    xs, ys, _, ancho, alto = _tinta_marcada(pg, tp, escala, lambda k, caja, a, b: k in marcados)
    if not len(xs):
        return []
    fx, fy = ancho_pt / ancho, alto_pt / alto
    cx, cy = (xs + 0.5) * fx, (ys + 0.5) * fy
    tol_x, tol_y = 1.5 * fx, 1.5 * fy                # redondeo entre la resolución de la salida y esta
    dentro = np.zeros(len(xs), dtype=bool)
    for z in zs:
        dentro |= (cx >= z[0] - tol_x) & (cx <= z[2] + tol_x) & (cy >= z[1] - tol_y) & (cy <= z[3] + tol_y)
    fuera = int((~dentro).sum())
    if not fuera:
        return []
    return [{"tipo": "tinta", "pagina": n,
             "detalle": f"{fuera} px de tinta de un secreto del origen fuera de las zonas quemadas"}]


def verificar_cobertura(origen: str | Path, secretos: Iterable[str], paginas: Iterable[tuple],
                        zonas_pt: list[list], *, password: str | None = None) -> list[dict]:
    """Toda aparición VISIBLE de un secreto en la capa de texto del ORIGEN cae dentro de una zona quemada.

    Geometría independiente de la ingesta: pdfium lleva el centro de cada carácter del espacio de la página al
    del render (CropBox o MediaBox con origen desplazado, /Rotate) con ``FPDF_PageToDevice``; así un error de
    coordenadas del ``Documento`` (zona quemada al lado del dato) no pasa. ``paginas``: ``(página de salida,
    índice del origen, ancho_pt, alto_pt)`` de las re-renderizadas en modo fiel. El texto invisible (modo 3) o
    diminuto no cuenta, como en la ingesta; el modo 7 (recorte) SÍ: lo que se pinte dentro dibuja los glifos.
    """
    import ctypes

    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c
    from legereocr.ingesta.pdf import _BLOQUEO_PDFIUM, _es_oculto, verificar_contenido

    buscador = _Buscador(secretos)
    paginas = list(paginas)
    residuos: list[dict] = []
    if not buscador.objetivos or not paginas:
        return residuos
    escala = 8.0                                     # FPDF_PageToDevice devuelve enteros: 1/8 pt
    from legereocr.ingesta.estructura import verificar as verificar_estructura
    verificar_estructura(origen)
    with _BLOQUEO_PDFIUM:
        documento = pdfium.PdfDocument(str(origen), password=password)
        try:
            for n, indice, ancho_pt, alto_pt in paginas:
                verificar_contenido(origen, indice, password)
                pg = documento[indice]
                w, h = pg.get_size()
                tp = pg.get_textpage()
                try:
                    toks: list[str] = []
                    duenos: list[int] = []          # carácter de pdfium de cada letra de la corrida
                    previo, objeto_previo, oculto = "", None, False
                    for k in range(tp.count_chars()):
                        objeto = pdfium_c.FPDFText_GetTextObject(tp, k)
                        direccion = ctypes.cast(objeto, ctypes.c_void_p).value if objeto else None
                        if direccion is not None and direccion != objeto_previo:
                            objeto_previo = direccion
                            oculto = (_es_oculto(tp, k, objeto)
                                      and pdfium_c.FPDFTextObj_GetTextRenderMode(objeto) != 7)
                        letras = "" if oculto else _plegar(chr(pdfium_c.FPDFText_GetUnicode(tp, k)))
                        for d in letras:
                            if not (d.isalnum() and d != "_"):
                                previo = ""
                                continue
                            if not previo or d.isdigit() != previo.isdigit():
                                toks.append("")
                            toks[-1] += d
                            duenos.append(k)
                            previo = d
                        if not letras:
                            previo = ""
                    zs = zonas_pt[n] if n < len(zonas_pt) else []
                    fx, fy = (ancho_pt / w if w else 1.0), (alto_pt / h if h else 1.0)
                    posiciones = buscador.posiciones(toks)
                    residuos += _tinta_fuera(pg, tp, w, h, ancho_pt, alto_pt, zs, n,
                                             {k for ini, fin, _, _, _ in posiciones for k in duenos[ini:fin]})
                    for ini, fin, _, _, i in posiciones:
                        fuera = 0
                        for k in sorted(set(duenos[ini:fin])):
                            l, b, r, t = tp.get_charbox(k)
                            dx, dy = ctypes.c_int(), ctypes.c_int()
                            if not pdfium_c.FPDF_PageToDevice(pg, 0, 0, max(1, round(w * escala)),
                                                              max(1, round(h * escala)), 0, (l + r) / 2,
                                                              (b + t) / 2, ctypes.byref(dx), ctypes.byref(dy)):
                                fuera += 1
                                continue
                            cx, cy = dx.value / escala * fx, dy.value / escala * fy
                            if not (0 <= cx <= ancho_pt and 0 <= cy <= alto_pt):
                                continue                     # fuera de la página visible: no se dibuja
                            if not any(z[0] <= cx <= z[2] and z[1] <= cy <= z[3] for z in zs):
                                fuera += 1
                        if fuera:
                            residuos.append({"tipo": "cobertura", "pagina": n, "referencia": i,
                                             "detalle": f"{fuera} caracteres de un secreto del texto del origen "
                                                        "fuera de las zonas quemadas"})
                finally:
                    tp.close()
        finally:
            documento.close()
    return residuos


def verificar_documento(doc: Documento, secretos: Iterable[str]) -> list[dict]:
    """Residuos de secretos en el JSON del documento anonimizado (todas sus cadenas)."""
    buscador = _Buscador(secretos)
    residuos = []

    def cadenas(obj, salida: list[str]) -> list[str]:
        if isinstance(obj, str):
            salida.append(obj)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                cadenas(k, salida)
                cadenas(v, salida)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                cadenas(v, salida)
        return salida

    for p in doc.paginas:
        datos = "\n".join(cadenas(asdict(p), []))
        for i in buscador.hallados(datos):
            residuos.append({"tipo": "json", "pagina": p.indice, "detalle": "secreto en el documento anonimizado",
                             "referencia": i})
    return residuos


# ------------------------------------------------------------------ orquestación


def anonimizar(doc: Documento, origen: str | Path | None = None, salida: str | Path | None = None, *,
               valores: Iterable = (), anclajes: Iterable = (), cajas: Iterable = (), detectores: Iterable = (),
               extra_detectores: dict | None = None, modo: str = "fiel", imagenes=None, mrc_lite: bool = False,
               pdfa: bool = False, dpi: float | None = None, relleno=(0, 0, 0), marcador: str | None = MARCADOR,
               password: str | None = None, reocr: Callable[[Path], Documento] | None = None,
               exigir_verificacion: bool = True, umbral: float = 0.80) -> ResultadoAnonimizacion:
    """Anonimiza ``doc`` (texto/JSON) y, con ``origen`` y ``salida``, escribe y VERIFICA el PDF anonimizado.

    La salida se escribe primero en un temporal junto a ``salida`` y solo se publica (``os.replace``) si la
    verificación no halla residuos; con residuos y ``exigir_verificacion`` se borra y se lanza
    ``AnonimizacionError`` (con el informe). ``salida`` jamás puede ser ``origen``.
    """
    if modo not in MODOS:
        raise ValueError(f"modo debe ser uno de {MODOS}")
    if mrc_lite and modo != "presentable":
        raise ValueError("mrc_lite solo se admite con modo='presentable'")
    if len(tuple(relleno)) != 3 or not all(isinstance(v, int) and 0 <= v <= 255 for v in relleno):
        raise ValueError("relleno debe ser (b, g, r) con enteros 0-255")
    if salida is not None and origen is None:
        raise ValueError("para escribir el PDF anonimizado hace falta el origen")
    if salida is not None and Path(salida).resolve() == Path(origen).resolve():
        raise ValueError("la salida anonimizada no puede ser el origen")
    from legereocr.api import marca_tiempo_agotado
    parcial = marca_tiempo_agotado(doc)
    if parcial:
        # las páginas sin procesar no se pueden revisar: se falla cerrado, nada se publica
        raise AnonimizacionError("el documento es un resultado parcial (LEGERE_MAX_SEGUNDOS agotado): "
                                 "no se anonimiza ni se publica", {"tiempo_agotado": dict(parcial)})

    plan = planificar(doc, valores=valores, anclajes=anclajes, cajas=cajas, detectores=detectores,
                      extra_detectores=extra_detectores, umbral=umbral)
    funciones_det = resolver_detectores(detectores, extra_detectores)
    firma = None
    if origen is not None and Path(origen).suffix.lower() == ".pdf":
        from legereocr.ingesta import firmas
        info = firmas.detectar_firmas(origen, password)
        if info.get("firmado"):
            firma = {"firmado": True, "n_firmas": info.get("n_firmas", 0), "eliminada": salida is not None}
            if salida is not None:
                msg = ("el PDF de origen está firmado digitalmente: la salida anonimizada es un documento nuevo, "
                       "sin la firma (ni el certificado del firmante). Conserve el original firmado")
                _log.warning(msg)
                warnings.warn(msg, firmas.FirmaInvalidadaWarning, stacklevel=2)

    nombre = Path(salida).name if salida is not None else ""
    est: dict = {}
    doc_anon = anonimizar_documento(doc, plan, marcador, ruta=nombre, estadisticas=est)
    # al escribir, paginas_enteras puede crecer (no invertible sin imagen) y las zonas recortarse contra líneas
    # vecinas (plan.recortes): el texto se recalcula entonces, para que diga lo mismo que la imagen
    informe: dict = {"formato": FORMATO, "modo": modo if salida is not None else None,
                     "paginas": len(doc.paginas)}
    residuos = verificar_documento(doc_anon, plan.secretos)
    verificacion = {"ok": True, "comprobaciones": {"json": "ok" if not residuos else "fallo"}, "residuos": residuos}
    destino = None
    if salida is not None:
        salida = Path(salida)
        tmp = salida.with_name(f".{salida.stem}.anon-{_secrets.token_hex(6)}.pdf")
        try:
            enteras_antes = set(plan.paginas_enteras)
            doc_pdf = anonimizar_documento(doc, plan, None, ruta=nombre)
            zonas_pt = escribir_pdf(doc, doc_pdf, plan, origen, tmp, modo=modo, imagenes=imagenes,
                                    mrc_lite=mrc_lite, pdfa=pdfa, dpi=dpi, relleno=relleno, password=password)
            if set(plan.paginas_enteras) != enteras_antes or plan.recortes:
                est = {}
                doc_anon = anonimizar_documento(doc, plan, marcador, ruta=nombre, estadisticas=est)
                residuos = verificar_documento(doc_anon, plan.secretos)
                verificacion["comprobaciones"]["json"] = "ok" if not residuos else "fallo"
                verificacion["residuos"] = residuos
            v = verificar_pdf(tmp, plan.secretos, zonas_pt, relleno=relleno, reocr=reocr, detectores=funciones_det)
            verificacion["comprobaciones"].update(v["comprobaciones"])
            verificacion["residuos"].extend(v["residuos"])
            if Path(origen).suffix.lower() == ".pdf":
                try:
                    cobertura = verificar_cobertura(origen, plan.secretos, plan.fiel, zonas_pt, password=password)
                except Exception as exc:               # la comprobación que falla NO aprueba
                    cobertura = [{"tipo": "cobertura", "pagina": None, "referencia": None,
                                  "detalle": f"la comprobación falló ({type(exc).__name__})"}]
                verificacion["comprobaciones"]["cobertura"] = "fallo" if cobertura else "ok"
                verificacion["residuos"].extend(cobertura)
            verificacion["valores_cortos_sin_busqueda"] = v["valores_cortos_sin_busqueda"]
            if verificacion["residuos"] and exigir_verificacion:
                tmp.unlink(missing_ok=True)
            else:
                os.replace(tmp, salida)
                destino = salida
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise
    verificacion["ok"] = not verificacion["residuos"]
    por_origen: dict[str, int] = {}
    for z in plan.zonas:
        por_origen[z.origen] = por_origen.get(z.origen, 0) + 1
    informe.update({
        "zonas": len(plan.zonas), "por_origen": por_origen,
        "paginas_afectadas": len({z.pagina for z in plan.zonas} | set(plan.paginas_enteras)),
        "paginas_quemadas_enteras": sorted(set(plan.paginas_enteras)),
        **est, "valores": plan.valores, "detectores": plan.detectores, "firma": firma,
        "valores_no_ubicados": [v["indice"] for v in plan.valores if v["estado"] != "ubicado"],
        "verificacion": verificacion,
    })
    doc_anon.diagnostico["anonimizacion"] = {k: informe[k] for k in ("formato", "zonas", "paginas_afectadas")}
    _log.info("anonimización: %d zonas en %d páginas, %d palabras retiradas, verificación %s",
              len(plan.zonas), informe["paginas_afectadas"], est.get("palabras_retiradas", 0),
              "sin residuos" if verificacion["ok"] else f"{len(verificacion['residuos'])} residuos")
    if informe["valores_no_ubicados"]:
        _log.warning("anonimización: %d valores no se ubicaron en el texto del documento (si están en los píxeles "
                     "sin leer, NO se ocultaron)", len(informe["valores_no_ubicados"]))
    if not verificacion["ok"] and exigir_verificacion:
        raise AnonimizacionError(
            f"la verificación halló {len(verificacion['residuos'])} residuos: la salida NO se publicó", informe)
    return ResultadoAnonimizacion(documento=doc_anon, informe=informe, salida=destino)


def anonimizar_con_legere(ocr, ruta: str | Path, salida: str | Path | None = None, *, documento=None,
                          modo: str = "fiel", password: str | None = None, hotwords=None, reocr: bool = True,
                          **kw) -> ResultadoAnonimizacion:
    """Orquestación de ``Legere.anonimizar``: un pase de OCR (o ``documento``) + ``anonimizar``."""
    from functools import partial

    from legereocr import __version__, ingesta
    from legereocr.almacen_imagenes import AlmacenImagenes
    from legereocr import limites
    from legereocr.api import _ERRORES_ENTORNO, _cerrar_fuente, _pagina_error, _pagina_tiempo_agotado

    if modo not in MODOS:
        raise ValueError(f"modo debe ser uno de {MODOS}")
    if documento is not None and modo == "presentable":
        raise ValueError("el modo presentable necesita las imágenes corregidas: no admite documento=")
    if salida is not None and Path(salida).resolve() == Path(ruta).resolve():
        raise ValueError("la salida anonimizada no puede ser el origen")
    ocr._verificar_abierto()
    extra = None
    if ocr.dominio:
        from legereocr import dominios
        extra = getattr(dominios.obtener(ocr.dominio), "DETECTORES_ANONIMIZACION", None)
    funcion_reocr = (lambda r: ocr.analizar(r, relaciones=False)) if reocr and salida is not None else None
    imagenes = AlmacenImagenes()
    try:
        if documento is None and modo == "fiel":
            aplanadas: dict = {}
            documento = Documento(paginas=list(ocr._procesar_documento(ruta, None, password, hotwords,
                                                                       aplanadas=aplanadas)),
                                  ruta=str(ruta), version_pipeline=__version__)
            for indice, imagen in aplanadas.items():
                imagenes[indice] = imagen
            aplanadas.clear()
        elif documento is None:
            presupuesto = limites.PresupuestoTiempo()
            crudas = ingesta.iterar_paginas(ruta, password=password)
            procesar = partial(ocr._procesar_pagina, devolver_imagen=True,
                               hotwords=ocr._combinar_hotwords(hotwords) or None)
            paginas: list[Pagina] = []
            try:
                resultados = ocr._pool.mapear(presupuesto.filtrar(crudas), procesar)
                try:
                    for r in resultados:
                        if isinstance(r, _ERRORES_ENTORNO):
                            raise r
                        if isinstance(r, Exception):
                            paginas.append(_pagina_error(-1, r, {}))
                            continue
                        pagina, imagen = r
                        if imagen is not None:
                            imagenes[pagina.indice] = imagen
                        paginas.append(pagina)
                    if presupuesto.agotado:
                        paginas.append(_pagina_tiempo_agotado(presupuesto))
                finally:
                    resultados.close()
            finally:
                _cerrar_fuente(crudas)
            documento = Documento(paginas=paginas, ruta=str(ruta), version_pipeline=__version__)
        return anonimizar(documento, ruta, salida, modo=modo, imagenes=imagenes, password=password,
                          reocr=funcion_reocr, extra_detectores=extra, **kw)
    finally:
        imagenes.cerrar()

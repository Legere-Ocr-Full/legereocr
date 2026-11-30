"""Comparar dos versiones de un documento (ver docs/DISENO.md).

Devuelve QUÉ CAMBIÓ entre ``A`` (la base) y ``B`` (la versión nueva): texto agregado, quitado o modificado,
cifras que cambian, filas y celdas de tablas, párrafos movidos y páginas agregadas o quitadas. Cada diferencia lleva
su ubicación (página y caja en px de la imagen corregida, en ambos lados), un ``estado`` (``cambio`` o ``incierto``) y
su confianza.

Cómo se separa un cambio real del ruido de lectura (lo difícil de comparar escaneos):

1. Se compara por PALABRAS sobre todo el documento, no por página ni por renglón: el reflujo (mismo texto en otra
   página o en otros renglones) no produce diferencias. Se des-guionan los cortes de renglón y se descartan los
   folios (``foliacion.py``) porque cambian solos cuando se añaden páginas.
2. La forma canónica de cada palabra pliega mayúsculas y tildes y las confusiones típicas del OCR en cifras
   (O/0, l/1, S/5...; ``anclaje._traducir_confusiones``) y normaliza el formato numérico (``1.000,50`` = ``1,000.50``).
3. La alineación es «paciencia» (anclas únicas) con ``difflib`` en los tramos chicos: lineal en la práctica.
4. Cada hueco entre anclas se evalúa con la CONFIANZA por palabra: una lectura parecida (razón de caracteres) donde
   alguna de las dos palabras es poco confiable es ruido y se descarta; una cifra que cambia en un solo dígito y se
   leyó con baja confianza queda como ``incierto``.
5. Párrafos quitados y agregados casi iguales se funden en un ``movido``; las páginas cubiertas casi por completo
   por un agregado o un quitado se reportan como ``pagina_agregada`` / ``pagina_quitada``.
6. Con ``tablas=True`` en ambos documentos, las tablas emparejadas se comparan fila a fila y celda a celda y su
   texto sale del flujo de palabras (una tabla sin pareja se queda en el flujo: puede ser una tabla no detectada).

El núcleo no lleva palabras de dominio. Interruptores: ``LEGERE_COMPARAR_CONF``, ``LEGERE_COMPARAR_RATIO`` y
``LEGERE_COMPARAR_MAX_TOKENS``; ``LEGERE_COMPARAR_TINTA`` (razón de tinta), ``LEGERE_COMPARAR_IMAGENES`` (holgura en fracción de página, 0 = apagado) y
``LEGERE_COMPARAR_IMAGENES_MAX`` (palabras); ``LEGERE_COMPARAR_REGISTRO`` (0 = mide la tinta sin registrar el escaneo). El HTML escapa todo lo que viene del documento (entrada hostil).
"""
from __future__ import annotations

import dataclasses
import html as _html
import logging
import os
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from legereocr import anclaje
from legereocr.tipos import Documento, Pagina

_log = logging.getLogger("legereocr.comparar")

CONF_ALTA = 0.90            # desde aquí una lectura se toma como fiable: una diferencia parecida es real
RATIO_RUIDO = 0.75          # razón de caracteres desde la que dos lecturas se consideran «la misma palabra»
MAX_TOKENS = 150_000
LIMITE_SEGMENTO = 4_000_000     # |tramo A| x |tramo B| máximo que se alinea con difflib sin anclas
REESCRITO = 0.45               # bajo esta razón, un hueco de >= 4 palabras por lado es un pasaje quitado y otro agregado
GRANDE_ISLA = 4
TRAMO_CHICO = 40                # tramos de hasta tantas palabras admiten anclas de una sola palabra
MIN_ISLA = 3                    # coincidencias más cortas que esto entre dos cambios son parecido fortuito
MIN_MOVIDO = 4                  # palabras mínimas para llamar «movido» a un párrafo
SIM_MOVIDO = 0.85
CONF_AFIRMAR = 0.95             # con OCR, una palabra o cifra distinta se afirma como cambio desde esta confianza media
CONF_MINIMA_CAMBIO = 0.80       # bajo esta confianza una cifra distinta leída por OCR es incierta
MAX_PALABRAS_SUELTAS = 2        # con OCR, un agregado/quitado de tantas palabras o menos (sin cifras) es incierto
MAX_PALABRAS_CABECERA = 8       # una cabecera es corta: un pasaje más largo en lo alto de la página es cuerpo
BANDA_CABECERA = 0.13           # franja superior de la página (fracción del alto) donde viven logos y cabeceras
MIN_CARACTERES_DESPLAZADO = 3   # un quitado y un agregado cortos iguales de al menos tantos caracteres se anulan
COBERTURA_OTRO_SITIO = 0.5      # con OCR, un agregado/quitado con tanta fracción de pares de palabras ya en el otro lado es incierto
MIN_PARES_OTRO_SITIO = 2        # pares de palabras seguidas mínimos (3 palabras) para aplicar esa regla
MAX_CANDIDATOS_MOVIDO = 400
FRACCION_PAGINA = 0.90          # parte de una página cubierta por un agregado/quitado para llamarla página
MIN_TOKENS_PAGINA = 3
MAX_TEXTO_LADO = 4000           # caracteres de texto por lado en la salida
UMBRAL_FOLIO = 0.40
MARGEN_IMAGEN = 0.01            # holgura (fracción de página) alrededor de una caja de imagen del PDF nativo
IMAGEN_SIN_PAR = True           # un modificado/cifra con palabra equivalente en la capa nativa NO lo explica una imagen
MAX_PALABRAS_IMAGEN = 14        # más largo que esto en una imagen ya no es un logo ni una dirección: es un pasaje
TINTA_RAZON = 0.30              # tinta del escaneo / tinta de la capa nativa desde la que el escaneo SÍ tiene el texto
TINTA_MINIMA_NATIVA = 0.01      # fracción de píxeles oscuros mínima en la caja nativa para poder comparar tinta
ZOOM_TINTA = 1.5                # render (px por pt) con el que se mide la tinta
REGISTRO_ESCALA = 0.25          # el escaneo se registra contra la capa nativa sobre mapas de tinta reducidos a esta escala
REGISTRO_SIGMA = 2.0            # desenfoque (px del mapa reducido) que ensancha la tinta para que el ECC no se enganche a la línea vecina
REGISTRO_MAX_DESPLAZ = 0.06     # una afín que corre la página más de esta fracción, o escala/gira más que lo de abajo, no es un escaneo
REGISTRO_MAX_ESCALA = 0.10
REGISTRO_MAX_GIRO = 0.10        # |b|+|c| de la parte lineal (~5.7 grados)
GUARDA_TEXTO_NATIVO = 0.004     # si la capa nativa tiene texto aquí, la diferencia es de verdad aunque haya imagen

TIPOS = ("agregado", "quitado", "modificado", "cifra", "movido", "celda", "fila_agregada", "fila_quitada",
         "pagina_agregada", "pagina_quitada")


def _decimal_env(nombre: str, defecto: float) -> float:
    crudo = os.environ.get(nombre)
    if crudo is None or not crudo.strip():
        return defecto
    try:
        v = float(crudo)
    except ValueError:
        _log.warning("%s=%r no es un número: se usa %s", nombre, crudo, defecto)
        return defecto
    if not 0.0 <= v <= 1.0:
        _log.warning("%s=%r fuera de [0, 1]: se usa %s", nombre, crudo, defecto)
        return defecto
    return v


def _entero_env(nombre: str, defecto: int) -> int:
    crudo = os.environ.get(nombre)
    if crudo is None or not crudo.strip():
        return defecto
    try:
        v = int(crudo)
    except ValueError:
        _log.warning("%s=%r no es un entero: se usa %s", nombre, crudo, defecto)
        return defecto
    return v if v > 0 else defecto


# ------------------------------------------------------------------------------------------------ resultado


@dataclass
class Lado:
    """Un lado de la diferencia: el texto y dónde está (``pagina`` 0-based, ``caja`` en px corregidos)."""

    texto: str
    ubicaciones: list[dict] = field(default_factory=list)
    aproximada: bool = False            # el lado no tiene texto propio: la ubicación es la del vecino

    def a_dict(self) -> dict:
        return {"texto": self.texto, "ubicaciones": self.ubicaciones, "aproximada": self.aproximada}


@dataclass
class Diferencia:
    tipo: str                           # uno de TIPOS
    estado: str                         # "cambio" | "incierto"
    confianza: float                    # 0-1: qué tan seguro es el cambio con lo leído
    a: Lado | None
    b: Lado | None
    detalle: dict = field(default_factory=dict)

    def a_dict(self) -> dict:
        return {"tipo": self.tipo, "estado": self.estado, "confianza": round(self.confianza, 4),
                "a": self.a.a_dict() if self.a else None, "b": self.b.a_dict() if self.b else None,
                "detalle": self.detalle}


@dataclass
class Comparacion:
    diferencias: list[Diferencia]
    paginas_a: int
    paginas_b: int
    palabras_a: int
    palabras_b: int
    ruido_descartado: int = 0           # huecos que se juzgaron lectura distinta y NO se reportaron
    tiempo_ms: float = 0.0
    avisos: list[str] = field(default_factory=list)

    @property
    def iguales(self) -> bool:
        """True si no hay ningún cambio confirmado (los ``incierto`` no cuentan)."""
        return not any(d.estado == "cambio" for d in self.diferencias)

    def resumen(self) -> dict:
        por_tipo = Counter(d.tipo for d in self.diferencias)
        por_estado = Counter(d.estado for d in self.diferencias)
        return {"total": len(self.diferencias), "cambios": por_estado.get("cambio", 0),
                "inciertos": por_estado.get("incierto", 0), "por_tipo": dict(por_tipo),
                "ruido_descartado": self.ruido_descartado}

    def a_dict(self) -> dict:
        return {"resumen": self.resumen(), "paginas_a": self.paginas_a, "paginas_b": self.paginas_b,
                "palabras_a": self.palabras_a, "palabras_b": self.palabras_b,
                "tiempo_ms": round(self.tiempo_ms, 1), "avisos": self.avisos,
                "diferencias": [d.a_dict() for d in self.diferencias]}

    def html(self) -> str:
        return informe_html(self)


# ------------------------------------------------------------------------------------------------ palabras


class _Tok:
    __slots__ = ("txt", "can", "pag", "caja", "conf", "dig", "ini", "nat")

    def __init__(self, txt, can, pag, caja, conf, dig, ini=False, nat=False):
        self.nat = nat                      # viene de la capa de texto del PDF, no del OCR
        self.ini = ini                      # primera palabra de su renglón
        self.txt = txt
        self.can = can
        self.pag = pag
        self.caja = caja
        self.conf = conf
        self.dig = dig


_DECIMAL_FINAL = re.compile(r"[.,](\d{1,2})$")
_AGRUPACION = re.compile(r"\d+(?:[.,]\d{3})*")
_CONFUSION_DIGITOS = str.maketrans({"0": "o", "1": "l", "5": "s", "8": "b", "2": "z", "6": "b"})
_CONFUSION_LETRAS = str.maketrans({"0": "o", "1": "l", "i": "l", "5": "s", "8": "b", "2": "z"})
# «º» (ordinal) y «°»/«˚» (grado) son la misma voladita en el papel y el OCR las alterna o las pierde: no son contenido.
# Sin esto «N.º» quedaba «no» (NFKD de º es «o») y «N.°» quedaba «n», y salía un cambio falso entre dos lecturas.
_VOLADITAS = str.maketrans({"º": None, "°": None, "˚": None})


def _canonica(txt: str) -> tuple[str, bool]:
    """(forma canónica, ¿es cifra?). Pliega mayúsculas, tildes, signos y las confusiones del OCR en cifras.

    En una cifra con decimales (1 o 2 dígitos tras el último separador) la forma lleva ``,<decimales>`` al final:
    ``3,5`` y ``35`` no son lo mismo, ``1.000,50`` y ``1,000.50`` sí.
    """
    txt = txt.translate(_VOLADITAS)
    if any(c.isdigit() for c in txt):
        n_dig = sum(c.isdigit() for c in txt)
        n_let = sum(c.isalpha() for c in txt)
        solo_confusas = all(c in "OoIlSsBZz" for c in txt if c.isalpha())
        if n_let >= 3 and n_let > n_dig and not solo_confusas and not re.search(r"\d\d", txt):
            return _solo_letras_y_cifras(anclaje._plegar(txt.translate(_CONFUSION_DIGITOS))), False   # «acuerd0»
        t = anclaje._traducir_confusiones(txt)
        if any(c.isdigit() for c in t):
            cuerpo = re.sub(r"[^\d.,]", "", t).rstrip(".,")
            m = _DECIMAL_FINAL.search(cuerpo)
            if m and not _AGRUPACION.fullmatch(cuerpo[:m.start()]):
                m = None                                      # «62.7.42» no es un decimal: es ruido de puntuación
            return _solo_letras_y_cifras(anclaje._plegar(t)) + ("," + m.group(1) if m else ""), True
    return _solo_letras_y_cifras(anclaje._plegar(txt)), False


def _solo_letras_y_cifras(t: str) -> str:
    """Quita símbolos que ``isalnum`` acepta pero no son letra ni cifra (numerales romanos Unicode, fracciones)."""
    return "".join(c for c in t if unicodedata.category(c)[0] == "L" or unicodedata.category(c) == "Nd")


def _base(can: str) -> str:
    return can.partition(",")[0]


def _ocr_letras(can: str) -> str:
    """Pliegue extra para comparar palabras (no cifras): I/l/1, O/0, rn/m, vv/w, cl/d, ri/n."""
    return can.replace("rn", "m").replace("vv", "w").replace("cl", "d").replace("ri", "n").translate(_CONFUSION_LETRAS)


def _caja_union(cajas):
    cajas = [c for c in cajas if c]
    if not cajas:
        return None
    return (min(c[0] for c in cajas), min(c[1] for c in cajas), max(c[2] for c in cajas), max(c[3] for c in cajas))


def _palabras_de_linea(linea):
    """[(texto, caja, confianza)] de una línea; sin palabras con posición, reparte la caja por caracteres."""
    if linea.palabras:
        return [(p.texto, p.caja, p.confianza) for p in linea.palabras if p.texto and p.texto.strip()]
    partes = linea.texto.split() if linea.texto else []
    if not partes:
        return []
    x0, y0, x1, y1 = linea.caja
    total = sum(len(p) for p in partes) + max(len(partes) - 1, 0)
    pos, salida = 0, []
    for p in partes:
        a = x0 + (x1 - x0) * pos / max(total, 1)
        b = x0 + (x1 - x0) * (pos + len(p)) / max(total, 1)
        salida.append((p, (a, y0, b, y1), linea.confianza))
        pos += len(p) + 1
    return salida


def _cajas_folio(pagina: Pagina) -> set:
    try:
        from legereocr import foliacion
        return {tuple(c.caja) for c in foliacion.candidatos_pagina(pagina) if c.puntaje >= UMBRAL_FOLIO}
    except Exception as exc:                                  # el folio es una optimización: nunca rompe
        _log.debug("folios no detectados en página %s: %s", pagina.indice, exc)
        return set()


_FOLIO_GENERICO = re.compile(r"(?:[^\W\d_]{3,8}\.?\s*)?\d{1,4}(?:\s*(?:de|of|/|-)?\s*\d{1,4})?")


def _es_folio_de_margen(linea, pagina: Pagina) -> bool:
    """Línea en la franja superior o inferior con forma de «Página 3 de 10», «3/10» o «- 3 -», aun con ruido."""
    if not pagina.alto or not (linea.caja[1] > 0.93 * pagina.alto or linea.caja[3] < 0.06 * pagina.alto):
        return False
    texto = re.sub(r"[^\w\s/]|_", " ", linea.texto or "")
    return bool(_FOLIO_GENERICO.fullmatch(" ".join(texto.split()).lower()))


def _dentro(caja, regiones) -> bool:
    cx, cy = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2
    return any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in regiones)


def _tokens_pagina(pagina: Pagina, regiones: list) -> list[_Tok]:
    folios = _cajas_folio(pagina)
    nativo = pagina.origen_texto == "nativo"
    lineas = list(enumerate(pagina.lineas))
    if lineas and all(ln.orden >= 0 for _, ln in lineas):
        lineas.sort(key=lambda p: p[1].orden)
    salida: list[_Tok] = []
    previa_termina_en_guion = False
    for _, ln in lineas:
        if tuple(ln.caja) in folios or _es_folio_de_margen(ln, pagina):
            continue
        primera = True
        for txt, caja, conf in _palabras_de_linea(ln):
            if regiones and _dentro(caja, regiones):
                continue
            can, dig = _canonica(txt)
            if not can:
                continue
            conf = 1.0 if nativo else float(conf)
            if (primera and previa_termina_en_guion and salida and txt[:1].isalpha() and txt[:1].islower()):
                ant = salida[-1]
                ant.txt = ant.txt[:-1] + txt
                ant.can, ant.dig = _canonica(ant.txt)
                ant.conf = min(ant.conf, conf)
            else:
                salida.append(_Tok(txt, can, pagina.indice, tuple(caja), conf, dig, primera, nativo))
            primera = False
        previa_termina_en_guion = (bool(salida) and len(salida[-1].txt) >= 2
                                   and salida[-1].txt[-1] in "-‐­" and salida[-1].txt[-2].isalpha()
                                   and salida[-1].pag == pagina.indice)
    return salida


def _tokens_documento(doc: Documento, regiones: dict) -> list[_Tok]:
    salida: list[_Tok] = []
    for pag in doc.paginas:
        salida.extend(_tokens_pagina(pag, regiones.get(pag.indice, [])))
    return salida


# ------------------------------------------------------------------------------------------------ alineación


def _lis(pares: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Subsecuencia creciente más larga en j de pares ordenados por i."""
    import bisect
    colas: list[int] = []
    idx_cola: list[int] = []
    previo = [-1] * len(pares)
    for k, (_, j) in enumerate(pares):
        p = bisect.bisect_left(colas, j)
        if p == len(colas):
            colas.append(j)
            idx_cola.append(k)
        else:
            colas[p] = j
            idx_cola[p] = k
        previo[k] = idx_cola[p - 1] if p > 0 else -1
    resultado, k = [], idx_cola[-1] if idx_cola else -1
    while k >= 0:
        resultado.append(pares[k])
        k = previo[k]
    return resultado[::-1]


def _anclas_k(ca, cb, a0, a1, b0, b1, k: int) -> list[tuple[int, int]]:
    """Inicios (i, j) de las k-gramas únicas en ambos tramos, en orden creciente en los dos lados."""
    if a1 - a0 < k or b1 - b0 < k:
        return []
    ga = Counter(tuple(ca[i:i + k]) for i in range(a0, a1 - k + 1))
    gb: dict = {}
    cuenta_b = Counter()
    for j in range(b0, b1 - k + 1):
        g = tuple(cb[j:j + k])
        cuenta_b[g] += 1
        gb[g] = j
    cand = [(i, gb[g]) for i in range(a0, a1 - k + 1)
            for g in (tuple(ca[i:i + k]),) if ga[g] == 1 and cuenta_b.get(g) == 1]
    return _lis(cand) if cand else []


def _alinear(ca: list[int], cb: list[int]) -> list[tuple[int, int]]:
    """Pares (i, j) de palabras iguales alineadas.

    Paciencia sobre k-gramas únicas (k = 4, 3, 2) extendidas a corridas maximales: una palabra común que coincide
    por azar no ancla nada, una frase sí. Solo en tramos chicos se aceptan anclas de una palabra; en los tramos sin
    ninguna ancla se usa difflib (si el producto de tamaños es razonable).
    """
    pares: list[tuple[int, int]] = []
    pila = [(0, len(ca), 0, len(cb))]
    while pila:
        a0, a1, b0, b1 = pila.pop()
        while a0 < a1 and b0 < b1 and ca[a0] == cb[b0]:
            pares.append((a0, b0))
            a0 += 1
            b0 += 1
        while a0 < a1 and b0 < b1 and ca[a1 - 1] == cb[b1 - 1]:
            a1 -= 1
            b1 -= 1
            pares.append((a1, b1))
        if a0 >= a1 or b0 >= b1:
            continue
        anclas, k_usado = [], 0
        for k in (4, 3, 2):
            anclas = _anclas_k(ca, cb, a0, a1, b0, b1, k)
            if anclas:
                k_usado = k
                break
        if not anclas and max(a1 - a0, b1 - b0) <= TRAMO_CHICO:
            anclas = _anclas_k(ca, cb, a0, a1, b0, b1, 1)
            k_usado = 1
        if anclas:
            ia, ib = a0, b0                    # primer índice libre a cada lado
            for n, (i, j) in enumerate(anclas):
                sig_i, sig_j = anclas[n + 1] if n + 1 < len(anclas) else (a1, b1)
                # extender hacia atrás (sin pasar de lo ya usado) y hacia delante (sin pasar de la próxima ancla)
                ii, jj = i, j
                while ii > ia and jj > ib and ca[ii - 1] == cb[jj - 1]:
                    ii -= 1
                    jj -= 1
                fi, fj = i + k_usado, j + k_usado
                while fi < sig_i and fj < sig_j and fi < a1 and fj < b1 and ca[fi] == cb[fj]:
                    fi += 1
                    fj += 1
                pares.extend(zip(range(ii, fi), range(jj, fj)))
                pila.append((ia, ii, ib, jj))
                ia, ib = fi, fj
            pila.append((ia, a1, ib, b1))
        elif (a1 - a0) * (b1 - b0) <= LIMITE_SEGMENTO:
            sm = SequenceMatcher(None, ca[a0:a1], cb[b0:b1], autojunk=False)
            for bloque in sm.get_matching_blocks():
                for t in range(bloque.size):
                    pares.append((a0 + bloque.a + t, b0 + bloque.b + t))
        # tramo enorme y sin anclas (texto degenerado): queda como una sola diferencia
    pares = sorted(set(pares))
    return _limpiar_islas(pares, ca, cb)


def _limpiar_islas(pares, ca, cb, pasadas: int = 4):
    """Quita coincidencias sueltas de palabras comunes entre dos cambios (parecidos fortuitos, no anclas).

    Una isla de menos de ``MIN_ISLA`` palabras iguales entre dos cambios de al menos ``GRANDE_ISLA`` palabras cada
    uno no es un punto de referencia: las dos diferencias se funden en una sola.
    """
    if len(pares) < 2:
        return pares
    for _ in range(pasadas):
        corridas, ini = [], 0
        for k in range(1, len(pares) + 1):
            if k == len(pares) or pares[k] != (pares[k - 1][0] + 1, pares[k - 1][1] + 1):
                corridas.append((ini, k))
                ini = k
        quitar = []
        for n, (k0, k1) in enumerate(corridas):
            if k1 - k0 >= MIN_ISLA:
                continue
            pi, pj = pares[corridas[n - 1][1] - 1] if n else (-1, -1)
            si, sj = pares[corridas[n + 1][0]] if n + 1 < len(corridas) else (len(ca), len(cb))
            i0, j0 = pares[k0]
            i1, j1 = pares[k1 - 1]
            antes = (i0 - pi - 1, j0 - pj - 1)
            despues = (si - i1 - 1, sj - j1 - 1)
            if max(antes) >= GRANDE_ISLA and max(despues) >= GRANDE_ISLA:
                quitar.append((k0, k1))
        if not quitar:
            break
        borrar = {k for k0, k1 in quitar for k in range(k0, k1)}
        pares = [p for k, p in enumerate(pares) if k not in borrar]
    return pares


def _huecos(pares, na: int, nb: int):
    """[(i1, i2, j1, j2)] de lo que queda entre los pares alineados."""
    huecos, ia, ib = [], 0, 0
    for i, j in pares:
        if i > ia or j > ib:
            huecos.append((ia, i, ib, j))
        ia, ib = i + 1, j + 1
    if na > ia or nb > ib:
        huecos.append((ia, na, ib, nb))
    return huecos


def _deslizar(toks: list[_Tok], k1: int, k2: int, lo: int, hi: int) -> int:
    """Desplazamiento (en palabras) que deja un agregado/quitado empezando en inicio de renglón.

    Un bloque ``[k1, k2)`` puede rotarse sobre palabras iguales sin cambiar el resultado
    («CLAUSULA nueva ... CLAUSULA» vs «... CLAUSULA nueva ...»); se elige la rotación que arranca y termina en
    frontera de renglón, y si hay empate la más cercana a la original.
    """
    def puntaje(a: int, b: int) -> int:
        return int(toks[a].ini) + int(b >= len(toks) or toks[b].ini)

    mejor, delta_mejor, d = puntaje(k1, k2), 0, 0
    a, b = k1, k2
    while b < hi and a >= lo and toks[a].can == toks[b].can:
        a += 1
        b += 1
        d += 1
        if b <= len(toks) and a < len(toks) and puntaje(a, b) > mejor:
            mejor, delta_mejor = puntaje(a, b), d
    a, b, d = k1, k2, 0
    while a > lo and toks[a - 1].can == toks[b - 1].can:
        a -= 1
        b -= 1
        d -= 1
        if puntaje(a, b) > mejor:
            mejor, delta_mejor = puntaje(a, b), d
    return delta_mejor


# ------------------------------------------------------------------------------------------------ evaluación


@dataclass
class _Cfg:
    conf_alta: float
    ratio: float
    vocab: Counter = field(default_factory=Counter)     # formas canónicas de TODAS las palabras de las dos versiones


def _ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if len(a) > 3000 or len(b) > 3000:
        return SequenceMatcher(None, a[:3000], b[:3000], autojunk=False).quick_ratio()
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _lev_hasta(a: str, b: str, k: int) -> bool:
    """¿Distancia de edición entre ``a`` y ``b`` de a lo más ``k``? (cadenas cortas)"""
    if abs(len(a) - len(b)) > k or len(a) > 60 or len(b) > 60:
        return False
    previa = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        actual = [i]
        for j, cb in enumerate(b, 1):
            actual.append(min(previa[j] + 1, actual[j - 1] + 1, previa[j - 1] + (ca != cb)))
        previa = actual
    return previa[-1] <= k


def _parecidas(sa: str, sb: str, ratio: float) -> bool:
    """Dos lecturas que difieren en una letra (o dos si son largas) o con razón de caracteres alta."""
    if _lev_hasta(sa, sb, 1) or (min(len(sa), len(sb)) >= 4 and _lev_hasta(sa, sb, 2)):
        return True
    return _ratio(sa, sb) >= ratio


def _mismo_token(x: _Tok, y: _Tok, ratio: float) -> bool:
    """¿Dos palabras de un hueco son la misma leída distinto? (largas y parecidas)"""
    if x.dig != y.dig or min(len(x.can), len(y.can)) < 4:
        return False
    if x.dig:
        return _base(x.can) == _base(y.can) or anclaje._damerau1(_base(x.can), _base(y.can))
    return _parecidas(_ocr_letras(x.can), _ocr_letras(y.can), ratio)


def _mismas_palabras_en_otro_orden(ta: list[_Tok], tb: list[_Tok], ratio: float) -> bool:
    """¿Cada palabra de ``ta`` tiene su par (igual o leída parecido) en ``tb``, sin importar el orden?"""
    if len(ta) != len(tb):
        return False
    libres = list(tb)
    for x in ta:
        for y in libres:
            if x.can == y.can or (not x.dig and _mismo_token(x, y, ratio)):   # una cifra distinta nunca es lectura
                libres.remove(y)
                break
        else:
            return False
    return True


def _refinar(ta: list[_Tok], tb: list[_Tok], ratio: float):
    """Parte un hueco de reemplazo en sub-huecos: las palabras parecidas de uno y otro lado se emparejan.

    Evita que una palabra mal leída pegada a un pasaje agregado o quitado arrastre al pasaje en una sola
    diferencia. LCS con igualdad difusa; solo cuando un lado tiene a lo más 2 palabras y el otro 4 o más (en
    huecos parejos emparejaría palabras sin relación). Devuelve [(i0, i1, j0, j1)] relativos.
    """
    n, m = len(ta), len(tb)
    if min(n, m) > 2 or max(n, m) < 4:
        return [(0, n, 0, m)]
    lcs = [[0] * (m + 1) for _ in range(n + 1)]
    igual = [[_mismo_token(ta[i], tb[j], ratio) for j in range(m)] for i in range(n)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            lcs[i][j] = (lcs[i + 1][j + 1] + 1 if igual[i][j] else max(lcs[i + 1][j], lcs[i][j + 1]))
    if lcs[0][0] == 0:
        return [(0, n, 0, m)]
    huecos, i, j, ia, ib = [], 0, 0, 0, 0
    while i < n and j < m:
        if igual[i][j]:
            if i > ia or j > ib:
                huecos.append((ia, i, ib, j))
            huecos.append((i, i + 1, j, j + 1))
            i += 1
            j += 1
            ia, ib = i, j
        elif lcs[i + 1][j] >= lcs[i][j + 1]:
            i += 1
        else:
            j += 1
    if n > ia or m > ib:
        huecos.append((ia, n, ib, m))
    return huecos


def _media(ts) -> float:
    return sum(t.conf for t in ts) / len(ts) if ts else 1.0


def _minimo(ts) -> float:
    return min((t.conf for t in ts), default=1.0)


def _es_basura(t: _Tok) -> bool:
    return len(t.can) <= 1 and t.conf < 0.85


def _forma(t: _Tok) -> str:
    """Forma para comparar: las cifras tal cual y las letras con el pliegue de confusiones del OCR."""
    if not t.dig:
        return _ocr_letras(t.can)
    return re.sub(r"\D+", lambda m: _ocr_letras(m.group()), _base(t.can))


def _marcas(ts) -> list[str]:
    """Decimales de las cifras de un hueco, leídos sobre el texto pegado (``1,`` + ``1%`` es ``1,1%``)."""
    texto = "".join(t.txt for t in ts if t.dig)
    salida = []
    for corrida in re.findall(r"\d[\d.,]*\d|\d", texto):
        m = _DECIMAL_FINAL.search(corrida)
        if m and _AGRUPACION.fullmatch(corrida[:m.start()]):
            salida.append(m.group(1))
    return salida


def _evaluar(ta: list[_Tok], tb: list[_Tok], cfg: _Cfg, orden_libre: bool = False):
    """(tipo, estado, confianza) de un hueco, o None si es ruido de lectura o no hay cambio.

    La confianza del OCR sobre una palabra mal leída suele ser alta, así que no basta: se pesa también la
    procedencia (dos capas de texto nativas no se equivocan), la razón de caracteres y si la forma aparece en otra
    parte de alguno de los dos documentos (una palabra casi igual a otra que sí se repite es una lectura mala).
    """
    ta = [t for t in ta if not _es_basura(t)]
    tb = [t for t in tb if not _es_basura(t)]
    if not ta and not tb:
        return None
    if ta and tb:
        va = [_forma(t) for t in ta]
        vb = [_forma(t) for t in tb]
        sa, sb = "".join(va), "".join(vb)
        if sa == sb or (orden_libre and sorted(sa) == sorted(sb)):
            if _marcas(ta) != _marcas(tb):
                return "cifra", "cambio", min(_minimo(ta), _minimo(tb))
            return None
        minc = min(_minimo(ta), _minimo(tb))
        todo_nativo = all(t.nat for t in ta + tb)
        if orden_libre and not todo_nativo and _mismas_palabras_en_otro_orden(ta, tb, cfg.ratio):
            return None
        if len(ta) >= 4 and len(tb) >= 4 and _ratio(sa, sb) < REESCRITO:
            return "reescrito", "cambio", min(_media(ta), _media(tb))
        da = [t.can for t in ta if t.dig]
        db = [t.can for t in tb if t.dig]
        if (da or db) and da != db:
            ra = "".join(v for t, v in zip(ta, va) if not t.dig)
            rb = "".join(v for t, v in zip(tb, vb) if not t.dig)
            if _ratio(ra, rb) >= 0.85 or not (ra or rb):
                na = "".join(_base(t.can) for t in ta if t.dig)
                nb = "".join(_base(t.can) for t in tb if t.dig)
                minc_num = min(_minimo([t for t in ta if t.dig]), _minimo([t for t in tb if t.dig]))
                truncada = bool(na and nb and 0 < abs(len(na) - len(nb)) <= 3
                                and (na.startswith(nb) or nb.startswith(na)))
                if (not todo_nativo and na and nb
                        and (truncada or (anclaje._damerau1(na, nb) and minc_num < cfg.conf_alta))):
                    return "cifra", "incierto", minc_num
                if not todo_nativo and minc_num < CONF_MINIMA_CAMBIO:
                    return "cifra", "incierto", minc_num
                return "cifra", "cambio", minc_num
            if not todo_nativo and min(_media(ta), _media(tb)) < CONF_AFIRMAR:
                return "modificado", "incierto", min(_media(ta), _media(tb))
            return "modificado", "cambio", min(_media(ta), _media(tb))
        if _parecidas(sa, sb, cfg.ratio) and not todo_nativo:
            if minc < cfg.conf_alta:
                return None
            dentro = Counter(t.can for t in ta + tb)
            inedita_a = any(cfg.vocab.get(t.can, 0) - dentro[t.can] <= 0 for t in ta if not t.dig)
            inedita_b = any(cfg.vocab.get(t.can, 0) - dentro[t.can] <= 0 for t in tb if not t.dig)
            if inedita_a != inedita_b:
                return None
            return "modificado", "incierto", minc
        if not todo_nativo and minc < 0.85:
            return "modificado", "incierto", minc            # lectura muy dudosa de un lado: no se afirma
        return "modificado", "cambio", min(_media(ta), _media(tb))
    toks = ta or tb
    media = _media(toks)
    suelto = all(len(t.can) <= 1 for t in toks) and not all(t.nat for t in toks)
    estado = "incierto" if (len(toks) <= 3 and media < 0.80) or suelto else "cambio"
    return ("quitado" if ta else "agregado"), estado, media


# ------------------------------------------------------------------------------------------------ lados


def _lado(toks: list[_Tok], todos: list[_Tok], pos: int) -> Lado:
    """Lado con texto y ubicaciones por página; sin palabras propias usa el vecino de la posición ``pos``."""
    if not toks:
        vecino = None
        if todos:
            vecino = todos[pos - 1] if pos > 0 else todos[0]
        ubic = [{"pagina": vecino.pag, "caja": [round(float(x), 1) for x in vecino.caja]}] if vecino else []
        return Lado("", ubic, True)
    por_pagina: dict[int, list] = {}
    for t in toks:
        por_pagina.setdefault(t.pag, []).append(t.caja)
    ubic = [{"pagina": p, "caja": [round(float(x), 1) for x in _caja_union(c)]} for p, c in por_pagina.items()]
    texto = " ".join(t.txt for t in toks)
    return Lado(texto[:MAX_TEXTO_LADO], ubic, False)


def _contexto(todos: list[_Tok], pos: int, n: int = 6) -> str:
    return " ".join(t.txt for t in todos[max(0, pos - n):pos])[:200]


# ------------------------------------------------------------------------------------------------ tablas


def _tokens_texto(texto: str, conf: float, pag: int, caja, nat: bool = False) -> list[_Tok]:
    salida = []
    for p in (texto or "").split():
        can, dig = _canonica(p)
        if can:
            salida.append(_Tok(p, can, pag, tuple(caja), conf, dig, False, nat))
    return salida


def _firma_tabla(tabla) -> Counter:
    c: Counter = Counter()
    for celda in tabla.celdas:
        for p in (celda.texto or "").split():
            can, _ = _canonica(p)
            if can:
                c[can] += 1
    return c


def _jaccard(a: Counter, b: Counter) -> float:
    inter = sum((a & b).values())
    union = sum((a | b).values())
    return inter / union if union else 0.0


def _filas(tabla) -> list[list]:
    filas: dict[int, dict[int, object]] = {}
    for c in tabla.celdas:
        filas.setdefault(c.fila, {})[c.columna] = c
    return [[f[k] for k in sorted(f)] for _, f in sorted(filas.items())]


def _clave_fila(fila) -> str:
    return "".join(_canonica(c.texto or "")[0] for c in fila)


def _fraccion_celdas(f1, f2) -> float:
    """Fracción de columnas de dos filas con la misma celda (ignora celdas vacías)."""
    c1 = {c.columna: _canonica(c.texto or "")[0] for c in f1}
    c2 = {c.columna: _canonica(c.texto or "")[0] for c in f2}
    iguales = sum(1 for k, v in c1.items() if v and c2.get(k) == v)
    return iguales / max(len(c1), len(c2), 1)


def _lado_fila(fila, pag: int) -> Lado:
    caja = _caja_union([tuple(c.caja) for c in fila])
    return Lado(" | ".join((c.texto or "") for c in fila)[:MAX_TEXTO_LADO],
                [{"pagina": pag, "caja": [round(float(x), 1) for x in caja]}] if caja else [])


def _tablas_de(doc: Documento) -> list:
    return [(p.indice, t) for p in doc.paginas for t in (getattr(p, "tablas", None) or [])]


def _emparejar_tablas(ta: list, tb: list) -> list[tuple[int, int]]:
    """Pares (i, j) de tablas que son la misma en ambas versiones (palabras en común y cercanía de página)."""
    firmas_a = [_firma_tabla(t) for _, t in ta]
    firmas_b = [_firma_tabla(t) for _, t in tb]
    candidatas = sorted(((_jaccard(firmas_a[i], firmas_b[j]), -abs(ta[i][0] - tb[j][0]), i, j)
                         for i in range(len(ta)) for j in range(len(tb))), reverse=True)
    usadas_a: set[int] = set()
    usadas_b: set[int] = set()
    parejas: list[tuple[int, int]] = []
    for sim, _, i, j in candidatas:
        if sim < 0.40:
            break
        if i in usadas_a or j in usadas_b:
            continue
        usadas_a.add(i)
        usadas_b.add(j)
        parejas.append((i, j))
    return parejas


def _comparar_tablas(ta: list, tb: list, parejas: list, cfg: _Cfg, nat_a: set, nat_b: set) -> tuple[list[Diferencia], int]:
    """Filas y celdas que cambian entre las tablas emparejadas. Las sin pareja se quedan en el flujo de texto."""
    diffs: list[Diferencia] = []
    ruido = 0
    for i, j in parejas:
        (pa, tab_a), (pb, tab_b) = ta[i], tb[j]
        fa, fb = _filas(tab_a), _filas(tab_b)
        ka = [_clave_fila(f) for f in fa]
        kb = [_clave_fila(f) for f in fb]
        # clave de alineación: primera celda (la etiqueta de la fila) si es única; si no, la fila entera
        la = [_canonica(f[0].texto or "")[0] if f else "" for f in fa]
        lb = [_canonica(f[0].texto or "")[0] if f else "" for f in fb]
        unica = (len(set(la)) == len(la) and len(set(lb)) == len(lb) and all(la) and all(lb))
        claves_a, claves_b = (la, lb) if unica else (ka, kb)
        ids: dict[str, int] = {}
        sm = SequenceMatcher(None, [ids.setdefault(k, len(ids)) for k in claves_a],
                             [ids.setdefault(k, len(ids)) for k in claves_b], autojunk=False)
        emparejadas: list[tuple[int, int]] = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                emparejadas.extend(zip(range(i1, i2), range(j1, j2)))
        # filas sin pareja exacta: si se parecen (misma fila con una etiqueta o celda mal leída o cambiada), se emparejan
        libres_a = [x for x in range(len(fa)) if x not in {m for m, _ in emparejadas}]
        libres_b = [y for y in range(len(fb)) if y not in {n for _, n in emparejadas}]
        cand = sorted(((max(_ratio(ka[x], kb[y]), _fraccion_celdas(fa[x], fb[y])), x, y)
                       for x in libres_a for y in libres_b), reverse=True)
        for sim, x, y in cand:
            if sim < 0.5:
                break
            if x in libres_a and y in libres_b:
                libres_a.remove(x)
                libres_b.remove(y)
                emparejadas.append((x, y))
        ya_a = {x for x, _ in emparejadas}
        ya_b = {y for _, y in emparejadas}
        for x, f in enumerate(fa):
            if x not in ya_a:
                diffs.append(Diferencia("fila_quitada", "cambio", 1.0, _lado_fila(f, pa), None, {}))
        for y, f in enumerate(fb):
            if y not in ya_b:
                diffs.append(Diferencia("fila_agregada", "cambio", 1.0, None, _lado_fila(f, pb), {}))
        for x, y in emparejadas:
            ca = {c.columna: c for c in fa[x]}
            cb = {c.columna: c for c in fb[y]}
            for col in sorted(set(ca) | set(cb)):
                celda_a, celda_b = ca.get(col), cb.get(col)
                txa = _tokens_texto(celda_a.texto if celda_a else "", _conf_celda(celda_a), pa,
                                    celda_a.caja if celda_a else (0, 0, 0, 0), pa in nat_a)
                txb = _tokens_texto(celda_b.texto if celda_b else "", _conf_celda(celda_b), pb,
                                    celda_b.caja if celda_b else (0, 0, 0, 0), pb in nat_b)
                ev = _evaluar(txa, txb, cfg, orden_libre=True)
                if ev is None:
                    if [t.can for t in txa] != [t.can for t in txb]:
                        ruido += 1
                    continue
                lado_a = Lado(" ".join(t.txt for t in txa),
                              [{"pagina": pa, "caja": [round(float(v), 1) for v in celda_a.caja]}]
                              if celda_a else [])
                lado_b = Lado(" ".join(t.txt for t in txb),
                              [{"pagina": pb, "caja": [round(float(v), 1) for v in celda_b.caja]}]
                              if celda_b else [])
                encab = fa[x][0].texto if fa[x] else ""
                diffs.append(Diferencia("celda", ev[1], ev[2], lado_a, lado_b,
                                        {"fila": (celda_a or celda_b).fila, "columna": col,
                                         "fila_etiqueta": (encab or "")[:80], "clase": ev[0]}))
    return diffs, ruido


def _conf_celda(celda) -> float:
    if celda is None:
        return 1.0
    c = celda.conf_ocr if celda.conf_ocr is not None else celda.confianza
    return float(c)


# ------------------------------------------------------------------------------------------------ comparación


def _detectar_movidos(pend: list[dict]) -> list[dict]:
    """Funde pares quitado/agregado casi iguales en un ``movido``."""
    quitados = [d for d in pend if d["tipo"] == "quitado" and len(d["ta"]) >= MIN_MOVIDO]
    agregados = [d for d in pend if d["tipo"] == "agregado" and len(d["tb"]) >= MIN_MOVIDO]
    if not quitados or not agregados or len(quitados) * len(agregados) > MAX_CANDIDATOS_MOVIDO ** 2:
        return _movidos_dentro_de_quitados(pend) if quitados and agregados and len(pend) <= MAX_CANDIDATOS_MOVIDO else pend
    bolsa_q = [Counter(t.can for t in d["ta"]) for d in quitados]
    bolsa_a = [Counter(t.can for t in d["tb"]) for d in agregados]
    candidatos = sorted(((_jaccard(bolsa_q[i], bolsa_a[j]), i, j)
                         for i in range(len(quitados)) for j in range(len(agregados))), reverse=True)
    usados_q, usados_a, retirar = set(), set(), []
    for sim, i, j in candidatos:
        if sim < 0.75:
            break
        if i in usados_q or j in usados_a:
            continue
        q, a = quitados[i], agregados[j]
        razon = _ratio("".join(t.can for t in q["ta"]), "".join(t.can for t in a["tb"]))
        if razon < SIM_MOVIDO:
            continue
        usados_q.add(i)
        usados_a.add(j)
        retirar.extend((q, a))
        pend.append({"tipo": "movido", "estado": "cambio", "conf": min(_media(q["ta"]), _media(a["tb"])),
                     "ta": q["ta"], "tb": a["tb"], "pa": q["pa"], "pb": a["pb"], "similitud": round(razon, 4)})
    ids_retirar = {id(d) for d in retirar}
    pend = [d for d in pend if id(d) not in ids_retirar]
    return _movidos_dentro_de_quitados(pend)


def _fraccion_caja(caja, pagina: Pagina):
    if not pagina.ancho or not pagina.alto:
        return None
    return (caja[0] / pagina.ancho, caja[1] / pagina.alto, caja[2] / pagina.ancho, caja[3] / pagina.alto)


def _en_alguna(cx: float, cy: float, cajas, holgura: float) -> bool:
    return any(b[0] - holgura <= cx <= b[2] + holgura and b[1] - holgura <= cy <= b[3] + holgura for b in cajas)


def _marcar_texto_de_imagenes(diffs: list[Diferencia], doc_a: Documento, doc_b: Documento) -> list[Diferencia]:
    """Con un PDF nativo de un lado y un escaneo del otro, el texto que el OCR lee DENTRO de una imagen de la capa
    nativa (logos, direcciones y gráficos del cuerpo) no tiene par porque esa capa no trae el texto de sus imágenes:
    no es un cambio sino un incierto. Solo si el pasaje es corto (un pasaje largo sí es una adición) y la capa
    nativa no tiene texto en ese punto. Las cajas de imagen vienen de la ingesta (``diagnostico["cajas_imagen"]``);
    sin ellas (documentos de versiones anteriores o armados a mano) no hace nada."""
    margen = _decimal_env("LEGERE_COMPARAR_IMAGENES", MARGEN_IMAGEN)
    if margen <= 0:
        return diffs
    tope = _entero_env("LEGERE_COMPARAR_IMAGENES_MAX", MAX_PALABRAS_IMAGEN)
    nat_a = bool(doc_a.paginas) and all(p.origen_texto == "nativo" for p in doc_a.paginas)
    nat_b = bool(doc_b.paginas) and all(p.origen_texto == "nativo" for p in doc_b.paginas)
    if nat_a == nat_b:
        return diffs
    doc_ocr, doc_nat = (doc_b, doc_a) if nat_a else (doc_a, doc_b)
    pag_ocr = {p.indice: p for p in doc_ocr.paginas}
    pag_nat = {p.indice: p for p in doc_nat.paginas if p.diagnostico.get("cajas_imagen")}
    if not pag_nat:
        return diffs
    misma_cuenta = len(doc_a.paginas) == len(doc_b.paginas)
    lineas_nat: dict[int, list] = {}
    salida = []
    for d in diffs:
        if d.estado != "cambio" or d.tipo not in ("agregado", "quitado", "modificado", "cifra", "movido"):
            salida.append(d)
            continue
        lado_ocr, lado_nat = (d.a, d.b) if not nat_a else (d.b, d.a)
        if IMAGEN_SIN_PAR and d.tipo in ("modificado", "cifra") and lado_nat and lado_nat.texto:
            salida.append(d)
            continue
        if not lado_ocr or not lado_ocr.texto or not lado_ocr.ubicaciones or len(lado_ocr.texto.split()) > tope:
            salida.append(d)
            continue
        u = lado_ocr.ubicaciones[0]
        po = pag_ocr.get(u["pagina"])
        pn = None
        if lado_nat and lado_nat.texto and lado_nat.ubicaciones:
            pn = pag_nat.get(lado_nat.ubicaciones[0]["pagina"])
        elif misma_cuenta:
            pn = pag_nat.get(u["pagina"])
        c = _fraccion_caja(u["caja"], po) if po is not None else None
        if pn is None or c is None:
            salida.append(d)
            continue
        cx, cy = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
        if not _en_alguna(cx, cy, pn.diagnostico["cajas_imagen"], margen):
            salida.append(d)
            continue
        if pn.indice not in lineas_nat:
            lineas_nat[pn.indice] = [f for f in (_fraccion_caja(ln.caja, pn) for ln in pn.lineas) if f]
        if _en_alguna(cx, cy, lineas_nat[pn.indice], GUARDA_TEXTO_NATIVO):
            salida.append(d)
            continue
        salida.append(dataclasses.replace(d, estado="incierto", detalle={**d.detalle, "motivo": "texto_de_imagen"}))
    return salida


def _marcar_texto_con_tinta(diffs: list[Diferencia], doc_a: Documento, doc_b: Documento, tinta) -> list[Diferencia]:
    """Texto que SOLO tiene la capa nativa (un ``quitado`` si la nativa es A, un ``agregado`` si es B) y que el escaneo
    no trae: si en el escaneo ese sitio tiene tanta tinta como en la capa nativa, el texto sigue ahí y el OCR no lo
    leyó (cifras y letra chica); si está en blanco, de verdad se quitó. Mide ``tinta`` en ambos y baja a incierto."""
    razon = _decimal_env("LEGERE_COMPARAR_TINTA", TINTA_RAZON)
    if razon <= 0:
        return diffs
    nat_a = bool(doc_a.paginas) and all(p.origen_texto == "nativo" for p in doc_a.paginas)
    nat_b = bool(doc_b.paginas) and all(p.origen_texto == "nativo" for p in doc_b.paginas)
    if nat_a == nat_b or len(doc_a.paginas) != len(doc_b.paginas):
        return diffs
    doc_nat = doc_a if nat_a else doc_b
    tipo = "quitado" if nat_a else "agregado"
    pag_nat = {p.indice: p for p in doc_nat.paginas}
    if hasattr(tinta, "fijar_nativo"):
        tinta.fijar_nativo("a" if nat_a else "b")
    salida = []
    for d in diffs:
        lado = d.a if nat_a else d.b
        otro = d.b if nat_a else d.a
        if (d.estado != "cambio" or d.tipo != tipo or not lado or not lado.texto or not lado.ubicaciones
                or (otro and otro.texto)):
            salida.append(d)
            continue
        u = lado.ubicaciones[0]
        pn = pag_nat.get(u["pagina"])
        c = _fraccion_caja(u["caja"], pn) if pn is not None else None
        try:
            t_a = tinta("a", u["pagina"], c) if c else None
            t_b = tinta("b", u["pagina"], c) if c else None
        except Exception:                                  # noqa: BLE001  (un render fallido no corta la comparación)
            t_a = t_b = None
        t_nat, t_ocr = (t_a, t_b) if nat_a else (t_b, t_a)
        if t_nat is None or t_ocr is None or t_nat < TINTA_MINIMA_NATIVA or t_ocr / t_nat < razon:
            salida.append(d)
            continue
        salida.append(dataclasses.replace(d, estado="incierto", detalle={**d.detalle, "motivo": "tinta_sin_leer"}))
    return salida


def _registrar(nat, escaneo):
    """``escaneo`` llevado al marco de ``nat`` con una afín global (ECC sobre mapas de tinta reducidos y desenfocados).

    La tinta de una caja de la capa nativa se mide en el escaneo en el mismo sitio de la página; con el escaneo girado,
    corrido o a otra escala (±1.5°, ±12 px, 0.98-1.02) la tinta del vecino entra en la caja. Si el ECC no converge o la
    afín no parece un escaneo, devuelve el escaneo sin tocar.

    El escaneo se deforma a SU resolución y con vecino más cercano: reducirlo o interpolar mezcla el trazo fino con el
    blanco y lo deja por encima del umbral de tinta (ataque sin OCR de ``verif-tintareg``: las palabras presentes con
    tinta bajaban de 20/40 a 1-4/40 con bilineal; con vecino más cercano 19-20/40 y las borradas ocultas siguen en 0)."""
    import cv2
    import numpy as np

    alto_n, ancho_n = nat.shape[:2]
    alto_e, ancho_e = escaneo.shape[:2]
    tam = (max(8, int(round(ancho_n * REGISTRO_ESCALA))), max(8, int(round(alto_n * REGISTRO_ESCALA))))

    def mapa(g):
        p = cv2.resize(255 - g, tam, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(p.astype(np.float32) / 255.0, (0, 0), REGISTRO_SIGMA)

    a, b = mapa(nat), mapa(escaneo)
    if a.std() < 1e-4 or b.std() < 1e-4:
        return escaneo
    m = np.eye(2, 3, dtype=np.float32)
    try:
        _, m = cv2.findTransformECC(a, b, m, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 5)
    except cv2.error:
        return escaneo
    if (not np.isfinite(m).all() or abs(m[0, 2]) > REGISTRO_MAX_DESPLAZ * a.shape[1]
            or abs(m[1, 2]) > REGISTRO_MAX_DESPLAZ * a.shape[0]
            or abs(m[0, 0] - 1) > REGISTRO_MAX_ESCALA or abs(m[1, 1] - 1) > REGISTRO_MAX_ESCALA
            or abs(m[0, 1]) + abs(m[1, 0]) > REGISTRO_MAX_GIRO):
        return escaneo
    # salida (px del escaneo en el marco nativo) -> mapa nativo -> (m) mapa del escaneo -> px del escaneo
    a_mapa = np.diag([tam[0] / ancho_e, tam[1] / alto_e, 1.0])
    a_escaneo = np.diag([ancho_e / tam[0], alto_e / tam[1], 1.0])
    total = (a_escaneo @ np.vstack([m.astype(np.float64), [0.0, 0.0, 1.0]]) @ a_mapa)[:2]
    return cv2.warpAffine(escaneo, total, (ancho_e, alto_e), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                          borderValue=255)


class TintaArchivos:
    """Fracción de píxeles oscuros de una caja de página, medida en el render de los archivos originales (PDF o imagen).

    Para ``comparar_documentos(..., tinta=TintaArchivos(ruta_a, ruta_b))``. Reabre el archivo por página (con la
    contraseña si la hay) con la misma ingesta que el análisis; guarda el último render de cada lado."""

    def __init__(self, ruta_a, ruta_b, password_a: str | None = None, password_b: str | None = None):
        self._rutas = {"a": (str(ruta_a), password_a), "b": (str(ruta_b), password_b)}
        self._cache: dict[tuple[str, int], object] = {}
        self._nativo: str | None = None
        self._registrado: dict[int, object] = {}

    def fijar_nativo(self, lado: str) -> None:
        """Dice cuál lado es la capa nativa (las cajas vienen en su fracción de página): el otro se registra contra él."""
        if lado != self._nativo:
            self._nativo = lado
            self._registrado.clear()

    def _gris(self, lado: str, pagina: int):
        clave = (lado, pagina)
        if clave not in self._cache:
            import cv2

            from legereocr.ingesta import imagenes as _img
            from legereocr.ingesta import pdf as _pdf
            ruta, password = self._rutas[lado]
            if ruta.lower().endswith(".pdf"):
                img = _pdf._renderizar_por_ruta(ruta, pagina, ZOOM_TINTA, password)
            else:
                img = _img.leer_imagen(ruta) if pagina == 0 else None
            gris = None if img is None else (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img)
            if len(self._cache) >= 8:
                self._cache.pop(next(iter(self._cache)))
            self._cache[clave] = None if gris is None else gris.copy()
        return self._cache[clave]

    def _escaneo_registrado(self, pagina: int):
        """Escaneo de la página llevado al marco de la capa nativa (afín global por ECC); el escaneo tal cual si el
        registro no converge o sale absurdo, o si ``LEGERE_COMPARAR_REGISTRO=0``."""
        if pagina not in self._registrado:
            esc = "b" if self._nativo == "a" else "a"
            gris = self._gris(esc, pagina)
            nat = self._gris(self._nativo, pagina)
            res = gris
            if gris is not None and nat is not None and _decimal_env("LEGERE_COMPARAR_REGISTRO", 1.0) > 0:
                try:
                    res = _registrar(nat, gris)
                except Exception:                              # noqa: BLE001  (sin registro se mide como antes)
                    res = gris
            if len(self._registrado) >= 8:
                self._registrado.pop(next(iter(self._registrado)))
            self._registrado[pagina] = res
        return self._registrado[pagina]

    def __call__(self, lado: str, pagina: int, caja) -> float | None:
        if self._nativo is not None and lado != self._nativo:
            gris = self._escaneo_registrado(pagina)
        else:
            gris = self._gris(lado, pagina)
        if gris is None:
            return None
        alto, ancho = gris.shape[:2]
        x0, y0 = max(0, int(caja[0] * ancho)), max(0, int(caja[1] * alto))
        x1, y1 = min(ancho, int(caja[2] * ancho) + 1), min(alto, int(caja[3] * alto) + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        recorte = gris[y0:y1, x0:x1]
        return float((recorte < 140).mean())


def _suelto_sin_respaldo(toks: list[_Tok], altos: dict) -> bool:
    """Un agregado o quitado que, con OCR de por medio, no basta para afirmar un cambio: una o dos palabras sin
    cifras (la letra chica y las celdas que el OCR parte o se salta) o texto de la cabecera de la
    página (logos y sellos impresos como imagen, que la capa de texto no tiene)."""
    if len(toks) <= MAX_PALABRAS_SUELTAS and not any(t.dig for t in toks):
        return True
    larga = _decimal_env("LEGERE_COMPARAR_CABECERA", 0.0)      # >0: la cabecera es esa fracción de la página, de cualquier largo
    if len(toks) > MAX_PALABRAS_CABECERA and not larga:
        return False
    banda = larga or BANDA_CABECERA
    for t in toks:
        alto = altos.get(t.pag, 0.0)
        if alto <= 0:
            return False
        y = (t.caja[1] + t.caja[3]) / 2.0 / alto
        if y > banda:
            return False
    return True


def _cancelar_desplazados(pend: list[dict]) -> tuple[list[dict], int]:
    """Un quitado y un agregado cortos con el mismo texto no son un cambio: la palabra o el renglón se corrió de
    sitio (tablas, cabeceras, letra chica que el OCR parte distinto) y cada lado la reporta en un lugar.

    Los pasajes largos los trata ``_detectar_movidos``; aquí van los de menos de ``MIN_MOVIDO`` palabras. Las
    cifras que cambian de valor no se cancelan (su forma canónica difiere)."""
    quitados = [d for d in pend if d["tipo"] == "quitado" and d["ta"] and len(d["ta"]) < MIN_MOVIDO]
    agregados = [d for d in pend if d["tipo"] == "agregado" and d["tb"] and len(d["tb"]) < MIN_MOVIDO]
    if not quitados or not agregados or len(quitados) * len(agregados) > MAX_CANDIDATOS_MOVIDO ** 2:
        return pend, 0
    forma_a = ["".join(t.can for t in d["tb"]) for d in agregados]
    usados: set[int] = set()
    retirar: list[dict] = []
    for q in quitados:
        fq = "".join(t.can for t in q["ta"])
        if len(fq) < MIN_CARACTERES_DESPLAZADO:
            continue
        for j, a in enumerate(agregados):
            if j in usados or len(forma_a[j]) < MIN_CARACTERES_DESPLAZADO:
                continue
            if fq == forma_a[j] or _ratio(fq, forma_a[j]) >= SIM_MOVIDO:
                usados.add(j)
                retirar.extend((q, a))
                break
    ids = {id(d) for d in retirar}
    return [d for d in pend if id(d) not in ids], len(retirar) // 2


def _formas(toks: list[_Tok]) -> list[str]:
    return [_forma(t) for t in toks]


def _pares(formas: list[str]) -> list[tuple[str, str]]:
    return list(zip(formas, formas[1:]))


def _leidos_en_otro_sitio(pend: list[dict], toks_a: list[_Tok], toks_b: list[_Tok]) -> list[dict]:
    """Con OCR de por medio, un agregado o quitado cuyas palabras ya están, en el mismo orden, en el otro documento
    no es contenido nuevo: el OCR partió u ordenó distinto el renglón, o lo leyó en otro sitio de la página. Se
    marca ``incierto``.

    Se mide por pares de palabras seguidas: un par que aparece en el otro lado tantas veces como en este no se
    agregó ni se quitó (así una frase que de verdad se repite una vez más sigue contando)."""
    cuenta_a, cuenta_b = Counter(_pares(_formas(toks_a))), Counter(_pares(_formas(toks_b)))
    salida = []
    for d in pend:
        if d["tipo"] in ("agregado", "quitado") and d["estado"] == "cambio":
            agregado = d["tipo"] == "agregado"
            pares = _pares(_formas(d["tb"] if agregado else d["ta"]))
            propio, otro = (cuenta_b, cuenta_a) if agregado else (cuenta_a, cuenta_b)
            if len(pares) >= MIN_PARES_OTRO_SITIO:
                cubiertos = sum(1 for g in pares if otro[g] > 0 and otro[g] >= propio[g])
                if cubiertos / len(pares) >= COBERTURA_OTRO_SITIO:
                    d = {**d, "estado": "incierto"}
        salida.append(d)
    return salida


def _movidos_dentro_de_quitados(pend: list[dict]) -> list[dict]:
    """Un agregado cuyas palabras están seguidas dentro de un quitado más grande es un párrafo movido.

    Pasa cuando el párrafo que se movió estaba pegado a otro que sí se quitó: los dos huecos quedaron fundidos.
    El quitado se parte en lo anterior, el movido y lo posterior.
    """
    for ag in [d for d in pend if d["tipo"] == "agregado" and len(d["tb"]) >= MIN_MOVIDO]:
        can_a = [t.can for t in ag["tb"]]
        for q in [d for d in pend if d["tipo"] == "quitado" and len(d["ta"]) > len(can_a)]:
            can_q = [t.can for t in q["ta"]]
            if len(can_q) * len(can_a) > 2_000_000:
                continue
            bloque = SequenceMatcher(None, can_q, can_a, autojunk=False).find_longest_match(0, len(can_q), 0, len(can_a))
            if bloque.size < 0.8 * len(can_a):
                continue
            ini = max(0, min(bloque.a - bloque.b, len(can_q) - len(can_a)))
            medio = q["ta"][ini:ini + len(can_a)]
            razon = _ratio("".join(t.can for t in medio), "".join(can_a))
            if razon < SIM_MOVIDO:
                continue
            pend.remove(ag)
            pend.remove(q)
            pend.append({"tipo": "movido", "estado": "cambio", "conf": min(_media(medio), _media(ag["tb"])),
                         "ta": medio, "tb": ag["tb"], "pa": q["pa"] + ini, "pb": ag["pb"], "similitud": round(razon, 4)})
            for trozo, desde in ((q["ta"][:ini], q["pa"]), (q["ta"][ini + len(can_a):], q["pa"] + ini + len(can_a))):
                if trozo:
                    pend.append({"tipo": "quitado", "estado": q["estado"], "conf": _media(trozo), "ta": trozo,
                                 "tb": [], "pa": desde, "pb": q["pb"]})
            break
    return pend


def _paginas_completas(pend, tokens: list[_Tok], lado: str, n_paginas_con_texto: Counter) -> set[int]:
    """Páginas cuyas palabras caen casi todas en agregados (``tb``) o quitados (``ta``)."""
    cubiertas: Counter = Counter()
    for d in pend:
        if d["tipo"] == ("quitado" if lado == "ta" else "agregado"):
            for t in d[lado]:
                cubiertas[t.pag] += 1
    return {p for p, n in cubiertas.items()
            if n_paginas_con_texto[p] >= MIN_TOKENS_PAGINA and n / n_paginas_con_texto[p] >= FRACCION_PAGINA}


def comparar_documentos(doc_a: Documento, doc_b: Documento, *, conf_alta: float | None = None,
                        ratio: float | None = None, tinta=None) -> Comparacion:
    """Compara dos ``Documento`` ya analizados: ``A`` es la base y ``B`` la versión nueva.

    ``tinta`` (opcional): objeto invocable ``tinta(lado, pagina, caja) -> float | None`` con la fracción de píxeles
    oscuros de la ``caja`` (fracciones de página) de la página ``pagina`` del documento ``lado`` (``"a"``/``"b"``);
    ``TintaArchivos`` lo arma desde los archivos. Con nativo de un lado y escaneo del otro, el texto de la capa nativa
    que el escaneo no trae pero cuyo sitio SÍ tiene tinta es una palabra que el OCR no leyó, no una palabra quitada."""
    t0 = time.perf_counter()
    cfg = _Cfg(_decimal_env("LEGERE_COMPARAR_CONF", CONF_ALTA) if conf_alta is None else conf_alta,
               _decimal_env("LEGERE_COMPARAR_RATIO", RATIO_RUIDO) if ratio is None else ratio)
    tope = _entero_env("LEGERE_COMPARAR_MAX_TOKENS", MAX_TOKENS)
    tab_a, tab_b = _tablas_de(doc_a), _tablas_de(doc_b)
    parejas = _emparejar_tablas(tab_a, tab_b) if tab_a and tab_b else []
    reg_a: dict[int, list] = {}
    reg_b: dict[int, list] = {}
    for i, j in parejas:
        reg_a.setdefault(tab_a[i][0], []).append(tuple(tab_a[i][1].region))
        reg_b.setdefault(tab_b[j][0], []).append(tuple(tab_b[j][1].region))
    toks_a = _tokens_documento(doc_a, reg_a)
    toks_b = _tokens_documento(doc_b, reg_b)
    if len(toks_a) > tope or len(toks_b) > tope:
        raise ValueError(f"el documento tiene más de {tope} palabras para comparar "
                         f"(A: {len(toks_a)}, B: {len(toks_b)}); suba LEGERE_COMPARAR_MAX_TOKENS o compare por partes")
    cfg.vocab.update(t.can for t in toks_a)
    cfg.vocab.update(t.can for t in toks_b)
    for tabs in (tab_a, tab_b):
        for _, tabla_ in tabs:
            for celda in tabla_.celdas:
                cfg.vocab.update(_canonica(w)[0] for w in (celda.texto or "").split())
    hay_ocr = any(not t.nat for t in toks_a) or any(not t.nat for t in toks_b)
    altos_a = {p.indice: float(p.alto or 0) for p in doc_a.paginas}
    altos_b = {p.indice: float(p.alto or 0) for p in doc_b.paginas}
    ids: dict[str, int] = {}
    ca = [ids.setdefault(t.can, len(ids)) for t in toks_a]
    cb = [ids.setdefault(t.can, len(ids)) for t in toks_b]
    pares = _alinear(ca, cb)
    pend: list[dict] = []
    ruido = 0
    huecos = _huecos(pares, len(toks_a), len(toks_b))
    for h, (i1, i2, j1, j2) in enumerate(huecos):
        if i1 == i2 and j2 > j1:
            lo = huecos[h - 1][3] if h else 0
            hi = huecos[h + 1][2] if h + 1 < len(huecos) else len(toks_b)
            dlt = _deslizar(toks_b, j1, j2, lo, hi)
            i1 += dlt
            i2 += dlt
            j1 += dlt
            j2 += dlt
        elif j1 == j2 and i2 > i1:
            lo = huecos[h - 1][1] if h else 0
            hi = huecos[h + 1][0] if h + 1 < len(huecos) else len(toks_a)
            dlt = _deslizar(toks_a, i1, i2, lo, hi)
            i1 += dlt
            i2 += dlt
            j1 += dlt
            j2 += dlt
        partes = [(i1, i2, j1, j2)]
        if i2 > i1 and j2 > j1:
            partes = [(i1 + a0, i1 + a1, j1 + b0, j1 + b1)
                      for a0, a1, b0, b1 in _refinar(toks_a[i1:i2], toks_b[j1:j2], cfg.ratio)]
        for pi1, pi2, pj1, pj2 in partes:
            ta, tb = toks_a[pi1:pi2], toks_b[pj1:pj2]
            ev = _evaluar(ta, tb, cfg)
            if ev is None:
                ruido += 1
                continue
            if ev[0] == "reescrito":
                pend.append({"tipo": "quitado", "estado": ev[1], "conf": _media(ta), "ta": ta, "tb": [], "pa": pi1, "pb": pj1})
                pend.append({"tipo": "agregado", "estado": ev[1], "conf": _media(tb), "ta": [], "tb": tb, "pa": pi2, "pb": pj1})
                continue
            if hay_ocr and ev[1] == "cambio" and ev[0] in ("agregado", "quitado"):
                if _suelto_sin_respaldo(ta or tb, altos_a if ta else altos_b):
                    ev = (ev[0], "incierto", ev[2])
            pend.append({"tipo": ev[0], "estado": ev[1], "conf": ev[2], "ta": ta, "tb": tb, "pa": pi1, "pb": pj1})
    pend = _detectar_movidos(pend)
    pend, cancelados = _cancelar_desplazados(pend)
    ruido += cancelados
    if hay_ocr:
        pend = _leidos_en_otro_sitio(pend, toks_a, toks_b)

    cuenta_a = Counter(t.pag for t in toks_a)
    cuenta_b = Counter(t.pag for t in toks_b)
    pag_quitadas = _paginas_completas(pend, toks_a, "ta", cuenta_a)
    pag_agregadas = _paginas_completas(pend, toks_b, "tb", cuenta_b)

    diffs: list[Diferencia] = []
    for d in pend:
        if d["tipo"] == "quitado" and {t.pag for t in d["ta"]} <= pag_quitadas:
            continue
        if d["tipo"] == "agregado" and {t.pag for t in d["tb"]} <= pag_agregadas:
            continue
        a = _lado(d["ta"], toks_a, d["pa"]) if d["tipo"] != "agregado" else _lado([], toks_a, d["pa"])
        b = _lado(d["tb"], toks_b, d["pb"]) if d["tipo"] != "quitado" else _lado([], toks_b, d["pb"])
        detalle = {"contexto": _contexto(toks_b if d["tb"] else toks_a, d["pb"] if d["tb"] else d["pa"])}
        if "similitud" in d:
            detalle["similitud"] = d["similitud"]
        if d["tipo"] == "cifra":
            detalle["antes"] = " ".join(t.txt for t in d["ta"] if t.dig)[:200]
            detalle["despues"] = " ".join(t.txt for t in d["tb"] if t.dig)[:200]
        diffs.append(Diferencia(d["tipo"], d["estado"], max(0.0, min(1.0, d["conf"])), a, b, detalle))
    for p in sorted(pag_quitadas):
        toks = [t for t in toks_a if t.pag == p]
        diffs.append(Diferencia("pagina_quitada", "cambio", _media(toks), _lado(toks, toks_a, 0), None,
                                {"pagina": p}))
    for p in sorted(pag_agregadas):
        toks = [t for t in toks_b if t.pag == p]
        diffs.append(Diferencia("pagina_agregada", "cambio", _media(toks), None, _lado(toks, toks_b, 0),
                                {"pagina": p}))
    if parejas:
        d_tab, r_tab = _comparar_tablas(tab_a, tab_b, parejas, cfg,
                                      {p.indice for p in doc_a.paginas if p.origen_texto == "nativo"},
                                      {p.indice for p in doc_b.paginas if p.origen_texto == "nativo"})
        diffs.extend(d_tab)
        ruido += r_tab

    if hay_ocr:
        diffs = _marcar_texto_de_imagenes(diffs, doc_a, doc_b)
        if tinta is not None:
            diffs = _marcar_texto_con_tinta(diffs, doc_a, doc_b, tinta)

    def clave(d: Diferencia):
        lado = d.b or d.a
        u = lado.ubicaciones[0] if lado and lado.ubicaciones else {"pagina": 0, "caja": [0, 0, 0, 0]}
        return (u["pagina"], u["caja"][1], u["caja"][0])
    diffs.sort(key=clave)
    avisos = []
    if any(not p.lineas for p in doc_a.paginas) or any(not p.lineas for p in doc_b.paginas):
        avisos.append("hay páginas sin texto leído: una página en blanco o ilegible no se puede comparar")
    return Comparacion(diffs, len(doc_a.paginas), len(doc_b.paginas), len(toks_a), len(toks_b), ruido,
                       (time.perf_counter() - t0) * 1000, avisos)


# ------------------------------------------------------------------------------------------------ HTML

_CSS = """
body{font:15px/1.5 system-ui,sans-serif;margin:0;padding:24px 16px;background:#fff;color:#1b1f23}
main{max-width:1000px;margin:0 auto}h1{font-size:22px}
table{border-collapse:collapse;width:100%}th,td{border:1px solid #d0d7de;padding:6px 8px;vertical-align:top;
text-align:left}th{background:#f6f8fa}.t{font-weight:600}.incierto{background:#fff8c5}
del{background:#ffd7d5;text-decoration:none}ins{background:#ccffd8;text-decoration:none}
.m{color:#57606a;font-size:13px}
@media(prefers-color-scheme:dark){body{background:#0d1117;color:#e6edf3}th{background:#161b22}
th,td{border-color:#30363d}.incierto{background:#3d3200}del{background:#5a1e1e}ins{background:#1a4a2a}
.m{color:#8b949e}}
"""


def _e(valor) -> str:
    return _html.escape(str(valor), quote=True)


def _marcado(a: str, b: str) -> tuple[str, str]:
    pa, pb = a.split(), b.split()
    sm = SequenceMatcher(None, pa[:2000], pb[:2000], autojunk=False)
    sa, sb = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        ta, tb = _e(" ".join(pa[i1:i2])), _e(" ".join(pb[j1:j2]))
        if tag == "equal":
            sa.append(ta)
            sb.append(tb)
        else:
            if ta:
                sa.append(f"<del>{ta}</del>")
            if tb:
                sb.append(f"<ins>{tb}</ins>")
    return " ".join(sa), " ".join(sb)


def _ubic(lado: Lado | None) -> str:
    if not lado or not lado.ubicaciones:
        return ""
    return ", ".join(f"pág. {int(u['pagina']) + 1}" for u in lado.ubicaciones[:6]) + (" (cerca)" if lado.aproximada else "")


def informe_html(comp: Comparacion) -> str:
    """Informe HTML autocontenido (sin scripts); todo texto del documento va escapado."""
    r = comp.resumen()
    filas = []
    for d in comp.diferencias:
        ta = d.a.texto if d.a else ""
        tb = d.b.texto if d.b else ""
        ha, hb = _marcado(ta, tb)
        clase = ' class="incierto"' if d.estado == "incierto" else ""
        filas.append(
            f"<tr{clase}><td class=\"t\">{_e(d.tipo)}<br><span class=\"m\">{_e(d.estado)} · "
            f"{_e(round(d.confianza, 2))}</span></td><td>{ha}<br><span class=\"m\">{_e(_ubic(d.a))}</span></td>"
            f"<td>{hb}<br><span class=\"m\">{_e(_ubic(d.b))}</span></td></tr>")
    por_tipo = ", ".join(f"{_e(k)}: {_e(v)}" for k, v in sorted(r["por_tipo"].items())) or "sin diferencias"
    avisos = "".join(f"<p class=\"m\">{_e(a)}</p>" for a in comp.avisos)
    return ("<!doctype html><html lang=\"es\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">"
            f"<title>Comparación de versiones</title><style>{_CSS}</style></head><body><main>"
            f"<h1>Comparación de versiones</h1><p>Páginas A: {_e(comp.paginas_a)} · B: {_e(comp.paginas_b)}. "
            f"Cambios: {_e(r['cambios'])}, inciertos: {_e(r['inciertos'])} ({por_tipo}). "
            f"Diferencias de lectura descartadas como ruido: {_e(r['ruido_descartado'])}.</p>{avisos}"
            "<table><thead><tr><th>Tipo</th><th>A (base)</th><th>B (nueva)</th></tr></thead><tbody>"
            + "".join(filas) + "</tbody></table></main></body></html>")


# ------------------------------------------------------------------------------------------------ CLI


def documento_de(ocr, origen, tablas: bool = False, password: str | None = None) -> Documento:
    """``Documento`` ya analizado, JSON canónico (``legere ocr --json``) o archivo que se analiza con ``ocr``."""
    if isinstance(origen, Documento):
        return origen
    if str(origen).lower().endswith(".json"):
        return anclaje.cargar_documento_json(origen)
    return ocr.analizar(origen, tablas=tablas, password=password)


def registrar_cli(subcomandos, padres) -> None:
    """Agrega el subcomando ``compare`` / ``comparar`` (``legere compare A B``)."""
    from legereocr._ingles import opcion_claves_json, opcion_cli, subcomando_cli
    p = subcomando_cli(
        subcomandos, "comparar", parents=padres,
        help="compare two versions of a document and say what changed",
        description="Compares A (base) with B (new): added, removed or modified text, figures, tables, moved "
                    "paragraphs and pages. Accepts PDFs, images or the canonical JSON of `legere ocr`.")
    p.add_argument("a", metavar="A", help="base version")
    p.add_argument("b", metavar="B", help="new version")
    p.add_argument("--json", metavar="OUTPUT.json", default=None, help="write the differences as JSON ('-' = stdout)")
    opcion_claves_json(p)
    p.add_argument("--html", metavar="OUTPUT.html", default=None, help="write the HTML report")
    opcion_cli(p, "--tablas", action="store_true",
               help="also compare the tables cell by cell (uses the table models)")
    p.set_defaults(funcion=_cmd_comparar)


def _cmd_comparar(args) -> int:
    import json
    import sys
    from pathlib import Path

    from legereocr import Legere
    ocr = Legere(perfil=args.perfil, modelos_dir=args.modelos)
    try:
        comp = ocr.comparar(args.a, args.b, tablas=args.tablas)
    finally:
        ocr.cerrar()
    if args.html:
        Path(args.html).write_text(comp.html(), encoding="utf-8", newline="\n")
        print(f"legere: informe escrito en {args.html}", file=sys.stderr)
    if args.json:
        from legereocr._ingles import traducir_claves
        contenido = json.dumps(traducir_claves(comp.a_dict(), getattr(args, "json_keys", "es")),
                               ensure_ascii=False, indent=1)
        if args.json == "-":
            print(contenido)
            return 0
        Path(args.json).write_text(contenido + "\n", encoding="utf-8", newline="\n")
        print(f"legere: diferencias escritas en {args.json}", file=sys.stderr)
    r = comp.resumen()
    print(f"{r['cambios']} cambios, {r['inciertos']} inciertos, {r['ruido_descartado']} lecturas distintas "
          f"descartadas como ruido; {comp.tiempo_ms:.0f} ms")
    for d in comp.diferencias:
        marca = "?" if d.estado == "incierto" else "*"
        a = (d.a.texto if d.a else "")[:60]
        b = (d.b.texto if d.b else "")[:60]
        print(f" {marca} {d.tipo:<15} {a!r} -> {b!r}  [{_ubic(d.a) or '-'} | {_ubic(d.b) or '-'}]")
    return 0

"""Unión entre páginas: tablas y párrafos que cruzan el salto de página (a nivel de documento).

Módulo puro (sin modelos, sin dominio). Compara cada par de páginas consecutivas ``(i-1, i)`` y decide si la
ÚLTIMA tabla de la primera continúa en la PRIMERA tabla de la segunda, y si el último párrafo de la primera
continúa en el primero de la segunda. Cuenta evidencia en vez de fiarse de una sola regla: la regla de
PaddleX (``merge_table.can_merge_tables``) fusiona el 100 % de las tablas DISTINTAS con igual número de
columnas; aquí eso exige coincidencias que dos tablas distintas rara vez comparten.

Tablas. Condiciones NECESARIAS (si falla una, no hay unión): mismo número de columnas, ancho parecido (±10 %),
la primera llega al pie de la página y la segunda arranca arriba, NADA intermedio (salvo encabezado, pie,
folio o una marca de continuación), ningún título nuevo sobre la segunda, la primera no cierra con fila de
total, la numeración de la primera columna no se reinicia, las fronteras de columna no se desplazan más de 4 % del
ancho (``reticula_distinta``), ninguna columna de forma regular cambia de tipo (``columnas_incompatibles``: código
frente a texto, número frente a texto) y la segunda no abre con una cabecera propia distinta
(``cabecera_propia_distinta``). Evidencia ponderada (``_PESOS_TABLA``, umbral 2: ninguna señal débil une sola):
``cabecera_repetida`` (3), ``numeracion_continua`` (1.5), ``marca_continuacion`` («continuación», «(cont.)»; 1.5),
``sin_cabecera_propia`` (la segunda abre con datos del mismo tipo que el cuerpo de la primera; 1), ``reticula``
(fronteras alineadas a ±2 %; 1) y ``columnas_compatibles`` (las columnas regulares de las primeras filas tienen la
forma de las de la cola de la primera; 1) y ``texto_sin_cabecera`` (tablas de texto con retícula alineada cuya segunda abre
con filas de cuerpo, no con una etiqueta corta, y conserva el largo y los dígitos de cada columna; 1: une solo junto con
``reticula``). Viene APAGADA (peso 0): sube el recall en tablas reales y adversas, pero une glosarios distintos
seguidos sin cabecera ni título, indistinguibles de una partida; ver RESULTADOS-union-real.md. Tres o más páginas encadenan. Límite: dos tablas distintas con la misma
retícula, los mismos tipos de columna y sin título, total ni numeración que reinicie son indistinguibles de una partida.

Párrafos. Necesario: el último renglón de cuerpo al pie y sin puntuación final, el primero de la página siguiente
arriba, sin sangría, sin viñeta ni aspecto de título. Evidencia ponderada (``_PESOS_PARRAFO``, umbral 2): minúscula
inicial (2), renglón lleno (1: no cabía la primera palabra del siguiente, o mide >= 90 % del renglón típico de la
página, que cubre los renglones de largo fijo) y cierre abierto (coma, guion, artículo o preposición; 1).

Entrada: un ``Documento``; las tablas salen de ``tablas_por_pagina`` (``{Pagina.indice: [TablaDoc]}``, la
fuente de ``salidas.tablas_doc``) o, si falta, de ``Pagina.tablas`` (nivel 3). Basta duck typing: ``caja`` (o
``region``), ``n_filas``, ``n_columnas``, ``celdas`` con ``fila``/``columna``/``texto`` y, opcional,
``fronteras_x``. Las tablas se referencian por su POSICIÓN en la lista de su página.

Salida (informativa; ``anotar_documento`` nunca lanza). Índices de página y de línea 0-based:

* ``Documento.diagnostico["union_paginas"]``::

      {"tablas": [{"id": 0, "paginas": [0, 1], "tablas": [{"pagina": 0, "tabla": 1}, {"pagina": 1, "tabla": 0}],
                   "cabecera_repetida": True, "filas_cabecera": 1, "senales": [["cabecera_repetida", ...]]}],
       "parrafos": [{"de": {"pagina": 0, "linea": 31}, "a": {"pagina": 1, "linea": 0}, "senales": [...]}],
       "rechazos": [{"pagina": 1, "tabla": 0, "motivos": ["titulo_nuevo"]}]}

  ``senales[k]`` son las señales del enlace ``k`` -> ``k+1`` del grupo; ``rechazos`` lista los pares que eran
  candidatos y se descartaron, con el motivo (útil para auditar un falso negativo).
* ``Pagina.diagnostico["union"]``: ``{"tablas": [{"tabla": 1, "grupo": 0, "continua_de": {...}|None,
  "continua_en": {...}|None}], "parrafo": {"continua_de": {...}|None, "continua_en": {...}|None}}``.

Cómo deben consumirlo las salidas (Word, Markdown, maqueta; no se tocan aquí):

* Tabla partida = UNA tabla lógica: ``grupos_tablas(documento)`` da cada grupo con sus miembros en orden y
  ``filas_cabecera`` (cuántas filas iniciales de cada continuación son la cabecera repetida y se omiten al
  emitir). Emitir la tabla del grupo UNA vez en la posición de la primera (Markdown/Word) con las filas de
  las continuaciones debajo; en Word, si se prefiere conservar la maquetación por página, marcar la fila de
  cabecera como repetida y no duplicar el título.
* Párrafo partido: ``parrafos_unidos(documento)`` da pares ``((pagina, linea), (pagina, linea))``; el texto
  del segundo se concatena al primero con ``texto_union`` (des-guionado conservador) y el segundo deja de
  abrir párrafo/sangría.
"""
from __future__ import annotations
from .. import _entorno

import logging
import os
import re
import unicodedata
from difflib import SequenceMatcher
from statistics import median

_log = logging.getLogger("legereocr.union_paginas")


def _mejoras() -> bool:
    """Las mejoras de oct-2026 (cabecera plana general, enteros pegados a texto, reinicio de numeración tras cabecera propia,
    veto de retícula graduado y numeración continua con peso 2). ``LEGERE_UNION_MEJORAS=0`` las apaga."""
    return _entorno.booleano("LEGERE_UNION_MEJORAS", True)


_VETOS_DEFECTO = "digitos"   # nombres separados por coma: digitos, total, retcorrida, cabpropia (ver docs/CONFIGURACION.md)


def _veto(nombre: str) -> bool:
    """¿Está activo el veto ``nombre``? ``LEGERE_UNION_VETOS`` (lista separada por comas; ``ninguno`` los apaga todos) manda
    sobre el valor por defecto, y ``LEGERE_UNION_MEJORAS=0`` los apaga todos."""
    if not _mejoras():
        return False
    valor = os.environ.get("LEGERE_UNION_VETOS")
    if valor is None:
        valor = _VETOS_DEFECTO
    return nombre in {v.strip() for v in valor.split(",")}


_EXTRAS_DEFECTO = "marcas,cabfuera,cabcol,colmap,colnum,sintabla,sinext,numrob,colseq,sinperfil"   # etapas 3 y 4 (benchmark/tablas/RESULTADOS-union{3,4}-oct20.md) y vetos de la verificacion (benchmark/verificacion/union4b-oct21); opt-in: secuencia, vocab, ancho, cabpos, cabuno, cabhueco, colmin3, sinambas
# ``secuencia`` es opt-in: sin efecto medido en ningún banco, y una fecha o «Parte N» que cambia en la cabecera puede ser OTRA tabla
# (otro corte, otra parte); una unión falsa pesa más que una perdida.


def _extra(nombre: str) -> bool:
    """¿Está activa la variante ``nombre`` de la etapa 3? ``LEGERE_UNION_EXTRA`` (lista separada por comas; ``ninguno`` las apaga)."""
    if not _mejoras():
        return False
    valor = os.environ.get("LEGERE_UNION_EXTRA")
    if valor is None:
        valor = _EXTRAS_DEFECTO
    return nombre in {v.strip() for v in valor.split(",")}


__all__ = ["analizar", "anotar_documento", "grupos_tablas", "parrafos_unidos", "texto_union",
           "enlaces_tabla", "filas_equivalentes"]

# --- geometría (fracciones de la página)
_MARGEN_ENCABEZADO = 0.06       # franja superior/inferior: encabezado y pie
_MARGEN_REPETIDO = 0.15         # franja donde una línea repetida entre páginas es encabezado/pie
_TABLA_LLEGA_PIE = 0.72         # la tabla que continúa termina por debajo de esta altura
_TABLA_ARRANCA = 0.28           # y la que continúa empieza por encima de esta
_TOL_RETICULA = 0.02            # fronteras de columna alineadas (fracción del ancho de página)
_TOL_ANCHO = 0.10               # ancho de las dos tablas (relativo)
_ALTURAS_TITULO = 4.0           # un texto corto a menos de estas alturas de línea sobre la tabla es su título
_TOL_MARGEN_DER = 0.05          # holgura (fracción del ancho; se usa /5) al decidir si el renglón quedó lleno
_TOL_MARGEN_IZQ = 0.015         # el primero «arranca» en el margen izquierdo (sin sangría)
_ULTIMA_ALTURA = 0.70           # el último renglón está en el 30 % inferior; el primero, en el 30 % superior
_MIN_FILAS_ESTADISTICA = 6
_TOL_RETICULA_VETO = 0.04       # fronteras de columna que difieren más que esto: son tablas distintas
_TOL_RETICULA_VETO_SUELTA = 0.10   # idem sin rayas: las fronteras salen del contenido y se mueven con él
_PARECIDO_CABECERA_PLANA = 0.95  # cabecera repetida comparada entera (columnas partidas distinto): sin margen para «casi igual»
_PESO_NUMERACION = 2.0          # con las mejoras la numeración que sigue (+1) basta sola: otra tabla no continúa la cuenta
_PUNTAJE_PASA_RETICULA = 3.5    # evidencia con la que se perdona una retícula desplazada (escala o ancho distinto en la 2.ª página)
_UMBRAL = 2.0                   # evidencia mínima (suma de pesos) para unir; ninguna señal débil basta sola
_PESOS_TABLA = {"cabecera_fuera": 3.0, "cabecera_repetida": 3.0, "numeracion_continua": 1.5, "marca_continuacion": 1.5,
                "sin_cabecera_propia": 1.0, "reticula": 1.0, "columnas_compatibles": 1.0,
                "filas_compatibles": 1.0,
                "texto_sin_cabecera": 0.0}   # 0 = apagada; subirla a 1.0 la enciende (benchmark/verificacion/estructura/RESULTADOS-union-real.md)
_PESOS_PARRAFO = {"minuscula_inicial": 2.0, "cierre_abierto": 1.0, "llena": 1.0}
_FILAS_COLA, _FILAS_CABEZA = 8, 5
_FRACCION_CABECERA = 0.6        # una primera fila con menos de esta fracción del texto de las filas de cuerpo es cabecera
_FACTOR_LARGO = 3.0             # el largo mediano de una columna no cambia más de este factor entre el cierre y la apertura
_DIF_DIGITOS = 0.20             # ni su proporción de dígitos más de esto
_RE_VINETA = re.compile(r"^\s*(?:[-–—•*·▪]\s|\(?\d{1,3}[.)]\s|\(?[a-zA-Z][.)]\s)")

_RE_CONTINUACION = re.compile(
    r"continuaci[oó]n|\(\s*cont\.?\s*\)|\bcont\.|\bcont['’]?d\b|\bcontinu(?:ed|a|an|e)\b|\bsigue\b|"
    r"viene\s+de\s+la\s+p[aá]gina|continues?\s+(?:on|from)")
_RE_CONTINUACION_VOCAB = re.compile(r"continua[cç][aã]o|\bviene\s+de\b|\bsuite\b|\bcontinua\s+en\b")
# marcas de continuación («(continuacion 2)» lleva su número SOLO entre paréntesis; «Cont. 1» o «Suite 2» sin paréntesis
# conservan el número: son contrato o habitación distintos): no son parte de la cabecera
_RE_MARCA_CONT = re.compile(
    r"\(\s*(?:continuaci[oó]n|continua[cç][aã]o|continuaci[oó]|continued|cont(?:inued|'d|d)?\.?|suite|viene\s+de[^)]*|"
    r"contin[uú]a)\s*\d*\s*\)|"
    r"\b(?:continuaci[oó]n|continua[cç][aã]o|continued|cont\.|cont'd|suite|contin[uú]a|viene\s+de\s+la\s+p[aá]gina)(?!\w)",
    re.IGNORECASE)
_RE_NUMERO_PAGINA = re.compile(
    r"^\s*(?:[-–—]\s*)?(?:p[aá]g(?:ina)?\.?|page|folio|hoja)?\s*\d{1,4}(?:\s*(?:/|de|of)\s*\d{1,4})?"
    r"(?:\s*[-–—])?\s*$", re.IGNORECASE)
_RE_TOTAL = re.compile(r"^\W*(?:sub\s*-?\s*)?total(?:es)?\b|^\W*gran\s+total\b|^\W*suma(?:s|toria)?\b")
_RE_NUMERO = re.compile(r"^[\s$€£]*[-+(]?\s*\d[\d.,\s]*\s*[%)]?\s*$")
_FIN_FRASE = (".", "?", "!", ":", ";", "…", "”", "»")
_CIERRES = "\"'”’»)]"
_PALABRAS_ABIERTAS = frozenset(
    "de del la el los las un una unos unas y e o u en a al con por para que sin sobre entre se su sus lo "
    "the of and or to in for with by on at an as from".split())


# ------------------------------------------------------------------ utilidades de texto
def _norm(texto: str) -> str:
    base = unicodedata.normalize("NFKD", str(texto or "").casefold())
    sin = "".join(c for c in base if not unicodedata.combining(c))
    return " ".join(sin.split())


def _parecido(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    if not a and not b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def _entero(texto: str) -> int | None:
    m = re.match(r"^\W*(\d{1,6})\W*$", str(texto or "").strip())
    return int(m.group(1)) if m else None


def _entero_inicial(texto: str) -> int | None:
    """Entero con el que EMPIEZA la celda aunque el OCR le pegara texto detrás («23 kit»); ``None`` si no empieza con uno."""
    m = re.match(r"^\W*(\d{1,6})(?![\d.,]\d)(?!\d)", str(texto or "").strip())
    return int(m.group(1)) if m else None


def _es_numero(texto: str) -> bool:
    t = str(texto or "").strip()
    return bool(t) and bool(_RE_NUMERO.match(t))


def _es_marca(texto: str) -> bool:
    t = _norm(texto)
    return bool(_RE_CONTINUACION.search(t) or (_extra("vocab") and _RE_CONTINUACION_VOCAB.search(t)))


# ------------------------------------------------------------------ tablas: vista normalizada
class _Tab:
    """Vista de una tabla: caja y fronteras como fracción de la página, y la rejilla de textos."""

    def __init__(self, tabla, pagina, posicion: int):
        self.pos = posicion
        self.ancho = float(pagina.ancho or 1)
        self.alto = float(pagina.alto or 1)
        caja = getattr(tabla, "caja", None) or getattr(tabla, "region", None) or (0, 0, 0, 0)
        self.caja = tuple(float(v) for v in caja)
        self.n_c = int(tabla.n_columnas)
        self.n_f = int(tabla.n_filas)
        # sin rayas que la sostengan (solo la red de estructura): sus columnas salen del contenido y bailan entre páginas
        self.suelta = ((getattr(tabla, "verificacion", None) or {}).get("consenso") == "solo_slanet")
        self.filas = self._rejilla(tabla)
        self.xs = self._fronteras(tabla)

    @property
    def x0(self) -> float:
        return self.caja[0] / self.ancho

    @property
    def x1(self) -> float:
        return self.caja[2] / self.ancho

    @property
    def y0(self) -> float:
        return self.caja[1] / self.alto

    @property
    def y1(self) -> float:
        return self.caja[3] / self.alto

    def _rejilla(self, tabla) -> list[list[str]]:
        n_f, n_c = max(self.n_f, 0), max(self.n_c, 0)
        grid = [["" for _ in range(n_c)] for _ in range(n_f)]
        for c in getattr(tabla, "celdas", None) or []:
            f, col = int(c.fila), int(c.columna)
            texto = " ".join(str(getattr(c, "texto", "") or "").split())
            for df in range(max(1, int(getattr(c, "rowspan", 1) or 1))):
                for dc in range(max(1, int(getattr(c, "colspan", 1) or 1))):
                    ff, cc = f + df, col + dc
                    if 0 <= ff < n_f and 0 <= cc < n_c and (not (df or dc) or not grid[ff][cc]):
                        grid[ff][cc] = texto
        return grid

    def _fronteras(self, tabla) -> list[float]:
        fx = list(getattr(tabla, "fronteras_x", None) or [])
        if len(fx) == self.n_c + 1:
            return [v / self.ancho for v in fx]
        x0s: dict[int, list[float]] = {}
        x1_max = 0.0
        for c in getattr(tabla, "celdas", None) or []:
            caja = getattr(c, "caja", None)
            if not caja or caja[2] <= caja[0] or int(getattr(c, "colspan", 1) or 1) != 1:
                continue
            x0s.setdefault(int(c.columna), []).append(float(caja[0]))
            if int(c.columna) == self.n_c - 1:
                x1_max = max(x1_max, float(caja[2]))
        if set(x0s) == set(range(self.n_c)) and x1_max > 0:
            return [median(x0s[j]) / self.ancho for j in range(self.n_c)] + [x1_max / self.ancho]
        return [self.x0, self.x1]

    def vacia(self) -> bool:
        return not self.filas or not self.n_c


def _filas_cabecera_repetidas(cabeza: _Tab, actual: _Tab, maximo: int = 3) -> int:
    """Cuántas filas iniciales de ``actual`` repiten la cabecera de ``cabeza`` (0 = ninguna)."""
    mejor = 0
    for k in range(1, min(maximo, len(cabeza.filas) - 1, len(actual.filas)) + 1):
        if all(_fila_igual(cabeza.filas[i], actual.filas[i]) for i in range(k)):
            mejor = k
    # una cabecera es texto: una fila de datos idéntica (números) no la repite
    if mejor and not any(t and not _es_numero(t) for f in actual.filas[:mejor] for t in f):
        return 0
    return mejor


# «N de M» / «N/M» pelado es página, SALVO tras una palabra de agrupación («Lote 1 de 4», «Tabla 2 de 6»): ahí son lotes o
# tablas distintos y el veto de dígitos debe verlos (segunda verificación, oct-2026)
_SIN_AGRUPACION = "".join(
    f"(?<!{w}\\s)" for w in "lote grupo tabla cuadro item seccion capitulo anexo etapa fase bloque group table lot section part parte tomo".split())
_RE_PAGINA_SIN_FECHA = re.compile(
    r"\b(?:p[aá]g(?:ina)?\.?|page|hoja|folio)\s*(?:n[oº°]\.?\s*)?\d+(?:\s*(?:/|de|of)\s*\d+)?|"
    + _SIN_AGRUPACION + r"\b\d+\s*(?:de|of)\s*\d+\b")


def _sin_marcas(texto: str, barra: bool = False) -> str:
    """Cabecera sin marcas de continuación ni de página (y sin el número que las acompaña). barra: «3/6» también es
    página (para el veto de dígitos, que ya trataba así las fechas); al comparar cabeceras se deja, porque puede ser una fecha."""
    t = _norm(texto)
    t = _RE_MARCA_CONT.sub(" ", t)
    t = (_RE_PAGINA_EN_CABECERA if barra else _RE_PAGINA_SIN_FECHA).sub(" ", t)
    return " ".join(t.split())


def _fila_igual(a: list[str], b: list[str]) -> bool:
    if len(a) != len(b):
        return False
    if _extra("marcas"):
        a, b = [_sin_marcas(x) for x in a], [_sin_marcas(x) for x in b]
    llenas = [(x, y) for x, y in zip(a, b) if _norm(x) or _norm(y)]
    if not llenas:
        return False
    return all(_parecido(x, y) >= 0.80 or _contenida(x, y) for x, y in llenas)


def _contenida(a: str, b: str) -> bool:
    """Una celda es la otra con texto de más delante o detrás (la red de estructura mete en la cabecera el renglón
    de texto que la antecede): la menor, de ≥ 4 letras, aparece entera como palabras de la mayor."""
    a, b = _norm(a), _norm(b)
    corta, larga = (a, b) if len(a) <= len(b) else (b, a)
    return len(corta) >= 4 and f" {corta} " in f" {larga} "


def filas_equivalentes(a: list[str], b: list[str]) -> bool:
    """¿Son la misma fila de cabecera? Tolera OCR ruidoso, tildes, mayúsculas y columnas de más o de menos."""
    ta, tb = " ".join(x for x in a if x.strip()), " ".join(x for x in b if x.strip())
    return bool(_norm(ta)) and _parecido(ta, tb) >= 0.85


def _perfil_numerico(filas: list[list[str]], n_c: int) -> list[bool]:
    """Columnas numéricas del cuerpo (últimas filas): ≥ 60 % de sus celdas llenas son números."""
    cola = filas[-5:] if len(filas) > 2 else filas[1:]
    perfil = []
    for j in range(n_c):
        celdas = [f[j] for f in cola if j < len(f) and f[j].strip()]
        perfil.append(bool(celdas) and sum(_es_numero(c) for c in celdas) / len(celdas) >= 0.6)
    return perfil


def _abre_con_datos(prev: _Tab, actual: _Tab) -> bool:
    perfil = _perfil_numerico(prev.filas, prev.n_c)
    if not any(perfil) or not actual.filas:
        return False
    primera = actual.filas[0]
    numericas = [j for j, es in enumerate(perfil) if es]
    llenas = [j for j in numericas if primera[j].strip()]
    return bool(llenas) and all(_es_numero(primera[j]) for j in llenas)


def _forma(texto: str) -> str:
    """Forma de una celda: 'N' si es un número (cualquier formato); si no, mayúsculas/minúsculas/dígitos en tandas."""
    t = " ".join(str(texto or "").split())
    if _es_numero(t):
        return "N"
    out: list[str] = []
    for ch in t:
        c = "9" if ch.isdigit() else ("A" if ch.isupper() else ("a" if ch.isalpha() else ""))
        if c and (not out or out[-1] != c):
            out.append(c)
        elif not c and ch not in " ":
            out.append(ch)
    return "".join(out)


def _columnas_compatibles(tp: _Tab, tc: _Tab, desde: int) -> tuple[list[float], int]:
    """Por cada columna REGULAR de la cola de ``tp`` (≤ 2 formas distintas en ≥ 4 celdas), la fracción de las primeras
    filas de ``tc`` (tras la cabecera repetida) con una forma ya vista en la cola. Las columnas de texto libre no cuentan."""
    cola = tp.filas[1:][-_FILAS_COLA:] if len(tp.filas) > 2 else tp.filas
    cabeza = tc.filas[desde:desde + _FILAS_CABEZA]
    fracs: list[float] = []
    for j in range(min(tp.n_c, tc.n_c)):
        a = [c[j] for c in cola if j < len(c) and c[j].strip()]
        b = [c[j] for c in cabeza if j < len(c) and c[j].strip()]
        formas = {_forma(x) for x in a}
        if len(a) < 4 or len(formas) > 2 or not b:
            continue
        fracs.append(sum(_forma(x) in formas for x in b) / len(b))
    return fracs, len(cola)


def _firma_fila(fila: list[str]) -> str:
    """Forma de una fila sin depender de cómo se partió en columnas: «W» por tanda de palabras, «N» por número."""
    out: list[str] = []
    for t in " ".join(c for c in fila if c.strip()).split():
        f = "N" if _es_numero(t) else "W"
        if f == "W" and out and out[-1] == "W":
            continue
        out.append(f)
    return "".join(out)


def _filas_planas(tp: _Tab, tc: _Tab, desde: int) -> tuple[bool, bool]:
    """``(filas_compatibles, abre_con_datos)`` entre dos tablas con distinto número de columnas: compara solo la forma de
    cada fila entera (palabras y números), no sus columnas. Exige una cola regular con números."""
    cola = tp.filas[1:][-_FILAS_COLA:] if len(tp.filas) > 2 else tp.filas
    firmas = [_firma_fila(f) for f in cola if any(c.strip() for c in f)]
    formas = set(firmas)
    if len(firmas) < 4 or len(formas) > 2 or not any("N" in f for f in formas):
        return False, False
    cabeza = [_firma_fila(f) for f in tc.filas[desde:desde + _FILAS_CABEZA] if any(c.strip() for c in f)]
    if not cabeza:
        return False, False
    return sum(f in formas for f in cabeza) / len(cabeza) >= 0.8, cabeza[0] in formas and "N" in cabeza[0]


def _cabecera_plana_repetida(cabeza: _Tab, actual: _Tab) -> int:
    """1 si la primera fila de ``actual`` repite la de ``cabeza`` aunque las columnas se hayan partido distinto (solo para
    tablas sin rayas, cuyo número de columnas cambia entre páginas); 0 si no. Es texto y comparada entera, no por columna."""
    if not cabeza.filas or not actual.filas:
        return 0
    a, b = cabeza.filas[0], actual.filas[0]
    if not any(t and not _es_numero(t) for t in b):
        return 0
    ta, tb = " ".join(x for x in a if x.strip()), " ".join(x for x in b if x.strip())
    if _extra("marcas"):
        ta, tb = _sin_marcas(ta), _sin_marcas(tb)
    return int(bool(_norm(ta)) and _parecido(ta, tb) >= _PARECIDO_CABECERA_PLANA)


def _colapsa(texto: str) -> str:
    """Texto normalizado sin palabras repetidas seguidas (una columna fantasma duplica la última etiqueta)."""
    out: list[str] = []
    for w in _norm(texto).split():
        if not out or out[-1] != w:
            out.append(w)
    return " ".join(out)


def _cabecera_plana_general(cabeza: _Tab, actual: _Tab) -> int:
    """Como ``_cabecera_plana_repetida`` pero para cualquier par de tablas: la primera fila entera de ``actual`` repite la de
    ``cabeza`` aunque el OCR pegara dos etiquetas en una celda o inventara una columna."""
    if not cabeza.filas or not actual.filas:
        return 0
    a, b = cabeza.filas[0], actual.filas[0]
    if not any(t and not _es_numero(t) for t in b):
        return 0
    ta, tb = " ".join(x for x in a if x.strip()), " ".join(x for x in b if x.strip())
    if _extra("marcas"):
        ta, tb = _sin_marcas(ta), _sin_marcas(tb)
    ta, tb = _colapsa(ta), _colapsa(tb)
    return int(bool(ta) and len(ta) >= 6 and SequenceMatcher(None, ta, tb).ratio() >= _PARECIDO_CABECERA_PLANA)


def _abre_con_cabecera_propia(cabeza: _Tab, tc: _Tab) -> bool:
    """¿La primera fila de ``tc`` es una cabecera distinta de la de ``cabeza``? Sí si desentona en la forma con lo que
    sigue en ≥ 60 % de las columnas regulares (≥ 2) y no se parece a la cabecera de la tabla previa."""
    if len(tc.filas) < 4:
        return False
    primera, resto = tc.filas[0], tc.filas[1:7]
    regulares = desentonan = 0
    for j in range(tc.n_c):
        cuerpo = [f[j] for f in resto if j < len(f) and f[j].strip()]
        if len(cuerpo) < 3 or len({_forma(x) for x in cuerpo}) > 2 or not primera[j].strip():
            continue
        regulares += 1
        desentonan += _forma(primera[j]) not in {_forma(x) for x in cuerpo}
    if regulares < 2 or desentonan / regulares < 0.6:
        return False
    return not (cabeza.filas and _fila_igual_aprox(cabeza.filas[0], primera))


def _fila_igual_aprox(a: list[str], b: list[str]) -> bool:
    ta, tb = " ".join(x for x in a if x.strip()), " ".join(x for x in b if x.strip())
    return bool(_norm(ta)) and _parecido(ta, tb) >= 0.60


def _largo_fila(fila: list[str]) -> int:
    return sum(len(c) for c in fila)


def _fraccion_digitos(textos: list[str]) -> float:
    total = sum(len(t) for t in textos)
    return sum(ch.isdigit() for t in textos for ch in t) / total if total else 0.0


def _texto_sin_cabecera(tp: _Tab, tc: _Tab) -> bool:
    """Tablas de TEXTO (sin columna numérica regular) donde la segunda abre con filas de cuerpo y no con una cabecera propia.

    La primera fila de ``tc`` pesa (en caracteres) al menos 60 % de la mediana de las filas de cuerpo (las de la cola de
    ``tp``, o las siguientes de ``tc`` si las hay): una cabecera es una etiqueta corta. Y cada columna conserva el largo
    mediano (factor <= 3) y la proporción de dígitos (diferencia <= 0.2) de la cola de ``tp``, de modo que un glosario
    seguido de un directorio de teléfonos no pasa. Límite: un glosario con cabecera seguido de otro glosario SIN cabecera
    ni título es indistinguible de una partida."""
    if tp.n_c != tc.n_c or tp.n_c < 2:
        return False
    cola = [f for f in (tp.filas[1:] if len(tp.filas) > 2 else tp.filas) if any(c.strip() for c in f)][-_FILAS_COLA:]
    cabeza = [f for f in tc.filas[:_FILAS_CABEZA] if any(c.strip() for c in f)]
    if len(cola) < 2 or not cabeza or any(_perfil_numerico(tp.filas, tp.n_c)):
        return False
    referencia = [_largo_fila(f) for f in (cabeza[1:] if len(cabeza) >= 3 else cola)]
    if _largo_fila(cabeza[0]) < _FRACCION_CABECERA * median(referencia):
        return False
    for j in range(tp.n_c):
        a = [f[j] for f in cola if j < len(f) and f[j].strip()]
        b = [f[j] for f in cabeza if j < len(f) and f[j].strip()]
        if len(a) < 2 or len(b) < 2:
            return False
        ma, mb = median(len(x) for x in a), median(len(x) for x in b)
        if not (ma / _FACTOR_LARGO <= mb <= ma * _FACTOR_LARGO) or abs(_fraccion_digitos(a) - _fraccion_digitos(b)) > _DIF_DIGITOS:
            return False
    return True


_RE_PAGINA_EN_CABECERA = re.compile(
    r"\b(?:p[aá]g(?:ina)?\.?|page|hoja|folio)\s*(?:n[oº°]\.?\s*)?\d+(?:\s*(?:/|de|of)\s*\d+)?|"
    + _SIN_AGRUPACION + r"\d+\s*(?:/|de|of)\s*\d+")


def _texto_cabecera(fila: list[str]) -> str:
    """Texto plano de una fila de cabecera sin marcas de página ni de continuación (no cuentan como diferencia)."""
    t = _norm(" ".join(x for x in fila if x.strip()))
    if _extra("marcas"):
        return _sin_marcas(t, barra=True)
    t = _RE_PAGINA_EN_CABECERA.sub(" ", t)
    t = _RE_CONTINUACION.sub(" ", t)
    return " ".join(t.split())


_MESES = ("enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre|"
          "january|february|march|april|june|july|august|september|october|november|december")
_RE_DIA_MES = re.compile(r"\b\d{1,2}\s+(?:de\s+)?(?:" + _MESES + r")\b")
_RE_PARTE = re.compile(r"\b(?:parte|tomo|volumen|vol\.?|segmento|part|volume)\s+(\d+)\b")


def _sigue_secuencia(a: str, b: str) -> bool:
    """Las dos cabeceras numeran PARTES de un mismo todo («Parte 1» -> «Parte 2»): el número sube en 1 tras una palabra de parte
    y el resto es igual. Año y lote suben también en 1 pero son tablas distintas: no entran aquí."""
    ma, mb = _RE_PARTE.search(a), _RE_PARTE.search(b)
    if not ma or not mb or int(mb.group(1)) != int(ma.group(1)) + 1:
        return False
    return _RE_PARTE.sub("parte", a) == _RE_PARTE.sub("parte", b)


def _cabecera_otro_numero(cabeza: _Tab, tc: _Tab) -> bool:
    """La primera fila de ``tc`` repite la de ``cabeza`` salvo en los dígitos (año, lote, grupo): son tablas distintas.
    Se compara con los dígitos reemplazados por «#»; solo filas de cabecera (poco numéricas, con texto)."""
    if not cabeza.filas or not tc.filas:
        return False
    a, b = _texto_cabecera(cabeza.filas[0]), _texto_cabecera(tc.filas[0])
    if len(a) < 6 or len(b) < 6:
        return False
    for t in (a, b):
        if sum(c.isdigit() for c in t) / len(t) > 0.25 or sum(c.isalpha() for c in t) < 4:
            return False
    if _extra("secuencia"):
        a, b = _RE_DIA_MES.sub("fecha", a), _RE_DIA_MES.sub("fecha", b)
    da, db = re.findall(r"\d+", a), re.findall(r"\d+", b)
    if _extra("secuencia") and da and len(da) == len(db) and _sigue_secuencia(a, b):
        return False
    if not da or not db or da == db:
        return False
    if _veto("digitos_limpios"):
        # ruido del OCR: «2O25» parte el año en [2, 25], un dígito perdido o sobrante cambia el largo. Solo vale como «otro
        # número» un cambio entre números limpios: todos los tokens con dígitos sin letras y grupos del mismo largo.
        if len(da) != len(db) or any(len(x) != len(y) for x, y in zip(da, db) if x != y):
            return False
        if any(re.search(r"[a-z]", tok) for t in (a, b) for tok in t.split() if any(ch.isdigit() for ch in tok)):
            return False
    na, nb = _colapsa(re.sub(r"\d+", "#", a)), _colapsa(re.sub(r"\d+", "#", b))
    return SequenceMatcher(None, na, nb).ratio() >= _PARECIDO_CABECERA_PLANA


_RE_TOTAL_GENERAL = re.compile(r"\b(?:sub\s*-?\s*)?total(?:es)?\b|\bsuma(?:s|toria)?\b")


def _cierra_con_total_general(tab: _Tab) -> bool:
    """La última fila con texto es de cierre: una etiqueta de total/suma en CUALQUIER celda («valor total», «total general»,
    celda anterior vacía) y al menos un número en la fila."""
    for fila in reversed(tab.filas):
        if not any(t.strip() for t in fila):
            continue
        return (any(_RE_TOTAL_GENERAL.search(_norm(t)) and not _es_numero(t) and len(_norm(t)) <= 40 for t in fila)
                and any(_es_numero(t) for t in fila))
    return False


_RATIO_CORTA = 0.6


def _abre_con_cabecera_corta(cabeza: _Tab, tc: _Tab) -> bool:
    """La primera fila de ``tc`` tiene aspecto de cabecera por el LARGO: en todas las columnas de texto del cuerpo (≥ 2) su
    celda es mucho más corta que la mediana de la columna, y no se parece a la cabecera de la tabla previa."""
    if len(tc.filas) < 4:
        return False
    primera, resto = tc.filas[0], tc.filas[1:7]
    cols = cortas = 0
    for j in range(tc.n_c):
        cuerpo = [f[j] for f in resto if j < len(f) and f[j].strip()]
        if len(cuerpo) < 3 or sum(_es_numero(x) for x in cuerpo) / len(cuerpo) >= 0.5:
            continue
        med = median(len(x) for x in cuerpo)
        if med < 8:
            continue
        cols += 1
        cortas += bool(primera[j].strip()) and len(primera[j]) < _RATIO_CORTA * med
    if cols < 2 or cortas < cols:
        return False
    return not (cabeza.filas and _fila_igual_aprox(cabeza.filas[0], primera))


def _ultimo_numero(filas: list[list[str]]) -> int | None:
    """Último número de la primera columna si ésta es una numeración (pasos de +1 en ≥ 70 %), si no ``None``."""
    ent = _entero_inicial if _mejoras() else _entero
    valores = [ent(f[0]) for f in filas if f and f[0].strip()]
    if len(valores) < 2 or any(v is None for v in valores):
        return None
    pasos = [b - a for a, b in zip(valores, valores[1:])]
    return valores[-1] if sum(1 for d in pasos if d == 1) / len(pasos) >= 0.7 else None


def _cierra_con_total(tab: _Tab) -> bool:
    for fila in reversed(tab.filas):
        for t in fila:
            if t.strip():
                return bool(_RE_TOTAL.match(_norm(t)))
    return False


# ------------------------------------------------------------------ líneas de la página
def _centro(caja) -> tuple[float, float]:
    return (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2


def _dentro(caja, region) -> bool:
    cx, cy = _centro(caja)
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def _clave_repetida(linea, pagina) -> tuple[str, int]:
    texto = re.sub(r"\d+", "#", _norm(linea.texto))
    return texto, round(_centro(linea.caja)[1] / max(pagina.alto, 1) * 50)


def _repetidas(paginas) -> set[tuple[int, int]]:
    """``(índice_de_página, posición_de_línea)`` de los encabezados y pies repetidos entre páginas."""
    cuenta: dict[tuple[str, int], set[int]] = {}
    por_linea: dict[tuple[int, int], tuple[str, int]] = {}
    for p in paginas:
        for k, ln in enumerate(p.lineas):
            fy = _centro(ln.caja)[1] / max(p.alto, 1)
            if not (fy < _MARGEN_REPETIDO or fy > 1 - _MARGEN_REPETIDO) or not _norm(ln.texto):
                continue
            clave = _clave_repetida(ln, p)
            por_linea[(p.indice, k)] = clave
            cuenta.setdefault(clave, set()).add(p.indice)
    return {pos for pos, clave in por_linea.items() if len(cuenta[clave]) >= 2}


class _Pag:
    """Páginas con sus líneas clasificadas: cuerpo, encabezado/pie y pertenencia a tablas."""

    def __init__(self, pagina, tablas: list[_Tab], repetidas: set[tuple[int, int]]):
        self.p = pagina
        self.repetidas = repetidas
        self.tablas = sorted(tablas, key=lambda t: (t.caja[1], t.caja[0]))
        self.cuerpo: list[int] = []
        self.en_tabla: set[int] = set()
        for k, ln in enumerate(pagina.lineas):
            if not (ln.texto or "").strip():
                continue
            fy = _centro(ln.caja)[1] / max(pagina.alto, 1)
            margen = (fy < _MARGEN_ENCABEZADO or fy > 1 - _MARGEN_ENCABEZADO
                      or (pagina.indice, k) in repetidas or _RE_NUMERO_PAGINA.match(ln.texto))
            if margen:
                continue
            if any(_dentro(ln.caja, t.caja) for t in self.tablas):
                self.en_tabla.add(k)
            self.cuerpo.append(k)

    def linea(self, k: int):
        return self.p.lineas[k]

    def fuera_de_tablas(self) -> list[int]:
        return [k for k in self.cuerpo if k not in self.en_tabla]


# ------------------------------------------------------------------ decisión sobre un par de tablas
def _titulo_sobre(pag: _Pag, tab: _Tab) -> str:
    """Texto del renglón de cuerpo justo encima de ``tab`` ('' si no hay)."""
    arriba = [k for k in pag.fuera_de_tablas() if _centro(pag.linea(k).caja)[1] <= tab.caja[1]]
    return pag.linea(max(arriba, key=lambda k: pag.linea(k).caja[3])).texto if arriba else ""


def _palabras(texto: str) -> list[str]:
    return re.findall(r"[^\W_]+", _sin_marcas(texto))


def _lineas_de_cabecera_fuera(pc: _Pag, tc: _Tab, cabeza: _Tab) -> set:
    """Renglones justo encima de tc que son la cabecera de cabeza repetida pero quedaron FUERA de la caja de la tabla
    (la detección arranca la caja en la primera fila de datos). Cada renglón usa solo palabras de la cabecera y entre todos
    cubren casi toda. Vacío si no se cumple."""
    if not cabeza.filas:
        return set()
    vocab = set(_palabras(" ".join(x for x in cabeza.filas[0] if x.strip())))
    if len(vocab) < 3:
        return set()
    cand, cubiertas = set(), set()
    for k in pc.fuera_de_tablas():
        ln = pc.linea(k)
        if _centro(ln.caja)[1] > tc.caja[1]:
            continue
        alto = max(ln.caja[3] - ln.caja[1], 1.0)
        if tc.caja[1] - ln.caja[3] > _ALTURAS_TITULO * alto:
            continue
        pal = _palabras(ln.texto)
        if pal and all(w in vocab for w in pal):
            if _extra("cabcol") and not _alineada_con_columnas(pc, ln, tc, cabeza):
                continue
            cand.add(k)
            cubiertas.update(pal)
    if len(cubiertas & vocab) / len(vocab) < 0.8:
        return set()
    if _extra("cabuno") and len(cand) == 1:
        # un solo renglón: una cabecera partida abarca casi todo el ancho de la tabla; un título corto, no
        ln = pc.linea(next(iter(cand)))
        if (ln.caja[2] - ln.caja[0]) / pc.p.ancho < _CAB_ANCHO_MIN * max(tc.x1 - tc.x0, 1e-6):
            return set()
    if _extra("cabhueco") and cand:
        # la cabecera real queda pegada a la primera fila de datos; un título deja un hueco mayor
        ln = pc.linea(max(cand, key=lambda k: pc.linea(k).caja[3]))
        if tc.caja[1] - ln.caja[3] > _CAB_HUECO_MAX * max(ln.caja[3] - ln.caja[1], 1.0):
            return set()
    return cand


_CAB_ANCHO_MIN = 0.6
_CAB_HUECO_MAX = 0.8
_TOL_CAB_COL = 0.02


def _alineada_con_columnas(pc: _Pag, ln, tc: _Tab, cabeza: _Tab) -> bool:
    """¿El renglón está sobre las columnas de las celdas de la cabecera cuyas palabras trae? Una cabecera partida deja cada
    celda sobre su columna; un título junta palabras de celdas lejanas en un renglón compacto. Sin fronteras útiles
    (solo ``[x0, x1]``) no hay evidencia: se conserva el criterio anterior."""
    xs = tc.xs if (len(tc.xs) == tc.n_c + 1 and tc.n_c == cabeza.n_c) else cabeza.xs
    if len(xs) != cabeza.n_c + 1 or cabeza.n_c < 2 or not cabeza.filas:
        return True
    ancho = float(pc.p.ancho or 1)
    l0, l1 = ln.caja[0] / ancho, ln.caja[2] / ancho
    en_linea = set(_palabras(ln.texto))
    tol = _TOL_CAB_COL
    posiciones: dict[str, float] = {}
    if _extra("cabpos"):
        total = max(len(ln.texto), 1)
        for m in re.finditer(r"[^\W_]+", ln.texto):
            for w in _palabras(m.group()):
                posiciones.setdefault(w, l0 + (l1 - l0) * (m.start() + m.end()) / 2 / total)
    for j, celda in enumerate(cabeza.filas[0][:cabeza.n_c]):
        pal = _palabras(celda)
        if not pal or not all(w in en_linea for w in pal):
            continue
        a, b = xs[j] - tol, xs[j + 1] + tol
        if _extra("cabpos"):
            c = posiciones.get(pal[0], posiciones.get(pal[-1]))
            if c is None or not (a <= c <= b):
                return False
        elif l1 < a or l0 > b:
            return False
    return True


# etapa 4 (benchmark/tablas/RESULTADOS-union4-oct20.md): columnas partidas o juntas distinto, y continuación sin tabla detectada
_TOL_COLMAP = 0.03          # fronteras izquierdas que coinciden (fracción del ancho de página)
_FALLAS_COLMAP = 1          # fronteras de la tabla con menos columnas que pueden no tener par
_COBERTURA_CAB = 0.9


def _fronteras_mapean(tp: _Tab, tc: _Tab) -> bool:
    """Las fronteras izquierdas de las columnas de la tabla con menos columnas están (salvo ``_FALLAS_COLMAP``) entre las de la
    otra: una de las dos partió o juntó columnas, o perdió las de un lado. La frontera derecha no cuenta (sale de la última celda)."""
    if len(tp.xs) != tp.n_c + 1 or len(tc.xs) != tc.n_c + 1 or min(tp.n_c, tc.n_c) < 2:
        return False
    pocas, muchas = (tp, tc) if tp.n_c <= tc.n_c else (tc, tp)
    fallas = sum(1 for x in pocas.xs[:-1] if not any(abs(x - y) <= _TOL_COLMAP for y in muchas.xs[:-1]))
    return fallas <= (_FALLAS_COLMAP if pocas.n_c >= 3 else 0)    # con 2 columnas no hay de dónde perdonar una


def _palabras_cabecera(fila: list[str]) -> set[str]:
    return {w for w in _palabras(" ".join(x for x in fila if x.strip())) if not w.isdigit()}


def _numeros_cabecera(fila: list[str]) -> set[str]:
    return set(re.findall(r"\d+", _sin_marcas(" ".join(x for x in fila if x.strip()))))


def _cabecera_cubierta(cabeza: _Tab, actual: _Tab) -> int:
    """1 si las palabras de la cabecera de la tabla con menos palabras están (>= 90 %) en la de la otra (columnas partidas o
    juntas distinto no cambian las palabras); mínimo 2 palabras (3 con ``colmin3``)."""
    if not cabeza.filas or not actual.filas:
        return 0
    a, b = _palabras_cabecera(cabeza.filas[0]), _palabras_cabecera(actual.filas[0])
    chico, grande = (a, b) if len(a) <= len(b) else (b, a)
    if len(chico) < (3 if _extra("colmin3") else 2):
        return 0
    if _extra("colnum"):
        # los números de la cabecera («Tabla 2 de 6», «lote 9», «2027») deben ser los mismos: una columna fantasma o perdida
        # no puede esconder que son otra tabla; y si solo una trae números, no hay con qué compararlos
        na, nb = _numeros_cabecera(cabeza.filas[0]), _numeros_cabecera(actual.filas[0])
        if na != nb:
            return 0
    return int(len(chico & grande) / len(chico) >= _COBERTURA_CAB)


def _numero_robusto(tc: _Tab, k_cab: int) -> int | None:
    """Número con el que ARRANCA la tabla cuando la primera fila de datos salió ilegible («e», «←»): se lee de las 3 filas
    siguientes al inicio de los datos y se resta su posición (la numeración sube de uno en uno)."""
    for d in range(3):
        k = (k_cab or 1) + d
        if k < len(tc.filas) and tc.filas[k] and tc.filas[k][0].strip() and not _es_marca(tc.filas[k][0]):
            e = _entero_inicial(tc.filas[k][0])
            if e is not None:
                return e - d
    return None


def _evaluar_par(pp: _Pag, tp: _Tab, pc: _Pag, tc: _Tab, cabeza: _Tab) -> dict:
    """Decide si ``tc`` (primera de la página siguiente) continúa a ``tp`` (última de la previa)."""
    motivos: list[str] = []
    senales: list[str] = []
    if tp.vacia() or tc.vacia():
        return {"une": False, "motivos": ["tabla_vacia"], "senales": [], "filas_cabecera": 0}
    columnas_distintas = tp.n_c != tc.n_c
    mapa = (columnas_distintas and not (tp.suelta and tc.suelta) and _extra("colmap") and _fronteras_mapean(tp, tc))
    if columnas_distintas and not (tp.suelta and tc.suelta):
        motivos.append("distinto_numero_de_columnas")
    ancho_p, ancho_c = tp.x1 - tp.x0, tc.x1 - tc.x0
    if min(ancho_p, ancho_c) <= 0 or abs(ancho_p - ancho_c) / min(ancho_p, ancho_c) > _TOL_ANCHO:
        motivos.append("distinto_ancho")
    if tp.y1 < _TABLA_LLEGA_PIE:
        motivos.append("la_primera_no_llega_al_pie")
    if tc.y0 > _TABLA_ARRANCA:
        motivos.append("la_segunda_no_arranca_arriba")

    # nada intermedio: lo que sigue a la primera y lo que precede a la segunda, salvo marcas de continuación
    marca = False
    for k in pp.fuera_de_tablas():
        ln = pp.linea(k)
        if _centro(ln.caja)[1] > tp.caja[3]:
            if _es_marca(ln.texto):
                marca = True
            else:
                motivos.append("texto_posterior_a_la_primera")
                break
    titulo_prev = _norm(_titulo_sobre(pp, tp))
    lineas_cab = _lineas_de_cabecera_fuera(pc, tc, cabeza) if _extra("cabfuera") else set()
    if lineas_cab:
        senales.append("cabecera_fuera")
    for k in pc.fuera_de_tablas():
        ln = pc.linea(k)
        if k in lineas_cab:
            continue
        if _centro(ln.caja)[1] <= tc.caja[1]:
            texto = ln.texto
            if _es_marca(texto) or (titulo_prev and _parecido(texto, titulo_prev) >= 0.85):
                marca = marca or _es_marca(texto)
                if not _es_marca(texto):
                    senales.append("titulo_repetido")
                continue
            alto = max(ln.caja[3] - ln.caja[1], 1.0)
            cerca = tc.caja[1] - ln.caja[3] <= _ALTURAS_TITULO * alto
            motivos.append("titulo_nuevo" if cerca and len(texto) <= 140 else "texto_intermedio")
            break
    if marca:
        senales.append("marca_continuacion")
    if _cierra_con_total(tp) or (_veto("total") and _cierra_con_total_general(tp)):
        motivos.append("la_primera_cierra_con_total")

    k_cab = _filas_cabecera_repetidas(cabeza, tc) if tp.n_c == tc.n_c else 0
    if not k_cab and columnas_distintas and tp.suelta and tc.suelta:
        k_cab = _cabecera_plana_repetida(cabeza, tc)
    if not k_cab and _mejoras():
        k_cab = _cabecera_plana_general(cabeza, tc)
    if not k_cab and mapa:
        k_cab = _cabecera_cubierta(cabeza, tc)
    a = _ultimo_numero(tp.filas[1:] if len(tp.filas) > 1 else tp.filas)
    b = (_entero_inicial if _mejoras() else _entero)(tc.filas[k_cab][0]) if len(tc.filas) > k_cab and tc.filas[k_cab] else None
    if b is None and a is not None and _extra("numrob"):
        b = _numero_robusto(tc, k_cab)
    if a is not None and b is not None:
        if b == a + 1:
            senales.append("numeracion_continua")
        elif b <= a:
            motivos.append("numeracion_reinicia")
    if _mejoras() and a is not None and not k_cab and not (b is not None and b <= a):
        # la primera fila es una cabecera propia (no repite la previa): la numeración del cuerpo que sigue no puede reiniciar
        for fila in tc.filas[:3]:
            if fila and fila[0].strip() and not _es_marca(fila[0]):
                e = _entero_inicial(fila[0])
                if e is not None:
                    if e <= a:
                        motivos.append("numeracion_reinicia")
                    break
    if _veto("digitos") and _cabecera_otro_numero(cabeza, tc):
        motivos.append("cabecera_con_otro_numero")
    if k_cab:
        senales.append("cabecera_repetida")
    elif tp.n_c == tc.n_c and _abre_con_datos(tp, tc):
        senales.append("sin_cabecera_propia")
    if tp.n_c == tc.n_c and len(tp.xs) == len(tc.xs):
        difs = [abs(x - y) for x, y in zip(tp.xs, tc.xs)]
        if all(d <= _TOL_RETICULA for d in difs):
            senales.append("reticula")
        elif len(tp.xs) > 2 and max(difs) > (_TOL_RETICULA_VETO_SUELTA if tp.suelta or tc.suelta else _TOL_RETICULA_VETO):
            motivos.append("reticula_distinta")
        elif (len(tp.xs) > 2 and not (tp.suelta or tc.suelta) and "numeracion_continua" not in senales
              and _veto("retcorrida")):
            motivos.append("reticula_corrida_sin_numeracion")
    if tp.n_c == tc.n_c and not k_cab and _abre_con_cabecera_propia(cabeza, tc):
        motivos.append("cabecera_propia_distinta")
    elif tp.n_c == tc.n_c and not k_cab and _veto("cabpropia") and _abre_con_cabecera_corta(cabeza, tc):
        motivos.append("cabecera_propia_distinta")
    if tp.n_c == tc.n_c:
        fracs, _ = _columnas_compatibles(tp, tc, k_cab)
        if fracs and min(fracs) < 0.2:
            motivos.append("columnas_incompatibles")
        elif fracs and min(fracs) >= 0.8:
            senales.append("columnas_compatibles")

    if _PESOS_TABLA["texto_sin_cabecera"] > 0 and not motivos and not columnas_distintas and "reticula" in senales             and not k_cab and "sin_cabecera_propia" not in senales and _texto_sin_cabecera(tp, tc):
        senales.append("texto_sin_cabecera")

    if columnas_distintas and tp.suelta and tc.suelta and not motivos:
        compatibles, con_datos = _filas_planas(tp, tc, k_cab)
        if compatibles:
            senales.append("filas_compatibles")
        if con_datos:
            senales.append("sin_cabecera_propia")

    if mapa and (k_cab or "cabecera_fuera" in senales) and (not _extra("colseq") or "numeracion_continua" in senales):
        # columnas partidas o juntas distinto, con las fronteras mapeadas y una señal positiva: no es motivo de veto
        if not (_extra("colmin3") and not (k_cab and len(_palabras_cabecera(cabeza.filas[0])) >= 3
                                           and len(_palabras_cabecera(tc.filas[0])) >= 3)
                and "numeracion_continua" not in senales and "cabecera_fuera" not in senales):
            motivos = [m for m in motivos if m not in ("distinto_numero_de_columnas", "distinto_ancho")]

    pesos = _PESOS_TABLA
    if _mejoras():
        pesos = {**_PESOS_TABLA, "numeracion_continua": _PESO_NUMERACION}
    puntaje = sum(pesos.get(x, 0.0) for x in set(senales))
    ancho_ok = _extra("ancho") and sorted(motivos) == ["distinto_ancho", "reticula_distinta"]
    if (_mejoras() and (motivos == ["reticula_distinta"] or ancho_ok) and puntaje >= _PUNTAJE_PASA_RETICULA
            and "numeracion_continua" in senales):
        # anchos de columna distintos entre páginas, pero con evidencia fuerte de continuación. La cuenta que sigue es
        # imprescindible: cabecera repetida + columnas del mismo tipo (4.0) no distingue una continuación de otra tabla
        # con la misma cabecera y otros anchos (segunda verificación: 2 falsas nuevas en 3 bancos sin la cuenta)
        motivos = []
    une = not motivos and puntaje >= _UMBRAL
    if not motivos and not une:
        motivos.append("evidencia_insuficiente")
    return {"une": une, "motivos": motivos, "senales": senales, "filas_cabecera": k_cab, "puntaje": puntaje}


_TOL_RENGLON_COL = 0.02     # fragmento «en» una columna: su borde izquierdo a esta distancia de ella (fracción del ancho)
_MIN_RENGLONES_SINTABLA = 3
_MIN_COLS_SINTABLA = 3
_ZONA_SINTABLA = 0.5        # los renglones de la continuación están en la mitad superior


def _renglones(pc: _Pag, ks: list[int]) -> list[list[int]]:
    """Agrupa líneas por renglón (centros verticales a menos de 0.6 de su altura), de arriba abajo."""
    out: list[list[int]] = []
    for k in sorted(ks, key=lambda k: _centro(pc.linea(k).caja)[1]):
        ln = pc.linea(k)
        alto = max(ln.caja[3] - ln.caja[1], 1.0)
        if out:
            ref = pc.linea(out[-1][0])
            if abs(_centro(ln.caja)[1] - _centro(ref.caja)[1]) <= 0.6 * max(alto, ref.caja[3] - ref.caja[1]):
                out[-1].append(k)
                continue
        out.append([k])
    return out


def _columnas_tocadas(pc: _Pag, fila: list[int], tp: _Tab) -> set[int]:
    ancho = float(pc.p.ancho or 1)
    tocadas: set[int] = set()
    for k in fila:
        x = pc.linea(k).caja[0] / ancho
        for j in range(tp.n_c):
            if tp.xs[j] - _TOL_RENGLON_COL <= x <= tp.xs[j + 1] + _TOL_RENGLON_COL:
                tocadas.add(j)
                break
        else:
            if _extra("sinext") and x > tp.xs[-1] + _TOL_RENGLON_COL:
                tocadas.add(tp.n_c)     # a la derecha de la tabla detectada: columnas que la estructura perdió
    return tocadas


def _perfil_compatible(pc: _Pag, filas: list[list[int]], tp: _Tab) -> bool:
    """Cada columna de ``tp`` con >= 3 fragmentos en los renglones es numérica en los dos o de texto en los dos."""
    ancho = float(pc.p.ancho or 1)
    por_col: dict[int, list[bool]] = {}
    for fila in filas:
        for k in fila:
            x = pc.linea(k).caja[0] / ancho
            cand = [j for j in range(tp.n_c) if tp.xs[j] - _TOL_RENGLON_COL <= x <= tp.xs[j + 1] + _TOL_RENGLON_COL]
            if cand:    # la columna cuyo borde izquierdo queda más cerca (las tolerancias se solapan con la vecina)
                por_col.setdefault(min(cand, key=lambda j: abs(x - tp.xs[j])), []).append(_es_numero(pc.linea(k).texto))
    perfil = _perfil_numerico(tp.filas, tp.n_c)
    for j, vals in por_col.items():
        if len(vals) >= 3:
            frac = sum(vals) / len(vals)
            if (perfil[j] and frac < 0.6) or (not perfil[j] and frac >= 0.6):
                return False
    return True


def _abarca_columnas(pc: _Pag, fila: list[int], tp: _Tab) -> int:
    """Máximo de columnas de ``tp`` cuyo centro cae dentro de un mismo fragmento del renglón (una cabecera deja cada celda en su
    columna; un título junta las palabras de celdas lejanas en un solo fragmento)."""
    ancho = float(pc.p.ancho or 1)
    mejor = 0
    for k in fila:
        x0, x1 = pc.linea(k).caja[0] / ancho, pc.linea(k).caja[2] / ancho
        mejor = max(mejor, sum(1 for j in range(tp.n_c) if x0 <= (tp.xs[j] + tp.xs[j + 1]) / 2 <= x1))
    return mejor


def _continua_sin_tabla(pp: _Pag, tp: _Tab, pc: _Pag, cabeza: _Tab) -> dict | None:
    """La página siguiente no trae tabla detectada: ¿sus primeros renglones son la continuación de ``tp``? Exige renglones que
    caen sobre las columnas de ``tp`` (>= 3 renglones, cada uno en >= min(3, columnas) columnas), sin texto ni título en medio,
    y una señal: la cabecera repetida o la numeración que sigue. Solo decide la unión; no construye la tabla."""
    if tp.vacia() or len(tp.xs) != tp.n_c + 1 or tp.n_c < 2 or tp.y1 < _TABLA_LLEGA_PIE or _cierra_con_total(tp):
        return None
    for k in pp.fuera_de_tablas():
        ln = pp.linea(k)
        if _centro(ln.caja)[1] > tp.caja[3] and not _es_marca(ln.texto):
            return None
    # los fragmentos numéricos sueltos («13», «2») son el ítem y la cantidad de la fila, no números de página: se cuentan
    ks = [k for k, ln in enumerate(pc.p.lineas)
          if (ln.texto or "").strip() and (pc.p.indice, k) not in pc.repetidas
          and _MARGEN_ENCABEZADO <= _centro(ln.caja)[1] / max(pc.p.alto, 1) <= _ZONA_SINTABLA]
    renglones = _renglones(pc, ks)
    vocab = _palabras_cabecera(cabeza.filas[0]) if cabeza.filas else set()
    senales: list[str] = []
    i, cubiertas, texto_cab = 0, set(), []
    while i < len(renglones):      # cabecera repetida: renglones cuyas palabras son todas de la cabecera previa
        pal = {w for k in renglones[i] for w in _palabras(pc.linea(k).texto) if not w.isdigit()}
        if pal and (_abarca_columnas(pc, renglones[i], tp) >= 3 or (len(renglones[i]) == 1 and len(pal) >= 3)):
            return None             # un título hecho con palabras de la cabecera: un solo fragmento con >= 3 de ellas
        if pal and (pal <= vocab or (_extra("sinext") and i == 0 and len(vocab) >= 2 and len(pal & vocab) / len(vocab) >= 0.8)):
            cubiertas |= pal & vocab
            texto_cab.extend(pc.linea(k).texto for k in sorted(renglones[i], key=lambda k: pc.linea(k).caja[0]))
            i += 1
        elif all(_es_marca(pc.linea(k).texto) for k in renglones[i]):
            i += 1
        else:
            break
    if vocab and len(vocab) >= 2 and len(cubiertas) / len(vocab) >= 0.6 and len(cubiertas) >= 2:
        senales.append("cabecera_repetida")
    elif i:
        return None                 # algo sobre los datos que no es la cabecera ni una marca: otro título
    if senales and _veto("digitos") and cabeza.filas:
        # la cabecera de arriba repite la previa salvo en los dígitos (año, lote, grupo): es otra tabla
        da = re.findall(r"\d+", _sin_marcas(" ".join(x for x in cabeza.filas[0] if x.strip())))
        db = re.findall(r"\d+", _sin_marcas(" ".join(texto_cab)))
        if da and db and da != db:
            return None
    datos = renglones[i:]
    minimo = min(_MIN_COLS_SINTABLA, tp.n_c)
    alineados = 0
    for fila in datos:
        if len(_columnas_tocadas(pc, fila, tp)) >= minimo:
            alineados += 1
        else:
            break
    if alineados < _MIN_RENGLONES_SINTABLA:
        return None
    a = _ultimo_numero(tp.filas[1:] if len(tp.filas) > 1 else tp.filas)
    primero = sorted(datos[0], key=lambda k: pc.linea(k).caja[0])
    b = _entero_inicial(pc.linea(primero[0]).texto)
    if a is not None and b is not None:
        if b == a + 1:
            senales.append("numeracion_continua")
        elif b <= a:
            return None
    if _extra("sinperfil") and len(senales) == 1 and not _perfil_compatible(pc, datos[:alineados], tp):
        return None             # una sola señal: los renglones deben ser del mismo TIPO (número/texto) que las columnas de la tabla previa
    if _extra("sinambas") and not {"cabecera_repetida", "numeracion_continua"} <= set(senales):
        return None             # sin tabla detectada una sola señal no basta: una lista de anexos o de firmas la cumple por casualidad
    puntaje = sum({"cabecera_repetida": 3.0, "numeracion_continua": _PESO_NUMERACION}.get(x, 0.0) for x in senales)
    return {"senales": senales, "puntaje": puntaje, "renglones": alineados} if puntaje >= _UMBRAL else None


# ------------------------------------------------------------------ párrafos
def _final_de_frase(texto: str) -> bool:
    t = texto.rstrip()
    while t and t[-1] in _CIERRES:
        t = t[:-1]
    return t.endswith(_FIN_FRASE) or (texto.rstrip()[-1:] in _FIN_FRASE)


def _abierta(texto: str) -> bool:
    t = texto.rstrip()
    if t.endswith((",", "-", "‐", "­")):
        return True
    ult = _norm(t.split()[-1]) if t.split() else ""
    return ult in _PALABRAS_ABIERTAS


def _percentil(valores: list[float], q: float) -> float:
    v = sorted(valores)
    return v[min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))]


def _margenes(paginas: list[_Pag]) -> tuple[float, float] | None:
    x0s, x1s = [], []
    for pg in paginas:
        for k in pg.fuera_de_tablas():
            ln = pg.linea(k)
            if len(ln.texto.strip()) >= 20:
                x0s.append(ln.caja[0] / max(pg.p.ancho, 1))
                x1s.append(ln.caja[2] / max(pg.p.ancho, 1))
    if len(x0s) < _MIN_FILAS_ESTADISTICA:
        return None
    return _percentil(x0s, 0.10), _percentil(x1s, 0.90)


def _tipo_bloque(pagina, k: int) -> str | None:
    objetivo = pagina.lineas[k]
    for b in getattr(pagina, "bloques", None) or []:
        if any(ln is objetivo for ln in b.lineas):
            return b.tipo
    return None


def _parece_titulo(ln, ancho: float, derecho: float) -> bool:
    t = ln.texto.strip()
    corto = ln.caja[2] / max(ancho, 1) < derecho - 0.15
    return corto and len(t.split()) <= 8 and not _final_de_frase(t)


def _llega_al_margen(ultima, siguiente, ancho: float, derecho: float) -> bool:
    """¿El renglón ``ultima`` quedó lleno? Sí si la primera palabra de ``siguiente`` no habría cabido en lo que
    le falta para el margen derecho (el salto de línea fue por el ancho, no por fin de párrafo)."""
    texto = ultima.texto.strip()
    palabra = siguiente.texto.split()[0] if siguiente.texto.split() else ""
    px_por_caracter = (ultima.caja[2] - ultima.caja[0]) / max(len(texto), 1)
    hueco = derecho * ancho - ultima.caja[2]
    return hueco <= (len(palabra) + 1) * px_por_caracter + _TOL_MARGEN_DER * ancho / 5


def _ancho_tipico(pp: _Pag) -> float | None:
    """Mediana (px) del ancho de los renglones de cuerpo de la página que NO cierran frase: los que llenan el renglón."""
    anchos = [pp.linea(k).caja[2] - pp.linea(k).caja[0] for k in pp.fuera_de_tablas()
              if len(pp.linea(k).texto.strip()) >= 20 and not _final_de_frase(pp.linea(k).texto)]
    return median(anchos) if len(anchos) >= 4 else None


def _evaluar_parrafo(pp: _Pag, pc: _Pag, margenes: tuple[float, float] | None) -> dict | None:
    """Enlace de párrafo ``(línea_final_de_pp, línea_inicial_de_pc)`` o ``None``.

    Necesario: último renglón al pie y sin cierre de frase, primero arriba, sin sangría, sin viñeta ni aspecto de
    título. Evidencia (suma de pesos >= umbral): minúscula inicial (2), renglón lleno por margen o por ancho típico de
    la página (1), cierre abierto (1)."""
    if margenes is None:
        return None
    izq, der = margenes
    cuerpo_p, cuerpo_c = pp.fuera_de_tablas(), pc.fuera_de_tablas()
    if not cuerpo_p or not cuerpo_c:
        return None
    ultima = max(cuerpo_p, key=lambda k: pp.linea(k).caja[3])
    primera = min(cuerpo_c, key=lambda k: pc.linea(k).caja[1])
    lu, lp = pp.linea(ultima), pc.linea(primera)
    if any(t.caja[1] >= lu.caja[3] for t in pp.tablas) or any(t.caja[3] <= lp.caja[1] for t in pc.tablas):
        return None
    if _centro(lu.caja)[1] / max(pp.p.alto, 1) < _ULTIMA_ALTURA             or _centro(lp.caja)[1] / max(pc.p.alto, 1) > 1 - _ULTIMA_ALTURA:
        return None
    for pg, k in ((pp, ultima), (pc, primera)):
        if _tipo_bloque(pg.p, k) == "titulo":
            return None
    if _final_de_frase(lu.texto) or _RE_VINETA.match(lp.texto):
        return None
    if lp.caja[0] / max(pc.p.ancho, 1) > izq + _TOL_MARGEN_IZQ:
        return None
    if _parece_titulo(lp, pc.p.ancho, der):
        return None
    senales: list[str] = []
    tipico = _ancho_tipico(pp)
    ancho_u = lu.caja[2] - lu.caja[0]
    if _llega_al_margen(lu, lp, pp.p.ancho, der) or (tipico and ancho_u >= 0.90 * tipico):
        senales.append("llena")
    t = lp.texto.strip()
    if t[:1].islower():
        senales.append("minuscula_inicial")
    if _abierta(lu.texto):
        senales.append("cierre_abierto")
    if sum(_PESOS_PARRAFO[x] for x in senales) < _UMBRAL:
        return None
    return {"de": {"pagina": pp.p.indice, "linea": ultima}, "a": {"pagina": pc.p.indice, "linea": primera},
            "senales": ["sin_puntuacion_final", "arranca_en_margen_izquierdo", *senales]}


# ------------------------------------------------------------------ API
def _tablas_de(pagina, tablas_por_pagina: dict | None) -> list:
    if tablas_por_pagina is not None and pagina.indice in tablas_por_pagina:
        return list(tablas_por_pagina[pagina.indice] or [])
    if tablas_por_pagina is not None:
        return []
    return list(getattr(pagina, "tablas", None) or [])


def analizar(documento, tablas_por_pagina: dict | None = None) -> dict:
    """Uniones de tablas y párrafos del ``documento`` (ver el docstring del módulo). No modifica nada."""
    paginas = sorted(documento.paginas, key=lambda p: p.indice)
    repetidas = _repetidas(paginas)
    vistas: list[_Pag] = []
    originales: dict[int, list] = {}
    for p in paginas:
        tablas = _tablas_de(p, tablas_por_pagina)
        originales[p.indice] = tablas
        vistas.append(_Pag(p, [_Tab(t, p, i) for i, t in enumerate(tablas)], repetidas))
    # _Pag reordena por posición; hay que conservar la posición original de cada tabla
    grupos: list[dict] = []
    grupo_de: dict[tuple[int, int], int] = {}
    rechazos: list[dict] = []
    parrafos: list[dict] = []
    sin_tabla: list[dict] = []
    margenes = _margenes(vistas)
    for pp, pc in zip(vistas, vistas[1:]):
        if pc.p.indice != pp.p.indice + 1:
            continue
        if pp.tablas and pc.tablas:
            tp, tc = pp.tablas[-1], pc.tablas[0]
            g = grupo_de.get((pp.p.indice, tp.pos))
            cabeza = grupos[g]["_cabeza"] if g is not None else tp
            r = _evaluar_par(pp, tp, pc, tc, cabeza)
            if r["une"]:
                if g is None:
                    g = len(grupos)
                    grupos.append({"id": g, "paginas": [pp.p.indice], "tablas": [{"pagina": pp.p.indice, "tabla": tp.pos}],
                                   "cabecera_repetida": False, "filas_cabecera": 0, "senales": [],
                                   "_cabeza": tp})
                    grupo_de[(pp.p.indice, tp.pos)] = g
                gr = grupos[g]
                gr["paginas"].append(pc.p.indice)
                gr["tablas"].append({"pagina": pc.p.indice, "tabla": tc.pos})
                gr["senales"].append(r["senales"])
                if r["filas_cabecera"]:
                    gr["cabecera_repetida"] = True
                    gr["filas_cabecera"] = max(gr["filas_cabecera"], r["filas_cabecera"])
                grupo_de[(pc.p.indice, tc.pos)] = g
            elif _candidata(r):
                rechazos.append({"pagina": pc.p.indice, "tabla": tc.pos, "motivos": r["motivos"]})
        elif pp.tablas and not pc.tablas and _extra("sintabla"):
            tp = pp.tablas[-1]
            g = grupo_de.get((pp.p.indice, tp.pos))
            cab = grupos[g]["_cabeza"] if g is not None else tp
            r = _continua_sin_tabla(pp, tp, pc, cab)
            if r:
                sin_tabla.append({"pagina": pc.p.indice, "de": {"pagina": pp.p.indice, "tabla": tp.pos}, **r})
        enlace = _evaluar_parrafo(pp, pc, margenes)
        if enlace:
            parrafos.append(enlace)
    for g in grupos:
        g.pop("_cabeza", None)
    return {"tablas": grupos, "parrafos": parrafos, "rechazos": rechazos, "sin_tabla": sin_tabla}


def _candidata(r: dict) -> bool:
    """Un par rechazado que merece constar: tenía señales de unión y lo detuvo un motivo."""
    return bool(r["senales"]) and "distinto_numero_de_columnas" not in r["motivos"]


def anotar_documento(documento, tablas_por_pagina: dict | None = None) -> dict:
    """Escribe el resultado en ``Documento.diagnostico["union_paginas"]`` y ``Pagina.diagnostico["union"]``.

    Informativo: nunca lanza (un fallo queda en el registro de depuración y el documento sale igual).
    """
    try:
        res = analizar(documento, tablas_por_pagina)
    except Exception as exc:
        _log.debug("unión entre páginas omitida: %s", exc)
        return {}
    documento.diagnostico["union_paginas"] = res
    por_pagina = {p.indice: p for p in documento.paginas}
    info = {i: {"tablas": [], "parrafo": {"continua_de": None, "continua_en": None}} for i in por_pagina}
    for g in res["tablas"]:
        miembros = g["tablas"]
        for k, m in enumerate(miembros):
            if m["pagina"] in info:
                info[m["pagina"]]["tablas"].append({
                    "tabla": m["tabla"], "grupo": g["id"],
                    "continua_de": miembros[k - 1] if k else None,
                    "continua_en": miembros[k + 1] if k + 1 < len(miembros) else None})
    for e in res["parrafos"]:
        if e["de"]["pagina"] in info:
            info[e["de"]["pagina"]]["parrafo"]["continua_en"] = e["a"]
        if e["a"]["pagina"] in info:
            info[e["a"]["pagina"]]["parrafo"]["continua_de"] = e["de"]
    for i, p in por_pagina.items():
        p.diagnostico["union"] = info[i]
    return res


def _resultado(documento) -> dict:
    return (documento.diagnostico.get("union_paginas") or {"tablas": [], "parrafos": []})


def grupos_tablas(documento) -> list[dict]:
    """Grupos de tablas partidas ya calculados (``[]`` si no hay): ``id``, ``paginas``, ``tablas``,
    ``cabecera_repetida``, ``filas_cabecera``, ``senales``."""
    return list(_resultado(documento).get("tablas", []))


def parrafos_unidos(documento) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Pares ``((pagina, linea), (pagina, linea))``: el segundo renglón continúa el párrafo del primero."""
    return [((e["de"]["pagina"], e["de"]["linea"]), (e["a"]["pagina"], e["a"]["linea"]))
            for e in _resultado(documento).get("parrafos", [])]


def enlaces_tabla(documento, pagina: int, tabla: int) -> dict | None:
    """Enlace de continuación de una tabla (``grupo``, ``continua_de``, ``continua_en``, ``cabecera_repetida``,
    ``filas_cabecera`` de la continuación) o ``None`` si no forma parte de una tabla partida."""
    for g in grupos_tablas(documento):
        miembros = g["tablas"]
        for k, m in enumerate(miembros):
            if m["pagina"] == pagina and m["tabla"] == tabla:
                return {"grupo": g["id"],
                        "continua_de": miembros[k - 1] if k else None,
                        "continua_en": miembros[k + 1] if k + 1 < len(miembros) else None,
                        "cabecera_repetida": bool(k and g["cabecera_repetida"]),
                        "filas_cabecera": g["filas_cabecera"] if k else 0}
    return None


def texto_union(anterior: str, siguiente: str) -> str:
    """Une el último renglón de un párrafo con el primero de la página siguiente (des-guionado conservador)."""
    a, b = anterior.rstrip(), siguiente.strip()
    if len(a) >= 2 and a.endswith(("-", "‐", "­")) and a[-2].isalpha() and b[:1].islower():
        return a[:-1] + b
    return f"{a} {b}".strip()

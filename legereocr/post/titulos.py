"""Niveles de título a nivel de DOCUMENTO (geometría y numeración genérica, sin dominio).

Un título no es ``#`` o ``##`` según una altura fija: su nivel sale de comparar TODOS los títulos
del documento. Señales, en este orden:

1. **Tamaño de tinta**: la altura del título relativa al cuerpo de su página (así dos páginas
   escaneadas a distinta escala son comparables). Las alturas de todo el documento se agrupan en
   clases (un salto relativo mayor que ``SALTO_CLASE`` abre clase nueva); la clase más grande es el
   nivel 1.
2. **Numeración genérica** (``1.``, ``1.1``, ``1.1.2``, ``I.``, ``A)``, ``a)``): dentro de una misma
   clase de tamaño, más profundidad = un nivel más abajo.
3. **Negrita**: un título que NO es más alto que el cuerpo pero sí va en negrita (cuando quien llama
   sabe medirla) cae por debajo de todas las clases de tamaño.

Todo es puro: ``construir`` recibe las observaciones del documento y devuelve una ``Escala`` que
responde ``nivel(...)`` por título. Reutilizable por cualquier salida (Markdown, Word).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Dos alturas con un cociente mayor que este pertenecen a clases de tamaño distintas.
SALTO_CLASE = 1.10
# Un título cuya altura no supera esta fracción sobre el cuerpo se considera «de tamaño de cuerpo».
RATIO_CUERPO = 1.12
NIVEL_MAXIMO = 6
# Alturas MEDIDAS por el OCR (caja de línea / mediana del cuerpo): la caja lleva un margen fijo alrededor de la tinta,
# así que un título 1.5 veces mayor que el cuerpo se mide ~1.26 y uno 2.0 veces mayor ~1.6 (en banco sintético, varias
# fuentes: observado ≈ 1 + 0.6·(real − 1), con ±0.1 de ruido). ``ratio_medido`` devuelve la altura relativa real
# y ``SALTO_CLASE_MEDIDO`` es el salto entre clases que aguanta ese ruido; las salidas que miden con cajas de OCR
# (el Markdown) usan ambos. ``construir`` sin ``salto`` conserva el de alturas dadas (sonda).
COMPRESION_CAJA = 0.6
SALTO_CLASE_MEDIDO = 1.20

# TAMAÑO POR ANCHO. La altura de la caja del OCR depende de la tinta del propio título (descendentes) y de un margen
# fijo: con ±0.1 de ruido en la razón no separa clases cercanas. El ancho por avance de letra no tiene ese defecto:
# ancho de la línea / suma de los avances de sus letras (tabla de una fuente sans genérica, en milésimas de em)
# da el cuerpo de la letra, y dividido entre el del cuerpo de la página, la razón de tamaños (medido en banco
# sintético con 10 fuentes: ruido 0.05 frente a 0.10 por altura). CALIBRACION_ANCHO es el ensanche medio de
# un título en negrita; SALTO_CLASE_ANCHO el salto entre clases que aguanta ese ruido.
CALIBRACION_ANCHO = 1.03
SALTO_CLASE_ANCHO = 1.08
_AVANCES = (   # de ' ' (32) a '~' (126)
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584,
    278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556,
    556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722,
    722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278,
    278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556,
    556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500,
    278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
)
_AVANCE_DEFECTO = 556
_AVANCE_ANCHO_COMPLETO = 1000     # CJK y signos de ancho completo


def avance(texto: str) -> int:
    """Suma de los avances de las letras del texto (milésimas de em), con una tabla sans genérica."""
    total = 0
    for c in texto:
        o = ord(c)
        if 32 <= o <= 126:
            total += _AVANCES[o - 32]
        elif o >= 0x2E80:
            total += _AVANCE_ANCHO_COMPLETO
        else:
            base = unicodedata.normalize("NFD", c)[:1]
            ob = ord(base) if base else 0
            total += _AVANCES[ob - 32] if 32 <= ob <= 126 else _AVANCE_DEFECTO
    return total


def tamano_relativo(ancho_titulo: float, avance_titulo: int, ancho_cuerpo: float, avance_cuerpo: int) -> float | None:
    """Tamaño de letra del título relativo al cuerpo, por ancho; None si falta algún dato."""
    if min(ancho_titulo, avance_titulo, ancho_cuerpo, avance_cuerpo) <= 0:
        return None
    return (ancho_titulo / avance_titulo) / (ancho_cuerpo / avance_cuerpo) / CALIBRACION_ANCHO


_RE_DECIMAL = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2})+)\s*[.)]?\s+\S")
_RE_ENTERO = re.compile(r"^\s*(\d{1,2})\s*[.)]\s+\S")
# «1 Introducción» (sin punto, como en artículos y normas técnicas): solo si lo que sigue es una letra, para
# no confundir «2026 Informe» (cifras de 3+ dígitos no entran por \d{1,2}) ni «12 000 pesos».
_RE_ENTERO_SIN_PUNTO = re.compile(r"^\s*\d{1,2}\s+[^\W\d_]")
_RE_ROMANO = re.compile(r"^\s*(?:[IVXLC]{1,6})\s*[.)]\s+\S")
_RE_LETRA_MAYUS = re.compile(r"^\s*[A-Z]\s*[.)]\s+\S")
_RE_LETRA_MINUS = re.compile(r"^\s*\(?[a-z]\)\s+\S")


def profundidad_numeracion(texto: str) -> int:
    """Profundidad de la numeración al arranque del título; 0 si no la trae.

    ``1.`` y ``I.`` -> 1; ``1.1`` -> 2; ``1.1.2`` -> 3; ``A)`` -> 2; ``a)`` -> 3.
    """
    m = _RE_DECIMAL.match(texto)
    if m:
        return m.group(1).count(".") + 1
    if _RE_ENTERO.match(texto) or _RE_ROMANO.match(texto) or _RE_ENTERO_SIN_PUNTO.match(texto):
        return 1
    if _RE_LETRA_MAYUS.match(texto):
        return 2
    if _RE_LETRA_MINUS.match(texto):
        return 3
    return 0


@dataclass(frozen=True)
class Observacion:
    """Un título visto en el documento."""

    texto: str
    ratio: float               # altura del título / altura mediana del cuerpo de su página
    negrita: bool | None = None


def _profundidad_con(del_dominio):
    """Profundidad genérica, con la de un dominio (``del_dominio(texto) -> int``, 0 = no la conoce) por delante."""
    if del_dominio is None:
        return profundidad_numeracion

    def profundidad(texto: str) -> int:
        return del_dominio(texto) or profundidad_numeracion(texto)
    return profundidad


@dataclass
class Escala:
    """Clases de tamaño del documento (de mayor a menor) y profundidad mínima por clase."""

    cortes: list[float] = field(default_factory=list)          # límite inferior de cada clase, descendente
    profundidades: dict[int, list[int]] = field(default_factory=dict)   # por clase, las distintas y ordenadas
    profundidad: object = profundidad_numeracion              # texto -> profundidad (la de un dominio, si hay)
    desplazamientos: dict[int, int] = field(default_factory=dict)   # niveles que ocupan las clases de ARRIBA por su numeración
    numerados_cuerpo: bool = False   # un título numerado del tamaño del cuerpo (sin negrita) también va por su profundidad

    def clase(self, ratio: float) -> int:
        """Índice de clase (0 = la más grande) de una altura relativa."""
        for i, corte in enumerate(self.cortes):
            if ratio >= corte:
                return i
        return max(0, len(self.cortes) - 1)

    def nivel(self, texto: str, ratio: float, negrita: bool | None = None) -> int:
        """Nivel 1..6 del título."""
        prof = self.profundidad(texto)
        # Un título del tamaño del cuerpo, sin numeración ni negrita (un rótulo corto como «Observaciones:»), cae en la
        # última clase de tamaño; si esa es la ÚNICA (el título del documento), quedaría al nivel 1: va debajo de ella.
        de_cuerpo = ratio <= RATIO_CUERPO and bool(negrita or (prof and self.numerados_cuerpo) or len(self.cortes) == 1)
        if not self.cortes and not (de_cuerpo and self.profundidades):
            return 1
        if de_cuerpo:
            base = len(self.cortes)                           # debajo de todas las clases de tamaño
            nivel = base + 1 + self.desplazamientos.get(base, 0)
            if prof:                                          # «1.» y «1.1» en negrita de cuerpo: un nivel por profundidad
                nivel += sum(1 for d in self.profundidades.get(base, []) if d < prof)
            return min(NIVEL_MAXIMO, nivel)
        clase = self.clase(ratio)
        nivel = clase + 1 + self.desplazamientos.get(clase, 0)
        prof = self.profundidad(texto)
        if prof:
            vistas = self.profundidades.get(clase, [])
            nivel += sum(1 for d in vistas if d < prof)       # un nivel por profundidad distinta ENCIMA, sin saltos
        return min(NIVEL_MAXIMO, nivel)


def ratio_medido(alto: float, cuerpo: float) -> float:
    """Altura relativa REAL de un título a partir de la altura de su caja de OCR y la mediana del cuerpo."""
    if cuerpo <= 0:
        return 1.0
    return 1.0 + (alto / cuerpo - 1.0) / COMPRESION_CAJA


def construir(observaciones: list[Observacion], profundidad_dominio=None, salto: float = SALTO_CLASE,
              numerados_cuerpo: bool = False) -> Escala:
    """Escala del documento a partir de TODOS sus títulos.

    ``profundidad_dominio``: función opcional ``texto -> int`` de un paquete de dominio (0 = no reconoce el
    título); resuelve jerarquías sin señal geométrica ni numérica. El núcleo no lleva palabras de dominio."""
    grandes = sorted((o.ratio for o in observaciones if o.ratio > RATIO_CUERPO), reverse=True)
    cortes: list[float] = []
    previo = None
    for r in grandes:
        if previo is not None and previo / r > salto:
            cortes.append(previo)
        previo = r
    if previo is not None:
        cortes.append(previo)
    # ``cortes`` guarda el MÍNIMO de cada clase (el último valor visto antes del salto)
    escala = Escala(cortes=cortes, profundidad=_profundidad_con(profundidad_dominio), numerados_cuerpo=numerados_cuerpo)
    for o in observaciones:
        prof = escala.profundidad(o.texto)
        if o.ratio <= RATIO_CUERPO and not o.negrita and not (prof and numerados_cuerpo):
            continue
        if not prof:
            continue
        c = escala.clase(o.ratio) if o.ratio > RATIO_CUERPO else len(cortes)
        vistas = escala.profundidades.setdefault(c, [])
        if prof not in vistas:
            vistas.append(prof)
            vistas.sort()
    # una clase con varias profundidades ocupa varios niveles: la clase siguiente (más pequeña) empieza debajo de ellos
    ocupados = 0
    for c in range(len(cortes) + 1):
        escala.desplazamientos[c] = ocupados
        ocupados += max(0, len(escala.profundidades.get(c, [])) - 1)
    return escala


# ---- Subtítulos que la red de layout no marcó (numeración de sección en una línea corta) ----
_PRIMERA = r"(?=[^\W\d_]{2})"    # la primera palabra tras la numeración tiene >= 3 letras (no «2.5 Gy», no «3.1 mm»)
_RE_SUB_DECIMAL = re.compile(r"^(\d{1,2}(?:\.\d{1,2})+)\.?(?:\s+[A-ZÁÉÍÓÚÑÜ]" + _PRIMERA + r"|\s*[⺀-鿿])")   # tras la numeración: letra latina o ideograma
_RE_SUB_ENTERO = re.compile(r"^(\d{1,2})\.\s+[A-ZÁÉÍÓÚÑÜ]" + _PRIMERA)
_RE_SUB_ROMANO = re.compile(r"^(?:[IVX]{1,5})\.\s+[A-ZÁÉÍÓÚÑÜ]" + _PRIMERA)
_RE_SUB_LETRA = re.compile(r"^[A-Z]\.\s+[A-ZÁÉÍÓÚÑÜ]" + _PRIMERA)
SUBTITULO_MAX_PALABRAS = 14
SUBTITULO_MAX_CARACTERES = 120


def profundidad_subtitulo(texto: str, familias: str = "decimal") -> int:
    """Profundidad (1..) si el renglón PARECE el encabezado numerado de una sección; 0 si no.

    Solo mira el texto: sin punto final ni dos puntos, corto, con numeración de sección al arranque y una
    palabra de 3 letras o más detrás. ``familias``: ``decimal`` («2.9. Titulo», «3.1 Titulo»), ``entero`` suma
    «3. Titulo», ``todas`` suma «III. Titulo» y «B. Titulo»."""
    t = " ".join(texto.split())
    if not t or len(t) > SUBTITULO_MAX_CARACTERES or len(t.split()) > SUBTITULO_MAX_PALABRAS:
        return 0
    if t[-1] in ".;,:)" and not t.endswith("..."):
        return 0
    m = _RE_SUB_DECIMAL.match(t)
    if m:
        return m.group(1).count(".") + 1
    if familias in ("entero", "todas") and _RE_SUB_ENTERO.match(t):
        return 1
    if familias == "todas":
        if _RE_SUB_ROMANO.match(t):
            return 1
        if _RE_SUB_LETRA.match(t):
            return 2
    return 0


def parece_titulo(texto: str) -> bool:
    """Texto que puede ser un título: palabras (no cifras, símbolos ni fórmulas) y no arranca en minúscula (la
    continuación de una frase)."""
    sin_espacios = [c for c in texto if not c.isspace()]
    letras = sum(c.isalpha() for c in sin_espacios)
    if letras < 3 or letras < 0.7 * len(sin_espacios):
        return False
    primera = next((c for c in texto if c.isalpha()), "")
    return not primera.islower()

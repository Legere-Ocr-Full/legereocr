"""Protección de lo que NO se traduce: números, importes, fechas, códigos (de ``salidas.traduccion``), referencias
compuestas ``4(1)``, unidades ``km²`` y los términos del glosario del usuario.

Cada tramo se sustituye por un marcador (``[0]``, ``{1}``...) que el modelo copia; ``restaurar`` los devuelve a su
sitio y ``numeros_ok`` valida que las cifras de la fuente reaparecen idénticas. Puro: sin modelos ni E/S.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from legereocr.salidas.traduccion import Tramo, tramos_no_traducir

# ------------------------------- tramos extendidos -------------------------------

_REF_COMPUESTA = re.compile(r"\s?(?:\((?:\d{1,3}|[A-Za-z]{1,3})\))+")      # «4(1)», «49 (1)», «35(1)(a)»
_UNIDAD_CUAD = re.compile(r"(?<![\w²³])(?:[kcm]?m|ha|mi|ft|yd)[²³]")         # «km²», «m³»
_RANGO_RAYA = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*\s?[–—]\s?\d+(?:[.,]\d+)*(?![\w])")   # «5–10», «2020–2024»


def tramos(texto: str) -> list[Tramo]:
    """Tramos «no traducir» de la salida de tramos_no_traducir, con las referencias compuestas «4(1)» y las
    unidades «km²» como UN tramo. Sin solapes y en orden."""
    ext: list[list] = []
    for t in tramos_no_traducir(texto):
        fin = t.fin
        if re.fullmatch(r"\d+[A-Za-z]?", t.texto):
            m = _REF_COMPUESTA.match(texto, fin)
            if m:
                fin = m.end()
        ext.append([t.inicio, fin, t.clase])
    for m in _UNIDAD_CUAD.finditer(texto):
        ext.append([m.start(), m.end(), "unidad"])
    for m in _RANGO_RAYA.finditer(texto):                 # la raya sola sale del modelo como «⁇»: el rango va entero
        ext.append([m.start(), m.end(), "rango"])
    ext.sort()
    res: list[Tramo] = []
    for ini, fin, clase in ext:
        if res and ini < res[-1].fin:                     # solapa con el anterior: se funden
            if fin > res[-1].fin:
                res[-1] = Tramo(res[-1].inicio, fin, texto[res[-1].inicio:fin], res[-1].clase)
            continue
        res.append(Tramo(ini, fin, texto[ini:fin], clase))
    return res


# ------------------------------- glosario -------------------------------

@dataclass(frozen=True)
class Pieza:
    """Lo que vuelve al texto en lugar de un marcador. ``genero`` ('m'/'f') y ``plural`` solo valen para términos
    del glosario: permiten corregir el artículo que el modelo puso delante («la» -> «el»)."""

    texto: str
    genero: str | None = None
    plural: bool = False


_EXC_FEMENINAS_A_TONICA = {"acta", "área", "area", "aula", "agua", "alma", "arma", "águila", "ave", "hacha", "alza", "ala",
                           "asa", "ancla", "hambre"}
_EXC_MASCULINAS_A = {"día", "dia", "mapa", "sistema", "programa", "problema", "tema", "idioma", "diploma", "clima",
                     "esquema", "diagrama", "telegrama", "régimen", "regimen", "plazo", "pago"}
_CONECTORES = {"de", "del", "para", "por", "en", "a", "con", "y", "e", "o", "u", "sobre", "sin", "al", "según"}


def _sin_acentos(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def genero_de(destino: str) -> str | None:
    """Género de la primera palabra del término en español ('m', 'f' o ``None`` si no se puede decir)."""
    palabra = destino.strip().split(" ")[0].lower() if destino.strip() else ""
    if not palabra or not palabra.isalpha():
        return None
    base = _sin_acentos(palabra)
    if palabra in _EXC_MASCULINAS_A:
        return "m"
    if base.endswith(("cion", "sion", "dad", "tad", "tud", "umbre", "itis")) or palabra.endswith("ía"):
        return "f"
    if palabra.endswith("a"):
        return "f"
    if palabra.endswith("o") or palabra.endswith("or"):
        return "m"
    return None


def _plural_palabra(p: str) -> str:
    bajo = p.lower()
    if not bajo or not bajo[-1].isalpha():
        return p
    if bajo.endswith("ión") or bajo.endswith("ón"):
        return p[:-2] + "ones"
    if bajo[-1] in "aeiouáéó":
        return p + "s"
    if bajo.endswith("z"):
        return p[:-1] + "ces"
    if bajo.endswith("s") and bajo[-2:-1] in "aeiou" and len(bajo) > 3:
        return p                                         # «crisis», «análisis»
    return p + "es"


_CONECTORES_EN = {"of", "for", "to", "in", "on", "with", "and", "or", "by", "at", "from", "under"}


def _plural_ingles(p: str) -> str:
    bajo = p.lower()
    if not bajo or not bajo[-1].isalpha():
        return p
    if bajo.endswith(("s", "x", "z", "ch", "sh")):
        return p + "es"
    if len(bajo) > 1 and bajo.endswith("y") and bajo[-2] not in "aeiou":
        return p[:-1] + "ies"
    return p + "s"


def pluralizar(termino: str, destino: str = "es") -> str:
    """Plural del sintagma en el idioma de destino. En español pone en plural las palabras hasta el primer conector
    («garantía de cumplimiento» -> «garantías de cumplimiento»; «pago anticipado» -> «pagos anticipados»); en inglés,
    el último nombre antes del primer conector («performance bond» -> «performance bonds»)."""
    palabras = termino.split(" ")
    if destino != "es":
        fin = next((i for i, p in enumerate(palabras) if p.lower() in _CONECTORES_EN), len(palabras))
        if fin:
            palabras[fin - 1] = _plural_ingles(palabras[fin - 1])
        return " ".join(palabras)
    for i, p in enumerate(palabras):
        if p.lower() in _CONECTORES:
            break
        palabras[i] = _plural_palabra(p)
    return " ".join(palabras)


@dataclass(frozen=True)
class _Entrada:
    patron: re.Pattern
    termino: str
    genero: str | None


def _patron_clave(clave: str) -> re.Pattern:
    palabras = [re.escape(p) for p in clave.split()]
    return re.compile(r"(?<!\w)" + r"[\s\-]+".join(palabras) + r"(s|es)?(?!\w)", re.IGNORECASE)


class Glosario:
    """Diccionario origen -> destino ya compilado. Valores: ``"destino"`` o ``("destino", "m"|"f")``.

    Las claves se buscan sin distinguir mayúsculas, con plural regular opcional (``bond``/``bonds``) y las más largas
    primero. Los términos entran al texto traducido por marcadores, igual que los números."""

    def __init__(self, datos: Mapping | None = None) -> None:
        self.entradas: list[_Entrada] = []
        for clave, valor in sorted((datos or {}).items(), key=lambda kv: -len(kv[0])):
            clave = str(clave).strip()
            if isinstance(valor, (tuple, list)):
                termino, genero = (str(valor[0]) if valor else ""), (valor[1] if len(valor) > 1 else None)
            else:
                termino, genero = str(valor), None
            if not clave or not termino.strip():
                continue
            if genero not in ("m", "f"):
                genero = genero_de(termino)
            self.entradas.append(_Entrada(_patron_clave(clave), termino.strip(), genero))

    def __bool__(self) -> bool:
        return bool(self.entradas)

    def combinar(self, otro: Glosario | None) -> Glosario:
        """Glosario con las entradas de ``otro`` DELANTE de las propias (las del usuario mandan)."""
        nuevo = Glosario()
        if otro:
            nuevo.entradas = [*otro.entradas, *self.entradas]
        else:
            nuevo.entradas = list(self.entradas)
        return nuevo

    def buscar(self, texto: str, destino: str = "es") -> list[tuple[int, int, Pieza]]:
        """Apariciones de claves en ``texto``: ``(inicio, fin, Pieza)``, sin solapes, en orden. ``destino``: idioma
        del término (pluraliza con sus reglas)."""
        res: list[tuple[int, int, Pieza]] = []
        for e in self.entradas:
            for m in e.patron.finditer(texto):
                ini, fin = m.span()
                if any(ini < b and fin > a for a, b, _ in res):
                    continue
                plural = bool(m.group(1))
                termino = pluralizar(e.termino, destino) if plural else e.termino
                visto = m.group(0)
                letras = [c for c in visto if c.isalpha()]
                if len(letras) >= 4 and all(c.isupper() for c in letras):
                    termino = termino.upper()
                elif visto[:1].isupper():
                    termino = termino[:1].upper() + termino[1:]
                res.append((ini, fin, Pieza(termino, e.genero, plural)))
        return sorted(res, key=lambda r: r[0])


# ------------------------------- marcadores -------------------------------

ESTILOS = {
    "corchete": ("[{}]", r"\[\s*(\d+)\s*\]"),
    "llave": ("{{{}}}", r"\{\s*(\d+)\s*\}"),
    "xx": ("XX{}XX", r"XX\s*(\d+)\s*XX"),
    "numeral": ("#{}#", r"#\s*(\d+)\s*#"),
    "angulo": ("<{}>", r"<\s*(\d+)\s*>"),
}


def proteger(texto: str, estilo: str = "corchete", glosario: Glosario | None = None,
             extra: list[tuple[int, int]] | None = None, destino: str = "es") -> tuple[str, list[Pieza]]:
    """Sustituye cada tramo «no traducir» y cada término del glosario por un marcador.
    ``extra``: tramos ``(inicio, fin)`` que también vuelven tal cual (caracteres que el modelo no sabe leer ni escribir).
    Devuelve ``(texto_con_marcadores, piezas)``; ``piezas[i]`` es lo que reemplaza al marcador ``i``."""
    fmt = ESTILOS[estilo][0]
    huecos: list[tuple[int, int, Pieza]] = list(glosario.buscar(texto, destino)) if glosario else []
    ocupado = bytearray(len(texto))                       # mapa de ocupación: el solape se prueba en O(largo del tramo)
    for a, b, _ in huecos:
        ocupado[a:b] = bytes([1]) * (b - a)
    for t in tramos(texto):
        if ocupado.find(1, t.inicio, t.fin) < 0:          # el glosario manda en un solape
            huecos.append((t.inicio, t.fin, Pieza(t.texto)))
            ocupado[t.inicio:t.fin] = bytes([1]) * (t.fin - t.inicio)
    for ini, fin in extra or ():
        if ocupado.find(1, ini, fin) < 0:
            huecos.append((ini, fin, Pieza(texto[ini:fin])))
            ocupado[ini:fin] = bytes([1]) * (fin - ini)
    huecos.sort(key=lambda h: h[0])
    partes, piezas, pos = [], [], 0
    for ini, fin, pieza in huecos:
        partes.append(texto[pos:ini])
        partes.append(fmt.format(len(piezas)))
        piezas.append(pieza)
        pos = fin
    partes.append(texto[pos:])
    return "".join(partes), piezas


_ART = {   # (género, plural) -> (definido, indefinido, este, ese, dicho)
    ("m", False): ("el", "un", "este", "ese", "dicho"), ("f", False): ("la", "una", "esta", "esa", "dicha"),
    ("m", True): ("los", "unos", "estos", "esos", "dichos"), ("f", True): ("las", "unas", "estas", "esas", "dichas"),
}
_A_ARTICULO = {}
for _g in _ART.values():
    for _i, _w in enumerate(_g):
        _A_ARTICULO[_w] = _i
_A_ARTICULO.update({"del": 0, "al": 0})
_RX_ARTICULO_FINAL = re.compile(r"(?<!\w)(" + "|".join(sorted(_A_ARTICULO, key=len, reverse=True)) + r")\s+$", re.IGNORECASE)


def _arreglar_articulo(previo: str, pieza: Pieza) -> str:
    """Si ``previo`` termina en un artículo/demostrativo que no concuerda con ``pieza``, lo corrige."""
    base = max(0, len(previo) - 32)                      # el artículo está pegado al final: no se recorre todo
    m = _RX_ARTICULO_FINAL.search(previo, base)
    if not m or pieza.genero is None:
        return previo
    viejo = m.group(1)
    bajo = viejo.lower()
    tipo = _A_ARTICULO[bajo]
    primera = pieza.texto.split(" ")[0].lower()
    tonica = pieza.genero == "f" and not pieza.plural and primera in _EXC_FEMENINAS_A_TONICA
    if tonica and tipo in (0, 1):                         # «el acta», «un acta»
        art = ("el", "un")[tipo]
        sing_masc = True
    else:
        art = _ART[(pieza.genero, pieza.plural)][tipo]
        sing_masc = (pieza.genero, pieza.plural) == ("m", False)
    if bajo in ("del", "al"):
        pre = "de" if bajo == "del" else "a"
        nuevo = pre + "l" if (sing_masc or tonica) else f"{pre} {_ART[(pieza.genero, pieza.plural)][0]}"
    else:
        nuevo = art
    if len(viejo) > 1 and viejo.isupper():
        nuevo = nuevo.upper()
    elif viejo[:1].isupper():
        nuevo = nuevo[:1].upper() + nuevo[1:]
    return previo[:m.start(1)] + nuevo + previo[m.end(1):]


def restaurar(traducido: str, piezas: list[Pieza], estilo: str = "corchete") -> tuple[str, bool]:
    """Devuelve ``(texto, ok)``. ``ok`` es False si algún marcador falta, sobra o se repite. Corrige el artículo
    que precede a un término del glosario cuando no concuerda en género/número."""
    rx = re.compile(ESTILOS[estilo][1])
    vistos = [int(m.group(1)) for m in rx.finditer(traducido)]
    ok = sorted(vistos) == list(range(len(piezas)))
    salida, pos = "", 0
    for m in rx.finditer(traducido):
        salida += traducido[pos:m.start()]
        i = int(m.group(1))
        if i < len(piezas):
            salida = _arreglar_articulo(salida, piezas[i])
            salida += piezas[i].texto
        else:
            salida += m.group(0)
        pos = m.end()
    return salida + traducido[pos:], ok


# ------------------------------- validación de cifras -------------------------------

def fichas_num(texto: str) -> list[str]:
    """Corridas numéricas (dígitos con separadores internos . , : / -): el criterio de «alterado»."""
    return re.findall(r"\d+(?:[.,:/\-]\d+)*", texto)


_PALABRAS_NUM = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"[a-z]+teenth|[a-z]+tieth|"
    r"uno|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|catorce|quince|"
    r"veinte|treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa|cien|ciento|mil|"
    r"primer[oa]?|segund[oa]|tercer[oa]?|cuart[oa]|quint[oa]|sext[oa]|s[eé]ptim[oa]|octav[oa]|noven[oa]|d[eé]cim[oa])\b",
    re.I)


def numeros_ok(fuente: str, salida: str, permitir_palabras: bool = True) -> bool:
    """Las corridas numéricas de la fuente reaparecen idénticas en la salida. Si la fuente trae numerales escritos
    con palabras, la salida puede añadir dígitos (se admite «fifteenth» -> «15»): solo se exige que no falte ninguna."""
    a, b = Counter(fichas_num(fuente)), Counter(fichas_num(salida))
    if a == b:
        return True
    return permitir_palabras and bool(_PALABRAS_NUM.search(fuente)) and not (a - b)


def alterado(fuente: str, salida: str) -> tuple[bool, bool]:
    """(estricto, laxo): estricto = multiset de corridas numéricas distinto; laxo = multiset de dígitos distinto."""
    est = Counter(fichas_num(fuente)) != Counter(fichas_num(salida))
    laxo = sorted(re.findall(r"\d", fuente)) != sorted(re.findall(r"\d", salida))
    return est, laxo

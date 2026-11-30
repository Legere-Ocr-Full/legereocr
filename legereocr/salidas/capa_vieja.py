"""Quita la capa OCR invisible que un PDF escaneado ya trae (como ``ocrmypdf --redo-ocr``).

Cuando ``pdf_buscable`` (modo fiel) pone NUESTRA capa a una página, la capa vieja (escáner, ABBYY,
ocrmypdf) quedaría debajo y buscar/copiar devolvería el texto dos veces. Aquí se elimina del contenido
de la página SOLO el texto en modo de render 3 (invisible): el modo 7 recorta (cambia el render) y el
texto visible se conserva, de modo que el render de la página no cambia.

Qué se quita:
- bloques ``BT..ET`` en los que TODO operador que muestra texto (Tj, TJ, ', ") se ejecuta con ``Tr 3``
  (el modo es estado gráfico: puede fijarse fuera de BT y dentro de q..Q). De un bloque quitado se
  CONSERVAN los operadores de estado que no son de posicionamiento ni de muestra (Tf, Tc, Tw, Tz, TL,
  Ts, Tr, colores, marcado BMC/BDC/EMC...), porque persisten y el texto posterior puede depender de
  ellos; los efectos persistentes de TD y " se reemiten (TL, Tw, Tc) como los aplica pdfium.
- ``Do`` de Form XObjects usados por la página que contienen SOLO texto invisible (recursivo, con
  tope de profundidad; ocrmypdf injerta su capa como Form). El Form no se toca: puede ser compartido.

El contenido es ENTRADA HOSTIL y el contenido nuevo se re-serializa con QPDF, así que se exige que QPDF
y pdfium lo lean igual (verificado contra el render de pdfium en ``tests/test_seguridad_capa_vieja.py``):
- léxico estricto (``_lexico_estricto``): solo tokens bien formados y operadores conocidos; nada de
  hex con basura, cadenas abiertas o de más de 32767 bytes, comentarios que cruzan de un flujo al
  siguiente, ``{ }``, ``R`` ni números raros. Si algo no pasa, la página queda intacta;
- imágenes en línea (``BI..ID..EI``) solo en el contenido de la página, SIN filtro y con claves de
  la norma: pdfium salta un blanco tras ``ID``, copia ceil(W·BPC·comp/8)·H bytes y busca ``EI``;
  QPDF busca el primer ``EI`` delimitado y descarta los que le siguen tokens raros. Se exige que
  tras ese largo vengan blancos + ``EI`` + delimitador, que los datos no traigan otro ``EI``
  delimitado, que QPDF haya partido cada imagen en el mismo sitio (entradas y bytes) y que la
  salida re-serializada se relea igual con los dos criterios (quitar un bloque puede acercar el
  binario de la imagen siguiente y QPDF la juntaría con la anterior). Con filtro, clave rara,
  espacio de color que no sea de dispositivo o ``[/ICCBased]`` con ``/N`` 1/3/4, operandos sueltos
  antes de ``BI`` o una imagen en un Form, la página (o el Form) queda como estaba;
- operandos como los lee pdfium: el ÚLTIMO (``3 0 Tr`` es modo 0; ``/A /B Do`` dibuja /B) y el modo
  solo cuenta como 3 si es un entero exacto (pdfium lee ``3.9999999999`` en float32: 4, visible);
- un bloque no se quita si, tras su ``ET``, hay texto suelto (Tj/Td/T*... fuera de BT) antes del
  siguiente ``BT``: pdfium lo dibuja con la matriz de texto que dejó el bloque;
- un Form sin ``/Resources`` resuelve sus nombres con los recursos de quien lo invoca: su veredicto se
  recuerda por (Form, ¿Tr 3?, dueño de los recursos), no solo por Form;
- presupuesto por página (contenido + cada Form evaluado): bytes decodificados
  (``LEGERE_MAX_CONTENIDO_PAGINA``), tokens (``MAX_TOKENS``) y operadores (``MAX_OPERADORES``),
  contados ANTES de que QPDF arme la lista de instrucciones (~250 B de RAM por token). Solo flujos
  sin filtro o con un único ``/FlateDecode`` sin parámetros, decodificados con tope y sin errores.

Qué NO se quita (se cuenta): bloques mixtos (invisible y visible: quitar un Tj mueve al siguiente),
bloques con operadores ajenos al texto o seguidos de texto suelto, Forms con algo visible o imagen. Si
el contenido no pasa el léxico o excede los topes, la página queda como estaba
(``LEGERE_CAPA_VIEJA=1`` apaga todo esto).
"""

from __future__ import annotations
from .. import _entorno

import logging
import os
import re
import zlib
from dataclasses import dataclass
from decimal import Decimal

import pikepdf
from pikepdf import Name, Operator, Pdf, Stream

from legereocr import limites

_log = logging.getLogger("legereocr.salidas.capa_vieja")

MAX_OPERADORES = 400_000
MAX_TOKENS = 1_000_000
MAX_PROFUNDIDAD_FORM = 8
MAX_IMAGENES_EN_LINEA = 2_000          # por página: cada una cuesta ~0.2 ms (relectura incluida)
MAX_CADENA = 32_767                      # pdfium trunca las cadenas más largas
_MAX_NUMERO = 32                         # caracteres de un número
_TROZO = 1 << 20

_MUESTRAN = frozenset({"Tj", "TJ", "'", '"'})
# se descartan de un bloque quitado (el resto se conserva)
_DESCARTABLES = frozenset({"BT", "ET", "Tm", "Td", "TD", "T*", "Tj", "TJ", "'", '"'})
# operadores que pintan algo visible fuera del texto
_PINTAN = frozenset({"S", "s", "f", "F", "f*", "B", "B*", "b", "b*", "sh", "INLINE IMAGE"})
_PERMITIDOS_EN_BT = frozenset({
    "BT", "ET", "Tm", "Td", "TD", "T*", "Tj", "TJ", "'", '"', "Tf", "Tc", "Tw", "Tz", "TL", "Ts",
    "Tr", "BMC", "BDC", "EMC", "g", "G", "rg", "RG", "k", "K", "cs", "CS", "sc", "scn", "SC", "SCN",
    "gs"})
# usan la matriz de texto vigente: tras un ET pdfium la conserva hasta el siguiente BT
_USAN_MATRIZ = frozenset({"Tj", "TJ", "'", '"', "Td", "TD", "Tm", "T*"})
_MODO_DESCONOCIDO = -1

# léxico estricto: operadores del contenido de página (BI va aparte, en _imagen_en_linea) y constantes
_OPERADORES = frozenset(o.encode() for o in (
    "b", "B", "b*", "B*", "BDC", "BMC", "BT", "BX", "c", "cm", "CS", "cs", "d", "d0", "d1", "Do",
    "DP", "EMC", "ET", "EX", "f", "F", "f*", "G", "g", "gs", "h", "i", "j", "J", "K", "k", "l", "m",
    "M", "MP", "n", "q", "Q", "re", "RG", "rg", "ri", "s", "S", "SC", "sc", "SCN", "scn", "sh", "T*",
    "Tc", "Td", "TD", "Tf", "Tj", "TJ", "TL", "Tm", "Tr", "Ts", "Tw", "Tz", "v", "w", "W", "W*", "y",
    "'", '"'))
_CONSTANTES = frozenset({b"true", b"false", b"null"})
_CLASE_NOMBRE = b"".join(re.escape(bytes([c])) for c in range(0x21, 0x7F)
                         if c not in b"()<>[]{}/%#")
_RE_LEXICO = re.compile(
    rb"(?P<blanco>[\x00\t\n\x0c\r ]+)"
    rb"|(?P<comentario>%[^\r\n]*)"
    rb"|(?P<nombre>/(?:[" + _CLASE_NOMBRE + rb"]|\#[0-9A-Fa-f]{2})*)"
    rb"|(?P<abre><<|\[)"
    rb"|(?P<cierra>>>|\])"
    rb"|(?P<hex><[0-9A-Fa-f\x00\t\n\x0c\r ]*>)"
    rb"|(?P<palabra>[^\x00\t\n\x0c\r ()<>\[\]{}/%]+)")
_RE_NUMERO = re.compile(rb"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")
_RE_TRAMO_CADENA = re.compile(rb"[^()\\]+")

# imágenes en línea (BI..ID..EI) sin filtro: claves de la norma (abreviada o completa)
_BLANCOS = b"\x00\t\n\x0c\r "
_DELIMITADORES = _BLANCOS + b"()<>[]{}/%"
_FIN = rb"(?=[\x00\t\n\x0c\r ()<>\[\]{}/%])"
_RE_BLANCOS = re.compile(rb"[\x00\t\n\x0c\r ]*")
_RE_BI_CLAVE = re.compile(rb"/([A-Za-z]{1,20})" + _FIN)
_RE_BI_NOMBRE = re.compile(rb"/([A-Za-z0-9_.\-]{1,64})" + _FIN)
_RE_BI_ENTERO = re.compile(rb"(\d{1,10})" + _FIN)
_RE_BI_BOOL = re.compile(rb"(true|false)" + _FIN)
_RE_BI_NUMERO = re.compile(rb"([+-]?(?:\d{1,15}(?:\.\d{0,15})?|\.\d{1,15}))" + _FIN)
_CLAVES_BI = {"W": "Width", "H": "Height", "BPC": "BitsPerComponent", "CS": "ColorSpace",
              "IM": "ImageMask", "D": "Decode", "DP": "DecodeParms", "I": "Interpolate",
              "F": "Filter"}
_CLAVES_BI.update({v: v for v in list(_CLAVES_BI.values()) + ["Intent"]})
_CS_DISPOSITIVO = {"G": 1, "DeviceGray": 1, "RGB": 3, "DeviceRGB": 3, "CMYK": 4, "DeviceCMYK": 4}
# nombres que pdfium o pikepdf reescriben (abreviaturas de valores y de filtros): no son recursos
_NOMBRES_RESERVADOS = frozenset({
    "I", "Indexed", "Pattern", "AHx", "A85", "LZW", "Fl", "RL", "CCF", "DCT", "ASCIIHexDecode",
    "ASCII85Decode", "LZWDecode", "FlateDecode", "RunLengthDecode", "CCITTFaxDecode", "DCTDecode"})
_MAX_ENTRADAS_BI = 12
_MAX_ARRAY_BI = 32


class _Excede(Exception):
    """El contenido de la página pasa del presupuesto: la página queda intacta."""


@dataclass
class ResultadoLimpieza:
    """Conteos de una página: lo que se quitó y lo que se dejó."""
    bloques_quitados: int = 0
    forms_quitados: int = 0
    bloques_mixtos: int = 0
    bloques_ajenos: int = 0
    ilegible: bool = False

    @property
    def cambio(self) -> bool:
        return bool(self.bloques_quitados or self.forms_quitados)


class _Presupuesto:
    """Lo que le queda a una página (contenido + Forms evaluados) de bytes, tokens y operadores."""

    def __init__(self):
        tope = limites.max_contenido_pagina()
        self.bytes = tope if tope > 0 else limites.MAX_CONTENIDO_PAGINA_DEFECTO
        self.tokens = MAX_TOKENS
        self.operadores = MAX_OPERADORES

    def leer(self, flujo) -> bytes | None:
        """Bytes decodificados de un flujo de contenido, o None si su codificación no es segura."""
        datos = _decodificar(flujo, self.bytes)
        self.bytes -= len(datos) if datos is not None else 0
        return datos


def capa_vieja_conservada() -> bool:
    """``LEGERE_CAPA_VIEJA=1`` conserva la capa vieja (comportamiento anterior)."""
    return _entorno.booleano("LEGERE_CAPA_VIEJA", False)


def _decodificar(flujo, tope: int) -> bytes | None:
    """Sin filtro o un único /FlateDecode sin parámetros, completo y sin error; ``_Excede`` si pasa
    de ``tope``. Cualquier otra codificación (o un Flate dañado, que cada lector recorta a su
    manera) da None."""
    try:
        filtros = flujo.get(Name.Filter)
        if isinstance(filtros, pikepdf.Array):
            filtros = filtros[0] if len(filtros) == 1 else filtros
        if filtros is not None and filtros != Name.FlateDecode:
            return None
        parametros = flujo.get(Name.DecodeParms)
        if isinstance(parametros, pikepdf.Array) and len(parametros) == 1:
            parametros = parametros[0]
        if parametros is not None and not (isinstance(parametros, pikepdf.Dictionary)
                                           and len(parametros.keys()) == 0):
            return None
        crudo = flujo.read_raw_bytes()
    except (pikepdf.PdfError, AttributeError, TypeError, ValueError):
        return None
    if filtros is None:
        if len(crudo) > tope:
            raise _Excede
        return crudo
    d = zlib.decompressobj()
    salida = bytearray()
    entrada = memoryview(crudo)
    pos = 0
    pendiente = b""
    try:
        while not d.eof:
            if pendiente:
                trozo = d.decompress(pendiente, _TROZO)
            elif pos < len(entrada):
                trozo = d.decompress(entrada[pos:pos + _TROZO], _TROZO)
                pos += _TROZO
            else:
                return None                     # Flate truncado
            pendiente = d.unconsumed_tail
            salida += trozo
            if len(salida) > tope:
                raise _Excede
    except zlib.error:
        return None
    return bytes(salida)


def _fin_cadena(datos: bytes, i: int) -> int:
    """Índice tras el ``)`` que cierra la cadena literal que abre en ``i``; -1 si no cierra."""
    nivel, j, n = 0, i, len(datos)
    while j < n:
        if j - i > MAX_CADENA + 2:
            return -1
        c = datos[j]
        if c == 0x5C:                           # \x: el byte siguiente es literal
            j += 2
            continue
        if c == 0x28:
            nivel += 1
        elif c == 0x29:
            nivel -= 1
            if nivel == 0:
                return j + 1 if j + 1 - i <= MAX_CADENA + 2 else -1
        else:
            j = _RE_TRAMO_CADENA.match(datos, j).end()
            continue
        j += 1
    return -1


def _valor_bi(clave: str, datos: bytes, i: int):
    """(valor normalizado, índice siguiente) de una entrada del diccionario de BI, o None.

    Gramática mínima por clave; lo demás (números raros, nombres con #, anidamiento) no pasa.
    """
    def uno(regex, conv):
        m = regex.match(datos, i)
        return (conv(m.group(1)), m.end()) if m else None

    if clave in ("Width", "Height", "BitsPerComponent"):
        return uno(_RE_BI_ENTERO, int)
    if clave in ("ImageMask", "Interpolate"):
        return uno(_RE_BI_BOOL, lambda g: g == b"true")
    if clave in ("ColorSpace", "Intent"):
        return uno(_RE_BI_NOMBRE, bytes.decode)
    if clave == "Decode" and datos.startswith(b"[", i):
        valores, j = [], i + 1
        while True:
            j = _RE_BLANCOS.match(datos, j).end()
            if datos.startswith(b"]", j):
                return tuple(valores), j + 1
            m = _RE_BI_NUMERO.match(datos, j)
            if m is None or len(valores) >= _MAX_ARRAY_BI:
                return None
            valores.append(Decimal(m.group(1).decode()))
            j = m.end()
    if clave == "DecodeParms":     # sin filtro pdfium no lo usa; null no (pikepdf no lo re-serializa)
        if not datos.startswith(b"<<", i):
            return None
        pares, j = {}, i + 2
        while True:
            j = _RE_BLANCOS.match(datos, j).end()
            if datos.startswith(b">>", j):
                return tuple(sorted(pares.items())), j + 2
            m = _RE_BI_NOMBRE.match(datos, j)
            if m is None or m.group(1).decode() in pares or len(pares) >= _MAX_ARRAY_BI:
                return None
            j = _RE_BLANCOS.match(datos, m.end()).end()
            v = _RE_BI_NUMERO.match(datos, j) or _RE_BI_BOOL.match(datos, j)
            if v is None:
                return None
            texto = v.group(1).decode()
            pares[m.group(1).decode()] = texto == "true" if texto in ("true", "false") \
                else Decimal(texto)
            j = v.end()
    return None


def _componentes(cs: str, recursos) -> int | None:
    """Componentes del espacio de color de una imagen en línea como los cuenta pdfium, o None.

    Abreviado o de dispositivo: por la tabla. Un nombre de recurso (``/ColorSpace`` de la página)
    solo si resuelve a un espacio de dispositivo o a ``[/ICCBased s]`` con ``/N`` 1, 3 o 4 (pdfium
    toma ``N`` aunque el perfil no se pueda leer; medido con ``get_data`` en las pruebas). Indexed,
    Cal*, Lab, DeviceN... y recursos ausentes (pdfium pasaría a 1 bit) dan None.
    """
    if cs in _CS_DISPOSITIVO:
        return _CS_DISPOSITIVO[cs]
    if cs in _NOMBRES_RESERVADOS or recursos is None:
        return None
    try:
        tabla = recursos.get(Name.ColorSpace)
        obj = tabla.get("/" + cs) if isinstance(tabla, pikepdf.Dictionary) else None
        if isinstance(obj, Name):
            return {"/DeviceGray": 1, "/DeviceRGB": 3, "/DeviceCMYK": 4}.get(str(obj))
        if isinstance(obj, pikepdf.Array) and len(obj) == 2 and obj[0] == Name.ICCBased \
                and isinstance(obj[1], Stream):
            n = obj[1].get(Name.N)
            if isinstance(n, int) and not isinstance(n, bool) and n in (1, 3, 4):
                return n
    except (AttributeError, TypeError, ValueError, pikepdf.PdfError):
        return None
    return None


def _imagen_en_linea(datos: bytes, i: int, recursos):
    """Lee una imagen en línea SIN filtro que empieza tras el ``BI`` en ``i``.

    Devuelve (índice tras ``EI``, (entradas, bytes), tokens) o None si no es inequívoca: pdfium
    (``CPDF_StreamParser::ReadInlineStream``) salta UN blanco tras ``ID``, copia
    ceil(W·BPC·comp/8)·H bytes y busca ``EI``; QPDF busca el primer ``EI`` delimitado. Se exige
    que tras ese largo vengan blancos + ``EI`` + delimitador y que antes no haya otro ``EI``
    seguido de delimitador (la heurística de QPDF se comprueba aparte, contra lo que QPDF leyó).
    """
    n = len(datos)
    entradas: dict = {}
    tokens = 1
    while True:
        i = _RE_BLANCOS.match(datos, i).end()
        if datos.startswith(b"ID", i):
            break
        m = _RE_BI_CLAVE.match(datos, i)
        clave = _CLAVES_BI.get(m.group(1).decode()) if m else None
        if clave is None or clave in entradas or clave == "Filter" \
                or len(entradas) >= _MAX_ENTRADAS_BI:
            return None
        leido = _valor_bi(clave, datos, _RE_BLANCOS.match(datos, m.end()).end())
        if leido is None:
            return None
        entradas[clave], i = leido
        tokens += 2
    ini = i + 3                                   # «ID» + un blanco
    if ini > n or datos[i + 2] not in _BLANCOS:
        return None
    ancho, alto = entradas.get("Width"), entradas.get("Height")
    bpc, cs = entradas.get("BitsPerComponent"), entradas.get("ColorSpace")
    if not ancho or not alto:
        return None
    if entradas.get("ImageMask") is True:
        if cs is not None or bpc not in (None, 1):
            return None
        bpc, comp = 1, 1
    else:
        if cs is None or bpc not in (1, 2, 4, 8, 16):
            return None
        comp = _componentes(cs, recursos)
        if comp is None:
            return None
    tope = limites.max_pixeles() or limites.MAX_PIXELES_DEFECTO
    if ancho * alto > tope:
        return None
    largo = (bpc * comp * ancho + 7) // 8 * alto
    fin = ini + largo
    if fin >= n or datos[fin] not in _BLANCOS:
        return None
    k = _RE_BLANCOS.match(datos, fin).end()
    if not datos.startswith(b"EI", k) or (k + 2 < n and datos[k + 2] not in _DELIMITADORES):
        return None
    p = datos.find(b"EI", ini, k + 1)
    while p != -1:
        if datos[p + 2] in _DELIMITADORES:
            return None
        p = datos.find(b"EI", p + 1, k + 1)
    return k + 2, (_canon(entradas), datos[ini:fin]), tokens + 3


_CS_CANON = {"G": "DeviceGray", "RGB": "DeviceRGB", "CMYK": "DeviceCMYK"}


def _canon(entradas: dict) -> tuple:
    """Entradas comparables entre lecturas (pikepdf abrevia claves y espacios de dispositivo)."""
    if isinstance(entradas.get("ColorSpace"), str):
        entradas = dict(entradas, ColorSpace=_CS_CANON.get(entradas["ColorSpace"],
                                                           entradas["ColorSpace"]))
    return tuple(sorted(entradas.items(), key=lambda e: e[0]))


def _valor_qpdf(valor):
    """Valor de una entrada de BI leído por QPDF, en la forma de ``_valor_bi``."""
    if isinstance(valor, bool) or valor is None:
        return valor
    if isinstance(valor, (int, Decimal)):
        return valor
    if isinstance(valor, Name):
        return str(valor)[1:]
    if isinstance(valor, pikepdf.Array):
        return tuple(Decimal(str(x)) for x in valor)
    if isinstance(valor, pikepdf.Dictionary):
        return tuple(sorted((str(k)[1:], v if isinstance(v, bool) else Decimal(str(v)))
                            for k, v in valor.items()))
    raise ValueError("valor de imagen en línea no admitido")


def _qpdf_lee_igual(instrucciones: list, imagenes: list) -> bool:
    """¿QPDF partió las imágenes en línea donde pdfium? (mismas entradas y mismos bytes, más solo
    blancos hasta el ``EI``; su heurística de 10 tokens puede saltarse un ``EI`` bueno)."""
    k = 0
    for ins in instrucciones:
        if _op(ins) != "INLINE IMAGE":
            continue
        if k >= len(imagenes):
            return False
        entradas, datos = imagenes[k]
        k += 1
        try:
            imagen = ins.operands[0]
            crudo = imagen._data._inline_image_raw_bytes()
            ops = list(imagen._image_object)
            leidas: dict = {}
            for c in range(0, len(ops) - 1, 2):
                clave = _CLAVES_BI.get(str(ops[c])[1:]) if isinstance(ops[c], Name) else None
                if clave is None or clave in leidas:
                    return False
                leidas[clave] = _valor_qpdf(ops[c + 1])
        except (AttributeError, IndexError, TypeError, ValueError, pikepdf.PdfError):
            return False
        cola = crudo[len(datos):]
        if len(ops) % 2 or _canon(leidas) != entradas or crudo[:len(datos)] != datos \
                or not cola or cola.strip(_BLANCOS):
            return False
    return k == len(imagenes)


def _lexico_estricto(datos: bytes, pila: list, ultimo: bool, presupuesto: _Presupuesto,
                     imagenes: list | None = None, recursos=None) -> bool:
    """True si ``datos`` (un flujo) solo trae tokens que QPDF y pdfium leen igual.

    ``pila`` lleva los ``[``/``<<`` abiertos de un flujo al siguiente (los operandos pueden cruzar,
    los tokens no). Descuenta tokens y operadores del presupuesto (``_Excede`` al agotarlo). Con
    ``imagenes`` (una lista) acepta imágenes en línea sin filtro inequívocas y las anota en ella
    como (entradas, bytes); sin ella, todo ``BI`` rechaza el flujo.
    """
    i, n = 0, len(datos)
    tokens = operadores = 0
    pendientes = 0                              # operandos desde el último operador
    tope_tokens, tope_operadores = presupuesto.tokens, presupuesto.operadores
    try:
        while i < n:
            if datos[i] == 0x28:
                i = _fin_cadena(datos, i)
                if i < 0:
                    return False
                tokens += 1
                pendientes += 1
                continue
            m = _RE_LEXICO.match(datos, i)
            if m is None:
                return False
            tipo = m.lastgroup
            i = m.end()
            if tipo == "blanco":
                continue
            if tipo == "comentario":
                if i == n and not ultimo:           # pdfium une los flujos con un espacio: seguiría
                    return False
                continue
            tokens += 1
            if tokens > tope_tokens:
                raise _Excede
            pendientes += 1
            if tipo == "abre":
                pila.append(m.group())
            elif tipo == "cierra":
                if not pila or pila.pop() != (b"[" if m.group() == b"]" else b"<<"):
                    return False
            elif tipo == "palabra":
                palabra = m.group()
                if _RE_NUMERO.fullmatch(palabra):
                    if len(palabra) > _MAX_NUMERO:
                        return False
                elif palabra in _OPERADORES:
                    if pila:
                        return False
                    operadores += 1
                    pendientes = 0
                    if operadores > tope_operadores:
                        raise _Excede
                elif palabra == b"BI" and imagenes is not None and not pila and pendientes == 1:
                    # QPDF descarta operandos sueltos antes de BI: se exige que no los haya
                    leida = _imagen_en_linea(datos, i, recursos)
                    if leida is None:
                        return False
                    i, imagen, extra = leida
                    imagenes.append(imagen)
                    if len(imagenes) > MAX_IMAGENES_EN_LINEA:
                        raise _Excede
                    tokens += extra
                    operadores += 1
                    pendientes = 0
                    if tokens > tope_tokens or operadores > tope_operadores:
                        raise _Excede
                elif palabra not in _CONSTANTES:
                    return False
        return True
    finally:
        presupuesto.tokens -= tokens
        presupuesto.operadores -= operadores


def _instrucciones(pdf: Pdf, flujos: list, presupuesto: _Presupuesto, recursos=None,
                   imagenes: list | None = None) -> list | None:
    """Instrucciones de los flujos (unidos como los une QPDF), o None si no pasan el léxico.

    Con ``imagenes`` (lista) admite imágenes en línea sin filtro y comprueba que QPDF las lea igual.
    """
    partes: list[bytes] = []
    pila: list = []
    for k, flujo in enumerate(flujos):
        if not isinstance(flujo, Stream):
            return None
        datos = presupuesto.leer(flujo)
        if datos is None or not _lexico_estricto(datos, pila, k == len(flujos) - 1, presupuesto,
                                                 imagenes, recursos):
            return None
        partes.append(datos)
    if pila:
        return None
    instrucciones = list(pikepdf.parse_content_stream(Stream(pdf, b"\n".join(partes))))
    if imagenes is not None and not _qpdf_lee_igual(instrucciones, imagenes):
        return None
    return instrucciones


def _op(instruccion) -> str:
    return str(instruccion.operator)


def _numero(valor):
    """int o Decimal si ``valor`` es un número del contenido; None si no."""
    if isinstance(valor, bool) or not isinstance(valor, (int, Decimal)):
        return None
    return valor


def _modo(instruccion) -> int | None:
    """Modo de render de un ``Tr`` como lo lee pdfium: su ÚLTIMO operando.

    None si no es un número (quien llama deja la página). Un real que no es entero exacto da
    ``_MODO_DESCONOCIDO``: pdfium lo lee en float32 (``3.9999999999`` es 4, visible).
    """
    operandos = instruccion.operands
    v = _numero(operandos[-1]) if operandos else None
    if v is None:
        return None
    if isinstance(v, Decimal):
        return int(v) if v == v.to_integral_value() else _MODO_DESCONOCIDO
    return v


def _nombre_do(instruccion):
    """Nombre del XObject de un ``Do`` como lo toma pdfium (el último operando)."""
    return instruccion.operands[-1] if instruccion.operands else None


def _recursos_de(obj) -> pikepdf.Object | None:
    """/Resources de una página (con herencia) o de un Form."""
    for _ in range(64):
        if obj is None:
            return None
        try:
            recursos = obj.get(Name.Resources)
            if recursos is not None:
                return recursos
            obj = obj.get(Name.Parent)
        except (AttributeError, TypeError, ValueError, pikepdf.PdfError):
            return None
    return None


def _xobjeto(recursos, nombre) -> pikepdf.Object | None:
    try:
        if recursos is None or nombre is None:
            return None
        return recursos.get(Name.XObject, {}).get(str(nombre))
    except (AttributeError, TypeError, ValueError, pikepdf.PdfError):
        return None


@dataclass
class _Contexto:
    pdf: Pdf
    presupuesto: _Presupuesto
    memo: dict
    en_curso: set


def _form_solo_invisible(form, tr: int, recursos_padre, dueno_padre, profundidad: int,
                         ctx: _Contexto) -> bool:
    """True si el Form muestra texto y TODO lo que muestra va con Tr 3 y no pinta nada más.

    Un Form sin /Resources resuelve sus nombres con los de quien lo invoca (como pdfium): el
    veredicto se recuerda por (Form, ¿Tr 3?, dueño de los recursos efectivos).
    """
    try:
        if form.get(Name.Subtype) != Name.Form:
            return False
        propios = form.get(Name.Resources)
        recursos, dueno = (propios, form.objgen) if propios is not None else (
            recursos_padre, dueno_padre)
        clave = (form.objgen, tr == 3, dueno)
    except (AttributeError, TypeError, pikepdf.PdfError):
        return False
    if clave in ctx.memo:
        return ctx.memo[clave]
    if profundidad > MAX_PROFUNDIDAD_FORM or form.objgen in ctx.en_curso:
        return False
    ctx.en_curso.add(form.objgen)
    try:
        resultado = _evaluar_form(form, tr, recursos, dueno, profundidad, ctx)
    except (pikepdf.PdfError, RuntimeError, TypeError, ValueError, AttributeError):
        resultado = False
    finally:
        ctx.en_curso.discard(form.objgen)
    ctx.memo[clave] = resultado
    return resultado


def _evaluar_form(form, tr_inicial, recursos, dueno, profundidad, ctx: _Contexto) -> bool:
    instrucciones = _instrucciones(ctx.pdf, [form], ctx.presupuesto)
    if instrucciones is None:
        return False
    tr = tr_inicial
    pila: list[int] = []
    n_texto = 0
    for ins in instrucciones:
        op = _op(ins)
        if op == "q":
            pila.append(tr)
        elif op == "Q":
            if pila:
                tr = pila.pop()
        elif op == "Tr":
            m = _modo(ins)
            if m is None:
                return False
            tr = m
        elif op in _MUESTRAN:
            if tr != 3:
                return False
            n_texto += 1
        elif op in _PINTAN:
            return False
        elif op == "Do":
            sub = _xobjeto(recursos, _nombre_do(ins))
            if sub is None or not _form_solo_invisible(sub, tr, recursos, dueno, profundidad + 1,
                                                       ctx):
                return False
            n_texto += 1
    return n_texto > 0


def _reemitir(op: str, operandos) -> list | None:
    """Efectos de TD / " que persisten tras el ET, como los aplica pdfium; None si no se puede."""
    if op == "TD":
        # pdfium: TL = -(último operando); sin operandos, 0
        ty = _numero(operandos[-1]) if operandos else 0
        if ty is None:
            return None
        tl = -ty
        if "E" in str(tl).upper():              # notación científica: pdfium no la lee
            return None
        return [pikepdf.ContentStreamInstruction([tl], Operator("TL"))]
    if op == '"':
        # pdfium cuenta desde el final: Tw = antepenúltimo, Tc = penúltimo; si falta, 0
        tw = operandos[-3] if len(operandos) >= 3 else 0
        tc = operandos[-2] if len(operandos) >= 2 else 0
        return [pikepdf.ContentStreamInstruction([tw], Operator("Tw")),
                pikepdf.ContentStreamInstruction([tc], Operator("Tc"))]
    return []


def _bloque_a_conservar(bloque: list) -> list | None:
    """Operadores de estado de un bloque BT..ET quitado (los que persisten fuera); None si alguno
    no se puede reproducir (el bloque se deja)."""
    sal: list = []
    for ins in bloque:
        op = _op(ins)
        if op in _DESCARTABLES:
            extra = _reemitir(op, ins.operands)
            if extra is None:
                return None
            sal.extend(extra)
        else:
            sal.append(ins)
    return sal


def _texto_suelto_despues(instrucciones: list, j: int) -> bool:
    """¿Hay texto fuera de BT entre el ET en ``j`` y el siguiente BT?"""
    for k in range(j + 1, len(instrucciones)):
        op = _op(instrucciones[k])
        if op == "BT":
            return False
        if op in _USAN_MATRIZ:
            return True
    return False


def quitar_capa_vieja(pdf: Pdf, pagina_pdf: pikepdf.Page) -> ResultadoLimpieza:
    """Quita de ``pagina_pdf`` el texto invisible (modo 3). Devuelve los conteos.

    Si el contenido no pasa el léxico estricto o excede los topes, la página queda intacta.
    """
    res = ResultadoLimpieza()
    presupuesto = _Presupuesto()
    recursos = _recursos_de(pagina_pdf.obj)
    imagenes: list = []
    try:
        contenido = pagina_pdf.obj.get(Name.Contents)
        flujos = (list(contenido) if isinstance(contenido, pikepdf.Array)
                  else [contenido] if contenido is not None else [])
        instrucciones = _instrucciones(pdf, flujos, presupuesto, recursos, imagenes) \
            if flujos else []
        if instrucciones is None:
            raise ValueError("léxico no estricto o codificación no admitida")
    except (_Excede, pikepdf.PdfError, RuntimeError, TypeError, ValueError, AttributeError) as exc:
        _log.warning("capa vieja: contenido no apto (%s): se deja la página como está",
                     exc.__class__.__name__ if isinstance(exc, _Excede) else exc)
        res.ilegible = True
        return res

    ctx = _Contexto(pdf=pdf, presupuesto=presupuesto, memo={}, en_curso=set())
    salida: list = []
    tr = 0
    pila: list[int] = []
    i, n = 0, len(instrucciones)
    try:
        while i < n:
            ins = instrucciones[i]
            op = _op(ins)
            if op == "BT":
                j = i + 1
                while j < n and _op(instrucciones[j]) != "ET":
                    if _op(instrucciones[j]) == "BT":
                        raise ValueError("BT anidado")
                    j += 1
                bloque = instrucciones[i:j + 1]
                invisibles = visibles = 0
                ajeno = False
                marcado = 0
                for b in bloque:
                    bop = _op(b)
                    if bop in ("q", "Q"):
                        raise ValueError("q/Q dentro de BT")
                    if bop == "Tr":
                        m = _modo(b)
                        if m is None:
                            raise ValueError("Tr sin operando numérico")
                        tr = m
                    elif bop in _MUESTRAN:
                        if tr == 3:
                            invisibles += 1
                        else:
                            visibles += 1
                    if bop not in _PERMITIDOS_EN_BT:
                        ajeno = True
                    if bop in ("BMC", "BDC"):
                        marcado += 1
                    elif bop == "EMC":
                        marcado -= 1
                        if marcado < 0:
                            ajeno = True
                if marcado != 0:
                    ajeno = True
                conservar = None
                if invisibles and not visibles and not ajeno \
                        and not _texto_suelto_despues(instrucciones, j):
                    conservar = _bloque_a_conservar(bloque)
                if conservar is not None:
                    res.bloques_quitados += 1
                    salida.extend(conservar)
                else:
                    if invisibles and visibles:
                        res.bloques_mixtos += 1
                    elif invisibles:
                        res.bloques_ajenos += 1
                    salida.extend(bloque)
                i = j + 1
                continue
            if op == "q":
                pila.append(tr)
            elif op == "Q":
                if pila:
                    tr = pila.pop()
            elif op == "Tr":
                m = _modo(ins)
                if m is None:
                    raise ValueError("Tr sin operando numérico")
                tr = m
            elif op == "Do":
                obj = _xobjeto(recursos, _nombre_do(ins))
                if obj is not None and _form_solo_invisible(obj, tr, recursos, "pagina", 1, ctx):
                    res.forms_quitados += 1
                    i += 1
                    continue
            salida.append(ins)
            i += 1
        if not res.cambio:
            return res
        datos = pikepdf.unparse_content_stream(salida)
        if imagenes:
            # la salida se relee con el mismo léxico y con QPDF: mismas imágenes, mismos bytes
            nuevas: list = []
            if _instrucciones(pdf, [Stream(pdf, datos)], _Presupuesto(), recursos,
                              nuevas) is None or nuevas != imagenes:
                raise ValueError("la salida no lee igual las imágenes en línea")
    except (_Excede, pikepdf.PdfError, RuntimeError, TypeError, ValueError, AttributeError) as exc:
        _log.warning("capa vieja: no se pudo limpiar (%s): se deja la página como está",
                     exc.__class__.__name__ if isinstance(exc, _Excede) else exc)
        return ResultadoLimpieza(ilegible=True)
    pagina_pdf.obj.Contents = Stream(pdf, datos)
    return res

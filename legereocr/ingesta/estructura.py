"""Medición acotada de los flujos de ESTRUCTURA de un PDF (``/ObjStm`` y ``/XRef``) antes de abrirlo.

pdfium y QPDF inflan ENTERO, sin tope propio, el flujo de referencias cruzadas (al abrir) y el flujo de
objetos que contiene cualquier objeto que resuelven (el catálogo, ya al abrir). Flate llega a ~1000:1 y
una cadena ``[/FlateDecode /FlateDecode]`` multiplica: 1 MB de archivo (o 2.5 KB con la cadena) con 1 GB de
relleno cuesta 2.3 GB y 4 s solo en ``pikepdf.open`` y 2.0 GB en abrir con pdfium. Ninguna de las dos
librerías expone un tope del tamaño decodificado, así que la medición no puede apoyarse en ellas: lee el
archivo como bytes (``mmap``, sin copiarlo) y nunca entrega nada a un parser en C.

Qué se mide. Toda clave ``/First`` o ``/W`` y todo nombre ``/ObjStm`` o ``/XRef`` del archivo (con o sin
escapes ``#xx``) que esté en el primer nivel de un diccionario seguido de ``stream``: ahí están todos los
flujos de objetos (pdfium y QPDF exigen ``/N`` y ``/First``; QPDF los infla aunque ``/Type`` no diga
``/ObjStm``) y todos los de referencias cruzadas (``/W``), los que cita la xref y los que encuentra una
reconstrucción. De cada uno se recupera el diccionario y se infla con ``zlib`` por trozos hasta el tope.
Solo se admite sin filtro o un ``/FlateDecode``: otra cadena no se puede medir sin implementar sus
decodificadores y ningún PDF real la usa en estos flujos (medido). Con el documento cifrado los datos de un
/ObjStm no se pueden inflar sin descifrar (no hay biblioteca de cifrado en las dependencias) y la cota de Flate
(1032 × bytes crudos) rechazaría PDF cifrados legítimos desde ~65 KB crudos: quedan SIN MEDIR (se cuentan en
``cifrados_sin_medir``; residuo documentado en SEGURIDAD.md §4). El /XRef nunca va cifrado: se mide siempre.

El total del documento no puede pasar de ``limites.max_estructura()`` (``LEGERE_MAX_ESTRUCTURA``); si pasa,
o la estructura no se puede medir (filtro no admitido, diccionario irrecuperable, presupuesto de análisis
agotado), ``SeguridadError`` ANTES de abrir el documento.
"""
from __future__ import annotations

import mmap
import os
import re
import threading
import zlib
from collections import OrderedDict
from pathlib import Path

_BLANCO = b"\x00\t\n\x0c\r "
_FIN_NOMBRE = rb"(?=[\x00\t\n\x0c\r ()<>\[\]{}/%]|\Z)"


def _patron_nombre(nombre: str) -> bytes:
    """Regex de un nombre PDF con cualquier carácter escrito como ``#xx`` (pdfium y QPDF los decodifican)."""
    partes = []
    for c in nombre:
        alto, bajo = "%02x" % ord(c)
        partes.append(b"(?:%s|#[%s%s][%s%s])" % (re.escape(c).encode(), alto.encode(), alto.upper().encode(),
                                                 bajo.encode(), bajo.upper().encode()))
    return b"/" + b"".join(partes) + _FIN_NOMBRE


_RE_MARCAS = re.compile(b"|".join(_patron_nombre(n) for n in ("First", "W", "ObjStm", "XRef")))
_RE_CIFRADO = re.compile(_patron_nombre("Encrypt"))
_RE_TOKEN = re.compile(
    # Blancos y comentarios, atómicos (un lookahead que captura + su referencia equivale a un cuantificador
    # posesivo, que Python no tiene antes de 3.11): sin retroceso exponencial ante rachas de blancos o de «%».
    rb"(?=((?:[\x00\t\n\x0c\r ]+|%[^\r\n]*)*))\1"
    rb"(?P<tok><<|>>|\[|\]|\{|\}|\(|<[0-9A-Fa-f\x00\t\n\x0c\r ]*>|/[^\x00\t\n\x0c\r ()<>\[\]{}/%]*"
    rb"|[^\x00\t\n\x0c\r ()<>\[\]{}/%]+)")
_RE_ESCAPE = re.compile(rb"#([0-9A-Fa-f]{2})")

_TROZO = 1 << 20
_MAX_TOKENS_DICCIONARIO = 100_000
_MAX_INTENTOS_INICIO = 32
_VENTANA_INICIO = 1 << 20
_TOKENS_POR_BYTE = 1             # presupuesto de análisis: tokens por byte del archivo (piso abajo)
_PISO_TOKENS = 2_000_000


class _NoMedible(Exception):
    """La estructura no se puede medir sin un parser completo: se trata como hostil."""


class _Presupuesto:
    __slots__ = ("tokens",)

    def __init__(self, tokens: int):
        self.tokens = tokens

    def gastar(self) -> None:
        self.tokens -= 1
        if self.tokens < 0:
            raise _NoMedible("presupuesto de análisis agotado")


def _nombre(token: bytes) -> bytes:
    return _RE_ESCAPE.sub(lambda m: bytes([int(m.group(1), 16)]), token)


_RE_PARENTESIS = re.compile(rb"[()\\]")
_BYTES_POR_TOKEN = 64            # una cadena larga gasta presupuesto por los bytes que recorre


def _cadena(buf, pos: int, presupuesto: _Presupuesto) -> int:
    """Salta una cadena literal ``(...)`` (paréntesis anidados y escapes) saltando con una regex entre
    paréntesis y barras (un bucle por byte en Python tardaba 1.4 s en 20 MB de datos binarios)."""
    nivel, i, inicio = 1, pos, pos
    try:
        while True:
            presupuesto.gastar()      # cada paréntesis es una vuelta en Python: «((((…» no puede ser cuadrático
            m = _RE_PARENTESIS.search(buf, i)
            if m is None:
                raise _NoMedible("cadena sin cerrar")
            c, i = m.group(), m.end()
            if c == b"\\":
                i += 1                # escapa el siguiente
            elif c == b"(":
                nivel += 1
            else:
                nivel -= 1
                if nivel == 0:
                    return i
    finally:
        presupuesto.tokens -= (i - inicio) // _BYTES_POR_TOKEN


class _Lector:
    """Tokenizador mínimo sobre el archivo (bytes o mmap), con un presupuesto global de tokens."""

    def __init__(self, buf, presupuesto: _Presupuesto):
        self.buf, self.fin, self.p = buf, len(buf), presupuesto

    def token(self, pos: int) -> tuple[bytes | None, int, int]:
        """(token, inicio, fin). ``(`` se devuelve como token completo de cadena (``b"("``)."""
        self.p.gastar()
        m = _RE_TOKEN.match(self.buf, pos)
        if m is None or m.group("tok") is None:
            return None, pos, pos
        tok, ini, fin = m.group("tok"), m.start("tok"), m.end("tok")
        if tok == b"(":
            fin = _cadena(self.buf, fin, self.p)
        return tok, ini, fin

    def objeto(self, pos: int, tokens: list) -> tuple[object, int]:
        """Un objeto directo desde ``pos``: dict, lista, nombre (bytes con ``/``), entero o ref."""
        tok, _, fin = self.token(pos)
        tokens[0] += 1
        if tokens[0] > _MAX_TOKENS_DICCIONARIO:
            raise _NoMedible("diccionario desmesurado")
        if tok is None:
            raise _NoMedible("fin inesperado")
        if tok == b"<<":
            d, pos = {}, fin
            while True:
                tok, ini, fin = self.token(pos)
                if tok == b">>":
                    return d, fin
                if tok is None or not tok.startswith(b"/"):
                    raise _NoMedible("clave inválida")
                valor, pos = self.objeto(fin, tokens)
                d[_nombre(tok)] = valor
        if tok == b"[":
            lista, pos = [], fin
            while True:
                tok, ini, fin = self.token(pos)
                if tok == b"]":
                    return lista, fin
                if tok is None:
                    raise _NoMedible("arreglo sin cerrar")
                valor, pos = self.objeto(ini, tokens)
                lista.append(valor)
        if tok in (b">>", b"]", b"{", b"}", b")"):
            raise _NoMedible("delimitador fuera de lugar")
        if tok.startswith(b"/"):
            return _nombre(tok), fin
        if tok.isdigit():                       # entero o referencia "N G R"
            t2, _, f2 = self.token(fin)
            if t2 is not None and t2.isdigit():
                t3, _, f3 = self.token(f2)
                if t3 == b"R":
                    return ("ref", int(tok), int(t2)), f3
            return int(tok), fin
        return tok, fin

    def tras_diccionario(self, pos: int) -> int | None:
        """Desde DENTRO de un diccionario: recorre objetos hasta su ``>>``. Si sigue ``stream``, el inicio
        de los datos; si no, None."""
        tokens = [0]
        while True:
            tok, ini, fin = self.token(pos)
            if tok == b">>":
                break
            if tok is None:
                return None
            _, pos = self.objeto(ini, tokens)
        return self.tras_cierre(fin)

    def tras_cierre(self, fin: int) -> int | None:
        """Tras el ``>>`` de un diccionario: el inicio de los datos si sigue ``stream`` (sin los blancos:
        ningún flujo zlib empieza por uno); si no, None."""
        tok, _, fin = self.token(fin)
        if tok != b"stream":
            return None
        while fin < self.fin and self.buf[fin] in _BLANCO:
            fin += 1
        return fin


def _diccionario_de(lector: _Lector, marca: int, datos: int) -> dict:
    """Recupera el diccionario del flujo cuyos datos empiezan en ``datos`` y que contiene ``marca``: prueba
    los ``<<`` anteriores (el más cercano puede ser un diccionario anidado o estar dentro de una cadena)."""
    buf, pos, piso = lector.buf, marca, max(0, marca - _VENTANA_INICIO)
    for _ in range(_MAX_INTENTOS_INICIO):
        pos = buf.rfind(b"<<", piso, pos)
        if pos < 0:
            break
        try:
            d, fin = lector.objeto(pos, [0])
            if isinstance(d, dict) and lector.tras_cierre(fin) == datos:
                return d
        except _NoMedible as exc:
            if "presupuesto" in str(exc):
                raise
    raise _NoMedible("diccionario de un flujo de estructura irrecuperable")


def _filtros(d: dict) -> list:
    f = d.get(b"/Filter")
    if f is None:
        return []
    if isinstance(f, bytes):
        return [f]
    if isinstance(f, list) and all(isinstance(x, bytes) for x in f):
        return f
    raise _NoMedible("filtro indirecto o inválido en un flujo de estructura")


def _crudos(lector: _Lector, d: dict, datos: int) -> int:
    largo = d.get(b"/Length")
    if isinstance(largo, int) and 0 <= largo <= lector.fin - datos:
        return largo
    fin = lector.buf.find(b"endstream", datos)
    return (lector.fin if fin < 0 else fin) - datos


def _inflado(buf, datos: int, restante: int) -> int | None:
    """Bytes que produce Flate desde ``datos`` hasta el fin del flujo zlib (o al pasar ``restante``). Sin
    acotar por ``/Length``: con un ``/Length`` falso pdfium busca ``endstream``, y zlib se detiene solo en
    su fin, así que esto es una cota superior de lo que inflan. None si no arranca (cifrado o no-zlib)."""
    fin = len(buf)
    d = zlib.decompressobj()
    total, pos = 0, datos
    entrada = b""
    try:
        while not d.eof:
            if not entrada:
                if pos >= fin:
                    break
                entrada = buf[pos:min(pos + _TROZO, fin)]
                pos += len(entrada)
            salida = d.decompress(entrada, _TROZO)
            entrada = d.unconsumed_tail
            total += len(salida)
            if total > restante:
                return total
            if not salida and not entrada and pos >= fin:
                break
    except zlib.error:
        pass                            # pdfium y QPDF tampoco pasan de un error de zlib
    return total if total or d.eof else None


def medir(fuente, tope: int) -> dict:
    """Mide los flujos de estructura de ``fuente`` (ruta o bytes). No lanza por el tope: lo reporta.

    Devuelve ``{"flujos", "inflado", "max_flujo", "max_razon", "filtros", "cifrado", "tokens", "excede",
    "error"}``. ``excede`` se activa al pasar ``tope`` (0 = sin tope) y corta la medición.
    """
    if isinstance(fuente, (bytes, bytearray, memoryview)):
        return _medir_buf(bytes(fuente), tope)
    with open(fuente, "rb") as archivo:
        if os.fstat(archivo.fileno()).st_size == 0:
            return _medir_buf(b"", tope)
        with mmap.mmap(archivo.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            return _medir_buf(buf, tope)


def _medir_buf(buf, tope: int) -> dict:
    res = {"flujos": 0, "inflado": 0, "max_flujo": 0, "max_razon": 0.0, "filtros": set(),
           "cifrado": False, "cifrados_sin_medir": 0, "tokens": 0, "excede": False, "error": None}
    presupuesto = _Presupuesto(max(_PISO_TOKENS, _TOKENS_POR_BYTE * len(buf)))
    inicial = presupuesto.tokens
    lector = _Lector(buf, presupuesto)
    cifrado = _RE_CIFRADO.search(buf) is not None
    res["cifrado"] = cifrado
    restante = tope if tope > 0 else 1 << 62
    hasta, vistos = -1, set()
    try:
        for m in _RE_MARCAS.finditer(buf):
            if m.start() < hasta:
                continue
            try:
                datos = lector.tras_diccionario(m.end())
            except _NoMedible as exc:
                if "presupuesto" in str(exc):
                    raise
                datos = None
            if datos is None or datos in vistos:
                hasta = m.end()
                continue
            vistos.add(datos)
            hasta = datos
            d = _diccionario_de(lector, m.start(), datos)
            filtros = _filtros(d)
            crudos = _crudos(lector, d, datos)
            res["filtros"].add(b" ".join(filtros).decode("latin-1") or "-")
            if not filtros:
                inflado = crudos
            elif len(filtros) == 1 and filtros[0] in (b"/FlateDecode", b"/Fl"):
                inflado = _inflado(buf, datos, restante)
                if inflado is None:             # no es zlib: o está cifrado (sin medir) o nadie lo infla
                    inflado = 0
                    if cifrado:
                        res["cifrados_sin_medir"] += 1
            else:
                raise _NoMedible("filtro no admitido en un flujo de estructura: "
                                 + " ".join(f.decode("latin-1") for f in filtros))
            res["flujos"] += 1
            res["inflado"] += inflado
            res["max_flujo"] = max(res["max_flujo"], inflado)
            if crudos > 0:
                res["max_razon"] = max(res["max_razon"], inflado / crudos)
            restante -= inflado
            if restante < 0:
                res["excede"] = True
                break
    except _NoMedible as exc:
        res["error"] = str(exc)
    res["tokens"] = inicial - presupuesto.tokens
    return res


# Veredicto por archivo (ruta, tamaño, mtime): la medición se hace UNA vez por documento aunque se abra
# muchas veces (ventanas, cargadores perezosos, medición QPDF, firmas).
_CACHE: OrderedDict = OrderedDict()
_CACHE_MAX = 16
_CANDADO = threading.Lock()


def inflado_medido(ruta: str | Path) -> int | None:
    """Σ inflado de los flujos de estructura de ``ruta`` si ya se midió (caché de ``verificar``), sin medir."""
    try:
        ruta = Path(ruta)
        st = ruta.stat()
        prefijo = (str(ruta.resolve()), st.st_size, st.st_mtime_ns)
    except OSError:
        return None
    with _CANDADO:
        for clave, (_error, inflado) in reversed(_CACHE.items()):
            if clave[:3] == prefijo:
                return inflado
    return None


def verificar(ruta: str | Path) -> None:
    """``SeguridadError`` si los flujos de estructura de ``ruta`` inflan más que el tope o no se pueden
    medir. Barato si ya se midió (caché por ruta, tamaño y mtime)."""
    from .. import limites
    tope = limites.max_estructura()
    if tope == 0:
        return
    ruta = Path(ruta)
    try:
        st = ruta.stat()
    except OSError:
        return                          # quien abra el archivo dará el IngestaError de siempre
    clave = (str(ruta.resolve()), st.st_size, st.st_mtime_ns, tope)
    with _CANDADO:
        if clave in _CACHE:
            _CACHE.move_to_end(clave)
            error = _CACHE[clave][0]
            if error:
                raise limites.SeguridadError(error)
            return
    try:
        res = medir(ruta, tope)
    except (OSError, ValueError):
        return
    error = None
    if res["excede"]:
        error = (f"PDF '{ruta}': sus flujos de estructura (/ObjStm, /XRef) inflan más de {tope} bytes "
                 f"({limites.VAR_MAX_ESTRUCTURA}); se rechaza antes de abrirlo")
    elif res["error"]:
        error = (f"PDF '{ruta}': estructura no medible ({res['error']}); se rechaza antes de abrirlo "
                 f"({limites.VAR_MAX_ESTRUCTURA}=0 desactiva la verificación)")
    with _CANDADO:
        _CACHE[clave] = (error, res["inflado"])
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    if error:
        raise limites.SeguridadError(error)

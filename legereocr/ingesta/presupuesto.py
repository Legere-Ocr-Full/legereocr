"""Presupuesto del contenido de una página PDF, medido con QPDF ANTES de que pdfium la abra.

pdfium analiza el flujo de contenido al cargar la página (``doc[indice]``) y lo vuelve a
recorrer al dibujarla: el costo es lineal en los bytes DESCOMPRIMIDOS (~1 s por MB, medido),
y un PDF de 1.3 KB con ``[/FlateDecode /FlateDecode]`` declara 240 MB. Peor aún, cada ``Do``
de un Form XObject vuelve a analizar el formulario: tres niveles de 100 invocaciones son un
millón de análisis y pasaron de 4 GB al cargar UNA página de 2.5 KB.

Aquí se mide, sin pdfium y sin descomprimir más allá del tope, el TRABAJO de la página:
bytes descomprimidos de su contenido, más cada invocación de formulario con su propio
trabajo (expandido) y un costo fijo, más los flujos auxiliares que pdfium analiza al dibujar
(glifos Type3, patrones de mosaico, grupos de máscara suave, apariencias de anotaciones),
cada uno una vez. La descompresión es incremental (``zlib`` con ``max_length``): un flujo
que se pasa del tope se corta en cuanto se pasa, sin materializarlo.

Dos topes (``limites``): el trabajo de una página (``LEGERE_MAX_CONTENIDO_PAGINA``) y el del
documento, que no puede pasar de ``LEGERE_MAX_RAZON_CONTENIDO`` veces el tamaño del archivo
(con el tope de una página como piso). Así el costo queda proporcional a la entrada aunque
miles de páginas compartan el mismo flujo.
"""

from __future__ import annotations

import base64
import binascii
import re
import zlib
from collections import Counter

# Costo fijo de cada invocación de formulario, en bytes equivalentes: pdfium crea un
# objeto con su propio árbol por invocación (medido: ~4 KB de RAM por formulario hoja).
COSTO_INVOCACION = 1024
# Profundidad máxima de formularios anidados que se sigue (pdfium corta antes).
_PROFUNDIDAD_MAX = 64
# Tope de evaluaciones distintas de forma/Type3 por documento: una forma sin /Resources
# se mide una vez POR CONTEXTO de recursos (ver ``_forma``), así que el número de
# evaluaciones ya no lo acota el de objetos. Un grafo que lo pase es patológico y se
# rechaza (muy por encima de cualquier documento legítimo; corpus real: decenas por página).
_MAX_EVALUACIONES = 50_000
_TROZO = 1 << 20
# Baldosas de un patrón de mosaico que pdfium puede repetir al pintar UNA página: el costo es proporcional a
# área de la página / (XStep·YStep) (medido: paso 0.125 pt = 31 M de baldosas = 5 s; un paso de 0.001 pt no termina
# en minutos con un PDF de 832 bytes). Un mosaico legítimo (trama de 1 a 10 pt) queda ~100 veces por debajo.
_MAX_BALDOSAS = 16_000_000

_BLANCO = rb"\x00\t\n\x0c\r "
_DELIM = rb"()<>\[\]{}/%"
_NOMBRE = rb"/([^" + _BLANCO + _DELIM + rb"]*)"
_SEP = rb"(?:[" + _BLANCO + rb"]|%[^\r\n]*)+"
_FIN = rb"(?![^" + _BLANCO + _DELIM + rb"])"
# ``/Nombre Do|gs|scn|SCN`` y ``/Nombre <tamaño> Tf``; un falso positivo (dentro de una
# cadena) solo sobrecuenta, nunca deja trabajo sin contar.
_RE_OPERADOR = re.compile(_NOMBRE + _SEP + rb"(Do|gs|scn|SCN)" + _FIN)
_RE_TF = re.compile(_NOMBRE + _SEP + rb"[-+0-9.]+" + _SEP + rb"Tf" + _FIN)
_RE_ESCAPE = re.compile(rb"#([0-9A-Fa-f]{2})")


class Excede(Exception):
    """El trabajo medido pasó del tope (no hace falta seguir midiendo)."""


class NoMedible(Exception):
    """Un flujo usa un filtro o parámetros que no se pueden medir sin decodificarlo entero."""


def _nombres(valor) -> list[str]:
    from pikepdf import Array, Name
    if isinstance(valor, Name):
        return [str(valor)]
    if isinstance(valor, Array):
        return [str(v) for v in valor if isinstance(v, Name)]
    return []


def _inflar(datos: bytes, tope: int) -> bytes:
    """Flate incremental: corta con ``Excede`` en cuanto la salida pasa de ``tope``."""
    d = zlib.decompressobj()
    salida = bytearray()
    entrada = memoryview(datos)
    pos = 0
    pendiente = b""
    try:
        while True:
            if pendiente:
                trozo = d.decompress(pendiente, _TROZO)
            elif pos < len(entrada):
                trozo = d.decompress(entrada[pos:pos + _TROZO], _TROZO)
                pos += _TROZO
            else:
                break
            pendiente = d.unconsumed_tail
            salida += trozo
            if len(salida) > tope:
                raise Excede
            if d.eof:
                break
    except zlib.error:
        pass                    # pdfium también se queda con lo que alcanzó a decodificar
    return bytes(salida)


def _ascii_hex(datos: bytes) -> bytes:
    limpio = re.sub(rb"[" + _BLANCO + rb"]", b"", datos.split(b">", 1)[0])
    limpio = re.sub(rb"[^0-9A-Fa-f]", b"", limpio)
    if len(limpio) % 2:
        limpio += b"0"
    return binascii.unhexlify(limpio)


def _ascii85(datos: bytes, tope: int) -> bytes:
    cuerpo = datos.split(b"~>", 1)[0]
    if cuerpo.lstrip().startswith(b"<~"):
        cuerpo = cuerpo.lstrip()[2:]
    if 4 * cuerpo.count(b"z") + len(cuerpo) > 4 * tope:
        raise Excede
    try:
        return base64.a85decode(cuerpo, adobe=False, ignorechars=b" \t\n\r\x0b\x0c\x00")
    except ValueError as exc:
        raise NoMedible("ASCII85 inválido") from exc


def _run_length(datos: bytes, tope: int) -> bytes:
    salida = bytearray()
    i, n = 0, len(datos)
    while i < n:
        largo = datos[i]
        if largo == 128:
            break
        if largo < 128:
            salida += datos[i + 1:i + 2 + largo]
            i += 2 + largo
        else:
            salida += datos[i + 1:i + 2] * (257 - largo)
            i += 2
        if len(salida) > tope:
            raise Excede
    return bytes(salida)


def _lzw(datos: bytes, tope: int, cambio_temprano: int = 1) -> bytes:
    """LZW de PDF (códigos de 9 a 12 bits, MSB primero) con tope de salida."""
    tabla = [bytes([i]) for i in range(256)] + [b"", b""]
    salida = bytearray()
    ancho, acumulado, bits, previo = 9, 0, 0, None
    for byte in datos:
        acumulado = (acumulado << 8) | byte
        bits += 8
        while bits >= ancho:
            bits -= ancho
            codigo = (acumulado >> bits) & ((1 << ancho) - 1)
            acumulado &= (1 << bits) - 1
            if codigo == 256:
                tabla, ancho, previo = tabla[:258], 9, None
                continue
            if codigo == 257:
                return bytes(salida)
            if codigo < len(tabla):
                entrada = tabla[codigo]
                if previo is not None and len(tabla) < 4096:
                    tabla.append(previo + entrada[:1])
            elif previo is not None and codigo == len(tabla):
                entrada = previo + previo[:1]
                tabla.append(entrada)
            else:
                return bytes(salida)
            salida += entrada
            if len(salida) > tope:
                raise Excede
            previo = entrada
            if len(tabla) + cambio_temprano >= (1 << ancho) and ancho < 12:
                ancho += 1
    return bytes(salida)


class Medidor:
    """Mide el trabajo de las páginas de UN documento abierto con pikepdf.

    ``tope`` es el máximo por página; los formularios y flujos auxiliares ya medidos se
    recuerdan por objeto (su trabajo no depende de quién los invoque).
    """

    def __init__(self, tope: int):
        self.tope = tope
        self._formas: dict = {}
        self._en_curso: set = set()
        self._evaluaciones = 0
        self._area_pagina = 14400.0 * 14400.0         # cota hasta que ``pagina`` lea la MediaBox

    # -------------------------------------------------------------- decodificación
    def decodificar(self, flujo) -> bytes:
        from pikepdf import Array, Dictionary
        filtros = _nombres(flujo.get("/Filter"))
        parametros = flujo.get("/DecodeParms")
        lista = ([parametros] if isinstance(parametros, Dictionary)
                 else list(parametros) if isinstance(parametros, Array) else [])
        con_predictor = any(isinstance(p, Dictionary) and _predictor(p) for p in lista)
        datos = flujo.read_raw_bytes()
        for filtro in filtros:
            if filtro in ("/FlateDecode", "/Fl"):
                datos = _inflar(datos, self.tope)
            elif filtro in ("/ASCIIHexDecode", "/AHx"):
                datos = _ascii_hex(datos)
            elif filtro in ("/ASCII85Decode", "/A85"):
                datos = _ascii85(datos, self.tope)
            elif filtro in ("/RunLengthDecode", "/RL"):
                datos = _run_length(datos, self.tope)
            elif filtro in ("/LZWDecode", "/LZW"):
                datos = _lzw(datos, self.tope)
            else:
                # DCT, JPX, JBIG2, CCITT o Crypt en un flujo de contenido: pdfium no lo
                # interpreta como operadores; se cuenta su tamaño crudo
                return datos
            if len(datos) > self.tope:
                raise Excede
        if con_predictor:
            # con predictor el texto de los operadores no se ve sin deshacerlo: QPDF lo
            # decodifica entero, ya sabiendo que su tamaño cabe en el tope
            try:
                datos = flujo.read_bytes()
            except Exception as exc:
                raise NoMedible("flujo de contenido con predictor ilegible") from exc
            if len(datos) > self.tope:
                raise Excede
        return datos

    # -------------------------------------------------------------------- trabajo
    def pagina(self, pagina, recursos, con_anotaciones: bool = True) -> int:
        """Trabajo de la página (``pikepdf.Page.obj``) con sus recursos heredados.

        ``con_anotaciones=False``: la ingesta las ignora (no las dibuja) y no se recorren.
        """
        from pikepdf import Array, Dictionary, Stream
        contenido = pagina.get("/Contents")
        flujos = ([contenido] if isinstance(contenido, Stream)
                  else [c for c in contenido if isinstance(c, Stream)]
                  if isinstance(contenido, Array) else [])
        ctx = self._clave(pagina)                      # identidad del portador de los recursos
        self._area_pagina = _area_de_pagina(pagina)
        total = self._flujos(flujos, recursos, 0, ctx)
        anotaciones = pagina.get("/Annots") if con_anotaciones else None
        for anotacion in (list(anotaciones) if isinstance(anotaciones, Array) else []):
            apariencia = anotacion.get("/AP") if isinstance(anotacion, Dictionary) else None
            normal = apariencia.get("/N") if isinstance(apariencia, Dictionary) else None
            for flujo in ([normal] if isinstance(normal, Stream)
                          else list(normal.values()) if isinstance(normal, Dictionary) else []):
                if isinstance(flujo, Stream):
                    total = self._sumar(total, self._forma(flujo, recursos, ctx, 1))
        return total

    def _sumar(self, total: int, extra: int, veces: int = 1) -> int:
        total += veces * extra
        if total > self.tope:
            raise Excede
        return total

    def _flujos(self, flujos: list, recursos, profundidad: int, ctx) -> int:
        from pikepdf import Dictionary, Name, Stream
        partes = []
        largo = 0
        for flujo in flujos:
            datos = self.decodificar(flujo)
            largo += len(datos) + 1
            if largo > self.tope:
                raise Excede
            partes.append(datos)
        datos = b"\n".join(partes)
        del partes
        total = len(datos)
        usados = Counter((m.group(2), _nombre(m.group(1))) for m in _RE_OPERADOR.finditer(datos))
        fuentes = {_nombre(m.group(1)) for m in _RE_TF.finditer(datos)}
        del datos
        if not isinstance(recursos, Dictionary):
            return total

        def recurso(categoria: str, nombre: str):
            grupo = recursos.get(categoria)
            if not isinstance(grupo, Dictionary):
                return None
            try:
                return grupo.get(Name(nombre))
            except Exception:
                return None

        for (operador, nombre), veces in usados.items():
            if operador == b"Do":
                x = recurso("/XObject", nombre)
                if isinstance(x, Stream) and x.get("/Subtype") == Name.Form:
                    trabajo = self._forma(x, recursos, ctx, profundidad + 1)
                    total = self._sumar(total, trabajo + COSTO_INVOCACION, veces)
            elif operador == b"gs":
                estado = recurso("/ExtGState", nombre)
                mascara = estado.get("/SMask") if isinstance(estado, Dictionary) else None
                grupo = mascara.get("/G") if isinstance(mascara, Dictionary) else None
                if isinstance(grupo, Stream):
                    total = self._sumar(total, self._forma(grupo, recursos, ctx, profundidad + 1))
            else:
                patron = recurso("/Pattern", nombre)
                if isinstance(patron, Stream):        # de mosaico (los de sombreado no tienen contenido)
                    if _baldosas(patron, self._area_pagina) > _MAX_BALDOSAS:
                        raise Excede
                    total = self._sumar(total, self._forma(patron, recursos, ctx, profundidad + 1))
        for nombre in fuentes:
            fuente = recurso("/Font", nombre)
            if isinstance(fuente, Dictionary) and fuente.get("/Subtype") == Name.Type3:
                total = self._sumar(total, self._type3(fuente, recursos, ctx, profundidad + 1))
        return total

    def _clave(self, objeto):
        clave = objeto.objgen
        return clave if clave != (0, 0) else ("directo", id(objeto))

    def _nueva_evaluacion(self) -> None:
        self._evaluaciones += 1
        if self._evaluaciones > _MAX_EVALUACIONES:
            raise Excede                               # grafo de formas patológico

    def _forma(self, flujo, recursos_padre, ctx_padre, profundidad: int) -> int:
        # Una forma SIN /Resources propios resuelve sus nombres (``Do``, ``gs``, ``Tf``…)
        # contra los recursos del INVOCADOR: su costo NO es intrínseco al objeto, así que la
        # memoria se indexa por (objeto, contexto). Memoizar solo por objeto deja que una
        # primera invocación barata esconda una bomba tras un segundo invocador (A2 re-ataque).
        # El contexto es la clave ESTABLE del portador de los recursos (página o forma con
        # ``/Resources`` propios), no el ``id()`` del dict heredado: pikepdf entrega envoltorios
        # efímeros cuyo ``id()`` se reutiliza tras el GC y haría colisionar dos contextos.
        propios = flujo.get("/Resources")
        hereda = propios is None
        base = self._clave(flujo)
        clave = base if not hereda else base + ("@", ctx_padre)
        if clave in self._formas:
            return self._formas[clave]
        if clave in self._en_curso or profundidad > _PROFUNDIDAD_MAX:
            return 0                                   # pdfium corta la recursión
        self._nueva_evaluacion()
        self._en_curso.add(clave)
        try:
            recursos = recursos_padre if hereda else propios
            ctx = ctx_padre if hereda else base        # la forma con recursos propios es el portador
            trabajo = self._flujos([flujo], recursos, profundidad, ctx)
        finally:
            self._en_curso.discard(clave)
        self._formas[clave] = trabajo
        return trabajo

    def _type3(self, fuente, recursos_padre, ctx_padre, profundidad: int) -> int:
        from pikepdf import Dictionary, Stream
        propios = fuente.get("/Resources")
        hereda = propios is None
        base = ("type3",) + tuple(self._clave(fuente))
        clave = base if not hereda else base + ("@", ctx_padre)
        if clave in self._formas:
            return self._formas[clave]
        if clave in self._en_curso:
            return 0
        self._nueva_evaluacion()
        self._en_curso.add(clave)
        try:
            recursos = recursos_padre if hereda else propios
            ctx = ctx_padre if hereda else tuple(self._clave(fuente))
            glifos = fuente.get("/CharProcs")
            total = 0
            for glifo in (list(glifos.values()) if isinstance(glifos, Dictionary) else []):
                if isinstance(glifo, Stream):
                    total = self._sumar(total, self._forma(glifo, recursos, ctx, profundidad + 1))
        finally:
            self._en_curso.discard(clave)
        self._formas[clave] = total
        return total


def _area_de_pagina(pagina) -> float:
    """Área en puntos de la MediaBox (heredada); si no se lee, la cota máxima de pdfium (200 pulgadas por lado)."""
    try:
        import pikepdf
        caja = [float(v) for v in pikepdf.Page(pagina).mediabox]
        area = abs((caja[2] - caja[0]) * (caja[3] - caja[1]))
        if area == area and 0 < area < 14400.0 * 14400.0:      # descarta NaN
            return area
    except Exception:
        pass
    return 14400.0 * 14400.0


def _baldosas(patron, area: float) -> float:
    """Cuántas baldosas pinta un patrón de mosaico sobre ``area`` (0 si no se puede saber)."""
    try:
        if int(patron.get("/PatternType", 1)) != 1:
            return 0.0
        caja = [float(v) for v in patron.get("/BBox", [])]
        paso_x = abs(float(patron.get("/XStep", 0))) or (abs(caja[2] - caja[0]) if len(caja) == 4 else 0.0)
        paso_y = abs(float(patron.get("/YStep", 0))) or (abs(caja[3] - caja[1]) if len(caja) == 4 else 0.0)
        m = [float(v) for v in patron.get("/Matrix", [1, 0, 0, 1, 0, 0])]
        escala = abs(m[0] * m[3] - m[1] * m[2])
        celda = paso_x * paso_y * escala
        return area / celda if celda > 0 else 0.0
    except Exception:
        return 0.0


def _predictor(parametros) -> bool:
    try:
        return int(parametros.get("/Predictor", 1)) > 1
    except Exception:
        return True                     # predictor ilegible: se decodifica con QPDF


def _nombre(crudo: bytes) -> str:
    """Nombre PDF de un operando (``#xx`` resuelto) como clave de pikepdf (``/Nombre``)."""
    return "/" + _RE_ESCAPE.sub(lambda m: bytes([int(m.group(1), 16)]), crudo).decode("latin-1")

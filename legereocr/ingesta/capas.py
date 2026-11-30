"""Contenido opcional (capas OCG/OCMD) apagado: texto que pdfium NO dibuja pero su capa de texto SÍ entrega.

pdfium decide la visibilidad de una capa al renderizar (``CPDF_OCContext``, uso «View»), pero ``FPDFText_*`` extrae
todos los objetos de texto: una capa apagada es un canal de inyección hacia el consumidor (LLM), igual que el texto en
modo 3/7. Aquí se reproduce con QPDF la semántica de ``CPDF_OCContext`` (``/Intent``, ``/Usage /View /ViewState``,
``/OCProperties`` con ``/Configs``, ``/D``, ``/BaseState``, ``/ON``, ``/OFF`` y ``/AS``; ``/OCMD`` con ``/P`` y
``/VE``) y, en pdfium, cada marca ``/OC`` se identifica por su FIRMA: las claves de su diccionario y los valores
cadenas que expone ``FPDFPageObjMark_*`` (los nombres, como ``/Type`` o ``/P``, no se pueden leer). Ojo: un ``/OCMD`` oculta aunque el documento no tenga ``/OCProperties``.

Lo que no se puede decidir con certeza (firma desconocida o ambigua, una forma con ``/OC`` propio que contiene texto,
expresiones desmesuradas) no se adivina: ``CapaIndeterminada`` y la página se lee por OCR, que ve lo que se dibuja.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

_PROFUNDIDAD_VE = 32               # la de pdfium (GetOCGVE)
_MAX_PASOS = 100_000               # evaluaciones por ventana de QPDF (expresiones /VE compartidas: crecimiento exponencial)
_MAX_ENTRADAS = 100_000            # entradas de /Properties, /XObject y arreglos de la configuración que se examinan
_MAX_FORMAS = 1024                 # formas distintas alcanzables desde una página
_MAX_CLAVES = 64                   # claves de un diccionario /OC para su firma
_MAX_OBJETOS_PDFIUM = 500_000      # objetos que recorre el filtro en pdfium (formas anidadas)
# Nodos que pdfium recorre al evaluar UNA expresión /VE: GetOCGVE no memoriza, así que un arreglo compartido en n niveles
# cuesta 2^n (31 niveles = ~96 s de render por página). Una /VE legítima tiene unos pocos nodos.
_MAX_NODOS_VE = 4096
# Tipos de objeto de pdfium (FPDF_OBJECT_*): la firma usa los mismos códigos en los dos lados.
_BOOL, _NUMERO, _CADENA, _NOMBRE, _ARREGLO, _DICC, _NULO, _REFERENCIA = 1, 2, 3, 4, 5, 6, 8, 9

INDETERMINADO = "indeterminado"    # veredicto de página: no se pudo analizar con certeza
EXPLOSIVO = "explosivo"            # veredicto de página: una /VE que pdfium tardaría en evaluar sin cota (se rechaza)


class CapaIndeterminada(Exception):
    """La visibilidad del texto de la página no se puede decidir: la página va a OCR."""


class _Desborde(Exception):
    pass


class VeExplosiva(Exception):
    """Una expresión /VE alcanzable cuesta más de ``_MAX_NODOS_VE`` nodos en la evaluación sin memoria de pdfium."""


def _nodos_ve(expresion, profundidad: int, memo: dict) -> int:
    """Nodos que ``GetOCGVE`` de pdfium visita en ``expresion`` (sin memoria); se corta al pasar ``_MAX_NODOS_VE``."""
    from pikepdf import Array
    if not isinstance(expresion, Array) or profundidad > _PROFUNDIDAD_VE:
        return 1
    clave = (expresion.objgen, profundidad)
    if clave[0] != (0, 0) and clave in memo:
        return memo[clave]
    total = 1
    for k, x in enumerate(expresion):
        if k == 0:
            continue
        total += _nodos_ve(x, profundidad + 1, memo)
        if total > _MAX_NODOS_VE:
            break
    if clave[0] != (0, 0):
        memo[clave] = total
    return total


@dataclass(frozen=True)
class VeredictoCapas:
    """Contenido opcional de una página con algo apagado (o dudoso).

    ``firmas``: firma de cada diccionario /OC alcanzable → estados posibles (True visible, False oculto, None dudoso).
    ``forma_oculta``: alguna forma alcanzable trae un ``/OC`` propio apagado o dudoso (sus objetos no llevan marca).
    """
    firmas: dict
    forma_oculta: bool


def _texto(valor, defecto: str = "") -> str:
    """``GetByteStringFor`` de pdfium: nombres y cadenas dan su texto; lo demás, cadena vacía."""
    from pikepdf import Name, String
    if valor is None:
        return defecto
    if isinstance(valor, Name):
        return str(valor)[1:]
    if isinstance(valor, String):
        return bytes(valor).decode("latin-1")
    return ""


def _tiene_intencion(d, elemento: str, defecto: str) -> bool:
    """``HasIntent`` de pdfium."""
    from pikepdf import Array
    intencion = d.get("/Intent")
    if intencion is None:
        return elemento == defecto
    if isinstance(intencion, Array):
        return any(_texto(x) in ("All", elemento) for x in list(intencion)[:_MAX_ENTRADAS])
    return _texto(intencion) in ("All", elemento)


def _identidades(arreglo) -> set:
    """Objetos indirectos de un arreglo (pdfium compara por identidad: uno directo nunca coincide)."""
    from pikepdf import Array
    if not isinstance(arreglo, Array):
        return set()
    if len(arreglo) > _MAX_ENTRADAS:
        raise _Desborde
    return {x.objgen for x in arreglo if getattr(x, "objgen", (0, 0)) != (0, 0)}


def _codigo(valor) -> int:
    """Código FPDF_OBJECT_* que pdfium da al valor SIN resolver (una referencia es 9)."""
    from pikepdf import Array, Dictionary, Name, Stream, String
    if getattr(valor, "is_indirect", False) or isinstance(valor, Stream):
        return _REFERENCIA
    if isinstance(valor, bool):
        return _BOOL
    if valor is None:
        return _NULO
    if isinstance(valor, String):
        return _CADENA
    if isinstance(valor, Name):
        return _NOMBRE
    if isinstance(valor, Array):
        return _ARREGLO
    if isinstance(valor, Dictionary):
        return _DICC
    return _NUMERO


def firma_qpdf(d) -> tuple | None:
    """Firma de un diccionario /OC tal como la ve ``FPDFPageObjMark_*``; None si es desmesurado."""
    claves = list(d.keys())
    if len(claves) > _MAX_CLAVES:
        return None
    partes = []
    for clave in claves:
        nombre = str(clave)[1:]
        try:
            valor = d.get(clave)
        except Exception:
            return None
        codigo = _codigo(valor)
        # texto Unicode, como GetParamStringValue (PDFDocEncoding o UTF-16 con BOM); solo cadenas: pdfium no lee nombres
        dato = str(valor) if codigo == _CADENA else None
        partes.append((nombre, codigo, dato))
    return tuple(sorted(partes, key=lambda p: (p[0], p[1], p[2] or "")))


class EvaluadorCapas:
    """Visibilidad de un diccionario /OC con la semántica de ``CPDF_OCContext`` de pdfium (uso «View»).

    Devuelve True (visible), False (oculto) o None (no se sabe con certeza). Una instancia por apertura de QPDF.
    """

    def __init__(self, raiz):
        from pikepdf import Array, Dictionary
        self._memo: dict = {}
        self._memo_ve: dict = {}
        self._pasos = 0
        self._config = None
        self._ocgs: set = set()
        propiedades = raiz.get("/OCProperties") if isinstance(raiz, Dictionary) else None
        if not isinstance(propiedades, Dictionary) or not isinstance(propiedades.get("/OCGs"), Array):
            return                                   # GetConfig nulo: todo grupo es visible (salvo su /Usage)
        self._ocgs = _identidades(propiedades.get("/OCGs"))
        config = propiedades.get("/D")
        configs = propiedades.get("/Configs")
        if isinstance(configs, Array):
            for candidata in list(configs)[:_MAX_ENTRADAS]:
                if isinstance(candidata, Dictionary) and _tiene_intencion(candidata, "View", ""):
                    config = candidata
                    break
        if not isinstance(config, Dictionary):
            return
        self._config = config
        self._base = _texto(config.get("/BaseState"), "ON") != "OFF"
        self._on = _identidades(config.get("/ON"))
        self._off = _identidades(config.get("/OFF"))
        self._auto: list = []
        auto = config.get("/AS")
        if isinstance(auto, Array):
            if len(auto) > _MAX_ENTRADAS:
                raise _Desborde
            for uso in auto:
                if not isinstance(uso, Dictionary) or _texto(uso.get("/Event"), "View") != "View":
                    continue
                if not isinstance(uso.get("/OCGs"), Array):
                    continue
                vista = uso.get("/View")
                self._auto.append((_identidades(uso.get("/OCGs")), vista if isinstance(vista, Dictionary) else None))

    def _paso(self) -> None:
        self._pasos += 1
        if self._pasos > _MAX_PASOS:
            raise _Desborde

    def visible(self, d) -> bool | None:
        """``CheckOCGDictVisible``: un /OCG por su estado; cualquier otro /Type, como /OCMD."""
        from pikepdf import Dictionary, Stream
        if isinstance(d, Stream):
            return None
        if not isinstance(d, Dictionary):
            return True
        try:
            if _texto(d.get("/Type"), "OCG") == "OCG":
                return self._grupo(d)
            return self._membresia(d)
        except _Desborde:
            return None

    def _grupo(self, d) -> bool | None:
        """``GetOCGVisible`` / ``LoadOCGState``."""
        from pikepdf import Dictionary, Stream
        if isinstance(d, Stream):
            return None
        if not isinstance(d, Dictionary):
            return False
        clave = d.objgen
        if clave != (0, 0) and clave in self._memo:
            return self._memo[clave]
        self._paso()
        estado = self._estado_grupo(d)
        if clave != (0, 0):
            self._memo[clave] = estado
        return estado

    def _estado_grupo(self, d) -> bool | None:
        from pikepdf import Dictionary
        if not _tiene_intencion(d, "View", "View"):
            return True
        uso = d.get("/Usage")
        if isinstance(uso, Dictionary):
            vista = uso.get("/View")
            if isinstance(vista, Dictionary) and "/ViewState" in vista:
                return _texto(vista.get("/ViewState")) != "OFF"
        if self._config is None or d.objgen == (0, 0) or d.objgen not in self._ocgs:
            return True
        estado = self._base
        if d.objgen in self._on:
            estado = True
        if d.objgen in self._off:
            estado = False
        for grupos, vista in self._auto:
            if d.objgen in grupos and vista is not None:
                estado = _texto(vista.get("/ViewState")) != "OFF"
        return estado

    def _membresia(self, d) -> bool | None:
        """``LoadOCMDState``: /VE manda; si no, /OCGs con la política /P (AnyOn por defecto)."""
        from pikepdf import Array, Dictionary
        expresion = d.get("/VE")
        if expresion is not None:
            if isinstance(expresion, Array) and _nodos_ve(expresion, 0, self._memo_ve) > _MAX_NODOS_VE:
                raise VeExplosiva("expresión /VE de contenido opcional con crecimiento exponencial")
            return self._expresion(expresion, 0) if isinstance(expresion, Array) else None
        politica = _texto(d.get("/P"), "AnyOn")
        grupos = d.get("/OCGs")
        if grupos is None:
            return True
        if isinstance(grupos, Dictionary):
            return self._grupo(grupos)
        if not isinstance(grupos, Array):
            return True
        if len(grupos) > _MAX_ENTRADAS:
            raise _Desborde
        validos = 0
        for g in grupos:
            if not isinstance(g, Dictionary):
                continue
            validos += 1
            v = self._grupo(g)
            if v is None:
                return None
            if (politica == "AnyOn" and v) or (politica == "AnyOff" and not v):
                return True
            if (politica == "AllOn" and not v) or (politica == "AllOff" and v):
                return False
        return True if validos == 0 else politica in ("AllOn", "AllOff")

    def _expresion(self, expresion, profundidad: int) -> bool | None:
        """``GetOCGVE``: ``[/Not x]``, ``[/And …]``, ``[/Or …]``; más de 32 niveles u operador desconocido: oculto."""
        from pikepdf import Array, Dictionary
        self._paso()
        if profundidad > _PROFUNDIDAD_VE or len(expresion) == 0:
            return False
        if len(expresion) > _MAX_ENTRADAS:
            raise _Desborde
        operador = _texto(expresion[0])
        if operador == "Not":
            if len(expresion) < 2:
                return False
            x = expresion[1]
            v = (self._grupo(x) if isinstance(x, Dictionary) else
                 self._expresion(x, profundidad + 1) if isinstance(x, Array) else None if x is None else False)
            return None if v is None else not v
        if operador not in ("And", "Or"):
            return False
        resultado = None
        for x in list(expresion)[1:]:
            if x is None:
                return None                       # nulo: pdfium lo salta o lo cuenta como falso; no se adivina
            v = (self._grupo(x) if isinstance(x, Dictionary) else
                 self._expresion(x, profundidad + 1) if isinstance(x, Array) else False)
            if v is None:
                return None
            resultado = v if resultado is None else (resultado or v if operador == "Or" else resultado and v)
        return False if resultado is None else resultado


def analizar_pagina(propiedades, recursos, evaluador: EvaluadorCapas):
    """Veredicto de la página: None si nada de su contenido opcional está apagado, ``VeredictoCapas`` o ``INDETERMINADO``.

    ``propiedades``: el ``/Properties`` de la página SIN podar; ``recursos``: su ``/Resources`` (podado o no), desde el
    que se recorren las formas (cada una con su ``/OC`` y sus ``/Properties``).
    """
    from pikepdf import Dictionary, Name, Stream
    firmas: dict = {}
    forma_oculta = False
    entradas = formas = 0

    def anotar(props) -> None:
        nonlocal entradas
        if not isinstance(props, Dictionary):
            return
        for valor in props.values():
            entradas += 1
            if entradas > _MAX_ENTRADAS:
                raise _Desborde
            if isinstance(valor, (Dictionary, Stream)):
                firmas.setdefault(firma_qpdf(valor), set()).add(evaluador.visible(valor))

    try:
        anotar(propiedades)
        pila, vistas = [recursos], set()
        while pila:
            rec = pila.pop()
            if not isinstance(rec, Dictionary):
                continue
            xobjetos = rec.get("/XObject")
            for x in (xobjetos.values() if isinstance(xobjetos, Dictionary) else ()):
                entradas += 1
                if entradas > _MAX_ENTRADAS:
                    raise _Desborde
                if not isinstance(x, Stream) or x.get("/Subtype") != Name.Form or x.objgen in vistas:
                    continue
                vistas.add(x.objgen)
                formas += 1
                if formas > _MAX_FORMAS:
                    raise _Desborde
                if x.get("/OC") is not None and evaluador.visible(x.get("/OC")) is not True:
                    forma_oculta = True
                propios = x.get("/Resources")
                if isinstance(propios, Dictionary):
                    anotar(propios.get("/Properties"))
                    pila.append(propios)
    except _Desborde:
        return INDETERMINADO
    if not forma_oculta and all(estados == {True} for estados in firmas.values()):
        return None
    return VeredictoCapas(firmas={f: frozenset(e) for f, e in firmas.items()}, forma_oculta=forma_oculta)


# ----------------------------------------------------------------------------------------------- lado de pdfium

def _cadena_marca(funcion, *args) -> str:
    buf = (ctypes.c_ushort * 256)()
    largo = ctypes.c_ulong(0)
    if not funcion(*args, buf, ctypes.sizeof(buf), ctypes.byref(largo)):
        raise CapaIndeterminada("marca ilegible")
    n = min(largo.value, ctypes.sizeof(buf))
    return bytes(buf)[:n].decode("utf-16-le", "replace").rstrip("\0")


def _firma_marca(pdfium_c, marca) -> tuple:
    n = pdfium_c.FPDFPageObjMark_CountParams(marca)
    if n > _MAX_CLAVES:
        raise CapaIndeterminada("marca /OC desmesurada")
    partes = []
    for j in range(n):
        clave = _cadena_marca(pdfium_c.FPDFPageObjMark_GetParamKey, marca, j)
        bclave = clave.encode("utf-8")
        codigo = pdfium_c.FPDFPageObjMark_GetParamValueType(marca, bclave)
        dato = None
        if codigo == _CADENA:
            dato = _cadena_marca(pdfium_c.FPDFPageObjMark_GetParamStringValue, marca, bclave)
        partes.append((clave, codigo, dato))
    return tuple(sorted(partes, key=lambda p: (p[0], p[1], p[2] or "")))


class FiltroCapas:
    """Decide en pdfium si un objeto de texto cae en contenido opcional apagado.

    ``veredicto`` None = la página no pudo analizarse con QPDF: cualquier marca /OC es indeterminada.
    """

    def __init__(self, pagina_pdf, veredicto: VeredictoCapas | None):
        import pypdfium2.raw as pdfium_c
        self._c = pdfium_c
        self._pagina = pagina_pdf
        self._veredicto = veredicto
        self._en_formas: dict | None = None

    def _visible_por_marcas(self, objeto) -> bool:
        c = self._c
        for k in range(c.FPDFPageObj_CountMarks(objeto)):
            marca = c.FPDFPageObj_GetMark(objeto, k)
            if not marca or _cadena_marca(c.FPDFPageObjMark_GetName, marca) != "OC":
                continue
            if self._veredicto is None:
                raise CapaIndeterminada("marca /OC sin análisis del documento")
            estados = self._veredicto.firmas.get(_firma_marca(c, marca))
            if estados is None or len(estados) != 1 or None in estados:
                raise CapaIndeterminada("marca /OC desconocida o ambigua")
            if estados == frozenset({False}):
                return False
        return True

    def _recorrer_formas(self) -> dict:
        """Objetos de texto DENTRO de formas → ¿oculto por la marca /OC de alguna forma que los contiene?"""
        c = self._c
        en_formas: dict = {}
        pila = []
        pagina = self._pagina.raw
        n = c.FPDFPage_CountObjects(pagina)
        if n > _MAX_OBJETOS_PDFIUM:
            raise CapaIndeterminada("demasiados objetos")
        for k in range(n):
            o = c.FPDFPage_GetObject(pagina, k)
            if o and c.FPDFPageObj_GetType(o) == c.FPDF_PAGEOBJ_FORM:
                pila.append((o, False))
        vistos = n
        while pila:
            forma, oculto = pila.pop()
            oculto = oculto or not self._visible_por_marcas(forma)
            m = c.FPDFFormObj_CountObjects(forma)
            vistos += max(0, m)
            if vistos > _MAX_OBJETOS_PDFIUM:
                raise CapaIndeterminada("demasiados objetos")
            for k in range(max(0, m)):
                o = c.FPDFFormObj_GetObject(forma, k)
                if not o:
                    continue
                tipo = c.FPDFPageObj_GetType(o)
                if tipo == c.FPDF_PAGEOBJ_TEXT:
                    if self._veredicto is not None and self._veredicto.forma_oculta:
                        raise CapaIndeterminada("texto dentro de una forma con /OC apagado")
                    en_formas[ctypes.cast(o, ctypes.c_void_p).value] = oculto
                elif tipo == c.FPDF_PAGEOBJ_FORM:
                    pila.append((o, oculto))
        return en_formas

    def oculto(self, objeto, direccion: int) -> bool:
        """True si el objeto de texto no se dibuja por una capa apagada; ``CapaIndeterminada`` si no se sabe."""
        if self._en_formas is None:
            self._en_formas = self._recorrer_formas()
        return not self._visible_por_marcas(objeto) or self._en_formas.get(direccion, False)

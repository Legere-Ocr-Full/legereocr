"""Gancho de traducción (ver docs/TRADUCCION.md): segmentos traducibles y reinserción, SIN modelo de traducción.

El núcleo no traduce ni carga modelos. El usuario traduce con lo que quiera (un LLM, una API, una persona) y
Legere vuelve a armar las salidas con el layout:

* :func:`segmentos_traducibles` parte el documento en segmentos con ``id`` estable, ``tipo``, ``texto`` y
  ``caja`` en orden de lectura (las tablas del nivel 3, por celda) y marca los tramos «no traducir»
  (números, importes, fechas, códigos, correos y URLs).
* :func:`reinsertar` devuelve un ``Documento`` NUEVO con los textos traducidos puestos en sus líneas
  (``markdown``, ``estructura``, ``documento_a_word``, ``pdf_transcrito``… funcionan sobre él sin cambios)
  y deja en ``documento.diagnostico["traduccion"]`` los avisos (tramo protegido alterado, id desconocido,
  alfabeto que el PDF no representa).
* :func:`verificar_traduccion` hace solo la comprobación de avisos, para validar antes de reinsertar.

Reglas del reparto: el texto de un segmento se reparte por palabras entre SUS líneas originales, en
proporción a la longitud de cada una; si no cabe, el PDF transcrito reduce la letra (nunca corta). Un texto
idéntico al original no toca nada (ida y vuelta con traducción identidad = cero diferencias).

Los textos traducidos son entrada hostil: se les quitan los controles bidi y los de C0/C1, y después pasan
por los mismos escapes de las salidas (hOCR, ALTO, CSV, Markdown, Word, PDF) porque viven en ``Linea.texto``.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

from legereocr import relaciones
from legereocr._bidi import quitar_bidi
from legereocr.salidas._comun import ATRIBUTO_ORIGINAL
from legereocr.tipos import Bloque, Documento, Linea, Pagina, Palabra

__all__ = ["Aviso", "Segmento", "Tramo", "reinsertar", "segmentos_traducibles", "verificar_traduccion"]

# Atributo (dinámico, como ``Pagina.tablas``) con el que se marca una línea traducida: el PDF transcrito
# reduce la letra de las marcadas cuando el texto no cabe en su caja. No entra al JSON canónico.
ATRIBUTO_AJUSTE = "traducida"

MAX_CARACTERES_SEGMENTO = 100_000
MAX_CARACTERES_TOTAL = 20_000_000

_RE_CONTROLES = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff￾￿]")
_RE_SALTOS = re.compile(r"\r\n?|[  \x85]")


# ------------------------------- tipos públicos -------------------------------

@dataclass(frozen=True)
class Tramo:
    """Tramo «no traducir» dentro del texto de un segmento (``texto[inicio:fin]``)."""

    inicio: int
    fin: int
    texto: str
    clase: str          # "url" | "correo" | "fecha" | "importe" | "codigo" | "numero"


@dataclass
class Segmento:
    """Unidad traducible: un párrafo, un título, una celda de tabla, un pie, una línea suelta..."""

    id: str                                     # estable mientras el OCR no cambie: "p0.b3", "p0.t1.f2c0", "p0.l7"
    pagina: int                                 # índice 0-based de la página
    tipo: str                                   # parrafo | titulo | lista | campo_formulario | tabla | celda | pie | encabezado | linea
    texto: str
    caja: tuple[float, float, float, float]     # px de la imagen corregida
    no_traducir: list[Tramo] = field(default_factory=list)
    fila: int | None = None                     # solo celdas
    columna: int | None = None
    es_encabezado: bool = False                 # celda de encabezado de tabla

    def a_dict(self) -> dict:
        d = {"id": self.id, "pagina": self.pagina, "tipo": self.tipo, "texto": self.texto,
             "caja": [round(float(v), 1) for v in self.caja],
             "no_traducir": [{"inicio": t.inicio, "fin": t.fin, "texto": t.texto, "clase": t.clase}
                             for t in self.no_traducir]}
        if self.fila is not None:
            d.update(fila=self.fila, columna=self.columna, es_encabezado=self.es_encabezado)
        return d


@dataclass(frozen=True)
class Aviso:
    """Hallazgo de la reinserción: ``tipo`` = ``no_traducir_alterado`` | ``id_desconocido`` | ``pdf_no_representable``."""

    id: str
    tipo: str
    detalle: str

    def a_dict(self) -> dict:
        return {"id": self.id, "tipo": self.tipo, "detalle": self.detalle}


# ------------------------------- tramos «no traducir» -------------------------------

_LETRA = r"[^\W\d_]"
_PATRONES = (   # (clase, regex): a igual posición gana el de la lista más arriba
    ("url", re.compile(r"(?:https?://|www\.)[^\s<>\"']+")),
    ("correo", re.compile(r"[\w.+-]{1,64}@[\w-]+(?:\.[\w-]+)+")),
    ("fecha", re.compile(r"(?<![\d/.-])(?:\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{4}[/.-]\d{1,2}[/.-]\d{1,2})(?![\d/.-]*\d)")),
    ("importe", re.compile(r"(?:US\$|[$€£¥]|\b(?:COP|USD|EUR|MXN)\b)\s?\d+(?:[.,']\d+)*|(?<!\d)(?<!\d[.,])\d+(?:[.,]\d+)*\s?(?:%|[$€£])")),
    ("codigo", re.compile(rf"(?<!\w)(?=[\w./-]{{0,200}}\d)(?=[\w./-]{{0,200}}{_LETRA})\w(?:[\w./-]*\w)?(?!\w)")),
    ("numero", re.compile(r"(?<!\w)\d+(?:[.,]\d+)*(?!\w)")),
)
_COLA = ".,;:)]}»\"'"


def tramos_no_traducir(texto: str) -> list[Tramo]:
    """Números, importes, fechas, códigos, correos y URLs de ``texto``, sin solaparse y en orden."""
    candidatos: list[tuple[int, int, int, str]] = []
    for prioridad, (clase, patron) in enumerate(_PATRONES):
        for m in patron.finditer(texto):
            ini, fin = m.span()
            if clase in ("url", "correo", "codigo"):
                while fin > ini and texto[fin - 1] in _COLA:
                    fin -= 1
            if clase == "codigo":
                trozo = texto[ini:fin]
                if len(trozo) < 4 and not re.search(r"[./_-]", trozo):
                    continue                          # «2do», «3D»: ordinales y siglas cortas
            if fin > ini:
                candidatos.append((prioridad, ini, fin, clase))
    elegidos: list[tuple[int, int, str]] = []
    ocupado = bytearray(len(texto))                   # mapa de ocupación: la prueba de solape es O(largo del tramo)
    for prioridad, ini, fin, clase in sorted(candidatos):
        if ocupado.find(1, ini, fin) < 0:
            elegidos.append((ini, fin, clase))
            ocupado[ini:fin] = bytes([1]) * (fin - ini)
    return [Tramo(a, b, texto[a:b], clase) for a, b, clase in sorted(elegidos)]


def _alterados(original: str, traducido: str) -> list[str]:
    """Tramos protegidos del original que NO aparecen (con su multiplicidad) en el traducido."""
    faltan: list[str] = []
    cuenta: dict[str, int] = {}
    for t in tramos_no_traducir(original):
        cuenta[t.texto] = cuenta.get(t.texto, 0) + 1
    for texto, n in cuenta.items():
        if traducido.count(texto) < n:
            faltan.append(texto)
    return faltan


# ------------------------------- segmentación -------------------------------

@dataclass
class _Interno:
    segmento: Segmento
    pagina: Pagina
    lineas: list[Linea]
    grupos: list[list[Linea]]            # renglones del bloque (p. ej. un título de dos renglones)
    es_parrafo: bool = False
    tabla: object = None
    celda: object = None
    celdas: list | None = None           # párrafo partido en filas de una tabla: [(celda, sus líneas), ...]


def _centro(caja) -> tuple[float, float]:
    return (caja[0] + caja[2]) / 2.0, (caja[1] + caja[3]) / 2.0


def _dentro(caja, punto) -> bool:
    return caja[0] <= punto[0] <= caja[2] and caja[1] <= punto[1] <= caja[3]


def _area(caja) -> float:
    return max(0.0, caja[2] - caja[0]) * max(0.0, caja[3] - caja[1])


def _tablas_de(pagina: Pagina) -> list:
    return [t for t in (getattr(pagina, "tablas", None) or [])
            if hasattr(t, "celdas") and all(hasattr(c, "caja") and hasattr(c, "texto") for c in t.celdas)]


def _corridas_de_parrafo(tabla, orden: list[int]) -> list[list[int]]:
    """Índices de celdas agrupados: una corrida de 2 o más filas CONSECUTIVAS de ancho completo (una sola celda
    con ``colspan`` = columnas) es un párrafo que el detector de tablas partió por renglones; se traduce unido,
    porque cada renglón suelto pierde su contexto (y el modelo suelta palabras). Lo demás va celda por celda."""
    n = int(getattr(tabla, "n_columnas", 0) or 0)

    def ancho_completo(i: int) -> bool:
        c = tabla.celdas[i]
        return (n > 1 and c.columna == 0 and int(getattr(c, "colspan", 1)) >= n and int(getattr(c, "rowspan", 1)) == 1
                and not getattr(c, "es_encabezado", False) and c.fila > 0
                and len(str(c.texto).strip()) > 0)

    res: list[list[int]] = []
    for i in orden:
        if (res and ancho_completo(i) and ancho_completo(res[-1][-1])
                and tabla.celdas[i].fila == tabla.celdas[res[-1][-1]].fila + 1):
            res[-1].append(i)
        else:
            res.append([i])
    return res


def _grupos_de_renglones(bloque_tipo: str, lineas: list[Linea]) -> list[list[Linea]]:
    """Mismos renglones que ``Bloque.texto()``: dos líneas de la misma fila visual forman uno."""
    from legereocr.tipos import _misma_fila

    if bloque_tipo == "parrafo":
        return [list(lineas)] if lineas else []
    grupos: list[list[Linea]] = []
    previa: Linea | None = None
    for linea in lineas:
        if previa is not None and _misma_fila(previa, linea):
            grupos[-1].append(linea)
        else:
            grupos.append([linea])
        previa = linea
    return grupos


def _tipo_de_bloque(bloque: Bloque, pagina: Pagina) -> str:
    if bloque.tipo in ("titulo", "tabla"):
        return bloque.tipo
    if pagina.alto > 0:
        if bloque.caja[1] >= 0.93 * pagina.alto:
            return "pie"
        if bloque.caja[3] <= 0.05 * pagina.alto:
            return "encabezado"
    return bloque.tipo


def _caja_de(lineas: list[Linea]) -> tuple[float, float, float, float]:
    return (min(l.caja[0] for l in lineas), min(l.caja[1] for l in lineas),
            max(l.caja[2] for l in lineas), max(l.caja[3] for l in lineas))


def _segmentar_pagina(pagina: Pagina, bloques_out: dict | None = None) -> list[_Interno]:
    bloques, _ = relaciones.de_pagina(pagina)
    if bloques_out is not None:
        bloques_out[pagina.indice] = bloques
    tablas = _tablas_de(pagina)
    p = pagina.indice

    # línea -> (tabla, celda) que la contiene (la celda más chica que cubre su centro)
    dueno: dict[int, tuple[int, int]] = {}
    for linea in pagina.lineas:
        c = _centro(linea.caja)
        mejor, area = None, float("inf")
        for ti, tabla in enumerate(tablas):
            for ci, celda in enumerate(tabla.celdas):
                if _dentro(celda.caja, c) and _area(celda.caja) < area:
                    mejor, area = (ti, ci), _area(celda.caja)
        if mejor is not None:
            dueno[id(linea)] = mejor

    resultado: list[_Interno] = []
    tablas_emitidas: set[int] = set()
    cubiertas: set[int] = set()

    def emitir_tabla(ti: int) -> None:
        if ti in tablas_emitidas:
            return
        tablas_emitidas.add(ti)
        tabla = tablas[ti]
        orden = sorted(range(len(tabla.celdas)), key=lambda i: (tabla.celdas[i].fila, tabla.celdas[i].columna))
        for corrida in _corridas_de_parrafo(tabla, orden):
            ci = corrida[0]
            celda = tabla.celdas[ci]
            textos = [str(tabla.celdas[i].texto).strip() for i in corrida]
            texto = "\n".join(t for t in textos if t)
            if not texto:
                continue
            por_celda = []
            for i in corrida:
                propias = [l for l in pagina.lineas if dueno.get(id(l)) == (ti, i)]
                propias.sort(key=lambda l: (l.caja[1], l.caja[0]))
                por_celda.append((tabla.celdas[i], propias))
            propias = [l for _, ls in por_celda for l in ls]
            cajas = [tabla.celdas[i].caja for i in corrida]
            caja = (min(c[0] for c in cajas), min(c[1] for c in cajas), max(c[2] for c in cajas), max(c[3] for c in cajas))
            seg = Segmento(id=f"p{p}.t{ti}.f{celda.fila}c{celda.columna}", pagina=p, tipo="celda", texto=texto,
                           caja=caja, no_traducir=tramos_no_traducir(texto),
                           fila=celda.fila, columna=celda.columna, es_encabezado=bool(getattr(celda, "es_encabezado", False)))
            interno = _Interno(seg, pagina, propias, [propias] if propias else [], False, tabla, celda)
            if len(corrida) > 1:
                interno.celdas = por_celda
                interno.grupos = [propias] if propias else []
            resultado.append(interno)

    for bi, bloque in enumerate(bloques):
        for linea in bloque.lineas:
            cubiertas.add(id(linea))
            if id(linea) in dueno:
                emitir_tabla(dueno[id(linea)][0])
        propias = [l for l in bloque.lineas if id(l) not in dueno]
        if not propias:
            continue
        sub = bloque if len(propias) == len(bloque.lineas) else Bloque(bloque.tipo, _caja_de(propias), propias)
        texto = sub.texto()
        if not texto.strip():
            continue
        seg = Segmento(id=f"p{p}.b{bi}", pagina=p, tipo=_tipo_de_bloque(bloque, pagina), texto=texto,
                       caja=tuple(sub.caja), no_traducir=tramos_no_traducir(texto))
        resultado.append(_Interno(seg, pagina, propias, _grupos_de_renglones(bloque.tipo, propias),
                                  es_parrafo=bloque.tipo == "parrafo"))
    for ti in range(len(tablas)):
        emitir_tabla(ti)
    for li, linea in enumerate(pagina.lineas):
        if id(linea) in cubiertas or id(linea) in dueno or not linea.texto.strip():
            continue
        seg = Segmento(id=f"p{p}.l{li}", pagina=p, tipo="linea", texto=linea.texto.strip(), caja=tuple(linea.caja),
                       no_traducir=tramos_no_traducir(linea.texto.strip()))
        resultado.append(_Interno(seg, pagina, [linea], [[linea]]))
    return resultado


def _internos(doc: Documento, bloques_out: dict | None = None) -> list[_Interno]:
    todos: list[_Interno] = []
    for pagina in doc.paginas:
        todos.extend(_segmentar_pagina(pagina, bloques_out))
    return todos


def segmentos_traducibles(doc: Documento) -> list[Segmento]:
    """Segmentos traducibles de ``doc`` en orden de lectura (página, bloque o celda de tabla), con ``id`` estable.

    Los ids dependen de la geometría del OCR, así que valen para el mismo documento analizado con el mismo
    camino (``Legere.segmentos`` y ``Legere.reinsertar`` comparten el suyo). No muta ``doc``.
    """
    return [i.segmento for i in _internos(doc)]


# ------------------------------- verificación -------------------------------

def _limpiar(texto: str) -> str:
    texto = _RE_SALTOS.sub("\n", quitar_bidi(texto))
    return _RE_CONTROLES.sub("", texto)


def _no_representable_en_pdf(texto: str) -> bool:
    try:
        texto.encode("cp1252")
        return False
    except UnicodeEncodeError:
        return True


def _validar_traducciones(traducciones) -> dict[str, str]:
    if not isinstance(traducciones, dict):
        raise TypeError("traducciones debe ser un dict {id: texto}")
    limpio: dict[str, str] = {}
    total = 0
    for clave, valor in traducciones.items():
        if not isinstance(clave, str) or not isinstance(valor, str):
            raise TypeError("traducciones debe mapear ids (str) a textos (str)")
        if len(valor) > MAX_CARACTERES_SEGMENTO:
            raise ValueError(f"la traducción de {clave[:40]!r} supera {MAX_CARACTERES_SEGMENTO} caracteres")
        total += len(valor)
        if total > MAX_CARACTERES_TOTAL:
            raise ValueError(f"las traducciones superan {MAX_CARACTERES_TOTAL} caracteres en total")
        limpio[clave] = _limpiar(valor)
    return limpio


def _avisos(internos: list[_Interno], traducciones: dict[str, str]) -> list[Aviso]:
    avisos: list[Aviso] = []
    conocidos = {i.segmento.id: i.segmento for i in internos}
    for ident, nuevo in traducciones.items():
        seg = conocidos.get(ident)
        if seg is None:
            avisos.append(Aviso(ident[:80], "id_desconocido", "el id no existe en este documento"))
            continue
        faltan = _alterados(seg.texto, nuevo)
        if faltan:
            avisos.append(Aviso(ident, "no_traducir_alterado",
                                "cambió o falta: " + " | ".join(t[:40] for t in faltan[:8])))
        if _no_representable_en_pdf(nuevo):
            avisos.append(Aviso(ident, "pdf_no_representable",
                                "el PDF transcrito (Helvetica base-14) no dibuja estos caracteres: saldrán como «?»"))
    return avisos


def verificar_traduccion(doc: Documento, traducciones: dict[str, str]) -> list[Aviso]:
    """Los avisos que daría :func:`reinsertar`, sin construir nada: sirve para validar la salida de un LLM."""
    return _avisos(_internos(doc), _validar_traducciones(traducciones))


# ------------------------------- reparto y reinserción -------------------------------

def _repartir(palabras: list[str], lineas: list[Linea]) -> None:
    """Reparte ``palabras`` entre ``lineas`` en proporción a la longitud original de cada una."""
    pesos = [max(1, len(l.texto.strip())) for l in lineas]
    total_peso = float(sum(pesos))
    total_car = sum(len(w) for w in palabras) + max(0, len(palabras) - 1)
    reparto: list[list[str]] = [[] for _ in lineas]
    k, acumulado, peso_acum = 0, 0, 0.0
    for i, linea_peso in enumerate(pesos):
        peso_acum += linea_peso
        objetivo = total_car * peso_acum / total_peso
        ultimo = i == len(pesos) - 1
        while k < len(palabras):
            largo = len(palabras[k]) + (1 if acumulado else 0)
            # toma la palabra si el corte queda más cerca del objetivo con ella que sin ella
            if not ultimo and reparto[i] and abs(acumulado + largo - objetivo) > abs(acumulado - objetivo):
                break
            reparto[i].append(palabras[k])
            acumulado += largo
            k += 1
    for linea, grupo in zip(lineas, reparto):
        _poner_texto(linea, grupo)


def _poner_texto(linea: Linea, palabras: list[str]) -> None:
    """Pone ``palabras`` en ``linea`` con una caja por palabra repartida en el ancho de la línea."""
    texto = " ".join(palabras)
    x0, y0, x1, y1 = linea.caja
    if getattr(linea, ATRIBUTO_ORIGINAL, None) is None:
        setattr(linea, ATRIBUTO_ORIGINAL, (linea.texto, list(linea.palabras)))
    linea.texto = texto
    nuevas: list[Palabra] = []
    total = len(texto)
    cursor = 0
    for w in palabras:
        a = x0 + (x1 - x0) * cursor / total
        b = x0 + (x1 - x0) * (cursor + len(w)) / total
        nuevas.append(Palabra(w, (a, y0, b, y1), linea.confianza))
        cursor += len(w) + 1
    linea.palabras = nuevas
    setattr(linea, ATRIBUTO_AJUSTE, True)


def _aplicar(interno: _Interno, nuevo: str) -> bool:
    """Pone ``nuevo`` en el segmento. True si cambió algo."""
    seg = interno.segmento
    if nuevo == seg.texto:
        return False
    if interno.celdas:
        return _aplicar_corrida(interno, nuevo)
    if interno.celda is not None:
        interno.celda.texto = " ".join(nuevo.split())
    if not interno.lineas:
        return True
    partes = nuevo.split("\n")
    if (not interno.es_parrafo and interno.celda is None and len(interno.grupos) > 1
            and len(partes) == len(interno.grupos)):
        for grupo, parte in zip(interno.grupos, partes):
            _repartir(parte.split(), grupo)
    else:
        _repartir(nuevo.split(), interno.lineas)
    return True


def _aplicar_corrida(interno: _Interno, nuevo: str) -> bool:
    """Párrafo partido en filas de tabla: reparte el texto entre todas sus líneas y deja en cada celda lo que
    le tocó (una celda sin líneas propias conserva su texto)."""
    if interno.lineas:
        _repartir(" ".join(nuevo.split()).split(), interno.lineas)
    for celda, lineas in interno.celdas:
        if lineas:
            celda.texto = " ".join(l.texto for l in lineas).strip()
    return True


def _reconstruir_tabla(tabla) -> None:
    """Encabezados, registros y título de la ``Tabla`` según el texto actual de sus celdas."""
    from legereocr.tablas.estructura import CeldaEstructura
    from legereocr.tablas.registros import construir_registros, nombres_de_columnas, titulo_de_tabla

    rej = [CeldaEstructura(c.fila, c.columna, c.rowspan, c.colspan, tuple(c.caja), getattr(c, "conf_estructura", 0.0),
                           getattr(c, "es_encabezado", False)) for c in tabla.celdas]
    textos = [c.texto for c in tabla.celdas]
    confianzas = [getattr(c, "confianza", 0.0) for c in tabla.celdas]
    encabezados, filas_enc = nombres_de_columnas(rej, textos, tabla.n_columnas)
    tabla.encabezados = encabezados
    tabla.registros = construir_registros(rej, textos, confianzas, encabezados, filas_enc, tabla.n_filas)
    titulo = titulo_de_tabla(rej, textos, tabla.n_columnas, tabla.n_filas)
    if titulo:
        tabla.verificacion["titulo"] = titulo
    else:
        tabla.verificacion.pop("titulo", None)


def _limpiar_vacias(pagina: Pagina) -> None:
    """Quita de la página y de sus bloques las líneas que el reparto dejó sin palabras."""
    vacias = {id(l) for l in pagina.lineas if not l.texto.strip() and getattr(l, ATRIBUTO_AJUSTE, False)}
    if not vacias:
        return
    pagina.lineas = [l for l in pagina.lineas if id(l) not in vacias]
    for bloque in pagina.bloques:
        bloque.lineas = [l for l in bloque.lineas if id(l) not in vacias]
    pagina.bloques = [b for b in pagina.bloques if b.lineas]


def reinsertar(doc: Documento, traducciones: dict[str, str]) -> Documento:
    """``Documento`` NUEVO (``doc`` no se muta) con los textos de ``traducciones`` ``{id: texto}`` en su sitio.

    Los segmentos que no aparecen quedan como estaban. Un texto igual al original no cambia nada. El resultado
    sirve a todas las salidas; en el PDF transcrito, la letra de una línea traducida se reduce si el texto no
    cabe en su caja. ``resultado.diagnostico["traduccion"]`` lleva ``segmentos``, ``reinsertados``,
    ``sin_traducir`` (ids) y ``avisos`` (ver :class:`Aviso`). Con dominio, los campos de una página tocada se
    vuelven a detectar sin validadores (el texto ya no es el del documento).
    """
    traducciones = _validar_traducciones(traducciones)
    nuevo = copy.deepcopy(doc)
    bloques_previos: dict[int, list[Bloque]] = {}
    internos = _internos(nuevo, bloques_previos)
    avisos = _avisos(internos, traducciones)
    tocadas: set[int] = set()
    tablas_tocadas: list = []
    reinsertados = 0
    sin_traducir: list[str] = []
    for interno in internos:
        ident = interno.segmento.id
        if ident not in traducciones:
            sin_traducir.append(ident)
            continue
        if _aplicar(interno, traducciones[ident]):
            reinsertados += 1
            tocadas.add(interno.segmento.pagina)
            if interno.tabla is not None and not any(interno.tabla is t for t in tablas_tocadas):
                tablas_tocadas.append(interno.tabla)
    for tabla in tablas_tocadas:
        _reconstruir_tabla(tabla)
    for pagina in nuevo.paginas:
        if pagina.indice in tocadas:
            if not pagina.bloques:          # congela la agrupación: el texto nuevo no la re-parte
                pagina.bloques = bloques_previos[pagina.indice]
            _limpiar_vacias(pagina)
            pagina.campos = relaciones.detectar_campos(pagina.bloques)
    nuevo.diagnostico = dict(nuevo.diagnostico or {})
    nuevo.diagnostico["traduccion"] = {
        "segmentos": len(internos), "reinsertados": reinsertados, "sin_traducir": sin_traducir,
        "avisos": [a.a_dict() for a in avisos]}
    return nuevo

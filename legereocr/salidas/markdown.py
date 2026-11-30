"""Serialización del documento a Markdown semántico (la salida para LLMs).

Los LLMs rinden mejor con estructura explícita que con texto plano o layout
espacial puro: aquí cada bloque de la capa relacional se vuelve su construcción
Markdown —

- ``titulo`` → encabezado ``#`` (``##`` si su altura no llega a
  ``_FACTOR_TITULO_H1`` veces la mediana de página: dos niveles deterministas);
- ``parrafo`` → texto fluido en un solo párrafo (des-guionado de
  ``Bloque.texto()``);
- ``lista`` → un ítem por fila visual; las viñetas tipográficas se normalizan
  a ``-``, las numeraciones se conservan;
- ``campo_formulario`` (y cualquier bloque con campos detectados) →
  ``**Etiqueta:** valor`` por campo + las líneas que ningún campo cubrió;
- ``tabla`` → si la página trae ``Pagina.tablas`` (módulo de tablas, nivel 3)
  con estructura ``encabezados``/``registros``, una tabla Markdown REAL en el
  lugar del texto que cubre — la sustitución es POR LÍNEA (≥ ½ del área de la
  línea dentro de la región): si las líneas de la tabla quedaron fundidas en
  un bloque mayor (formulario + tabla pegados, medido en la prueba de tarea)
  el bloque no se duplica, pierde solo esas líneas y la tabla se emite en su
  posición; los campos nivel 2 dentro de la región también se callan. Una
  tabla ``dudosa`` NO suprime nada (estructura sospechosa: el texto manda) y
  se emite al final. Sin ese módulo, el bloque tipado tabla cae a layout
  monoespaciado dentro de un bloque de código (la geometría no se pierde,
  solo no se interpreta).

Las páginas se separan con un comentario ``<!-- página N -->`` (1-based):
invisible al render, conserva la trazabilidad. Páginas nativas: su texto va
tal cual (la capa de texto del PDF ya viene legible); páginas sin texto solo
dejan el marcador. Si el documento no pasó por ``relaciones.extraer`` los
bloques/campos se calculan al vuelo sin mutarlo (``relaciones.de_pagina``).

Solo líneas CONFIABLES (política única con ``texto()``/``layout_texto``).
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field, is_dataclass, replace
from statistics import median

from legereocr import relaciones
from legereocr._bidi import quitar_bidi
from legereocr.post.confianza import lineas_confiables
from legereocr.post.parrafos import es_margen, es_numero_pagina, partir_parrafos, texto_parrafo, unir_renglones
from legereocr.post.titulos import SALTO_CLASE_ANCHO, parece_titulo, profundidad_numeracion, Escala, Observacion, avance, construir, ratio_medido, tamano_relativo
from legereocr.relaciones.bloques import filas_visuales
from legereocr.salidas.layout_texto import filas_compactas
from legereocr.salidas.separadores import activo as separadores_activo, es_separador, reglas_en_texto
from legereocr.salidas.md_regiones import (FIGURAS, BloqueFigura, BloqueRegion, ConfigRegiones, bloques_por_regiones,
                                           promover_subtitulos,
                                           texto_figura)
from legereocr.tipos import Bloque, Campo, Documento, Linea, Pagina

# Un título con altura >= este factor sobre la mediana de página es nivel 1
# (``#``); por debajo (pero ya > 1.3x, el umbral del tipado) es nivel 2.
_FACTOR_TITULO_H1 = 1.6
# Una línea está cubierta por un campo si la intersección con sus cajas
# alcanza esta fracción del área de la línea.
_FRACCION_CUBIERTA = 0.5
# Solape mínimo (fracción del área de la LÍNEA dentro de la región) para que
# una tabla del nivel 3 la sustituya en el flujo (sustitución por línea: un
# bloque que fundió formulario + tabla no se duplica, pierde solo esas líneas).
_FRACCION_CUBIERTA_TABLA = 0.5


@dataclass(frozen=True)
class OpcionesMd:
    """Interruptores del Markdown estructural (cada uno se conserva solo si el arnés lo mide mejor)."""

    parrafos: bool = True         # parte los bloques de texto corrido en párrafos por geometría
    sin_margenes: bool = False    # cabeceras, pies y folios fuera del cuerpo
    sin_folios: bool = False      # solo los números de página sueltos en la franja extrema
    prosa_tabla: bool = True      # una «tabla» que es prosa en columnas vuelve a ser texto
    sin_campos: bool = False      # sin pares «Etiqueta: valor»: los bloques de formulario salen como texto
    titulos: bool = True          # nivel de título (1-6) por tamaño relativo del documento y numeración
    dominio: str | None = None    # paquete de dominio: su ``profundidad_titulo`` resuelve jerarquías sin señal genérica
    regiones: ConfigRegiones | None = ConfigRegiones()   # un párrafo por región de PP-DocLayoutV3 (si la página las trae); None = geometría
    sin_marginales: bool = False  # encabezados, pies y folios fuera: por las regiones de la red si la página las trae, si no por geometría
    sin_figuras: bool = False     # sin el texto leído dentro de imagen/gráfico/sello (solo con regiones de la red)
    titulo_geo_min: float = 0.9   # ruta por geometría: un «título» por altura cuya letra (por ancho) no pasa de este tamaño relativo, vuelve a párrafo (0 = no)
    estilos: dict | None = field(default=None, compare=False, repr=False)   # {caja de palabra: (negrita, cursiva)} de ``md_estilos.estilos_de_pagina`` (o {indice de página: ese dict}): con él un renglón corto entero en negrita o cursiva sale título
    listas: str = "off"           # off | num (párrafos con numeración consecutiva «1.» «2.» en una lista apretada) | vin (viñetas tipográficas «•» a «- ») | todo
    filas_ticket: bool = True     # la página que la ruta de tickets leyó sale como FILAS (nombre, cantidad e importe juntos)
    frases: bool = True           # la frase de formulario («con domicilio en: ____, de la población ____») sale entera: la continuación no es campo, el par en medio de una fila sale en línea y la coma huérfana se une a su frase


_RE_VINETA = re.compile(r"^\s*[•·▪‣◦∙○●□■◆–—*\-]\s+")

# El texto sale de documentos HOSTILES (OCR de terceros) y se incrusta en
# Markdown que OTROS abren — los renderizadores (GitHub, VS Code, etc.) pasan
# el HTML embebido TAL CUAL, así que un ``<script>`` o ``<img onerror=...>`` en
# el texto leído sería XSS activo al renderizar. Neutralizamos los caracteres
# que abren marcado activo: ``<``/``>`` (cualquier etiqueta HTML) y ``[`` (la
# sintaxis de enlace ``[texto](javascript:...)``). Quedan como texto LITERAL al
# renderizar (``\\[`` y ``&lt;`` son CommonMark válido). No se tocan los
# caracteres ESTRUCTURALES que este módulo genera (``#``, ``*``, ``-``, ``|``):
# esos los emitimos nosotros, no vienen del documento.
_ESCAPES_MD = {"<": "&lt;", ">": "&gt;", "[": "\\["}
# Una barra invertida del documento delante de lo que se neutraliza anularía el escape: «\[x](url)»
# saldría «\\[x](url)», que es una barra literal seguida de un enlace VIVO. Se duplica la barra que
# precede a ``[ < > |`` o a otra barra (se ve igual al renderizar).
_RE_BARRA_MD = re.compile(r"\\(?=[\\\[<>|])")
# Controles C0 (salvo TAB y LF, que son estructura), DEL, no-caracteres U+FFFE/U+FFFF y sustitutos sueltos: invisibles o
# ilegales, y CR además es fin de renglón en CommonMark (partiría el párrafo y abriría un título o una lista).
_RE_CONTROLES_MD = re.compile("[\x00-\x08\x0b-\x1f\x7f\ud800-\udfff￾￿]")


_RE_SALTOS_MD = re.compile(r"\r\n|[\r\n]")


def _tiene_salto(texto: str) -> bool:
    return "\n" in texto or "\r" in texto


def _plano(texto: str) -> str:
    """El texto de UN renglón en una sola línea (D-6): un salto de línea dentro de un renglón abría estructura
    (``# otro``, ``- x``) en el Markdown. La unión ENTRE renglones no cambia."""
    return _RE_SALTOS_MD.sub(" ", texto) if _tiene_salto(texto) else texto


def _lineas_planas(lineas: list[Linea]) -> list[Linea]:
    """Las mismas líneas, o copias con el texto en una sola línea si alguna trae un salto (D-6)."""
    if not any(_tiene_salto(ln.texto) for ln in lineas):
        return lineas
    return [replace(ln, texto=_plano(ln.texto)) for ln in lineas]


def _texto_bloque(bloque: Bloque) -> str:
    """``bloque.texto()`` sin saltos DENTRO de un renglón (D-6); los que unen renglones se conservan."""
    if not any(_tiene_salto(ln.texto) for ln in bloque.lineas):
        return bloque.texto()
    copia = copy.copy(bloque)
    copia.lineas = _lineas_planas(bloque.lineas)
    return copia.texto()


def _texto_md(texto: str) -> str:
    """Texto de documento listo para fluir en Markdown sin inyectar marcado.

    Neutraliza el HTML embebido y la sintaxis de enlace (ver ``_ESCAPES_MD``);
    el resto del texto se conserva intacto y legible.
    """
    texto = _RE_BARRA_MD.sub(r"\\\\", _RE_CONTROLES_MD.sub("", texto))
    return _inicio_md("".join(_ESCAPES_MD.get(c, c) for c in texto))


# Inicio de renglón que CommonMark lee como estructura que alcanza a OTROS renglones (delta 2, M-1): subrayado setext (``-``,
# ``==`` bajo una fila unida con salto duro la vuelve título), valla de código (```, ~~~: se traga el resto de la página) y
# título ATX (``# 12345`` de un ticket). Se escapa el primer signo (``\-``, ``\#``: se ve igual al renderizar). Un renglón
# separador (``separadores.es_separador``) no se toca: lo convierte en regla quien llama.
_RE_INICIO_MD = re.compile(r"^( {0,3})(?=(?:=+|-+)[ \t]*$|#{1,6}(?:[ \t]|$)|`{3,}|~{3,})")


def _inicio_md(texto: str) -> str:
    """``texto`` con el inicio de cada renglón neutralizado (``_RE_INICIO_MD``); sin nada que neutralizar, el MISMO texto."""
    renglones = texto.split("\n")
    if not any(_RE_INICIO_MD.match(r) for r in renglones):
        return texto
    sep = separadores_activo()
    return "\n".join(r if (sep and es_separador(r)) else _RE_INICIO_MD.sub(r"\1\\", r, count=1) for r in renglones)


def _con_exclusiones(op: OpcionesMd | None, sin_marginales: bool, sin_figuras: bool) -> OpcionesMd:
    """``op`` con las exclusiones pedidas por palabra clave. Dependen de la convención de quien evalúa (OmniDocBench
    excluye esos bloques de su verdad de lectura; un archivo de oficina los querría): por defecto no se quita nada."""
    op = op or OpcionesMd()
    if not (sin_marginales or sin_figuras):
        return op
    return replace(op, sin_marginales=op.sin_marginales or sin_marginales, sin_figuras=op.sin_figuras or sin_figuras)


def _op_pagina(pagina: Pagina, op: OpcionesMd) -> OpcionesMd:
    """Resuelve ``sin_marginales`` y ``sin_figuras`` para ESTA página: con regiones de la red mandan ellas (medido:
    la geometría encima quita texto de cuerpo); sin regiones, los marginales salen por geometría y las figuras no
    se pueden distinguir. ``estilos`` puede venir por página (``{indice: {caja: (negrita, cursiva)}}``)."""
    if op.estilos and all(isinstance(k, int) for k in op.estilos):
        op = replace(op, estilos=op.estilos.get(pagina.indice))
    if not (op.sin_marginales or op.sin_figuras):
        return op
    con_red = op.regiones is not None and bool(getattr(pagina, "regiones", None))
    if con_red:
        reg = replace(op.regiones, margen="descartar" if op.sin_marginales else op.regiones.margen,
                      grafico="descartar" if op.sin_figuras else op.regiones.grafico)
        return replace(op, regiones=reg, sin_marginales=False, sin_figuras=False)
    return replace(op, sin_margenes=op.sin_margenes or op.sin_marginales, sin_marginales=False, sin_figuras=False)


def markdown(doc: Documento, opciones: OpcionesMd | None = None, *, sin_marginales: bool = False,
             sin_figuras: bool = False, without_margins: bool = False, without_figures: bool = False) -> str:
    """Markdown semántico de todo el documento, un marcador de página por página.

    ``sin_marginales`` (``without_margins``): encabezados, pies y números de página fuera del cuerpo.
    ``sin_figuras`` (``without_figures``): sin el texto leído dentro de imágenes, gráficos y sellos (hace falta
    ``analizar(regiones=True)``; sin las regiones de la red no hay cómo distinguirlo y no actúa).
    Ambos parten de la convención de lectura de OmniDocBench y valen para quien quiera solo el cuerpo."""
    partes = []
    op = _con_exclusiones(opciones, sin_marginales or without_margins, sin_figuras or without_figures)
    escala = _escala_titulos(doc.paginas, op) if op.titulos else None
    for pagina in doc.paginas:
        cuerpo = markdown_pagina(pagina, op, _escala=escala)
        marcador = f"<!-- página {pagina.indice + 1} -->"
        partes.append(f"{marcador}\n\n{cuerpo}" if cuerpo else marcador)
    return "\n\n".join(partes)


def markdown_pagina(pagina: Pagina, opciones: OpcionesMd | None = None, *,
                    _escala: Escala | None = None, sin_marginales: bool = False, sin_figuras: bool = False,
                    without_margins: bool = False, without_figures: bool = False) -> str:
    """Markdown de UNA página (sin el marcador). Las exclusiones son las de ``markdown``.

    Sin controles bidi de incrustación, anulación ni aislamiento (``legereocr._bidi``): se quitan de
    la salida ENTERA, así cubren texto, campos, tablas, bloques monoespaciados y fórmulas; el marcado
    que este módulo emite nunca los lleva.
    """
    opciones = _con_exclusiones(opciones, sin_marginales or without_margins, sin_figuras or without_figures)
    return quitar_bidi(_markdown_pagina(pagina, opciones, _escala=_escala))


def _markdown_pagina(pagina: Pagina, opciones: OpcionesMd | None = None, *,
                     _escala: Escala | None = None) -> str:
    op = _op_pagina(pagina, opciones or OpcionesMd())
    if pagina.origen_texto == "nativo" and not any(
            linea.caja[2] > linea.caja[0] and linea.caja[3] > linea.caja[1]
            for linea in pagina.lineas):
        # Nativa SIN geometría (capa de texto sin cajas): texto plano. La capa
        # nativa también puede ser hostil (un PDF malicioso embebe lo que
        # quiera): se neutraliza igual que el texto OCR. Una nativa CON
        # geometría medida sigue el camino semántico completo (bloques,
        # campos, tablas), como una página OCR.
        return "\n".join(_texto_md(_plano(linea.texto))
                         for linea in pagina.lineas if linea.texto)

    if op.filas_ticket and ("recibo_directo" in pagina.diagnostico or "recibo_auto" in pagina.diagnostico):
        # Ticket: el emparejado «Etiqueta: valor» parte la fila (nombre: cantidad / importe en la línea de abajo). Las filas
        # visuales juntas conservan la asociación (benchmark/recibos/RESULTADOS-recibos3-oct23.md). Cada fila acaba en
        # salto duro (dos espacios): con un "\n" pelado, todo visor de Markdown junta las filas en un solo párrafo.
        filas = filas_compactas(pagina)
        if filas:
            if separadores_activo() and any(es_separador(fila) for fila in filas):
                # un renglón de ----- pegado a la fila de arriba la vuelve título (setext): regla con renglones en blanco
                grupos: list[list[str]] = [[]]
                for fila in filas:
                    if es_separador(fila):
                        grupos.extend([["---"], []])
                    else:
                        grupos[-1].append(_texto_md(fila))
                return "\n\n".join("  \n".join(g) for g in grupos if g)
            return "  \n".join(_texto_md(fila) for fila in filas)

    bloques, campos = _bloques_y_campos(pagina, op)
    if op.sin_campos:
        campos = []
    if op.sin_margenes or op.sin_folios:
        bloques = _sin_margenes(bloques, pagina.alto, solo_folios=not op.sin_margenes)
    if op.titulos and _escala is None:
        _escala = _escala_titulos([pagina], op)
    tablas = _tablas_de_pagina(pagina, op)
    if not bloques:
        # sin geometría utilizable: texto plano confiable en orden de lectura
        cuerpo = "\n".join(_texto_md(_plano(linea.texto))
                           for linea in lineas_confiables(pagina)
                           if linea.texto)
        return "\n\n".join(p for p in [cuerpo, *(md for md, _, _ in tablas)] if p)

    regiones = [region for _, region, suprime in tablas if suprime and region]
    if regiones:
        campos = [campo for campo in campos
                  if not _campo_en_regiones(campo, regiones)]
    if op.frases:
        campos = _sin_continuaciones(bloques, campos)
    alto_pagina = _cuerpo_de(bloques)
    emitidas: set[int] = set()
    # Un campo lo reclama por geometría CUALQUIER bloque cuya envolvente
    # contenga el centro de su etiqueta; con bloques que se solapan (p.ej. un
    # título centrado ensancha la envolvente del bloque izquierdo hasta cubrir
    # la columna derecha) un mismo campo caía en dos bloques y se emitía dos
    # veces. Se lleva el conjunto de campos YA emitidos a lo largo de la página
    # para que cada par etiqueta→valor salga UNA sola vez (sus líneas fuente se
    # siguen callando en el bloque que lo re-reclame: no reaparecen como texto).
    emitidos_campos: set[int] = set()
    piezas = [_render_bloque_con_tablas(bloque, campos, alto_pagina, tablas,
                                        emitidas, emitidos_campos, op, _escala)
              for bloque in bloques]
    piezas += [md for i, (md, _, _) in enumerate(tablas) if i not in emitidas]
    if op.frases:
        piezas = _unir_frases(piezas, bloques)
    piezas = [pieza for pieza in piezas if pieza]
    if op.listas != "off":
        piezas = _juntar_listas(piezas, op.listas)
    return "\n\n".join(piezas)


# ------------------------------- por bloque -------------------------------


def _basura_de_figura(pagina: Pagina, regiones) -> set[int]:
    """Ids de las líneas que son tinta de dibujo leída como texto (``salidas.basura_figuras``): no se escriben en el Markdown."""
    from legereocr.salidas.basura_figuras import basura_figura_md_activa, lineas_de_basura

    if not basura_figura_md_activa():
        return set()
    cajas = [tuple(r.caja) for r in regiones if getattr(r, "clase", "") in FIGURAS]
    return {id(ln) for ln in lineas_de_basura(pagina, None, cajas)}


def _bloques_y_campos(pagina: Pagina, op: OpcionesMd) -> tuple[list[Bloque], list[Campo]]:
    """Los bloques de la capa relacional o, con ``op.regiones`` y regiones en la página, los de la red de layout."""
    bloques, campos = relaciones.de_pagina(pagina)
    regiones = getattr(pagina, "regiones", None)
    if op.regiones is not None and regiones:
        confiables = lineas_confiables(pagina)
        malas = _basura_de_figura(pagina, regiones)
        if malas:
            confiables = [ln for ln in confiables if id(ln) not in malas]
        por_regiones = bloques_por_regiones(confiables, bloques, regiones, op.regiones)
        if por_regiones:
            figuras = [b.caja for b in por_regiones if isinstance(b, BloqueFigura)]
            if figuras:
                # el texto de una figura no arma campos: los números de un eje no son datos. La caja de una figura
                # es la unión de sus líneas y puede envolver un párrafo de texto (marca de agua, logo y pie):
                # un campo cuya etiqueta cae en una caja MENOR que no es figura es de ese texto y se conserva
                otras = [b.caja for b in por_regiones if not isinstance(b, BloqueFigura)]
                campos = [c for c in campos if not _campo_de_figura(c, figuras, otras)]
            # un par cuya etiqueta y cuyo valor quedaron en bloques de regiones distintos (dos columnas que la
            # geometría emparejó fila a fila) saldría dos veces: como valor del campo y como texto de su bloque
            campos = [c for c in campos if _campo_en_un_bloque(c, por_regiones)]
            return promover_subtitulos(por_regiones, lineas_confiables(pagina), op.regiones, op.estilos), campos
    if op.titulo_geo_min > 0:
        bloques = _sin_falsos_titulos(bloques, op.titulo_geo_min)
    if op.regiones is not None:     # ruta por geometría: los bloques de texto también pueden esconder un subtítulo numerado
        bloques = promover_subtitulos(bloques, lineas_confiables(pagina), op.regiones, op.estilos)
    return bloques, campos


_RE_VINETA_TIPO = re.compile(r"^[•·▪‣◦∙○●]\s*(?=\S)", re.M)
_RE_ORDINAL = re.compile(r"^(\d{1,3})[.)] \S")


def _juntar_listas(piezas: list[str], modo: str) -> list[str]:
    """Párrafos que ya son ítems de lista (viñeta tipográfica o numeración consecutiva) pasan a lista de Markdown.

    Separados por línea en blanco, ``1. a`` / ``2. b`` salen como una lista «suelta» y los ``•`` como párrafos; juntos
    por un salto simple son una lista apretada y las viñetas, ``- ``."""
    if modo in ("vin", "todo"):
        piezas = [_RE_VINETA_TIPO.sub("- ", p) if _RE_VINETA_TIPO.match(p) else p for p in piezas]
    salida: list[str] = []
    previo_num: int | None = None          # número del último ítem ordinal juntado
    previo_vin = False
    for p in piezas:
        m = _RE_ORDINAL.match(p) if modo in ("num", "todo") else None
        vin = p.startswith("- ") and modo in ("vin", "todo")
        if m and salida and previo_num is not None and int(m.group(1)) == previo_num + 1:
            salida[-1] += "\n" + p
        elif vin and salida and previo_vin:
            salida[-1] += "\n" + p
        else:
            salida.append(p)
        previo_num = int(m.group(1)) if m else None
        previo_vin = vin
    return salida


def _sin_falsos_titulos(bloques: list[Bloque], minimo: float) -> list[Bloque]:
    """Ruta por geometría: el tipado marca título por ALTURA de caja (ruido ±0.1 y descendentes); medida por ANCHO de
    letra (ruido 0.05) muchos no pasan del tamaño del cuerpo. Un título sin numeración de sección y de ese tamaño es
    texto corrido con la caja alta: vuelve a párrafo."""
    if not any(b.tipo == "titulo" for b in bloques):
        return bloques
    cuerpo = _cuerpo_de(bloques)
    if cuerpo <= 0:
        return bloques
    salida = []
    for b in bloques:
        plano = " ".join(b.texto().split()) if b.tipo == "titulo" else ""
        if (b.tipo == "titulo" and not profundidad_numeracion(plano)
                and (_ratio_titulo(b, cuerpo) < minimo or not parece_titulo(plano))):
            b = Bloque(tipo="parrafo", caja=b.caja, lineas=b.lineas)
        salida.append(b)
    return salida


def _sin_margenes(bloques: list[Bloque], alto_pagina: float, solo_folios: bool = False) -> list[Bloque]:
    """Los bloques sin las líneas de cabecera, pie y folio (copias: no muta la página).

    ``solo_folios``: quita únicamente los números de página sueltos de la franja extrema."""
    salida = []
    for bloque in bloques:
        lineas = [ln for ln in bloque.lineas
                  if not (es_margen(ln, alto_pagina) and (not solo_folios or es_numero_pagina(ln.texto)))]
        if len(lineas) == len(bloque.lineas):
            salida.append(bloque)
        elif lineas:
            salida.append(_sub_bloque(bloque, lineas))
    return salida


def _parrafo_con_reglas(lineas: list[Linea]) -> list[str]:
    """Un párrafo como piezas de Markdown; un renglón separador (``=====``) parte el párrafo y sale como ``---``.

    La partición en párrafos es la de siempre: solo el renglón separador deja de fluir dentro de la frase."""
    if not separadores_activo() or not any(es_separador(ln.texto) for ln in lineas):
        return [reglas_en_texto(_texto_md(texto_parrafo(_lineas_planas(lineas))))]
    piezas: list[str] = []
    tramo: list[Linea] = []
    for ln in lineas:
        if es_separador(ln.texto):
            if tramo:
                piezas.append(_texto_md(texto_parrafo(_lineas_planas(tramo))))
                tramo = []
            piezas.append("---")
        else:
            tramo.append(ln)
    if tramo:
        piezas.append(_texto_md(texto_parrafo(_lineas_planas(tramo))))
    return piezas


def _render_bloque(bloque: Bloque, campos: list[Campo],
                   alto_pagina: float,
                   emitidos_campos: set[int] | None = None,
                   op: OpcionesMd | None = None,
                   escala: Escala | None = None) -> str:
    if bloque.tipo == "titulo":
        return _render_titulo(bloque, alto_pagina, escala)
    if bloque.tipo == "lista":
        return _render_lista(bloque)
    if bloque.tipo == "tabla":
        return _render_monoespaciado(bloque)
    if isinstance(bloque, BloqueFigura):
        modo = op.regiones.figura if op is not None and op.regiones is not None else "texto"
        if modo in ("etiquetas", "rotulo"):
            palabras = texto_figura(bloque.lineas, sin_numeros=modo == "etiquetas")
            return f"Figura: {_texto_md(palabras)}" if palabras else ""
        return _texto_md(_texto_bloque(bloque))
    en_bloque = [campo for campo in campos if _campo_en_bloque(campo, bloque)]
    if en_bloque:
        if emitidos_campos is None:
            emitidos_campos = set()
        # ``cubren`` = todos los campos cuya etiqueta cae en el bloque (callan
        # sus líneas fuente); ``emitir`` = solo los aún no emitidos en la página
        # (los demás ya salieron en otro bloque que se solapaba — sus líneas se
        # callan igual, pero el ``**Etiqueta:** valor`` no se repite).
        emitir = [campo for campo in en_bloque if id(campo) not in emitidos_campos]
        emitidos_campos.update(id(campo) for campo in emitir)
        return _render_campos(bloque, emitir, en_bloque, frases=op is not None and op.frases)
    if op is not None and op.parrafos and bloque.tipo == "parrafo" and not isinstance(bloque, BloqueRegion):
        return "\n\n".join(pieza for p in partir_parrafos(bloque.lineas) for pieza in _parrafo_con_reglas(p))
    return reglas_en_texto(_texto_md(_texto_bloque(bloque)))


class _Cuerpo(float):
    """Altura mediana de las líneas de la página (un ``float``) más el ancho y el avance de letra de las de cuerpo."""

    def __new__(cls, alto: float, ancho: float = 0.0, avance_letras: int = 0):
        obj = super().__new__(cls, alto)
        obj.ancho, obj.avance_letras = ancho, avance_letras
        return obj


def _cuerpo_de(bloques: list[Bloque]) -> _Cuerpo:
    alto = median(ln.caja[3] - ln.caja[1] for b in bloques for ln in b.lineas)
    lineas = [ln for b in bloques if b.tipo != "titulo" for ln in b.lineas] or [ln for b in bloques for ln in b.lineas]
    return _Cuerpo(alto, sum(ln.caja[2] - ln.caja[0] for ln in lineas), sum(avance(ln.texto) for ln in lineas))


def _ratio_titulo(bloque: Bloque, cuerpo: float) -> float:
    """Tamaño del título relativo al cuerpo: por ancho de letra; por altura de caja solo si falta el texto."""
    ancho = sum(ln.caja[2] - ln.caja[0] for ln in bloque.lineas)
    r = tamano_relativo(ancho, sum(avance(ln.texto) for ln in bloque.lineas),
                        getattr(cuerpo, "ancho", 0.0), getattr(cuerpo, "avance_letras", 0))
    if r is not None:
        return r
    return ratio_medido(median(ln.caja[3] - ln.caja[1] for ln in bloque.lineas), float(cuerpo))


def _render_titulo(bloque: Bloque, alto_pagina: float, escala: Escala | None = None) -> str:
    alto = median(linea.caja[3] - linea.caja[1] for linea in bloque.lineas)
    plano = " ".join(bloque.texto().split())
    if escala is not None and alto_pagina > 0:
        marca = "#" * escala.nivel(plano, _ratio_titulo(bloque, alto_pagina))
    else:
        marca = "#" if alto_pagina > 0 and alto >= _FACTOR_TITULO_H1 * alto_pagina else "##"
    return f"{marca} {_texto_md(plano)}"


def _profundidad_de_dominio(nombre: str | None):
    """``profundidad_titulo`` del paquete de dominio pedido (opcional en el contrato), o ``None``."""
    if not nombre:
        return None
    from legereocr import dominios   # perezoso: sin ``dominio`` el núcleo no lo carga
    return getattr(dominios.obtener(nombre), "profundidad_titulo", None)


def _escala_titulos(paginas: list[Pagina], op: OpcionesMd) -> Escala:
    """Escala de niveles con los títulos de TODAS las páginas (nivel de documento)."""
    observaciones = []
    for pagina in paginas:
        if not pagina.lineas:
            continue
        op_p = _op_pagina(pagina, op)
        bloques, _ = _bloques_y_campos(pagina, op_p)
        if op_p.sin_margenes or op_p.sin_folios:
            bloques = _sin_margenes(bloques, pagina.alto, solo_folios=not op_p.sin_margenes)
        if not bloques:
            continue
        cuerpo = _cuerpo_de(bloques)
        if cuerpo <= 0:
            continue
        for b in bloques:
            if b.tipo == "titulo":
                observaciones.append(Observacion(" ".join(b.texto().split()), _ratio_titulo(b, cuerpo)))
    return construir(observaciones, _profundidad_de_dominio(op.dominio), SALTO_CLASE_ANCHO,
                     numerados_cuerpo=op.regiones is not None and op.regiones.sub_niveles)


def _render_lista(bloque: Bloque) -> str:
    filas = []
    for fila in filas_visuales(bloque.lineas):
        texto = " ".join(_plano(seg.texto) for seg in fila).strip()
        sin_vineta = _RE_VINETA.sub("", texto)
        # La detección de viñeta/numeración usa el texto CRUDO; el contenido se
        # neutraliza solo al emitirlo (la viñeta y el "- " los ponemos nosotros).
        if sin_vineta != texto and sin_vineta:
            marca, contenido = "- ", sin_vineta          # viñeta tipográfica → "-"
        elif re.match(r"^\s*\(?\d{1,3}[.)°]", texto):
            marca, contenido = "", texto                 # numeración: se conserva
        else:
            marca, contenido = None, texto
        filas.append((marca, contenido, min(seg.caja[0] for seg in fila),
                      median(seg.caja[3] - seg.caja[1] for seg in fila)))
    hay_marcas = any(f[0] is not None for f in filas)
    items: list[list[str]] = []
    x_marca = None
    for marca, contenido, x0, alto in filas:
        # renglón sin viñeta que arranca a la derecha de la viñeta del ítem anterior: es su continuación
        if marca is None and hay_marcas and items and x_marca is not None and x0 > x_marca + 0.5 * alto:
            items[-1][1] = unir_renglones(items[-1][1], contenido)
            continue
        if marca is not None:
            x_marca = x0
        items.append(["- " if marca is None else marca, contenido])
    return "\n".join(f"{m}{_texto_md(c)}" for m, c in items)


def _render_campos(bloque: Bloque, campos: list[Campo],
                   campos_cubren: list[Campo] | None = None, frases: bool = False) -> str:
    """``**Etiqueta:** valor`` por campo + las líneas que ningún campo cubre.

    Se recorre fila visual a fila visual: los campos cuya etiqueta vive en la
    fila salen primero (en su orden), después el texto libre de la fila — el
    flujo de lectura del formulario se conserva. Un campo cuya etiqueta no
    casa con ninguna fila (defensivo) sale al final.

    ``campos`` son los que se EMITEN como ``**Etiqueta:** valor``;
    ``campos_cubren`` (default = ``campos``) son los que CALLAN sus líneas
    fuente del texto libre. Difieren cuando un campo ya se emitió en otro
    bloque solapado: sus líneas siguen calladas aquí pero no se repite el par.

    ``frases``: si la fila trae texto libre ANTES o DESPUÉS del par («D/Dª ____ , con domicilio en: ____ , de la
    población»), sale UN renglón en el orden de la fila con el par en línea; y un renglón libre que arranca con coma
    o en minúscula (la frase sigue) se une al anterior en vez de ser un renglón huérfano.
    """
    cubren = campos if campos_cubren is None else campos_cubren
    renglones: list[str] = []
    es_campo: list[bool] = []      # el renglón abre un par (o una frase con el par en línea)
    emitidos: set[int] = set()
    for fila in filas_visuales(bloque.lineas):
        libres_seg = [seg for seg in fila if not _linea_cubierta(seg, cubren)]
        libres = [_texto_md(_plano(seg.texto)) for seg in libres_seg]
        en_fila = [i for i, campo in enumerate(campos)
                   if i not in emitidos and _campo_arranca_en_fila(campo, fila)]
        if frases and libres_seg and len(en_fila) == 1:
            campo = campos[en_fila[0]]
            x_campo = campo.caja_etiqueta[0]
            antes = [seg for seg in libres_seg if seg.caja[0] < x_campo]
            despues = [seg for seg in libres_seg if seg.caja[0] >= x_campo]
            # solo es frase si el texto de antes queda a media frase y el de después la continúa
            if ((not antes or _termina_en_frase(antes[-1].texto))
                    and (not despues or _es_continuacion(despues[0].texto))):
                emitidos.add(en_fila[0])
                partes = [_texto_md(_plano(seg.texto)) for seg in antes] + [_campo_md(campo)]                     + [_texto_md(_plano(seg.texto)) for seg in despues]
                renglones.append(" ".join(partes))
                es_campo.append(True)
                continue
        for i in en_fila:
            renglones.append(_campo_md(campos[i]))
            es_campo.append(True)
            emitidos.add(i)
        if libres:
            texto = " ".join(libres)
            if frases and renglones and texto.lstrip().startswith(",") and _admite_continuacion(renglones[-1]):
                renglones[-1] += " " + texto
            else:
                renglones.append(texto)
                es_campo.append(False)
    restantes = [_campo_md(campo) for i, campo in enumerate(campos) if i not in emitidos]
    renglones += restantes
    es_campo += [True] * len(restantes)
    # cada par arranca renglón con un salto duro («  \n»): con un salto simple el Markdown renderizado pegaba
    # «**Objeto:** … **Valor:** …» en un renglón. Párrafos aparte (\n\n) empeoraban el texto de OmniDocBench
    # (ajuste 0.0707 → 0.0722). Un renglón libre que continúa el valor anterior («…CINCUENTA MIL» / «PESOS M/CTE»)
    # sigue con salto simple: se lee como la misma frase.
    salida = renglones[:1]
    for k in range(1, len(renglones)):
        sigue = not es_campo[k] and _admite_continuacion(renglones[k - 1])
        salida.append(("\n" if sigue else "  \n") + renglones[k])
    return "".join(salida)


# ----------------------- frase de formulario (defecto G3) -----------------------

_TERMINALES = ".:;?!"
# una etiqueta que continúa la frase es una palabra de enlace («en», «de», «con»): corta; las minúsculas largas son etiquetas
_MAX_PALABRAS_CONTINUACION = 2
_MAX_CHARS_CONTINUACION = 14


def _es_continuacion(texto: str) -> bool:
    """El texto sigue una frase: arranca con coma o con letra minúscula."""
    t = texto.lstrip()
    return bool(t) and (t[0] == "," or (t[0].isalpha() and t[0].islower()))


def _admite_continuacion(previo: str) -> bool:
    """El texto previo no cerró la frase (no acaba en punto, dos puntos, ; ? !) ni es título/lista/tabla/código."""
    p = previo.rstrip()
    if not p or p[-1] in _TERMINALES:
        return False
    return not p.lstrip().startswith(("#", "- ", "|", "`", ">"))


def _unir_frases(piezas: list[str], bloques: list[Bloque]) -> list[str]:
    """Une al bloque anterior el bloque de texto que continúa su frase.

    Arranca con coma (la frase sigue seguro) o con minúscula, uno de los dos bloques es de formulario (la prosa de columnas
    la reparte el orden de lectura, no esta regla: medido en OmniDocBench) Y el bloque previo llega hasta el borde derecho del texto de
    la página (el renglón se cortó por el ancho, no porque acabara); en ambos casos el previo no cerró con ``. : ; ? !``.
    Solo entre bloques de texto o formulario."""
    derecha = max((b.caja[2] for b in bloques), default=0.0)
    salida: list[str] = []
    previo: Bloque | None = None
    for i, pieza in enumerate(piezas):
        bloque = bloques[i] if i < len(bloques) else None
        if (salida and pieza and bloque is not None and previo is not None
                and bloque.tipo in ("parrafo", "campo_formulario") and previo.tipo in ("parrafo", "campo_formulario")
                and _es_continuacion(pieza) and _admite_continuacion(salida[-1])
                and (pieza.lstrip().startswith(",")
                     or ("campo_formulario" in (bloque.tipo, previo.tipo)
                         and _termina_en_frase(salida[-1].splitlines()[-1]) and len(salida[-1].splitlines()[-1]) >= 20
                         and _llega_al_borde(previo, derecha)))):
            salida[-1] += " " + pieza.lstrip()
        else:
            salida.append(pieza)
            if pieza and bloque is not None:
                previo = bloque
    return salida


def _llega_al_borde(bloque: Bloque, derecha: float) -> bool:
    """El último renglón del bloque llega al 85 % o más del ancho de texto de la página (se cortó por el margen)."""
    filas = filas_visuales(bloque.lineas)
    if not filas or derecha <= 0:
        return False
    ultimo = max(seg.caja[2] for seg in filas[-1])
    return ultimo >= 0.85 * derecha


def _sin_continuaciones(bloques: list[Bloque], campos: list[Campo]) -> list[Campo]:
    """Quita los «campos» que son la continuación de una frase: etiqueta en minúscula que arranca su fila justo
    después de un renglón de texto libre que no cerró (``en`` tras «..., con domicilio»).

    Un renglón que sigue a un par («Nombre: Juan» y luego «tel: 123») NO cuenta: el renglón previo acaba en un valor
    de campo, no en texto libre."""
    if not campos:
        return campos
    quitar: set[int] = set()
    previo: Linea | None = None          # último segmento del renglón anterior (en orden de lectura)
    for bloque in bloques:
        for fila in filas_visuales(bloque.lineas):
            primero = fila[0]
            for i, campo in enumerate(campos):
                if i in quitar or not _campo_arranca_en_fila(campo, [primero]):
                    continue
                inicial = next((c for c in campo.etiqueta if c.isalpha()), "")
                if (inicial.islower() and len(campo.etiqueta.split()) <= _MAX_PALABRAS_CONTINUACION
                        and len(campo.etiqueta) <= _MAX_CHARS_CONTINUACION and previo is not None and not _linea_cubierta(previo, campos)
                        and _admite_continuacion(previo.texto)
                        and _termina_en_frase(previo.texto)):
                    quitar.add(i)
            previo = fila[-1]
    return [c for i, c in enumerate(campos) if i not in quitar]


def _termina_en_frase(texto: str) -> bool:
    """El renglón acaba a media frase: su última palabra es minúscula o va seguida de coma (no un título en mayúsculas)."""
    t = texto.rstrip()
    if not t:
        return False
    if t[-1] == ",":
        return True
    if t[-1] in _TERMINALES:             # «Full course title:» es una etiqueta vacía, no media frase
        return False
    ultima = t.split()[-1]
    return any(c.isalpha() for c in ultima) and ultima[0].islower()


def _campo_md(campo: Campo) -> str:
    """``**Etiqueta:** valor`` con etiqueta y valor neutralizados (HTML/enlaces)."""
    return f"**{_texto_md(_plano(campo.etiqueta))}:** {_texto_md(_plano(campo.valor))}"


def _valla_segura(cuerpo: str) -> str:
    """Valla de backticks que ``cuerpo`` NO puede cerrar prematuramente.

    El cuerpo es texto OCR HOSTIL (lo controla el atacante, incluida su
    geometría): una celda cuyo texto es exactamente ``` y que cae SOLA en su
    fila visual aterriza como una línea ``` a columna 0, que en CommonMark
    CIERRA un bloque ```` ```text ```` — el texto siguiente quedaría FUERA del
    código y se renderizaría como HTML/Markdown vivo (XSS confirmado con el
    render real, PoC ``benchmark/seguridad/_poc_mono2.py``). La valla de cierre
    debe tener AL MENOS tantos backticks como la de apertura (regla CommonMark
    independiente del renderer): abrimos con una más larga que el run de
    backticks MÁS LARGO del cuerpo, así ninguna línea del cuerpo es una valla
    de cierre válida y el contenido queda íntegro DENTRO del bloque (sin
    escapar nada: la geometría monoespaciada se conserva byte a byte). El info
    string ``text`` lo emitimos nosotros y no lleva backticks (válido).
    """
    mas_largo = max((len(run) for run in re.findall(r"`+", cuerpo)), default=0)
    return "`" * max(3, mas_largo + 1)


def _render_monoespaciado(bloque: Bloque) -> str:
    """Bloque tabla SIN estructura de nivel 3: layout monoespaciado en código.

    Reutiliza la proyección a cuadrícula de ``salidas.layout_texto`` sobre
    una página sintética con solo las líneas del bloque. La valla se dimensiona
    para que el texto OCR hostil no pueda romper el bloque de código
    (``_valla_segura``: defensa contra la ruptura de valla por ``` a col 0).
    """
    from legereocr.salidas.layout_texto import layout_texto_pagina
    from legereocr.tipos import Transformacion

    falsa = Pagina(indice=0, ancho=0, alto=0, lineas=list(bloque.lineas),
                   transformacion=Transformacion())
    cuerpo = _RE_CONTROLES_MD.sub("", layout_texto_pagina(falsa))     # antes de medir la valla: quitar un control
    if not cuerpo:                                                     # puede juntar dos tiradas de comillas
        return ""
    valla = _valla_segura(cuerpo)
    return f"{valla}text\n{cuerpo}\n{valla}"


# ----------------------- tablas del nivel 3 (opcional) -----------------------


def _tablas_de_pagina(pagina: Pagina, op: OpcionesMd | None = None) -> list[tuple[str, tuple | None, bool]]:
    """``[(markdown, region | None, suprime_texto)]`` de ``Pagina.tablas``.

    Punto de integración del nivel 3: duck typing sobre ``encabezados`` /
    ``registros`` / ``caja``/``region`` / ``dudosa`` (dataclass o dict) — este
    módulo no conoce el tipo concreto del módulo de tablas y no falla si aún
    no existe. Una tabla sin estructura serializable se ignora; una DUDOSA
    (la verificación geométrica del módulo discrepó) no gana el derecho de
    callar texto: ``suprime_texto=False`` la manda al final de la página con
    el texto original intacto.
    """
    resultado = []
    for tabla in (getattr(pagina, "tablas", None) or []):
        md = _tabla_markdown(tabla)
        if md is None:
            continue
        caja = _atributo(tabla, "caja") or _atributo(tabla, "region")
        region = None
        if caja is not None and len(tuple(caja)) == 4:
            region = tuple(float(v) for v in caja)
        if region is not None and _tabla_pierde_texto(pagina, md, region):
            continue
        if op is not None and op.prosa_tabla and _tabla_es_prosa(tabla, pagina):
            continue
        suprime = region is not None and not bool(_atributo(tabla, "dudosa"))
        titulo = str((_atributo(tabla, "verificacion") or {}).get("titulo") or "").strip()
        if titulo and not _titulo_ya_emitido(pagina, titulo, region if suprime else None):
            md = _texto_md(titulo) + "\n\n" + md     # la fila de título combinada no es encabezado ni queda en las celdas
        resultado.append((md, region, suprime))
    resultado.extend(_formulas_de_pagina(pagina))
    return resultado


# Una «tabla» de prosa (texto en columnas que el módulo de tablas tomó por rejilla): ocupa buena parte
# de la página, tiene pocas columnas, muchas celdas largas de varias palabras y casi sin cifras.
_PROSA_MIN_AREA = 0.30
_PROSA_MIN_CELDAS = 20
_PROSA_PALABRAS_CELDA = 6.0
_PROSA_MAX_COLUMNAS = 4
_PROSA_MAX_FRACCION_NUMERICA = 0.15


def _titulo_ya_emitido(pagina: Pagina, titulo: str, region: tuple | None) -> bool:
    """¿El título de la tabla sale ya como texto? Sí si alguna línea que lo trae queda FUERA de la región que calla la
    tabla (o si la tabla no calla nada): repetirlo lo duplicaría. Dentro de la región se suprime con la fila."""
    plano = " ".join(titulo.split()).casefold()
    for linea in pagina.lineas:
        if plano in " ".join(linea.texto.split()).casefold():
            if region is None or _fraccion_dentro(linea.caja, region) < _FRACCION_CUBIERTA_TABLA:
                return True
    return False


def _tabla_es_prosa(tabla, pagina: Pagina) -> bool:
    celdas = [str(_atributo(c, "texto") or "") for c in (_atributo(tabla, "celdas") or [])]
    celdas = [c for c in celdas if c.strip()]
    columnas = _atributo(tabla, "n_columnas") or _atributo(tabla, "n_cols") or 0
    if len(celdas) < _PROSA_MIN_CELDAS or not columnas or columnas > _PROSA_MAX_COLUMNAS:
        return False
    region = _atributo(tabla, "region") or _atributo(tabla, "caja")
    if not region or pagina.ancho <= 0 or pagina.alto <= 0:
        return False
    area = (region[2] - region[0]) * (region[3] - region[1]) / (pagina.ancho * pagina.alto)
    if area < _PROSA_MIN_AREA:
        return False
    palabras = sum(len(c.split()) for c in celdas) / len(celdas)
    numericas = sum(1 for c in celdas if re.fullmatch(r"[\W\d]+", c)) / len(celdas)
    return palabras >= _PROSA_PALABRAS_CELDA and numericas <= _PROSA_MAX_FRACCION_NUMERICA


_RE_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
# Fracción mínima del texto NATIVO de la región que la tabla debe conservar.
_COBERTURA_TABLA_NATIVA = 0.98


def _tabla_pierde_texto(pagina: Pagina, md: str, region: tuple) -> bool:
    """¿La tabla, al callar el texto de su región, perdería palabras de una página NATIVA?

    En una página nativa el texto es exacto (no hay OCR que dudar): una tabla cuyos
    encabezados/spans aplanados dejan fuera palabras de la capa de texto no puede
    reemplazar a las líneas de su región. Se compara el multiconjunto de palabras de las
    líneas cuyo centro cae en la región con el de la tabla; si la cobertura baja de
    ``_COBERTURA_TABLA_NATIVA`` la tabla se descarta y el texto sigue como párrafo.
    """
    if pagina.origen_texto != "nativo":
        return False
    x0, y0, x1, y1 = region
    esperadas: dict[str, int] = {}
    for linea in pagina.lineas:
        cx, cy = (linea.caja[0] + linea.caja[2]) / 2, (linea.caja[1] + linea.caja[3]) / 2
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            for t in _RE_TOKEN.findall(linea.texto.lower()):
                esperadas[t] = esperadas.get(t, 0) + 1
    total = sum(esperadas.values())
    if not total:
        return False
    en_tabla: dict[str, int] = {}
    for t in _RE_TOKEN.findall(md.lower()):
        en_tabla[t] = en_tabla.get(t, 0) + 1
    conservadas = sum(min(n, en_tabla.get(t, 0)) for t, n in esperadas.items())
    return conservadas / total < _COBERTURA_TABLA_NATIVA


def _latex_md(latex: str) -> str:
    r"""LaTeX de una fórmula listo para ir entre ``$$``: sin marcado activo.

    El LaTeX sale de un modelo que lee píxeles ajenos: ``<``/``>`` se vuelven ``\lt``/``\gt``
    (equivalentes en MathJax/KaTeX) y ``](`` pierde su adyacencia, para que ni HTML ni la
    sintaxis de enlace puedan activarse; un ``$`` o una línea en blanco cerrarían el bloque.
    """
    limpio = latex.replace("<", "\\lt ").replace(">", "\\gt ").replace("](", "] (")
    limpio = re.sub(r"(?<!\\)((?:\\\\)*)\$", r"\1\\$", limpio).replace("\r", " ")   # solo el «$» sin escapar
    return "\n".join(r.strip() for r in limpio.split("\n") if r.strip())


def _formulas_de_pagina(pagina: Pagina) -> list[tuple[str, tuple | None, bool]]:
    """Fórmulas del módulo opcional (``Pagina.formulas``) como bloques ``$$...$$`` que callan su región."""
    resultado = []
    for formula in (getattr(pagina, "formulas", None) or []):
        latex = _latex_md(formula.latex)
        if latex:
            resultado.append((f"$$\n{latex}\n$$", tuple(float(v) for v in formula.caja), True))
    return resultado


def _render_bloque_con_tablas(bloque: Bloque, campos: list[Campo],
                              alto_pagina: float,
                              tablas: list[tuple[str, tuple | None, bool]],
                              emitidas: set[int],
                              emitidos_campos: set[int] | None = None,
                              op: OpcionesMd | None = None,
                              escala: Escala | None = None) -> str:
    """Render del bloque con las tablas del nivel 3 INTERCALADAS por línea.

    Cada línea cubierta (≥ ``_FRACCION_CUBIERTA_TABLA`` de su área) por la
    región de una tabla supresora se calla — la tabla la representa — y la
    tabla se emite UNA vez, en el lugar de la primera línea que cubre. Las
    líneas libres se re-renderizan en sub-bloques que conservan tipo y orden
    (un bloque formulario+tabla fundidos no se duplica: medido en la prueba
    de tarea). Sin líneas cubiertas, el camino de siempre (`_render_bloque``).
    """
    tramos: list[tuple[str, object]] = []
    libres: list[Linea] = []
    for linea in bloque.lineas:
        indice = _tabla_que_cubre(linea, tablas)
        if indice is None:
            libres.append(linea)
            continue
        if libres:
            tramos.append(("lineas", libres))
            libres = []
        if not tramos or tramos[-1] != ("tabla", indice):
            tramos.append(("tabla", indice))
    if not any(tipo == "tabla" for tipo, _ in tramos):
        return _render_bloque(bloque, campos, alto_pagina, emitidos_campos, op, escala)
    if libres:
        tramos.append(("lineas", libres))
    partes: list[str] = []
    for tipo, contenido in tramos:
        if tipo == "tabla":
            if contenido not in emitidas:
                emitidas.add(contenido)
                partes.append(tablas[contenido][0])
        else:
            partes.append(_render_bloque(_sub_bloque(bloque, contenido),
                                         campos, alto_pagina, emitidos_campos, op, escala))
    return "\n\n".join(parte for parte in partes if parte)


def _sub_bloque(bloque: Bloque, lineas: list[Linea]) -> Bloque:
    """Copia del bloque con SOLO estas líneas y la envolvente recalculada
    (la caja decide qué campos pertenecen al bloque en ``_campo_en_bloque``)."""
    caja = (min(ln.caja[0] for ln in lineas), min(ln.caja[1] for ln in lineas),
            max(ln.caja[2] for ln in lineas), max(ln.caja[3] for ln in lineas))
    return (BloqueFigura if isinstance(bloque, BloqueFigura) else Bloque)(tipo=bloque.tipo, caja=caja, lineas=lineas)


def _tabla_que_cubre(linea: Linea,
                     tablas: list[tuple[str, tuple | None, bool]]) -> int | None:
    for i, (_, region, suprime) in enumerate(tablas):
        if (suprime and region
                and _fraccion_dentro(linea.caja, region) >= _FRACCION_CUBIERTA_TABLA):
            return i
    return None


def _campo_en_regiones(campo: Campo, regiones: list[tuple]) -> bool:
    """¿El campo (etiqueta O valor) vive dentro de una tabla supresora?

    Esos pares salieron de líneas que la tabla ya representa celda a celda:
    emitirlos además como ``**Etiqueta:** valor`` duplicaría el dato.
    """
    for region in regiones:
        for caja in (campo.caja_etiqueta, campo.caja_valor):
            cx, cy = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2
            if region[0] <= cx <= region[2] and region[1] <= cy <= region[3]:
                return True
    return False


def _atributo(objeto, nombre: str):
    if isinstance(objeto, dict):
        return objeto.get(nombre)
    return getattr(objeto, nombre, None)


def _tabla_markdown(tabla) -> str | None:
    """Tabla Markdown desde ``encabezados`` + ``registros``; None si no los trae.

    Si el objeto trae su propio ``markdown()`` (la ``Tabla`` del módulo de
    tablas lo expone) se usa ese — su dueño sabe aplanar spans mejor que
    nosotros; el constructor genérico queda para dicts y objetos ajenos.
    """
    propio = getattr(tabla, "markdown", None)
    if callable(propio):
        md = propio()
        if md:
            return md
    encabezados = _atributo(tabla, "encabezados")
    registros = _atributo(tabla, "registros")
    if not encabezados or registros is None:
        return None
    # Los registros vienen keyados por el encabezado CRUDO ('A|B'); escapar para
    # mostrar ('A\|B') y luego buscar con esa clave perdería la columna (y con
    # encabezados que colisionan tras escapar, cruzaría valores). Se conserva la
    # clave cruda para la búsqueda y se escapa SOLO la celda que se imprime.
    crudos = list(encabezados)
    display = [_celda(c) for c in crudos]
    filas = []
    for registro in registros:
        if isinstance(registro, dict):
            filas.append([_celda(registro.get(col, "")) for col in crudos])
        elif is_dataclass(registro):
            filas.append([_celda(getattr(registro, col, "")) for col in crudos])
        else:
            filas.append([_celda(v) for v in registro])
    lineas = ["| " + " | ".join(display) + " |",
              "| " + " | ".join("---" for _ in display) + " |"]
    lineas += ["| " + " | ".join(fila) + " |" for fila in filas]
    return "\n".join(lineas)


def _celda(valor) -> str:
    if isinstance(valor, dict):                    # celda enriquecida del nivel 3
        valor = valor.get("texto", valor.get("valor", ""))
    # ``|`` rompe la tabla Markdown; ``\n`` también (cada celda en una línea);
    # ``_texto_md`` neutraliza el HTML/enlaces hostiles del contenido.
    # el ``|`` se escapa DESPUÉS: ``_texto_md`` duplicaría la barra de un ``\|`` ya escapado
    return _texto_md(str(valor).replace("\n", " ").strip()).replace("|", "\\|")


# ------------------------------- geometría -------------------------------


def _fraccion_dentro(caja: tuple[float, float, float, float],
                     marco: tuple[float, float, float, float]) -> float:
    area = (caja[2] - caja[0]) * (caja[3] - caja[1])
    if area <= 0:
        return 0.0
    ix = max(0.0, min(caja[2], marco[2]) - max(caja[0], marco[0]))
    iy = max(0.0, min(caja[3], marco[3]) - max(caja[1], marco[1]))
    return ix * iy / area


def _campo_de_figura(campo: Campo, figuras: list[tuple], otras: list[tuple]) -> bool:
    """¿La etiqueta del campo vive en una figura (y no en un bloque más pequeño que no lo es)?"""
    cx = (campo.caja_etiqueta[0] + campo.caja_etiqueta[2]) / 2
    cy = (campo.caja_etiqueta[1] + campo.caja_etiqueta[3]) / 2

    def menor(cajas: list[tuple]) -> float:
        return min(((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in cajas if x0 <= cx <= x1 and y0 <= cy <= y1),
                   default=float("inf"))

    en_figura = menor(figuras)
    return en_figura != float("inf") and en_figura <= menor(otras)


def _campo_en_un_bloque(campo: Campo, bloques: list) -> bool:
    """¿Algún bloque con líneas contiene a la vez el centro de la etiqueta y el del valor del campo?"""
    cx_e = (campo.caja_etiqueta[0] + campo.caja_etiqueta[2]) / 2
    cy_e = (campo.caja_etiqueta[1] + campo.caja_etiqueta[3]) / 2
    cx_v = (campo.caja_valor[0] + campo.caja_valor[2]) / 2
    cy_v = (campo.caja_valor[1] + campo.caja_valor[3]) / 2
    for bloque in bloques:
        if isinstance(bloque, BloqueFigura) or not getattr(bloque, "lineas", None):
            continue
        x0, y0, x1, y1 = bloque.caja
        if x0 <= cx_e <= x1 and y0 <= cy_e <= y1 and x0 <= cx_v <= x1 and y0 <= cy_v <= y1:
            return True
    return False


def _campo_en_bloque(campo: Campo, bloque: Bloque) -> bool:
    cx = (campo.caja_etiqueta[0] + campo.caja_etiqueta[2]) / 2
    cy = (campo.caja_etiqueta[1] + campo.caja_etiqueta[3]) / 2
    x0, y0, x1, y1 = bloque.caja
    return x0 <= cx <= x1 and y0 <= cy <= y1


def _campo_arranca_en_fila(campo: Campo, fila: list[Linea]) -> bool:
    """¿La etiqueta del campo vive en esta fila visual? (para emitirlo en orden)."""
    return any(_fraccion_dentro(campo.caja_etiqueta, seg.caja) >= _FRACCION_CUBIERTA
               for seg in fila)


def _linea_cubierta(linea: Linea, campos: list[Campo]) -> bool:
    for campo in campos:
        cubierto = (_fraccion_dentro(linea.caja, campo.caja_etiqueta)
                    + _fraccion_dentro(linea.caja, campo.caja_valor))
        if cubierto >= _FRACCION_CUBIERTA:
            return True
    return False

"""Bloques de Markdown a partir de las regiones de PP-DocLayoutV3 (un párrafo por región de texto).

La geometría pura de ``relaciones.bloques`` parte y funde párrafos donde la página tiene columnas, tablas
grandes o poco texto. La red de layout ya sabe qué es un bloque de texto, un título, un margen, una figura:
aquí cada línea OCR va a la región más pequeña que contiene su centro y cada región de texto da UN bloque
(``BloqueRegion``, sin partirlo por geometría). El tipo que la geometría dio a las líneas (lista, formulario)
se respeta.

Contrato: ``bloques_por_regiones`` no muta la página ni sus líneas. Si una línea cruza dos regiones de texto
(columnas pegadas) y tiene palabras con caja, se parte en sus palabras.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, replace

from legereocr.post.titulos import parece_titulo
from legereocr.tipos import Bloque, Linea

TITULOS = frozenset({"doc_title", "paragraph_title"})
TEXTO = frozenset({"text", "abstract", "content", "reference", "reference_content", "algorithm",
                   "vertical_text", "figure_title", "footnote", "vision_footnote", "aside_text"})
# Margen = cabecera, pie, folio y sus imágenes. La nota al pie (``footnote``) NO: en contratos y documentos legales lleva
# contenido (referencias, aclaraciones) y quien pide ``margen="descartar"`` no quiere perderla.
MARGENES = frozenset({"header", "footer", "number", "header_image", "footer_image"})
GRAFICAS = frozenset({"image", "chart", "seal", "header_image", "footer_image"})
FIGURAS = frozenset({"image", "chart", "seal"})     # GRAFICAS sin las de margen: lo que se dibuja en el cuerpo
FORMULAS = frozenset({"display_formula", "formula_number", "inline_formula"})
CUERPO = frozenset({"text", "abstract", "content"})   # regiones de texto de cuerpo (no margen, nota, referencia ni pie de figura)
TABLA = "table"
_COBERTURA_PARTIR = 0.15        # fracción del ancho de la línea que otra región debe cubrir para partirla


class BloqueRegion(Bloque):
    """Bloque que ES una región de layout: se emite entero, sin repartirlo en párrafos por geometría."""


class BloqueTexto(BloqueRegion):
    """Región de texto de cuerpo (``text``, ``abstract``, ``content``): la única que puede esconder un subtítulo."""


class BloqueFigura(BloqueRegion):
    """Región de imagen, gráfico o sello cuyo texto NO arma campos (los números de un eje no son datos).

    Cómo se emite lo decide ``ConfigRegiones.figura`` al renderizar."""


@dataclass(frozen=True)
class ConfigRegiones:
    huerfanas: str = "conservar"      # líneas sin región: conservar (con su bloque geométrico) | descartar
    grafico: str = "conservar"         # texto dentro de imagen/gráfico/sello: conservar | descartar
    tabla_texto: str = "conservar"    # texto de una región tabla (la tabla estructurada lo calla si es firme)
    formula: str = "conservar"         # texto dentro de fórmula de bloque: conservar | descartar
    margen: str = "conservar"         # cabecera, pie, folio y sus imágenes: conservar | descartar
    orden: str = "auto"               # orden de las regiones: el de las líneas | el de la red | auto (la red si confirma columnas)
    partir: bool = False              # partir las líneas que cruzan regiones de texto
    figura: str = "texto"             # texto de imagen/gráfico/sello: campos (previo) | texto (sin campos) | etiquetas («Figura: …» sin renglones de solo números) | rotulo («Figura: …» con todo el texto)
    inline: str = "texto"             # recuadros inline_formula: "texto" (la línea sigue en su párrafo) | "region" (la capturan: comportamiento previo)
    subtitulos: str = "cualquiera"           # encabezado numerado que la red no marcó: off | primera (1.ª línea del bloque) | cualquiera
    sub_familias: str = "decimal"     # numeración que cuenta: decimal («2.9. X») | entero (+ «3. X») | todas (+ «III. X», «B. X»)
    sub_aisladas: bool = False        # sin numeración: región de texto de UNA línea corta, sin puntuación final, antes de un párrafo (los «Continued from page N» y créditos de foto se descartan)
    sub_alto: float = 1.1             # ...y con al menos esta altura relativa a la mediana de la página (0 = sin mínimo)
    sub_palabras: tuple[int, int] = (2, 12)   # ...y con este mínimo y máximo de palabras
    sub_estricta: bool = True         # ...sin coma y que parezca título (palabras, no fórmula)
    sub_niveles: bool = True          # el título numerado del tamaño del cuerpo toma su nivel por la profundidad de la numeración
    sub_corta: float = 0.7           # la línea debe medir a lo sumo esta fracción del ancho de su columna
    sub_estilo: str = "on"           # renglón corto TODO en negrita o cursiva, distinto del cuerpo que lo rodea: on | off (solo actúa si el Markdown recibe ``estilos``)
    sub_estilo_frac: float = 0.99    # fracción de sus palabras (>= 2 letras) que debe llevar el estilo
    sub_estilo_palabras: int = 12    # máximo de palabras del renglón con estilo
    sub_estilo_extremo: str = "ambos"  # dentro de una región de varias líneas: primera | ambos (primera y última) | off
    sub_antetitulo: int = 0          # renglón aislado de hasta tantas palabras encima de un título también es título (0 = no)
    sub_rel: float = 0.0             # además del estilo: primeras o últimas líneas de una región de 4+ líneas con letra >= esta razón de la mediana del bloque (0 = no)
    sub_estilo_lista: int = 4        # tantos renglones sueltos (con o sin estilo), juntos y a la misma sangría, son una lista y no títulos (0 = no mira)
    sub_estilo_lineas: int = 2       # máximo de renglones seguidos con estilo que forman un título
    unir_anidadas: bool = True       # dos regiones de texto de la misma clase, una dentro de la otra, cuyo texto junto es UN párrafo: un solo bloque
    sub_estilo_cursiva: bool = False # la cursiva también cuenta (si no, solo negrita)


_RE_CONTINUA = re.compile(r"\b(continu\w*|cont\.|contd)\b.*(page|p\.|pg\.?|p[aá]gina|p[aá]g\.?|\d)|^(page|p[aá]gina)\s+\d|^see\b.*\bpage\b|^by\s|\b(staff|writer|reporter|correspondent|editor)\s*$|\bpages?\s+[a-z]?\d+\w*$", re.I)
_RE_SOLO_NUMEROS = re.compile(r"^[\d.,%$€£()\-+−–/:;]+$")
_PALABRAS_REJILLA = 4           # una línea con tantas palabras o más es un renglón «largo» (texto o tabla, no una etiqueta de eje)
_FRACCION_REJILLA = 0.5
_LINEAS_REJILLA = 4


def es_rejilla_larga(lineas: list[Linea]) -> bool:
    """La región trae una rejilla de renglones largos: señal de tabla o de texto mal etiquetado como imagen.

    No es una gráfica (sus etiquetas son cortas): no se toca."""
    if len(lineas) < _LINEAS_REJILLA:
        return False
    largas = sum(len(l.texto.split()) >= _PALABRAS_REJILLA for l in lineas)
    return largas / len(lineas) >= _FRACCION_REJILLA


def solo_numeros(texto: str) -> bool:
    """El renglón son solo cifras y signos (marcas de un eje), sin ninguna palabra."""
    palabras = texto.split()
    return bool(palabras) and all(_RE_SOLO_NUMEROS.match(w) for w in palabras)


def texto_figura(lineas: list[Linea], sin_numeros: bool = True) -> str:
    """El texto de una región de figura en una línea; ``sin_numeros`` quita los renglones de solo números de eje."""
    return " ".join(" ".join(l.texto.split()) for l in lineas
                    if l.texto and not (sin_numeros and solo_numeros(l.texto)))


def _caja_union(lineas: list[Linea]) -> tuple[float, float, float, float]:
    return (min(l.caja[0] for l in lineas), min(l.caja[1] for l in lineas),
            max(l.caja[2] for l in lineas), max(l.caja[3] for l in lineas))


def _dentro(caja, region) -> bool:
    cx, cy = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def _region_de(caja, regiones, sin_inline: bool = False) -> int | None:
    """Índice de la región más pequeña que contiene el centro de ``caja`` (None si ninguna).

    ``sin_inline``: los recuadros ``inline_formula`` (una fórmula dentro de un renglón) no cuentan; si no, roban la línea
    entera a su párrafo."""
    mejor, area_m = None, float("inf")
    for i, r in enumerate(regiones):
        if sin_inline and r.clase == "inline_formula":
            continue
        if _dentro(caja, r.caja):
            area = (r.caja[2] - r.caja[0]) * (r.caja[3] - r.caja[1])
            if area < area_m:
                mejor, area_m = i, area
    return mejor


_RE_VINETA = re.compile(r"^(\d+[.)]|[-•*·]|\(?[a-zA-Z]\))\s")   # arranque de renglón de lista: no se pega al párrafo previo
_ANIDADA_DENTRO = 0.9           # fracción de la región menor que debe caer dentro de la mayor para ser «anidada»


def _fraccion_dentro_de(menor, mayor) -> float:
    ancho = min(menor[2], mayor[2]) - max(menor[0], mayor[0])
    alto = min(menor[3], mayor[3]) - max(menor[1], mayor[1])
    area = (menor[2] - menor[0]) * (menor[3] - menor[1])
    return max(0.0, ancho) * max(0.0, alto) / area if area > 0 else 0.0


def _unir_anidadas(por_region: dict[int, list[Linea]], regiones, posicion: dict[int, int]) -> None:
    """Une al grupo de una región de texto el de otra DE LA MISMA CLASE anidada en ella (la red a veces da dos casi
    empatadas, una dentro de la otra) cuando sus líneas juntas forman UN solo párrafo; si la geometría las separa en
    varios, el anidamiento es real y se respeta. Opera sobre ``por_region`` en el sitio."""
    from legereocr.post.parrafos import _FIN_FRASE, partir_parrafos

    def area(k: int) -> float:
        c = regiones[k].caja
        return (c[2] - c[0]) * (c[3] - c[1])

    for menor in sorted(por_region, key=area):
        if menor not in por_region:
            continue
        clase = regiones[menor].clase
        if clase not in CUERPO:
            continue
        for mayor in sorted((k for k in por_region if k != menor and regiones[k].clase == clase and area(k) > area(menor)),
                            key=area):
            if _fraccion_dentro_de(regiones[menor].caja, regiones[mayor].caja) < _ANIDADA_DENTRO:
                continue
            juntas = sorted(por_region[mayor] + por_region[menor], key=lambda l: posicion.get(id(l), 1e9))
            de_menor = {id(l) for l in por_region[menor]}
            cierra_frase = any(a_.texto.rstrip().endswith(_FIN_FRASE) for a_, b_ in zip(juntas, juntas[1:])
                               if (id(a_) in de_menor) != (id(b_) in de_menor))
            if not cierra_frase and not _RE_VINETA.match(por_region[menor][0].texto.lstrip()) and len(partir_parrafos(juntas)) == 1:
                por_region[mayor] = juntas
                del por_region[menor]
                break


def _partir_linea(linea: Linea, regiones, sin_inline: bool = False) -> list[tuple[Linea, int | None]]:
    """Trozos ``(linea, región)`` de una línea que cruza regiones de texto; ``[(linea, región)]`` si no cruza.

    ``sin_inline``: como en ``_region_de`` (un recuadro de fórmula en línea no parte ni captura la línea)."""
    ancho = linea.caja[2] - linea.caja[0]
    alto = linea.caja[3] - linea.caja[1]
    unica = [(linea, _region_de(linea.caja, regiones, sin_inline))]
    if ancho <= 0 or alto <= 0 or len(linea.palabras) < 2:
        return unica
    tocadas = 0
    for r in regiones:
        if r.clase not in TEXTO and r.clase not in TITULOS:
            continue
        x = min(linea.caja[2], r.caja[2]) - max(linea.caja[0], r.caja[0])
        y = min(linea.caja[3], r.caja[3]) - max(linea.caja[1], r.caja[1])
        if x / ancho >= _COBERTURA_PARTIR and y / alto >= 0.5:
            tocadas += 1
    if tocadas < 2:
        return unica
    grupos: list[tuple[int | None, list]] = []
    for p in sorted(linea.palabras, key=lambda w: w.caja[0]):
        k = _region_de(p.caja, regiones, sin_inline)
        if grupos and grupos[-1][0] == k:
            grupos[-1][1].append(p)
        else:
            grupos.append((k, [p]))
    if len(grupos) < 2:
        return unica
    trozos = []
    for k, palabras in grupos:
        caja = (min(p.caja[0] for p in palabras), min(p.caja[1] for p in palabras),
                max(p.caja[2] for p in palabras), max(p.caja[3] for p in palabras))
        trozos.append((replace(linea, texto=" ".join(p.texto for p in palabras), caja=caja,
                               palabras=list(palabras)), k))
    return trozos


def _borde_derecho(linea: Linea, lineas: list[Linea]) -> float | None:
    """Borde derecho de la columna de ``linea``: percentil 75 del borde de las líneas que arrancan a su altura de columna."""
    alto = linea.caja[3] - linea.caja[1]
    xs = sorted(l.caja[2] for l in lineas if l is not linea and abs(l.caja[0] - linea.caja[0]) <= 2.5 * alto
                and l.caja[2] - l.caja[0] > linea.caja[2] - linea.caja[0])
    if len(xs) < 3:
        return None
    return xs[int(0.75 * (len(xs) - 1))]


def _es_aislada(l: Linea, lineas: list[Linea], cfg: ConfigRegiones, mediana: float) -> bool:
    t = " ".join(l.texto.split())
    palabras = len(t.split())
    if not (cfg.sub_palabras[0] <= palabras <= cfg.sub_palabras[1]) or t[-1] in ".,;:?!)" or not (t[0].isupper() or t[0].isdigit()):
        return False
    if _RE_CONTINUA.search(t) or "/" in t:       # «Continued from page 14», créditos de foto («AUTOR/AP»)
        return False
    if cfg.sub_estricta and ("," in t or not parece_titulo(t)):     # una frase con coma o con símbolos de fórmula no es un título
        return False
    if mediana > 0 and (l.caja[3] - l.caja[1]) / mediana < cfg.sub_alto:
        return False
    ref = _borde_derecho(l, lineas)
    return ref is None or ref - l.caja[0] <= 0 or (l.caja[2] - l.caja[0]) <= cfg.sub_corta * (ref - l.caja[0])


def _frac_estilo(l: Linea, estilos: dict, cursiva: bool) -> float:
    """Mayor fracción de las palabras con letras de ``l`` que van en negrita (o en cursiva)."""
    pals = [p for p in (l.palabras or []) if sum(c.isalpha() for c in p.texto) >= 2]
    if not pals:
        return 0.0
    k = [estilos.get(tuple(round(float(v), 1) for v in p.caja), (False, False)) for p in pals]
    neg = sum(1 for n, _ in k if n) / len(pals)
    cur = sum(1 for _, c in k if c) / len(pals)
    return max(neg, cur) if cursiva else neg


def _con_estilo(l: Linea, estilos: dict, cfg: ConfigRegiones) -> bool:
    return _frac_estilo(l, estilos, cfg.sub_estilo_cursiva) >= cfg.sub_estilo_frac


def _marcada(l: Linea, estilos: dict, cfg: ConfigRegiones, med_bloque: float) -> bool:
    """Estilo propio (negrita o cursiva entera) o, con ``sub_rel`` > 0, letra más alta que la mediana de su bloque."""
    if _con_estilo(l, estilos, cfg):
        return True
    return cfg.sub_rel > 0 and med_bloque > 0 and (l.caja[3] - l.caja[1]) >= cfg.sub_rel * med_bloque


def _texto_titulo_estilo(lineas: list[Linea], cfg: ConfigRegiones) -> bool:
    """¿El texto de esas líneas juntas tiene forma de título (corto, sin punto final, no es una fórmula)?"""
    t = " ".join(" ".join(l.texto.split()) for l in lineas)
    if not t or not (1 <= len(t.split()) <= cfg.sub_estilo_palabras) or t[-1] in ".,;:!)" or not (t[0].isupper() or t[0].isdigit()):
        return False
    return bool(parece_titulo(t)) and not _RE_CONTINUA.search(t) and "/" not in t


def _corrida(hijos: list[Linea], desde_inicio: bool, estilos: dict, cfg: ConfigRegiones, med: float) -> list[Linea]:
    """Líneas seguidas marcadas (estilo o letra mayor) en un extremo del bloque (hasta ``sub_estilo_lineas``)."""
    orden = hijos if desde_inicio else hijos[::-1]
    corrida: list[Linea] = []
    for l in orden:
        if not _marcada(l, estilos, cfg, med) or len(corrida) >= cfg.sub_estilo_lineas:
            break
        corrida.append(l)
    return corrida if desde_inicio else corrida[::-1]


def _renglones_en_lista(bloques: list[Bloque], cfg: ConfigRegiones) -> set[int]:
    """Renglones sueltos con estilo que forman una columna de ítems (misma sangría y letra, a poca distancia, con o sin
    estilo cada uno): son una lista con las viñetas sin leer («Canned peaches», «Jarred salsa»), no títulos.
    Devuelve el ``id`` de las líneas de esa columna."""
    sueltos = [b.lineas[0] for b in bloques
               if b.tipo == "parrafo" and type(b) in (BloqueTexto, Bloque) and len(b.lineas) == 1]
    sueltos.sort(key=lambda l: l.caja[1])
    cadenas: list[list[Linea]] = []
    for l in sueltos:
        alto = max(1.0, l.caja[3] - l.caja[1])
        for c in cadenas:
            u = c[-1]
            au = max(1.0, u.caja[3] - u.caja[1])
            if (abs(l.caja[0] - u.caja[0]) <= 0.5 * alto and abs(alto - au) <= 0.3 * au
                    and 0 <= l.caja[1] - u.caja[3] <= 2.5 * au):
                c.append(l)
                break
        else:
            cadenas.append([l])
    fuera: set[int] = set()
    for c in cadenas:
        if cfg.sub_estilo_lista and len(c) >= cfg.sub_estilo_lista:
            fuera.update(id(x) for x in c)
    return fuera


def _promover_por_estilo(bloques: list[Bloque], cfg: ConfigRegiones, estilos: dict) -> list[Bloque]:
    """Renglones en negrita o cursiva (enteros) y distintos del cuerpo que los rodea: título.

    Un bloque entero con estilo pide que el siguiente no vaya del mismo estilo; en una región de varias líneas solo
    cuenta la corrida inicial (y la final si ``sub_estilo_extremo`` es ``ambos``), con el resto en otro estilo."""
    salida: list[Bloque] = []
    en_lista = _renglones_en_lista(bloques, cfg)
    for n, b in enumerate(bloques):
        if b.tipo != "parrafo" or type(b) not in (BloqueTexto, Bloque) or not b.lineas:
            salida.append(b)
            continue
        hijos = b.lineas
        if len(hijos) == 1 and id(hijos[0]) in en_lista:
            salida.append(b)
            continue
        con = [_con_estilo(l, estilos, cfg) for l in hijos]
        alturas = sorted(l.caja[3] - l.caja[1] for l in hijos)
        med = alturas[len(alturas) // 2]
        if all(con):
            sig = bloques[n + 1] if n + 1 < len(bloques) else None
            if (len(hijos) <= cfg.sub_estilo_lineas and _texto_titulo_estilo(hijos, cfg) and sig is not None
                    and sig.lineas and (sig.tipo == "titulo" or (sig.tipo == "parrafo"
                        and sum(_con_estilo(l, estilos, cfg) for l in sig.lineas) * 2 < len(sig.lineas)))):
                salida.append(Bloque(tipo="titulo", caja=b.caja, lineas=hijos))
            else:
                salida.append(b)
            continue
        if cfg.sub_estilo_extremo == "off" or not (any(con) or cfg.sub_rel > 0):
            salida.append(b)
            continue
        tramos: list[tuple[int, int]] = []         # [i, j) que pasan a título
        for inicio in ((True, False) if cfg.sub_estilo_extremo == "ambos" else (True,)):
            corrida = _corrida(hijos, inicio, estilos, cfg, med if len(hijos) >= 4 else 0.0)
            if not corrida:
                continue
            resto = [o for o in hijos if not any(o is c for c in corrida)]
            if cfg.sub_rel > 0 and not all(_con_estilo(c, estilos, cfg) for c in corrida) and len(resto) < 3:
                continue
            ref = max(o.caja[2] for o in resto)
            if (_texto_titulo_estilo(corrida, cfg)
                    and sum(_marcada(o, estilos, cfg, med) for o in resto) * 2 < len(resto)
                    and (corrida[-1].caja[2] - corrida[-1].caja[0]) <= cfg.sub_corta * max(1.0, ref - corrida[-1].caja[0])):
                tramos.append((0, len(corrida)) if inicio else (len(hijos) - len(corrida), len(hijos)))
        if not tramos:
            salida.append(b)
            continue
        cls = type(b)
        i = 0
        for (a, z) in sorted(tramos) + [(len(hijos), len(hijos))]:
            if a > i:
                salida.append(cls(tipo="parrafo", caja=_caja_union(hijos[i:a]), lineas=list(hijos[i:a])))
            if z > a:
                salida.append(Bloque(tipo="titulo", caja=_caja_union(hijos[a:z]), lineas=list(hijos[a:z])))
            i = z
    return salida


def _promover_antetitulos(bloques: list[Bloque], cfg: ConfigRegiones) -> list[Bloque]:
    """Antetítulo: renglón corto aislado justo encima de un título (la sección de una revista) es título también."""
    salida = list(bloques)
    for n, b in enumerate(bloques[:-1]):
        if b.tipo != "parrafo" or type(b) not in (BloqueTexto, Bloque) or len(b.lineas) != 1 or bloques[n + 1].tipo != "titulo":
            continue
        t = " ".join(b.lineas[0].texto.split())
        if (1 <= len(t.split()) <= cfg.sub_antetitulo and t[-1] not in ".,;:!?)" and (t[0].isupper() or t[0].isdigit())
                and parece_titulo(t) and not _RE_CONTINUA.search(t)):
            salida[n] = Bloque(tipo="titulo", caja=b.caja, lineas=b.lineas)
    return salida


def promover_subtitulos(bloques: list[Bloque], lineas: list[Linea], cfg: ConfigRegiones,
                        estilos: dict | None = None) -> list[Bloque]:
    """Convierte en título el renglón corto con numeración de sección que la red de layout dejó como texto.

    La red solo marca como título lo que la maqueta distingue (tamaño o peso): un «2.9. Titulo» del tamaño del cuerpo
    queda huérfano o dentro de una región de texto. Un bloque de texto se parte en lo de antes, el título y lo de después."""
    usar_estilo = bool(estilos) and cfg.sub_estilo == "on"
    if cfg.subtitulos == "off" and not cfg.sub_aisladas and not usar_estilo and not cfg.sub_antetitulo:
        return bloques
    if usar_estilo:
        bloques = _promover_por_estilo(bloques, cfg, estilos)
    if cfg.subtitulos == "off" and not cfg.sub_aisladas:
        return _promover_antetitulos(bloques, cfg) if cfg.sub_antetitulo else bloques
    from legereocr.post.titulos import profundidad_subtitulo

    en_lista = _renglones_en_lista(bloques, cfg)
    salida: list[Bloque] = []
    altos = sorted(l.caja[3] - l.caja[1] for l in lineas)
    mediana = altos[len(altos) // 2] if altos else 0.0
    for n, b in enumerate(bloques):
        if (cfg.sub_aisladas and type(b) is BloqueTexto and len(b.lineas) == 1 and id(b.lineas[0]) not in en_lista
                and _es_aislada(b.lineas[0], lineas, cfg, mediana)
                and n + 1 < len(bloques) and bloques[n + 1].tipo == "parrafo" and len(bloques[n + 1].lineas) > 1):
            salida.append(Bloque(tipo="titulo", caja=b.caja, lineas=b.lineas))
            continue
        if cfg.subtitulos == "off":
            salida.append(b)
            continue
        if b.tipo != "parrafo" or type(b) not in (BloqueTexto, Bloque):
            salida.append(b)
            continue
        hijos = b.lineas
        corte: list[int] = []
        for i, l in enumerate(hijos):
            if cfg.subtitulos == "primera" and i > 0:
                break
            if not profundidad_subtitulo(l.texto, cfg.sub_familias):
                continue
            otras = [o for o in hijos if o is not l]
            ref = max((o.caja[2] for o in otras), default=None) if otras else _borde_derecho(l, lineas)
            x1, x2 = l.caja[0], l.caja[2]
            if ref is not None and ref - x1 > 0 and (x2 - x1) > cfg.sub_corta * (ref - x1):
                continue
            corte.append(i)
        if not corte:
            salida.append(b)
            continue
        cls = type(b)
        tramo: list[Linea] = []

        def cerrar() -> None:
            if tramo:
                salida.append(cls(tipo="parrafo", caja=_caja_union(tramo), lineas=list(tramo)))
                tramo.clear()

        for i, l in enumerate(hijos):
            if i in corte:
                cerrar()
                salida.append(Bloque(tipo="titulo", caja=_caja_union([l]), lineas=[l]))
            else:
                tramo.append(l)
        cerrar()
    return _promover_antetitulos(salida, cfg) if cfg.sub_antetitulo else salida


def bloques_por_regiones(lineas: list[Linea], bloques_geom: list[Bloque], regiones,
                         config: ConfigRegiones | None = None) -> list[Bloque]:
    """Bloques de la página según las regiones de la red; ``[]`` si no hay regiones utilizables.

    ``lineas``: confiables y en orden de lectura; ``bloques_geom``: los de ``relaciones`` (dan el tipo de
    lista/formulario y los bloques de las líneas huérfanas).
    """
    cfg = config or ConfigRegiones()
    if not regiones or not lineas:
        return []
    if cfg.orden == "auto":
        from legereocr.post.orden_red import hay_columnas

        cfg = replace(cfg, orden="v3" if hay_columnas(lineas, regiones) else "lineas")
    tipo_de: dict[int, str] = {}
    bloque_de: dict[int, int] = {}
    for n, b in enumerate(bloques_geom):
        for l in b.lineas:
            tipo_de[id(l)] = b.tipo
            bloque_de[id(l)] = n
    por_region: dict[int, list[Linea]] = {}
    huerfanas: dict[int, list[Linea]] = {}
    origen: dict[int, int] = {}               # trozo → posición de su línea en ``lineas``
    anclas: list[tuple[int, int]] = []        # (posición, región) de las líneas con región, en orden de lectura
    for i, linea in enumerate(lineas):
        trozos = (_partir_linea(linea, regiones, cfg.inline == "texto") if cfg.partir
                  else [(linea, _region_de(linea.caja, regiones, cfg.inline == "texto"))])
        for trozo, k in trozos:
            origen[id(trozo)] = i
            if len(trozos) > 1:
                tipo_de[id(trozo)] = tipo_de.get(id(linea), "parrafo")
                bloque_de[id(trozo)] = bloque_de.get(id(linea), -1)
            if k is None:
                huerfanas.setdefault(bloque_de.get(id(trozo), -1), []).append(trozo)
            else:
                por_region.setdefault(k, []).append(trozo)
                if not anclas or anclas[-1][0] != i:
                    anclas.append((i, k))

    salida: list[tuple[tuple[float, int, float], Bloque]] = []

    posicion = {id(l): i for i, l in enumerate(lineas)}

    def orden_lineas(grupo: list[Linea], k: int | None) -> tuple[float, int, float]:
        if cfg.orden == "v3" and k is not None:
            return float(regiones[k].orden), 0, 0.0
        if cfg.orden == "v3" and anclas:
            # El orden de la red y la posición de una línea son escalas distintas: la huérfana (sin región: la red no
            # la vio) va justo detrás de la región de la línea con región que la precede en el orden de lectura.
            i0 = min(origen.get(id(l), len(lineas)) for l in grupo)
            j = bisect.bisect_left(anclas, (i0, -1))
            if j > 0:
                return float(regiones[anclas[j - 1][1]].orden), 1, float(i0)
            return float(regiones[anclas[0][1]].orden), -1, float(i0)
        return float(min(posicion.get(id(l), 1e9) for l in grupo)), 0, 0.0

    if cfg.unir_anidadas:
        _unir_anidadas(por_region, regiones, posicion)

    for k, grupo in por_region.items():
        clase = regiones[k].clase
        if clase in MARGENES and cfg.margen == "descartar":
            continue
        if clase in GRAFICAS and cfg.grafico == "descartar":
            continue
        if clase in FORMULAS and cfg.formula == "descartar":
            continue
        if clase == TABLA and cfg.tabla_texto == "descartar":
            continue
        grupo = sorted(grupo, key=lambda l: posicion.get(id(l), 1e9)) if cfg.orden == "lineas" else grupo
        if clase in TITULOS:
            tipo, cls = "titulo", Bloque
        elif clase in FIGURAS and cfg.figura != "campos" and not es_rejilla_larga(grupo):
            tipo, cls = "parrafo", BloqueFigura
        elif clase == TABLA:
            tipo, cls = "tabla", Bloque
        else:
            tipos = [tipo_de.get(id(l), "parrafo") for l in grupo]
            dominante = max(set(tipos), key=tipos.count)
            if dominante in ("lista", "campo_formulario") and tipos.count(dominante) * 2 >= len(tipos):
                tipo, cls = dominante, Bloque
            else:
                tipo, cls = "parrafo", BloqueTexto if clase in CUERPO else BloqueRegion
        salida.append((orden_lineas(grupo, k), cls(tipo=tipo, caja=_caja_union(grupo), lineas=grupo)))

    if cfg.huerfanas == "conservar":
        for n, grupo in huerfanas.items():
            tipo = bloques_geom[n].tipo if 0 <= n < len(bloques_geom) else "parrafo"
            salida.append((orden_lineas(grupo, None), Bloque(tipo=tipo, caja=_caja_union(grupo), lineas=grupo)))
    salida.sort(key=lambda par: par[0])
    return [b for _, b in salida]

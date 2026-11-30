"""Helpers compartidos por las vistas hOCR y ALTO del JSON canónico.

Ambas salidas son proyecciones de SOLO LECTURA del ``Documento`` y
comparten tres piezas:

- la aritmética de cajas: enteros (floor/ceil) RECORTADOS a los límites de la
  página — el contrato de ambas vistas es que ninguna caja emitida se sale de
  ``[0, ancho] x [0, alto]``;
- el corte palabra-o-línea: las palabras de una línea solo se emiten una a una
  si reconstruyen EXACTAMENTE su texto (unidas por un espacio) y todas traen
  caja real; si no, la línea entera se emite como UNA palabra con la caja y la
  confianza de la línea. Así la concatenación de las palabras emitidas siempre
  ES el texto de la línea, por construcción;
- la agrupación en bloques de la capa relacional
  cuando la página la trae; sin ella, un bloque único con todas las líneas.

Política de dudosas: estas vistas NO filtran — emiten TODAS las líneas con su
confianza explícita (misma razón que el PDF buscable: son formatos de
interoperabilidad y corrección humana; filtrar es decisión del consumidor).
"""

from __future__ import annotations

import copy
import math

from legereocr.tipos import Linea, Pagina, Palabra

# Atributo dinámico de una línea traducida (ver ``salidas.traduccion``): ``(texto, palabras)`` ORIGINALES, la
# tipografía real del papel. La familia, el estilo y el tamaño de letra se miden con ellos, no con el texto traducido.
ATRIBUTO_ORIGINAL = "original_traduccion"


def linea_original(linea: Linea) -> Linea:
    """La línea tal como se leyó antes de traducir (copia sin la marca de traducida); si no está traducida, ella misma."""
    original = getattr(linea, ATRIBUTO_ORIGINAL, None)
    if original is None:
        return linea
    nueva = copy.copy(linea)
    nueva.texto, nueva.palabras = original[0], list(original[1])
    for atributo in (ATRIBUTO_ORIGINAL, "traducida"):
        nueva.__dict__.pop(atributo, None)
    return nueva


def pagina_original(pagina: Pagina) -> Pagina:
    """Copia de la página con sus líneas traducidas restituidas a su texto y palabras originales (la misma si no hay)."""
    if not any(getattr(l, ATRIBUTO_ORIGINAL, None) is not None for l in pagina.lineas):
        return pagina
    nueva = copy.copy(pagina)
    nueva.lineas = [linea_original(l) for l in pagina.lineas]
    return nueva

Caja = tuple[float, float, float, float]


def caja_real(caja: Caja) -> bool:
    """Una caja sirve para emitir geometría si tiene área positiva."""
    return caja[2] > caja[0] and caja[3] > caja[1]


def caja_entera(caja: Caja, ancho: int, alto: int) -> tuple[int, int, int, int]:
    """Caja en píxeles ENTEROS recortada a ``[0, ancho] x [0, alto]``.

    floor en el origen y ceil en el extremo (la caja entera CONTIENE a la
    flotante); un valor no finito (NaN/inf de una caja corrupta) colapsa a 0.
    Tras el recorte se garantiza ``x0 <= x1`` y ``y0 <= y1`` (una caja
    completamente fuera de la página degenera a un punto en el borde).
    """
    x0 = _entero(caja[0], math.floor)
    y0 = _entero(caja[1], math.floor)
    x1 = _entero(caja[2], math.ceil)
    y1 = _entero(caja[3], math.ceil)
    x0 = min(max(x0, 0), ancho)
    y0 = min(max(y0, 0), alto)
    x1 = min(max(x1, x0), ancho)
    y1 = min(max(y1, y0), alto)
    return x0, y0, x1, y1


def _entero(valor: float, redondeo) -> int:
    return int(redondeo(valor)) if math.isfinite(valor) else 0


def confianza_unidad(confianza: float) -> float:
    """Confianza saneada al rango ``[0, 1]`` (NaN o basura → 0.0)."""
    if not math.isfinite(confianza):
        return 0.0
    return min(max(float(confianza), 0.0), 1.0)


def confianza_pct(confianza: float) -> int:
    """Confianza como entero 0-100 (``x_wconf`` de hOCR)."""
    return round(confianza_unidad(confianza) * 100.0)


def pagina_con_geometria(pagina: Pagina) -> bool:
    """True si la página puede emitirse con cajas línea a línea.

    Cualquier página sin NINGUNA caja real (nativas con capa de texto sin
    cajas, OCR degradadas) va por la rama de solo-texto de cada vista: no se
    fabrica geometría que el pipeline no midió. Una página nativa CON cajas
    (geometría MEDIDA de la capa de texto vía pdfium) se emite con geometría,
    igual que una OCR — las cajas son reales, no inventadas.
    """
    return any(linea.texto and caja_real(linea.caja) for linea in pagina.lineas)


def renglones(linea: Linea) -> list[Linea]:
    """Parte una línea en sus renglones visuales (ayuda de los escritores que COLOCAN por geometría).

    ``post.fusionar`` une una línea que acaba en guion con la siguiente: el texto queda des-guionado
    (bueno para texto/Markdown/LLM), pero ``caja`` abarca DOS renglones y sus ``palabras`` conservan
    sus cajas en dos filas. Quien dibuja o proyecta por geometría debe tratarlos por separado.
    Las palabras se agrupan por centro vertical (corte cuando el salto supera media altura mediana
    de palabra); cada renglón es una ``Linea`` nueva con caja = unión de sus palabras y texto = sus
    palabras unidas por espacio (el guion sigue en la palabra que lo trae). Una línea sin palabras
    con caja real, o de un solo renglón, se devuelve tal cual (``[linea]``, el mismo objeto).
    """
    if getattr(linea, ATRIBUTO_ORIGINAL, None) is not None:
        return [linea]                       # traducida: sus palabras son sintéticas, no hay renglones que partir
    palabras = [p for p in linea.palabras if p.texto and caja_real(p.caja)]
    if len(palabras) < 2 or len(palabras) != len([p for p in linea.palabras if p.texto]):
        return [linea]
    altos = sorted(p.caja[3] - p.caja[1] for p in palabras)
    corte = 0.5 * altos[len(altos) // 2]
    centros = [(p.caja[1] + p.caja[3]) / 2.0 for p in palabras]
    # pasada por orden de aparición: un salto de centro respecto a la palabra previa abre otro renglón
    grupos: list[list[Palabra]] = [[palabras[0]]]
    ref = centros[0]
    for p, c in zip(palabras[1:], centros[1:]):
        if abs(c - ref) > corte:
            grupos.append([p])
        else:
            grupos[-1].append(p)
        ref = c                     # contra la palabra previa: tolera la inclinación del renglón
    if len(grupos) < 2:
        return [linea]
    salida = []
    for g in grupos:
        caja = (min(q.caja[0] for q in g), min(q.caja[1] for q in g),
                max(q.caja[2] for q in g), max(q.caja[3] for q in g))
        nueva = copy.copy(linea)             # conserva atributos dinámicos (p. ej. ``traducida``)
        nueva.texto, nueva.caja, nueva.palabras = " ".join(q.texto for q in g), caja, list(g)
        salida.append(nueva)
    return salida


def renglones_de(lineas) -> list[Linea]:
    """``renglones`` aplicada a una lista de líneas, en orden (una línea sin partir sale idéntica)."""
    return [r for ln in lineas for r in renglones(ln)]


def palabras_emitibles(linea: Linea) -> list[Palabra]:
    """Palabras a emitir por la línea; SIEMPRE reconstruyen su texto exacto.

    Se emiten las palabras del CTC solo si todas traen texto y caja real y su
    unión con un espacio reproduce ``linea.texto`` tal cual (el colapso CTC
    puede dejar espacios dobles o de borde que romperían esa igualdad); en
    cualquier otro caso la línea entera viaja como una única palabra con su
    caja y su confianza — el consumidor no pierde texto ni gana geometría
    inventada.
    """
    palabras = [p for p in linea.palabras if p.texto]
    if (palabras
            and all(caja_real(p.caja) for p in palabras)
            and " ".join(p.texto for p in palabras) == linea.texto):
        return palabras
    return [Palabra(texto=linea.texto, caja=linea.caja, confianza=linea.confianza)]


def bloques_de(pagina: Pagina) -> list[list[Linea]]:
    """Bloques de líneas de la página: los de la capa relacional o uno único.

    Lee ``pagina.bloques`` (capa relacional del diseño (docs/DISENO.md): ``tipos.Bloque`` con
    ``lineas`` que referencian las mismas ``Linea`` de la página) de forma
    duck-typed y tolerante: cada bloque puede ser (a) un objeto o dict con
    ``lineas`` —lista de ``Linea`` de ESTA página— o (b) directamente una
    lista de ``Linea``. Las líneas de la página no cubiertas por ningún bloque
    se añaden como bloque final (ninguna se pierde); una forma irreconocible
    degrada al bloque único. Solo cuentan las líneas con texto.
    """
    con_texto = [linea for linea in pagina.lineas if linea.texto]
    crudos = getattr(pagina, "bloques", None)
    if not crudos:
        return [con_texto] if con_texto else []

    bloques: list[list[Linea]] = []
    cubiertas: set[int] = set()
    for crudo in crudos:
        propias = [ln for ln in _lineas_del_bloque(crudo)
                   if isinstance(ln, Linea) and ln.texto]
        if propias:
            bloques.append(propias)
            cubiertas.update(map(id, propias))
    sueltas = [linea for linea in con_texto if id(linea) not in cubiertas]
    if sueltas:
        bloques.append(sueltas)
    return bloques


def _lineas_del_bloque(crudo) -> list:
    if isinstance(crudo, dict):
        return list(crudo.get("lineas") or [])
    lineas = getattr(crudo, "lineas", None)
    if lineas is not None:
        return list(lineas)
    if isinstance(crudo, (list, tuple)):
        return list(crudo)
    return []


def pagina_en_blanco(pdf, ancho_pt: float, alto_pt: float):
    """Añade una página en blanco de ``ancho_pt`` x ``alto_pt`` sin el tope de pikepdf.

    ``Pdf.add_blank_page`` rechaza lados fuera de 3..14400 pt (``ValueError``): una imagen de
    10 px a 300 dpi (2.4 pt) tumbaba el PDF presentable/transcrito entero. Se crea con el tamaño
    acotado y se fija el MediaBox exacto, para no alterar el factor px->pt del mapeo del texto.
    """
    ancho, alto = float(ancho_pt), float(alto_pt)
    pagina = pdf.add_blank_page(page_size=(min(max(ancho, 3.0), 14400.0),
                                           min(max(alto, 3.0), 14400.0)))
    if (ancho, alto) != (min(max(ancho, 3.0), 14400.0), min(max(alto, 3.0), 14400.0)):
        pagina.obj.MediaBox = [0, 0, ancho, alto]
    return pagina

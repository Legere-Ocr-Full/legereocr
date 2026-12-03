"""Exportación de tablas (nivel 3) a un libro Excel ``.xlsx``, lo más fiel posible.

Reconstruye cada :class:`~legereocr.tablas.Tabla` extraída en una hoja propia:
las celdas se colocan en su posición lógica (fila/columna) y los *spans* se
materializan como **celdas combinadas reales** (``merge_cells``), de modo que
la hoja se ve como la tabla del documento original — no como el aplanado de
``registros``. Los encabezados van en negrita; una tabla marcada ``dudosa`` se
señala con el color de la pestaña y una nota. Los anchos de columna se aproximan
a la geometría detectada para conservar las proporciones.

``openpyxl`` es dependencia **opcional** (extra ``excel``): se importa PEREZOSO
y, si falta, se lanza un ``ImportError`` con la instrucción de instalación
(mismo patrón que el beam con pyctcdecode).

Seguridad (el mismo vector que el CSV de ``tablas``): el texto de las celdas
viene de documentos HOSTILES (OCR de terceros). En ``.xlsx`` una cadena NUNCA
se evalúa como fórmula salvo que se marque como tal: aquí TODA celda se escribe
como texto explícito (``data_type="s"``) y las que empiezan por un disparador de
fórmula (``= + - @`` o un control) se marcan además con ``quotePrefix`` — el
valor no se altera y Excel jamás ejecuta nada (a diferencia del CSV, que sí
necesita el apóstrofo en el valor).
"""
from __future__ import annotations

import datetime as _dt
import logging
import re
from pathlib import Path

from ._destino import verificar_destino
from statistics import median
from typing import Iterable

from legereocr.salidas._origen import comprobar_no_es_origen
from legereocr.salidas._xml import texto_xml
from legereocr.tipos import Documento

__all__ = ["escribir_libro", "tablas_a_excel", "agregar_hoja", "documento_a_excel",
           "tipar_columna", "tipar_valor"]

_log = logging.getLogger("legereocr.salidas.excel")
_MAX_CAR_CELDA = 32767   # límite de caracteres por celda de Excel (openpyxl lo recorta en silencio)

# Disparadores de inyección de fórmula (idénticos a tablas.csv): el primer
# carácter que Excel/Sheets interpretarían como fórmula al evaluar la celda.
_DISPARADORES_FORMULA = ("=", "+", "-", "@", "\t", "\r", "\n")
# Caracteres prohibidos en un nombre de hoja de Excel + su tope de longitud.
_PROHIBIDOS_HOJA = ':\\/?*[]'
_MAX_NOMBRE_HOJA = 31
# px de la imagen corregida → unidades de ancho de columna de Excel (~1 unidad
# por carácter de la fuente por defecto, ≈7 px): factor aproximado y acotado
# para que las proporciones se conserven sin columnas absurdas.
_PX_POR_UNIDAD = 7.0
_ANCHO_MIN, _ANCHO_MAX = 6.0, 80.0
_COLOR_DUDOSA = "FFC000"        # ámbar para la pestaña de una tabla dudosa


def _openpyxl():
    """Importa openpyxl o lanza un ImportError con la receta de instalación."""
    try:
        import openpyxl
    except ImportError as exc:                       # dependencia opcional
        raise ImportError(
            "la exportación a Excel necesita openpyxl (dependencia opcional): "
            "instálalo con  pip install openpyxl  (extra excel)"
        ) from exc
    return openpyxl


def _nombre_hoja(base: str, usados: set[str]) -> str:
    """Nombre de hoja válido y único: sin caracteres prohibidos, <=31, sin repetir."""
    limpio = "".join("_" if c in _PROHIBIDOS_HOJA else c for c in texto_xml(base)).strip()
    limpio = limpio[:_MAX_NOMBRE_HOJA].strip("'").strip()   # Excel rechaza el apóstrofo al inicio o al final
    limpio = limpio or "Tabla"
    if limpio.casefold() == "history":            # nombre reservado de Excel
        limpio = "History_"
    candidato = limpio
    n = 2
    while candidato.casefold() in usados:
        sufijo = f"_{n}"
        candidato = limpio[:_MAX_NOMBRE_HOJA - len(sufijo)] + sufijo
        n += 1
    usados.add(candidato.casefold())
    return candidato


def _escribir_celda(ws, fila: int, columna: int, texto: str, *,
                    negrita: bool = False) -> None:
    """Escribe ``texto`` en (fila, columna) 1-based SIEMPRE como cadena literal.

    Fuerza ``data_type="s"`` (Excel no evalúa una cadena) y, si el texto empieza
    por un disparador de fórmula, marca ``quotePrefix`` para que el cliente lo
    muestre como texto explícito. Solo se retiran los caracteres que XML 1.0 no
    admite (un control en el texto nativo abortaría el libro entero al guardar).
    """
    from openpyxl.styles import Alignment, Font

    texto = texto_xml(texto) if texto else texto
    if texto and len(texto) > _MAX_CAR_CELDA:
        _log.warning("celda (%d,%d) de %d caracteres: Excel admite %d; se recorta el resto",
                     fila, columna, len(texto), _MAX_CAR_CELDA)
        texto = texto[:_MAX_CAR_CELDA]
    celda = ws.cell(row=fila, column=columna)
    celda.value = texto
    if texto:
        celda.data_type = "s"
        if texto[0] in _DISPARADORES_FORMULA:
            celda.quotePrefix = True
    celda.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
    if negrita:
        celda.font = Font(name="Calibri", size=11, bold=True)


def _anchos_columna(tabla) -> dict[int, float]:
    """Ancho de cada columna lógica (1-based) en unidades de Excel, por geometría.

    Usa la mediana del ancho en px de las celdas de UNA sola columna (sin
    colspan, que repartiría su ancho entre varias) y lo convierte a unidades de
    Excel acotadas — conserva las proporciones relativas de la tabla original.
    """
    por_columna: dict[int, list[float]] = {}
    for c in tabla.celdas:
        if c.colspan == 1:
            ancho_px = max(0.0, c.caja[2] - c.caja[0])
            por_columna.setdefault(c.columna, []).append(ancho_px)
    anchos: dict[int, float] = {}
    for columna, pxs in por_columna.items():
        unidades = median(pxs) / _PX_POR_UNIDAD
        anchos[columna + 1] = max(_ANCHO_MIN, min(_ANCHO_MAX, unidades))
    return anchos


def agregar_hoja(wb, nombre: str, tabla) -> None:
    """Crea una hoja ``nombre`` en ``wb`` que reconstruye ``tabla`` con sus spans."""
    from openpyxl.comments import Comment
    from openpyxl.utils import get_column_letter

    ws = wb.create_sheet(title=nombre)
    if not tabla.celdas:
        _escribir_celda(ws, 1, 1, "(tabla sin celdas)")
        return

    # pase 1: los textos (sin combinar aún, así ninguna celda es de solo lectura); pase 2: los spans que no pisen
    # otro ya combinado (una rejilla incoherente abortaba el libro entero: ``MergedCell`` es de solo lectura).
    for celda in tabla.celdas:
        _escribir_celda(ws, celda.fila + 1, celda.columna + 1, celda.texto,
                        negrita=celda.es_encabezado)
    usados: set[tuple[int, int]] = set()
    for celda in tabla.celdas:
        if celda.rowspan <= 1 and celda.colspan <= 1:
            continue
        fila, columna = celda.fila + 1, celda.columna + 1
        f2, c2 = fila + max(celda.rowspan, 1) - 1, columna + max(celda.colspan, 1) - 1
        rango = {(rr, cc) for rr in range(fila, f2 + 1) for cc in range(columna, c2 + 1)}
        if rango & usados:
            _log.warning("celda (%d,%d) span no combinable: pisa otra combinada", celda.fila, celda.columna)
            continue
        try:
            ws.merge_cells(start_row=fila, start_column=columna, end_row=f2, end_column=c2)
            usados |= rango
        except ValueError as exc:        # posición inválida: no romper la hoja
            _log.warning("celda (%d,%d) span no combinable: %s",
                         celda.fila, celda.columna, exc)

    for columna_excel, ancho in _anchos_columna(tabla).items():
        ws.column_dimensions[get_column_letter(columna_excel)].width = ancho

    # congelar las filas de encabezado: siguen visibles al desplazarse
    filas_enc = [c.fila for c in tabla.celdas if c.es_encabezado]
    if filas_enc:
        ws.freeze_panes = ws.cell(row=max(filas_enc) + 2, column=1)

    if tabla.dudosa:
        ws.sheet_properties.tabColor = _COLOR_DUDOSA
        ancla = ws.cell(row=1, column=1)
        nota = "Tabla marcada DUDOSA por la verificación geométrica"
        if tabla.motivo_dudosa:
            nota += f": {tabla.motivo_dudosa}"
        ancla.comment = Comment(texto_xml(nota), "LegereOCR")


def agregar_hoja_visual(wb, nombre: str, tabla) -> None:
    """Hoja desde una ``TablaVisual`` (tabla reconstruida de las líneas reales).

    Misma idea que ``agregar_hoja`` pero la celda trae su texto por método
    ``texto()`` y no hay encabezado marcado; los spans se combinan igual.
    """
    from openpyxl.utils import get_column_letter

    ws = wb.create_sheet(title=nombre)
    if not tabla.celdas:
        _escribir_celda(ws, 1, 1, "(tabla sin celdas)")
        return
    # pase 1: textos en las anclas (aún sin combinar, así nada es read-only)
    for celda in tabla.celdas:
        fila, columna = celda.fila + 1, celda.columna + 1
        if fila >= 1 and columna >= 1:
            _escribir_celda(ws, fila, columna, celda.texto(),
                            negrita=(celda.fila == 0))
    # pase 2: combinar spans que no solapen un merge previo (rejilla imperfecta)
    usados: set[tuple[int, int]] = set()
    for celda in tabla.celdas:
        if celda.rowspan <= 1 and celda.colspan <= 1:
            continue
        f, c = celda.fila + 1, celda.columna + 1
        f2, c2 = f + celda.rowspan - 1, c + celda.colspan - 1
        rango = {(rr, cc) for rr in range(f, f2 + 1) for cc in range(c, c2 + 1)}
        if f < 1 or c < 1 or rango & usados:
            continue
        try:
            ws.merge_cells(start_row=f, start_column=c, end_row=f2, end_column=c2)
            usados |= rango
        except ValueError:
            pass
    for col in range(1, max(1, tabla.n_columnas) + 1):
        ws.column_dimensions[get_column_letter(col)].width = 18


def escribir_libro(grupos: Iterable[tuple[str, object]],
                   salida: str | Path) -> int:
    """Escribe un ``.xlsx`` con una hoja por tabla; devuelve el nº de tablas.

    ``grupos`` es un iterable de ``(nombre_base, Tabla)``: el nombre se sanea y
    se desambigua para Excel. Sin tablas se escribe un libro con una sola hoja
    informativa (un archivo vacío confundiría más que una nota explícita).
    """
    openpyxl = _openpyxl()
    wb = openpyxl.Workbook()
    wb.remove(wb.active)                 # la hoja por defecto; se crean a medida
    usados: set[str] = set()
    n = 0
    for base, tabla in grupos:
        nombre = _nombre_hoja(base, usados)
        if hasattr(tabla, "fronteras_x"):        # TablaVisual (reconstruida)
            agregar_hoja_visual(wb, nombre, tabla)
        else:                                    # Tabla de SLANet (nivel 3)
            agregar_hoja(wb, nombre, tabla)
        n += 1
    if n == 0:
        ws = wb.create_sheet(title="sin_tablas")
        _escribir_celda(ws, 1, 1, "No se detectaron tablas en el documento.")
    destino = Path(salida)
    verificar_destino(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(destino))
    return n


def tablas_a_excel(documento: Documento, salida: str | Path) -> int:
    """Conveniencia: vuelca las tablas YA adjuntas a ``documento`` a un ``.xlsx``.

    Consume ``pagina.tablas`` (lo que deja ``Legere.analizar(tablas=True)``);
    cada hoja se nombra ``P{página}-T{n}``. Devuelve el nº de tablas escritas.
    """
    comprobar_no_es_origen(getattr(documento, "ruta", None), [salida])
    grupos: list[tuple[str, object]] = []
    for pagina in documento.paginas:
        for n, tabla in enumerate(getattr(pagina, "tablas", None) or []):
            grupos.append((f"P{pagina.indice + 1}-T{n + 1}", tabla))
    return escribir_libro(grupos, salida)


# ----------------------------------------------------------------------------------------------
# Libro para DATOS: hoja por tabla aplanada, valores tipados, índice, texto y campos.
# ----------------------------------------------------------------------------------------------

_RE_NUMERO = re.compile(
    r"^(?P<par>\()?\s*(?P<s1>[-−])?\s*(?P<mon>[$€£])?\s*(?P<s2>[-−])?\s*"
    r"(?P<cuerpo>\d+(?:[.,]\d+)*)\s*(?P<pct>%)?\s*\)?$", re.ASCII)
_RE_FECHA = re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})$", re.ASCII)
_RE_FECHA_ISO = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$", re.ASCII)
_MAX_DIGITOS = 15                # Excel guarda 15 cifras significativas: más largo queda texto
_ANCHO_APAISADA = 95.0           # suma de anchos (unidades) desde la que la hoja se imprime horizontal


# «16,500»: 1 a 3 cifras (sin cero a la izquierda: «0,500» es un decimal), coma y exactamente 3 cifras.
_RE_MILES_COMA = re.compile(r"^[1-9]\d{0,2},\d{3}$", re.ASCII)
_RE_MONEDA = re.compile(r"[$€£\s()\-−%]")


def _voto_cuerpo(cuerpo: str) -> str | None:
    """'es' / 'en' si el cuerpo numérico delata la convención; ``None`` si es ambiguo."""
    pts, cms = cuerpo.count("."), cuerpo.count(",")
    if pts and cms:
        return "es" if cuerpo.rfind(",") > cuerpo.rfind(".") else "en"
    if cms > 1:
        return "en"
    if pts > 1:
        return "es"
    if cms == 1:
        return None if len(cuerpo.split(",")[1]) == 3 else "es"
    if pts == 1:
        return None if len(cuerpo.split(".")[1]) == 3 else "en"
    return None


def _valor_cuerpo(cuerpo: str, locale: str):
    """``(valor, decimales, con_miles)`` del cuerpo bajo ``locale`` o ``None`` si no es válido."""
    miles, dec = (".", ",") if locale == "es" else (",", ".")
    entera, _, frac = cuerpo.partition(dec)
    if dec in frac:
        return None
    grupos = entera.split(miles)
    if len(grupos) > 1 and (not 1 <= len(grupos[0]) <= 3 or grupos[0][0] == "0"
                            or any(len(g) != 3 for g in grupos[1:])):
        return None            # «0.500»/«0,500»: un grupo de miles no empieza en cero; no se adivina 500 en vez de 0,5
    digitos = "".join(grupos)
    if not digitos.isdigit():
        return None
    if (len(grupos) == 1 and len(digitos) > 1 and digitos[0] == "0" and not frac) \
            or len(digitos) + len(frac) > _MAX_DIGITOS:
        return None
    valor = float(f"{digitos}.{frac}") if frac else int(digitos)
    return valor, len(frac), len(grupos) > 1


def _fecha_excel(fecha):
    """Excel no tiene fechas anteriores a 1900-01-01 (el 1899-12-31 es el serial 0): quedan como texto."""
    if fecha.year < 1900:
        raise ValueError("fecha anterior a 1900")
    return fecha


def _parsear_fecha(texto: str, orden: str):
    try:
        m = _RE_FECHA_ISO.match(texto)
        if m:
            return _fecha_excel(_dt.date(int(m[1]), int(m[2]), int(m[3]))), "yyyy-mm-dd"
        m = _RE_FECHA.match(texto)
        if m:
            a, b, año = int(m[1]), int(m[2]), int(m[3])
            dia, mes = (a, b) if orden == "dmy" else (b, a)
            return _fecha_excel(_dt.date(año, mes, dia)), "dd/mm/yyyy"
    except ValueError:
        return None
    return None


def _orden_fechas(textos: list[str]) -> str:
    """'dmy' (por defecto) o 'mdy' si la columna tiene un segundo campo > 12 y ningún primero > 12."""
    dmy = mdy = False
    for t in textos:
        m = _RE_FECHA.match(t)
        if m:
            dmy |= int(m[1]) > 12
            mdy |= int(m[2]) > 12
    return "mdy" if mdy and not dmy else "dmy"


def _candidato(t: str, locale: str, orden: str):
    """``(clase, valor, símbolo|formato, decimales, miles)`` de un texto limpio, o ``None``."""
    f = _parsear_fecha(t, orden)
    if f:
        return ("fecha", f[0], f[1], 0, False)
    m = _RE_NUMERO.match(t)
    if (not m or bool(m["par"]) != t.endswith(")") or (m["s1"] and m["s2"])
            or (m["par"] and (m["s1"] or m["s2"]))):
        return None            # «--5» o «-$-5»: dos signos no son un número (antes salía -5, un dato inventado)
    r = _valor_cuerpo(m["cuerpo"], locale)
    pct, mon = bool(m["pct"]), m["mon"]
    if r is None or (pct and mon):
        return None
    valor, dec, miles = r
    if m["s1"] or m["s2"] or m["par"]:
        valor = -valor
    if pct:
        valor = round(valor / 100, 12)
    return ("pct" if pct else "mon" if mon else "num", valor, mon, dec, miles)


def tipar_columna(textos: list[str]) -> list[tuple[object, str | None]]:
    """Tipa los textos de UNA columna: ``(valor, formato)`` por texto; ``(texto, None)`` si queda texto.

    Detecta por columna la convención (es: ``1.234,5``; en: ``1,234.5``) y el orden de fechas. Quedan
    como texto: ceros a la izquierda (``007``), más de 15 cifras, lo inválido bajo la convención de la
    columna y todo lo que no sea claramente número, porcentaje, moneda o fecha.
    """
    limpios = [(t or "").strip() for t in textos]
    votos = {"es": 0, "en": 0}
    for t in limpios:
        m = _RE_NUMERO.match(t)
        v = _voto_cuerpo(m["cuerpo"]) if m else None
        if v:
            votos[v] += 1
    if votos["en"] == votos["es"] == 0 and any(_RE_MILES_COMA.match(_RE_MONEDA.sub("", t)) for t in limpios):
        votos["en"] = 1       # solo hay «16,500»: una coma y 3 dígitos sin otra pista es miles, no decimales
    locale = "en" if votos["en"] > votos["es"] else "es"
    orden = _orden_fechas(limpios)
    cand = [_candidato(t, locale, orden) if t else None for t in limpios]
    dec = {k: max([c[3] for c in cand if c and c[0] == k] or [0]) for k in ("num", "mon", "pct")}
    miles_col = any(c[4] for c in cand if c and c[0] == "num")
    sufijo = {k: ("." + "0" * d if d else "") for k, d in dec.items()}
    salida: list[tuple[object, str | None]] = []
    for original, c in zip(textos, cand):
        if c is None:
            salida.append((original, None))
        elif c[0] == "fecha":
            salida.append((c[1], c[2]))
        elif c[0] == "pct":
            salida.append((c[1], "0" + sufijo["pct"] + "%"))
        elif c[0] == "mon":
            salida.append((c[1], f'"{c[2]}" #,##0' + sufijo["mon"]))
        else:
            salida.append((c[1], ("#,##0" if miles_col else "0") + sufijo["num"]))
    return salida


def tipar_valor(texto: str) -> tuple[object, str | None]:
    """Tipa un texto suelto (``tipar_columna`` de un solo elemento)."""
    return tipar_columna([texto])[0]


def _poner_valor(ws, fila: int, columna: int, texto: str, valor, formato, *,
                 negrita: bool = False) -> None:
    """Escribe la celda tipada (número/fecha con formato) o el texto literal si no se tipó."""
    from openpyxl.styles import Alignment, Font

    if formato is None:
        _escribir_celda(ws, fila, columna, texto, negrita=negrita)
        return
    celda = ws.cell(row=fila, column=columna)
    celda.value = valor
    celda.number_format = formato
    celda.alignment = Alignment(horizontal="center" if isinstance(valor, _dt.date) else "right",
                                vertical="top")
    if negrita:
        celda.font = Font(name="Calibri", size=11, bold=True)


def _componer_encabezado(enc: list[list[str]]) -> list[str]:
    """UNA fila de encabezado con nombres únicos: «Grupo — Sub» (estándar de datos).

    Por columna se juntan, de arriba abajo, los textos no vacíos sin repetir el contiguo (un
    rowspan copiado no duplica); los nombres repetidos entre columnas llevan « (2)», « (3)»…;
    una columna sin ningún texto se llama «Columna N».
    """
    nombres: list[str] = []
    for j in range(len(enc[0])):
        partes: list[str] = []
        for fila in enc:
            t = fila[j].strip()
            if t and (not partes or partes[-1].casefold() != t.casefold()):
                partes.append(t)
        nombres.append(" — ".join(partes) or f"Columna {j + 1}")
    vistos: dict[str, int] = {}
    for j, n in enumerate(nombres):
        clave = n.casefold()
        vistos[clave] = vistos.get(clave, 0) + 1
        if vistos[clave] > 1:
            nombres[j] = f"{n} ({vistos[clave]})"
    return nombres


def _aplanar(tabla, *, repetir_filas: bool = True):
    """``(filas_de_encabezado, filas, título)`` de textos desde una ``TablaDoc`` con los spans repartidos.

    Una primera fila que ocupa todo el ancho es el TÍTULO de la tabla (no un encabezado de columna).
    Un colspan o rowspan de encabezado se copia en cada columna/fila que cubre (nada combinado;
    ``_componer_encabezado`` lo reduce luego a UNA fila) y un rowspan del cuerpo se repite hacia
    abajo (``repetir_filas``). Las columnas sin encabezado ni datos se omiten.
    """
    n_f, n_c = tabla.n_filas, tabla.n_columnas
    celdas = [c for c in tabla.celdas if 0 <= c.fila < n_f and 0 <= c.columna < n_c]
    inicio = 0
    while n_c > 1 and inicio < n_f - 1 and any(
            c.fila == inicio and c.columna == 0 and c.colspan >= n_c for c in celdas):
        inicio += 1
    marcadas = sorted({c.fila for c in celdas if c.encabezado and c.fila >= inicio})
    k = inicio
    while k - inicio < len(marcadas) and marcadas[k - inicio] == k:
        k += 1
    primera = [c for c in celdas if c.fila == inicio]
    if k == inicio and n_f - inicio >= 2 and primera:     # una primera fila sin celdas no tiene encabezado que medir
        textos = {c.columna: c.texto for c in primera if (c.texto or "").strip()}
        if len(textos) == len(primera) and not any(tipar_valor(t)[1] for t in textos.values()):
            k = max(c.fila + c.rowspan for c in primera)    # el encabezado llega hasta donde sus rowspan
    k = min(k, n_f)
    grid = [["" for _ in range(n_c)] for _ in range(n_f)]
    titulos: list[str] = []
    for c in celdas:
        texto = " ".join((c.texto or "").split())
        grid[c.fila][c.columna] = texto
        if c.fila < inicio and texto:
            titulos.append(texto)
        for df in range(c.rowspan):
            for dc in range(c.colspan):
                f, col = c.fila + df, c.columna + dc
                if (df or dc) and f < n_f and col < n_c and not grid[f][col]:
                    if df or (c.fila < k and repetir_filas):
                        grid[f][col] = texto
    enc = [list(grid[i]) for i in range(inicio, k)]
    cuerpo = [f for f in grid[k:] if any(f)]
    vacias = {j for j in range(n_c)
              if not any(f[j] for f in cuerpo) and not any(h[j] for h in enc)}
    if vacias and len(vacias) < n_c:
        mantener = [j for j in range(n_c) if j not in vacias]
        cuerpo = [[f[j] for j in mantener] for f in cuerpo]
        enc = [[h[j] for j in mantener] for h in enc]
    return enc, cuerpo, " / ".join(titulos)


def _ancho_texto(t) -> float:
    return float(max((len(l) for l in str(t).splitlines()), default=0))


def _filas_de_continuacion(tabla, cabecera: list[list[str]], n_c: int) -> list[list[str]]:
    """Filas de una continuación de tabla partida, SIN la cabecera repetida y con ``n_c`` columnas."""
    from legereocr.post.union_paginas import filas_equivalentes

    enc, cuerpo, _ = _aplanar(tabla)
    filas = enc + cuerpo
    quitar = 0
    while quitar < len(cabecera) and quitar < len(filas) and filas_equivalentes(filas[quitar], cabecera[quitar]):
        quitar += 1
    return [(f + [""] * n_c)[:n_c] for f in filas[quitar:]]


def _hoja_tabla(wb, nombre: str, tabla, continuaciones: tuple = ()) -> str:
    """Hoja de datos de una ``TablaDoc``: encabezado, valores tipados, anchos, impresión.

    ``continuaciones``: las tablas que siguen a ``tabla`` en las páginas siguientes (tabla partida): sus
    filas se añaden debajo, sin la cabecera que repiten.
    """
    from openpyxl.comments import Comment
    from openpyxl.utils import get_column_letter

    ws = wb.create_sheet(title=nombre)
    enc, cuerpo, titulo = _aplanar(tabla)
    if continuaciones:
        n_cols = len(enc[0]) if enc else (len(cuerpo[0]) if cuerpo else tabla.n_columnas)
        cuerpo = list(cuerpo)
        for c in continuaciones:
            cuerpo.extend(_filas_de_continuacion(c, enc, n_cols))
    multifila = len(enc) > 1
    if multifila:
        enc = [_componer_encabezado(enc)]
    n_c = len(enc[0]) if enc else (len(cuerpo[0]) if cuerpo else tabla.n_columnas)
    fila0 = len(enc) + 1
    anchos = [0.0] * n_c
    for i, fila in enumerate(enc):
        for j, t in enumerate(fila):
            _escribir_celda(ws, i + 1, j + 1, t, negrita=True)
            anchos[j] = max(anchos[j], _ancho_texto(t) * 1.15)
    tipadas = [tipar_columna([f[j] for f in cuerpo]) for j in range(n_c)]
    for i, fila in enumerate(cuerpo):
        for j in range(n_c):
            valor, formato = tipadas[j][i]
            _poner_valor(ws, fila0 + i, j + 1, fila[j], valor, formato)
            largo = _ancho_texto(fila[j]) + (2 if formato else 0)
            anchos[j] = max(anchos[j], min(largo, 60.0))
    total = 0.0
    for j, a in enumerate(anchos):
        ancho = max(8.0, min(60.0, a + 2))
        ws.column_dimensions[get_column_letter(j + 1)].width = ancho
        total += ancho
    if enc:
        ws.freeze_panes = f"A{fila0}"
        ws.auto_filter.ref = (f"A{len(enc)}:{get_column_letter(max(1, n_c))}"
                              f"{len(enc) + len(cuerpo)}")
        ws.print_title_rows = f"1:{len(enc)}"
    _imprimir_a_ancho(ws, total)
    if tabla.dudosa or any(getattr(c, "dudosa", False) for c in continuaciones):
        ws.sheet_properties.tabColor = _COLOR_DUDOSA
        ws.cell(row=1, column=1).comment = Comment(
            "Tabla marcada DUDOSA por la verificación geométrica", "LegereOCR")
    return titulo, multifila


def _hoja_fiel(wb, nombre: str, tabla) -> None:
    """Vista fiel de una ``TablaDoc`` con encabezado de varias filas: celdas combinadas como el original.

    Va al final del libro (después de ``Texto`` y ``Campos``) y fuera del ``Índice``: los datos viven
    en la hoja aplanada.
    """
    from openpyxl.utils import get_column_letter

    ws = wb.create_sheet(title=nombre)
    ws.sheet_properties.tabColor = "A6A6A6"
    celdas = [c for c in tabla.celdas if c.fila >= 0 and c.columna >= 0]      # una posición negativa abortaba el libro
    for c in celdas:
        _escribir_celda(ws, c.fila + 1, c.columna + 1, c.texto or "", negrita=c.encabezado)
    ocupadas: set[tuple[int, int]] = set()
    for c in celdas:
        if c.rowspan <= 1 and c.colspan <= 1:
            continue
        f, col = c.fila + 1, c.columna + 1
        rango = {(r, k) for r in range(f, f + max(c.rowspan, 1)) for k in range(col, col + max(c.colspan, 1))}
        if rango & ocupadas:
            continue
        ocupadas |= rango
        ws.merge_cells(start_row=f, start_column=col, end_row=f + max(c.rowspan, 1) - 1,
                       end_column=col + max(c.colspan, 1) - 1)
    for j in range(tabla.n_columnas):
        ws.column_dimensions[get_column_letter(j + 1)].width = 18


def _imprimir_a_ancho(ws, ancho_total: float = 0.0) -> None:
    """Una página de ancho (alto libre); horizontal si la hoja es ancha."""
    from openpyxl.worksheet.properties import PageSetupProperties

    ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.page_setup.orientation = "landscape" if ancho_total > _ANCHO_APAISADA else "portrait"


def _centro_en(caja, region) -> bool:
    cx, cy = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


# Una hoja de Excel admite 1 048 576 filas (openpyxl lanza ValueError al pasarlas): una lista más larga sigue en
# «Texto 2», «Texto 3»... con su propio encabezado.
MAX_FILAS_HOJA = 1_048_576


def _hoja_lista(wb, nombre: str, encabezado: list[str], filas: list[list],
                anchos: list[float], *, tipar: set[int] = frozenset()) -> None:
    """Hoja de lista plana (encabezado en negrita, inmovilizado, autofiltro). ``tipar``: columnas 0-based.

    Con más filas de las que cabe en una hoja (``MAX_FILAS_HOJA`` menos el encabezado) la lista continúa en
    hojas ``<nombre> 2``, ``<nombre> 3``...
    """
    por_hoja = max(1, MAX_FILAS_HOJA - 1)
    for k, desde in enumerate(range(0, max(len(filas), 1), por_hoja)):
        _hoja_lista_una(wb, nombre if k == 0 else f"{nombre} {k + 1}", encabezado, filas[desde:desde + por_hoja],
                        anchos, tipar=tipar)


def _hoja_lista_una(wb, nombre: str, encabezado: list[str], filas: list[list],
                    anchos: list[float], *, tipar: set[int] = frozenset()) -> None:
    from openpyxl.utils import get_column_letter

    ws = wb.create_sheet(title=nombre)
    for j, t in enumerate(encabezado):
        _escribir_celda(ws, 1, j + 1, t, negrita=True)
    for i, fila in enumerate(filas):
        for j, v in enumerate(fila):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                _poner_valor(ws, i + 2, j + 1, str(v), v, "0" if isinstance(v, int) else "0.00")
            elif j in tipar:
                valor, formato = tipar_valor(v)
                _poner_valor(ws, i + 2, j + 1, v, valor, formato)
            else:
                _escribir_celda(ws, i + 2, j + 1, "" if v is None else str(v))
    for j, a in enumerate(anchos):
        ws.column_dimensions[get_column_letter(j + 1)].width = a
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(encabezado))}{len(filas) + 1}"
    _imprimir_a_ancho(ws, sum(anchos))


def _verificacion(pagina, tabla) -> str:
    """Resumen de la verificación aritmética del nivel 3 que cubre esta tabla (si la hay)."""
    from legereocr.salidas.tablas_doc import _solape

    for t in getattr(pagina, "tablas", None) or []:
        if _solape(tabla.caja, tuple(t.region)) >= 0.6:
            rel = (getattr(t, "verificacion", None) or {}).get("aritmetica") or []
            return f"{len(rel)} relación(es) aritmética(s)" if rel else "sin relaciones"
    return ""


def documento_a_excel(documento: Documento, salida: str | Path, tablas_por_pagina: dict | None = None) -> int:
    """Escribe un libro ``.xlsx`` para DATOS desde ``documento``; devuelve el nº de tablas.

    ``tablas_por_pagina``: ``{indice_de_pagina: [TablaDoc]}`` (fuente única de ``tablas_doc``).
    Hojas: ``Índice`` (tabla → página, tamaño, dudosa, verificación), una por tabla (aplanada, con
    encabezado en negrita inmovilizado y autofiltro, números/moneda/porcentajes/fechas tipados),
    ``Texto`` (renglones en orden de lectura con su página, sin los que ya están en una tabla) y
    ``Campos`` (etiqueta/valor de la capa relacional). Nunca todo en ``A1``.

    Una tabla partida entre páginas (``post.union_paginas``) es UNA hoja: la cabecera que se repite en la
    página siguiente se quita y la columna ``Páginas`` del Índice dice cuáles abarca.
    """
    comprobar_no_es_origen(getattr(documento, "ruta", None), [salida])
    from openpyxl.worksheet.hyperlink import Hyperlink

    from legereocr.post import union_paginas

    openpyxl = _openpyxl()
    tablas_por_pagina = tablas_por_pagina or {}
    union_paginas.anotar_documento(documento, tablas_por_pagina)
    continuan = {(m["pagina"], m["tabla"]): g for g in union_paginas.grupos_tablas(documento)
                 for m in g["tablas"][1:]}
    cabezas = {(g["tablas"][0]["pagina"], g["tablas"][0]["tabla"]): g
               for g in union_paginas.grupos_tablas(documento)}
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    wb.create_sheet(title="Índice")
    usados: set[str] = {"índice", "texto", "campos"}
    indice: list[tuple[str, int, object, str, str, str, int]] = []
    filas_texto: list[list] = []
    filas_campos: list[list] = []
    fieles: list[tuple[str, object]] = []
    for pagina in documento.paginas:
        tablas = tablas_por_pagina.get(pagina.indice) or []
        for n, tabla in enumerate(tablas):
            if (pagina.indice, n) in continuan:
                continue                                  # sus filas viven en la hoja de la primera parte
            grupo = cabezas.get((pagina.indice, n))
            siguientes = tuple(tablas_por_pagina[m["pagina"]][m["tabla"]] for m in grupo["tablas"][1:]) if grupo else ()
            paginas_txt = (f"{grupo['paginas'][0] + 1}-{grupo['paginas'][-1] + 1}" if grupo
                           else str(pagina.indice + 1))
            ultima = grupo["paginas"][-1] if grupo else pagina.indice
            etiqueta = f"P{pagina.indice + 1}-{ultima + 1}-T{n + 1}" if grupo else f"P{pagina.indice + 1}-T{n + 1}"
            nombre = _nombre_hoja(etiqueta, usados)
            titulo, multifila = _hoja_tabla(wb, nombre, tabla, siguientes)
            if multifila:
                fieles.append((nombre, tabla))
            filas_total = tabla.n_filas + sum(max(0, c.n_filas - grupo["filas_cabecera"]) for c in siguientes)                 if grupo else tabla.n_filas
            indice.append((nombre, pagina.indice + 1, tabla,
                           _verificacion(pagina, tabla), titulo, paginas_txt, filas_total))
        for ln in sorted(pagina.lineas, key=lambda l: getattr(l, "orden", 0) or 0):
            if (ln.texto or "").strip() and not any(_centro_en(ln.caja, t.caja) for t in tablas):
                filas_texto.append([pagina.indice + 1, ln.texto])
        for c in getattr(pagina, "campos", None) or []:
            filas_campos.append([pagina.indice + 1, c.etiqueta, c.valor, round(c.confianza, 3)])
    _hoja_lista(wb, "Texto", ["Página", "Texto"], filas_texto, [9, 100])
    _hoja_lista(wb, "Campos", ["Página", "Etiqueta", "Valor", "Confianza"], filas_campos,
                [9, 40, 50, 11], tipar={2})
    ws = wb["Índice"]
    for j, t in enumerate(["Hoja", "Página", "Filas", "Columnas", "Origen", "Dudosa", "Verificación", "Título", "Páginas"]):
        _escribir_celda(ws, 1, j + 1, t, negrita=True)
    for i, (nombre, pg, tabla, verif, titulo, paginas_txt, filas_total) in enumerate(indice):
        _escribir_celda(ws, i + 2, 1, nombre)
        celda = ws.cell(row=i + 2, column=1)
        celda.hyperlink = Hyperlink(ref=celda.coordinate, location=f"'{nombre}'!A1", display=nombre)
        for j, v in ((2, pg), (3, filas_total), (4, tabla.n_columnas)):
            _poner_valor(ws, i + 2, j, str(v), v, "0")
        _escribir_celda(ws, i + 2, 5, tabla.origen)
        _escribir_celda(ws, i + 2, 6, "sí" if tabla.dudosa else "no")
        _escribir_celda(ws, i + 2, 7, verif)
        _escribir_celda(ws, i + 2, 8, titulo)
        _escribir_celda(ws, i + 2, 9, paginas_txt)
    if not indice:
        _escribir_celda(ws, 2, 1, "No se detectaron tablas: el contenido está en las hojas Texto y Campos.")
    from openpyxl.utils import get_column_letter
    for j, a in enumerate([16, 9, 8, 10, 10, 8, 30, 40, 10]):
        ws.column_dimensions[get_column_letter(j + 1)].width = a
    ws.freeze_panes = "A2"
    _imprimir_a_ancho(ws, 90)
    for nombre, tabla in fieles:
        _hoja_fiel(wb, _nombre_hoja(f"{nombre} vista", usados), tabla)
    destino = Path(salida)
    verificar_destino(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(destino))
    return len(indice)

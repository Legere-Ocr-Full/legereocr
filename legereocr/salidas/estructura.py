"""JSON semántico del documento: bloques + campos (+ tablas si hay).

La salida "para programas": un dict serializable a JSON con las RELACIONES ya
resueltas — sin obligar al consumidor a re-deducir qué líneas van juntas ni
qué etiqueta describe a qué valor. Complementa (no sustituye) al JSON
canónico de ``legere ocr``: aquí no viajan las líneas crudas, solo la
estructura.

Por página: ``indice`` (0-based), dimensiones, ``origen_texto``, los
``bloques`` (tipo, caja, texto ya fluido/des-guionado, n_lineas, confianza
mínima de sus líneas) y los ``campos`` (etiqueta, valor, cajas, confianza —
el formato exacto del diseño (docs/DISENO.md)). Si el módulo de tablas (nivel 3) dejó
``Pagina.tablas``, se serializan bajo ``"tablas"`` (dataclass → dict; dict →
tal cual) — la clave solo aparece cuando hay tablas, mismo patrón que
``escala_carga`` en el diagnóstico.

Si el documento no pasó por ``relaciones.extraer``, los bloques/campos se
calculan al vuelo sin mutarlo (``relaciones.de_pagina``). Solo líneas
confiables, política única de las salidas.
"""

from __future__ import annotations

import math
from dataclasses import asdict, is_dataclass

from legereocr import relaciones
from legereocr._bidi import quitar_bidi
from legereocr.tipos import Bloque, Campo, Documento, Pagina


def estructura(doc: Documento) -> dict:
    """Dict semántico serializable a JSON de todo el documento.

    Ningún texto (claves y valores, también la ruta) lleva controles bidi de incrustación,
    anulación ni aislamiento (``legereocr._bidi``): un visor que muestre el JSON los obedecería.
    """
    return _sin_bidi({
        "ruta": doc.ruta,
        "version_pipeline": doc.version_pipeline,
        "n_paginas": len(doc.paginas),
        "paginas": [_estructura_pagina(pagina) for pagina in doc.paginas],
    })


def estructura_pagina(pagina: Pagina) -> dict:
    """Dict semántico de UNA página (sin controles bidi, como ``estructura``)."""
    return _sin_bidi(_estructura_pagina(pagina))


def _sin_bidi(valor):
    """``valor`` con los controles bidi quitados de cada texto (dict, lista y tupla en profundidad).

    Un float no finito (NaN, inf) pasa a ``None``: ``json.dumps`` emitiría ``NaN``, que no es JSON válido.
    """
    if isinstance(valor, str):
        return quitar_bidi(valor)
    if isinstance(valor, float) and not math.isfinite(valor):
        return None
    if isinstance(valor, dict):
        return {_sin_bidi(k): _sin_bidi(v) for k, v in valor.items()}
    if isinstance(valor, list):
        return [_sin_bidi(v) for v in valor]
    if type(valor) is tuple:
        return tuple(_sin_bidi(v) for v in valor)
    return valor


def _estructura_pagina(pagina: Pagina) -> dict:
    bloques, campos = relaciones.de_pagina(pagina)
    resultado = {
        "indice": pagina.indice,
        "ancho": pagina.ancho,
        "alto": pagina.alto,
        "origen_texto": pagina.origen_texto,
        "bloques": [_bloque_dict(bloque) for bloque in bloques],
        "campos": [_campo_dict(campo) for campo in campos],
    }
    tablas = getattr(pagina, "tablas", None) or []
    if tablas:
        resultado["tablas"] = [_tabla_dict(tabla) for tabla in tablas]
    formulas = getattr(pagina, "formulas", None) or []
    if formulas:
        # Opt-in (``formulas=True``): cada fórmula es un bloque de tipo "formula" con su LaTeX.
        resultado["formulas"] = [{"tipo": "formula", "caja": [round(float(v), 1) for v in f.caja],
                                  "latex": f.latex, "confianza": round(float(f.confianza), 4)}
                                 for f in formulas]
    return resultado


def _bloque_dict(bloque: Bloque) -> dict:
    return {
        "tipo": bloque.tipo,
        "caja": [round(float(v), 1) for v in bloque.caja],
        "texto": bloque.texto(),
        "n_lineas": len(bloque.lineas),
        "confianza": round(min(linea.confianza for linea in bloque.lineas), 4)
        if bloque.lineas else None,
    }


def extras_campo(campo: Campo) -> dict:
    """Atributos de dominio del campo (``tipo``, ``valido``, ``corregido``, ``valor_original``).

    Solo incluye los que tienen valor: sin ``dominio=`` el dict es vacío y la salida no cambia.
    """
    extras = {}
    if campo.tipo is not None:
        extras["tipo"] = campo.tipo
    if campo.valido is not None:
        extras["valido"] = campo.valido
    if campo.corregido:
        extras["corregido"] = True
    if campo.valor_original is not None:
        extras["valor_original"] = campo.valor_original
    return extras


def _campo_dict(campo: Campo) -> dict:
    return {
        "etiqueta": campo.etiqueta,
        "valor": campo.valor,
        "caja_etiqueta": [round(float(v), 1) for v in campo.caja_etiqueta],
        "caja_valor": [round(float(v), 1) for v in campo.caja_valor],
        "confianza": round(float(campo.confianza), 4),
        **extras_campo(campo),
    }


def _tabla_dict(tabla):
    """Tabla del nivel 3 → dict (duck typing: aún no conocemos su tipo exacto)."""
    if is_dataclass(tabla) and not isinstance(tabla, type):
        return asdict(tabla)
    if isinstance(tabla, dict):
        return tabla
    return {atributo: valor for atributo, valor in vars(tabla).items()
            if not atributo.startswith("_")}

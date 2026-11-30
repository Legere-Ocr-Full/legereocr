"""Tabla de verdad español -> inglés de la API pública (UNA sola fuente).

La usan los mixins de ``Legere`` (``_ingles_api``), los de los tipos (``_ingles_tipos``), el
traductor de perfiles y ``to_dict``. Documentada en ``docs/API-EN.md``. Los nombres en español
siguen funcionando para siempre, sin avisos: esta tabla solo AÑADE sinónimos.

Un test de completitud (``tests/test_api_ingles_completitud.py``) recorre por introspección
``Legere`` y los tipos públicos y exige que cada método, parámetro y campo tenga su nombre aquí:
lo que se añada después hace fallar ese test hasta que se mapee.
"""

from __future__ import annotations

import copy
import dataclasses
import weakref

# --------------------------------------------------------------------------- clases
CLASES: dict[str, str] = {
    "Documento": "Document", "Pagina": "Page", "Linea": "Line", "Palabra": "Word",
    "Bloque": "Block", "Campo": "Field", "Formula": "Formula", "Transformacion": "Transform",
    "ResultadoLote": "BatchResult", "Tabla": "Table", "Celda": "Cell", "Figura": "Figure",
}

EXCEPCIONES: dict[str, str] = {
    "ModelosFaltantesError": "MissingModelsError", "IngestaError": "IngestError",
    "PdfCifradoError": "EncryptedPdfError", "SeguridadError": "SecurityError",
    "LegereCerradoError": "LegereClosedError",
}

# --------------------------------------------------------------------------- campos por clase
CAMPOS: dict[str, dict[str, str]] = {
    "Palabra": {"texto": "text", "caja": "box", "confianza": "confidence"},
    "Linea": {"texto": "text", "caja": "box", "confianza": "confidence", "palabras": "words",
              "orden": "reading_order"},
    "Bloque": {"tipo": "kind", "caja": "box", "lineas": "lines"},
    "Campo": {"etiqueta": "label", "valor": "value", "caja_etiqueta": "label_box",
              "caja_valor": "value_box", "confianza": "confidence", "tipo": "kind",
              "valido": "valid", "corregido": "corrected", "valor_original": "original_value"},
    "Formula": {"caja": "box", "confianza": "confidence", "origen": "origin"},
    "Transformacion": {"rotacion": "rotation", "deskew_grados": "deskew_degrees", "escala": "scale"},
    "Pagina": {"indice": "index", "ancho": "width", "alto": "height", "lineas": "lines",
               "transformacion": "transform", "origen_texto": "text_origin",
               "diagnostico": "diagnostics", "tiempo_ms": "elapsed_ms", "bloques": "blocks",
               "campos": "fields", "calidad": "quality", "idioma_detectado": "detected_lang"},
    "Documento": {"paginas": "pages", "ruta": "path", "version_pipeline": "pipeline_version",
                  "diagnostico": "diagnostics"},
    "ResultadoLote": {"ruta": "path", "documento": "document"},
    "Celda": {"fila": "row", "columna": "column", "caja": "box", "texto": "text",
              "confianza": "confidence", "conf_estructura": "structure_confidence",
              "conf_ocr": "ocr_confidence", "es_encabezado": "is_header"},
    "Figura": {"clase": "category",   # NO ``kind``: chocaría con ``tipo`` en el glosario plano de claves JSON
                "confianza": "confidence", "caja": "box"},
    "Tabla": {"confianza_region": "region_confidence", "n_filas": "n_rows",
              "n_columnas": "n_columns", "celdas": "cells", "encabezados": "headers",
              "registros": "records", "dudosa": "uncertain", "motivo_dudosa": "uncertain_reason",
              "verificacion": "verification"},
}

# Campos que se llaman igual en los dos idiomas (no necesitan alias; el test de completitud los exige aquí).
SIN_CAMBIO: dict[str, frozenset[str]] = {
    "Formula": frozenset({"latex"}), "Pagina": frozenset({"formulas"}),
    "Transformacion": frozenset({"invertible"}), "ResultadoLote": frozenset({"error"}),
    "Celda": frozenset({"rowspan", "colspan"}), "Tabla": frozenset({"region"}),
}

# Métodos (no campos) de los tipos que ganan nombre en inglés.
METODOS_TIPOS: dict[str, dict[str, str]] = {"Bloque": {"texto": "text"}}

# Atributos que el pipeline ASIGNA a la página al pedirlos (no son campos del dataclass: no entran en asdict ni en
# to_dict). {clase: {español: (inglés, anotación)}}. El getter lanza AttributeError si no se asignaron, igual que el español.
DINAMICOS: dict[str, dict[str, tuple[str, str]]] = {
    "Pagina": {"tablas": ("tables", "list[Tabla]"), "figuras": ("figures", "list[Figura]"),
               "regiones": ("regions", "list"), "graficos": ("charts", "list")},
}

# --------------------------------------------------------------------------- Legere
METODOS: dict[str, str] = {
    "analizar": "analyze", "analizar_lote": "analyze_batch", "iterar": "iter_pages",
    "iterar_lote": "iter_batch", "texto": "text", "mejorar": "enhance", "cerrar": "close",
    "pdf_buscable": "searchable_pdf", "pdf_transcrito": "transcribed_pdf", "word": "docx",
    "svg": "vector_svg", "pdf_vectorial": "vector_pdf",
    "excel": "xlsx", "segmentos": "segments", "reinsertar": "reinsert", "traducir": "translate",
    "partir_lote": "split_batch", "comparar": "compare", "ubicar": "locate",
    "ubicar_lote": "locate_batch", "anonimizar": "anonymize", "manifiesto": "manifest",
    "leer_grafico": "read_chart",
    # propiedades
    "perfil": "profile", "dominio": "domain", "idioma": "lang",
    # protocolo de contexto: no cambian
    "__enter__": "__enter__", "__exit__": "__exit__",
}

# Parámetros de los métodos y del constructor (un único glosario: cada nombre se traduce igual en todas partes).
PARAMETROS: dict[str, str] = {
    "modelo": "model", "ruta": "path", "rutas": "paths", "salida": "output", "salidas": "outputs", "paginas": "pages",
    "pagina": "page", "tablas": "tables", "umbral": "threshold", "idioma": "lang",
    "perfil": "profile", "modelos_dir": "models_dir", "dominio": "domain", "codigos": "barcodes",
    "casillas": "checkboxes", "sellos": "stamps", "firmas_visuales": "visual_signatures",
    "rotulos_firma": "signature_labels", "traducciones": "translations", "documento": "document",
    "imagen": "image", "tipo": "kind", "password": "password", "hotwords": "hotwords", "vlm": "vlm",
    "relaciones": "relations", "formulas": "formulas", "regiones": "regions", "graficos": "charts",
    "modo": "mode", "mrc_lite": "mrc_lite", "pdfa": "pdfa", "tol": "tol", "ibp": "ibp", "pdf": "pdf",
    "niveles": "levels", "relleno": "fill", "pre": "pre", "calibrar_nivel": "calibrate_level", "ruido": "noise", "reducir": "reduce",
    "indice": "bookmarks",
    "conservar_cifrado": "keep_encryption", "indice_layout": "layout_index", "figuras": "figures",
    "formato": "format", "a": "a", "b": "b", "password_a": "password_a", "password_b": "password_b",
    "valor": "value", "extraccion": "extraction", "valores": "values", "anclajes": "anchors",
    "cajas": "boxes", "detectores": "detectors", "reocr": "reocr",
    "exigir_verificacion": "require_verification", "opciones": "options", "origen": "source",
    "destino": "destination", "parametros": "parameters", "rutas_absolutas": "absolute_paths",
    "clave": "key", "de": "source_lang", "glosario": "glossary", "precision": "precision", "beam": "beam",
    "modelos_traduccion": "translation_models_dir",
}

# Cuando un parámetro significa otra cosa en un método concreto (``a`` es la versión «a» en ``comparar`` y el idioma
# de destino en ``traducir``): manda sobre ``PARAMETROS``.
PARAMETROS_POR_METODO: dict[str, dict[str, str]] = {"traducir": {"a": "target_lang", "de": "source_lang"}}


def parametro_en(metodo: str, nombre: str) -> str | None:
    """Nombre inglés del parámetro ``nombre`` de ``metodo`` (None si no está mapeado)."""
    return PARAMETROS_POR_METODO.get(metodo, {}).get(nombre) or PARAMETROS.get(nombre)

# Campos de ``Perfil`` que se pasan como ``**overrides`` al constructor.
OVERRIDES: dict[str, str] = {
    "nombre": "name", "det_modelo": "det_model", "rec_modelo": "rec_model", "int8": "int8",
    "workers": "workers", "intra_op": "intra_op", "rec_batch": "rec_batch",
    "cv2_hilos": "cv2_threads", "arena": "arena", "det_limite_lado": "det_side_limit",
    "tiling": "tiling", "spinning": "spinning", "rec_conc": "rec_conc", "arena_rec": "arena_rec",
    "umbral_confianza": "confidence_threshold", "motor": "engine", "dispositivo": "device",
    "det_dpi_min": "det_min_dpi", "det_score_modo": "det_score_mode",
    "det_umbral_caja": "det_box_threshold", "rec_int8": "rec_int8", "escalar": "upscale",
    "escalar_umbral": "upscale_threshold", "escalar_eleccion": "upscale_choice",
    "escalar_modo": "upscale_mode", "escalar_compuerta": "upscale_gate",
    "escalar_solape": "upscale_overlap", "escalar_banda": "upscale_band", "det_int8": "det_int8",
    "reocr": "reocr", "tablas_estructura": "tables_structure", "nivel2": "level2", "beam": "beam", "lm_ruta": "lm_path",
    "lm_unigramas": "lm_unigrams",
}

# Funciones públicas de ``legereocr.salidas`` (las que se llaman igual en los dos idiomas apuntan a sí mismas).
SALIDAS: dict[str, str] = {
    "alto": "alto", "documento_a_word": "document_to_docx", "escribir_libro": "write_workbook",
    "estructura": "structure", "hocr": "hocr", "layout_texto": "layout_text", "markdown": "markdown",
    "pdf_buscable": "searchable_pdf", "pdf_transcrito": "transcribed_pdf", "reinsertar": "reinsert",
    "svg": "svg", "pdf_vectorial": "vector_pdf",
    "segmentos_traducibles": "translatable_segments", "tablas_a_excel": "tables_to_excel",
    "verificar_traduccion": "verify_translation",
}

# Perfiles: el nombre en inglés -> el canónico (el que ``Perfil.nombre`` reporta, sin cambios).
PERFILES: dict[str, str] = {"light": "minimo", "balanced": "equilibrado", "accurate": "maximo",
                            "auto": "auto"}

# Valores de ``modo`` de los PDF (el valor en español sigue valiendo).
VALORES_MODO: dict[str, str] = {"faithful": "fiel", "presentable": "presentable"}


def nombre_perfil_es(nombre):
    """``"balanced"`` -> ``"equilibrado"``; lo que no es un nombre inglés pasa intacto."""
    if isinstance(nombre, str):
        return PERFILES.get(nombre, nombre)
    return nombre


def modo_es(modo):
    return VALORES_MODO.get(modo, modo) if isinstance(modo, str) else modo


def invertir(tabla: dict[str, str]) -> dict[str, str]:
    """inglés -> español (la tabla debe ser inyectiva: lo verifica un test)."""
    return {en: es for es, en in tabla.items()}


def unir_kwargs(es: dict, en: dict, tabla: dict[str, str]) -> dict:
    """Une kwargs españoles e ingleses en uno español; ``TypeError`` si un parámetro llega con los dos nombres.

    ``en`` trae solo los que el llamador pasó (los valores ``None`` ya filtrados por el mixin con un centinela).
    """
    inversa = invertir(tabla)
    fusion = dict(es)
    for nombre_en, valor in en.items():
        nombre_es = inversa[nombre_en]
        if nombre_es in fusion:
            raise TypeError(f"el parámetro {nombre_es!r} se pasó también como {nombre_en!r}: "
                            f"use solo uno de los dos nombres (the parameter was given twice)")
        fusion[nombre_es] = valor
    return fusion


def traducir_overrides(overrides: dict) -> dict:
    """``Legere(det_side_limit=...)`` -> ``det_limite_lado``; el nombre español pasa intacto; ambos = TypeError."""
    inversa = invertir(OVERRIDES)
    salida: dict = {}
    for clave, valor in overrides.items():
        destino = inversa.get(clave, clave)
        if destino in salida or (destino != clave and destino in overrides):
            raise TypeError(f"el override {destino!r} se pasó también como {clave!r}: use solo uno "
                            f"de los dos nombres (the override was given twice)")
        salida[destino] = valor
    return salida


# --------------------------------------------------------------------------- JSON con claves en inglés
def _recorrer(obj, direccion: str):
    """Copia profunda de ``obj`` con las claves de los dataclass traducidas ("en" o "es").

    El contenido de los dicts libres (``diagnostico``, ``calidad``, ``verificacion``, ``registros``: sus
    claves son datos, p. ej. los encabezados de una tabla) NO se toca.
    """
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        nombre = type(obj).__name__
        tabla = CAMPOS.get(nombre, {})
        mapa = tabla if direccion == "en" else {}
        resultado = {}
        for campo in dataclasses.fields(obj):
            resultado[mapa.get(campo.name, campo.name)] = _recorrer(getattr(obj, campo.name), direccion)
        return resultado
    if isinstance(obj, (list, tuple)):
        return type(obj)(_recorrer(x, direccion) for x in obj)
    if isinstance(obj, dict):
        return {copy.deepcopy(k): _recorrer(v, direccion) for k, v in obj.items()}
    return copy.deepcopy(obj)


def to_dict(obj, keys: str = "es") -> dict:
    """Diccionario del objeto (``Document``/``Documento`` y todo tipo público) para serializar.

    ``keys="es"`` (por defecto) equivale EXACTAMENTE a ``dataclasses.asdict(obj)``; ``keys="en"`` traduce las
    claves de los dataclass al inglés con la tabla de ``legereocr._ingles.CAMPOS``. Solo las claves de la
    ESTRUCTURA: los dicts libres (``diagnostico``, ``calidad``, ``verificacion``, ``registros``) conservan las
    suyas, porque son datos. ``from_dict_keys`` hace el camino inverso.
    """
    if keys not in ("es", "en"):
        raise ValueError(f"keys debe ser 'es' o 'en', no {keys!r}")
    return _recorrer(obj, keys)


def claves_a_espanol(datos, clase: str = "Documento"):
    """Inverso de ``to_dict(keys="en")``: traduce un diccionario con claves en inglés a claves españolas.

    ``clase`` es el nombre (español) del tipo raíz; los tipos anidados se deducen de los campos.
    """
    return _inverso(datos, clase)


# Tipo de lo que contiene cada campo contenedor (para descender con la clase correcta).
_HIJOS: dict[tuple[str, str], str] = {
    ("Documento", "paginas"): "Pagina", ("Pagina", "lineas"): "Linea",
    ("Pagina", "transformacion"): "Transformacion", ("Pagina", "bloques"): "Bloque",
    ("Pagina", "campos"): "Campo", ("Pagina", "formulas"): "Formula",
    ("Linea", "palabras"): "Palabra", ("Bloque", "lineas"): "Linea",
    ("ResultadoLote", "documento"): "Documento", ("Tabla", "celdas"): "Celda",
}


def _inverso(datos, clase: str):
    if isinstance(datos, list):
        return [_inverso(x, clase) for x in datos]
    if not isinstance(datos, dict):
        return copy.deepcopy(datos)
    inversa = invertir(CAMPOS.get(clase, {}))
    salida = {}
    for clave, valor in datos.items():
        es = inversa.get(clave, clave)
        hijo = _HIJOS.get((clase, es))
        salida[es] = _inverso(valor, hijo) if hijo else copy.deepcopy(valor)
    return salida


# =========================================================================== CLI, servicio HTTP y MCP
# Las ENTRADAS (subcomandos, opciones, rutas, parámetros, herramientas) aceptan los dos idiomas para siempre.
# Las SALIDAS visibles por máquinas (claves JSON) siguen en español POR DEFECTO; el inglés es opt-in
# (``--json-keys en``, cabecera ``X-Legere-Keys: en``, ``LEGERE_MCP_IDIOMA=en``). Los VALORES (estados,
# códigos de error, motivos, tipos) no cambian: solo se traducen las claves.

CLI_SUBCOMANDOS: dict[str, str] = {
    "info": "info", "texto": "text", "ocr": "ocr", "lote": "batch", "pdf": "pdf", "layout": "layout",
    "markdown": "markdown", "estructura": "structure", "hocr": "hocr", "alto": "alto", "tablas": "tables",
    "excel": "xlsx", "word": "docx", "segmentos": "segments", "reinsertar": "reinsert",
    "mejorar": "enhance", "traducir": "translate", "cortes": "split", "comparar": "compare", "ubicar": "locate",
    "verificar": "verify", "anonimizar": "anonymize", "svg": "svg",
}

# Opciones largas de ``legere``, ``legere-servicio`` y ``legere-mcp`` (las que no cambian figuran igual).
CLI_OPCIONES: dict[str, str] = {
    "--verbose": "--verbose", "--version": "--version", "--perfil": "--profile", "--modelos": "--models",
    "--vlm": "--vlm", "--idioma": "--lang", "--password": "--password", "--paginas": "--pages",
    "--json": "--json", "--resumen": "--summary", "--codigos": "--barcodes", "--sellos": "--stamps",
    "--firmas-visuales": "--visual-signatures", "--casillas": "--checkboxes", "--tablas": "--tables",
    "--formulas": "--formulas", "--sin-marginales": "--without-margins", "--sin-figuras": "--without-figures",
    "--salida": "--output", "--presentable": "--presentable", "--mrc": "--mrc",
    "--pdfa": "--pdfa", "--transcrito": "--transcribed", "--indice-layout": "--layout-index",
    "--descifrar": "--decrypt", "--md": "--md", "--csv": "--csv", "--pagina": "--page",
    "--manifiesto": "--manifest", "--manifiesto-rutas": "--manifest-paths",
    "--manifiesto-clave": "--manifest-key", "--valor": "--value", "--extraccion": "--extraction",
    "--tipo": "--kind", "--umbral": "--threshold", "--base": "--base", "--origen": "--source",
    "--clave": "--key", "--valores": "--values", "--anclajes": "--anchors", "--caja": "--box",
    "--detector": "--detector", "--documento": "--document", "--modo": "--mode", "--dpi": "--dpi",
    "--relleno": "--fill", "--texto": "--text", "--informe": "--report", "--sin-reocr": "--no-reocr",
    "--conservar-fallida": "--keep-failed", "--html": "--html", "--dominio": "--domain",
    "--json-claves": "--json-keys", "--tol": "--tol", "--niveles": "--levels", "--pre": "--pre",
    "--calibrar-nivel": "--calibrate-level", "--ruido": "--noise", "--reducir": "--reduce",
    "--pdf": "--pdf",
    # legere-servicio y legere-mcp
    "--host": "--host", "--puerto": "--port", "--trabajadores": "--workers", "--cola": "--queue",
    "--plazo": "--timeout", "--raiz": "--root",
    # traducir
    "--a": "--target-lang", "--de": "--source-lang", "--glosario": "--glossary",
    "--glosario-legal": "--legal-glossary", "--precision": "--precision", "--beam": "--beam",
    "--modelos-traduccion": "--translation-models",
}

# Valores de opciones que cambian de nombre (inglés -> español; el español sigue valiendo).
VALORES_TIPO_VALOR: dict[str, str] = {"text": "texto", "number": "numero", "date": "fecha", "code": "codigo"}
VALORES_RELLENO: dict[str, str] = {"black": "negro", "white": "blanco"}
VALORES_DETECTOR: dict[str, str] = {"all": "todos"}
VALORES_CLAVES_JSON = ("es", "en")

# --- servicio HTTP -----------------------------------------------------------------------------------------
HTTP_RUTAS: dict[str, str] = {
    "/salud": "/health", "/metricas": "/metrics", "/v1/trabajos": "/v1/jobs",
    "/v1/trabajos/{id}": "/v1/jobs/{id}", "/v1/trabajos/{id}/resultado": "/v1/jobs/{id}/result",
    "/v1/sincrono/{tipo}": "/v1/sync/{kind}", "/v1/lotes": "/v1/batches", "/v1/lotes/{id}": "/v1/batches/{id}",
}
HTTP_PARAMETROS: dict[str, str] = {
    "tipo": "kind", "paginas": "pages", "tablas": "tables", "modo": "mode", "transcrito": "transcribed",
    "valor": "value", "tipo_valor": "value_kind", "umbral": "threshold", "nombre": "name",
    "sin_marginales": "without_margins", "sin_figuras": "without_figures",
}
HTTP_LOTE: dict[str, str] = {
    "tipo": "kind", "documentos": "documents", "contenido": "content", "nombre": "name",
    "parametros": "parameters",
}
# ``tipo`` de un trabajo (el español sigue valiendo); los que se llaman igual apuntan a sí mismos.
HTTP_TIPOS: dict[str, str] = {
    "texto": "text", "ocr": "ocr", "estructura": "structure", "markdown": "markdown", "pdf": "pdf",
    "word": "docx", "excel": "xlsx", "ubicar": "locate",
}
HTTP_CABECERA_CLAVES = "x-legere-keys"

# --- MCP ------------------------------------------------------------------------------------------------------
MCP_HERRAMIENTAS: dict[str, str] = {"ocr": "ocr", "markdown": "markdown", "ubicar": "locate"}
MCP_ARGUMENTOS: dict[str, str] = {
    "ruta": "path", "paginas": "pages", "tablas": "tables", "valor": "value", "tipo": "kind",
    "umbral": "threshold", "sin_marginales": "without_margins", "sin_figuras": "without_figures",
}
MCP_TITULOS: dict[str, str] = {
    "ocr": "OCR of a document", "markdown": "Markdown of a document", "ubicar": "Locate a value",
}
MCP_DESCRIPCIONES: dict[str, str] = {
    "ocr": "Text of a scanned PDF or image (reading order, without uncertain lines).",
    "markdown": "Semantic Markdown (headings, paragraphs, lists, fields and, with tables=true, tables).",
    "ubicar": "Where a value is in the document (or that it is not): pages, boxes and confidence.",
}
MCP_DESCRIPCIONES_ARGUMENTOS: dict[str, str] = {
    "ruta": "path of the PDF or image (absolute, or relative to the first root)",
    "paginas": "N or N-M (1-based); all pages by default",
}

# --- claves JSON de las salidas ----------------------------------------------------------------------------------
# Un único glosario plano: una clave se traduce igual en toda salida. Se parte de los campos de los tipos
# (``CAMPOS``) y se añaden las claves propias de cada salida. Lo que no está aquí pasa sin cambios.
_CLAVES_EXTRA: dict[str, str] = {
    # estructura / documento / tablas
    "n_paginas": "n_pages", "n_lineas": "n_lines", "tablas": "tables", "pagina": "page",
    "continuacion": "continuation", "grupo": "group", "continua_de": "continues_from",
    "continua_en": "continues_in", "cabecera_repetida": "repeated_header", "filas_cabecera": "header_rows",
    # segmentos traducibles
    "id": "id", "no_traducir": "do_not_translate", "inicio": "start", "fin": "end",
    # ubicar (anclaje)
    "valor": "value", "estado": "status", "puntaje": "score", "coincidencias": "matches",
    "n_exactas": "n_exact", "ambiguo": "ambiguous", "mejor": "best", "resumen": "summary",
    "resultados": "results", "total": "total", "exacto": "exact", "aproximado": "approximate",
    "ausente": "absent", "linea": "line", "texto_leido": "text_read", "motivo": "reason",
    "confianza_ocr": "min_ocr_confidence", "caja_pdf": "pdf_box",
    # cortes de lote
    "umbral": "threshold", "propuesta": "proposal", "cortes": "cuts", "dudosos": "doubtful_cuts",
    "tramos": "ranges", "separadoras": "separators", "senales": "signals", "nombre": "name",
    "peso": "weight", "detalle": "detail", "desde": "from", "hasta": "to",
    # comparar
    "paginas_a": "pages_a", "paginas_b": "pages_b", "palabras_a": "words_a", "palabras_b": "words_b",
    "avisos": "warnings", "diferencias": "differences", "ubicaciones": "locations",
    "aproximada": "is_approximate", "cambios": "changes", "inciertos": "uncertain_changes", "por_tipo": "by_kind",
    "ruido_descartado": "discarded_noise",
    # verificar / anonimizar
    "huella_ok": "fingerprint_ok", "firma": "signature", "rol": "role", "zonas": "zones",
    "paginas_afectadas": "affected_pages", "palabras_retiradas": "removed_words",
    "valores_no_ubicados": "unlocated_values", "residuos": "residues", "comprobaciones": "checks",
    # servicio HTTP
    "creado": "created", "lote": "batch", "resultado": "result", "segundos": "seconds",
    "parcial": "partial", "codigo": "code", "mensaje": "message", "enlaces": "links", "trabajos": "jobs",
    "por_estado": "by_status", "referencia": "reference",
    # gráficos (``Grafico.a_dict``, bajo ``paginas[].graficos``)
    "graficos": "charts", "categorias": "categories", "categoria": "category_name", "serie": "series_name", "valores": "values",
    "dudoso": "doubtful", "nota": "note",
}


def _glosario_claves() -> dict[str, str]:
    plano: dict[str, str] = {}
    for tabla in CAMPOS.values():
        plano.update(tabla)
    plano.update(_CLAVES_EXTRA)
    return plano


CLAVES_JSON: dict[str, str] = _glosario_claves()
# Claves cuyo CONTENIDO son datos libres (encabezados de tabla, señales del diagnóstico...): la clave se
# traduce, el contenido no.
OPACOS: frozenset[str] = frozenset({"diagnostico", "calidad", "verificacion", "registros", "detalle",
                                    "por_tipo", "por_estado", "comprobaciones"})
# Claves cuyo contenido es un diccionario con claves de DATOS (las del usuario) y valores estructurados.
MAPAS_DE_DATOS: frozenset[str] = frozenset({"resultados"})


def traducir_claves(datos, a: str = "en"):
    """Copia de ``datos`` (JSON ya armado en español) con las claves del glosario traducidas.

    ``a="es"`` devuelve los datos tal cual (copia); ``a="en"`` traduce las claves estructurales con
    ``CLAVES_JSON``. Los contenidos de ``OPACOS`` no se tocan; en ``MAPAS_DE_DATOS`` se conservan las
    claves y se traducen los valores.
    """
    if a not in VALORES_CLAVES_JSON:
        raise ValueError(f"keys debe ser 'es' o 'en', no {a!r}")
    if a == "es":
        return copy.deepcopy(datos)
    return _traducir(datos, CLAVES_JSON, False)


def claves_a_espanol_json(datos):
    """Inverso de ``traducir_claves(datos, "en")`` para salidas JSON (glosario plano)."""
    return _traducir(datos, invertir(CLAVES_JSON), True)


def _traducir(datos, mapa: dict[str, str], inverso: bool, mapa_datos: bool = False):
    if isinstance(datos, list):
        return [_traducir(x, mapa, inverso) for x in datos]
    if isinstance(datos, dict):
        if mapa_datos:    # claves = datos del usuario; los valores sí se descienden
            return {k: _traducir(v, mapa, inverso) for k, v in datos.items()}
        # en sentido inverso las claves que llegan están en inglés: los conjuntos se traducen con el glosario DIRECTO
        # (``mapa`` es inglés -> español y no sirve para ello: dejaba traducir el contenido de los dicts libres)
        opacos = {CLAVES_JSON.get(k, k) for k in OPACOS} if inverso else OPACOS
        libres = {CLAVES_JSON.get(k, k) for k in MAPAS_DE_DATOS} if inverso else MAPAS_DE_DATOS
        salida = {}
        for k, v in datos.items():
            nueva = mapa.get(k, k) if isinstance(k, str) else k
            if k in opacos:
                salida[nueva] = copy.deepcopy(v)
            else:
                salida[nueva] = _traducir(v, mapa, inverso, k in libres)
        return salida
    return copy.deepcopy(datos)


# --- ayudas de entrada -------------------------------------------------------------------------------------------
def banderas_cli(es: str) -> tuple[str, ...]:
    """``"--salida"`` -> ``("--output", "--salida")``; sin traducción distinta, ``("--salida",)``."""
    en = CLI_OPCIONES.get(es, es)
    return (en, es) if en != es else (es,)


def subcomando_cli(subcomandos, es: str, **kw):
    """``add_parser`` con el nombre en inglés como principal y el español como alias."""
    en = CLI_SUBCOMANDOS.get(es, es)
    if en == es:
        return subcomandos.add_parser(es, **kw)
    return subcomandos.add_parser(en, aliases=[es], **kw)


_VISTAS: dict[int, dict[str, str]] = {}
_ACUMULADORAS = ("append", "append_const", "count", "extend")


def _accion_con_par(accion, es: str, en: str):
    """Subclase de ``accion`` que rechaza (error de uso, código 2) usar el nombre español y el inglés de la
    MISMA opción en una línea de comandos. Repetir el mismo nombre conserva lo de argparse (gana la última)."""
    class _AccionConPar(accion):
        def __call__(self, parser, namespace, values, option_string=None):
            if option_string in (es, en):
                vistas = _VISTAS.get(id(namespace))
                if vistas is None:      # sin ensuciar el Namespace: la tabla muere con él
                    vistas = _VISTAS[id(namespace)] = {}
                    weakref.finalize(namespace, _VISTAS.pop, id(namespace), None)
                previa = vistas.setdefault(self.dest, option_string)
                if previa != option_string:
                    parser.error(f"las opciones {previa} y {option_string} son la misma opción (español e "
                                 f"inglés): use solo una (options {previa} and {option_string} are the "
                                 f"same option: use only one)")
            return super().__call__(parser, namespace, values, option_string)

    _AccionConPar.__name__ = accion.__name__
    return _AccionConPar


def opcion_cli(parser, es: str, *cortas: str, **kw):
    """Añade la opción larga ``es`` con su nombre inglés en el MISMO argumento; ``dest`` queda el de hoy.

    Punto único del par de nombres: usar ``--output`` y ``--salida`` a la vez es un error de uso (las que
    acumulan, como ``append``, no pierden datos y se permiten).
    """
    kw.setdefault("dest", es.lstrip("-").replace("-", "_"))
    banderas = banderas_cli(es)
    accion = kw.get("action", "store")
    if len(banderas) == 2 and accion not in _ACUMULADORAS:
        if isinstance(accion, str):
            accion = parser._registry_get("action", accion, accion)
        kw["action"] = _accion_con_par(accion, es, banderas[0])
    return parser.add_argument(*cortas, *banderas, **kw)


def opcion_claves_json(parser):
    """``--json-keys en|es`` (``--json-claves``): idioma de las claves del JSON que emite el comando."""
    return opcion_cli(parser, "--json-claves", dest="json_keys", choices=VALORES_CLAVES_JSON, default="es",
                      metavar="{es,en}",
                      help="language of the JSON keys (default: es; en = English keys, opt-in)")


def unir_nombres(entrada: dict, tabla: dict[str, str], donde: str = "parámetro") -> dict:
    """Normaliza un diccionario de entrada (claves en español o inglés) a claves españolas.

    ``ValueError`` si un mismo dato llega con los dos nombres. Las claves desconocidas pasan intactas
    (cada llamador decide si las rechaza).
    """
    inversa = invertir(tabla)
    salida: dict = {}
    for clave, valor in entrada.items():
        destino = inversa.get(clave, clave) if isinstance(clave, str) else clave
        if destino in salida:
            otro = tabla.get(destino, destino)
            raise ValueError(f"el {donde} {destino!r} llegó también como {otro!r}: use solo uno "
                             f"de los dos nombres (given twice)")
        salida[destino] = valor
    return salida


def tipo_servicio_es(tipo):
    """``"text"`` -> ``"texto"``; lo que no es un tipo inglés pasa intacto."""
    return invertir(HTTP_TIPOS).get(tipo, tipo) if isinstance(tipo, str) else tipo

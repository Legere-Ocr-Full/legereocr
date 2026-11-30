"""Control de calidad por página: puntaje 0-1 con CAUSA legible, páginas en blanco y duplicadas.

Es una capa de LECTURA sobre lo que el pipeline ya midió: el diagnóstico de ``pre`` (nitidez,
ruido, contraste de tinta), las confianzas del OCR (``prop_conf_baja``, ``confianza_calibrada_media``)
y la transformación aplicada (giro, enderezado). Solo añade tres medidas baratas sobre la imagen
corregida: cobertura de tinta (para «en blanco»), altura de letra y huella perceptual (para
«duplicada»). Cero lógica de dominio.

Resultado por página (``Pagina.calidad``, claves planas y serializables):

- ``puntaje``: 0-1, 1 = legible sin reservas. Es el complemento de la OR probabilística de las
  gravedades de cada causa (``1 - Π(1 - g)``), no una media: una sola causa grave basta para bajarlo.
- ``causas`` / ``gravedades``: causas detectadas (de mayor a menor gravedad) y su gravedad 0-1.
  Vocabulario: ``borrosa``, ``poca_resolucion``, ``ruidosa``, ``poco_contraste``, ``torcida``,
  ``girada``, ``cortada``, ``baja_confianza_ocr``, ``en_blanco`` e ``ilegible`` (error de página).
- ``causa_principal`` y ``mensaje`` (frase legible); ``recomendacion``: ``"ok"`` | ``"revisar"`` |
  ``"re-escanear"`` | ``"omitir"`` (hoja en blanco).
- ``en_blanco``: regla DUAL — sin líneas confiables Y casi sin tinta (una hoja con firma o sello
  tenue no es blanca; el reverso visto por transparencia sí). ``huella``: dHash hexadecimal.
- ``duplicada_de`` / ``tipo_duplicado`` (las pone ``marcar_duplicadas`` a nivel de documento).

``girada`` y ``torcida`` describen lo que el pipeline CORRIGIÓ: penalizan poco, avisan de que el
original venía así (el enderezado de ángulos grandes es menos fiable).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np
from .percentil import percentil

from .tipos import Linea, Pagina

# ---- umbrales (calibrados con benchmark/calidad/medir.py) ---------------------
NITIDEZ_OK = 1.5            # = pre.diagnostico.UMBRAL_BORROSA: por debajo empieza la desenfocada
NITIDEZ_PEOR = 0.05         # gravedad 1.0 (texto ilegible por desenfoque)
ALTO_LINEA_OK = 14.0        # px de alto de línea (original) por encima: resolución suficiente
ALTO_LINEA_PEOR = 7.0       # gravedad 1.0
RUIDO_OK = 4.0              # = pre.diagnostico.UMBRAL_RUIDOSA
RUIDO_PEOR = 12.0
CONTRASTE_OK = 100.0        # = pre.diagnostico.UMBRAL_BAJO_CONTRASTE
CONTRASTE_PEOR = 30.0
CORTE_TOLERANCIA = 0.004    # fracción del lado: una caja que llega más cerca del borde «toca»
CORTE_MIN_LINEAS = 3        # menos líneas tocando el borde no se considera recorte
PROP_BAJA_OK = 0.15
PROP_BAJA_PEOR = 0.65
COBERTURA_BLANCO = 0.0015   # fracción de píxeles con tinta clara: por debajo, la hoja está vacía
DELTA_TINTA = 60            # niveles bajo el papel que cuentan como tinta clara
BANDA_BORDE = 0.05          # fracción del lado ignorada (sombras de escáner, perforaciones)
MINIMO_LINEAS_ALTO = 3      # para medir altura de letra y recortes hacen falta algunas líneas
LISTAR = 0.25               # gravedad bruta desde la que una causa se informa
DESCUENTO_RESOLUCION = 0.5  # la resolución perdida no se recupera: pesa más aunque el OCR lea
TINTA_MINIMA = 0.01         # cobertura tenue desde la que una página sin texto tiene tinta que medir
DESCUENTO_LEGIBLE = 0.2     # peso de una causa de imagen cuando el OCR leyó sin dudas (el pipeline la compensó)
CONTRASTE_FANTASMA = 70.0   # tinta de reverso: contraste de tinta por debajo
CONF_FANTASMA = 0.6         # y confianza calibrada media por debajo

UMBRAL_RESCANEAR = 0.5
UMBRAL_REVISAR = 0.75

# huella perceptual
LADO_HUELLA = 16            # 16x16 = 256 bits
BITS_IDENTICA = 4           # copia casi exacta; un re-escaneo mide 9-26 bits y es «mismo_contenido»
BITS_CANDIDATA = 80         # distancia máxima para confirmar con el texto
SIM_MISMO_CONTENIDO = 0.93
SIM_IDENTICA_TEXTO = 0.985
MIN_CHARS_TEXTO = 40        # menos texto no sirve para confirmar duplicados
MAX_PAGINAS_TODOS_CONTRA_TODOS = 400

_MENSAJES = {
    "borrosa": "imagen desenfocada",
    "poca_resolucion": "poca resolución (letra muy pequeña en píxeles)",
    "ruidosa": "mucho ruido o grano",
    "poco_contraste": "poco contraste entre tinta y papel",
    "torcida": "página torcida (se enderezó)",
    "girada": "página girada (se corrigió la orientación)",
    "cortada": "texto cortado por el borde de la página",
    "baja_confianza_ocr": "el OCR lee con poca confianza",
    "en_blanco": "página en blanco",
    "ilegible": "página ilegible",
}
_CAUSAS_DE_IMAGEN = {"borrosa", "poca_resolucion", "ruidosa", "poco_contraste", "cortada"}


def _rampa(valor: float, bueno: float, malo: float) -> float:
    """0 si ``valor`` está del lado bueno de ``bueno``; 1 en ``malo``; lineal entre ambos."""
    if bueno == malo:
        return 0.0
    return float(min(1.0, max(0.0, (valor - bueno) / (malo - bueno))))


def _gris(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        g = img
    else:
        g = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    return g if g.dtype == np.uint8 else np.clip(g, 0, 255).astype(np.uint8)


def _reducir(g: np.ndarray, lado: int) -> np.ndarray:
    mayor = max(g.shape[:2])
    if mayor <= lado:
        return g
    f = lado / mayor
    return cv2.resize(g, (max(1, round(g.shape[1] * f)), max(1, round(g.shape[0] * f))),
                      interpolation=cv2.INTER_AREA)


def cobertura_tinta(img: np.ndarray, gris: np.ndarray | None = None) -> tuple[float, float]:
    """``(tinta clara, tinta tenue)``: fracción de píxeles bajo el papel en ``DELTA_TINTA`` y en 20 niveles.

    Ignora una banda de ``BANDA_BORDE`` (sombras del escáner, perforaciones) y suaviza con mediana
    3x3 para que el grano suelto no cuente como tinta.
    """
    g = cv2.medianBlur(_reducir(_gris(img) if gris is None else gris, 1000), 3)
    h, w = g.shape
    mh, mw = int(h * BANDA_BORDE), int(w * BANDA_BORDE)
    centro = g[mh:h - mh, mw:w - mw] if h > 2 * mh + 8 and w > 2 * mw + 8 else g
    papel = percentil(centro, 90.0)
    return (float(np.mean(centro < papel - DELTA_TINTA)),
            float(np.mean(centro < papel - 20)))


def huella(img: np.ndarray, gris: np.ndarray | None = None) -> str:
    """dHash de ``LADO_HUELLA``² bits (hexadecimal) sobre el gris suavizado: tolera desplazamientos y ruido."""
    g = _reducir(_gris(img) if gris is None else gris, 800)
    g = cv2.GaussianBlur(g, (0, 0), max(g.shape) / 120.0)
    chico = cv2.resize(g, (LADO_HUELLA + 1, LADO_HUELLA), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (chico[:, 1:] > chico[:, :-1]).astype(np.uint8).ravel()
    return np.packbits(bits).tobytes().hex()


def distancia_huellas(a: str | None, b: str | None) -> int | None:
    """Distancia de Hamming entre dos huellas (None si falta alguna o difieren en tamaño)."""
    if not a or not b or len(a) != len(b):
        return None
    return int(np.unpackbits(np.frombuffer(bytes.fromhex(a), np.uint8)
                             ^ np.frombuffer(bytes.fromhex(b), np.uint8)).sum())


def _lineas_buenas(lineas: Sequence[Linea], n_dudosas: int) -> list[Linea]:
    """Líneas confiables según la invariante del pipeline (las dudosas van al final)."""
    n = max(0, len(lineas) - max(0, n_dudosas))
    return list(lineas[:n])


def _alto_mediano(lineas: Sequence[Linea], escala: float) -> float | None:
    altos = [(l.caja[3] - l.caja[1]) for l in lineas if l.caja[3] > l.caja[1]]
    if len(altos) < MINIMO_LINEAS_ALTO:
        return None
    return float(np.median(altos)) / max(escala, 1e-6)


def _lineas_tocando_borde(lineas: Sequence[Linea], ancho: int, alto: int) -> int:
    tx, ty = ancho * CORTE_TOLERANCIA, alto * CORTE_TOLERANCIA
    n = 0
    for l in lineas:
        x0, y0, x1, y1 = l.caja
        # solo bordes laterales y superior/inferior con la línea realmente dentro de la página
        if x0 <= tx or x1 >= ancho - tx or y0 <= ty or y1 >= alto - ty:
            n += 1
    return n


def evaluar(img: np.ndarray | None, diagnostico: dict, lineas: Sequence[Linea],
            transformacion=None, ancho: int = 0, alto: int = 0,
            original: np.ndarray | None = None) -> dict:
    """Puntaje, causas y recomendación de UNA página OCR. ``img``: imagen corregida (o None).

    ``original``: la imagen orientada SIN corregir, con la que se mide la tinta (las recetas de
    contraste del preprocesado la realzan y taparían el reverso o la tinta tenue).

    No modifica nada y no lanza por datos raros: ante un diagnóstico incompleto omite esa causa.
    """
    d = diagnostico or {}
    n_dudosas = int(d.get("n_dudosas", 0) or 0)
    buenas = _lineas_buenas(lineas, n_dudosas)
    grav: dict[str, float] = {}

    cob_clara = cob_tenue = gris_img = None
    medida = original if original is not None and getattr(original, "size", 0) else img
    if medida is not None and getattr(medida, "size", 0):
        # si se mide sobre la misma imagen que la huella, la conversión a gris se hace una sola vez
        gris_img = _gris(img) if medida is img else None
        cob_clara, cob_tenue = cobertura_tinta(medida, gris_img)
    h_img, w_img = (img.shape[:2] if img is not None and getattr(img, "size", 0) else (alto, ancho))

    n_total = len(lineas)
    prop = d.get("prop_conf_baja")
    cm = d.get("confianza_calibrada_media")
    ctin = d.get("contraste_tinta")
    # --- en blanco: regla dual (casi sin tinta clara Y nada legible) -----------------------
    # «nada legible»: sin líneas confiables, o el reverso visto por transparencia: tinta tenue y el
    # OCR lee fantasmas con confianza floja (media calibrada baja, casi todas las líneas flojas).
    fantasmas = (ctin is not None and float(ctin) < CONTRASTE_FANTASMA and prop is not None
                 and float(prop) >= 0.5 and cm is not None and float(cm) < CONF_FANTASMA)
    en_blanco = (cob_clara is not None and cob_clara < COBERTURA_BLANCO
                 and (not buenas or fantasmas))
    subtipo = None
    puntuables: dict[str, float] = {}      # gravedad bruta por causa (lo que muestra el análisis)
    if en_blanco:
        subtipo = "reverso_translucido" if (cob_tenue or 0.0) > 0.01 else "vacia"
        puntuables["en_blanco"] = 1.0
    else:
        escala = getattr(transformacion, "escala", 1.0) or 1.0
        hay_lineas = n_total >= MINIMO_LINEAS_ALTO
        # sin texto ni tinta las métricas de imagen no dicen nada (firma suelta, sello)
        if hay_lineas or (cob_tenue or 0.0) > TINTA_MINIMA:
            nit = d.get("nitidez")
            if nit is not None:
                puntuables["borrosa"] = _rampa(
                    math.log10(NITIDEZ_OK / max(float(nit), 1e-9)), 0.0, math.log10(NITIDEZ_OK / NITIDEZ_PEOR))
            h_lin = _alto_mediano(buenas or list(lineas), escala) if hay_lineas else None
            if h_lin is not None:
                puntuables["poca_resolucion"] = _rampa(ALTO_LINEA_OK - h_lin, 0.0, ALTO_LINEA_OK - ALTO_LINEA_PEOR)
            if d.get("ruido") is not None:
                puntuables["ruidosa"] = _rampa(float(d["ruido"]), RUIDO_OK, RUIDO_PEOR)
            if ctin is not None and float(ctin) >= 15.0:
                puntuables["poco_contraste"] = _rampa(CONTRASTE_OK - float(ctin), 0.0, CONTRASTE_OK - CONTRASTE_PEOR)
            # una causa explica el síntoma de otra: el desenfoque baja el contraste, el reescalado
            # de letra pequeña parece grano
            if puntuables.get("borrosa", 0) >= LISTAR:
                puntuables["poco_contraste"] = 0.0
            if puntuables.get("poca_resolucion", 0) >= LISTAR:
                puntuables["ruidosa"] = 0.0
            giro = int(getattr(transformacion, "rotacion", 0) or 0)
            if giro:
                puntuables["girada"] = 0.2
            desviacion = abs(float(getattr(transformacion, "deskew_grados", 0.0) or 0.0))
            if desviacion >= 1.0:
                puntuables["torcida"] = 0.1 + 0.3 * _rampa(desviacion, 1.0, 15.0)
            if w_img and h_img:
                tocan = _lineas_tocando_borde(buenas or list(lineas), w_img, h_img)
                if hay_lineas and tocan >= CORTE_MIN_LINEAS:
                    puntuables["cortada"] = min(1.0, 0.3 + 0.7 * _rampa(tocan / n_total, 0.05, 0.4))
            if prop is not None and hay_lineas:
                puntuables["baja_confianza_ocr"] = _rampa(float(prop), PROP_BAJA_OK, PROP_BAJA_PEOR)
        # evidencia del propio OCR: ¿realmente le costó leer? (la imagen fea que se lee bien no es grave)
        evidencia = 1.0 if n_total < MINIMO_LINEAS_ALTO else puntuables.get("baja_confianza_ocr", 0.0)
        grav = {}
        for causa, g in puntuables.items():
            if causa in _CAUSAS_DE_IMAGEN:
                piso = DESCUENTO_RESOLUCION if causa == "poca_resolucion" else DESCUENTO_LEGIBLE
                g = g * (piso + (1.0 - piso) * evidencia)
            grav[causa] = g
    if en_blanco:
        grav = dict(puntuables)
    listadas = {c: g for c, g in puntuables.items()
                if g >= LISTAR or (c in ("girada", "torcida") and g > 0)}
    grav = {c: grav[c] for c in listadas}
    ordenadas = sorted(grav.items(), key=lambda kv: -puntuables[kv[0]])
    puntaje = 1.0
    for _, g in ordenadas:
        puntaje *= 1.0 - min(g, 1.0)
    puntaje = 0.0 if en_blanco else round(float(puntaje), 3)
    causas = [c for c, _ in ordenadas]
    principal = causas[0] if causas else None

    if en_blanco:
        recomendacion = "omitir"
    elif puntaje < UMBRAL_RESCANEAR and any(c in _CAUSAS_DE_IMAGEN for c in causas):
        recomendacion = "re-escanear"
    elif puntaje < UMBRAL_REVISAR:
        recomendacion = "revisar"
    else:
        recomendacion = "ok"
    resultado = {
        "puntaje": puntaje,
        "causas": causas,
        "gravedades": {c: round(puntuables[c], 3) for c, _ in ordenadas},
        "causa_principal": principal,
        "recomendacion": recomendacion,
        "mensaje": _mensaje(principal, causas, recomendacion, subtipo),
        "en_blanco": bool(en_blanco),
        "huella": (huella(img, gris_img) if img is not None and getattr(img, "size", 0) else None),
    }
    if subtipo:
        resultado["subtipo_blanco"] = subtipo
    return resultado


def _mensaje(principal: str | None, causas: list[str], recomendacion: str, subtipo: str | None) -> str:
    if principal == "en_blanco":
        return ("página en blanco (reverso visto por transparencia)" if subtipo == "reverso_translucido"
                else "página en blanco")
    if not causas:
        return "legible"
    texto = _MENSAJES.get(principal, principal)
    if len(causas) > 1:
        texto += " (también: " + ", ".join(_MENSAJES.get(c, c) for c in causas[1:3]) + ")"
    if recomendacion == "re-escanear":
        texto += "; conviene re-escanear"
    elif recomendacion == "revisar":
        texto += "; conviene revisar"
    return texto


PAGINA_ILEGIBLE = {"puntaje": 0.0, "causas": ["ilegible"], "gravedades": {"ilegible": 1.0},
                   "causa_principal": "ilegible", "recomendacion": "re-escanear",
                   "mensaje": "la página no se pudo leer (error de ingesta o de OCR)",
                   "en_blanco": False, "huella": None}


def evaluar_nativa(lineas: Sequence[Linea]) -> dict:
    """Página con capa de texto nativa: el texto es exacto por construcción (no pasó por el OCR)."""
    return {"puntaje": 1.0, "causas": [], "gravedades": {}, "causa_principal": None,
            "recomendacion": "ok", "mensaje": "texto nativo (exacto)", "en_blanco": not lineas,
            "huella": None}


# ----------------------------------------------------------------------------- duplicadas

def _texto_normalizado(pagina: Pagina) -> str:
    n = max(0, len(pagina.lineas) - int((pagina.diagnostico or {}).get("n_dudosas", 0) or 0))
    crudo = " ".join(l.texto for l in pagina.lineas[:n])
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in crudo).split())


def _similitud(a: str, b: str) -> float:
    from legereocr._texto_difuso import similitud
    return similitud(a, b)


def _digitos(texto: str) -> str:
    return "".join(c for c in texto if c.isdigit())


def _digitos_coinciden(a: str, b: str) -> bool:
    """Dos páginas de la misma plantilla con cifras distintas NO son la misma página."""
    da, db = _digitos(a), _digitos(b)
    if max(len(da), len(db)) < 8:
        return True
    return _similitud(da, db) >= 0.9


def _clasificar_par(pi: Pagina, pj: Pagina, ti: str, tj: str) -> str | None:
    """``"identica"`` | ``"mismo_contenido"`` | None para el par (i anterior, j posterior)."""
    ci = (pi.calidad or {})
    cj = (pj.calidad or {})
    dist = distancia_huellas(ci.get("huella"), cj.get("huella"))
    hay_texto = len(ti) >= MIN_CHARS_TEXTO and len(tj) >= MIN_CHARS_TEXTO
    if hay_texto:
        sim = _similitud(ti, tj)
        if sim < SIM_MISMO_CONTENIDO or not _digitos_coinciden(ti, tj):
            return None
        if sim >= SIM_IDENTICA_TEXTO and dist is not None and dist <= BITS_IDENTICA:
            return "identica"
        if sim >= SIM_IDENTICA_TEXTO and dist is None:
            return "identica"
        return "mismo_contenido"
    # sin texto suficiente (fotos, planos): solo la huella, con el umbral estricto
    if len(ti) < MIN_CHARS_TEXTO and len(tj) < MIN_CHARS_TEXTO and dist is not None and dist <= BITS_IDENTICA:
        return "identica"
    return None


def marcar_duplicadas(paginas: Sequence[Pagina]) -> list[dict]:
    """Detecta páginas repetidas y anota ``calidad["duplicada_de"]`` en la POSTERIOR de cada par.

    Una página repetida apunta a su primera aparición. Excluye las en blanco (ya tienen su propia
    marca). ``tipo_duplicado``: ``identica`` (huella casi igual y mismo texto) o ``mismo_contenido``
    (mismo texto, otra pasada del escáner). Devuelve ``[{"pagina", "duplicada_de", "tipo"}, ...]``
    con índices de ``Pagina.indice``. Cuadrática en páginas solo para lotes chicos; en grandes solo
    compara pares candidatos por huella o texto idéntico.
    """
    cand = [p for p in paginas if p.calidad and not p.calidad.get("en_blanco") and "error" not in (p.diagnostico or {})]
    textos = {p.indice: _texto_normalizado(p) for p in cand}
    todos = len(cand) <= MAX_PAGINAS_TODOS_CONTRA_TODOS
    por_texto: dict[str, int] = {}
    encontrados: list[dict] = []
    ya: set[int] = set()
    for pos, pj in enumerate(cand):
        tj = textos[pj.indice]
        pares: list[Pagina] = []
        if todos:
            pares = cand[:pos]
        else:
            previa = por_texto.get(tj) if len(tj) >= MIN_CHARS_TEXTO else None
            pares = [p for p in cand[:pos]
                     if (d := distancia_huellas(p.calidad.get("huella"), pj.calidad.get("huella"))) is not None
                     and d <= BITS_CANDIDATA]
            if previa is not None:
                pares = [p for p in cand if p.indice == previa] + pares
        for pi in pares:
            if pi.indice in ya:                  # que apunte a la primera aparición, no a una copia
                continue
            tipo = _clasificar_par(pi, pj, textos[pi.indice], tj)
            if tipo:
                pj.calidad["duplicada_de"] = pi.indice
                pj.calidad["tipo_duplicado"] = tipo
                encontrados.append({"pagina": pj.indice, "duplicada_de": pi.indice, "tipo": tipo})
                ya.add(pj.indice)
                if tipo == "identica":
                    pj.calidad.setdefault("avisos", []).append(f"idéntica a la página {pi.indice + 1}")
                break
        if len(tj) >= MIN_CHARS_TEXTO:
            por_texto.setdefault(tj, pj.indice)
    return encontrados


def resumen_documento(paginas: Sequence[Pagina], duplicadas: list[dict]) -> dict:
    """Agregado para ``Documento.diagnostico["calidad"]`` (índices 0-based como ``Pagina.indice``)."""
    con = [p for p in paginas if p.calidad]
    punt = [p.calidad["puntaje"] for p in con if not p.calidad.get("en_blanco")]
    return {
        "paginas_evaluadas": len(con),
        "puntaje_medio": round(float(np.mean(punt)), 3) if punt else None,
        "re_escanear": [p.indice for p in con if p.calidad.get("recomendacion") == "re-escanear"],
        "revisar": [p.indice for p in con if p.calidad.get("recomendacion") == "revisar"],
        "en_blanco": [p.indice for p in con if p.calidad.get("en_blanco")],
        "duplicadas": duplicadas,
    }


def anotar_documento(doc) -> None:
    """Marca duplicadas y deja el resumen en ``doc.diagnostico["calidad"]``. Nunca lanza."""
    try:
        dup = marcar_duplicadas(doc.paginas)
        doc.diagnostico["calidad"] = resumen_documento(doc.paginas, dup)
    except Exception as exc:                              # la calidad es informativa: no tumba el análisis
        import logging
        logging.getLogger("legereocr.calidad").warning("control de calidad omitido: %s", exc)

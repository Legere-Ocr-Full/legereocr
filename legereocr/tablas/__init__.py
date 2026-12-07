"""Extracción de tablas como REGISTROS: layout → estructura → cruce con el OCR propio.

El nivel 3 de la capa relacional. Flujo de ``extraer_tablas``:

1. ``detector`` (PP-DocLayout-S, ~4.7 MB) localiza las regiones de clase
   ``table`` sobre la imagen CORREGIDA — la misma sobre la que viven las cajas
   del pipeline, ya enderezada por ``pre.corregir``.
2. ``estructura`` (SLANet-plus de RapidTable, ~7.4 MB) convierte cada recorte
   en una rejilla lógica: filas/columnas/spans con bbox por celda.
3. ``cruce`` asigna las palabras YA reconocidas por el pipeline a las celdas
   (contención del centro, con rescate por cercanía) — **sin re-OCRear nada**:
   la calidad del texto es la del pipeline completo (re-OCR selectivo, beam).
4. ``registros`` liga cada celda de datos a su encabezado de columna y arma la
   lista de dicts; la confianza por celda es ``min(estructura, OCR)``.
5. ``verificacion`` re-cuenta filas/columnas SOLO con la geometría de las
   palabras; si discrepa fuerte de SLANet, la tabla sale ``dudosa=True``.

Carga perezosa REAL: importar este módulo no toca ONNX; las sesiones se crean
en la primera tabla extraída y se comparten (cacheadas por carpeta de modelos).
El núcleo sigue agnóstico: nada aquí asume idioma ni tipo de documento.

Uso::

    import legereocr, legereocr.tablas, cv2
    ocr = legereocr.Legere()
    pagina, imagen = ocr._procesar_pagina(cruda, devolver_imagen=True)  # o vía CLI
    tablas = legereocr.tablas.extraer_tablas(pagina, imagen)
    tablas[0].registros        # [{"ITEM": "1", "VALOR": "$5.000.000", ...}, ...]
    tablas[0].markdown()
"""

from __future__ import annotations
from .. import _entorno

import csv
import html as _html
import io
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from legereocr._bidi import quitar_bidi
from legereocr._ingles_tipos import _CeldaEn, _FiguraEn, _TablaEn
from legereocr.tipos import Documento, Linea, Pagina

from . import filas as _filas
from .alineacion import rejilla_por_alineacion
from .cruce import asignar_a_celdas, palabras_en_region, texto_de_celda
from .detector import (CLASE_TABLA, CLASES_FIGURA, CLASES_LAYOUT, CLASES_TEXTO,
                       UMBRAL_REGION_DEFECTO, DetectorLayout, DetectorLayoutDETR,
                       DetectorLayoutUnion, RegionLayout)
from .fondo import parece_escaneo
from .conciliacion import reasignar_con_conciliacion, rejilla_por_geometria
from .estructura import (LADO_SLANEXT, VOCAB_SLANET, ClasificadorTabla, DetectorCeldas,
                         EstructuraSLANet, RejillaTabla, reasignar_cajas)
from .registros import (confianza_de_celda, construir_registros, titulo_de_tabla,
                        nombres_de_columnas)
from .verificacion import verificar

__all__ = ["Tabla", "Celda", "Figura", "ExtractorTablas", "extraer_tablas", "extraer_tabla_en_region",
           "extraer_figuras", "extraer_regiones_visuales", "figuras_fuera_de_tablas",
           "modelos_disponibles", "RegionLayout", "RejillaTabla", "CLASES_LAYOUT",
           "CLASES_FIGURA", "CLASES_TEXTO", "CLASE_TABLA", "UMBRAL_REGION_DEFECTO",
           "UMBRAL_FIGURA_DEFECTO", "UMBRAL_TABLA_VISUAL"]

_log = logging.getLogger("legereocr.tablas")
_XL_AVISADOS: set[str] = set()      # modelos XL ya avisados como ausentes (una vez por proceso)
_XL_AVISADOS_LOCK = threading.Lock()

# --- CSV: prevención de inyección de fórmulas (OWASP CSV/formula injection) ---
# El texto de las celdas viene de documentos HOSTILES (OCR de terceros). Una
# celda cuyo PRIMER carácter es uno de estos es interpretada como fórmula por
# Excel/LibreOffice/Sheets al abrir el CSV — desde ``+1+1`` hasta el clásico
# ``=cmd|' /C calc'!A0`` (ejecución de comandos vía DDE). El comillado RFC 4180
# que ya hace ``csv.writer`` NO defiende de esto: la fórmula sobrevive entre
# comillas. Mitigación OWASP: prefijar la celda con un apóstrofo (configurable),
# que Excel/Sheets tratan como "esto es texto literal, no lo evalúes".
# Incluye los controles de borde (TAB/CR/LF): un salto de línea inicial dentro
# de una celda comillada también dispara la evaluación en algunos clientes.
_DISPARADORES_FORMULA = ("=", "+", "-", "@", "\t", "\r", "\n")
_PREFIJO_FORMULA_DEFECTO = "'"
# Posición tras un corte de celda («;», TAB, CR, LF) seguida de un disparador, aunque haya comillas en medio
# (un lector que abre campo en esa comilla deja el disparador al inicio). Ancho cero: con dos cortes seguidos
# («\t\t=») se blindan los dos inicios, no solo el primero.
_RE_CORTE_FORMULA = re.compile(r'(?<=[;\t\r\n])(?="*[=+\-@\t])')

# Margen del recorte alrededor de la región del layout, en fracción del lado
# mayor de la región (la caja de PP-DocLayout a veces rasura el borde exterior
# de la tabla; SLANet tolera bien un poco de contexto).
_MARGEN_RECORTE = 0.01
_MARGEN_RECORTE_MIN_PX = 4

# --- Rescate condicional de candidatas débiles (medido en el benchmark) ---
# PP-DocLayout-S reparte la probabilidad de una misma región entre clases que
# compiten (table/image/chart comparten caja casi idéntica): en tablas grandes
# y ralas la clase table puede quedar a 0.22-0.33 con image a 0.9 — la región
# es correcta, la etiqueta dudó (3/12 del benchmark sintético se perdían así).
# En vez de bajar el umbral a ciegas, una candidata table en
# [UMBRAL_PROVISIONAL, umbral) se EXTRAE y solo se acepta si la evidencia
# interna la respalda: rejilla no dudosa (la verificación geométrica
# independiente coincide), >= 2 columnas y >= 4 celdas con texto — un bloque
# de texto corrido mal etiquetado no pasa ese triple filtro.
UMBRAL_PROVISIONAL = 0.2
_MIN_COLUMNAS_PROVISIONAL = 2
_MIN_CELDAS_TEXTO_PROVISIONAL = 4
# Una provisional que solapa fuerte (IoU) una tabla ya aceptada es la misma
# región repetida por el NMS por-clase: se descarta.
_IOU_DUPLICADO = 0.5
# Fracción de una candidata débil cubierta por una tabla aceptada a partir de la cual es un trozo suyo.
_FRAC_PROVISIONAL_ANIDADA = 0.8


# Sobre este múltiplo de columnas de SLANet frente a las del texto, la rejilla por alineación no se ofrece.
_MULTIPLO_COLUMNAS_SLANET = 2


def hermanas_activo() -> bool:
    """``LEGERE_TABLAS_HERMANAS=1`` (opt-in): rescata también la candidata débil que repite la huella de una tabla
    aceptada (mismo ancho y franja), aunque su rejilla no pase el triple filtro."""
    return _entorno.booleano("LEGERE_TABLAS_HERMANAS", False)

# --- Figuras (contenido gráfico para el PDF transcrito) ---
# Una "figura" que cubre casi toda la página suele ser el escaneo entero mal
# etiquetado como imagen: reinsertarla taparía la transcripción completa.
_MAX_FRACCION_PAGINA_FIGURA = 0.92
# Umbral de confianza para aceptar una figura. MÁS BAJO que el de tablas (0.5)
# a propósito: medido en la carpeta local de datos (jun 2026), los logos tenues y los bloques
# de FIRMAS MANUSCRITAS —que el OCR no lee y solo se preservan como imagen—
# caen a 0.30-0.35; con las guardas de abajo (página entera, dedup, árbitro de
# texto, solape con tablas) bajar el umbral captura ese contenido SIN convertir
# texto en imagen. ``LEGERE_FIGURAS_UMBRAL`` lo pisa (0 = sin tope inferior).
UMBRAL_FIGURA_DEFECTO = 0.3
# Piso para PEDIR regiones al detector: por debajo el modelo es puro ruido, pero
# se baja un poco respecto al umbral para tener regiones de TEXTO competidoras
# con las que arbitrar (una figura cubierta por texto más confiable se descarta).
_UMBRAL_FIGURA_PISO = 0.25
# Fracción de la figura que debe cubrir una región de texto MÁS confiable para
# declararla texto mal etiquetado (no figura).
_FRAC_CUBIERTA_TEXTO = 0.6
# --- Regiones tabulares a RASTERIZAR para el PDF transcrito (fidelidad visual) ---
# Las "tablas" de estos documentos son rejillas de formulario que SLANet marca
# dudosa (no reconstruibles como celdas) — pero se quiere que SE VEAN
# idénticas. Solución: recortar la región y reinsertarla como imagen (igual que
# una figura), suprimiendo su texto. Un bloque de FIRMAS sale como `table`/`image`
# y por aquí se preserva tal cual (lo pidió el usuario). Umbral propio (bajo:
# estas regiones caen a 0.30-0.42).
UMBRAL_TABLA_VISUAL = 0.3
# Tope de tamaño: una región tabular que cubre casi toda la página no es una
# tabla concreta sino "el cuerpo entero" — rasterizarla mataría el texto
# seleccionable de media página; se deja como texto.
_MAX_FRAC_TABLA_VISUAL = 0.55
# Máximo de palabras OCR DENTRO de una figura: un gráfico/logo/sello tiene ~0;
# un cuerpo de formulario o un párrafo decenas (medido jun 2026: logos 0-3,
# cuerpos 62-224). Por encima de este tope la región es TEXTO mal etiquetado y
# se deja como texto seleccionable — NUNCA se rasteriza (protege el propósito
# del transcrito). El árbitro decisivo que hace seguro el umbral bajo: el umbral
# por sí solo no separa el cuerpo del formulario (conf más alta) de una firma.
_MAX_PALABRAS_FIGURA = 12


# Detector de región de tabla por defecto de cada perfil (V3: TEDS 38.1 -> 63.8 en OmniDocBench, prueba).
_LAYOUT_TABLAS_POR_PERFIL = {"maximo": "v3", "equilibrado": "v3", "minimo": "s"}


_ESTRUCTURA_POR_PERFIL = {"maximo": "auto", "equilibrado": "auto", "minimo": "slanet"}


def modo_estructura(perfil=None) -> str:
    """``LEGERE_TABLAS_ESTRUCTURA`` manda; si no, el del perfil: ``auto`` en ``equilibrado`` y ``maximo``, ``slanet``
    en ``minimo`` y sin perfil. ``tableformer`` = TableFormer sobre ONNX (opt-in, ``tablas.tableformer``; también
    ``Legere(tablas_estructura="tableformer")``); ``tf_auto`` (opt-in) = TableFormer solo donde gana, ver
    ``tablas.seleccion``; ``slanet`` = SLANet-plus; ``xl`` = estructura de SLANeXt con la rejilla ajustada al
    texto (``LEGERE_TABLAS_XL_CELDAS``); ``auto`` elige por tabla: ``xl`` si el fondo del recorte no es blanco puro
    (``tablas.fondo``: escaneo o foto), ``slanet`` si es nacido digital. Sin el ONNX de SLANeXt cae a ``slanet``.
    Medidas en ``benchmark/tablas/RESULTADOS-escaneo-oct20.md``."""
    explicito = (os.environ.get("LEGERE_TABLAS_ESTRUCTURA", "").strip().lower()
                 or str(getattr(perfil, "tablas_estructura", "") or "").strip().lower())
    return explicito or _ESTRUCTURA_POR_PERFIL.get(str(getattr(perfil, "nombre", "")).split("->")[-1], "slanet")


@dataclass
class Celda(_CeldaEn):
    """Celda final: posición lógica + caja en píxeles de la página + texto + confianzas."""

    fila: int
    columna: int
    rowspan: int
    colspan: int
    caja: tuple[float, float, float, float]   # px de la imagen corregida de la página
    texto: str
    confianza: float                          # min(conf_estructura, conf_ocr)
    conf_estructura: float
    conf_ocr: float | None                    # None = celda sin palabras
    es_encabezado: bool = False


@dataclass(frozen=True)
class Figura(_FiguraEn):
    """Región de contenido gráfico de una página (px de la imagen corregida).

    No lleva píxeles: solo la caja y la clase del layout (``image``, ``chart``,
    ``seal``, ``header_image`` o ``footer_image``). El recorte y la incrustación
    los hace el renderizador del PDF transcrito a partir de esta caja.
    """

    clase: str
    confianza: float
    caja: tuple[float, float, float, float]    # x0, y0, x1, y1 (px corregidos)


@dataclass
class Tabla(_TablaEn):
    """Tabla extraída: región, rejilla con textos, encabezados, registros y veredicto."""

    region: tuple[float, float, float, float]  # px de la imagen corregida
    confianza_region: float                    # score de PP-DocLayout-S
    n_filas: int
    n_columnas: int
    celdas: list[Celda]
    encabezados: list[str]
    registros: list[dict]
    dudosa: bool = False
    motivo_dudosa: str = ""
    verificacion: dict = field(default_factory=dict)

    # ------------------------------ serializaciones ------------------------------

    def html(self) -> str:
        """HTML mínimo (``<table>``) con thead/tbody y spans reales."""
        filas_enc = {c.fila for c in self.celdas if c.es_encabezado}
        partes: list[str] = ["<table>"]
        for seccion, filas in (("thead", sorted(filas_enc)),
                               ("tbody", [f for f in range(self.n_filas)
                                          if f not in filas_enc])):
            if not filas:
                continue
            partes.append(f"<{seccion}>")
            etiqueta = "th" if seccion == "thead" else "td"
            for fila in filas:
                partes.append("<tr>")
                for celda in sorted((c for c in self.celdas if c.fila == fila),
                                    key=lambda c: c.columna):
                    atributos = ""
                    if celda.colspan > 1:
                        atributos += f' colspan="{celda.colspan}"'
                    if celda.rowspan > 1:
                        atributos += f' rowspan="{celda.rowspan}"'
                    partes.append(f"<{etiqueta}{atributos}>"
                                  f"{_html.escape(celda.texto)}</{etiqueta}>")
                partes.append("</tr>")
            partes.append(f"</{seccion}>")
        partes.append("</table>")
        return quitar_bidi("".join(partes))       # sin controles bidi (Trojan Source)

    def markdown(self) -> str:
        """Tabla markdown: encabezados + filas de datos (los spans se aplanan)."""
        if not self.encabezados:
            return ""
        def escapar(texto: str) -> str:
            # ``|``/``\n`` romperían la tabla; ``<``/``>``/``[`` neutralizan el
            # HTML y los enlaces hostiles del texto (mismo criterio que la salida
            # Markdown del documento) — el valor en ``registros``/``csv`` no cambia.
            # La barra del documento delante de algo que se escapa se duplica antes (si no, «\[x](url)»
            # deja un enlace vivo y «\|» parte la celda).
            # ``\r`` es fin de renglón en CommonMark (partiría la fila y abriría un título o una lista); los
            # controles C0 y los sustitutos sueltos no se ven y no son texto.
            texto = re.sub(r"\r\n|[\r\n]", " ", re.sub("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]", "", texto))
            texto = re.sub(r"\\(?=[\\\[<>|])", r"\\\\", texto)
            texto = texto.replace("|", "\\|")
            return (texto.replace("<", "&lt;").replace(">", "&gt;")
                    .replace("[", "\\["))
        lineas = ["| " + " | ".join(escapar(e) for e in self.encabezados) + " |",
                  "| " + " | ".join("---" for _ in self.encabezados) + " |"]
        for registro in self.registros:
            valores = [escapar(registro.get(e, "")) for e in self.encabezados]
            lineas.append("| " + " | ".join(valores) + " |")
        return quitar_bidi("\n".join(lineas))    # sin controles bidi (Trojan Source)

    def csv(self, sanear_formulas: bool = True,
            prefijo: str = _PREFIJO_FORMULA_DEFECTO) -> str:
        """CSV (RFC 4180, separador coma): fila de encabezados + filas de datos.

        ``sanear_formulas`` (por defecto True) neutraliza la inyección de
        fórmulas: una celda cuyo texto empieza con ``= + - @`` (o TAB/CR/LF) se
        prefija con ``prefijo`` (un apóstrofo, técnica OWASP) para que Excel/
        Sheets la traten como texto, no como fórmula ejecutable. Esto SOLO
        afecta al CSV exportado — el valor en ``registros`` (JSON), ``markdown``
        y ``html`` queda intacto. Desactívalo (``sanear_formulas=False``) solo
        si el consumidor del CSV no es una hoja de cálculo.
        """
        salida = io.StringIO()
        escritor = csv.writer(salida, lineterminator="\n")
        if self.encabezados:
            escritor.writerow(
                [_blindar_celda_csv(e, sanear_formulas, prefijo)
                 for e in self.encabezados])
            for registro in self.registros:
                escritor.writerow(
                    [_blindar_celda_csv(registro.get(e, ""), sanear_formulas,
                                        prefijo)
                     for e in self.encabezados])
        # sin controles bidi (Trojan Source), también con ``sanear_formulas=False``
        return quitar_bidi(salida.getvalue())


def modo_layout_tablas(perfil, layout: str | None = None) -> str:
    """Detector de región de tablas: ``LEGERE_TABLAS_LAYOUT`` manda; luego ``layout`` (lo pide quien llama);
    si no, el del perfil (``s`` sin perfil)."""
    explicito = os.environ.get("LEGERE_TABLAS_LAYOUT", "").strip().lower()
    return explicito or layout or _LAYOUT_TABLAS_POR_PERFIL.get(str(getattr(perfil, "nombre", "")).split("->")[-1], "s")


# Regiones que el layout etiqueta como gráfico o figura (con esta confianza mínima): ahí una rejilla de líneas es el
# marco del gráfico, no una tabla (``salidas.tablas_doc``).
_CLASES_GRAFICO = ("chart", "image")
_CONF_GRAFICO = 0.5


class _TablasDePagina(list):
    """Lista de ``Tabla`` de una página que además lleva ``graficos``: las cajas de gráfico/figura del layout."""

    graficos: list


class ExtractorTablas:
    """Sesiones de layout y estructura compartidas; los modelos cargan perezosos.

    ``modelos_dir``: carpeta de los ONNX (claves ``layout_s`` y ``tabla_slanet``
    del registro de ``motores.descarga``). ``perfil`` opcional aporta
    ``intra_op``/``arena``/``spinning`` a las sesiones (defaults sanos sin él).
    """

    def __init__(self, modelos_dir: str | Path = "modelos", perfil=None, layout: str | None = None):
        # Import perezoso del registro: este módulo no debe arrastrar a api.
        from legereocr.motores.descarga import ruta_modelo

        self._modelos_dir = Path(modelos_dir)
        rutas = {clave: ruta_modelo(clave, self._modelos_dir)
                 for clave in ("layout_s", "tabla_slanet")}
        faltantes = [str(r) for r in rutas.values() if not r.is_file()]
        if faltantes:
            from legereocr.api import ModelosFaltantesError
            from legereocr.motores.descarga import ErrorDescarga, asegurar_modelos
            try:       # solo al pedir tablas: la primera vez se bajan a la carpeta de modelos
                asegurar_modelos(("layout_s", "tabla_slanet"), self._modelos_dir, para="las tablas")
            except ErrorDescarga as exc:
                raise ModelosFaltantesError(str(exc)) from exc
            faltantes = [str(r) for r in rutas.values() if not r.is_file()]
        if faltantes:
            from legereocr.api import ModelosFaltantesError
            raise ModelosFaltantesError(
                "Faltan los modelos de tablas: " + ", ".join(faltantes)
                + " — ejecutar python -m "
                  "legereocr.motores.descarga layout_s tabla_slanet (o quite LEGERE_DESCARGA=0)")
        self._detector = DetectorLayout(rutas["layout_s"], perfil)           # figuras y regiones visuales
        self._detector_tablas = self._armar_detector(ruta_modelo, perfil, layout)
        self._estructura = EstructuraSLANet(rutas["tabla_slanet"], perfil)
        self._perfil_ort = perfil
        self._xl: dict[str, EstructuraSLANet] = {}
        self._xl_fallidos: set[str] = set()
        self._clasificador = None
        self._celdas: dict[str, DetectorCeldas] = {}
        self._candado_xl = threading.Lock()
        self._tf = None
        self._tf_aviso = False
        self._candado_tf = threading.Lock()

    def _armar_detector(self, ruta_modelo, perfil, layout: str | None = None):
        """Detector de la REGIÓN de tabla (las figuras siguen con S) según ``LEGERE_TABLAS_LAYOUT``.

        ``s`` (PP-DocLayout-S), ``l`` (PP-DocLayout_plus-L), ``v3`` (PP-DocLayoutV3), ``s+l`` o ``s+v3`` (unión).
        Sin la variable manda el perfil: ``equilibrado`` y ``maximo`` usan ``v3``, ``minimo`` (y sin perfil) ``s``
        (``benchmark/tablas/RESULTADOS-EXTERNOS.md``, «Tablas dentro de la página»). Si falta el ONNX se usa S.
        """
        explicito = os.environ.get("LEGERE_TABLAS_LAYOUT", "").strip().lower()
        modo = modo_layout_tablas(perfil, layout)
        s = self._detector
        if modo == "s":
            return s
        if modo not in ("l", "s+l", "v3", "s+v3"):
            _log.warning("LEGERE_TABLAS_LAYOUT=%r desconocido (s | l | v3 | s+l | s+v3): se usa s", modo)
            return s
        clave = "layout_v3" if "v3" in modo else "layout_l"
        ruta = ruta_modelo(clave, self._modelos_dir)
        if not ruta.is_file():
            (_log.warning if explicito else _log.info)(
                "falta %s (python -m legereocr.motores.descarga %s): las regiones de tabla salen de S", ruta.name, clave)
            return s
        if clave == "layout_v3":
            from legereocr.motores import layout_v3
            from legereocr.post.orden_red import CLASES_V3
            # sesión y caché por página compartidos con el orden de lectura y el Markdown
            red = DetectorLayoutDETR(ruta, perfil, CLASES_V3,
                                     fuente=layout_v3.obtener(self._modelos_dir, perfil))
        else:
            red = DetectorLayoutDETR(ruta, perfil)
        return red if modo in ("l", "v3") else DetectorLayoutUnion([s, red])

    # ------------------------------ API principal ------------------------------

    def extraer(self, lineas: list[Linea], imagen_bgr: np.ndarray,
                umbral_region: float = UMBRAL_REGION_DEFECTO) -> list[Tabla]:
        """Tablas de UNA página: regiones → rejilla → cruce → registros → veredicto.

        Las regiones table con score >= ``umbral_region`` entran directo; las
        candidatas débiles (>= ``UMBRAL_PROVISIONAL``) solo si su rejilla
        extraída pasa el triple filtro del rescate condicional (ver constantes
        del módulo) — así una tabla rala no se pierde por la competencia de
        clases del layout, sin abrir la puerta a bloques de texto.
        """
        if imagen_bgr is None or getattr(imagen_bgr, "size", 0) == 0:
            return []
        umbral_bajo = min(umbral_region, UMBRAL_PROVISIONAL)
        regiones = self._detector_tablas.regiones(imagen_bgr, umbral_bajo)
        candidatas = [r for r in regiones if r.clase == "table"]
        graficos = [r.caja for r in regiones if r.clase in _CLASES_GRAFICO and r.confianza >= _CONF_GRAFICO]
        # Las firmes primero: una provisional duplicada se compara contra ellas.
        candidatas.sort(key=lambda r: r.confianza, reverse=True)
        tablas: list[Tabla] = []
        rechazadas: list[Tabla] = []
        for region in candidatas:
            if any(_iou(region.caja, t.region) > _IOU_DUPLICADO for t in tablas):
                continue
            if (region.confianza < umbral_region
                    and any(_fraccion_cubierta(region.caja, t.region) >= _FRAC_PROVISIONAL_ANIDADA for t in tablas)):
                continue        # una candidata débil DENTRO de una tabla ya aceptada es un trozo de ella, no otra tabla
            tabla = self._extraer_region(region, lineas, imagen_bgr)
            if region.confianza >= umbral_region or self._provisional_valida(tabla):
                tablas.append(tabla)
            else:
                rechazadas.append(tabla)
        if hermanas_activo():
            for tabla in rechazadas:
                if self._es_hermana(tabla, tablas):
                    tablas.append(tabla)
        tablas = self._aplicar_consenso(tablas, lineas, imagen_bgr)
        tablas.sort(key=lambda t: (t.region[1], t.region[0]))
        from .aritmetica import anotar_tabla
        for tabla in tablas:
            anotar_tabla(tabla)      # totales probados con números (nunca lanza)
        resultado = _TablasDePagina(tablas)
        resultado.graficos = graficos
        return resultado

    def extraer_en_region(self, lineas: list[Linea], imagen_bgr: np.ndarray,
                          caja: tuple[float, float, float, float]) -> Tabla | None:
        """UNA tabla en una región YA CONOCIDA (sin pasar por el layout).

        Para quien ya sabe dónde está la tabla (recorte de tabla, región de un
        detector propio): SLANet + cruce + consenso con las líneas reales + la
        aritmética, igual que ``extraer``. ``None`` si la región no produce
        rejilla. La confianza de región es 1.0 (la fija quien da la caja).
        """
        if imagen_bgr is None or getattr(imagen_bgr, "size", 0) == 0:
            return None
        region = RegionLayout(clase=CLASES_LAYOUT[CLASE_TABLA], clase_id=CLASE_TABLA,
                              confianza=1.0, caja=tuple(float(v) for v in caja))
        tabla = self._extraer_region(region, lineas, imagen_bgr)
        tablas = self._aplicar_consenso([tabla], lineas, imagen_bgr)
        if not tablas:
            return None
        from .aritmetica import anotar_tabla
        tablas.sort(key=lambda t: _iou(t.region, region.caja), reverse=True)
        anotar_tabla(tablas[0])
        return tablas[0]

    @staticmethod
    def _aplicar_consenso(tablas: list[Tabla], lineas: list[Linea],
                          imagen_bgr: np.ndarray) -> list[Tabla]:
        """Consenso con el motor de líneas reales (``tablas.consenso``).

        Segundo motor INDEPENDIENTE sobre la misma imagen: rescata tablas que
        el layout no vio, ancla a las líneas reales las que ambos ven igual y
        marca ``dudosa`` honesta cuando discrepan. ``LEGERE_TABLAS_CONSENSO=0``
        lo apaga (camino SLANet clásico). Cualquier fallo del motor de líneas
        degrada al resultado SLANet — jamás tumba la extracción.
        """
        from .consenso import combinar, consenso_activo

        if not consenso_activo(imagen_bgr):
            return tablas
        try:
            from legereocr.salidas.estructura_tabla import construir_tablas_afinadas

            palabras = [p for linea in lineas or []
                        for p in linea.palabras if p.texto.strip()]
            visuales, _ = construir_tablas_afinadas(imagen_bgr, palabras, lineas,
                                                    [tuple(t.region) for t in tablas])
            return combinar(tablas, visuales, lineas)
        except Exception as exc:
            _log.warning("consenso de tablas fallido (se conserva SLANet): %s",
                         exc)
            return tablas

    def figuras(self, lineas: list[Linea], imagen_bgr: np.ndarray,
                umbral: float = UMBRAL_FIGURA_DEFECTO) -> list[Figura]:
        """Figuras (contenido gráfico) de UNA página, en orden de lectura (y, x).

        Una sola pasada del modelo ``layout_s`` (la sesión cacheada que comparten
        las tablas) pide TODAS las regiones a un piso bajo y ``_postprocesar_figuras``
        decide: filtra ``CLASES_FIGURA`` con confianza >= ``umbral``, descarta la
        que cubre casi toda la página, deduplica por IoU, arbitra con el texto del
        layout y —decisivo— descarta la que contiene mucho TEXTO OCR (``lineas``):
        un cuerpo de formulario etiquetado ``image`` NO se rasteriza.
        """
        if imagen_bgr is None or getattr(imagen_bgr, "size", 0) == 0:
            return []
        alto, ancho = imagen_bgr.shape[:2]
        piso = min(umbral, _UMBRAL_FIGURA_PISO)
        crudas = self._detector.regiones(imagen_bgr, piso)
        palabras = _cajas_palabras(lineas)
        return _postprocesar_figuras(crudas, palabras, alto, ancho, umbral)

    def regiones_visuales(self, lineas: list[Linea], imagen_bgr: np.ndarray,
                          regiones_tabla_limpias: list[tuple],
                          umbral_figura: float = UMBRAL_FIGURA_DEFECTO,
                          umbral_tabla: float = UMBRAL_TABLA_VISUAL) -> list[Figura]:
        """Regiones a RASTERIZAR en el transcrito: figuras gráficas + tablas/firmas.

        Una sola pasada del detector. Combina las figuras gráficas (con sus
        guardas) y las regiones tabulares fusionadas (sin la guarda de palabras:
        una tabla SÍ lleva texto) excluyendo las tablas limpias que ya se
        reconstruyen con bordes (``regiones_tabla_limpias``). Devuelve ``Figura``
        (clase gráfica o ``"table"``) en orden de lectura, sin recortes encimados.
        """
        if imagen_bgr is None or getattr(imagen_bgr, "size", 0) == 0:
            return []
        alto, ancho = imagen_bgr.shape[:2]
        piso = min(umbral_figura, umbral_tabla, _UMBRAL_FIGURA_PISO)
        crudas = self._detector.regiones(imagen_bgr, piso)
        palabras = _cajas_palabras(lineas)
        graficas = _postprocesar_figuras(crudas, palabras, alto, ancho,
                                         umbral_figura)
        tablas = _regiones_tabla_visuales(crudas, alto, ancho, umbral_tabla,
                                          regiones_tabla_limpias)
        return _combinar_visuales(graficas, tablas)

    @staticmethod
    def _es_hermana(tabla: Tabla, aceptadas: list[Tabla]) -> bool:
        """Candidata débil que repite la huella de una tabla ya aceptada: mismo ancho y misma franja horizontal
        (columnas de un periódico, tablas apiladas), sin solaparla, con texto de verdad."""
        if sum(1 for c in tabla.celdas if c.texto.strip()) < _MIN_CELDAS_TEXTO_PROVISIONAL:
            return False
        x0, y0, x1, y1 = tabla.region
        for t in aceptadas:
            a0, b0, a1, b1 = t.region
            ancho, ancho_t = x1 - x0, a1 - a0
            solape = min(x1, a1) - max(x0, a0)
            if ancho > 0 and ancho_t > 0 and solape >= 0.9 * min(ancho, ancho_t)                     and 0.85 <= ancho / ancho_t <= 1.18 and _iou(tabla.region, t.region) < 0.05:
                return True
        return False

    @staticmethod
    def _provisional_valida(tabla: Tabla) -> bool:
        """Evidencia interna que rescata una candidata débil del layout."""
        celdas_con_texto = sum(1 for c in tabla.celdas if c.texto.strip())
        return (not tabla.dudosa
                and tabla.n_columnas >= _MIN_COLUMNAS_PROVISIONAL
                and celdas_con_texto >= _MIN_CELDAS_TEXTO_PROVISIONAL)

    # ------------------------- estructura XL (SLANeXt) -------------------------

    def _estructura_xl(self, recorte: np.ndarray) -> tuple[EstructuraSLANet, str] | None:
        """SLANeXt wired/wireless según ``LEGERE_TABLAS_XL`` (``wired`` | ``wireless`` | ``cls``).

        ``None`` si falta el ONNX (la segunda opinión es opcional: sin él todo sigue como SLANet-plus).
        """
        from legereocr.motores.descarga import ruta_modelo

        variante = os.environ.get("LEGERE_TABLAS_XL", "wired").strip().lower()
        if variante == "cls":
            ruta_cls = ruta_modelo("tabla_clasificador", self._modelos_dir)
            if not ruta_cls.is_file():
                variante = "wired"
            else:
                with self._candado_xl:
                    if self._clasificador is None:
                        self._clasificador = ClasificadorTabla(ruta_cls, self._perfil_ort)
                variante = "wired" if self._clasificador.con_reglas(recorte) else "wireless"
        clave = "tabla_slanext_" + ("wireless" if variante == "wireless" else "wired")
        with self._candado_xl:
            if clave in self._xl_fallidos:
                return None
            est = self._xl.get(clave)
            if est is None:
                ruta = ruta_modelo(clave, self._modelos_dir)
                if not ruta.is_file():
                    self._xl_fallidos.add(clave)
                    # La descarga por defecto no baja este modelo opcional: no es un fallo. Una vez por proceso.
                    with _XL_AVISADOS_LOCK:
                        nuevo = clave not in _XL_AVISADOS
                        _XL_AVISADOS.add(clave)
                    if nuevo:
                        _log.info("estructura XL: falta el modelo opcional %s; las tablas siguen con SLANet-plus "
                                  "(para activarlo: python -m legereocr.motores.descarga %s)", clave, clave)
                    return None
                try:
                    est = EstructuraSLANet(ruta, self._perfil_ort, vocabulario=list(VOCAB_SLANET),
                                           lado=LADO_SLANEXT, bbox_por_eje=True)
                except Exception as exc:
                    # Un modelo alterado (sha256) o ilegible no debe dejar la página sin tablas.
                    self._xl_fallidos.add(clave)
                    _log.warning("estructura XL: no se pudo cargar %s (%s); las tablas siguen con SLANet-plus",
                                 clave, exc)
                    return None
                self._xl[clave] = est
        return est, clave

    def _con_cajas_de_celdas(self, rejilla, recorte, clave_estructura: str, cajas_texto: list[tuple] | None = None):
        """Rejilla de SLANeXt con una caja por celda, según ``LEGERE_TABLAS_XL_CELDAS``.

        * ``geometria`` (defecto): la rejilla lógica de SLANeXt se ajusta a los huecos del texto OCR
          (``conciliacion.rejilla_por_geometria``); no usa el RT-DETR. ``None`` si el texto no muestra los canales.
        * ``paddle``: RT-DETR + conciliación de Paddle (KMeans); en las medidas queda por debajo de ``geometria``.
        * ``estricto``: solo el RT-DETR y solo si cuadra con los ``td`` (el comportamiento anterior).
        """
        from legereocr.motores.descarga import ruta_modelo

        modo = os.environ.get("LEGERE_TABLAS_XL_CELDAS", "geometria").strip().lower()
        if modo == "geometria" and cajas_texto:
            alto, ancho = recorte.shape[:2]
            return rejilla_por_geometria(rejilla, cajas_texto, ancho, alto)
        clave = "tabla_celdas_" + ("wireless" if clave_estructura.endswith("wireless") else "wired")
        with self._candado_xl:
            det = self._celdas.get(clave)
            if det is None:
                ruta = ruta_modelo(clave, self._modelos_dir)
                if ruta.is_file():
                    det = self._celdas[clave] = DetectorCeldas(ruta, self._perfil_ort)
        detectadas = det.celdas_con_puntaje(recorte) if det is not None else []
        if modo == "paddle" and cajas_texto:
            return reasignar_con_conciliacion(rejilla, [c[:4] for c in detectadas], [c[4] for c in detectadas],
                                              cajas_texto)
        return reasignar_cajas(rejilla, [c[:4] for c in detectadas])

    def _extraer_region(self, region: RegionLayout, lineas: list[Linea],
                        imagen_bgr: np.ndarray) -> Tabla:
        alto_img, ancho_img = imagen_bgr.shape[:2]
        x0, y0, x1, y1 = region.caja
        margen = max(_MARGEN_RECORTE_MIN_PX,
                     int(max(x1 - x0, y1 - y0) * _MARGEN_RECORTE))
        rx0 = int(max(0, x0 - margen))
        ry0 = int(max(0, y0 - margen))
        rx1 = int(min(ancho_img, x1 + margen))
        ry1 = int(min(alto_img, y1 + margen))
        recorte = imagen_bgr[ry0:ry1, rx0:rx1]
        caja = (rx0, ry0, rx1, ry1)
        palabras = palabras_en_region(lineas, caja)

        modo = modo_estructura(self._perfil_ort)
        if modo == "tableformer":
            tf = self._estructura_tableformer()
            rejilla = self._rejilla_slanet(recorte, palabras, (rx0, ry0), tf)
            tabla = self._tabla_de(region, rejilla, caja, palabras)
            tabla.verificacion["estructura"] = "tableformer"
            return tabla
        if modo == "tf_auto":
            return self._extraer_tf_auto(region, lineas, recorte, caja, palabras)
        return self._tabla_defecto(modo, region, recorte, caja, palabras)

    def _tabla_defecto(self, modo: str, region: RegionLayout, recorte: np.ndarray, caja: tuple, palabras: list) -> Tabla:
        """Tabla con la estructura del defecto: ``auto`` (SLANeXt en escaneo y foto, SLANet-plus en digital), ``xl`` o ``slanet``."""
        rx0, ry0 = caja[0], caja[1]
        if modo == "auto":
            modo = "xl" if parece_escaneo(recorte) else "slanet"
        xl = self._estructura_xl(recorte) if modo == "xl" else None
        if modo == "xl" and xl is not None:
            rej_xl = xl[0].rejilla(recorte)
            texto_rec = [(p.caja[0] - rx0, p.caja[1] - ry0, p.caja[2] - rx0, p.caja[3] - ry0)
                         for p in palabras]
            reasignada = self._con_cajas_de_celdas(rej_xl, recorte, xl[1], texto_rec)
            if reasignada is not None:
                tabla = self._tabla_de(region, reasignada, caja, palabras)
                tabla.verificacion["estructura"] = xl[1] + "+celdas " + os.environ.get("LEGERE_TABLAS_XL_CELDAS", "geometria")
                return tabla
            tabla = self._tabla_de(region, self._estructura.rejilla(recorte), caja, palabras)
            tabla.verificacion["estructura"] = "slanet_plus (SLANeXt no pudo ubicar sus celdas)"
            return tabla
        rejilla = self._rejilla_slanet(recorte, palabras, (rx0, ry0))
        tabla = self._tabla_de(region, rejilla, caja, palabras)
        return tabla

    def _tabla_tableformer(self, region: RegionLayout, recorte: np.ndarray, caja: tuple, palabras: list) -> Tabla | None:
        """Tabla con TableFormer, o ``None`` (con aviso, una vez) si faltan sus modelos o falla: ``tf_auto`` nunca tumba la página."""
        try:
            tf = self._estructura_tableformer()
            rejilla = self._rejilla_slanet(recorte, palabras, (caja[0], caja[1]), tf)
            tabla = self._tabla_de(region, rejilla, caja, palabras)
        except Exception as exc:
            if not self._tf_aviso:
                self._tf_aviso = True
                _log.warning("tf_auto: TableFormer no disponible (%s); las tablas siguen con la estructura del defecto", exc)
            return None
        tabla.verificacion["estructura"] = "tableformer"
        return tabla

    def _extraer_tf_auto(self, region: RegionLayout, lineas: list[Linea], recorte: np.ndarray, caja: tuple,
                         palabras: list) -> Tabla:
        """``LEGERE_TABLAS_ESTRUCTURA=tf_auto``: TableFormer solo donde gana y solo si compensa su costo (``tablas.seleccion``).

        * Tabla DIGITAL (fondo blanco puro): primero el defecto (SLANet-plus, barato). TableFormer se corre solo si la tabla
          trae a lo sumo ``LEGERE_TABLAS_TF_REGLAS`` reglas horizontales (estilo FinTabNet) o si el defecto ajusta mal a
          las palabras del OCR (puntaje < ``UMBRAL_DEFECTO``). Entre las dos rejillas gana la que mejor ajusta
          (TableFormer si ajusta al menos tan bien, ``LEGERE_TABLAS_TF_MARGEN``).
        * Escaneo o foto: ``LEGERE_TABLAS_TF_ESCANEO`` = ``perezoso`` (TableFormer primero, que ahí cuesta menos que
          SLANeXt; si ajusta bien se queda, si no se corre el defecto y gana el mejor ajuste), ``defecto`` (SLANeXt),
          ``tf`` (siempre TableFormer) o ``ajuste`` (siempre los dos).
        """
        from . import ajuste as _ajuste_mod
        from . import seleccion

        cajas_pal = [tuple(p.caja) for p in palabras]
        cajas_lin = _ajuste_mod._cajas_en(lineas, caja)

        def rasgos(t):
            return seleccion.rasgos_ajuste(t.celdas, cajas_pal, cajas_lin, t.n_filas)

        def defecto():
            return self._tabla_defecto("auto", region, recorte, caja, palabras)

        def marcar(tabla, elegida, r_def=None, r_tf=None, motivo=""):
            info = {"elegida": elegida}
            if r_def is not None:
                info["ajuste_defecto"] = round(seleccion.puntaje(r_def), 3)
            if r_tf is not None:
                info["ajuste_tableformer"] = round(seleccion.puntaje(r_tf), 3)
            if motivo:
                info["motivo"] = motivo
            tabla.verificacion["tf_auto"] = info
            return tabla

        def comparar(tabla_def, r_def, tabla_tf, r_tf, margen):
            gana = seleccion.elegir(r_def, r_tf, margen_min=margen)
            return marcar(tabla_tf if gana else tabla_def, "tableformer" if gana else "defecto", r_def, r_tf)

        if parece_escaneo(recorte):
            modo_esc = seleccion.modo_escaneo()
            if modo_esc == "defecto":
                return defecto()
            if modo_esc == "tf":
                tabla_tf = self._tabla_tableformer(region, recorte, caja, palabras)
                return marcar(tabla_tf, "tableformer") if tabla_tf is not None else defecto()
            tabla_tf = self._tabla_tableformer(region, recorte, caja, palabras)
            if tabla_tf is None:
                return defecto()
            r_tf = rasgos(tabla_tf)
            if (modo_esc == "perezoso" and seleccion.puntaje(r_tf) >= seleccion.UMBRAL_ESCANEO
                    and r_tf["huecos"] <= seleccion.TOL_HUECOS):
                return marcar(tabla_tf, "tableformer", None, r_tf, "ajusta bien")
            tabla_def = defecto()
            margen = seleccion.margen_escaneo() if modo_esc == "ajuste" else seleccion.margen()
            return comparar(tabla_def, rasgos(tabla_def), tabla_tf, r_tf, margen)

        tabla_def = defecto()
        r_def = rasgos(tabla_def)
        if tabla_def.n_filas > seleccion.MAX_FILAS:
            return marcar(tabla_def, "defecto", r_def, None, "tabla enorme: TableFormer no compensa")
        if (seleccion.reglas_horizontales(recorte)["total"] > seleccion.max_reglas()
                and seleccion.puntaje(r_def) >= seleccion.UMBRAL_DEFECTO):
            return marcar(tabla_def, "defecto", r_def, None, "rejilla dibujada y el defecto ajusta bien")
        tabla_tf = self._tabla_tableformer(region, recorte, caja, palabras)
        if tabla_tf is None:
            return tabla_def
        return comparar(tabla_def, r_def, tabla_tf, rasgos(tabla_tf), seleccion.margen())

    def _estructura_tableformer(self):
        """TableFormer ONNX (perezoso). Pedido explícito: si faltan sus modelos, error claro (no cae en silencio)."""
        if self._tf is None:
            with self._candado_tf:
                if self._tf is None:
                    from .tableformer import EstructuraTableFormer, faltantes

                    carpeta = os.environ.get("LEGERE_TF_MODELOS", "").strip() or self._modelos_dir
                    falta = faltantes(carpeta)
                    if falta:
                        from legereocr.api import ModelosFaltantesError
                        raise ModelosFaltantesError(
                            "Faltan los modelos de TableFormer: " + ", ".join(falta)
                            + " — python -m legereocr.motores.descarga tableformer (pesos oficiales) y "
                              "scripts/exportar_tableformer_onnx.py (o el paquete de modelos del release)")
                    self._tf = EstructuraTableFormer(carpeta, self._perfil_ort)
        return self._tf

    def _rejilla_slanet(self, recorte: np.ndarray, palabras: list, origen: tuple[int, int], estructura=None):
        """SLANet-plus (o ``estructura`` si se da: TableFormer) sobre el recorte; las tablas con muchos renglones se
        leen por bandas (``tablas.bandas``)."""
        from . import bandas
        estructura = estructura or self._estructura

        rx0, ry0 = origen
        texto_rec = [(p.caja[0] - rx0, p.caja[1] - ry0, p.caja[2] - rx0, p.caja[3] - ry0) for p in palabras]
        entera = estructura.rejilla(recorte)
        ys = bandas.cortes(texto_rec, recorte.shape[0], entera.n_filas)
        if not ys:
            return entera
        limites = [0, *ys, recorte.shape[0]]
        rejillas = [estructura.rejilla(recorte[a:b]) for a, b in zip(limites[:-1], limites[1:])]
        apilada = bandas.apilar(rejillas, limites[:-1])
        if not bandas.acepta(entera, apilada, len(bandas.renglones(texto_rec))):
            return entera
        apilada.dims_entera = (entera.n_filas, entera.n_columnas)
        return apilada

    def _tabla_de(self, region: RegionLayout, rejilla, caja: tuple, palabras: list) -> Tabla:
        """Rejilla del modelo de estructura → ``Tabla`` (con el respaldo por alineación de columnas)."""
        rx0, ry0, rx1, ry1 = caja
        # Cajas de celda al marco de la página (el recorte vive en (rx0, ry0)).
        cajas_pagina = [(c.caja[0] + rx0, c.caja[1] + ry0,
                         c.caja[2] + rx0, c.caja[3] + ry0)
                        for c in rejilla.celdas]
        tabla = self._armar_tabla(region, rejilla, cajas_pagina, palabras)
        if getattr(rejilla, "dims_entera", None):
            tabla.verificacion["bandas_entera"] = list(rejilla.dims_entera)
        if tabla.dudosa and "columnas:" in tabla.motivo_dudosa:
            # SLANet contó mal las columnas (tabla sin reglas verticales): si el
            # texto alinea inequívoco en las columnas que cuenta la geometría,
            # la rejilla de respaldo manda (ver tablas.alineacion).
            alterna = rejilla_por_alineacion(palabras, (rx0, ry0, rx1, ry1))
            cols_geo = tabla.verificacion["columnas_geometria"]
            # Si SLANet cuenta el DOBLE o más de columnas que el texto, el que cuenta de menos es el texto (celdas de
            # varios renglones con columnas pegadas): su rejilla corta esas celdas fila por fila, no se ofrece.
            if (alterna is not None and alterna.n_columnas == cols_geo
                    and tabla.n_columnas < _MULTIPLO_COLUMNAS_SLANET * cols_geo):
                propuesta = self._armar_tabla(
                    region, alterna, [c.caja for c in alterna.celdas], palabras)
                if not propuesta.dudosa:
                    propuesta.verificacion["rejilla"] = "alineacion"
                    propuesta.verificacion["columnas_slanet"] = tabla.n_columnas
                    return propuesta
        return tabla

    @staticmethod
    def _armar_tabla(region: RegionLayout, rejilla, cajas_pagina: list[tuple],
                     palabras: list) -> Tabla:
        """Cruza palabras y rejilla (cajas en la página) y arma la ``Tabla``."""
        por_celda, sueltas = asignar_a_celdas(palabras, cajas_pagina)
        n_filas_rej = rejilla.n_filas
        celdas_de_rejilla = rejilla.celdas
        if _filas.activo():
            # Filas fusionadas por el modelo: varias líneas del OCR alineadas entre columnas = varias filas.
            celdas_de_rejilla, cajas_pagina, por_celda, n_filas_rej = _filas.partir_filas(
                celdas_de_rejilla, cajas_pagina, por_celda, n_filas_rej)

        textos: list[str] = []
        confs_ocr: list[float | None] = []
        for grupo in por_celda:
            texto, conf_ocr = texto_de_celda(grupo)
            textos.append(texto)
            confs_ocr.append(conf_ocr)

        # SLANet a veces emite una fila (o columna) fantasma en el borde de la
        # rejilla — típicamente un <td colspan=ancho> vacío ANTES del
        # encabezado real (medido en el benchmark: corría todos los índices
        # lógicos y el cell-F1 caía a ~0). Las filas/columnas de los EXTREMOS
        # sin ningún texto se recortan; una vacía en medio es un dato.
        celdas_rej, cajas_pagina, textos, confs_ocr, n_filas, n_cols = \
            _recortar_bordes_vacios(celdas_de_rejilla, cajas_pagina, textos,
                                    confs_ocr, n_filas_rej,
                                    rejilla.n_columnas)

        confianzas = [confianza_de_celda(c.confianza, confs_ocr[i])
                      for i, c in enumerate(celdas_rej)]
        encabezados, filas_encabezado = nombres_de_columnas(
            celdas_rej, textos, n_cols)
        registros = construir_registros(celdas_rej, textos, confianzas,
                                        encabezados, filas_encabezado,
                                        n_filas)

        contraste = verificar(palabras, len(sueltas), n_filas, n_cols)

        celdas = [
            # es_encabezado refleja lo que registros USÓ: las filas previas a
            # filas_encabezado (sea por <thead> de SLANet o por la convención
            # de primera fila) — html()/registros quedan consistentes.
            Celda(fila=c.fila, columna=c.columna, rowspan=c.rowspan,
                  colspan=c.colspan, caja=cajas_pagina[i], texto=textos[i],
                  confianza=confianzas[i], conf_estructura=round(c.confianza, 4),
                  conf_ocr=None if confs_ocr[i] is None else round(confs_ocr[i], 4),
                  es_encabezado=c.fila < filas_encabezado)
            for i, c in enumerate(celdas_rej)
        ]
        return Tabla(region=region.caja, confianza_region=round(region.confianza, 4),
                     n_filas=n_filas, n_columnas=n_cols,
                     celdas=celdas, encabezados=encabezados, registros=registros,
                     dudosa=contraste.dudosa, motivo_dudosa=contraste.motivo,
                     verificacion=_con_titulo(
                         {"filas_geometria": contraste.filas_geometria,
                          "columnas_geometria": contraste.columnas_geometria,
                          "palabras_sin_celda": len(sueltas),
                          "confianza_estructura": round(rejilla.confianza, 4)},
                         titulo_de_tabla(celdas_rej, textos, n_cols, n_filas)))


def _con_titulo(verificacion: dict, titulo: str) -> dict:
    if titulo:
        verificacion["titulo"] = titulo
    return verificacion


def _fraccion_cubierta(a: tuple, b: tuple) -> float:
    """Fracción del área de ``a`` que solapa ``b`` (0..1)."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    return inter / area_a if area_a > 0 else 0.0


def _cajas_palabras(lineas) -> list[tuple]:
    """Cajas de las palabras OCR (o de la línea si no trae palabras)."""
    cajas: list[tuple] = []
    for linea in lineas or []:
        if linea.palabras:
            cajas.extend(p.caja for p in linea.palabras if p.texto.strip())
        elif linea.texto.strip():
            cajas.append(linea.caja)
    return cajas


def _palabras_dentro(caja: tuple, palabras: list[tuple]) -> int:
    """Cuántas cajas de ``palabras`` tienen su centro dentro de ``caja``."""
    x0, y0, x1, y1 = caja
    n = 0
    for px0, py0, px1, py1 in palabras:
        if x0 <= (px0 + px1) / 2 <= x1 and y0 <= (py0 + py1) / 2 <= y1:
            n += 1
    return n


def _postprocesar_figuras(regiones: list[RegionLayout], palabras: list[tuple],
                          alto: int, ancho: int,
                          umbral: float = UMBRAL_FIGURA_DEFECTO) -> list[Figura]:
    """Regiones crudas → figuras aceptadas. Pura y testeable sin ONNX.

    De TODAS las regiones del layout (a un piso bajo) toma las ``CLASES_FIGURA``
    con confianza >= ``umbral`` y, de mayor a menor confianza, descarta:

    1. la que cubre >= ``_MAX_FRACCION_PAGINA_FIGURA`` de la página (escaneo
       entero mal etiquetado: taparía la transcripción);
    2. la que contiene > ``_MAX_PALABRAS_FIGURA`` palabras OCR (``palabras`` son
       las cajas del texto reconocido): es una región de TEXTO mal etiquetada
       como imagen y debe quedar como texto seleccionable, no rasterizada —
       el árbitro DECISIVO (el umbral no separa un cuerpo de formulario de una
       figura: el cuerpo suele tener MÁS confianza);
    3. la que solapa fuerte (IoU) una figura ya aceptada (image/chart que el
       NMS por-clase repite sobre la misma caja);
    4. la que una región de TEXTO del layout MÁS confiable cubre en >=
       ``_FRAC_CUBIERTA_TEXTO`` (segunda red contra el texto mal etiquetado).

    Devuelve las figuras en orden de lectura (y, x).
    """
    area_pagina = float(alto * ancho) or 1.0
    textos = [r for r in regiones if r.clase in CLASES_TEXTO]
    candidatos = sorted((r for r in regiones if r.clase in CLASES_FIGURA
                         and r.confianza >= umbral),
                        key=lambda r: r.confianza, reverse=True)
    figuras: list[Figura] = []
    for region in candidatos:
        x0, y0, x1, y1 = region.caja
        if (x1 - x0) * (y1 - y0) >= _MAX_FRACCION_PAGINA_FIGURA * area_pagina:
            continue
        if _palabras_dentro(region.caja, palabras) > _MAX_PALABRAS_FIGURA:
            continue
        if any(_iou(region.caja, f.caja) > _IOU_DUPLICADO for f in figuras):
            continue
        if any(t.confianza > region.confianza
               and _fraccion_cubierta(region.caja, t.caja) >= _FRAC_CUBIERTA_TEXTO
               for t in textos):
            continue
        figuras.append(Figura(region.clase, round(region.confianza, 4),
                              region.caja))
    figuras.sort(key=lambda f: (f.caja[1], f.caja[0]))
    return figuras


def _fusionar_solapadas(cajas: list[tuple]) -> list[tuple]:
    """Une cajas que se solapan en su envolvente (iterativo hasta estable).

    Las regiones ``table`` del layout llegan anidadas/repetidas (el cuerpo y sus
    sub-rejillas); fusionarlas evita recortes encimados al rasterizar.
    """
    cajas = list(cajas)
    cambiado = True
    while cambiado:
        cambiado = False
        salida: list[tuple] = []
        for c in cajas:
            unido = False
            for i, s in enumerate(salida):
                ix = min(c[2], s[2]) - max(c[0], s[0])
                iy = min(c[3], s[3]) - max(c[1], s[1])
                if ix > 0 and iy > 0:               # se solapan: envolvente común
                    salida[i] = (min(c[0], s[0]), min(c[1], s[1]),
                                 max(c[2], s[2]), max(c[3], s[3]))
                    unido = True
                    cambiado = True
                    break
            if not unido:
                salida.append(c)
        cajas = salida
    return cajas


def _regiones_tabla_visuales(regiones: list[RegionLayout], alto: int, ancho: int,
                             umbral: float, excluir: list[tuple]) -> list[Figura]:
    """Regiones ``table`` a rasterizar (fusionadas, acotadas en tamaño).

    Descarta la región fusionada que cubre >= ``_MAX_FRAC_TABLA_VISUAL`` de la
    página (es "el cuerpo entero", mejor como texto) y la que solapa fuerte una
    tabla LIMPIA ya reconstruida con bordes (``excluir``: sus regiones, que van
    como texto+bordes, no como imagen). Sale como ``Figura(clase="table")``.
    """
    area_pagina = float(alto * ancho) or 1.0
    cajas = _fusionar_solapadas([r.caja for r in regiones
                                 if r.clase == "table" and r.confianza >= umbral])
    salida: list[Figura] = []
    for c in cajas:
        if (c[2] - c[0]) * (c[3] - c[1]) >= _MAX_FRAC_TABLA_VISUAL * area_pagina:
            continue
        if any(_fraccion_cubierta(c, e) >= 0.5 for e in excluir):
            continue
        salida.append(Figura("table", 0.0, c))
    return salida


def _combinar_visuales(graficas: list[Figura],
                       tablas: list[Figura]) -> list[Figura]:
    """Une figuras gráficas y regiones tabulares sin recortes encimados.

    De mayor a menor área, descarta la que queda >70 % contenida en una ya
    aceptada (una figura dentro de una región tabular, o al revés). Orden de
    lectura (y, x) al final.
    """
    todas = sorted(graficas + tablas,
                   key=lambda f: (f.caja[2] - f.caja[0]) * (f.caja[3] - f.caja[1]),
                   reverse=True)
    aceptadas: list[Figura] = []
    for fig in todas:
        if any(_fraccion_cubierta(fig.caja, a.caja) >= 0.7 for a in aceptadas):
            continue
        aceptadas.append(fig)
    aceptadas.sort(key=lambda f: (f.caja[1], f.caja[0]))
    return aceptadas


def figuras_fuera_de_tablas(figuras: list[Figura],
                            regiones_tabla: list[tuple]) -> list[Figura]:
    """Descarta las figuras cuyo centro cae dentro de una región de TABLA.

    El NMS de PP-DocLayout es POR CLASE: una misma caja puede salir a la vez
    como ``table`` y como ``image``/``chart``. La tabla ya se reconstruye con
    bordes y texto; reinsertarla además como imagen la taparía y borraría su
    texto (las líneas dentro de la figura se suprimen). Esta guarda deja que la
    tabla gane. ``regiones_tabla`` son las cajas ``(x0,y0,x1,y1)`` de las tablas.
    """
    if not regiones_tabla:
        return list(figuras)
    fuera: list[Figura] = []
    for figura in figuras:
        cx = (figura.caja[0] + figura.caja[2]) / 2.0
        cy = (figura.caja[1] + figura.caja[3]) / 2.0
        if any(rx0 <= cx <= rx1 and ry0 <= cy <= ry1
               for rx0, ry0, rx1, ry1 in regiones_tabla):
            continue
        fuera.append(figura)
    return fuera


def _recortar_bordes_vacios(celdas, cajas, textos, confs_ocr, n_filas, n_cols):
    """Recorta filas/columnas de los EXTREMOS de la rejilla sin ningún texto.

    Artefacto medido de SLANet: un ``<td colspan=ancho>`` vacío antes del
    encabezado real corre todos los índices lógicos. Solo se tocan los bordes
    (una fila vacía interior es un dato) y solo si la rejilla tiene ALGÚN
    texto (una tabla 100 % vacía se deja intacta: no hay señal para recortar).
    Devuelve ``(celdas_remapeadas, cajas, textos, confs_ocr, n_filas, n_cols)``
    con copias — la rejilla original no se muta.
    """
    from dataclasses import replace as _replace

    con_texto = [i for i, t in enumerate(textos) if t.strip()]
    if not con_texto:
        return list(celdas), list(cajas), list(textos), list(confs_ocr), \
            n_filas, n_cols
    fila_ini = min(celdas[i].fila for i in con_texto)
    fila_fin = max(celdas[i].fila + celdas[i].rowspan - 1 for i in con_texto)
    col_ini = min(celdas[i].columna for i in con_texto)
    col_fin = max(celdas[i].columna + celdas[i].colspan - 1 for i in con_texto)
    if (fila_ini, col_ini) == (0, 0) and fila_fin == n_filas - 1 \
            and col_fin == n_cols - 1:
        return list(celdas), list(cajas), list(textos), list(confs_ocr), \
            n_filas, n_cols

    nuevas_celdas, nuevas_cajas, nuevos_textos, nuevas_confs = [], [], [], []
    for i, celda in enumerate(celdas):
        if not (fila_ini <= celda.fila <= fila_fin
                and col_ini <= celda.columna <= col_fin):
            continue                       # celda enteramente en el borde podado
        rowspan = min(celda.rowspan, fila_fin - celda.fila + 1)
        colspan = min(celda.colspan, col_fin - celda.columna + 1)
        nuevas_celdas.append(_replace(celda, fila=celda.fila - fila_ini,
                                      columna=celda.columna - col_ini,
                                      rowspan=rowspan, colspan=colspan))
        nuevas_cajas.append(cajas[i])
        nuevos_textos.append(textos[i])
        nuevas_confs.append(confs_ocr[i])
    return (nuevas_celdas, nuevas_cajas, nuevos_textos, nuevas_confs,
            fila_fin - fila_ini + 1, col_fin - col_ini + 1)


def _blindar_celda_csv(valor, sanear: bool, prefijo: str) -> str:
    """Celda lista para el CSV; con ``sanear`` neutraliza fórmulas hostiles.

    Convierte el valor a texto (el CSV es texto) y, si empieza por un disparador
    de fórmula (``= + - @`` o TAB/CR/LF), antepone ``prefijo`` — el valor
    ORIGINAL no se altera, solo su representación en el CSV. Una celda vacía o
    benigna sale tal cual.
    """
    texto = "" if valor is None else str(valor)
    if not sanear or not texto:
        return texto
    if texto[0] in _DISPARADORES_FORMULA:
        texto = prefijo + texto
    # Excel con separador de lista «;» (es-CO y casi toda Europa) parte el campo en cada «;» y cada
    # salto, sin respetar las comillas de un campo que no empieza por ellas; y abre separado por TAB un CSV
    # en UTF-16 (el que deja «>» en PowerShell 5.1), donde el TAB no va entre comillas. Lo que sigue a uno de
    # esos cortes es el inicio de otra celda y también se blinda.
    return _RE_CORTE_FORMULA.sub(lambda _m: prefijo, texto)


def _iou(a: tuple[float, float, float, float],
         b: tuple[float, float, float, float]) -> float:
    """IoU de dos cajas (x0, y0, x1, y1)."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


# ------------------------- función de módulo (cacheada) -------------------------

_candado_extractor = threading.Lock()
_extractores: dict[tuple, ExtractorTablas] = {}


def _extractor(modelos_dir: str | Path, perfil, layout: str | None = None) -> ExtractorTablas:
    clave = (str(Path(modelos_dir).resolve()), id(perfil) if perfil else None, layout)
    extractor = _extractores.get(clave)
    if extractor is None:
        with _candado_extractor:
            extractor = _extractores.get(clave)
            if extractor is None:
                extractor = (ExtractorTablas(modelos_dir, perfil, layout=layout) if layout
                             else ExtractorTablas(modelos_dir, perfil))
                _extractores[clave] = extractor
    return extractor


def _soltar_extractores(id_perfil: int) -> int:
    """Quita del caché los extractores creados con el perfil ``id_perfil``.

    Lo llama ``Legere.cerrar()`` (y el finalizador de la instancia): sin esto,
    cada instancia dejaba sus sesiones layout + SLANet en este dict para
    siempre. Devuelve cuántos soltó. SIN candado a propósito: el finalizador lo
    corre el gc en cualquier hilo, también dentro de ``_extractor`` con
    ``_candado_extractor`` tomado (se colgaría consigo mismo); copiar las claves
    y ``pop`` son atómicos bajo el GIL.
    """
    claves = [c for c in list(_extractores) if c[1] == id_perfil]
    for clave in claves:
        _extractores.pop(clave, None)
    return len(claves)


def extraer_tablas(objetivo: Pagina | Documento, imagen,
                   *, modelos_dir: str | Path = "modelos", perfil=None,
                   umbral_region: float = UMBRAL_REGION_DEFECTO,
                   layout: str | None = None) -> list[Tabla]:
    """Tablas de una página (o documento) ya OCRizado y su imagen corregida.

    ``objetivo``: la ``Pagina`` cuyas líneas se cruzarán con la rejilla, o un
    ``Documento`` (con UNA página, o con tantas imágenes como páginas).
    ``imagen``: ndarray BGR de la imagen CORREGIDA de esa página (la misma
    sobre la que viven las cajas: ``Legere._procesar_pagina(...,
    devolver_imagen=True)`` la entrega) — o una lista de ndarrays si
    ``objetivo`` es un ``Documento`` multipágina.

    Devuelve las tablas en orden de lectura (y, x) por página, concatenadas.
    Sin región de tabla detectada → lista vacía. Los modelos (``layout_s``,
    ``tabla_slanet``) cargan PEREZOSOS y quedan cacheados por carpeta.
    """
    extractor = _extractor(modelos_dir, perfil, layout)
    if isinstance(objetivo, Documento):
        imagenes = imagen if isinstance(imagen, (list, tuple)) else [imagen]
        if len(imagenes) != len(objetivo.paginas):
            raise ValueError(
                f"Documento con {len(objetivo.paginas)} páginas pero "
                f"{len(imagenes)} imágenes: pasa una imagen corregida por página")
        tablas: list[Tabla] = []
        for pagina, img in zip(objetivo.paginas, imagenes):
            if img is None:
                continue                    # página nativa sin imagen: sin tablas
            tablas.extend(extractor.extraer(pagina.lineas, img, umbral_region))
        return tablas
    return extractor.extraer(objetivo.lineas, imagen, umbral_region)


def extraer_tabla_en_region(pagina: Pagina, imagen,
                            caja: tuple[float, float, float, float], *,
                            modelos_dir: str | Path = "modelos",
                            perfil=None) -> Tabla | None:
    """La tabla de una región YA CONOCIDA de la página (sin layout).

    ``caja``: ``(x0, y0, x1, y1)`` en px de la imagen CORREGIDA ``imagen``.
    Devuelve ``None`` si la región no da rejilla. Ver
    ``ExtractorTablas.extraer_en_region``.
    """
    return _extractor(modelos_dir, perfil).extraer_en_region(
        pagina.lineas, imagen, caja)


def extraer_figuras(pagina: Pagina, imagen, *, modelos_dir: str | Path = "modelos",
                    perfil=None, umbral: float = UMBRAL_FIGURA_DEFECTO) -> list[Figura]:
    """Figuras (contenido gráfico) de la imagen corregida de UNA página.

    ``pagina``: la ``Pagina`` ya OCRizada — sus líneas arbitran qué región es
    texto (no figura). ``imagen``: ndarray BGR de la imagen CORREGIDA (la misma
    sobre la que viven las cajas). Reutiliza el ``ExtractorTablas`` cacheado por
    carpeta (el modelo ``layout_s`` se carga UNA vez y se comparte con las
    tablas). ``umbral`` por defecto ``UMBRAL_FIGURA_DEFECTO`` (más bajo que el de
    tablas; ver su nota).
    """
    return _extractor(modelos_dir, perfil).figuras(pagina.lineas, imagen, umbral)


def extraer_regiones_visuales(pagina: Pagina, imagen, *,
                              modelos_dir: str | Path = "modelos", perfil=None,
                              umbral_figura: float = UMBRAL_FIGURA_DEFECTO,
                              umbral_tabla: float = UMBRAL_TABLA_VISUAL) -> list[Figura]:
    """Regiones a rasterizar en el transcrito (figuras + tablas/firmas) de UNA página.

    Excluye las tablas LIMPIAS ya adjuntas a ``pagina.tablas`` (esas van como
    texto + bordes, no como imagen). Reutiliza el extractor cacheado.
    """
    regiones_limpias = [t.region for t in getattr(pagina, "tablas", None) or []]
    return _extractor(modelos_dir, perfil).regiones_visuales(
        pagina.lineas, imagen, regiones_limpias, umbral_figura, umbral_tabla)


def modelos_disponibles(modelos_dir: str | Path = "modelos") -> bool:
    """¿Están en disco los dos ONNX opcionales (``layout_s`` y ``tabla_slanet``)?

    Permite a la fachada decidir SIN excepción si puede aportar bordes de tabla
    y figuras al transcrito (evita un segundo pase de OCR para "reintentar sin
    tablas" cuando los modelos no están).
    """
    from legereocr.motores.descarga import ruta_modelo

    carpeta = Path(modelos_dir)
    return all(ruta_modelo(clave, carpeta).is_file()
               for clave in ("layout_s", "tabla_slanet"))


# Nombres en inglés: las MISMAS clases.
Cell = Celda
Figure = Figura
Table = Tabla

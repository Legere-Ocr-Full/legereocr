"""Perfiles de ejecución (auto/minimo/equilibrado/maximo) y su resolución según el hardware detectado.

Tabla de mapeo (valores iniciales, calibrables por benchmark):

==============  ===========  =========  ===============================  =====  =====  ====  =====  ======  ======  ====
perfil          det          rec        workers                          intra  batch  cv2   arena  lado    tiling  spin
==============  ===========  =========  ===============================  =====  =====  ====  =====  ======  ======  ====
minimo          det_v6_tiny  rec_latin  2 (1 si hilos < 4)               2      6      1     no     960     no      no
equilibrado     det_v6_tiny  rec_latin  min(3, fisicos // 2)             3      8      2     no     960     no      no
maximo          det_v6_tiny  rec_latin  3                                8      24     4     no     1600    sí      no
==============  ===========  =========  ===============================  =====  =====  ====  =====  ======  ======  ====

El arena de ORT está APAGADO en todos los perfiles (crece sin límite con shapes variables): medido oct-2026 cuesta 3.3x la RAM en ``maximo`` (12.0 vs 3.6 GB) por ~12 % de
velocidad y es gratis en tiempo en ``equilibrado`` (pico 1170 → 434 MB); ``LEGERE_ARENA=1``
(o ``Legere(arena=True)``) lo activa. Aparte, ``arena_rec`` (``LEGERE_ARENA_REC``, ON salvo en ``minimo``)
da arena SOLO al reconocedor: la velocidad del arena es del rec y su RAM del det (oct-20). ``spinning`` también OFF en todos: medido en
``maximo`` 3x8 (A/B intercalado, 12 págs, texto idéntico) 2.70 vs 2.56 s/pág con spinning
(dentro del ruido del host, 5 %) y 23.1 vs 24.6 s de CPU/pág; en un host compartido el
spin-wait compite con los demás servicios del host. ``LEGERE_SPINNING=1`` lo activa (pool global de ORT compartido
por todas las sesiones). ``maximo`` usa 3 workers x 8 hilos (con det_server: 2.53 vs 2.83
s/pág y 3.4 vs 7.3 GB de pico frente a 6x4). ``auto`` elige el perfil base por
hardware ESTABLE (RAM TOTAL): < 5 GB totales → minimo; resto → equilibrado. ``maximo``
solo se usa si se pide. La RAM LIBRE del momento NO cambia el modelo (la calidad no
puede depender de la carga del host): solo protege con workers (< 4 GB libres:
máximo 2 workers).

Detector de los tres perfiles: ``det_v6_tiny`` (PP-OCRv6, 1.7 MB) desde oct-2026.
Medido (benchmark/catalogo/VALIDACION-DET-V6-TINY.md): ``equilibrado`` pasa de CER 0.0572 a
0.0484 (significativo; XFUND también mejora) y queda sin diferencia con el ``maximo`` anterior
(det_server, 0.0508), a 1.34 frente a 2.41 s/pág y 0.45 frente a 1.67 GB. En ``maximo``,
det_server → det_v6_tiny no cambia la calidad (sin diferencia significativa) y baja el tiempo
42 % y la RAM 70 %. ``det_server`` sigue disponible por ``det_modelo=``. En ``minimo`` (GT de
172 imágenes) det_mobile → det_v6_tiny baja el CER de 0.0556 a 0.0481 (significativo; ``fuerte``
0.1381 → 0.1128) y el tiempo de 2.88 a 1.85 s/img en una CPU de escritorio (Ryzen 9); en hardware débil no está medido.

``det_limite_lado`` es un PISO, no el lado real de detección: el pipeline lo
adapta por página para que la detección nunca vea la imagen por debajo de
``det_dpi_min`` DPI efectivos (validación interna: a 960 px una A4 escaneada a
300 DPI queda a ~78 DPI de detección y DBNet no ve el texto de cuerpo — tablas,
montos y firmas con CERO cajas). ``det_dpi_min=0`` desactiva la adaptación
(vuelve al lado fijo del perfil); el techo duro del lado adaptado vive en
``api._limite_deteccion``.

Regla de oro de paralelismo: ``workers × intra_op <= hilos lógicos``; se aplica
como tope a la tabla.

INT8 (artefactos de ``modelos/cuantizar.py``, static QDQ S8S8 per-channel):
``int8`` es **opt-in explícito**: SOLO ``LEGERE_INT8=1`` lo activa (resuelve las rutas
``rec_int8``/``det_int8`` de los artefactos ``*_int8.onnx`` junto al FP32; sin ellos las
sesiones aún buscan la convención hermana). La auto-activación por VNNI+artefacto quedó
RETIRADA con medición en la máquina de pruebas (Ryzen 9 9900X con
AVX-512 VNNI): el rec INT8 publicado DEGRADA texto con lotes >1 — come
dígitos del medio de montos densos y duplica/come letras; contención GT de la tarea
130/135 vs 135/135 en FP32 — y NO acelera ni siquiera con VNNI (kernel 0.99x; det
INT8 1.16-1.31x PEOR). Es decir: justo donde la auto-activación encendía el INT8, el
INT8 estaba refutado en precisión Y velocidad. Reabrir el default exige re-cuantizar
(o un ORT que funda más convs QDQ) + paridad de texto verificada por host.
``LEGERE_INT8=0`` fuerza FP32 (hoy redundante; se conserva por contrato).

``reocr`` (re-OCR selectivo de dudosas) viene activado en todos
los perfiles; se apaga por override (``Legere(reocr=False)``) o en runtime con
``LEGERE_REOCR=0`` (la variable la lee ``api._reocr_activo`` y pisa al perfil
en ambos sentidos). ``nivel2`` (escalafón de página entera) sigue
el mismo contrato: activado por defecto, override ``Legere(nivel2=False)`` o
``LEGERE_NIVEL2=0`` en runtime (``api._nivel2_activo``). ``beam`` (beam search
CTC + hotwords) se resuelve a **"dudosas" SOLO si hay un LM activo
Y pyctcdecode instalado** (``_resolver_beam`` — espejo de la política INT8:
capacidad + artefacto); sin alguno queda "off". Decisión medida con
GT (RESULTADOS-FASE0 §12.1): "dudosas"+LM no empeora ninguna variante y
tiende a mejorar fuerte (n.s.), a decenas de ms/pág amortizados; "dudosas"
SIN LM es una config SIN MEDIR en el corpus — y NO equivale al greedy: en
dudosas reales el beam sin LM diverge del argmax por frame,
así que sin medición no se activa sola — y "siempre" quedó REFUTADO (empeora
fuerte y el agregado media+fuerte con significancia: el LM come espacios
alrededor de códigos/nombres
fuera de su vocabulario). Valores "off"/"dudosas"/"siempre"; override
``Legere(beam="off")`` o ``LEGERE_BEAM`` en runtime (``api._beam_modo``,
``0`` = off).

LM (KenLM): ``lm_ruta``/``lm_unigramas`` quedan en ``None``
SIEMPRE — **el núcleo no adopta ningún modelo de lenguaje por su cuenta**
(pureza de dominio: que el artefacto de UN dominio exista en disco no debe
cambiar el comportamiento del motor general). Un LM entra SOLO opt-in por
tres vías: (a) ``Legere(dominio=...)`` — el paquete de dominio aporta sus
rutas vía su ``rutas_lm()`` (contrato en ``dominios/__init__.py``); (b)
override explícito ``Legere(lm_ruta=..., lm_unigramas=...)``; (c)
``LEGERE_LM`` en runtime (``0`` = sin LM; otro valor = ruta de un .bin/.arpa
propio; ``api._lm_efectivo``). En cualquiera de las tres el .bin lo carga
perezosamente ``api._asegurar_beam`` la PRIMERA vez que el beam corre — con
``beam="off"`` el LM no toca RAM.

Overrides por variables de entorno (mandan sobre la tabla y sobre el tope, para depurar):
``LEGERE_WORKERS``, ``LEGERE_INTRA``, ``LEGERE_BATCH``, ``LEGERE_DET_LADO``,
``LEGERE_DET_DPI`` (``0`` = sin adaptación: el lado de detección queda fijo en
``LEGERE_DET_LADO``, el comportamiento pre-adaptativo), ``LEGERE_INT8``,
``LEGERE_REOCR``, ``LEGERE_NIVEL2``, ``LEGERE_MOTOR`` (``auto``/``ort``/``openvino``/``propio``/``pagina``) y ``LEGERE_ARENA`` (``0`` apaga el arena de
ORT — RAM plana en servicios de larguísima vida con tamaños de página muy
variados; ``1`` lo fuerza). Solo medición (sin campo de perfil):
``LEGERE_PRE=0`` salta la corrección del preprocesado (``api._pre_activo``).
"""

from __future__ import annotations

from . import _entorno

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from legereocr.hardware import detectar_hardware

_log = logging.getLogger("legereocr.perfiles")

# Umbrales de "auto": la elección del perfil usa RAM TOTAL (estable); la RAM
# disponible solo ajusta la protección (workers/arena), nunca el modelo.
# 5 GB: el pico de equilibrado con tablas es 2.6-2.95 GB
# (cgroup, con caché de los modelos) = 53-59 % de 5 GB; con 4 GB serían 66-74 % y con 2 GB lo mata el OOM.
_RAM_TOTAL_MINIMO = 5120
_RAM_LIBRE_BAJA = 4096        # libre por debajo: se recortan los workers
_WORKERS_RAM_BAJA = 2

# Variable de entorno → campo entero del Perfil que pisa (valor >= 1).
_ENTORNO = {
    "LEGERE_WORKERS": "workers",
    "LEGERE_INTRA": "intra_op",
    "LEGERE_BATCH": "rec_batch",
    "LEGERE_REC_CONC": "rec_conc",
    "LEGERE_DET_LADO": "det_limite_lado",
    "LEGERE_DET_DPI": "det_dpi_min",
}
# 0 es válido solo donde el campo lo admite (det_dpi_min=0 = lado de detección fijo)
_ENTORNO_ADMITE_CERO = frozenset({"LEGERE_DET_DPI"})

# Variable de entorno → campo BOOLEANO del Perfil (criterio común de ``_entorno.booleano``).
# ``LEGERE_ARENA`` ACTIVA o DESACTIVA el arena de ORT (``enable_cpu_mem_arena``)
# sin tocar código. IMPORTANTE — el arena NO tiene cota de tamaño: el único
# control es este booleano on/off (no se configura ``arena_extend_strategy`` ni
# límite de bytes), así que "apagar" no es "acotar". El arena crece con shapes
# de entrada variables: el rec amortigua cuantizando el ancho de lote a
# 21 valores (``reconocimiento.ancho_lote_bucket``), pero el detector ve un
# ancho distinto por página y SÍ empuja el arena en corridas largas con tamaños
# muy variados. MEDIDO en limpio (``benchmark/seguridad/longevidad.py``, corpus
# de anchos variados, perfil minimo, aislado): con arena ON el working set se
# asienta ~5x más alto que OFF (p. ej. 513 vs 90 MB a 24 docs) y el script lo
# marca CRECE en el rango medido; con OFF queda en meseta plana. NO es una fuga
# entre documentos — ``Legere.cerrar()`` libera el arena (el WS vuelve a la
# línea base) —, pero dentro de UN proceso de larguísima vida la RAM se asienta
# alto. Para RAM PLANA la única palanca es ``LEGERE_ARENA=0`` (a cambio de algo
# de velocidad por más malloc/free); ``=1`` lo fuerza aunque el perfil o la RAM
# lo apagaran. Espejo runtime del override ``Legere(arena=...)``.
_BOOL_ENTORNO = {
    "LEGERE_ARENA": "arena",
    "LEGERE_ARENA_REC": "arena_rec",
    "LEGERE_SPINNING": "spinning",
    "LEGERE_ESCALAR": "escalar",
}

# Variable de entorno → campo de CADENA del Perfil, con sus valores válidos.
# ``LEGERE_DET_MODELO`` pisa el detector del perfil sin tocar código (espejo
# runtime del override ``Legere(det_modelo=...)``): permite medir detectores
# en el MISMO perfil (p. ej. el harness de fase 0 con GT, para decidir el
# detector default de ``maximo`` — ver benchmark/RESULTADOS-SERVIDOR-GT.md y
# benchmark/RESULTADOS-DET-V6.md). Valor inválido = se ignora con warning
# (el perfil conserva su detector).
def _claves_por_rol(rol: str):
    """Claves del registro de modelos con ese rol (import perezoso: se evalúa al aplicar el entorno)."""
    def claves() -> set[str]:
        from legereocr.motores.descarga import REGISTRO

        return {c for c, m in REGISTRO.items() if m.rol == rol}
    return claves


# Los valores válidos pueden ser un conjunto o una función que lo calcula en el momento.
# ``LEGERE_DET_MODELO`` / ``LEGERE_REC_MODELO`` aceptan CUALQUIER clave del catálogo
# (``benchmark/catalogo/RESULTADOS-CATALOGO.md``); el modelo se baja con
# ``python -m legereocr.motores.descarga <clave>``. ``LEGERE_DISPOSITIVO`` (cpu/cuda/directml/auto)
# es ortogonal a ``LEGERE_MOTOR`` (qué runtime de CPU): ver ``motores.dispositivo``.
DISPOSITIVOS = ("auto", "cpu", "cuda", "directml")
_STR_ENTORNO = {
    "LEGERE_DET_MODELO": ("det_modelo", _claves_por_rol("deteccion")),
    "LEGERE_REC_MODELO": ("rec_modelo", _claves_por_rol("reconocimiento")),
    "LEGERE_MOTOR": ("motor", {"auto", "ort", "openvino", "propio", "pagina"}),
    "LEGERE_DISPOSITIVO": ("dispositivo", set(DISPOSITIVOS)),
}


# Idioma (ISO 639-1) → clave del reconocedor (motores.descarga.REGISTRO). Lista de lo que
# cubre cada modelo OFICIAL PP-OCRv5 según la documentación de PaddleOCR (multi-idioma);
# no todo está medido: ver benchmark/RESULTADOS-IDIOMAS.md. Los latinos usan EXACTAMENTE
# ``rec_latin`` (el camino por defecto no cambia). ``ku`` (kurdo) se omite a propósito:
# se escribe en latino y en árabe y la documentación lo lista en ambos. ``vi`` también se
# omite: el charset de ``rec_latin`` no trae ~40 letras vietnamitas (ũ ơ ư ạ ả ấ ầ ế ệ ọ ộ ớ ...),
# CER medido 0.22 (benchmark/RESULTADOS-IDIOMAS.md).
_LATINOS = ("af bs ca cs cy da de en es et eu fi fr ga gl hr hu id it la lb mi "
            "ms nl no oc pl pt qu rm sk sl sq sv sw tl uz ku pi mah sr-latn rs-latin").split()
_POR_MODELO = {
    "rec_korean": ["ko"],
    "rec_eslav": ["ru", "be", "uk"],
    "rec_cyrillic": ("bg sr mk mn kk ky tg tt cv ba os ab ce av kv ady kbd dar inh lki lez tab mhr mo "
                     "udm bua xal tyv sah kaa rs-cyrillic").split(),
    "rec_arabic": "ar fa ug ur ps sd bal".split(),
    "rec_devanagari": "hi mr ne sa bh mai ang bho sck new gom bgc".split(),
    "rec_latin_ext": "vi az is lt lv mt ro tr".split(),
    "rec_th": ["th"],
    "rec_el": ["el"],
    "rec_ta": ["ta"],
    "rec_te": ["te"],
    "rec_v6_medium_cjk": ["zh", "ja", "zh-tw", "zh-hant", "zh-hk"],
}
IDIOMAS: dict[str, str] = {cod: "rec_latin" for cod in _LATINOS}
for _modelo, _codigos in _POR_MODELO.items():
    IDIOMAS.update({cod: _modelo for cod in _codigos})


# Letras que el diccionario del reconocedor NO trae pero cuyo parecido visual sí (medido en
# benchmark/idiomas/RESULTADOS-idiomas-oct20.md): se sustituye la entrada de la tabla CTC, uno a uno,
# de modo que posiciones, confianzas y palabras no cambian. Solo con ``idioma=`` explícito.
SUSTITUCIONES_IDIOMA: dict[str, dict[str, str]] = {
    "az": {"ǝ": "ə", "Ǝ": "Ə", "ә": "ə", "Ә": "Ə"},
    "os": {"æ": "ӕ", "Æ": "Ӕ"},
}


def sustituciones_idioma(idioma: str | None) -> dict[str, str] | None:
    """Sustituciones de la tabla CTC para el idioma (``None`` si no hay)."""
    if not idioma:
        return None
    codigo = str(idioma).strip().lower().replace("_", "-")
    return SUSTITUCIONES_IDIOMA.get(codigo) or SUSTITUCIONES_IDIOMA.get(codigo.split("-")[0])


def es_cjk(idioma: str | None) -> bool:
    """``True`` si el idioma se lee con el reconocedor chino/japonés (ideogramas densos): zh, zh-tw, ja..."""
    if not idioma:
        return False
    try:
        return rec_para_idioma(idioma) == "rec_v6_medium_cjk"
    except ValueError:
        return False


def rec_para_idioma(idioma: str) -> str:
    """Clave del reconocedor para un código ISO 639-1; ``ValueError`` claro si no se soporta."""
    codigo = str(idioma).strip().lower().replace("_", "-")
    if codigo not in IDIOMAS:
        codigo = codigo.split("-")[0]     # es-CO -> es; zh-tw y zh-hant están tal cual en IDIOMAS
    if codigo not in IDIOMAS:
        raise ValueError(
            f"idioma {idioma!r} no soportado. Soportados (ISO 639-1): "
            + ", ".join(sorted(IDIOMAS)))
    return IDIOMAS[codigo]


@dataclass
class Perfil:
    """Configuración de ejecución resuelta: modelos, paralelismo y límites del motor."""

    nombre: str
    det_modelo: str              # clave del registro de modelos (motores.descarga)
    rec_modelo: str
    int8: bool
    workers: int                 # páginas en paralelo (paralelo.PoolPaginas)
    intra_op: int                # intra_op_num_threads por sesión ORT
    rec_batch: int               # tamaño de lote del reconocedor
    cv2_hilos: int               # cv2.setNumThreads al inicio
    arena: bool                  # enable_cpu_mem_arena de ORT
    det_limite_lado: int         # det_limit_side_len del detector (PISO, ver módulo)
    tiling: bool                 # trocear páginas enormes en el detector
    spinning: bool = False       # spin-wait de los hilos ORT (solo equipos saturados)
    rec_conc: int = 2            # lotes del reconocedor de UNA página en simultáneo (1 = en serie)
    # Arena de ORT SOLO en el reconocedor (benchmark/velocidad/RESULTADOS-arena-oct20.md): ahí está la
    # velocidad del arena (formas acotadas por cubetas de ancho: el arena satura chico); el del
    # detector es el que cuesta la RAM (una forma nueva por página). ``arena=True`` lo cubre todo.
    arena_rec: bool = True
    umbral_confianza: float = 0.5
    # Motor de inferencia: "auto" (defecto: OpenVINO f32 si el extra ``[rapido]`` está
    # instalado y el modelo compila; si no, ONNX Runtime sin ruido), "ort" (fuerza ONNX
    # Runtime), "openvino" (lo pide explícito: avisa si no está o no compila), "pagina" (opt-in: el camino de texto de una
    # página corre ENTERO en el motor nativo, en una llamada; tablas, layout y fórmulas siguen como en "auto") o "propio" (opt-in:
    # el reconocedor corre en la extensión ``tesela`` línea por línea a su ancho exacto, sin
    # relleno; el detector y los demás modelos siguen como en "auto"; si el módulo no está, error).
    # Espejo runtime: ``LEGERE_MOTOR``. Ver ``motores.openvino_motor``.
    motor: str = "auto"
    # Dispositivo de cómputo: "auto" (GPU si hay un proveedor ORT de GPU instalado, si no
    # CPU), "cpu", "cuda" o "directml". Una GPU pedida pero ausente o que falla cae a CPU con
    # un aviso (``motores.dispositivo``). Espejo runtime: ``LEGERE_DISPOSITIVO``.
    dispositivo: str = "auto"
    det_dpi_min: int = 150       # DPI efectivo mínimo de detección (0 = lado fijo)
    # Score de caja del detector: "slow" puntúa el polígono exacto del contorno
    # (default tras la validación: en degradadas el minAreaRect de "fast" diluye los
    # trazos tenues con fondo y descarta cajas reales — con GT, cobertura
    # fuerte 66→87 % y CER fuerte 0.39→0.17 sin mover las limpias; tabla en
    # benchmark/RESULTADOS-FASE0.md §10). "fast" queda como override.
    det_score_modo: str = "slow"
    det_umbral_caja: float = 0.0  # umbral del score de caja (0 = UMBRAL_CAJA del detector)
    rec_int8: str | None = None  # ruta del ONNX INT8 del reconocedor (None = FP32)
    # Escalada selectiva (opt-in, api._pagina_ocr §9): la página cuyo ``prop_conf_baja`` supera
    # ``escalar_umbral`` se repite ENTERA con el detector grande (det_server, lado 1600, tiling).
    # Espejo runtime: ``LEGERE_ESCALAR`` / ``LEGERE_ESCALAR_UMBRAL``. No aplica si el perfil ya
    # usa det_server. Umbral 0.07 elegido por validación cruzada por base con detector base
    # det_mobile (benchmark/fase0/xval_escalada.py). Medida también con base ``maximo`` (oct-2026,
    # benchmark/fase0/RESULTADOS-escalada-maximo-oct20.md): la escalada de PÁGINA ENTERA no es defecto de ningún perfil; la de REGIONES con compuerta de solape sí lo es de ``maximo`` (ver abajo)
    # (en documentos escaneados reales escala ~la mitad de las páginas a ~2.3x el tiempo y la ganancia
    # medida sale de 4 páginas por banco); en 0.07 ningún umbral probado mejoró en la mitad de confirmación.
    escalar: bool = False
    escalar_umbral: float = 0.07
    # Regla de la escalada: "texto" = se queda la pasada que lee MÁS texto confiable; "reemplazar" = la
    # pasada grande sustituye siempre (original). Espejo runtime: ``LEGERE_ESCALAR_ELECCION``.
    escalar_eleccion: str = "texto"
    # Alcance de la escalada: "pagina" (entera) o "regiones" (solo el vecindario de las lineas dudosas).
    # Espejo runtime: ``LEGERE_ESCALAR_MODO``.
    escalar_modo: str = "pagina"
    # Compuerta de la escalada: "confianza" (prop_conf_baja > escalar_umbral) o "solape" (líneas flojas y fracción de
    # líneas con cajas solapadas >= escalar_solape). Espejo runtime: ``LEGERE_ESCALAR_COMPUERTA`` / ``LEGERE_ESCALAR_SOLAPE``.
    escalar_compuerta: str = "confianza"
    escalar_solape: float = 0.3
    # Alto (px de detección, múltiplo de 32) de las franjas con que el detector de la escalada recorre cada región: baja
    # la RAM pico a la de una franja (0 = región entera). Espejo runtime: ``LEGERE_ESCALAR_BANDA``.
    escalar_banda: int = 0
    det_int8: str | None = None  # ruta del ONNX INT8 del detector (None = FP32)
    # Estructura de las tablas (nivel 3): "" = la del perfil (``auto``/``slanet``); "tableformer" = TableFormer sobre
    # ONNX (opt-in, extra de modelos propio). Espejo runtime: ``LEGERE_TABLAS_ESTRUCTURA`` (que manda).
    tablas_estructura: str = ""
    reocr: bool = True           # re-OCR selectivo de dudosas (api._reocr_dudosas)
    nivel2: bool = True          # escalafón de página entera (api._pagina_ocr §8)
    # Decodificación beam + hotwords (api._beam_lineas, F4): "off" no toca el
    # greedy; "dudosas" re-decodifica con beam SOLO las líneas bajo
    # umbral_confianza (y las relecturas del re-OCR); "siempre" todas (REFUTADO
    # como default: empeora con significancia). El default del
    # dataclass es "off" y se queda "off" salvo que haya un LM activo
    # (dominio=/lm_ruta=/LEGERE_LM) Y pyctcdecode (_resolver_beam, decisión medida).
    # ``LEGERE_BEAM`` (off/dudosas/siempre, 0=off) pisa en
    # runtime (api._beam_modo).
    beam: str = "off"
    # KenLM del beam: SIEMPRE None por defecto — el núcleo no adopta LMs
    # (pureza de dominio; ver docstring del módulo). Lo ponen Legere(dominio=)
    # vía rutas_lm() del paquete de dominio, el override lm_ruta=/lm_unigramas=
    # o LEGERE_LM en runtime. Carga PEREZOSA en api._asegurar_beam: solo si el
    # beam corre. Si se pisa lm_ruta con un LM propio, pisar también
    # lm_unigramas (la whitelist describe a SU LM, no a cualquier .bin).
    lm_ruta: str | None = None
    lm_unigramas: str | None = None


def _elegir_base(hw: dict) -> str:
    """Nombre del perfil base que ``auto`` elige para este hardware."""
    ram = hw["ram_total_mb"]
    if ram < _RAM_TOTAL_MINIMO:
        return "minimo"
    # con det_v6_tiny, equilibrado iguala la calidad de maximo a 1.8x la velocidad y ~1/4 de la RAM
    return "equilibrado"


def explicar_auto(hw: dict, base: str | None = None) -> str:
    """Frase con el POR QUÉ de lo que ``auto`` resuelve (``legere info`` y el log), p. ej.
    ``auto → minimo: RAM total 4.0 GB < 5 GB``. Indica si el límite de RAM viene del contenedor."""
    base = base or _elegir_base(hw)
    ram_gb = hw["ram_total_mb"] / 1024
    umbral_gb = _RAM_TOTAL_MINIMO / 1024
    origen = " (límite del contenedor)" if (hw.get("limite_contenedor") or {}).get("memoria_mb") else ""
    if base == "minimo":
        return (f"auto → minimo: RAM total {ram_gb:.1f} GB{origen} < {umbral_gb:g} GB "
                "(tablas por la ruta ligera; con más RAM o --perfil equilibrado salen más precisas)")
    return f"auto → {base}: RAM total {ram_gb:.1f} GB{origen} >= {umbral_gb:g} GB"


def _construir(base: str, hw: dict) -> Perfil:
    hilos = max(1, hw["hilos_logicos"])
    fisicos = max(1, hw["nucleos_fisicos"])
    if base == "minimo":
        perfil = Perfil(nombre=base, det_modelo="det_v6_tiny", rec_modelo="rec_latin",
                        int8=False, workers=2 if hilos >= 4 else 1, intra_op=2,
                        rec_batch=6, cv2_hilos=1, arena=False, det_limite_lado=960,
                        tiling=False, arena_rec=False)
    elif base == "equilibrado":
        perfil = Perfil(nombre=base, det_modelo="det_v6_tiny", rec_modelo="rec_latin",
                        int8=False, workers=max(1, min(3, fisicos // 2)), intra_op=3,
                        rec_batch=8, cv2_hilos=2, arena=False,
                        det_limite_lado=960, tiling=False)
    elif base == "maximo":
        perfil = Perfil(nombre=base, det_modelo="det_v6_tiny", rec_modelo="rec_latin",
                        int8=False, workers=3, intra_op=8, rec_batch=24, cv2_hilos=4,
                        arena=False, det_limite_lado=1600, tiling=True,
                        # Escalada por regiones con compuerta de solape: DEFECTO de maximo desde 21-oct-2026
                        # (benchmark/fase0/RESULTADOS-maxesc-oct21.md). equilibrado y minimo siguen sin escalar.
                        escalar=True, escalar_modo="regiones", escalar_compuerta="solape",
                        escalar_solape=0.3, escalar_banda=640)
    else:
        raise ValueError(f"Perfil desconocido: {base!r}. "
                         "Válidos: auto, minimo, equilibrado, maximo "
                         "(en inglés: light, balanced, accurate)")
    # Regla de oro: no sobre-suscribir (workers × intra_op <= hilos lógicos).
    perfil.intra_op = max(1, min(perfil.intra_op, hilos))
    perfil.workers = max(1, min(perfil.workers, hilos // perfil.intra_op))
    # Protección por RAM LIBRE: toca solo workers y arena, jamás el modelo.
    libre = hw["ram_disponible_mb"]
    if libre < _RAM_LIBRE_BAJA:
        perfil.workers = min(perfil.workers, _WORKERS_RAM_BAJA)
    return perfil


def _ruta_absoluta_de(variable: str) -> str | None:
    """Valor de ``variable`` solo si es una ruta absoluta: una relativa dependería del CWD de turno (XDG la ignora)."""
    valor = os.environ.get(variable, "").strip()
    return valor if valor and os.path.isabs(valor) else None


def carpeta_cache_modelos() -> Path | None:
    """Caché de modelos del usuario (destino de la descarga automática), sin dependencias.

    Windows ``%LOCALAPPDATA%/legereocr/modelos``; macOS ``~/Library/Caches/legereocr/modelos``; el resto
    ``$XDG_CACHE_HOME/legereocr/modelos`` o ``~/.cache/legereocr/modelos``. Una variable relativa se ignora y, sin
    carpeta personal absoluta (servicio sin ``HOME``), devuelve ``None``: no hay caché y manda ``./modelos``.
    """
    try:
        if sys.platform.startswith("win"):
            base = _ruta_absoluta_de("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        elif sys.platform == "darwin":
            base = str(Path.home() / "Library" / "Caches")
        else:
            base = _ruta_absoluta_de("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    except (RuntimeError, KeyError, OSError):      # Path.home() sin HOME ni entrada en passwd
        return None
    if not os.path.isabs(base):
        return None
    return Path(base) / "legereocr" / "modelos"


def candidatas_modelos() -> list[Path]:
    """Carpetas donde se busca el modelo, en orden: $LEGERE_MODELOS, ./modelos, junto al paquete, caché del usuario."""
    candidatas: list[Path] = []
    entorno = os.environ.get("LEGERE_MODELOS")
    if entorno:
        candidatas.append(Path(entorno))
    candidatas.append(Path("modelos"))
    candidatas.append(Path(__file__).resolve().parent.parent / "modelos")
    cache = carpeta_cache_modelos()
    if cache is not None:
        candidatas.append(cache)
    return candidatas


def _tiene_modelos(carpeta: Path) -> bool:
    """¿Tiene ``carpeta`` algún ONNX del registro? Un ``./modelos`` ajeno (otro proyecto) no cuenta: si no, la
    descarga automática dejaría cientos de MB en él."""
    from legereocr.motores.descarga import REGISTRO

    nombres = {m.archivo for m in REGISTRO.values()}
    try:
        return carpeta.is_dir() and any(p.name in nombres for p in carpeta.glob("*.onnx"))
    except OSError:
        return False


def resolver_dir_modelos(explicito: str | os.PathLike | None = None) -> Path:
    """Carpeta de modelos: argumento explícito > $LEGERE_MODELOS > ./modelos > junto al paquete > caché del usuario.

    Única fuente de verdad para el CLI, ``Legere()`` y la compatibilidad
    Paddle. ``$LEGERE_MODELOS`` manda aunque la carpeta no exista (en vez de
    caer en silencio a otra distinta). Entre las demás gana la primera que ya
    tiene algún ``.onnx``; si ninguna tiene, la caché del usuario, que es donde
    se descarga la primera vez (``LEGERE_DESCARGA=0`` lo apaga).
    """
    if explicito is not None:
        return Path(explicito)
    entorno = os.environ.get("LEGERE_MODELOS")
    if entorno:
        return Path(entorno)
    local = Path("modelos")
    junto = Path(__file__).resolve().parent.parent / "modelos"
    cache = carpeta_cache_modelos()
    for carpeta in (local, junto, cache):
        if carpeta is not None and _tiene_modelos(carpeta):
            return carpeta
    return cache if cache is not None else local


def _dir_modelos_defecto() -> Path:
    """Alias histórico de ``resolver_dir_modelos()`` sin argumento."""
    return resolver_dir_modelos()


def _artefacto_int8(carpeta: Path, clave_modelo: str) -> Path | None:
    """Ruta del ``<modelo>_int8.onnx`` junto al FP32 registrado, si existe."""
    from legereocr.motores.descarga import REGISTRO  # import perezoso: solo aquí

    modelo = REGISTRO.get(clave_modelo)
    if modelo is None:
        return None
    base = Path(modelo.archivo)
    candidata = carpeta / f"{base.stem}_int8{base.suffix}"
    return candidata if candidata.is_file() else None


def _resolver_int8(perfil: Perfil, hw: dict, modelos_dir: str | os.PathLike | None) -> str | None:
    """Decide si el perfil usa los artefactos INT8; devuelve la razón (para el log).

    Política vigente: INT8 SOLO con ``LEGERE_INT8=1`` explícito (opt-in). La
    auto-activación por VNNI+artefacto quedó RETIRADA: medida en la máquina de
    pruebas (Ryzen 9 9900X, AVX-512 VNNI), el rec INT8 publicado
    degrada texto con lotes >1 (contención GT 130/135 vs 135/135 en FP32;
    come dígitos del medio de montos y duplica/come letras) y no acelera
    (kernel 0.99x; det INT8 1.16-1.31x peor) — el detalle vive en el
    docstring del módulo. Con VNNI+artefactos presentes se deja constancia
    en el log ("int8=no(opt-in)"): disponible pero no activado.
    ``LEGERE_INT8=0`` fuerza FP32 (redundante hoy; contrato estable);
    ``LEGERE_INT8=1`` activa INT8 aunque no haya VNNI (medición) — sin
    artefactos resueltos aquí, las sesiones aún intentan la convención
    hermana ``*_int8.onnx`` junto a cada FP32.
    """
    pedido = _entorno.opcional("LEGERE_INT8")
    crudo = "" if pedido is None else ("1" if pedido else "0")
    if crudo == "0":
        return "int8=no(env)" if _log.isEnabledFor(logging.INFO) and hw.get("vnni") else None
    carpeta = Path(modelos_dir) if modelos_dir is not None else _dir_modelos_defecto()
    rec = _artefacto_int8(carpeta, perfil.rec_modelo)
    det = _artefacto_int8(carpeta, perfil.det_modelo)
    if crudo == "1":
        perfil.int8 = True
        if not (rec or det):
            _log.warning("LEGERE_INT8=1 sin artefactos *_int8.onnx en %s; las "
                         "sesiones buscarán la variante junto a cada FP32", carpeta)
    else:
        # Sin opt-in NO se activa solo, ni con VNNI y artefactos a la vista
        # (la combinación que antes lo encendía es justo la refutada). Si la
        # capacidad está disponible se delata en el log, nada de magia muda.
        # La razón solo alimenta la línea de log INFO; el VNNI cuesta ~2 s de py-cpuinfo
        # (subproceso) y solo se consulta si esa línea se va a emitir.
        if not _log.isEnabledFor(logging.INFO):
            return None
        return "int8=no(opt-in)" if (rec or det) and hw.get("vnni") else None
    perfil.rec_int8 = str(rec) if rec else None
    perfil.det_int8 = str(det) if det else None
    partes = [n for n, r in (("rec", rec), ("det", det)) if r]
    return f"int8=si({'+'.join(partes) or 'hermana'})"


def _resolver_beam(perfil: Perfil) -> str | None:
    """Sube ``beam`` a "dudosas" si la medición lo respalda Y el entorno puede.

    Política medida con GT (RESULTADOS-FASE0 §12.1, cifras vigentes allí):
    "dudosas" + LM no empeora ninguna variante (techo ínfimo) y
    tiende a mejorar `fuerte` (n.s. tras corregir el bug de decodificación),
    a decenas de ms/pág amortizados — entra como mejora-sin-daño que además
    habilita hotwords y rescate. Sin LM el
    default se queda "off" porque "dudosas sin LM" es una config SIN MEDIR en
    el corpus: NO reproduce al greedy en las dudosas reales (diverge — suma de
    alineaciones + poda) y tiene costo real, así que no se activa
    sin datos; sin pyctcdecode ni siquiera importa: el default solo se activa
    con AMBOS presentes, como el INT8 (VNNI + artefacto). "Hay LM" significa
    OPT-IN del usuario: ``perfil.lm_ruta`` puesto por ``Legere(dominio=...)``
    o por el override ``lm_ruta=``, o ``LEGERE_LM`` con una ruta (``0`` lo
    apaga y entonces NO hay default que subir: "dudosas sin LM" no se activa
    sola). El núcleo jamás resuelve un LM por su cuenta — pureza de dominio.
    ``find_spec`` y no un import: sondear no debe cargar el paquete.
    "siempre" quedó refutado (empeora fuerte y media+fuerte con
    significancia). Override: ``Legere(beam=...)`` / ``LEGERE_BEAM``.
    """
    if perfil.beam != "off":
        return None                      # ya activado por tabla/override previo
    lm_entorno = (os.environ.get("LEGERE_LM") or "").strip()
    if lm_entorno == "0":
        return None                      # LM apagado por entorno: sin default
    if not lm_entorno and perfil.lm_ruta is None:
        return None                      # sin LM por ninguna vía: beam off
    import importlib.util                # barato; solo aquí
    if importlib.util.find_spec("pyctcdecode") is None:
        return None
    perfil.beam = "dudosas"
    return "beam=dudosas(lm)"


def _aplicar_entorno(perfil: Perfil) -> list[str]:
    """Pisa campos con LEGERE_*; devuelve descripciones de lo aplicado (para el log)."""
    aplicados: list[str] = []
    for variable, campo in _ENTORNO.items():
        crudo = os.environ.get(variable)
        if crudo is None or crudo.strip() == "":
            continue
        minimo = 0 if variable in _ENTORNO_ADMITE_CERO else 1
        try:
            valor = int(crudo)
            if valor < minimo:
                raise ValueError(f"debe ser >= {minimo}")
        except ValueError as exc:
            _log.warning("%s=%r ignorada (%s)", variable, crudo, exc)
            continue
        setattr(perfil, campo, valor)
        aplicados.append(f"{variable}={valor}")
    for variable, campo in _BOOL_ENTORNO.items():
        valor = _entorno.opcional(variable)
        if valor is None:
            continue
        setattr(perfil, campo, valor)
        if variable == "LEGERE_ARENA" and not valor:
            perfil.arena_rec = False        # RAM plana de verdad; LEGERE_ARENA_REC=1 lo reabre
        aplicados.append(f"{variable}={'si' if valor else 'no'}")
    for variable, (campo, validos) in _STR_ENTORNO.items():
        crudo = os.environ.get(variable)
        if crudo is None or crudo.strip() == "":
            continue
        valor = crudo.strip()
        validos = validos() if callable(validos) else validos
        if valor not in validos:
            _log.warning("%s=%r ignorada (válidos: %s)",
                         variable, crudo, sorted(validos))
            continue
        setattr(perfil, campo, valor)
        aplicados.append(f"{variable}={valor}")
    return aplicados


def resolver_perfil(nombre: str = "auto", hw: dict | None = None,
                    modelos_dir: str | os.PathLike | None = None) -> Perfil:
    """Resuelve ``nombre`` ("auto"/"minimo"/"equilibrado"/"maximo") a un Perfil concreto.

    Con ``hw=None`` detecta el hardware real. ``modelos_dir`` indica dónde buscar
    los artefactos INT8 (None = $LEGERE_MODELOS, ./modelos o junto al paquete).
    ``Perfil.nombre`` lleva el nombre del perfil base efectivo (p. ej. "maximo"
    aunque se pidiera "auto"); la línea de log INFO deja constancia de lo
    detectado y lo decidido — nada de magia silenciosa.
    """
    from legereocr._ingles import nombre_perfil_es    # "balanced" -> "equilibrado" (API en inglés)
    nombre = nombre_perfil_es(nombre)
    if hw is None:
        hw = detectar_hardware()
    base = _elegir_base(hw) if nombre == "auto" else nombre
    perfil = _construir(base, hw)
    razon_int8 = _resolver_int8(perfil, hw, modelos_dir)
    # lm_ruta/lm_unigramas NO se resuelven aquí: quedan None (pureza de
    # dominio — ver docstring). _resolver_beam solo puede activarse en esta
    # llamada por la vía LEGERE_LM; las vías dominio=/lm_ruta= lo re-evalúan
    # en Legere.__init__ tras aplicar overrides y dominio.
    razon_beam = _resolver_beam(perfil)
    aplicados = _aplicar_entorno(perfil)
    if perfil.motor in ("propio", "pagina"):    # opt-in: falla aquí, no página por página
        from legereocr.motores import extension_nativa
        if not extension_nativa.disponible():
            raise RuntimeError(
                f"LEGERE_MOTOR={perfil.motor} requiere el módulo 'tesela' (extensión de Tesela): "
                "instálelo con pip install tesela, o use LEGERE_MOTOR=auto|ort|openvino")
    for razon in (razon_int8, razon_beam):
        if razon:
            aplicados.append(razon)
    # El VNNI (py-cpuinfo lanza un subproceso, ~1.5-2.4 s) solo se lee si la línea se va a emitir.
    if _log.isEnabledFor(logging.INFO):
        if nombre == "auto":
            _log.info(explicar_auto(hw, base))
        _log.info(
            "%s: %d hilos, %dMB libres, VNNI=%s, %s+%s, %d workers x %d hilos%s",
            nombre if nombre == base else f"{nombre}->{base}",
            hw["hilos_logicos"], hw["ram_disponible_mb"],
            "si" if hw.get("vnni") else "no",
            perfil.det_modelo, perfil.rec_modelo, perfil.workers, perfil.intra_op,
            f" [{', '.join(aplicados)}]" if aplicados else "",
        )
    return perfil

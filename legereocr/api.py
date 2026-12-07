"""Fachada Legere: punto de entrada de alto nivel (analizar, iterar, texto) que orquesta el pipeline completo.

Flujo por página (todo en píxeles de la imagen CORREGIDA, contrato de tipos.py):

1. ``ingesta.iterar_paginas`` entrega ``PaginaCruda`` (texto nativo o imagen BGR).
2. Página nativa → ``Pagina(origen_texto="nativo")`` con una ``Linea`` por línea
   de texto (caja ``(0,0,0,0)``), sin tocar ningún modelo ONNX.
3. Página imagen → orientación de página (rotar 90/180/270 si hace falta) →
   diagnóstico + corrección (deskew fino y recetas) → detección de cajas con
   lado adaptado al DPI efectivo (``_limite_deteccion``: nunca por debajo de
   ``perfil.det_dpi_min`` DPI) → reconocimiento CTC → volteo 180° VERIFICADO
   (textline_ori solo propone; decide la confianza del reconocedor en ambos
   sentidos) → beam selectivo con hotwords si el perfil lo activa
   (``Perfil.beam``/``LEGERE_BEAM``: re-decodifica las matrices CTC ya
   calculadas, greedy para todo lo demás) → filtro por confianza → re-OCR
   selectivo de dudosas a mayor resolución (``_reocr_dudosas``, ANTES de
   ordenar: las rescatadas entran al orden de lectura como cualquier buena;
   las relecturas pasan por el mismo beam) → orden de lectura → fusión.
   Las dudosas NO se descartan del ``Documento``: van al final con ``orden``
   continuando la numeración (su número queda en ``diagnostico["n_dudosas"]``);
   las salidas de texto plano (``texto()`` y ``salidas.layout_texto``) las
   EXCLUYEN — política única: el ruido bajo el umbral no contamina el texto.
4. Un error en una página produce una ``Pagina`` vacía con la clave ``error``
   en su diagnóstico; jamás tumba el documento. Los errores de ENTORNO no son
   errores de página: si faltan los modelos ONNX (instalación nueva sin
   descargar, ``modelos_dir`` mal apuntado) se lanza ``ModelosFaltantesError``
   en vez de devolver silenciosamente un documento vacío "exitoso".

Paralelismo: ``PoolPaginas(perfil.workers)`` mapea páginas a hilos conservando
el orden; las sesiones ONNX se cargan UNA vez (doble verificación con candado)
y se comparten entre hilos (``InferenceSession.run`` es thread-safe y libera el
GIL). ``iterar`` es streaming con la misma ventana: RAM plana.
"""

from __future__ import annotations
from . import _entorno

import contextvars
import logging
import math
import re
import os
import sys
import threading
import time
import weakref
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, fields, replace
from functools import partial
from pathlib import Path

import cv2
import numpy as np

# OJO: legereocr.dominios NO se importa a nivel de módulo — pureza de dominio:
# el núcleo solo lo carga (perezoso, dentro de __init__) si se pide dominio=.
from legereocr import __version__, blanco, ingesta, limites, post, pre
from legereocr.pre import rescate as rescate_pre
from legereocr.pre import deconvolucion as deconv_pre
from legereocr import calidad as _calidad
from legereocr import relaciones as capa_relacional
from legereocr.almacen_imagenes import AlmacenImagenes
from legereocr import codigos as _codigos
from legereocr import idioma_auto
from legereocr import recibo_auto
from legereocr import escalada_regiones as er
from legereocr import foliacion
from legereocr.ingesta import firmas
from legereocr.post import union_paginas
from legereocr.motores import Detector, Orientacion, Reconocedor


# ``legereocr.motores.descarga`` se importa PEREZOSO: si ``import legereocr`` lo cargara, ``python -m
# legereocr.motores.descarga`` avisaría con un RuntimeWarning de runpy. Estos envoltorios conservan los nombres
# del módulo (las pruebas y los consumidores los parchean aquí).
def _registro():
    from legereocr.motores.descarga import REGISTRO
    return REGISTRO


def _modelo_alterado_error():
    from legereocr.motores.descarga import ModeloAlteradoError
    return ModeloAlteradoError


def _errores_nativa_arranque():
    return _ERRORES_NATIVA_ARRANQUE + (_modelo_alterado_error(),)


def descargar(*args, **kwargs):
    from legereocr.motores.descarga import descargar as _f
    return _f(*args, **kwargs)


def descargar_reconocedor(*args, **kwargs):
    from legereocr.motores.descarga import descargar_reconocedor as _f
    return _f(*args, **kwargs)


def nombre_charset(*args, **kwargs):
    from legereocr.motores.descarga import nombre_charset as _f
    return _f(*args, **kwargs)


def ruta_modelo(*args, **kwargs):
    from legereocr.motores.descarga import ruta_modelo as _f
    return _f(*args, **kwargs)


def verificar_charset(*args, **kwargs):
    from legereocr.motores.descarga import verificar_charset as _f
    return _f(*args, **kwargs)


from legereocr.motores import lineas_curvas
from legereocr.pre import columnas
from legereocr.motores.giro import decidir_orientacion, detectar_reducido, giro_verificado_activo
from legereocr.motores.reconocimiento import (RECONOCEDORES_RTL, LineaRec, leer_charset,
                                              recortar_caja)
from legereocr.motores.vistas import releer_con_vistas, vistas_configuradas
from legereocr.motores.recorte import (MemoRecortes, ajustar_vertical, ajuste_vertical_activo,
                                       modo_invertido, normalizar_polaridad, partir_en_huecos, partir_en_reglas,
                                       partir_huecos_activo, reunir_activo, reunir_piezas,
                                       partir_reglas_activo)
from legereocr.paralelo import PoolPaginas
from legereocr.perfiles import (
    Perfil,
    _resolver_beam,
    candidatas_modelos,
    es_cjk,
    rec_para_idioma,
    sustituciones_idioma,
    resolver_dir_modelos,
    resolver_perfil,
)
from legereocr._ingles_api import LegereEn
from legereocr.lote import ResultadoLote
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

_log = logging.getLogger("legereocr.api")

# Umbral del clasificador textline_ori para PROPONER un volteo 180° (criterio
# RapidOCR cls_thresh=0.9). La decisión final NO es suya: en escaneos reales
# 6 de sus 8 propuestas con conf >= 0.9 eran falsas (negritas/mayúsculas
# derechas) y voltearlas destruía la línea (0.99 → 0.3 de confianza CTC).
UMBRAL_VOLTEO_LINEA = 0.9
# Recortes casi cuadrados (1-2 caracteres) no dan evidencia de orientación y el
# clasificador alucina ("de" boca abajo parece texto válido): solo se someten a
# textline_ori los recortes con texto suficiente.
RATIO_MINIMO_VOLTEO = 2.0
# El volteo solo se aplica si la lectura volteada SUPERA a la directa por este
# margen de confianza CTC. En los datos la separación es limpia (0.98-1.00 del
# sentido correcto frente a 0.24-0.49 del incorrecto): el margen solo desempata
# a favor de NO tocar la línea.
MARGEN_VOLTEO = 0.05
# Rescate de líneas que textline_ori no propuso (p. ej. texto de celda girado,
# letra suelta, p180 de 0.77-0.89): si la lectura directa es floja se prueba
# también volteada, pero aquí la lectura volteada debe además ser CONFIABLE por
# sí sola (piso absoluto): el sentido correcto da 0.98-1.00, la basura no.
# ``LEGERE_ORI_RESCATE=0`` lo apaga.
UMBRAL_RESCATE = 0.6
PISO_RESCATE = 0.85
RATIO_MINIMO_RESCATE = 1.2
# Techo de la confianza CTC (media de probabilidades; un rec cuantizado puede pasarse por ~1e-4): si la lectura
# directa ya está a MARGEN_VOLTEO de él, la volteada NO puede ganar y no se lee (exacto: mismo conjunto de volteadas).
TECHO_CONFIANZA = 1.001
# Rescate: una línea LARGA cuya probabilidad 180 (la de textline_ori, ya calculada) es baja no se relee volteada.
# En los bancos (474 candidatas) las 17 rescatadas eran tokens de 1-4 caracteres (ratio < 5) o líneas con p180 >= 0.54;
# benchmark/RESULTADOS-RELECTURA.md. ``LEGERE_RESCATE_FILTRO=0`` lo apaga.
RESCATE_RATIO_LARGA = 8.0
RESCATE_P180_MIN = 0.25

# --- Re-OCR selectivo de dudosas ---
# Margen del recorte como fracción del ALTO de la caja (escala del glifo, no
# del ancho: en líneas largas un margen proporcional al ancho arrastraría
# palabras vecinas al recorte y contaminaría la relectura). Es la palanca real
# del rescate: recupera trazos que la caja cortó. Reproducible con el modelo
# real en test_reocr_rescata_linea_con_caja_apretada (caja sintética que
# amputa ascendentes: 'zuzb0000u9z6' a 0.87 → los dígitos correctos a 0.99);
# en la corrida de validación interna los rescates reales fueron más modestos
# (tokens cortos de fotocopias degradadas que cruzan el umbral a 0.52-0.59).
# El precio es que el glifo queda más chico tras normalizar a alto 48 — por
# eso la relectura puede salir PEOR y solo entra si pasa el criterio de abajo.
REOCR_MARGEN = 0.15
# Factor de ampliación Lanczos del recorte antes de re-reconocer (mejor
# interpolación que el resize lineal directo del reconocedor; medido como
# neutro-a-positivo, nunca la palanca principal).
REOCR_ESCALA = 2.0
# La relectura solo sustituye a la original si gana por este margen de
# confianza CTC O si cruza el umbral del perfil (rescate). Como toda dudosa
# candidata lo es por confianza (el filtro de texto trivial no llega aquí),
# ambos criterios implican confianza estrictamente mayor: el re-OCR jamás
# baja la confianza de una línea.
REOCR_GANANCIA_MIN = 0.08
# Topes anti-explosión por página: máx absoluto de relecturas y fracción
# máxima sobre el total de líneas de la página — manda el MENOR.
REOCR_MAX_LINEAS = 25
REOCR_MAX_FRACCION = 0.30
# Una dudosa sin al menos este nº de caracteres alfanuméricos no se reintenta
# (motas, plecas y bordes de tabla no mejoran con resolución). El MISMO mínimo
# se exige al texto releído antes de sustituir: una relectura de puros
# símbolos jamás se promueve a la capa confiable.
REOCR_MIN_ALFANUM = 2
# Contadores de diagnóstico siempre presentes en páginas OCR (con re-OCR
# apagado quedan en 0: el consumidor no ramifica por existencia de claves).
_REOCR_CEROS = {"n_reocr_intentadas": 0, "n_reocr_mejoradas": 0,
                "n_reocr_rescatadas": 0}

# --- Escalafón de página entera ---
# Si tras el pipeline completo la página queda con MÁS de esta proporción de
# líneas flojas (confianza < post.UMBRAL_CONF_BAJA, la señal que delata
# fotocopias degradadas aunque la media engañe) se reintenta UNA sola vez la
# página entera con la receta agresiva (``pre.corregir(nivel=2)``) y re-OCR
# completo, y se conserva el MEJOR resultado (más líneas buenas; empate →
# mayor confianza media). Calibrado en fase 0: las fotocopias con
# fechas/cifras mal leídas rondan 0.43; una página sana queda muy por debajo.
NIVEL2_PROP_CONF_BAJA = 0.35
# Presupuesto: el reintento duplica el costo de la página, así que solo se
# paga si la primera pasada (orientación+pre+OCR) tardó menos que esto.
# Compuerta de COSTO del nivel 2 y del rescate: por TRABAJO (líneas leídas en la primera pasada), no por reloj, para que
# la misma página dé la misma salida con la máquina cargada o quieta. El rec domina el costo (r=0.96 con las líneas en
# GT 172 + gigantes; los MPx de entrada quedan acotados por la ingesta). Referencia en equipo quieto: ~0.4 s + ~0.03 s
# por línea, así que 450 líneas ≈ 15 s (el plazo de reloj que esto reemplaza) y 900 ≈ 30 s. 0 = sin tope.
NIVEL2_LINEAS_MAX = 450
RESCATE_LINEAS_MAX = 900      # el rescate lee hasta 5 recetas más: no se intenta si la primera pasada ya fue tan grande
# Red de seguridad por reloj, MUY alta: solo corta casos patológicos (8x de carga sobre el tope de trabajo).
NIVEL2_TIEMPO_MAX_S = 120.0
RESCATE_TIEMPO_MAX_S = 240.0
DECONV_LINEAS_MAX = 900       # la deconvolución lee de nuevo la página: no se intenta si la primera pasada ya fue tan grande

# --- Decodificación beam + hotwords ---
# Modos del campo Perfil.beam y de LEGERE_BEAM: "off" deja el greedy intacto;
# "dudosas" re-decodifica con beam SOLO las líneas bajo el umbral de confianza
# del perfil (y las relecturas del re-OCR); "siempre" todas las líneas; "texto" las líneas sin dígitos.
# Default puro "off"; sube a "dudosas" SOLO con un LM opt-in + pyctcdecode
# (perfiles._resolver_beam, decisión medida + auditoría de pureza).
_BEAM_MODOS = ("off", "dudosas", "siempre", "texto")
# Contadores del diagnóstico de página, presentes SOLO con beam activo (mismo
# patrón que "escala_carga"/"pre_desactivado": la clave delata la condición).
_BEAM_CEROS = {"n_beam_decodificadas": 0, "n_beam_cambiadas": 0}

# Lado máximo absoluto de la detección adaptativa (coste de RAM/tiempo del
# tensor NCHW; solo lo alcanzan páginas enormes tipo plano).
DET_LADO_TECHO = 2560
# Si el DPI de la página es desconocido se asume tamaño A4: lado largo en
# pulgadas para convertir det_dpi_min a píxeles (11.69" * 150 dpi ≈ 1754 px).
_LADO_A4_PULGADAS = 11.69



class ModelosFaltantesError(FileNotFoundError):
    """Faltan los modelos ONNX (o el perfil pide una clave de modelo desconocida).

    Es un error de entorno/configuración, determinista para TODO el documento:
    se propaga desde ``analizar``/``iterar``/``texto`` en lugar de degradarse a
    N páginas vacías con ``diagnostico["error"]`` (eso sería pérdida de datos
    silenciosa en cualquier instalación sin modelos descargados).
    """


class LegereCerradoError(RuntimeError):
    """La instancia ya se cerró (``cerrar()``), también con páginas en vuelo.

    Error de entorno, no de página: se propaga desde ``analizar``/``iterar``/
    ``texto`` en vez de degradarse a páginas-error dentro de un documento
    «exitoso», y las cargas perezosas lo lanzan para no resucitar modelos
    sobre una instancia cerrada (RAM que ya nadie soltaría).
    """


# Nombres en inglés: los MISMOS objetos clase (``except`` vale con cualquiera de los dos).
MissingModelsError = ModelosFaltantesError
LegereClosedError = LegereCerradoError

# Errores de entorno, deterministas para todo el documento: se propagan.
_ERRORES_ENTORNO = (ModelosFaltantesError, ImportError, LegereCerradoError)


def _precarga_pedida(perfil) -> bool:
    """``LEGERE_PRECARGA=1`` la pide; sin fijar, apagada.

    Opt-in con todo motor: con ORT no ganó en cuatro tandas y, con OpenVINO, la versión corregida (arranca en la
    primera página con OCR, no al abrir) no reprodujo la ganancia con la máquina cargada. Falta medirla quieto.
    """
    return _entorno.booleano("LEGERE_PRECARGA", False)


def _soltar_tablas_de(id_perfil: int) -> None:
    """Suelta los extractores de tablas y la sesión de layout V3 cacheados con ese perfil (sin importar el módulo)."""
    mod_tablas = sys.modules.get("legereocr.tablas")
    if mod_tablas is not None:
        mod_tablas._soltar_extractores(id_perfil)
    mod_v3 = sys.modules.get("legereocr.motores.layout_v3")
    if mod_v3 is not None:
        mod_v3.soltar(id_perfil)


def _cerrar_fuente(crudas) -> None:
    """Cierra en el acto el iterador de páginas de la ingesta (si es un generador).

    Cierre determinista en el hilo del consumidor: no deja el cierre del
    documento en manos del gc (que corre en cualquier hilo y con candados
    tomados).
    """
    cerrar = getattr(crudas, "close", None)
    if cerrar is None:
        return
    try:
        cerrar()
    except Exception as exc:              # nunca enmascarar el error original
        _log.warning("cierre del iterador de páginas: %s", exc)


class _LegereNucleo:
    """Motor OCR de alto nivel: ``analizar`` (Documento), ``iterar`` (streaming) y ``texto``.

    ``perfil``: "auto" (según hardware), "minimo", "equilibrado" o "maximo".
    ``modelos_dir``: carpeta con los ONNX descargados (``legereocr.motores.descarga``).
    Sin argumento se resuelve como el CLI: ``$LEGERE_MODELOS`` > ``./modelos`` >
    ``modelos/`` junto al paquete (``perfiles.resolver_dir_modelos``).
    ``dominio``: nombre de un paquete de dominio registrado ("es-legal") o
    ``None`` (default: motor PURO, sin léxico ni LM de ningún dominio). Es el
    ÚNICO punto por el que el conocimiento de un dominio entra al motor, y
    entra por las ranuras GENÉRICAS — no hay ramas de dominio en el pipeline:
    los ``hotwords()`` base del paquete se suman a los de la instancia y sus
    ``rutas_lm(modelos_dir)`` (si el paquete las exporta y los artefactos
    existen) llenan ``Perfil.lm_ruta``/``lm_unigramas`` — con lo que el
    default de ``beam`` sube a "dudosas" si además hay pyctcdecode (misma
    política que un ``lm_ruta`` explícito). Se valida contra el registro
    (fallar rápido ante un typo) y queda expuesto en ``.dominio`` para las
    capas que consumen el resto del paquete desde fuera (validadores,
    corrector —).
    ``hotwords``: palabras a favorecer en la decodificación beam de TODO
    documento de esta instancia (vocabulario del cliente: entidades, números
    de contrato); se COMBINAN con las de cada llamada (``analizar(...,
    hotwords=[...])``). Solo actúan con el beam activo (``beam`` distinto de
    "off" o ``LEGERE_BEAM``) — sin él se avisa y se ignoran.
    ``vlm``: URL de un servicio VLM local (``servicios/vlm``) o ``LEGERE_VLM``; vuelve a leer
    los renglones con campos críticos como segunda opinión (``consenso/vlm.py``). Opt-in:
    sin URL no hay red ni cambios; ``False`` lo apaga aunque exista la variable. Las
    discrepancias quedan en ``diagnostico["consenso_vlm"]``; no se quita texto.
    ``idioma``: código ISO 639-1 del documento (``None`` = español/latino por defecto,
    SIN cambios). Los idiomas de alfabeto latino usan el mismo ``rec_latin``; los demás
    (ko, ru, ar, hi, th, el, ta, te...) cargan su reconocedor oficial, que se descarga
    bajo demanda con SHA-256 fijado. Un idioma no soportado da ``ValueError`` con la lista
    (``legereocr.perfiles.IDIOMAS``; CER medido: ``benchmark/RESULTADOS-IDIOMAS.md``).
    ``firmas_visuales``: opt-in (o ``LEGERE_FIRMAS_VISUALES=1``); deja en
    ``pagina.diagnostico["firmas_visuales"]`` las figuras firma/sello, el texto de los sellos y, por cada
    rótulo de firma (``rotulos_firma`` más los genéricos, ``LEGERE_ROTULOS_FIRMA`` y los del dominio), si hay
    firma al lado: ``si|no|dudoso`` (``legereocr/firmado.py``).
    ``**overrides``: pisan campos del ``Perfil`` resuelto (``workers``, ``intra_op``,
    ``rec_batch``, ``det_limite_lado``, ``umbral_confianza``, ``reocr``,
    ``beam`` — "off"/"dudosas"/"siempre"/"texto" —, ``lm_ruta``/``lm_unigramas`` —
    KenLM propio —, ...). Lo explícito manda: un ``lm_ruta`` del usuario no se
    pisa con el del dominio y un ``beam`` pedido no se re-resuelve.

    Los modelos se cargan de forma perezosa (la primera página que necesita OCR)
    y una sola vez; un PDF 100 % nativo no toca ningún ONNX.
    """

    def __init__(self, perfil: str = "auto", modelos_dir: str | Path | None = None,
                 dominio: str | None = None, hotwords: list[str] | None = None,
                 vlm: str | bool | None = None, idioma: str | None = None, codigos: bool = False,
                 casillas: bool = False, sellos: bool = False, firmas_visuales: bool = False,
                 rotulos_firma: list[str] | None = None, **overrides):
        # modelos_dir entra a la resolución del perfil: la activación del INT8
        # (opt-in LEGERE_INT8=1; sin auto-activación por VNNI) debe buscar los
        # artefactos *_int8.onnx en la MISMA carpeta de la que este motor
        # cargará los modelos.
        self._modelos_explicito = modelos_dir is not None
        self._det_explicito = ("det_modelo" in overrides
                               or bool(os.environ.get("LEGERE_DET_MODELO", "").strip()))
        modelos_dir = resolver_dir_modelos(modelos_dir)
        self._perfil = resolver_perfil(perfil, modelos_dir=modelos_dir)
        self._idioma = idioma
        self._cjk = es_cjk(idioma)
        # Idioma automático por página (CJK): solo si no se pidió idioma ni reconocedor; el hijo se crea al primer disparo.
        self._auto_cjk = (idioma is None and "rec_modelo" not in overrides
                          and not os.environ.get("LEGERE_REC_MODELO", "").strip() and idioma_auto.activo())
        self._args_hijo = dict(perfil=perfil, modelos_dir=modelos_dir, vlm=vlm, codigos=codigos, casillas=casillas,
                               sellos=sellos, firmas_visuales=firmas_visuales, rotulos_firma=rotulos_firma,
                               **overrides)
        self._candado_hijo = threading.Lock()
        self._hijo_cjk: "Legere | None" = None
        # Recibos: la primera pasada con pinta de ticket se relee con un reconocedor de apoyo (``recibo_auto``).
        self._auto_recibo = (idioma is None and "rec_modelo" not in overrides
                             and not os.environ.get("LEGERE_REC_MODELO", "").strip() and recibo_auto.activo())
        self._hijo_recibo: "Legere | None" = None
        self._n_recibo_disparos = 0
        # Ruta directa: un ticket (por la geometría de la detección) se lee UNA vez con la configuración de recibo.
        self._auto_recibo_directo = (idioma is None and "rec_modelo" not in overrides
                                     and not os.environ.get("LEGERE_REC_MODELO", "").strip()
                                     and recibo_auto.directo_activo())
        self._n_recibo_directos = 0
        if idioma is not None:
            self._aplicar_idioma(idioma, dominio)
        self._aplicar_overrides(overrides)
        _verificar_lm_pedido(overrides)
        self._modelos_dir = Path(modelos_dir)
        if isinstance(hotwords, str):
            hotwords = [hotwords]
        self._hotwords = [str(h) for h in (hotwords or [])]
        # Consenso rec + VLM (opt-in): URL del servicio o LEGERE_VLM; sin URL no hay red ni imports.
        self._vlm = vlm
        # QR y códigos de barras (extra [codigos]); LEGERE_CODIGOS pisa al parámetro
        self._codigos = _codigos.codigos_activos(codigos)
        # casillas con estado (vacía/marcada/tachada) en diagnostico['casillas']; LEGERE_CASILLAS=1 también
        self._casillas = bool(casillas) or _entorno.booleano("LEGERE_CASILLAS", False)
        # sellos (texto en arco o recto) en diagnostico['sellos']; LEGERE_SELLOS=1 también
        self._sellos = bool(sellos) or _entorno.booleano("LEGERE_SELLOS", False)
        self._dominio = (self._declarar_dominio(dominio, overrides)
                         if dominio is not None else None)
        # «¿está firmado? ¿tiene sello?» como dato (opt-in); los rótulos del dominio entran por su ranura
        from legereocr import firmado as _firmado
        self._firmas_visuales = _firmado.firmas_visuales_activas(firmas_visuales)
        self._rotulos_firma = (_firmado.rotulos_efectivos(rotulos_firma, self._dominio)
                               if self._firmas_visuales else None)
        # Con un LM activo (dominio= o lm_ruta=) y sin beam pedido, el default
        # sube a "dudosas" (decisión medida); la vía LEGERE_LM ya la cubrió
        # resolver_perfil. Lo explícito manda: beam= en overrides no se toca.
        if "beam" not in overrides:
            _resolver_beam(self._perfil)
            # hotwords= explícitos sin LM: beam selectivo (solo dudosas). Medido
            # en el GT (media/fuerte): CER 0.02733→0.02733 / 0.12266→0.12191, no
            # empeora. NO rescata lecturas erradas pero confiadas (eso exige
            # beam="siempre"); el aviso de _paginas_desde_crudas lo explica.
            if (hotwords and self._perfil.beam == "off"
                    and not (os.environ.get("LEGERE_BEAM") or "").strip()):
                from legereocr.motores.decodificacion import pyctcdecode_disponible
                if pyctcdecode_disponible():
                    self._perfil.beam = "dudosas"
        self._avisar_lm_sin_pyctcdecode()
        if self._perfil.beam not in _BEAM_MODOS:
            raise ValueError(f"beam debe ser uno de {_BEAM_MODOS}, "
                             f"no {self._perfil.beam!r}")
        # Presupuesto de hilos de OpenCV: una vez por instancia; global
        # del proceso, así que la última instancia construida manda.
        cv2.setNumThreads(self._perfil.cv2_hilos)
        self._pool = PoolPaginas(self._perfil.workers)
        # Opt-in: más hilos de OpenCV cuando hay UNA sola página en vuelo (en lote compiten con los workers).
        try:
            self._pool.cv2_hilos_solo = _entorno.entero("LEGERE_CV2_HILOS_SOLO", 0, minimo=0)
        except ValueError:
            self._pool.cv2_hilos_solo = 0
        self._pool.cv2_hilos_base = self._perfil.cv2_hilos
        self._candado_motores = threading.Lock()
        self._motores: tuple[Detector, Reconocedor, Orientacion] | None = None
        self._rec_jpeg: Reconocedor | None | bool = None    # rec medium de la lectura escalonada en páginas bloqueadas (False = no disponible)
        self._candado_escalada = threading.Lock()
        self._det_escalada = None   # (Detector, Perfil) de la escalada selectiva (carga perezosa)
        self._escalada_sin_modelo = False   # det_server no se pudo obtener: la escalada se salta (un aviso)
        self._candado_beam = threading.Lock()
        self._beam_dec = None    # DecodificadorBeam compartido (carga perezosa)
        self._aviso_beam_sin_paquete = False
        self._aviso_idioma_auto = False
        self._aviso_recibo_auto = False
        self._sin_pre = False            # el hijo de tickets lee la página SIN el preprocesado (ver recibo_auto)
        self._n_idioma_disparos = 0      # páginas donde disparó la compuerta del idioma automático (para medir)
        self._candado_orden = threading.Lock()
        self._candado_nativa = threading.Lock()
        self._pagina_nat = None           # motores.pagina_nativa.PaginaNativa (LEGERE_MOTOR=pagina), perezoso
        self._respaldos_nativa: dict[str, int] = {}   # páginas que el motor nativo no leyó, por motivo (``_leer_nativa``)
        self._orden_red = None   # sesión PP-DocLayoutV3 (carga perezosa); False = no disponible
        self._candado_formulas = threading.Lock()
        self._formulas = None    # ExtractorFormulas (carga perezosa)
        self._candado_graficos = threading.Lock()
        self._lector_graficos = None     # LectorModelo de gráficos (PP-Chart2Table; opt-in, carga perezosa)
        self._cerrado = False
        self._precarga: list[threading.Thread] = []   # hilos de precarga de sesiones (arranque en frío)
        self._precarga_lanzada = False
        self._candado_precarga = threading.Lock()
        # El extractor de tablas vive en el caché de legereocr.tablas por id del
        # perfil: cerrar() lo suelta y, si nunca se llama, este finalizador.
        weakref.finalize(self, _soltar_tablas_de, id(self._perfil))

    @staticmethod
    def mejorar(ruta: str | Path, salida: str | Path | None = None,
                paginas: slice | None = None, password: str | None = None) -> list:
        """Mejora de imagen SIN OCR: deskew fino + recetas del diagnóstico.

        No exige modelos ONNX (no rota 90/180/270: eso pide el clasificador de
        orientación). Si están, los jueces del preprocesado cargan detector y
        reconocedor en una caché del proceso que ``cerrar()`` no suelta (ver
        ``legereocr.mejora``). Una página limpia sale INTACTA.
        Con ``salida`` escribe un PDF (``.pdf``) o imágenes (varias páginas →
        ``nombre-001.ext``). Devuelve ``list[PaginaMejorada]`` (``.imagen``,
        ``.aplicado``, ``.intacta``, ``.diagnostico``).
        """
        from legereocr.mejora import mejorar as _mejorar

        return _mejorar(ruta, salida, paginas=paginas, password=password)

    @property
    def perfil(self) -> Perfil:
        """Perfil efectivo (resuelto + overrides), de solo lectura razonable."""
        return self._perfil

    @property
    def dominio(self) -> str | None:
        """Nombre canónico del paquete de dominio declarado, o ``None``.

        Lo que el dominio aporta al MOTOR (hotwords base, rutas del LM) ya se
        adoptó en ``__init__`` por las ranuras genéricas; el resto del paquete
        (validadores, corrector) se consume desde fuera del pipeline
        (``legereocr.dominios.obtener(ocr.dominio)``).
        """
        return self._dominio

    def _declarar_dominio(self, dominio: str, overrides: dict) -> str:
        """Adopta el paquete de dominio: nombre canónico + hotwords + rutas del LM.

        ÚNICO punto donde el núcleo toca ``legereocr.dominios`` — import
        perezoso: sin ``dominio=`` el paquete jamás se carga. ValueError
        inmediato si el nombre no está registrado ("es_legal" → "es-legal").
        Todo entra por las ranuras genéricas del motor: los ``hotwords()``
        base del paquete se SUMAN a los de la instancia (los del usuario
        primero) y ``rutas_lm(modelos_dir)`` llena ``lm_ruta``/``lm_unigramas``
        SOLO si el usuario no trajo un LM propio (override) y los artefactos
        existen — ambos exports son opcionales en el contrato del paquete
        (``dominios/__init__.py``): un dominio sin LM simplemente no aporta LM.
        """
        from legereocr import dominios   # perezoso: pureza del núcleo

        nombre = dominios.normalizar(dominio)
        paquete = dominios.obtener(nombre)
        base = getattr(paquete, "hotwords", None)
        if callable(base):
            self._hotwords += [str(h) for h in base()]
        rutas_lm = getattr(paquete, "rutas_lm", None)
        if callable(rutas_lm) and self._perfil.lm_ruta is None:
            lm, unigramas = rutas_lm(self._modelos_dir)
            if lm is not None:
                self._perfil.lm_ruta = str(lm)
                if "lm_unigramas" not in overrides:
                    self._perfil.lm_unigramas = (str(unigramas)
                                                 if unigramas else None)
        return nombre

    def _aplicar_idioma(self, idioma: str, dominio: str | None) -> None:
        """Elige el reconocedor del idioma; los latinos conservan ``rec_latin`` intacto."""
        rec = rec_para_idioma(idioma)
        if rec == "rec_latin":
            return
        if dominio is not None:
            raise ValueError(f"dominio={dominio!r} es de español/latino y no se combina con "
                             f"idioma={idioma!r} (reconocedor {rec})")
        self._perfil.rec_modelo = rec
        self._perfil.rec_int8 = None   # el INT8 resuelto era el del reconocedor latino

    @property
    def idioma(self) -> str | None:
        """Idioma pedido en el constructor (``None`` = por defecto)."""
        return self._idioma

    def _aplicar_overrides(self, overrides: dict) -> None:
        validos = {f.name for f in fields(Perfil)}
        for clave, valor in overrides.items():
            if clave not in validos:
                raise TypeError(f"override desconocido: {clave!r}. "
                                f"Campos del perfil: {sorted(validos)}")
            if clave in ("det_modelo", "rec_modelo"):
                # el INT8 resuelto era el del modelo por defecto, no el elegido
                # (la clave inválida se rechaza al cargar los motores, no aquí)
                setattr(self._perfil, "det_int8" if clave == "det_modelo" else "rec_int8", None)
            if clave == "umbral_confianza" and isinstance(valor, (float, np.floating)) and valor != valor:
                raise ValueError("umbral_confianza no puede ser NaN (descartaría todo el texto)")
            setattr(self._perfil, clave, valor)

    # --------------------------- ciclo de vida / cierre ---------------------------

    def cerrar(self) -> None:
        """Libera los recursos nativos de esta instancia: sesiones ONNX + pool de hilos.

        Idempotente (llamarlo dos veces no hace nada) y pensado para servicios
        de larga vida que crean instancias por configuración y quieren soltar la
        RAM nativa sin esperar al GC de Python:

        * **Sesiones ONNX**: se sueltan las referencias de los tres motores
          (det/rec/orientación) y del decodificador beam — sus
          ``InferenceSession`` quedan sin más dueños y el finalizador NATIVO de
          ORT corre, devolviendo el arena de memoria y los buffers del grafo.
          Cada motor además marca ``_cerrado``: una inferencia posterior por una
          referencia colgante levanta ``RuntimeError`` claro en vez de un crash
          nativo por usar una sesión liberada.
        * **Pool**: ``PoolPaginas`` no tiene hilos vivos entre llamadas (cada
          ``mapear`` abre y cierra su ``ThreadPoolExecutor`` con
          ``shutdown(wait, cancel_futures)``), pero se marca cerrado para que
          ``analizar``/``iterar``/``texto`` rechacen trabajo nuevo tras
          ``cerrar()`` con un error Python claro.
        * **Páginas en vuelo** (otro hilo iterando): las cargas perezosas
          miran ``_cerrado`` dentro de su candado y lanzan
          ``LegereCerradoError``, que el documento propaga como error de
          entorno (no resucitan modelos ni salen páginas-error silenciosas).

        Tras ``cerrar()`` la instancia NO se reutiliza: cualquier método que
        necesite OCR levanta ``RuntimeError``. El ``Perfil`` y la config quedan
        legibles (``.perfil``, ``.dominio``) — son datos inmutables, no recursos.
        """
        if self._cerrado:
            return
        # Orden: marcar cerrado ANTES de soltar, para que un hilo que entre en
        # paralelo a una página vea el flag y no relance la carga perezosa.
        self._cerrado = True
        # Con el candado: ninguna precarga arranca después de esta foto (mira _cerrado dentro de él).
        # Una carga en vuelo termina antes de soltar; si tarda más, el candado del motor la espera y
        # el chequeo dentro de ese candado impide que otra resucite una sesión ya soltada.
        with self._candado_precarga:
            hilos = list(self._precarga)
        for hilo in hilos:
            hilo.join(timeout=60)
        with self._candado_motores:
            motores = self._motores
            self._motores = None
        if motores is not None:
            for motor in motores:
                try:
                    motor._cerrar()
                except Exception as exc:           # nunca enmascarar el cierre
                    _log.warning("cierre de %s: %s",
                                 type(motor).__name__, exc)
        with self._candado_motores:
            rec_jpeg, self._rec_jpeg = self._rec_jpeg, False
        if rec_jpeg:
            try:
                rec_jpeg._cerrar()
            except Exception as exc:
                _log.warning("cierre del rec escalonado JPEG: %s", exc)
        with self._candado_hijo:
            hijo, self._hijo_cjk = self._hijo_cjk, None
            hijo_rec, self._hijo_recibo = self._hijo_recibo, None
            self._auto_cjk = False
            self._auto_recibo = False
            self._auto_recibo_directo = False
        if hijo is not None:
            hijo.cerrar()
        if hijo_rec is not None:
            hijo_rec.cerrar()
        with self._candado_escalada:
            det_esc = self._det_escalada
            self._det_escalada = None
        if det_esc is not None:
            try:
                det_esc[0]._cerrar()
            except Exception as exc:
                _log.warning("cierre del detector de escalada: %s", exc)
        with self._candado_beam:
            beam = self._beam_dec
            self._beam_dec = None
        if beam is not None:
            try:
                beam._cerrar()
            except Exception as exc:
                _log.warning("cierre del decodificador beam: %s", exc)
        with self._candado_orden:
            self._orden_red = None
        with self._candado_nativa:
            nativa, self._pagina_nat = self._pagina_nat, False
        if nativa:
            nativa.cerrar()
        with self._candado_formulas:
            self._formulas = None
        with self._candado_graficos:
            lector, self._lector_graficos = self._lector_graficos, None
        if lector is not None:
            lector.cerrar()
        _soltar_tablas_de(id(self._perfil))

    def _verificar_abierto(self) -> None:
        """Levanta ``LegereCerradoError`` (un ``RuntimeError``) si la instancia ya se cerró.

        Lo llaman las entradas públicas y, DENTRO de su candado, las cargas
        perezosas: un hilo con páginas en vuelo no reconstruye modelos tras
        ``cerrar()``.
        """
        if self._cerrado:
            raise LegereCerradoError(
                "Legere cerrado: esta instancia ya liberó sus sesiones ONNX con "
                "cerrar() (o al salir de su bloque 'with'). Crea una nueva "
                "instancia para procesar más documentos.")

    def __enter__(self) -> "Legere":
        """Soporte de ``with Legere(...) as ocr:`` — devuelve la propia instancia."""
        return self

    def __exit__(self, *exc) -> None:
        """Cierra la instancia al salir del bloque ``with`` (incluso ante excepción)."""
        self.cerrar()

    # ------------------------------- API pública -------------------------------

    def analizar(self, ruta: str | Path, paginas: slice | None = None,
                 password: str | None = None,
                 hotwords: list[str] | None = None,
                 relaciones: bool = True, tablas: bool = False,
                 formulas: bool = False, regiones: bool = False,
                 graficos: "bool | str" = False) -> Documento:
        """Procesa el documento completo y devuelve el ``Documento`` canónico.

        ``paginas``: slice 0-based opcional (p. ej. ``slice(0, 3)``).
        ``password``: contraseña de un PDF cifrado. Un archivo ilegible lanza
        ``IngestaError`` (un PDF cifrado sin contraseña válida, la subclase
        ``PdfCifradoError``); faltar los modelos ONNX lanza
        ``ModelosFaltantesError`` (error de entorno, no de página); una página
        rota produce una ``Pagina`` vacía con ``diagnostico["error"]``.
        ``hotwords``: palabras a favorecer en ESTE documento (número de
        contrato, entidad); se combinan con las de la instancia y solo actúan
        con el beam activo (``Perfil.beam`` o ``LEGERE_BEAM``).
        ``relaciones``: aplica la capa relacional tras el pipeline —
        rellena ``Pagina.bloques`` y ``Pagina.campos`` (geometría pura sobre
        las líneas confiables, costo ~ms por página). ``LEGERE_RELACIONES``
        pisa al parámetro en ambos sentidos (``0`` apaga, otro valor no vacío
        enciende). ``iterar`` no la aplica (streaming crudo):
        ``relaciones.extraer_pagina`` queda para quien la quiera por página.
        ``tablas``: extrae las tablas como registros (nivel 3, módulo
        ``legereocr.tablas``) de cada página OCR con su imagen corregida y las
        deja en ``pagina.tablas`` (atributo dinámico: el JSON canónico no
        cambia; ``salidas.markdown``/``estructura`` las renderizan). Default
        ``False``: cuesta inferencia extra y exige los modelos opcionales
        ``layout_s``/``tabla_slanet`` (sin ellos, ``ModelosFaltantesError``).
        ``LEGERE_TABLAS`` pisa al parámetro en ambos sentidos. Un fallo de
        extracción en UNA página no tumba el documento: queda en
        ``diagnostico["tablas_error"]``.
        ``formulas``: lee las fórmulas matemáticas (PP-FormulaNet vía
        ``legereocr.formulas``) y las deja en ``pagina.formulas`` (LaTeX + caja);
        el Markdown las emite como ``$$..$$``. Opt-in (cuesta ~1 s por fórmula y
        exige el modelo de ``python -m legereocr.formulas.modelo``; sin él,
        ``ModelosFaltantesError``). Sin regiones de fórmula en la página el
        reconocedor ni se carga. ``LEGERE_FORMULAS`` pisa al parámetro. Un fallo
        en una página queda en ``diagnostico["formulas_error"]``.
        ``regiones``: deja en ``pagina.regiones`` las regiones de PP-DocLayoutV3 (clase + caja) SIN extraer
        tablas; el Markdown arma un párrafo por región (OmniDocBench, prueba: texto 0.162 a 0.074, orden
        0.245 a 0.193). Cuesta una pasada de la red (~0.6 s/pág); sin el modelo se omite en silencio.
        ``LEGERE_MD_REGIONES=0`` lo apaga. Con ``tablas=True`` las regiones ya vienen (misma pasada).
        ``graficos``: lee los gráficos de BARRAS y SECTORES de la página como tabla (módulo ``legereocr.graficos``,
        ver docs/DISENO.md): las regiones ``chart`` del layout V3 se releen con una pasada de OCR sobre el recorte, se
        miden por color y geometría y se calibran con las marcas del eje; el resultado queda en
        ``pagina.graficos`` (lista de ``Grafico``; atributo dinámico, el JSON canónico no cambia). Opt-in, sin
        modelos nuevos pero con una pasada de OCR por gráfico (~0.5-2 s) y las regiones del layout V3 (sin
        ellas, ``pagina.graficos`` queda vacío). Un valor que no cuadra con lo medido sale dudoso y no entra en
        ``Grafico.tabla()``. ``LEGERE_GRAFICOS`` pisa al parámetro. Un fallo queda en
        ``diagnostico["graficos_error"]``.
        ``graficos="hibrido"`` (o ``LEGERE_GRAFICOS=hibrido``) añade PP-Chart2Table (ONNX Runtime, Apache-2.0) para
        lo que F2 no lee: líneas, tipos fuera de alcance y los gráficos donde F2 sale vacío o dudoso. Lo que sale del
        modelo lleva ``origen="modelo"`` y la mínima probabilidad de las fichas de cada número como confianza. Pide el
        modelo instalado (``python -m legereocr.graficos.c2t_modelo``, extra ``graficos-modelo``) y cuesta decenas de
        segundos por gráfico (tope ``LEGERE_GRAFICOS_SEGUNDOS``); sin él falla claro y rápido.
        """
        con_graficos = _graficos_modo(graficos)
        if con_graficos == "hibrido":
            self._verificar_graficos_modelo()
        con_formulas = _formulas_activas(formulas)
        if con_formulas:
            self._verificar_formulas()
        doc = Documento(
            paginas=list(self._procesar_documento(ruta, paginas, password,
                                                  hotwords,
                                                  tablas=_tablas_activas(tablas),
                                                  formulas=con_formulas, regiones=regiones,
                                                  graficos=con_graficos)),
            ruta=str(ruta), version_pipeline=__version__)
        _anotar_documento(doc, ruta, password)
        if _relaciones_activas(relaciones):
            capa_relacional.extraer(doc)
            self._aplicar_dominio_campos(doc)
        if _tablas_activas(tablas):
            # Aritmética ENTRE tablas (multi-lote: total = suma de grupos en
            # otra página). Anotación pura sobre las verificaciones; nunca lanza.
            from legereocr.tablas import aritmetica
            aritmetica.anotar_documento(doc)
        return doc

    def analizar_lote(self, rutas: Iterable[str | Path], paginas: slice | None = None,
                      password: str | None = None,
                      hotwords: list[str] | None = None,
                      relaciones: bool = True, tablas: bool = False) -> list["ResultadoLote"]:
        """Analiza VARIOS archivos repartiendo sus páginas en el pool de workers.

        Un documento de una página ocupa un solo worker, así que un bucle de
        ``analizar`` sobre muchas imágenes sueltas deja libres ``workers - 1``
        hilos; aquí las páginas de todos los archivos comparten el pool.
        Devuelve un ``ResultadoLote`` por ruta, EN EL ORDEN de ``rutas``, con
        ``documento`` (mismo contrato que ``analizar``) o ``error`` (archivo
        inexistente, formato no soportado, corrupto o PDF cifrado): un archivo
        malo no tumba al resto. Los errores de entorno (``ModelosFaltantesError``)
        se propagan. ``paginas`` y ``password`` valen para todos los archivos.
        ``iterar_lote`` entrega cada resultado en cuanto su archivo termina.
        """
        return list(self.iterar_lote(rutas, paginas=paginas, password=password,
                                     hotwords=hotwords, relaciones=relaciones,
                                     tablas=tablas))

    def iterar_lote(self, rutas: Iterable[str | Path], paginas: slice | None = None,
                    password: str | None = None,
                    hotwords: list[str] | None = None,
                    relaciones: bool = True, tablas: bool = False) -> Iterator["ResultadoLote"]:
        """Versión en streaming de ``analizar_lote`` (un ``ResultadoLote`` por archivo, en orden)."""
        from legereocr.lote import iterar_lote

        return iterar_lote(self, rutas, paginas=paginas, password=password,
                           hotwords=hotwords, relaciones=relaciones, tablas=tablas)

    def iterar(self, ruta: str | Path, paginas: slice | None = None,
               password: str | None = None,
               hotwords: list[str] | None = None) -> Iterator[Pagina]:
        """Streaming de páginas en orden con RAM plana (ventana de ``workers``).

        Mismas excepciones que ``analizar`` (``IngestaError`` al crear el
        iterador, ``ModelosFaltantesError`` al consumirlo si hace falta OCR);
        mismo contrato de ``hotwords`` (se combinan con los de la instancia).
        """
        return self._procesar_documento(ruta, paginas, password, hotwords)

    def texto(self, ruta: str | Path, password: str | None = None,
              hotwords: list[str] | None = None) -> str:
        """Texto plano del documento: páginas en orden unidas por doble salto de línea.

        Excluye las líneas dudosas (bajo ``perfil.umbral_confianza``), igual
        que ``salidas.layout_texto``; siguen disponibles en ``Pagina.lineas``.
        ``password``: contraseña de un PDF cifrado. Mismas excepciones que
        ``analizar``: sin modelos ONNX no devuelve ``""`` en silencio, lanza
        ``ModelosFaltantesError``. Con ``LEGERE_MAX_SEGUNDOS`` vencido el texto es
        PARCIAL (aviso en el log); quien necesite saberlo usa ``iterar`` o ``analizar``.
        """
        return "\n\n".join(_texto_pagina(pagina)
                           for pagina in self.iterar(ruta, password=password,
                                                     hotwords=hotwords))

    def pdf_buscable(self, ruta: str | Path, salida: str | Path,
                     modo: str = "fiel", mrc_lite: bool = False,
                     pdfa: bool = False, password: str | None = None,
                     hotwords: list[str] | None = None,
                     indice: bool | None = None, conservar_cifrado: bool = True,
                     indice_layout: bool | None = None) -> Documento:
        """Analiza ``ruta`` y escribe el PDF buscable en ``salida``, en un pase.

        ``password`` abre un origen cifrado; con ``conservar_cifrado`` (por defecto) la salida sale
        cifrada como el origen (ver ``salidas.pdf_buscable``). La copia en claro se pide explícitamente.

        ``indice`` (por defecto activo; ``LEGERE_PDF_INDICE=0`` lo apaga): marcadores jerárquicos con los
        títulos del documento y metadatos básicos que falten (título, productor, idioma).

        ``indice_layout`` (por defecto apagado; ``LEGERE_PDF_INDICE_LAYOUT=1`` lo enciende): corre la red de
        layout PP-DocLayoutV3 en cada página para que el índice use los mismos bloques y la misma escala de
        títulos que el Markdown (encuentra muchos más títulos y con mejor nivel) a costa de tiempo
        (+~1.5 s/pág medido). Sin los modelos de layout avisa y el índice queda como sin la opción.

        ``modo="fiel"`` (default): píxeles del original intactos + capa de
        texto invisible (``salidas.pdf_buscable``). ``modo="presentable"``:
        cada página OCR se reconstruye desde la imagen CORREGIDA del pipeline
        (orientada, enderezada, limpia) y el texto invisible vive en ese
        espacio — orquestación de UN solo pase y RAM plana: cada imagen
        corregida se comprime al vuelo según sale del pool, jamás se acumulan
        bitmaps. ``mrc_lite`` (solo presentable) divide cada página en máscara
        de tinta 1-bit G4 + fondo JPEG agresivo; ``pdfa`` marca PDF/A-2B
        (OutputIntent sRGB + XMP — estructural; la conformidad plena se valida
        con veraPDF). Detalles y combinaciones inválidas: docstring de
        ``legereocr.salidas.pdf_buscable``.

        Devuelve el ``Documento`` analizado (mismo contrato que ``analizar``,
        sin capa relacional; mismas excepciones, más ``ValueError`` por
        opciones o rutas inválidas ANTES de pagar el OCR).
        """
        # import de NOMBRES del módulo: el atributo ``pdf_buscable`` del
        # paquete salidas es la función re-exportada, no el módulo
        from legereocr.salidas.pdf_buscable import (
            _comprobar_opciones,
            _es_misma_ruta,
            _rechazar_pdfa_cifrado,
            cifrado_del_origen,
            pdf_buscable as _escribir_fiel,
            pdf_buscable_presentable,
        )

        self._verificar_abierto()    # use-after-close: error claro antes del OCR
        _comprobar_opciones(modo, mrc_lite)
        from legereocr.salidas._destino import verificar_destino
        verificar_destino(Path(salida))                  # antes de pagar el OCR
        layout_indice = self._layout_para_indice(indice_layout, indice)
        es_pdf = Path(ruta).suffix.lower() == ".pdf"
        if ((modo == "presentable" or not es_pdf)
                and _es_misma_ruta(Path(ruta), Path(salida))):
            # el escritor también lo valida, pero aquí se rechaza ANTES de
            # pagar el OCR (en fiel-imagen la colisión se detectaría al final)
            raise ValueError(
                f"la salida '{salida}' es el origen y jamás se sobrescribe "
                "(solo se admite pisar el origen con modo fiel sobre un .pdf)")
        if pdfa and conservar_cifrado and es_pdf:
            # antes de pagar el OCR: PDF/A no admite cifrado
            _rechazar_pdfa_cifrado(cifrado_del_origen(ruta, password) is not None)
        if modo == "fiel":
            # un solo pase; solo las fotos aplanadas (no invertibles) conservan su
            # imagen: el texto de esas páginas no puede mapearse al original
            aplanadas: dict[int, np.ndarray] = {}
            doc = Documento(
                paginas=list(self._procesar_documento(
                    ruta, None, password, hotwords, aplanadas=aplanadas, regiones=layout_indice)),
                ruta=str(ruta), version_pipeline=__version__)
            _anotar_documento(doc, ruta, password, reescribe=True)
            _escribir_fiel(doc, ruta, salida, pdfa=pdfa, imagenes=aplanadas,
                           indice=indice, idioma=self._idioma, dominio=self._dominio,
                           password=password, conservar_cifrado=conservar_cifrado)
            return doc
        # presentable: el generador entrega (Pagina, imagen corregida) en orden
        # y registra cada Pagina al pasar — el Documento queda completo cuando
        # el escritor agota el stream. La validación de rutas del escritor
        # corre ANTES de consumir el primer par (el OCR es perezoso).
        presupuesto = limites.PresupuestoTiempo()
        crudas = ingesta.iterar_paginas(ruta, password=password)
        combinadas = self._combinar_hotwords(hotwords)
        procesar = partial(self._procesar_pagina, devolver_imagen=True,
                           hotwords=combinadas or None, vista=True)
        paginas: list[Pagina] = []

        def pares():
            resultados = self._pool.mapear(presupuesto.filtrar(crudas), _con_presupuesto(procesar, presupuesto))
            try:
                for resultado in resultados:
                    if isinstance(resultado, _ERRORES_ENTORNO):
                        try:
                            raise resultado      # error de entorno, no de página
                        finally:
                            resultado = None     # sin ciclo excepción → frame
                    if isinstance(resultado, Exception):
                        par = (_pagina_error(-1, resultado, {}), None)
                    else:
                        par = resultado
                    if layout_indice and par[1] is not None:
                        self._adjuntar_regiones(par[0], par[1], forzar=True)
                    paginas.append(par[0])
                    yield par
                if presupuesto.agotado:
                    marca = _pagina_tiempo_agotado(presupuesto)
                    paginas.append(marca)
                    yield marca, None          # se copia del origen, sin capa de texto
            finally:
                resultados.close()

        generador = pares()
        try:
            pdf_buscable_presentable(generador, ruta, salida,
                                     mrc_lite=mrc_lite, pdfa=pdfa, indice=indice,
                                     idioma=self._idioma, dominio=self._dominio,
                                     diagnostico=_firmas_de_origen(ruta, password, es_pdf),
                                     password=password, conservar_cifrado=conservar_cifrado)
        finally:
            # también si el escritor valida y lanza antes del primer par
            generador.close()
            _cerrar_fuente(crudas)
        return _anotar_documento(
            Documento(paginas=paginas, ruta=str(ruta), version_pipeline=__version__),
            ruta, password, reescribe=True)

    def pdf_transcrito(self, ruta: str | Path, salida: str | Path,
                       password: str | None = None,
                       hotwords: list[str] | None = None,
                       figuras: bool = True, indice: bool | None = None,
                       conservar_cifrado: bool = True) -> Documento:
        """Analiza ``ruta`` y escribe el PDF TRANSCRITO en ``salida``, en un pase.

        ``conservar_cifrado`` (por defecto): de un origen cifrado, la salida sale cifrada (AES-256, los
        permisos del origen; ``salidas.pdf_buscable.cifrado_del_origen``).

        ``indice``: marcadores y metadatos (ver ``pdf_buscable``).

        Reconstruye cada página como documento nacido digital: el texto real
        del OCR con fuente Helvetica base-14, los títulos relacionales en
        negrita, los bordes de las tablas del nivel 3 y —si ``figuras`` y los
        modelos de layout están— las figuras (fotos, gráficos, sellos/firmas,
        membretes) recortadas de la imagen corregida y reinsertadas en su sitio.

        Un solo pase de OCR conservando la imagen corregida por página (como el
        modo presentable): si los modelos opcionales de tablas/figuras no están,
        el transcrito sale igual (texto puro) sin reintentar el OCR. Devuelve el
        ``Documento`` analizado (con capa relacional, ``pagina.tablas`` y
        ``pagina.figuras`` adjuntos).
        """
        from legereocr.salidas._origen import comprobar_no_es_origen
        from legereocr.salidas.pdf_buscable import cifrado_del_origen
        from legereocr.salidas.pdf_transcrito import (
            pdf_transcrito as _escribir_transcrito)

        comprobar_no_es_origen(ruta, [salida])           # antes de pagar el OCR
        cifrado = cifrado_del_origen(ruta, password) if conservar_cifrado else None

        doc, imagenes = self._doc_e_imagenes(ruta, password, hotwords,
                                             con_figuras=figuras)
        with imagenes:
            _anotar_documento(doc, ruta, password, reescribe=True)
            _escribir_transcrito(doc, salida, imagenes=imagenes or None, indice=indice,
                                 idioma=self._idioma, dominio=self._dominio, cifrado=cifrado)
        return doc

    def svg(self, ruta: str | Path, salida: str | Path, modo: str = "calco_buscable",
            pdf: bool = False, password: str | None = None, hotwords: list[str] | None = None,
            tol: float = 0.1, ibp: int = 6, niveles: str = "rejilla", relleno: str = "medido",
            pre=None, calibrar_nivel: bool = False, ruido="off", reducir="off", precision: int = 2) -> Documento:
        """Analiza ``ruta`` y escribe una salida VECTORIAL (SVG, o PDF con ``pdf=True``): letras calcadas, no pegadas.

        ``modo``: ``calco`` (todo trazado), ``calco_buscable`` (trazado + capa de texto OCR invisible y seleccionable),
        ``mixto`` (texto OCR visible tipografiado + calco solo de lo que no es texto). ``tol``: tolerancia de la curva
        en px de la imagen (<= 0.1 para no deformar letras chicas). ``niveles``: de dónde sale el nivel papel/tinta
        (``global|rejilla|linea|palabra|mapa_linea``). ``relleno``: ``medido`` (color de la foto) o ``pura`` (tinta
        normalizada). ``pre``: preparación antes de calcar (``None``, ``"niveles"``, ``"rescate:<receta>"`` o un callable
        imagen -> imagen del mismo tamaño); ``"deconvolver"`` / ``"deconvolver:auto"`` deconvuelve con la PSF que elige el OCR
        (``pre.deconvolucion``; ``auto`` solo si la foto está borrosa). SVG con varias páginas: un archivo por página
        (``<salida>_p001.svg``...); los archivos quedan en ``doc.diagnostico['vectorial_archivos']`` y los avisos
        (topes de contornos, tiempo, tamaño) en ``pagina.diagnostico['vectorial']['avisos']``.

        Costo en fotos grandes con textura: ``ruido="auto"`` descarta las motas de tinta FUERA de las cajas del OCR (el
        texto no se toca) y endurece el campo allí; ``reducir="auto"`` (o ``"auto<N>"``, N = alto-x objetivo en px,
        12 por defecto) traza a menor resolución cuando la letra es grande (varias veces más rápido, algo menos fiel);
        ``precision`` = decimales de las coordenadas del SVG (2 | 1).

        Entrada hostil: topes ``LEGERE_SVG_MAX_CONTORNOS``/``_CURVAS``/``_SEGUNDOS``/``_BYTES``. Sin dependencias nuevas.
        """
        from legereocr.salidas._vectorial import comprobar_no_es_origen
        from legereocr.salidas.pdf_vectorial import pdf_vectorial as _escribir_pdf
        from legereocr.salidas.svg import svg as _escribir_svg

        # antes de pagar el OCR (los nombres numerados por página los vuelve a mirar el escritor)
        comprobar_no_es_origen(ruta, [salida])
        # el presupuesto del documento (LEGERE_MAX_SEGUNDOS) cubre también el calco: corre desde antes del OCR
        segundos = limites.max_segundos()
        plazo = time.monotonic() + segundos if segundos > 0 else None
        if isinstance(pre, str) and pre.split(":")[0] == "deconvolver":
            pre = deconv_pre.pre_deconvolver(self, modo="auto" if pre.endswith(":auto") else "1")
        doc, imagenes = self._doc_e_imagenes(ruta, password, hotwords, con_figuras=modo == "mixto",
                                             siempre_imagen=True, imagen_nativas=True)   # PDF nativo: su render es el calco
        with imagenes:
            _anotar_documento(doc, ruta, password, reescribe=True)
            opciones = dict(modo=modo, tol=tol, ibp=ibp, niveles=niveles, relleno=relleno, pre=pre,
                            calibrar_nivel=calibrar_nivel, plazo=plazo, ruido=ruido, reducir=reducir,
                            precision=precision)
            if pdf:
                _escribir_pdf(doc, salida, imagenes, **opciones)
                doc.diagnostico["vectorial_archivos"] = [str(salida)]
            else:
                doc.diagnostico["vectorial_archivos"] = [str(r) for r in _escribir_svg(doc, salida, imagenes, **opciones)]
        return doc

    def pdf_vectorial(self, ruta: str | Path, salida: str | Path, modo: str = "calco_buscable",
                      password: str | None = None, hotwords: list[str] | None = None,
                      tol: float = 0.1, ibp: int = 6, niveles: str = "rejilla", relleno: str = "medido",
                      pre=None, calibrar_nivel: bool = False, ruido="off", reducir="off",
                      precision: int = 2) -> Documento:
        """``svg(..., pdf=True)``: el mismo calco como PDF vectorial (una hoja por página)."""
        return self.svg(ruta, salida, modo=modo, pdf=True, password=password, hotwords=hotwords, tol=tol, ibp=ibp,
                        niveles=niveles, relleno=relleno, pre=pre, calibrar_nivel=calibrar_nivel, ruido=ruido,
                        reducir=reducir, precision=precision)

    def word(self, ruta: str | Path, salida: str | Path,
             password: str | None = None,
             hotwords: list[str] | None = None) -> Documento:
        """Analiza ``ruta`` y escribe un Word (.docx) EDITABLE en ``salida``.

        Reconstruye el documento como su Word original: el texto corrido como
        párrafos y los recuadros/tablas como TABLAS NATIVAS de Word (estructura
        de celdas derivada de las líneas reales), con las figuras como imagen.
        Mismo pase de OCR que ``pdf_transcrito``; necesita ``python-docx``
        (extra ``word``). Devuelve el ``Documento`` analizado.
        """
        from legereocr.salidas._origen import comprobar_no_es_origen
        from legereocr.salidas.word import documento_a_word

        comprobar_no_es_origen(ruta, [salida])           # antes de pagar el OCR
        doc, imagenes = self._doc_e_imagenes(ruta, password, hotwords,
                                             con_figuras=True, imagen_nativas=True)
        with imagenes:
            documento_a_word(doc, salida, imagenes or None,
                             modelos_dir=self._modelos_dir, perfil=self._perfil)
        return doc

    def segmentos(self, ruta: str | Path, password: str | None = None,
                  hotwords: list[str] | None = None) -> list:
        """Segmentos traducibles de ``ruta`` (gancho de traducción, SIN modelo): ``salidas.traduccion.Segmento``.

        Cada uno trae ``id`` estable, ``tipo``, ``texto``, ``caja`` y los tramos ``no_traducir`` (números,
        importes, fechas, códigos, correos, URLs); las tablas van por celda. El usuario traduce con lo que
        quiera y ``reinsertar`` arma las salidas con el layout. Mismo pase de OCR que ``word`` y
        ``pdf_transcrito``, así que los ids valen para ``reinsertar``.
        """
        from legereocr.salidas.traduccion import segmentos_traducibles

        doc, imagenes = self._doc_e_imagenes(ruta, password, hotwords, con_figuras=False)
        with imagenes:
            return segmentos_traducibles(doc)

    def reinsertar(self, ruta: str | Path, traducciones: dict[str, str], salida: str | Path,
                   formato: str | None = None, password: str | None = None,
                   hotwords: list[str] | None = None) -> Documento:
        """Analiza ``ruta``, pone ``traducciones`` ``{id: texto}`` y escribe la salida con el layout.

        ``formato``: ``md`` | ``json`` (estructura) | ``docx`` (Word) | ``pdf`` (transcrito); por defecto, el de
        la extensión de ``salida``. En el PDF transcrito la letra se reduce si el texto no cabe en su caja.
        Devuelve el ``Documento`` traducido; los avisos (tramo «no traducir» alterado, id desconocido...) van en
        ``documento.diagnostico["traduccion"]["avisos"]``.
        """
        from legereocr.salidas.traduccion import reinsertar as _reinsertar

        from legereocr.salidas._origen import comprobar_no_es_origen

        comprobar_no_es_origen(ruta, [salida])           # antes de pagar el OCR
        formato = self._formato_traduccion(salida, formato)
        doc, imagenes = self._doc_e_imagenes(ruta, password, hotwords, con_figuras=formato in ("docx", "pdf"),
                                             imagen_nativas=formato == "docx")
        with imagenes:
            nuevo = _reinsertar(doc, traducciones)
            self._escribir_traduccion(nuevo, salida, formato, imagenes)
        return nuevo

    @staticmethod
    def _formato_traduccion(salida: str | Path, formato: str | None) -> str:
        formato = (formato or Path(salida).suffix.lstrip(".")).lower()
        if formato not in ("md", "json", "docx", "pdf"):
            raise ValueError(f"formato {formato!r} no soportado; usa md, json, docx o pdf")
        return formato

    def _escribir_traduccion(self, nuevo: Documento, salida: str | Path, formato: str, imagenes) -> None:
        import json as _json

        from legereocr.salidas._origen import comprobar_no_es_origen

        comprobar_no_es_origen(nuevo.ruta, [salida])
        if formato == "md":
            from legereocr.salidas.markdown import markdown
            Path(salida).write_text(markdown(nuevo) + "\n", encoding="utf-8", newline="\n")
        elif formato == "json":
            from legereocr.salidas.estructura import estructura
            Path(salida).write_text(_json.dumps(estructura(nuevo), ensure_ascii=False, indent=1) + "\n",
                                    encoding="utf-8", newline="\n")
        elif formato == "docx":
            from legereocr.salidas.word import documento_a_word
            documento_a_word(nuevo, salida, imagenes or None, modelos_dir=self._modelos_dir, perfil=self._perfil)
        else:
            from legereocr.salidas.pdf_transcrito import pdf_transcrito as _escribir_transcrito
            _escribir_transcrito(nuevo, salida, imagenes=imagenes or None, idioma=self._idioma,
                                 dominio=self._dominio)

    def traducir(self, ruta: str | Path, a: str = "en", de: str | None = None, salida: str | Path | None = None,
                 formato: str | None = None, glosario: dict | str | None = None, precision: str = "int8",
                 beam: int = 4, password: str | None = None, hotwords: list[str] | None = None,
                 modelos_traduccion: str | Path | None = None) -> Documento:
        """OCR + traducción local + reinserción con el layout (extra ``traducir``; es<->en).

        Un solo pase de OCR: ``segmentos`` -> modelo Opus-MT tc-big en ONNX Runtime (sin torch) -> ``reinsertar``.
        ``a``: idioma de destino (``"en"`` o ``"es"``); ``de``: el de origen (por defecto, el contrario de ``a``).
        ``glosario``: ``{origen: destino}`` que se protege como las cifras. El del dominio NO entra solo (en texto
        legal paralelo real restó 4.7 chrF++): se pide con ``glosario="dominio"`` (o ``"domain"``) y exige
        ``dominio=``. Para combinarlos: ``{**es_legal.glosario_traduccion(de, a), **propio}``. ``precision``: ``"int8"`` o
        ``"fp32"``. ``salida``: md | json | docx | pdf (transcrito) por la extensión o ``formato``; sin ``salida``
        solo devuelve el ``Documento`` traducido. Lo que el modelo no pudo traducir sin alterar cifras queda con su
        texto original y se anota: ``documento.diagnostico["traduccion"]["motor"]`` trae el informe (segmentos
        traducidos, ids sin traducir por motivo, tokens, segundos) y ``["avisos"]`` los de la reinserción.
        ``modelos_traduccion``: raíz de modelos de traducción (``<raíz>/traduccion/<par>``; por defecto, la de
        modelos de esta instancia). ``import legereocr`` no carga el módulo de traducción: se importa aquí.
        """
        from legereocr.salidas.traduccion import reinsertar as _reinsertar
        from legereocr.salidas.traduccion import segmentos_traducibles
        from legereocr.traduccion import Traductor
        from legereocr import dominios
        from legereocr.traduccion.proteccion import Glosario

        a = a.lower()
        de = (de or ("es" if a == "en" else "en")).lower()
        if salida is not None:
            from legereocr.salidas._origen import comprobar_no_es_origen
            comprobar_no_es_origen(ruta, [salida])       # antes de pagar el OCR
        formato = self._formato_traduccion(salida, formato) if salida is not None else None
        if isinstance(glosario, str):
            if glosario.lower() not in ("dominio", "domain"):
                raise ValueError("glosario: un dict {origen: destino} o la palabra 'dominio' (el glosario del dominio)")
            ranura = getattr(dominios.obtener(self._dominio), "glosario_traduccion", None) if self._dominio else None
            if ranura is None:
                raise ValueError("glosario='dominio' pide un dominio con glosario de traducción (p. ej. dominio='es-legal')")
            glos = Glosario(ranura(de, a))
        else:
            glos = Glosario(glosario)
        modelos = Path(modelos_traduccion) if modelos_traduccion else self._modelos_dir
        # el traductor se construye ANTES del OCR: un modelo ausente o alterado falla sin pagar el análisis
        with Traductor(de, a, precision=precision, beam=beam, glosario=glos, modelos_dir=modelos) as traductor:
            doc, imagenes = self._doc_e_imagenes(ruta, password, hotwords, con_figuras=formato in ("docx", "pdf"),
                                                 imagen_nativas=formato == "docx")
            with imagenes:
                traducciones, informe = traductor.traducir_segmentos(segmentos_traducibles(doc))
                nuevo = _reinsertar(doc, traducciones)
                nuevo.diagnostico["traduccion"]["motor"] = {
                    "de": de, "a": a, "precision": precision, "beam": beam, "glosario": len(glos.entradas),
                    "segmentos": informe.segmentos, "traducidos": informe.traducidos,
                    "sin_traducir": informe.sin_traducir, "tokens_generados": informe.tokens_generados,
                    "segundos": round(informe.segundos, 2)}
                if informe.alertas:
                    nuevo.diagnostico["traduccion"]["motor"]["contenido_perdido"] = informe.alertas
                if salida is not None:
                    self._escribir_traduccion(nuevo, salida, formato, imagenes)
        return nuevo

    def excel(self, ruta: str | Path, salida: str | Path,
              password: str | None = None,
              hotwords: list[str] | None = None,
              pagina: int | None = None) -> Documento:
        """Analiza ``ruta`` y escribe un Excel (.xlsx) listo para DATOS en ``salida``.

        Una hoja por tabla (aplanada, encabezado inmovilizado con autofiltro, números, moneda,
        porcentajes y fechas tipados), más ``Índice``, ``Texto`` (orden de lectura) y ``Campos``.
        Mismas tablas que ``word`` (``tablas_doc``). Necesita ``openpyxl`` (extra ``excel``).
        ``pagina`` (1-based) deja solo esa página en el libro. Devuelve el ``Documento`` analizado.
        """
        from legereocr.salidas._origen import comprobar_no_es_origen
        from legereocr.salidas.excel import _openpyxl, documento_a_excel
        from legereocr.salidas.tablas_doc import tablas_de_pagina

        _openpyxl()                                      # sin el extra 'excel' falla ya, con la receta, antes del OCR
        comprobar_no_es_origen(ruta, [salida])           # antes de pagar el OCR
        doc, imagenes = self._doc_e_imagenes(ruta, password, hotwords,
                                             con_figuras=False, imagen_nativas=True)
        with imagenes:
            if pagina is not None:
                doc.paginas = [p for p in doc.paginas if p.indice == pagina - 1]
            tablas = {p.indice: tablas_de_pagina(p, imagenes.get(p.indice), sin_campos=True, con_pie=True)
                      for p in doc.paginas}
            documento_a_excel(doc, salida, tablas)
        return doc

    def partir_lote(self, ruta: str | Path, password: str | None = None, umbral: float | None = None,
                    paginas: slice | None = None):
        """Propone dónde partir un lote escaneado en sus documentos: ``segmentacion.PropuestaLote``.

        Cortes con puntaje y señales (foliación, hojas en blanco o con código, membrete, títulos, formato y papel,
        reglas del ``dominio=``) para REVISIÓN HUMANA: nunca parte ni escribe el original. La señal de códigos
        pide ``Legere(codigos=True)``. Ver ``legereocr.segmentacion`` y las variables de lote (LEGERE_LOTE_UMBRAL).
        """
        from legereocr import segmentacion
        return segmentacion.proponer_desde_archivo(self, ruta, password=password, umbral=umbral, paginas=paginas)

    def comparar(self, a, b, *, tablas: bool = False, password_a: str | None = None,
                 password_b: str | None = None):
        """Compara dos versiones de un documento: ``legereocr.comparar.Comparacion`` (qué cambió de ``a`` a ``b``).

        ``a``/``b``: ruta (PDF, imagen o JSON canónico) o ``Documento`` ya analizado. Devuelve texto agregado, quitado o
        modificado, cifras, párrafos movidos, páginas agregadas o quitadas y, con ``tablas=True``, filas y celdas,
        cada una con su ubicación en ambos lados, estado (``cambio``/``incierto``) y confianza. La diferencia de
        lectura del OCR no se reporta como cambio. Ver ``legereocr.comparar`` y ``LEGERE_COMPARAR_CONF``.
        """
        from legereocr import comparar as _cmp
        docs = [_cmp.documento_de(self, x, tablas, pw) for x, pw in ((a, password_a), (b, password_b))]
        tinta = None
        if all(isinstance(x, (str, os.PathLike)) and not str(x).lower().endswith(".json") for x in (a, b)):
            tinta = _cmp.TintaArchivos(a, b, password_a, password_b)     # mide la tinta de lo que el OCR no leyó
        return _cmp.comparar_documentos(docs[0], docs[1], tinta=tinta)

    @staticmethod
    def ubicar(documento: Documento, valor, tipo: str | None = None, umbral: float = 0.80):
        """Dónde está ``valor`` en un ``Documento`` ya analizado (o que no está): ``legereocr.anclaje.ubicar``.

        Devuelve un ``Anclaje`` (estado exacto/aproximado/ausente, páginas, líneas, palabras, cajas en px
        de la imagen corregida y en pt del PDF original, confianza del OCR). No usa modelos.
        """
        from legereocr import anclaje
        return anclaje.ubicar(documento, valor, tipo, umbral=umbral)

    @staticmethod
    def ubicar_lote(documento: Documento, extraccion: dict, umbral: float = 0.80):
        """``ubicar`` para cada valor de un JSON de extracción (clave → valor, anidado permitido)."""
        from legereocr import anclaje
        return anclaje.ubicar_lote(documento, extraccion, umbral=umbral)

    def anonimizar(self, ruta: str | Path, salida: str | Path | None = None, *, valores=(), anclajes=(),
                   cajas=(), detectores=(), modo: str = "fiel", mrc_lite: bool = False, pdfa: bool = False,
                   documento: Documento | None = None, password: str | None = None,
                   hotwords: list[str] | None = None, reocr: bool = True, exigir_verificacion: bool = True,
                   **opciones):
        """Anonimiza ``ruta`` de forma VERIFICABLE: ``legereocr.anonimizar`` (quema en píxeles, sin texto debajo).

        ``valores``/``anclajes`` (de ``ubicar``)/``cajas`` (px corregidos)/``detectores`` (opt-in; los del dominio
        declarado se suman) dicen qué ocultar. Con ``salida`` escribe un PDF NUEVO (``modo`` fiel o presentable,
        ``mrc_lite``, ``pdfa``) y lo verifica (``reocr``: además, OCR de la salida); con residuos no lo publica y
        lanza ``AnonimizacionError``. ``documento`` (solo fiel) evita repetir el OCR. Devuelve
        ``ResultadoAnonimizacion`` (``documento`` anonimizado para texto/JSON, ``informe`` sin valores).
        """
        from legereocr import anonimizar as anon
        return anon.anonimizar_con_legere(
            self, ruta, salida, valores=valores, anclajes=anclajes, cajas=cajas, detectores=detectores, modo=modo,
            mrc_lite=mrc_lite, pdfa=pdfa, documento=documento, password=password, hotwords=hotwords, reocr=reocr,
            exigir_verificacion=exigir_verificacion, **opciones)

    def manifiesto(self, origen: str | Path, salidas: Iterable[str | Path], destino: str | Path | None = None,
                   parametros: dict | None = None, rutas_absolutas: bool = False,
                   clave: bytes | None = None) -> Path:
        """Escribe el manifiesto de integridad (sha256 de origen y salidas, modelos, perfil): ``legereocr.manifiesto``.

        ``destino`` por defecto: ``<primera salida>.manifiesto.json``. Devuelve su ruta.
        """
        from legereocr import manifiesto
        return manifiesto.manifiesto_para(self, origen, salidas, parametros=parametros, destino=destino,
                                          rutas_absolutas=rutas_absolutas, clave=clave)

    def _doc_e_imagenes(self, ruta: str | Path, password: str | None,
                        hotwords: list[str] | None, con_figuras: bool,
                        imagen_nativas: bool = False, siempre_imagen: bool = False):
        """Un pase de OCR → ``(Documento, AlmacenImagenes)`` (imagen corregida por índice).

        Tronco común de ``pdf_transcrito`` y ``word``: conserva la imagen
        corregida por página (necesaria para detectar líneas/tablas y recortar
        figuras) y adjunta tablas, figuras (si ``con_figuras``) y la capa
        relacional. Sin los modelos opcionales sale texto puro sin reintentar.
        Las imágenes desbordan a disco pasado un presupuesto de RAM: el llamador
        cierra el almacén tras escribir.
        """
        import legereocr.tablas as mod_tablas

        self._verificar_abierto()
        usar_modelos = mod_tablas.modelos_disponibles(self._modelos_dir)
        presupuesto = limites.PresupuestoTiempo()
        crudas = ingesta.iterar_paginas(ruta, password=password)
        combinadas = self._combinar_hotwords(hotwords)
        procesar = partial(self._procesar_pagina, devolver_imagen=True,
                           hotwords=combinadas or None, imagen_nativas=imagen_nativas)
        paginas: list[Pagina] = []
        imagenes = AlmacenImagenes()
        try:
            try:
                self._consumir_con_imagenes(crudas, procesar, paginas, imagenes,
                                            usar_modelos, con_figuras, presupuesto, siempre_imagen)
            finally:
                _cerrar_fuente(crudas)
            doc = Documento(paginas=paginas, ruta=str(ruta),
                            version_pipeline=__version__)
            _anotar_documento(doc, ruta, password)
            if _relaciones_activas(True):
                capa_relacional.extraer(doc)                 # bloques → títulos negrita
                self._aplicar_dominio_campos(doc)
        except BaseException:
            # las imágenes de página (documentos de terceros) desbordadas a TMPDIR no esperan al recolector
            imagenes.cerrar()
            raise
        return doc, imagenes

    def _consumir_con_imagenes(self, crudas, procesar, paginas: list,
                               imagenes: AlmacenImagenes, usar_modelos: bool,
                               con_figuras: bool,
                               presupuesto: limites.PresupuestoTiempo | None = None,
                               siempre_imagen: bool = False) -> None:
        """Bucle de ``_doc_e_imagenes``: rellena ``paginas`` e ``imagenes``."""
        presupuesto = presupuesto if presupuesto is not None else limites.PresupuestoTiempo()
        resultados = self._pool.mapear(presupuesto.filtrar(crudas), _con_presupuesto(procesar, presupuesto))
        try:
            for resultado in resultados:
                if isinstance(resultado, _ERRORES_ENTORNO):
                    try:
                        raise resultado
                    finally:
                        resultado = None     # sin ciclo excepción → frame
                if isinstance(resultado, Exception):
                    paginas.append(_pagina_error(-1, resultado, {}))
                    continue
                pagina, imagen = resultado
                if imagen is not None and (usar_modelos or siempre_imagen):
                    if usar_modelos:
                        # bordes nivel 3; Word/Excel/PDF con S: V3 añade tablas que su maqueta pinta peor
                        # (arnés Word/Excel, grupo real: CER 0.130 -> 0.135, un registro 0 -> 0.026)
                        self._adjuntar_tablas(pagina, imagen, layout="s")
                        if con_figuras:
                            self._adjuntar_figuras(pagina, imagen)
                    imagenes[pagina.indice] = imagen     # líneas/tablas/figuras al render
                paginas.append(pagina)
            if presupuesto.agotado:
                paginas.append(_pagina_tiempo_agotado(presupuesto))
        finally:
            resultados.close()

    # ------------------------------ orquestación ------------------------------

    def _aplicar_dominio_campos(self, doc: Documento) -> None:
        """Con ``dominio=``: validadores y corrección de los ``campos`` (solo si validan)."""
        if self._dominio is None:
            return
        from legereocr import dominios   # perezoso: pureza del núcleo
        dominios.aplicar_a_documento(doc, self._dominio)

    def _combinar_hotwords(self, extra: list[str] | None) -> list[str]:
        """Hotwords de instancia + de llamada, sin vacíos ni duplicados (en orden)."""
        combinadas: list[str] = []
        if isinstance(extra, str):
            extra = [extra]
        for crudo in [*self._hotwords, *(extra or [])]:
            palabra = str(crudo).strip()
            if palabra and palabra not in combinadas:
                combinadas.append(palabra)
        return combinadas

    def _procesar_documento(self, ruta: str | Path, paginas: slice | None,
                            password: str | None = None,
                            hotwords: list[str] | None = None,
                            tablas: bool = False,
                            aplanadas: dict | None = None,
                            formulas: bool = False,
                            regiones: bool = False,
                            graficos: "bool | str" = False) -> Iterator[Pagina]:
        # use-after-close: error Python claro ANTES de tocar ingesta (eager,
        # como el resto de la validación de iterar()).
        self._verificar_abierto()
        # La ingesta valida AQUÍ (eager): archivo inexistente, extensión no
        # soportada o PDF cifrado/corrupto lanzan IngestaError/PdfCifradoError
        # al crear el iterador (contrato de iterar()), no al consumirlo.
        # El reloj del documento (LEGERE_MAX_SEGUNDOS) cuenta desde aquí: también la apertura.
        presupuesto = limites.PresupuestoTiempo()
        crudas = ingesta.iterar_paginas(ruta, paginas=paginas, password=password)
        return self._paginas_desde_crudas(crudas, self._combinar_hotwords(hotwords),
                                          tablas=tablas, aplanadas=aplanadas,
                                          formulas=formulas, regiones=regiones,
                                          graficos=graficos, presupuesto=presupuesto)

    def _precargar_sesiones(self) -> None:
        """Arranque en frío: crea YA, en hilos aparte, las sesiones que toda página OCR usa (det, rec y los
        dos clasificadores de orientación), solapadas entre sí y con el render/preprocesado de la página.

        La llama la PRIMERA página que necesita OCR (no la apertura del documento): un PDF 100 % nativo
        sigue sin tocar ningún ONNX. Una vez por instancia, nunca después de ``cerrar()`` (se decide con
        el candado que ``cerrar`` usa para esperar los hilos). Por defecto solo si el motor puede ser
        OpenVINO (compilar/importar domina su arranque: ahí se midió la ganancia); con ONNX Runtime no ganó
        y cuesta CPU, así que ``LEGERE_PRECARGA=1`` la fuerza y ``LEGERE_PRECARGA=0`` la apaga. Es la
        misma carga perezosa de siempre (mismos candados, mismo orden de comprobaciones) lanzada antes:
        el resultado no cambia, y un error se deja para la página, que lo reintenta y lo informa donde
        siempre (aquí solo queda en el log de depuración).
        """
        if self._precarga_lanzada:
            return
        with self._candado_precarga:
            if self._precarga_lanzada or self._cerrado:
                return
            self._precarga_lanzada = True
            if not _precarga_pedida(self._perfil):
                return
            try:                                   # la precarga nunca cambia lo que le pasa a la página
                detector, reconocedor, orientacion = self._asegurar_motores()
                cargas = (("rec", reconocedor._asegurar_sesion), ("det", detector._asegurar_sesion),
                          ("ori_pagina", orientacion._asegurar_pagina),
                          ("ori_linea", orientacion._asegurar_linea))
            except Exception as exc:               # noqa: BLE001  el error real lo da la página
                _log.debug("precarga omitida: %s: %s", type(exc).__name__, exc)
                return

            def _cargar(nombre, carga) -> None:
                try:
                    carga()
                except Exception as exc:           # noqa: BLE001  idem; también un cierre concurrente
                    _log.debug("precarga de %s fallida (la página reintenta): %s: %s",
                               nombre, type(exc).__name__, exc)
            for nombre, carga in cargas:
                hilo = threading.Thread(target=_cargar, args=(nombre, carga),
                                        name=f"legere-precarga-{nombre}", daemon=True)
                self._precarga.append(hilo)
                hilo.start()

    def _layout_para_indice(self, parametro: bool | None, indice: bool | None) -> bool:
        """¿Corre el layout para el índice del PDF? Apagado por omisión; sin modelos avisa y se apaga."""
        from legereocr.salidas.indice_pdf import indice_activo, layout_indice_activo

        if not (indice_activo(indice) and layout_indice_activo(parametro)):
            return False
        try:
            from legereocr.motores import layout_v3
            if layout_v3.obtener(self._modelos_dir, self._perfil).disponible():
                return True
        except Exception as exc:                                # noqa: BLE001  accesorio: nunca tumba el PDF
            _log.debug("layout del índice no disponible: %s", exc)
        _log.warning("índice con layout pedido pero faltan los modelos de layout (PP-DocLayoutV3): "
                     "el índice se arma sin layout")
        return False

    def _paginas_desde_crudas(self, crudas, hotwords: list[str] | None = None,
                              tablas: bool = False,
                              aplanadas: dict | None = None,
                              formulas: bool = False,
                              regiones: bool = False,
                              presupuesto: limites.PresupuestoTiempo | None = None,
                              graficos: "bool | str" = False) -> Iterator[Pagina]:
        """``aplanadas`` (dict, se rellena): guarda ``{indice: imagen}`` SOLO de las
        páginas de foto aplanada (``Transformacion.invertible`` falso); el resto libera
        su imagen al salir (RAM plana). Lo usa el PDF buscable fiel.

        ``presupuesto`` (``LEGERE_MAX_SEGUNDOS``): vencido, la fuente deja de entregar páginas,
        las que ya estaban en vuelo terminan y al final sale UNA página marca (la primera no
        procesada) con ``TiempoAgotadoError`` en ``diagnostico["error"]`` (``_pagina_tiempo_agotado``)."""
        if hotwords and _beam_modo(self._perfil) == "off":
            _log.warning("hotwords sin efecto: el beam está apagado (¿pyctcdecode "
                         "sin instalar, o beam=\"off\"/LEGERE_BEAM=0 explícito?). "
                         "Con beam=\"dudosas\" solo se re-decodifican las líneas "
                         "dudosas; para rescatar lecturas confiadas pero erradas "
                         "use beam=\"siempre\"")
        if tablas or formulas or regiones or graficos:
            # nivel 3 / fórmulas: conservar la imagen corregida por página para extraer
            # las tablas al vuelo (se libera en cuanto la página sale). Las
            # nativas con geometría también rinden su imagen: sus tablas se
            # extraen igual que en una escaneada.
            procesar = partial(self._procesar_pagina, devolver_imagen=True,
                               hotwords=hotwords or None, imagen_nativas=True)
        elif aplanadas is not None:
            procesar = partial(self._procesar_pagina, devolver_imagen=True,
                               hotwords=hotwords or None, nativa=True)
        elif hotwords:
            procesar = partial(self._procesar_pagina, hotwords=hotwords, nativa=True)
        else:
            procesar = partial(self._procesar_pagina, nativa=True)
        if presupuesto is None:
            presupuesto = limites.PresupuestoTiempo()
        resultados = self._pool.mapear(presupuesto.filtrar(crudas), _con_presupuesto(procesar, presupuesto))
        try:
            for resultado in resultados:
                if isinstance(resultado, _ERRORES_ENTORNO):
                    # Error de entorno determinista para todo el documento (modelos
                    # ausentes; beam pedido sin pyctcdecode instalado): se propaga
                    # (fallar rápido y claro) en vez de producir N páginas vacías
                    # "exitosas".
                    try:
                        raise resultado
                    finally:
                        resultado = None     # sin ciclo excepción → frame
                if isinstance(resultado, Exception):
                    # Inalcanzable salvo bug interno (_procesar_pagina captura todo);
                    # aun así una página jamás tumba el documento.
                    yield _pagina_error(-1, resultado, {})
                elif tablas or formulas or regiones or graficos:
                    pagina, imagen = resultado
                    if regiones and imagen is not None:
                        self._adjuntar_regiones(pagina, imagen, forzar=True)
                    if aplanadas is not None and imagen is not None and not pagina.transformacion.invertible:
                        aplanadas[pagina.indice] = imagen
                    if tablas and imagen is not None and (pagina.origen_texto != "nativo"
                                                          or self._modelos_tablas_presentes()):
                        # Una NATIVA sin los modelos opcionales degrada en silencio
                        # (contrato clásico: tablas=True nunca exigió modelos en
                        # nativas); una escaneada sin modelos sigue fallando claro.
                        self._adjuntar_tablas(pagina, imagen)
                        self._adjuntar_regiones(pagina, imagen)
                    if formulas and imagen is not None:
                        self._adjuntar_formulas(pagina, imagen)
                        if pagina.formulas and getattr(pagina, "regiones", None) is None:
                            # V3 ya corrió sobre esta página para hallar las fórmulas: sus regiones arman el
                            # Markdown (un párrafo por región); sin ellas el texto de la página pierde ~0.08 ED.
                            self._adjuntar_regiones(pagina, imagen, forzar=True)
                    if graficos and imagen is not None:
                        if graficos == "hibrido":
                            self._adjuntar_graficos(pagina, imagen, hibrido=True)
                        else:
                            self._adjuntar_graficos(pagina, imagen)
                    yield pagina      # la imagen corregida se libera aquí (RAM plana)
                elif aplanadas is not None:
                    pagina, imagen = resultado
                    if imagen is not None and not pagina.transformacion.invertible:
                        aplanadas[pagina.indice] = imagen
                    yield pagina
                else:
                    yield resultado
            if presupuesto.agotado:
                yield _pagina_tiempo_agotado(presupuesto)
        finally:
            # Cierre determinista de la fuente (también al abandonar el
            # iterador): el PDF no queda abierto hasta que pase el gc.
            resultados.close()
            _cerrar_fuente(crudas)

    def _extractor_formulas(self):
        """``ExtractorFormulas`` único por instancia (perezoso, con candado)."""
        # una sola lectura fuera del candado: cerrar() puede poner None entre el «is None» y el return
        valor = self._formulas
        if valor is None:
            with self._candado_formulas:
                if self._formulas is None:
                    self._verificar_abierto()
                    from legereocr.formulas import ExtractorFormulas

                    self._formulas = ExtractorFormulas(self._modelos_dir, perfil=self._perfil)
                valor = self._formulas
        self._verificar_abierto()
        return valor

    def _verificar_formulas(self) -> None:
        """Pedir fórmulas sin el modelo es un error de entorno: falla claro y rápido."""
        if not self._extractor_formulas().disponible():
            raise ModelosFaltantesError(
                "faltan los modelos de fórmulas (formulas=True / LEGERE_FORMULAS): "
                "python -m legereocr.formulas.modelo")

    def _adjuntar_formulas(self, pagina: Pagina, imagen: np.ndarray) -> None:
        """Rellena ``pagina.formulas`` (un fallo queda en ``diagnostico["formulas_error"]``)."""
        self._extractor_formulas().adjuntar(pagina, imagen)

    def _ocr_recorte_grafico(self, recorte: np.ndarray) -> list[Linea]:
        """OCR de los rótulos de un gráfico: recorte sin motas y ampliado, con el mismo núcleo que las páginas.
        Las cajas vuelven en píxeles del recorte recibido."""
        from legereocr.graficos.prep import preparar_ocr

        self._verificar_abierto()
        prep = preparar_ocr(recorte)
        ficha = _JPEG_BLOQUES.set(False)    # la bandera es del hilo: sin esto heredaría la de la última página leída en él
        try:
            intento = self._ocr_nucleo(prep.img, 0)
        finally:
            _JPEG_BLOQUES.reset(ficha)
        return [replace(ln, caja=prep.volver(ln.caja),
                        palabras=[replace(p, caja=prep.volver(p.caja)) for p in (ln.palabras or [])])
                for ln in intento.todas]

    def leer_grafico(self, imagen: "str | Path | np.ndarray", modelo: bool | None = None):
        """Lee UN gráfico de barras o de sectores (ruta de imagen o matriz BGR) y devuelve su ``Grafico``
        (tabla en ``.tabla()``; los valores dudosos no entran). La imagen ENTERA es el gráfico, sin layout.
        ``modelo=True`` (o ``LEGERE_GRAFICOS=hibrido`` con ``modelo=None``) usa el modo híbrido: F2 y, donde no
        basta (líneas, fuera de alcance, vacío o dudoso), PP-Chart2Table. Ver ``legereocr.graficos``."""
        from legereocr.graficos import leer_grafico

        if isinstance(imagen, (str, Path)):
            # el lector de la ingesta: tope de píxeles por la cabecera ANTES de decodificar (entrada hostil)
            from legereocr.ingesta.imagenes import leer_imagen

            img = leer_imagen(imagen)
        else:
            img = np.asarray(imagen)
            if img.ndim not in (2, 3) or img.size == 0 or (img.ndim == 3 and img.shape[2] not in (1, 3, 4)):
                raise ValueError(
                    f"leer_grafico: la imagen no es una matriz válida (forma {tuple(img.shape)}); se espera "
                    "alto x ancho (gris) o alto x ancho x 3/4 (BGR/BGRA), con alto y ancho mayores que 0")
            limites.verificar_pixeles(img.shape[1], img.shape[0], origen="gráfico")
            if img.ndim == 3 and img.shape[2] == 1:
                img = img[:, :, 0]
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.ndim == 3 and img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if modelo is None:
            modelo = _graficos_modo(False) == "hibrido"
        if modelo:
            self._verificar_graficos_modelo()
        lineas = self._ocr_recorte_grafico(img)
        if modelo:
            return self._leer_hibrido(img, lineas)
        return leer_grafico(img, lineas)

    def _lector_modelo_graficos(self):
        """``LectorModelo`` (PP-Chart2Table) único por instancia (perezoso, con candado)."""
        valor = self._lector_graficos
        if valor is None:
            with self._candado_graficos:
                if self._lector_graficos is None:
                    self._verificar_abierto()
                    from legereocr.graficos.c2t_modelo import ModeloGraficoError, carpeta_modelo
                    from legereocr.graficos.chart2table import LectorModelo

                    try:
                        self._lector_graficos = LectorModelo(carpeta_modelo(self._modelos_dir),
                                                             hilos=getattr(self._perfil, "intra_op", None))
                    except ModeloGraficoError as exc:
                        raise ModelosFaltantesError(str(exc)) from exc
                valor = self._lector_graficos
        self._verificar_abierto()
        return valor

    def _verificar_graficos_modelo(self) -> None:
        """Pedir el modo híbrido sin el modelo es un error de entorno: falla claro y rápido."""
        from legereocr.graficos.c2t_modelo import modelo_disponible

        if not modelo_disponible(self._modelos_dir):
            raise ModelosFaltantesError(
                "falta el modelo de gráficos (graficos=\"hibrido\" / LEGERE_GRAFICOS=hibrido): "
                "instale torch, transformers y safetensors (extra graficos-modelo) y ejecute python -m legereocr.graficos.c2t_modelo")

    def _leer_hibrido(self, img: np.ndarray, lineas, caja=None):
        from legereocr.graficos.hibrido import leer_hibrido

        return leer_hibrido(img, lineas, self._lector_modelo_graficos(), caja,
                            tope_segundos=_graficos_segundos(), regla=_graficos_regla())

    def _adjuntar_graficos(self, pagina: Pagina, imagen: np.ndarray, hibrido: bool = False) -> None:
        """Rellena ``pagina.graficos`` con un ``Grafico`` por región ``chart`` del layout V3 (un fallo queda en
        ``diagnostico["graficos_error"]``; sin el modelo de layout la lista queda vacía)."""
        pagina.graficos = []
        if pagina.diagnostico.get("en_blanco"):
            return
        from legereocr.graficos import CLASES_GRAFICO, CONF_REGION_MIN, leer_grafico
        from legereocr.motores import layout_v3

        try:
            v3 = layout_v3.obtener(self._modelos_dir, self._perfil)
            if not v3.disponible():
                return
            h, w = imagen.shape[:2]
            for r in v3.regiones(imagen):
                if r.clase not in CLASES_GRAFICO or r.confianza < CONF_REGION_MIN:
                    continue
                x0, y0 = max(0, int(r.caja[0])), max(0, int(r.caja[1]))
                x1, y1 = min(w, int(round(r.caja[2]))), min(h, int(round(r.caja[3])))
                if x1 - x0 < 40 or y1 - y0 < 40:
                    continue
                recorte = imagen[y0:y1, x0:x1]
                lineas = self._ocr_recorte_grafico(recorte)
                g = self._leer_hibrido(recorte, lineas) if hibrido else leer_grafico(recorte, lineas)
                g.caja = (float(x0), float(y0), float(x1), float(y1))
                pagina.graficos.append(g)
        except (ModelosFaltantesError, LegereCerradoError):
            raise
        except Exception as exc:
            _log.warning("página %d: lectura de gráficos fallida: %s", pagina.indice, exc)
            pagina.diagnostico["graficos_error"] = f"{type(exc).__name__}: {exc}"

    def _modelos_tablas_presentes(self) -> bool:
        """¿Están los modelos opcionales de tablas? (dos ``stat`` — barato)."""
        import legereocr.tablas as mod_tablas

        return mod_tablas.modelos_disponibles(self._modelos_dir)

    def _adjuntar_tablas(self, pagina: Pagina, imagen: np.ndarray, layout: str | None = None) -> None:
        """Extrae las tablas (nivel 3) de la página y las deja en ``pagina.tablas``.

        Atributo DINÁMICO, no campo del dataclass: ``asdict(Pagina)`` (el JSON
        canónico) no cambia; las salidas semánticas (``markdown``/
        ``estructura``) lo consumen por duck typing. ``ModelosFaltantesError``
        se propaga (error de entorno: pedir ``tablas=True`` sin los modelos
        opcionales descargados debe fallar claro); cualquier otro fallo es DE
        PÁGINA — el OCR ya hecho no se pierde, queda
        ``diagnostico["tablas_error"]`` y la página sale sin tablas.
        """
        if pagina.diagnostico.get("en_blanco"):      # sin tinta no hay tablas: se evita la pasada del layout
            pagina.tablas = []
            return
        import legereocr.tablas as mod_tablas   # perezoso: módulo opcional

        try:
            extra = {"layout": layout} if layout else {}
            pagina.tablas = mod_tablas.extraer_tablas(
                pagina, imagen, modelos_dir=self._modelos_dir,
                perfil=self._perfil, **extra)
            pagina.graficos = list(getattr(pagina.tablas, "graficos", None) or [])   # el layout vio un gráfico ahí
            pagina.tablas = list(pagina.tablas)
            if layout == "s":
                self._con_pie_de_totales(pagina, imagen)
            self._girar_tablas_laterales(pagina, imagen)
        except (ModelosFaltantesError, LegereCerradoError):
            raise
        except Exception as exc:
            _log.warning("página %d: extracción de tablas fallida: %s",
                         pagina.indice, exc)
            pagina.diagnostico["tablas_error"] = f"{type(exc).__name__}: {exc}"
        self._soltar_tablas_si_cerrado()

    def _con_pie_de_totales(self, pagina: Pagina, imagen: np.ndarray) -> None:
        """El layout S deja fuera de la tabla el pie de totales: se extrae otra vez con él dentro (``tablas.pie``) en ``tablas_con_pie``."""
        import legereocr.tablas as mod_tablas
        from legereocr.tablas.pie import ampliar_con_pie

        def en_region(caja):
            return mod_tablas.extraer_tabla_en_region(pagina, imagen, caja, modelos_dir=self._modelos_dir,
                                                      perfil=self._perfil)

        regiones = [tuple(t.region) for t in pagina.tablas]
        con_pie = [ampliar_con_pie(t, pagina, imagen, en_region, [r for r in regiones if r != tuple(t.region)])
                   for t in pagina.tablas]
        if any(a is not b for a, b in zip(con_pie, pagina.tablas)):
            pagina.tablas_con_pie = con_pie              # solo el Excel lo usa; ``pagina.tablas`` queda como estaba

    def _girar_tablas_laterales(self, pagina: Pagina, imagen: np.ndarray) -> None:
        """Tablas impresas de lado en una página derecha: recorte girado, relectura y extracción (``tablas.lateral``).

        Solo actúa sobre regiones cuyas líneas son casi todas verticales; el giro (90 o 270) lo decide el verificador
        de orientación de página sobre el recorte. La tabla girada sustituye a la original solo si tiene más celdas con
        texto. ``LEGERE_TABLAS_GIRO=0`` lo apaga.
        """
        import legereocr.tablas as mod_tablas
        from legereocr.tablas import lateral

        if not lateral.activo() or not getattr(pagina, "tablas", None):
            return
        alto_img, ancho_img = imagen.shape[:2]
        girar_ok = giro_verificado_activo()
        hechas = []
        for i, tabla in enumerate(pagina.tablas):
            lateral_ok, _, _ = lateral.region_girada(pagina.lineas, tabla.region)
            if not lateral_ok:
                continue
            detector, reconocedor, orientacion = self._asegurar_motores()   # solo si hay una tabla de lado
            x0, y0, x1, y1 = tabla.region
            # recorte EXACTO de la región: con margen de ~1 % SLANet pierde la rejilla (2x2 en vez de 12x12, medido)
            rx0, ry0 = int(max(0, x0)), int(max(0, y0))
            rx1, ry1 = int(min(ancho_img, x1)), int(min(alto_img, y1))
            recorte = np.ascontiguousarray(imagen[ry0:ry1, rx0:rx1])
            if girar_ok:
                angulo, _ = decidir_orientacion(
                    recorte, orientacion, lambda im: detectar_reducido(detector, im), reconocedor)
            else:
                angulo = orientacion.pagina(recorte)
            k = (angulo // 90) % 4
            if k == 0:
                continue
            girado = np.ascontiguousarray(np.rot90(recorte, k=k))
            ficha = _JPEG_BLOQUES.set(bool((pagina.diagnostico.get("jpeg") or {}).get("desbloqueada")))
            try:
                intento = self._ocr_nucleo(girado, int(pagina.diagnostico.get("dpi_efectivo") or 0))
            finally:
                _JPEG_BLOQUES.reset(ficha)
            if not lateral.lectura_girada_coherente(lateral.lineas_de_region(pagina.lineas, tabla.region),
                                                    intento.todas):
                continue
            nueva = mod_tablas._extractor(self._modelos_dir, self._perfil).extraer_en_region(
                intento.todas, girado, (0.0, 0.0, float(girado.shape[1]), float(girado.shape[0])))
            if nueva is None or lateral.celdas_con_texto(nueva) <= lateral.celdas_con_texto(tabla):
                continue
            pagina.tablas[i] = lateral.tabla_a_pagina(nueva, k, recorte.shape[1], recorte.shape[0], (rx0, ry0))
            pagina.tablas[i].region = tabla.region      # el lugar en la página no cambia
            hechas.append({"region": [round(v) for v in tabla.region], "angulo": angulo})
        if hechas:
            pagina.diagnostico["tablas_giradas"] = hechas

    def _adjuntar_regiones(self, pagina: Pagina, imagen: np.ndarray, forzar: bool = False) -> None:
        """Deja en ``pagina.regiones`` las regiones de PP-DocLayoutV3 (atributo dinámico, como ``tablas``).

        Solo si el detector de tablas ya es V3 (o ``LEGERE_MD_REGIONES=1``): la pasada de la red es la
        misma que ya corrió (caché compartido por página), así que no cuesta inferencia. El Markdown las
        usa para armar un párrafo por región. Sin el modelo o ante un fallo, la página queda sin ellas."""
        if pagina.diagnostico.get("en_blanco"):
            return
        import legereocr.tablas as mod_tablas
        from legereocr.motores import layout_v3

        if (not _entorno.booleano("LEGERE_MD_REGIONES", True)):
            return
        forzado = forzar or _entorno.booleano("LEGERE_MD_REGIONES", False)
        if not forzado and "v3" not in mod_tablas.modo_layout_tablas(self._perfil):
            return
        try:
            v3 = layout_v3.obtener(self._modelos_dir, self._perfil)
            if v3.disponible():
                pagina.regiones = v3.regiones(imagen)
                from legereocr.post import orden_red
                if _entorno.booleano("LEGERE_ORDEN_REGIONES", False):
                    orden_red.reordenar_pagina(pagina, orden_red.modo_orden(self._perfil))
        except Exception as exc:
            _log.warning("página %d: regiones de layout fallidas: %s", pagina.indice, exc)

    def _adjuntar_figuras(self, pagina: Pagina, imagen: np.ndarray) -> None:
        """Deja en ``pagina.figuras`` las regiones a RASTERIZAR en el transcrito.

        No solo gráficos (logos/fotos/sellos): también las regiones tabulares y
        los bloques de FIRMAS, que se reinsertan como imagen para que el
        transcrito se vea idéntico (las tablas LIMPIAS de ``pagina.tablas`` se
        excluyen: esas van como texto + bordes). Atributo DINÁMICO (como
        ``pagina.tablas``): el JSON canónico no cambia; el renderizador las
        consume por duck typing. ``ModelosFaltantesError`` se propaga; cualquier
        otro fallo es DE PÁGINA — queda ``diagnostico["figuras_error"]``.
        """
        if pagina.diagnostico.get("en_blanco"):
            pagina.figuras = []
            return
        import legereocr.tablas as mod_tablas    # perezoso: módulo opcional

        try:
            pagina.figuras = mod_tablas.extraer_regiones_visuales(
                pagina, imagen, modelos_dir=self._modelos_dir,
                perfil=self._perfil, umbral_figura=_figuras_umbral())
            _quitar_figuras_fuera_del_papel(pagina, imagen)
        except (ModelosFaltantesError, LegereCerradoError):
            raise
        except Exception as exc:
            _log.warning("página %d: detección de figuras fallida: %s",
                         pagina.indice, exc)
            pagina.diagnostico["figuras_error"] = f"{type(exc).__name__}: {exc}"
        self._soltar_tablas_si_cerrado()

    def _soltar_tablas_si_cerrado(self) -> None:
        """``cerrar()`` durante la extracción: el extractor pudo recrearse en el caché.

        Se suelta otra vez y la página sale como error de entorno. Con el flag
        mirado DESPUÉS de crear, cualquier orden entre los dos hilos termina sin
        extractor huérfano (o lo suelta ``cerrar()`` o lo suelta este hilo).
        """
        if self._cerrado:
            _soltar_tablas_de(id(self._perfil))
            self._verificar_abierto()

    def _asegurar_hijo_cjk(self) -> "Legere":
        """Instancia ``idioma="zh"`` con la misma configuración (se crea una vez, perezosa; sus sesiones también)."""
        hijo = self._hijo_cjk
        if hijo is None:
            with self._candado_hijo:
                if self._hijo_cjk is None:
                    if self._cerrado:
                        raise LegereCerradoError("Legere cerrado")
                    nuevo = Legere(idioma="zh", **self._args_hijo)
                    nuevo._asegurar_motores()      # baja el reconocedor CJK si falta (sha256 fijado)
                    self._hijo_cjk = nuevo
                hijo = self._hijo_cjk
        if hijo is None:                           # ``cerrar()`` lo soltó entre la creación y el uso
            raise LegereCerradoError("Legere cerrado")
        return hijo

    def _asegurar_hijo_recibo(self) -> "Legere":
        """Instancia con el reconocedor de apoyo para tickets y la misma configuración (perezosa, una vez)."""
        hijo = self._hijo_recibo
        if hijo is None:
            with self._candado_hijo:
                if self._hijo_recibo is None:
                    if self._cerrado:
                        raise LegereCerradoError("Legere cerrado")
                    nuevo = Legere(rec_modelo=recibo_auto.clave_rec(), **self._args_hijo)
                    nuevo._sin_pre = recibo_auto.sin_pre()
                    nuevo._asegurar_motores()      # baja el reconocedor si falta (sha256 fijado)
                    self._hijo_recibo = nuevo
                hijo = self._hijo_recibo
        if hijo is None:
            raise LegereCerradoError("Legere cerrado")
        return hijo

    def _recibo_directo(self, cruda, base: dict, hotwords, detector, previo: tuple):
        """Compuerta barata ANTES del OCR: si las cajas de una detección reducida tienen forma de ticket, la página va
        directa a la configuración de recibo (sin preprocesado, ``rec_v6_small``) y se lee una sola vez.

        Devuelve ``(Pagina, imagen)`` o ``None`` (la página sigue su camino normal, sin cambiar un bit). Sin el modelo de
        apoyo (sin red) deja el camino normal y avisa una vez.
        """
        img = previo[0]
        if not recibo_auto.pasa_filtros_baratos(img.shape[0], img.shape[1]):
            return None
        t = time.perf_counter()
        try:
            cajas = detectar_reducido(detector, img, recibo_auto.LADO_COMPUERTA)
            rasgos = recibo_auto.rasgos_geometria(cajas, img.shape[0], img.shape[1])
        except Exception as exc:                       # la compuerta nunca rompe la lectura
            _log.warning("compuerta de tickets omitida: %s", exc)
            return None
        ms = _ms(t)
        if not recibo_auto.es_ticket_geometria(rasgos):
            return None
        self._n_recibo_directos += 1
        # el hijo marca ``pre_desactivado`` en el diagnóstico y ``base``: con copias, si la lectura no se confirma, la
        # página sigue su camino normal con el diagnóstico original
        confirma = recibo_auto.confirma_activo()
        if confirma:
            previo = (*previo[:4], dict(previo[4]))
        try:
            pagina, imagen = self._asegurar_hijo_recibo()._pagina_ocr(
                cruda, dict(base) if confirma else base, hotwords, _previo=previo)
        except (ModelosFaltantesError, ImportError) as exc:
            if not self._aviso_recibo_auto:
                self._aviso_recibo_auto = True
                _log.warning("ruta directa de tickets desactivada: falta el reconocedor de apoyo (%s)", exc)
            self._auto_recibo_directo = False
            return None
        if confirma and not recibo_auto.confirma_ticket(pagina.lineas):
            self._n_recibo_directos -= 1
            _log.info("ruta directa de tickets descartada: la lectura no trae importes (no es un ticket)")
            return None
        pagina.diagnostico["recibo_directo"] = {**{k: round(v, 3) for k, v in rasgos.items()},
                                                "rec": recibo_auto.clave_rec(), "ms_compuerta": round(ms, 1)}
        return pagina, imagen

    def _recibo_auto(self, cruda, base: dict, intento: "_IntentoOcr"):
        """Si la primera pasada parece un ticket, relee la página con el reconocedor de apoyo.

        Devuelve ``(Pagina, imagen)`` o ``None`` (se conserva la primera pasada). Sin el modelo (sin red) deja la
        lectura base y avisa una vez.
        """
        if not recibo_auto.dispara(intento.todas):
            return None
        self._n_recibo_disparos += 1
        try:
            pagina, imagen = self._asegurar_hijo_recibo()._pagina_ocr(cruda, base, None)
        except (ModelosFaltantesError, ImportError) as exc:
            if not self._aviso_recibo_auto:
                self._aviso_recibo_auto = True
                _log.warning("lectura de tickets desactivada: falta el reconocedor de apoyo (%s)", exc)
            self._auto_recibo = False
            return None
        pagina.diagnostico["recibo_auto"] = {**{k: round(v, 3) for k, v in recibo_auto.indicadores(intento.todas).items()},
                                             "rec": recibo_auto.clave_rec()}
        return pagina, imagen

    def _idioma_auto(self, cruda, base: dict, corregida: np.ndarray, intento: "_IntentoOcr"):
        """Idioma automático: si la primera pasada latina parece otra escritura, verifica con el rec CJK y re-procesa.

        Devuelve ``(Pagina, imagen)`` re-leída como ``zh`` o ``None`` (se conserva la primera pasada). Un fallo
        del verificador o la falta del modelo (sin red) deja la lectura latina y avisa una vez.
        """
        lineas = intento.todas
        if not idioma_auto.dispara(lineas):
            return None
        self._n_idioma_disparos += 1
        try:
            hijo = self._asegurar_hijo_cjk()
            elegidas = idioma_auto.cajas_a_verificar(lineas)
            if not elegidas:
                return None
            cajas = [np.array([[ln.caja[0], ln.caja[1]], [ln.caja[2], ln.caja[1]],
                               [ln.caja[2], ln.caja[3]], [ln.caja[0], ln.caja[3]]], dtype=np.float32) for ln in elegidas]
            lecturas = hijo._asegurar_motores()[1].reconocer(corregida, cajas)
            lat = idioma_auto.puntaje((ln.texto, ln.confianza) for ln in elegidas)
            cjk = idioma_auto.puntaje((r.texto, r.confianza) for r in lecturas)
            solo_cjk = idioma_auto.puntaje_cjk((r.texto, r.confianza) for r in lecturas)
            if not idioma_auto.gana_cjk(lat, cjk, solo_cjk):
                return None
            pagina, imagen = hijo._pagina_ocr(cruda, base, None)
        except (ModelosFaltantesError, ImportError) as exc:
            if not self._aviso_idioma_auto:
                self._aviso_idioma_auto = True
                _log.warning("idioma automático desactivado: no hay reconocedor CJK (%s); se queda el latino", exc)
            self._auto_cjk = False
            return None
        pagina.idioma_detectado = "zh"
        pagina.diagnostico["idioma_auto"] = {"idioma": "zh", "puntaje_latino": round(lat, 1), "puntaje_cjk": round(cjk, 1)}
        return pagina, imagen

    def _asegurar_motores(self) -> tuple[Detector, Reconocedor, Orientacion]:
        """Crea los motores UNA sola vez (doble verificación con candado).

        Las sesiones ONNX reales se cargan perezosamente dentro de cada motor
        (también con candado propio): compartidas y thread-safe entre workers.
        """
        valor = self._motores
        if valor is None:
            with self._candado_motores:
                if self._motores is None:
                    self._verificar_abierto()
                    self._asegurar_reconocedor_idioma()
                    self._respaldo_detector()
                    for campo, rol in (("det_modelo", "deteccion"), ("rec_modelo", "reconocimiento")):
                        clave = getattr(self._perfil, campo)
                        if clave in _registro() and _registro()[clave].rol != rol:
                            raise ModelosFaltantesError(
                                f"{campo}={clave!r} no es un modelo de {rol} (válidos: "
                                + ", ".join(sorted(c for c, m in _registro().items() if m.rol == rol))
                                + ")")
                    self._descargar_base()
                    try:
                        rutas = {
                            clave: ruta_modelo(clave, self._modelos_dir)
                            for clave in (self._perfil.det_modelo,
                                          self._perfil.rec_modelo,
                                          "ori_pagina", "ori_linea")
                        }
                    except KeyError as exc:
                        raise ModelosFaltantesError(
                            f"clave de modelo desconocida en el perfil: {exc} "
                            "(¿override det_modelo/rec_modelo inválido?)") from exc
                    faltantes = [str(r) for r in rutas.values() if not r.is_file()]
                    if faltantes:
                        probadas = ""
                        if not self._modelos_explicito:
                            probadas = (" (carpetas probadas: " + ", ".join(
                                str(c.resolve()) for c in candidatas_modelos())
                                + "; fije modelos_dir= o LEGERE_MODELOS)")
                        raise ModelosFaltantesError(
                            "Faltan modelos ONNX: " + ", ".join(faltantes)
                            + probadas + " — ejecutar python -m "
                              "legereocr.motores.descarga (o quite LEGERE_DESCARGA=0 para que se bajen solos)"
                            + "".join(f" {c}" for c, r in rutas.items()
                                      if not r.is_file() and c not in ("ori_pagina", "ori_linea")
                                      and _registro()[c].opcional))
                    clave_rec = self._perfil.rec_modelo
                    charset = self._modelos_dir / nombre_charset(clave_rec)
                    if clave_rec in _registro() and _registro()[clave_rec].charset_sha256 and charset.is_file():
                        verificar_charset(clave_rec, charset)
                    self._motores = (
                        Detector(rutas[self._perfil.det_modelo], self._perfil),
                        Reconocedor(rutas[self._perfil.rec_modelo],
                                    charset if charset.is_file() else None,
                                    self._perfil,
                                    rtl=clave_rec in RECONOCEDORES_RTL,
                                    permitidos=self._permitidos_rec(clave_rec),
                                    sustituciones=sustituciones_idioma(self._idioma)),
                        Orientacion(rutas["ori_pagina"], rutas["ori_linea"],
                                    self._perfil),
                    )
                valor = self._motores
        self._verificar_abierto()
        return valor

    def _descargar_base(self) -> None:
        """Baja a la carpeta de modelos los que el OCR necesita y faltan (primera vez; ``LEGERE_DESCARGA=0`` lo apaga).

        Ocurre aquí, en el proceso que va a leer y antes de abrir sesiones: ningún worker del pool descarga.
        Sin red, el detector por defecto (espejo único) cae a ``det_mobile`` como cuando falta en disco.
        """
        from legereocr.motores.descarga import (ErrorDescarga, asegurar_modelos, claves_opcionales_ocr,
                                                faltan_modelos)

        registro = _registro()
        claves = [c for c in (self._perfil.det_modelo, self._perfil.rec_modelo, "ori_pagina", "ori_linea")
                  if c in registro]
        opcionales = claves_opcionales_ocr(self._perfil.rec_modelo)
        if not faltan_modelos(claves, self._modelos_dir):
            self._descargar_opcionales(opcionales)
            return
        try:
            asegurar_modelos(claves, self._modelos_dir, para="el OCR")
        except ErrorDescarga as exc:
            if self._det_explicito or self._perfil.det_modelo != DET_DEFECTO:
                raise ModelosFaltantesError(str(exc)) from exc
            _log.warning("no se pudo bajar %s (%s); se prueba con %s", DET_DEFECTO, exc, DET_RESPALDO)
            try:
                asegurar_modelos([DET_RESPALDO] + [c for c in claves if c != DET_DEFECTO],
                                 self._modelos_dir, para="el OCR")
            except ErrorDescarga as exc2:
                raise ModelosFaltantesError(str(exc2)) from exc2
            self._respaldo_detector()
        self._descargar_opcionales(opcionales)

    def _descargar_opcionales(self, opcionales) -> None:
        """Opcionales del camino por defecto (uvdoc, layout V3, rec medium): mismos resultados que la carpeta completa."""
        from legereocr.motores.descarga import asegurar_opcionales_ocr, faltan_modelos

        if faltan_modelos(opcionales, self._modelos_dir):
            asegurar_opcionales_ocr(self._perfil.rec_modelo, self._modelos_dir)

    def _rec_escalonado(self) -> Reconocedor | None:
        """Reconocedor medium de la lectura escalonada (solo páginas bloqueadas por JPEG); ``None`` si no aplica."""
        valor = self._rec_jpeg
        if valor is None:
            with self._candado_motores:
                if self._rec_jpeg is None:
                    # se publica ya cargado: con ``False`` puesto antes de cargarlo, las páginas de otros hilos que llegaban
                    # durante la carga se quedaban sin lectura escalonada (resultado según el orden de los hilos, D4-6)
                    cargado: Reconocedor | bool = False
                    clave = "rec_v6_medium"
                    try:
                        ruta = ruta_modelo(clave, self._modelos_dir)
                        if self._perfil.rec_modelo == "rec_latin" and ruta.is_file():
                            charset = self._modelos_dir / nombre_charset(clave)
                            cargado = Reconocedor(ruta, charset if charset.is_file() else None, self._perfil,
                                                  permitidos=self._permitidos_rec(clave))
                    except (KeyError, ModelosFaltantesError):
                        pass
                    finally:
                        self._rec_jpeg = cargado
                valor = self._rec_jpeg
        self._verificar_abierto()
        return valor or None

    def _leer_escalonado(self, reconocedor, img, cajas, recortes, lineas_rec) -> None:
        """Lectura escalonada en páginas bloqueadas: los renglones dudosos del rec latino se releen con el rec medium
        (robusto a la rejilla JPEG, 5x más lento) y gana el de mayor confianza. MUTA ``lineas_rec``."""
        modo = pre.jpeg.rec2_modo()
        if modo is None:
            return
        margen, tau = modo
        idx = [i for i, ln in enumerate(lineas_rec) if ln.confianza < tau]
        rec2 = self._rec_escalonado() if idx else None
        if rec2 is None:
            return
        nuevas = rec2.reconocer(img, [cajas[i] for i in idx], recortes=[recortes[i] for i in idx])
        for i, nv in zip(idx, nuevas):
            if nv.confianza + margen >= lineas_rec[i].confianza:
                lineas_rec[i] = nv

    def _respaldo_detector(self) -> None:
        """Detector por defecto ausente (instalación previa a oct-2026, espejo único caído):
        se usa ``det_mobile`` con aviso. Un ``det_modelo`` pedido explícitamente no se sustituye."""
        if self._det_explicito or self._perfil.det_modelo != DET_DEFECTO:
            return
        if ruta_modelo(DET_DEFECTO, self._modelos_dir).is_file():
            return
        if not ruta_modelo(DET_RESPALDO, self._modelos_dir).is_file():
            return
        _log.warning("falta %s (detector por defecto); se usa %s. Para bajarlo: "
                     "python -m legereocr.motores.descarga %s",
                     _registro()[DET_DEFECTO].archivo, DET_RESPALDO, DET_DEFECTO)
        self._perfil.det_modelo = DET_RESPALDO
        self._perfil.det_int8 = None

    def _escalada_disponible(self) -> bool:
        """¿Hay detector para la escalada? Si falta se baja bajo demanda (HTTPS + SHA-256 fijado); si no se puede,
        la escalada se salta con UN aviso y la página sale con la pasada base: ``maximo`` escala por defecto y
        det_server es opcional, así que su falta no puede tumbar páginas que antes salían."""
        if self._escalada_sin_modelo:
            return False
        try:
            # la sesión se abre aquí (no al primer detectar): un det_server truncado o alterado falla la verificación
            # de SHA-256 al abrirlo y debe saltar la escalada, no tumbar la página
            abrir = getattr(self._asegurar_detector_escalada()[0], "_asegurar_sesion", None)
            if abrir is not None:
                abrir()
            return True
        except (ModelosFaltantesError, _modelo_alterado_error()) as exc:
            self._escalada_sin_modelo = True
            _log.warning("Escalada desactivada: %s", exc)
            return False

    def _asegurar_detector_escalada(self) -> tuple[Detector, Perfil]:
        """Detector grande de la escalada (UNA vez, perezoso) y el perfil con que se usa.

        Usa det_server con lado 1600 y tiling (el detector de ``maximo`` hasta oct-2026) sobre el
        resto del perfil actual (hilos, rec, umbrales), sin INT8 del detector. Solo se llama si alguna
        página escala: con el opt-in apagado jamás carga el ONNX ni gasta RAM.
        """
        valor = self._det_escalada
        if valor is None:
            with self._candado_escalada:
                if self._det_escalada is None:
                    self._verificar_abierto()
                    ruta = ruta_modelo(ESCALADA_DET_MODELO, self._modelos_dir)
                    if not ruta.is_file():
                        from legereocr.motores.descarga import asegurar_modelos
                        try:        # opcional (88 MB): se baja la primera vez que una página escala (LEGERE_DESCARGA=0 lo apaga)
                            asegurar_modelos([ESCALADA_DET_MODELO], self._modelos_dir, para="la escalada")
                        except Exception as exc:
                            raise ModelosFaltantesError(
                                f"Falta el detector de la escalada: {ruta} y no se pudo bajar ({exc}) - ejecutar "
                                f"python -m legereocr.motores.descarga {ESCALADA_DET_MODELO}") from exc
                        if not ruta.is_file():
                            raise ModelosFaltantesError(
                                f"Falta el detector de la escalada: {ruta} (LEGERE_DESCARGA=0) - ejecutar "
                                f"python -m legereocr.motores.descarga {ESCALADA_DET_MODELO}")
                    lado_tope = _escalada_lado()
                    perfil = replace(self._perfil, nombre=self._perfil.nombre + "+escalada",
                                     det_modelo=ESCALADA_DET_MODELO, det_int8=None,
                                     det_limite_lado=lado_tope or max(self._perfil.det_limite_lado,
                                                                      ESCALADA_DET_LADO),
                                     tiling=True)
                    if lado_tope:       # lado exacto: sin la subida por DPI mínimo (acota la RAM del detector grande)
                        perfil = replace(perfil, det_dpi_min=0)
                    self._det_escalada = (Detector(ruta, perfil, banda_alto=_escalada_banda(self._perfil)[0],
                                                  banda_solape=_escalada_banda(self._perfil)[1]), perfil)
                valor = self._det_escalada
        self._verificar_abierto()
        return valor

    def _escalar_regiones(self, corregida: np.ndarray, dpi_efectivo: int, hotwords: list[str] | None,
                          base: "_IntentoOcr") -> tuple["_IntentoOcr | None", dict]:
        """Escalada por regiones: repite con el detector grande SOLO el vecindario de las líneas dudosas.

        Cada región (``escalada_regiones.regiones_de_lineas``) se trata como una página: det grande + rec.
        Una región reemplaza a las líneas de la base que contiene solo si lee MÁS texto confiable que ellas
        (misma regla ``texto`` de la página entera, pero por región). Devuelve ``(intento fusionado, info)``;
        el intento es ``None`` si no hay regiones (entonces el llamador repite la página entera).
        """
        alto, ancho = corregida.shape[:2]
        n_d = base.n_dudosas
        todas = base.todas
        cajas = [ln.caja for ln in todas]
        corte = len(todas) - n_d
        malos = set(range(corte, len(todas)))
        malos.update(i for i, ln in enumerate(todas) if not ln.confianza >= post.UMBRAL_CONF_BAJA)
        solapadas = er.lineas_solapadas(cajas)
        regiones = er.regiones_de_lineas(cajas, sorted(malos), ancho, alto, margen_v=1.0, margen_h=1.0)
        frac = er.fraccion_area(regiones, ancho, alto)
        info = {"escalada_regiones_n": len(regiones), "escalada_regiones_area": round(frac, 4),
                "escalada_solapadas": len(solapadas), "escalada_lineas": len(cajas)}
        if not regiones:
            return None, info
        det_perfil = self._asegurar_detector_escalada()
        quitar: set[int] = set()
        nuevas_buenas: list[Linea] = []
        nuevas_dudosas: list[Linea] = []
        ganadas = 0
        t_det = t_rec = 0.0
        for reg in regiones:
            x0, y0, x1, y1 = (int(round(v)) for v in reg)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            sub = self._ocr_nucleo(corregida[y0:y1, x0:x1], dpi_efectivo, hotwords, detector_perfil=det_perfil)
            t_det += sub.tiempos.get("det", 0.0)
            t_rec += sub.tiempos.get("rec", 0.0)
            dentro = er.indices_dentro(cajas, reg)
            viejas = [todas[i] for i in dentro if i < corte]
            car_viejas = len(" ".join(" ".join(ln.texto.split()) for ln in viejas if ln.texto.strip()))
            if _car_buenas(sub) > car_viejas:
                quitar.update(dentro)
                nb = len(sub.todas) - sub.n_dudosas
                for k, ln in enumerate(sub.todas):
                    (nuevas_buenas if k < nb else nuevas_dudosas).append(_trasladar_linea(ln, x0, y0))
                ganadas += 1
        info.update(escalada_regiones_ganadas=ganadas, escalada_regiones_det_ms=round(t_det, 1),
                    escalada_regiones_rec_ms=round(t_rec, 1))
        if not ganadas:
            return base, info
        buenas = [ln for i, ln in enumerate(todas[:corte]) if i not in quitar] + nuevas_buenas
        dudosas = [ln for i, ln in enumerate(todas[corte:], corte) if i not in quitar] + nuevas_dudosas
        ordenadas = post.fusionar(self._ordenar_lineas(buenas, corregida, ancho, alto))
        siguiente = max((ln.orden for ln in ordenadas), default=-1) + 1
        finales = ordenadas + [replace(ln, orden=siguiente + i) for i, ln in enumerate(dudosas)]
        return replace(base, todas=finales, n_dudosas=len(dudosas), resumen=post.resumen_confianza(finales)), info

    def _permitidos_rec(self, clave_rec: str):
        """Caracteres que puede emitir el reconocedor, o ``None`` (charset completo).

        Los reconocedores del catálogo con ``charset_filtro="latin"`` (PP-OCRv6, v5 server) leen
        SOLO latín: se restringen al alfabeto de ``rec_latin`` (el modelo por defecto, siempre presente).
        """
        modelo = _registro().get(clave_rec)
        if modelo is None or modelo.charset_filtro != "latin":
            return None
        ruta = self._modelos_dir / nombre_charset("rec_latin")
        if not ruta.is_file():
            raise ModelosFaltantesError(
                f"{clave_rec} lee solo latín y necesita {ruta.name} (charset de rec_latin): "
                "ejecutar python -m legereocr.motores.descarga rec_latin")
        return {c for c in leer_charset(ruta) if c}

    def _asegurar_reconocedor_idioma(self) -> None:
        """Baja bajo demanda el reconocedor por idioma/catálogo y su charset (SHA-256 fijado)."""
        clave = self._perfil.rec_modelo
        modelo = _registro().get(clave)
        if modelo is None or not modelo.charset_yml_url:
            return
        ruta = ruta_modelo(clave, self._modelos_dir)
        if ruta.is_file() and (self._modelos_dir / nombre_charset(clave)).is_file():
            return
        from legereocr.motores.descarga import asegurar_modelos
        try:        # misma vía que la base: HTTPS + SHA-256, avisos a stderr y LEGERE_DESCARGA=0 respetado
            asegurar_modelos([clave], self._modelos_dir, para=f"el reconocedor {clave}")
        except Exception as exc:
            raise ModelosFaltantesError(
                f"No se pudo obtener el reconocedor {clave}"
                + (f" (idioma={self._idioma!r})" if self._idioma is not None else "")
                + f": {exc}") from exc
        if not (ruta.is_file() and (self._modelos_dir / nombre_charset(clave)).is_file()):
            raise ModelosFaltantesError(
                f"Falta el reconocedor {clave}"
                + (f" (idioma={self._idioma!r})" if self._idioma is not None else "")
                + f" en {self._modelos_dir} (LEGERE_DESCARGA=0) - ejecutar python -m legereocr.motores.descarga {clave}")

    def _avisar_lm_sin_pyctcdecode(self) -> None:
        """Un LM pedido (``dominio=``, ``lm_ruta=`` o ``LEGERE_LM``) sin pyctcdecode no falla, pero se dice."""
        lm_entorno = (os.environ.get("LEGERE_LM") or "").strip()
        if lm_entorno == "0" or not (lm_entorno or getattr(self._perfil, "lm_ruta", None)):
            return
        from legereocr.motores.decodificacion import mensaje_beam_no_disponible, pyctcdecode_disponible
        if not pyctcdecode_disponible():
            _log.warning("se pidió un modelo de lenguaje pero %s", mensaje_beam_no_disponible())

    def _asegurar_beam(self):
        """``DecodificadorBeam`` compartido, UNA sola vez (candado propio: el
        de motores no es reentrante y aquí se llama ``_asegurar_motores``).

        Los labels salen de la tabla CTC del reconocedor REAL
        (``Reconocedor.tabla_ctc``): mapeo bit-idéntico al del greedy, venga el
        charset del archivo o del metadato del ONNX. El KenLM se carga AQUÍ
        (perezoso de verdad: con ``beam="off"`` jamás toca RAM) desde
        ``_lm_efectivo``: ``LEGERE_LM`` manda (``0`` = sin LM, otro valor =
        ruta), si no ``Perfil.lm_ruta`` — que solo está puesto si el usuario
        lo pidió (``dominio=`` o ``lm_ruta=``; el núcleo no adopta LMs solo).
        Sin LM los hotwords funcionan igual. Si falta
        ``pyctcdecode`` lanza ``ImportError`` (error de entorno: se propaga
        como ``ModelosFaltantesError``, no degrada páginas).
        """
        valor = self._beam_dec
        if valor is None:
            with self._candado_beam:
                if self._beam_dec is None:
                    self._verificar_abierto()
                    from legereocr.motores.decodificacion import DecodificadorBeam

                    _, reconocedor, _ = self._asegurar_motores()
                    lm, unigramas = _lm_efectivo(self._perfil)
                    self._beam_dec = DecodificadorBeam.desde_tabla(
                        reconocedor.tabla_ctc, lm_ruta=lm,
                        unigramas_ruta=unigramas)
                valor = self._beam_dec
        self._verificar_abierto()
        return valor

    def _asegurar_orden_red(self):
        """Sesión de PP-DocLayoutV3 (una vez, con candado) o ``None`` si no aplica o no está."""
        from legereocr.post import orden_red

        valor = self._orden_red
        if valor is None:
            with self._candado_orden:
                if self._orden_red is None:
                    self._verificar_abierto()
                    sesion = None
                    modo = orden_red.modo_orden(self._perfil)
                    if modo in ("red", "auto"):
                        # en auto la red es opcional: su falta no merece un aviso. La instancia es la
                        # compartida con tablas y Markdown: una inferencia por página para todos.
                        from legereocr.motores import layout_v3

                        compartida = layout_v3.obtener(self._modelos_dir, self._perfil, avisar=modo == "red")
                        sesion = compartida if compartida.disponible() else None
                    self._orden_red = sesion if sesion is not None else False
                valor = self._orden_red
        self._verificar_abierto()
        return valor or None

    def _ordenar_lineas(self, lineas: list[Linea], img: np.ndarray,
                        ancho: int, alto: int) -> list[Linea]:
        """Orden de lectura según ``LEGERE_ORDEN``: ``auto`` consulta la red de layout solo si la
        geometría sugiere columnas y usa su orden solo si ella las confirma; ``red`` la usa siempre;
        la heurística es el respaldo."""
        from legereocr.post import orden_red

        modo = orden_red.modo_orden(self._perfil)
        pedir = len(lineas) > 1 and (modo == "red" or (modo == "auto" and orden_red.merece_red(lineas)))
        sesion = self._asegurar_orden_red() if pedir else None
        if sesion is not None:
            try:
                regiones = orden_red.detectar_regiones(img, sesion)
                if modo == "red":
                    return orden_red.ordenar_por_regiones(lineas, regiones, ancho, alto)
                return orden_red.ordenar_auto(lineas, regiones, ancho, alto)
            except Exception as exc:
                _log.warning("orden por red fallido (%s: %s): se usa la heurística",
                             type(exc).__name__, exc)
        return post.ordenar(lineas, ancho, alto)

    # ---------------------------- pipeline por página ----------------------------

    def _procesar_pagina(self, cruda, devolver_imagen: bool = False,
                         hotwords: list[str] | None = None,
                         imagen_nativas: bool = False, vista: bool = False, nativa: bool = False):
        """``PaginaCruda`` → ``Pagina``. Captura los errores DE PÁGINA en el diagnóstico.

        ``nativa=True`` (solo con ``LEGERE_MOTOR=pagina``): el OCR de texto de la página puede ir al motor nativo; lo pide
        quien NO necesita tablas, layout, regiones, fórmulas ni gráficos sobre esa página.

        ``ModelosFaltantesError`` e ``ImportError`` (entorno, no página) se
        propagan: degradarlos a página-error produciría documentos vacíos
        "exitosos" sin modelos (o sin pyctcdecode con el beam pedido).
        ``devolver_imagen=True`` (depuración/benchmark) devuelve la tupla
        ``(Pagina, imagen_corregida | None)``: la imagen exacta sobre la que
        están expresadas las cajas. ``hotwords``: ya combinados, para la
        decodificación beam si está activa. ``imagen_nativas=True`` (camino de
        tablas): una página NATIVA con geometría también devuelve su render
        (las cajas nativas viven en ese mismo marco — transformación identidad)
        para poder extraerle tablas; su fallo de render no tumba el texto.
        """
        t0 = time.perf_counter()
        base = {"dpi_efectivo": getattr(cruda, "dpi_efectivo", 0),
                "ancho_pt": getattr(cruda, "ancho_pt", 0.0),
                "alto_pt": getattr(cruda, "alto_pt", 0.0)}
        escala_carga = getattr(cruda, "escala_carga", 1.0)
        if escala_carga != 1.0:
            # Imagen reducida al cargar (tope de MPx de la ingesta): la señal
            # viaja en el diagnóstico SOLO cuando aplica. dpi_efectivo ya
            # describe la imagen reducida; ancho_pt/alto_pt el tamaño original.
            base["escala_carga"] = escala_carga
        if getattr(cruda, "imagen_truncada", False):
            base["imagen_truncada"] = True       # JPEG cortado: se leyó lo presente, el resto en gris
        imagen_corregida = None
        if self._cerrado:
            cruda.liberar_imagen()
            self._verificar_abierto()
        try:
            if cruda.texto_nativo is not None:
                pagina = _pagina_nativa(cruda, base)
                if getattr(cruda, "regiones_ocr", None):
                    pagina = self._con_regiones_ocr(cruda, pagina, hotwords)
                if imagen_nativas and getattr(cruda, "lineas_nativas", None):
                    # Render de la nativa SOLO para tablas: las cajas nativas
                    # están en px de este mismo render (identidad, sin pre).
                    try:
                        imagen_corregida = cruda.cargar_imagen()
                    except Exception as exc:
                        _log.warning("página %d: render nativo para tablas "
                                     "fallido: %s", cruda.indice, exc)
            elif (vacia := self._pagina_en_blanco(cruda, base, devolver_imagen)) is not None:
                pagina, imagen_corregida = vacia       # camino rápido: sin detector, orientación ni reconocedor
            else:
                self._precargar_sesiones()
                token_vista = _VISTA.set(bool(vista))
                token_nativa = _NATIVA.set(bool(nativa))
                try:
                    pagina, imagen_corregida = self._pagina_ocr(cruda, base, hotwords)
                finally:
                    _NATIVA.reset(token_nativa)
                    _VISTA.reset(token_vista)
        except _ERRORES_ENTORNO:
            raise
        except _modelo_alterado_error() as exc:
            # Entorno, no página: el mismo modelo alterado falla en TODAS.
            raise ModelosFaltantesError(f"modelo alterado: {exc}") from exc
        except Exception as exc:
            if self._cerrado:
                # cerrar() con la página en vuelo («Detector cerrado»): entorno,
                # no una página-error silenciosa en un documento «exitoso».
                raise LegereCerradoError(
                    f"Legere cerrado con la página {cruda.indice} en vuelo: "
                    f"{type(exc).__name__}: {exc}") from exc
            pagina = _pagina_error(cruda.indice, exc, base)
            if isinstance(exc, _CorteNativo):
                pagina.diagnostico["tiempo_agotado"] = {**exc.marca, "pagina_cortada": cruda.indice}
        finally:
            cruda.liberar_imagen()   # RAM plana: los píxeles ya no hacen falta
            self._soltar_ort()
        pagina.tiempo_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if devolver_imagen:
            return pagina, imagen_corregida
        return pagina

    def _con_regiones_ocr(self, cruda, pagina: Pagina, hotwords: list[str] | None) -> Pagina:
        """Página nativa + OCR de las regiones de imagen con texto propio (diagramas, sellos con texto).

        Cada región (fracciones de página de la ingesta) se recorta del render de la página y pasa por el núcleo OCR
        normal (detección, reconocimiento, filtro de dudosas, orden); las dudosas se descartan. Sus líneas pasan a
        px de la página y se descartan las que solapan texto nativo (el render trae el texto nativo dibujado encima
        de la imagen). El texto nativo no se toca: las líneas de región se insertan en su lugar de lectura.
        Sin modelos o ante un fallo, la página queda nativa pura con la causa en el diagnóstico."""
        t0 = time.perf_counter()
        try:
            img = np.asarray(cruda.cargar_imagen())
            self._precargar_sesiones()
            alto, ancho = img.shape[:2]
            nativas = list(pagina.lineas)
            nuevas: list[list[Linea]] = []
            cajas_px, descartadas = [], 0
            for x0f, y0f, x1f, y1f in cruda.regiones_ocr:
                x0, x1 = int(x0f * ancho), min(ancho, int(math.ceil(x1f * ancho)))
                y0, y1 = int(y0f * alto), min(alto, int(math.ceil(y1f * alto)))
                if x1 - x0 < 24 or y1 - y0 < 24:
                    continue
                intento = self._ocr_opcional(np.ascontiguousarray(img[y0:y1, x0:x1]), cruda.dpi_efectivo, hotwords)
                buenas = intento.todas[:intento.n_buenas]
                descartadas += intento.n_dudosas
                propias = []
                for ln in buenas:
                    mov = lambda c: (c[0] + x0, c[1] + y0, c[2] + x0, c[3] + y0)
                    ln = replace(ln, caja=mov(ln.caja),
                                 palabras=[replace(p, caja=mov(p.caja)) for p in ln.palabras])
                    if not _solapa_nativo(ln.caja, nativas):
                        propias.append(ln)
                cajas_px.append([x0, y0, x1, y1])
                if propias:
                    nuevas.append(propias)
        except _ERRORES_ENTORNO as exc:
            if isinstance(exc, LegereCerradoError):
                raise
            _log.warning("página %d: regiones de imagen sin leer (%s: %s)", cruda.indice, type(exc).__name__, exc)
            pagina.diagnostico["regiones_ocr"] = {"omitidas": type(exc).__name__}
            return pagina
        except Exception as exc:
            _log.warning("página %d: OCR de regiones fallido (%s: %s)", cruda.indice, type(exc).__name__, exc)
            pagina.diagnostico["regiones_ocr"] = {"error": f"{type(exc).__name__}: {exc}"}
            return pagina
        lineas = nativas
        for bloque in nuevas:
            bloque = post.ordenar(bloque, ancho, alto)
            techo = min(l.caja[1] for l in bloque)
            pos = next((i for i, l in enumerate(lineas) if (l.caja[1] + l.caja[3]) / 2.0 > techo), len(lineas))
            lineas = lineas[:pos] + bloque + lineas[pos:]
        lineas = [replace(l, orden=i) for i, l in enumerate(lineas)]
        pagina.lineas = lineas
        pagina.diagnostico = {**pagina.diagnostico, **post.resumen_confianza(lineas),
                              "regiones_ocr": {"cajas": cajas_px, "n_lineas": sum(len(b) for b in nuevas),
                                               "dudosas_descartadas": descartadas, "ms": _ms(t0)}}
        return pagina

    def _pagina_en_blanco(self, cruda, base: dict, devolver_imagen: bool) -> tuple[Pagina, np.ndarray | None] | None:
        """Camino rápido de una página sin tinta (``blanco.py``): ``(Pagina vacía, imagen)`` o ``None`` si no aplica.

        Una página PDF sin objetos de dibujo sale sin renderizar; una raster, tras medirla sobre la imagen completa
        (un píxel de tinta cuenta). Se salta detección, orientación, preprocesado, reconocimiento y tablas;
        ``diagnostico["en_blanco"]`` queda en ``True`` y la calidad la marca para omitir. ``LEGERE_BLANCO=0`` lo apaga.
        """
        if not blanco.activo():
            return None
        t0 = time.perf_counter()
        self._asegurar_motores()     # los errores de entorno (modelos faltantes) siguen fallando claro; las sesiones NO se cargan
        sin_objetos = getattr(cruda, "sin_objetos", None)
        if sin_objetos:
            ancho, alto = sin_objetos
            medida, img = {"motivo": "pdf_sin_objetos"}, None
        else:
            img = cruda.cargar_imagen()
            en_blanco, medida = blanco.pagina_en_blanco(img)
            if not en_blanco:
                return None
            alto, ancho = img.shape[:2]
            medida = {"motivo": "sin_tinta", **{f"blanco_{k}": v for k, v in medida.items()}}
        if devolver_imagen and img is None:
            img = cruda.cargar_imagen()              # el llamador (PDF buscable, tablas) la pide: se renderiza tal cual
        transformacion = Transformacion()
        diagnostico = {**base, "en_blanco": True, "en_blanco_motivo": medida.pop("motivo"), **medida,
                       "orientacion_grados": 0, "n_dudosas": 0, "n_volteadas": 0,
                       "dpi_deteccion": None, "umbral_confianza": self._perfil.umbral_confianza,
                       **post.resumen_confianza([]),
                       "tiempos_ms": {"blanco": _ms(t0)}}
        pagina = Pagina(indice=cruda.indice, ancho=ancho, alto=alto, lineas=[], transformacion=transformacion,
                        origen_texto="ocr", diagnostico=diagnostico)
        pagina.calidad = _calidad_en_blanco(pagina, img)
        return pagina, (img if devolver_imagen else None)

    def _pagina_ocr(self, cruda, base: dict,
                    hotwords: list[str] | None = None, _previo: tuple | None = None) -> tuple[Pagina, np.ndarray]:
        """``_pagina_leida`` con la bandera ``_JPEG_BLOQUES`` propia de esta lectura: al salir (también por excepción) vuelve
        la de quien llama. Sin esto, el hijo de la ruta directa de tickets (``_recibo_directo``, mismo hilo) la dejaba en
        ``False`` y la página bloqueada seguía sin su bandera si el hijo no se confirmaba, y el hilo del pool la conservaba
        para la lectura siguiente (D4-5)."""
        ficha = _JPEG_BLOQUES.set(False)
        try:
            return self._pagina_leida(cruda, base, hotwords, _previo)
        finally:
            _JPEG_BLOQUES.reset(ficha)

    def _pagina_leida(self, cruda, base: dict,
                      hotwords: list[str] | None = None, _previo: tuple | None = None) -> tuple[Pagina, np.ndarray]:
        """OCR completo de una página imagen → ``(Pagina, imagen corregida)``.

        Con la vista pedida por ``_procesar_pagina(vista=True)`` (PDF presentable): en una foto con mesa, la imagen devuelta es la que SE MIRA (misma forma y
        geometría que la corregida, así que las cajas valen igual): la corrección fotométrica solo dentro del papel
        (``pre.vista``). La ``Pagina`` es la misma. ``LEGERE_VISTA_FOTO=0`` la apaga.

        Orden de operaciones (las cajas de la ``Pagina`` viven en píxeles de
        la imagen CORREGIDA que se devuelve; los pasos numerados de abajo son
        estos mismos):

        1. Orientación de página (0/90/180/270) y rotación física.
        2. Preprocesado: diagnóstico + corrección condicional (deskew, recetas).
        3-7. Núcleo OCR (``_ocr_nucleo``): detección adaptativa, recortes,
           reconocimiento + volteo verificado, filtro + re-OCR selectivo,
           orden de lectura y fusión.
        8. Escalafón de página: si la página queda con
           ``prop_conf_baja > NIVEL2_PROP_CONF_BAJA`` (página escaneada
           degradada de verdad) se reintenta UNA vez con la receta agresiva
           (``pre.corregir(nivel=2)``) y re-OCR completo, solo si la primera
           pasada tardó < ``NIVEL2_TIEMPO_MAX_S``; gana el resultado con más
           líneas buenas (empate → mayor confianza media, doble empate →
           se conserva el nivel 1). Diagnóstico: ``nivel2_intentado`` /
           ``nivel2_gano`` (siempre presentes) y, si se intentó, el costo del
           reintento completo en ``tiempos_ms["nivel2"]`` — el resto de
           ``tiempos_ms`` describe al intento GANADOR. ``LEGERE_NIVEL2=0`` o
           ``Legere(nivel2=False)`` lo apagan (``_nivel2_activo``); con
           ``LEGERE_PRE=0`` no aplica (sin corrección no hay receta nivel 2).
        """
        detector, reconocedor, orientacion = self._asegurar_motores()
        t_inicio = time.perf_counter()
        img = cruda.cargar_imagen()
        info_jpeg: dict = {}
        _JPEG_BLOQUES.set(False)
        if _previo is None:
            # JPEG muy comprimido (blocosidad sobre el umbral): se suaviza la rejilla de 8x8 antes de todo, a la
            # resolución nativa; una página sin rejilla sale INTACTA (mismo array). pre/jpeg.py
            img, info_jpeg = pre.jpeg.aplicar(img)
            _JPEG_BLOQUES.set(bool(info_jpeg.get("desbloqueada")))

        if _previo is not None:
            # la ruta directa de tickets ya orientó y diagnosticó la página: el hijo no lo repite
            img, angulo, giro, ms_orientacion, diag = _previo
        else:
            # 1. Orientación gruesa: la etiqueta es la rotación horaria que presenta
            #    la página; se corrige con rot90 antihorario y se registra en la
            #    Transformacion lo APLICADO en sentido horario (contrato tipos.py).
            #    Se hace UNA sola vez: vale para ambos niveles del escalafón.
            t = time.perf_counter()
            if giro_verificado_activo():
                # el clasificador está entrenado con páginas: en recortes y páginas dudosas propone giros falsos y
                # a veces falla en las giradas. Se gira solo si el rec lee mejor girado (motores/giro.py).
                angulo, giro = decidir_orientacion(
                    img, orientacion, lambda im: detectar_reducido(detector, im), reconocedor)
            else:
                angulo, giro = orientacion.pagina(img), {}
            if angulo:
                img = np.ascontiguousarray(np.rot90(img, k=angulo // 90))
            ms_orientacion = _ms(t)

        # 2. Diagnóstico + corrección (deskew fino y recetas solo si hacen
        #    falta). El diagnóstico también se calcula UNA vez: las banderas
        #    son las mismas para la receta nivel 1 y la nivel 2 (cambia la
        #    dosis, no el disparador). LEGERE_PRE=0 (ablación de benchmark)
        #    salta la corrección: el diagnóstico se calcula igual, la imagen
        #    queda tal cual. ``img`` (orientada, sin corregir) se conserva
        #    como base del posible reintento: si no hubo rotación es el mismo
        #    array de la ``PaginaCruda`` (cero RAM extra).
        dpi_efectivo = int(base.get("dpi_efectivo") or 0)
        nativo2 = None
        if _previo is None and _NATIVA.get() and _pagina_pre_nativo_activo():
            nativo2 = self._pagina_nativa_con_pre(img, cruda, hotwords, info_jpeg, dpi_efectivo)
        if nativo2 is not None:
            # LEGERE_MOTOR=pagina + LEGERE_PAGINA_PRE=1: preprocesado, detección, lectura, orden y filtro en UNA llamada nativa
            corregida, transformacion, intento, diag, ms_pre = nativo2
            pre_activo = True
            registro_vista = None
        else:
            t = time.perf_counter()
            if _previo is None:
                diag = pre.diagnosticar(img, exif_camara=getattr(cruda, "exif_camara", False), cjk=self._cjk,
                                       modelos_dir=self._modelos_dir)
                if info_jpeg:
                    diag["jpeg"] = info_jpeg
                if self._auto_recibo_directo:
                    directo = self._recibo_directo(cruda, base, hotwords, detector, (img, angulo, giro, ms_orientacion, diag))
                    if directo is not None:
                        return directo
            pre_activo = _pre_activo() and not self._sin_pre
            if pre_activo and info_jpeg.get("desbloqueada") and pre.jpeg.sin_pre():
                pre_activo = False
            registro_vista: dict | None = {} if _VISTA.get() else None      # id(imagen corregida) -> (imagen, datos de ``pre.corregir``)
            if pre_activo:
                corregida, transformacion = _corregir_con_vista(registro_vista, img, diag, modelos_dir=self._modelos_dir)
            else:
                corregida, transformacion = img, Transformacion()
                diag["pre_desactivado"] = True
            ms_pre = _ms(t)

            dpi_efectivo = int(base.get("dpi_efectivo") or 0)
            intento = self._ocr_nucleo(corregida, dpi_efectivo, hotwords)
        contraprueba: dict = {}
        if pre_activo and diag.get("cjk") and diag.get("ruidosa") and _cjk_contraprueba_activa():
            # CJK «ruidosa»: la mediana 3x3 gana con ruido blanco y pierde con textura de papel (según la escritura y
            # el trazo; ningún indicador del fondo separa los casos). Se lee también sin ella y se queda la lectura
            # de mayor confianza (por caracteres); empate → la de la mediana. benchmark/idiomas/RESULTADOS-cjkruido2-oct21.md
            t = time.perf_counter()
            sin_mediana, transformacion_sm = _corregir_con_vista(registro_vista, img, dict(diag, ruidosa=False), modelos_dir=self._modelos_dir)
            if not (sin_mediana.shape == corregida.shape and np.array_equal(sin_mediana, corregida)):
                alterno = self._ocr_opcional(sin_mediana, dpi_efectivo, hotwords)
                gano_sm = _confianza_por_caracter(alterno) > _confianza_por_caracter(intento)
                contraprueba = {"cjk_contraprueba": True, "cjk_sin_mediana_gano": gano_sm}
                if gano_sm:
                    corregida, transformacion, intento = sin_mediana, transformacion_sm, alterno
                    diag["ruidosa"] = False
                intento.tiempos["cjk_contraprueba"] = _ms(t)
        if (pre_activo and "uvdoc" in (diag.get("foto_correccion") or []) and _foto_doble_activa(diag)
                and _confianza_por_caracter(intento) < FOTO_DOBLE_CONF):
            # Foto desabombada que sale floja: UVDoc empeora una cola de fotos (letra de ticket ampliada y borrosa, texto
            # partido, recorte que corta el pie). Se lee también SIN corrección de foto y se queda la de mejor puntaje
            # (confianza por carácter × densidad de importes); empate -> la corregida. benchmark/fotos/RESULTADOS-SDFOTO3-oct23.md
            t = time.perf_counter()
            diag_sin = {k: v for k, v in diag.items() if k not in ("foto_correccion", "foto_esquinas")}
            diag_sin["foto"] = False
            sin_foto, transformacion_sf = pre.corregir(img, diag_sin, modelos_dir=self._modelos_dir)
            alterno = self._ocr_opcional(sin_foto, dpi_efectivo, hotwords)
            # la lectura sin corrección solo compite si no perdió texto (una página casi vacía y «segura» no gana)
            gano_sf = (_n_caracteres(alterno) >= FOTO_DOBLE_TEXTO_MIN * _n_caracteres(intento)
                       and _puntaje_lectura(alterno) > _puntaje_lectura(intento))
            if gano_sf:
                corregida, transformacion, intento = sin_foto, transformacion_sf, alterno
                diag.pop("foto_correccion", None)
                diag["foto"] = False
            diag["foto_doble"] = {"sin_foto_gano": gano_sf}
            if not gano_sf and _foto_guarda_modo():
                dudosas = _lineas_dudosas_foto(intento, alterno, _foto_guarda_modo())
                if dudosas:
                    diag["foto_lineas_dudosas"] = dudosas
                    diag["foto_doble"]["lineas_dudosas"] = len(dudosas)
            intento.tiempos["foto_doble"] = _ms(t)
        if self._auto_cjk:
            cambio = self._idioma_auto(cruda, base, corregida, intento)
            if cambio is not None:
                return cambio
        if self._auto_recibo:
            cambio = self._recibo_auto(cruda, base, intento)
            if cambio is not None:
                return cambio
        nivel2 = {"nivel2_intentado": False, "nivel2_gano": False}

        # 8. Escalafón nivel 2 (solo páginas escaneadas: las nativas jamás
        #    entran a _pagina_ocr). Validado con GT en fase 0
        #    (benchmark/fase0/exp_nivel2.py); decisión en recetas.corregir.
        disparo = (intento.resumen["prop_conf_baja"] > NIVEL2_PROP_CONF_BAJA
                   and pre_activo and _nivel2_activo(self._perfil))
        if disparo and _sin_presupuesto_trabajo(len(intento.todas), "LEGERE_NIVEL2_LINEAS_MAX", NIVEL2_LINEAS_MAX):
            nivel2["nivel2_omitido_por_trabajo"] = True     # determinista: depende de la página, no de la carga
            _log.info("página %d: escalafón nivel 2 omitido por trabajo (%d líneas; "
                      "LEGERE_NIVEL2_LINEAS_MAX=0 quita el tope)", cruda.indice, len(intento.todas))
        elif disparo and _nivel2_sin_presupuesto(time.perf_counter() - t_inicio):
            nivel2["nivel2_omitido_por_tiempo"] = True      # red de seguridad: solo en casos patológicos
            _log.info("página %d: escalafón nivel 2 omitido por tiempo "
                      "(primera pasada %.1f s; LEGERE_NIVEL2_TIEMPO_MAX_S=0 quita el plazo)", cruda.indice,
                      time.perf_counter() - t_inicio)
        elif disparo:
            t = time.perf_counter()
            # la decisión del juez de color_legible que se registra es la de la imagen que SE USA: la del nivel 1 si el reintento no gana
            juez_n1 = {k: diag[k] for k in ("color_legible", "color_legible_juez") if k in diag}
            agresiva, transformacion_2 = _corregir_con_vista(registro_vista, img, diag, nivel=2, modelos_dir=self._modelos_dir)
            juez_n2 = {k: diag[k] for k in ("color_legible", "color_legible_juez") if k in diag}
            for k in ("color_legible", "color_legible_juez"):
                diag.pop(k, None)
            diag.update(juez_n1)
            if (agresiva.shape == corregida.shape
                    and np.array_equal(agresiva, corregida)):
                # ninguna receta sube de dosis con estas banderas: repetir el
                # OCR daría el mismo resultado — no se cuenta como intento
                _log.debug("página %d: escalafón nivel 2 omitido (la receta "
                           "agresiva no cambió la imagen)", cruda.indice)
            else:
                nivel2["nivel2_intentado"] = True
                reintento = self._ocr_opcional(agresiva, dpi_efectivo, hotwords)
                gano = _gana_nivel2(reintento, intento)
                if reintento.sin_memoria:
                    nivel2.update(nivel2_intentado=False, nivel2_omitido_por_memoria=True)
                _log.debug("página %d: escalafón nivel 2 %s (%d→%d líneas "
                           "buenas)", cruda.indice,
                           "gana" if gano else "no mejora",
                           intento.n_buenas, reintento.n_buenas)
                if gano:
                    nivel2["nivel2_gano"] = True
                    corregida, transformacion = agresiva, transformacion_2
                    intento = reintento
                    for k in ("color_legible", "color_legible_juez"):
                        diag.pop(k, None)
                    diag.update(juez_n2)
                intento.tiempos["nivel2"] = _ms(t)

        # 8a. Rescate fotométrico (opt-in, ``LEGERE_FOTOMETRIA_RESCATE=1``): en páginas de fotometría extrema (rango papel-tinta
        #     mínimo, subexpuesta, tinta tenue) se leen varias recetas de niveles/curvas y gana la de mayor confianza
        #     total, incluida la lectura que ya se tenía. Solo por diagnóstico (``DISPARA_POR_CONFIANZA``: la confianza baja sola no adoptó nunca
        #     en 150 páginas reales); hojas en blanco vetadas (``es_blanca``) y lecturas sin renglones (ruido) no se adoptan.
        #     Páginas sanas y bien leídas: ni se evalúa.
        rescate: dict = {}
        disparo_rescate = (pre_activo and _fotometria_rescate_activo()
                           and (rescate_pre.necesita_rescate(diag)
                                or (rescate_pre.DISPARA_POR_CONFIANZA
                                    and intento.resumen["prop_conf_baja"] > NIVEL2_PROP_CONF_BAJA))
                           and not _sin_presupuesto_trabajo(len(intento.todas), "LEGERE_RESCATE_LINEAS_MAX",
                                                            RESCATE_LINEAS_MAX)
                           and time.perf_counter() - t_inicio < RESCATE_TIEMPO_MAX_S)
        if disparo_rescate and rescate_pre.es_blanca(diag, intento.todas):
            disparo_rescate = False          # hoja en blanco: ni se sondea (todo lo que «rescataba» era ruido)
            rescate = {"rescate_vetada_blanca": True}
        if disparo_rescate:
            t = time.perf_counter()
            neutro = {**diag, "oscura": False, "lavada": False, "bajo_contraste": False, "tinta_tenue": False,
                      "iluminacion_desigual": False, "ruidosa": False, "borrosa": False}
            geom, transf_geom = pre.corregir(img, neutro, modelos_dir=self._modelos_dir)
            previo = rescate_pre.confianza_total(intento.todas)
            mejor_nombre, mejor_puntaje, mejor = "defecto", max(rescate_pre.PUNTAJE_MIN, previo * rescate_pre.GANANCIA_MIN), None
            rescate = {"rescate_intentado": True, "rescate_puntaje_previo": round(previo, 1)}
            leidas = 0
            rescate["rescate_motivo"] = ("diag" if rescate_pre.necesita_rescate(diag) else "") + (
                "+conf" if intento.resumen["prop_conf_baja"] > NIVEL2_PROP_CONF_BAJA else "")
            rescate["rescate_puntajes"] = {}
            if _rescate_sondeo_activo():
                # sondeo barato: recetas a página reducida + detección sin reconocer; lectura completa solo de las de mayor masa
                t_s = time.perf_counter()
                m0, orden, masas = rescate_pre.ordenar_por_sondeo(self._asegurar_motores()[0], corregida, geom)
                rescate["rescate_masa_base"] = round(m0, 1)
                rescate["rescate_masas"] = masas
                esc = min(1.0, rescate_pre.LADO_SONDEO / max(corregida.shape[0], corregida.shape[1], 1))
                rescate["rescate_masa_primera"] = round(esc * sum(
                    c[2] - c[0] for c in (l.caja for l in intento.todas if l.texto)
                    if (c[3] - c[1]) > 0 and (c[2] - c[0]) / (c[3] - c[1]) >= 2.0), 1)
                rescate["rescate_ms_sondeo"] = _ms(t_s)
                rescate["rescate_sondeadas"] = len(orden)
                elegidas = [n for _, n in orden[:rescate_pre.MAX_LECTURAS_SONDEO]]
                cands = sorted(rescate_pre.candidatas(geom, set(elegidas)), key=lambda c: elegidas.index(c[0])) if elegidas else []
            else:
                cands = rescate_pre.candidatas(geom)
            for nombre, cand in cands:
                r = self._ocr_opcional(cand, dpi_efectivo, hotwords)
                leidas += 1
                puntaje = rescate_pre.confianza_total(r.todas)
                rescate["rescate_puntajes"][nombre] = round(puntaje, 1)
                if puntaje > mejor_puntaje and rescate_pre.lectura_plausible(r.todas):
                    mejor_nombre, mejor_puntaje, mejor = nombre, puntaje, (cand, r)
                    if _rescate_sondeo_activo():
                        break
                if leidas >= rescate_pre.CANDIDATAS_SIN_EXITO and mejor is None and previo < rescate_pre.PUNTAJE_MIN:
                    break
            rescate["rescate_lecturas"] = leidas
            if mejor is not None:
                corregida, intento = mejor
                transformacion = transf_geom
            rescate["rescate_receta"] = mejor_nombre
            intento.tiempos["rescate"] = _ms(t)

        # 8a2. Deconvolución con el OCR como juez de la PSF (``LEGERE_DESENFOQUE=tv_jpsf|auto``, ver ``pre.deconvolucion``).
        #      ``tv_jpsf``: sobre la imagen corregida, si la compuerta de borrosidad abre (nítida: sale TAL CUAL). ``auto`` (híbrido):
        #      el L0 ya corrió dentro de ``pre.corregir``; el juez entra solo si el L0 actuó y la lectura sigue floja, y parte de la
        #      imagen orientada ORIGINAL (no de la salida del L0). En ambos gana la lectura de mayor confianza total (la previa incluida).
        deconv: dict = {}
        modo_dc = deconv_pre.modo_deconv()
        if (pre_activo and modo_dc != "0" and not rescate.get("rescate_vetada_blanca")
                and not _sin_presupuesto_trabajo(len(intento.todas), "LEGERE_DECONV_LINEAS_MAX", DECONV_LINEAS_MAX)
                and (modo_dc == "1" or (isinstance(diag.get("desenfoque"), dict) and diag["desenfoque"].get("tipo") in ("gauss", "mov")
                                        and intento.resumen["prop_conf_baja"] > NIVEL2_PROP_CONF_BAJA))
                and self._cabe_ort(corregida)):
            t = time.perf_counter()
            base_dc = corregida if modo_dc == "1" else img
            img_dc, psf_dc, diag_dc = deconv_pre.deconvolver(
                base_dc, self._asegurar_motores()[:2], modo=modo_dc,
                escala_previa=float(transformacion.escala) if modo_dc == "1" else 1.0)
            if _NATIVA.get():
                self._soltar_ort()      # la relectura va al motor: esperaría por su propia reserva, que cuenta como en vuelo
            cajas_base_dc = diag_dc.pop("_cajas_base", None)
            lectura_dc = diag_dc.pop("_img_lectura", None)       # luminancia deconvuelta para el OCR (el croma original solo va a la salida)
            deconv = {"deconv_intentado": True, **{f"deconv_{k}": v for k, v in diag_dc.items() if k != "deconv"}}
            if psf_dc is not None:
                if modo_dc == "1":
                    cand_dc, transf_dc = img_dc, transformacion         # mismo tamaño: la Transformacion no cambia
                else:
                    cand_dc, transf_dc = pre.corregir(img_dc, diag, modelos_dir=self._modelos_dir)
                previo_dc = rescate_pre.confianza_total(intento.todas)
                r_dc = self._ocr_opcional(lectura_dc if lectura_dc is not None and modo_dc == "1" else cand_dc, dpi_efectivo, hotwords)
                if cajas_base_dc is not None:
                    r_dc, n_sueltos = _quitar_sueltos(r_dc, cajas_base_dc)
                    if n_sueltos:
                        deconv["deconv_sueltos"] = n_sueltos
                nuevo_dc = rescate_pre.confianza_total(r_dc.todas)
                deconv["deconv_puntaje_previo"] = round(previo_dc, 1)
                deconv["deconv_puntaje"] = round(nuevo_dc, 1)
                if nuevo_dc > previo_dc * deconv_pre.GANANCIA_RELECTURA:
                    if deconv_pre.SALIDA_ZONAS and modo_dc == "1":
                        cand_dc = deconv_pre.componer_zonas(cand_dc, base_dc, [ln.caja for ln in r_dc.todas if ln.texto.strip()],
                                                                 deconv_pre.largo_psf(psf_dc))
                    corregida, transformacion, intento = cand_dc, transf_dc, r_dc
                    deconv["deconv_aplicada"] = True
            intento.tiempos["deconv"] = _ms(t)

        # 8b. Pliegues (opt-in ``LEGERE_PLIEGUES``): si el polígono de >= 3 líneas no es recto la página
        #     tiene un pliegue. ``1``/``columnas``: se rectifican las columnas (sin modelo) y gana la lectura
        #     con más confianza total; ``uvdoc``: se despliega con UVDoc (criterio de confianza media).
        pliegue: dict = {}
        modo_pliegue = _pliegues_modo()
        if modo_pliegue:
            pliegue = {"pliegue_intentado": False}
            try:
                if modo_pliegue == "uvdoc":
                    alt = lineas_curvas.desplegar_pagina(corregida, detector, intento.limite_det, self._modelos_dir)
                    candidatas = [] if alt is None else [(alt, None)]
                elif lineas_curvas.contar_no_rectas(
                        detector, corregida, intento.limite_det) >= lineas_curvas.MIN_LINEAS_PLIEGUE:
                    # dos candidatas: (A) la imagen ya corregida rectificada por columnas y (B) la imagen
                    # ORIENTADA sin corregir rectificada y vuelta a preprocesar (el preprocesado ve las líneas
                    # rectas). Cada página prefiere una; gana la de más confianza total.
                    candidatas = [(columnas.rectificar_columnas(corregida), None)]
                    cruda_rect = columnas.rectificar_columnas(img)
                    if pre_activo:
                        diag_rect = pre.diagnosticar(cruda_rect, exif_camara=getattr(cruda, "exif_camara", False), cjk=self._cjk,
                                   modelos_dir=self._modelos_dir)
                        candidatas.append(pre.corregir(cruda_rect, diag_rect, modelos_dir=self._modelos_dir))
                    else:
                        candidatas.append((cruda_rect, Transformacion()))
                else:
                    candidatas = []
            except (cv2.error, ValueError):
                candidatas = []
            if candidatas:
                t = time.perf_counter()
                gano = False
                mejor_img, mejor_tr, mejor = None, None, intento
                for alternativa, transformacion_alt in candidatas:
                    reintento = self._ocr_opcional(alternativa, dpi_efectivo, hotwords)
                    if modo_pliegue == "uvdoc":
                        mejora = lineas_curvas.gana_despliegue(
                            intento.n_buenas, intento.resumen.get("confianza_media"),
                            reintento.n_buenas, reintento.resumen.get("confianza_media"))
                    else:
                        mejora = _confianza_total(reintento) > _confianza_total(mejor)
                    if mejora:
                        gano, mejor_img, mejor_tr, mejor = True, alternativa, transformacion_alt, reintento
                pliegue = {"pliegue_intentado": True, "pliegue_gano": gano, "pliegue_modo": modo_pliegue}
                if gano:
                    corregida, intento = mejor_img, mejor
                    if mejor_tr is not None:
                        transformacion = mejor_tr
                intento.tiempos["pliegue"] = _ms(t)

        # 9. Escalada selectiva (opt-in): la página que sigue con muchas líneas de baja confianza
        #    se repite ENTERA con el detector grande (det_server); el resultado lo reemplaza.
        #    Medido con base det_mobile: la brecha con det_server era texto que det_mobile no
        #    detectaba en páginas muy degradadas; añadir solo las cajas de det_server no sirve.
        escalada: dict = {}
        activa, umbral_esc = _escalada_config(self._perfil)
        if activa:
            previa = intento.resumen["prop_conf_baja"]
            escalada = {"escalada_intentada": False}
            dispara, motivo_esc, info_gate = _escalada_dispara(self._perfil, intento, previa, umbral_esc)
            escalada.update(info_gate)
            if dispara and not self._escalada_disponible():
                dispara = False
                escalada["escalada_sin_modelo"] = True
            if dispara:
                t = time.perf_counter()
                modo_esc = _escalada_modo(self._perfil)
                info_reg: dict = {}
                por_regiones = False
                if modo_esc == "regiones":
                    grande, info_reg = self._escalar_regiones(corregida, dpi_efectivo, hotwords, intento)
                    por_regiones = grande is not None
                else:
                    grande = None
                if grande is None:      # modo pagina, o regiones que cubren casi toda la página
                    grande = self._ocr_nucleo(corregida, dpi_efectivo, hotwords,
                                              detector_perfil=self._asegurar_detector_escalada())
                ms_esc = _ms(t)
                eleccion = _escalada_eleccion(self._perfil)
                # las regiones ya se eligieron una a una (solo reemplazan si leen más): no hay segunda elección
                gano = (info_reg.get("escalada_regiones_ganadas", 0) > 0 if por_regiones
                        else eleccion == "reemplazar" or _gana_escalada(grande, intento))
                if gano:
                    intento = grande
                intento.tiempos["escalada"] = ms_esc
                escalada = {"escalada_intentada": True, "escalada_detector": ESCALADA_DET_MODELO,
                            "escalada_motivo": motivo_esc, **info_gate,
                            "escalada_prop_conf_baja_previa": previa, "escalada_modo": modo_esc,
                            "escalada_eleccion": eleccion, "escalada_gano": bool(gano), **info_reg}

        # 9b. Relectura de las fotos (opt-in ``LEGERE_FOTO_RELECTURA``): estabilidad de cada renglón dudoso ante variantes
        #     baratas del recorte; el escritor del PDF transcrito deja como imagen los inestables (benchmark/fotos).
        if (_entorno.booleano("LEGERE_FOTO_RELECTURA", False)
                and (diag.get("foto") or diag.get("foto_correccion"))):
            from .post import relectura_foto
            t = time.perf_counter()
            diag["foto_relectura"] = relectura_foto.inestabilidad_lineas(
                self._asegurar_motores()[1], corregida, intento.todas)
            intento.tiempos["foto_relectura"] = _ms(t)

        transformacion.rotacion = (360 - angulo) % 360
        alto, ancho = corregida.shape[:2]
        tiempos = {"orientacion": ms_orientacion, "pre": ms_pre,
                   **intento.tiempos}
        diagnostico = {**base, **diag, "orientacion_grados": angulo, **giro,
                       "n_dudosas": intento.n_dudosas,
                       "n_volteadas": intento.n_volteadas,
                       **intento.reocr,
                       **intento.beam,
                       **nivel2,
                       **contraprueba,
                       **rescate,
                       **deconv,
                       **pliegue,
                       **escalada,
                       "dpi_deteccion": _dpi_deteccion(dpi_efectivo,
                                                       intento.limite_det,
                                                       alto, ancho),
                       "umbral_confianza": self._perfil.umbral_confianza,
                       **intento.resumen,
                       "tiempos_ms": tiempos}
        pagina = Pagina(indice=cruda.indice, ancho=ancho, alto=alto,
                        lineas=intento.todas, transformacion=transformacion,
                        origen_texto="ocr", diagnostico=diagnostico)
        from .consenso.vlm import url_vlm
        if url_vlm(self._vlm):
            from .consenso import aplicar_consenso
            pagina, _ = aplicar_consenso(pagina, corregida, self._vlm)
        pagina.calidad = _calidad_pagina(corregida, pagina, transformacion, img)
        if self._codigos:
            _codigos.anotar_pagina(pagina, corregida)
        if self._casillas:
            from legereocr import casillas as _casillas
            _casillas.anotar_pagina(pagina, corregida)
        if self._sellos:
            from legereocr import sellos as _sellos
            _sellos.anotar_pagina(pagina, corregida, self._asegurar_motores())
        if self._firmas_visuales:
            from legereocr import firmado as _firmado
            _firmado.anotar_pagina(pagina, corregida, modelos_dir=self._modelos_dir, perfil=self._perfil,
                                   rotulos=self._rotulos_firma)
        _log.debug("página %d: %d líneas (%d dudosas, %d volteadas, "
                   "%d rescatadas por re-OCR)", cruda.indice,
                   len(intento.todas), intento.n_dudosas, intento.n_volteadas,
                   intento.reocr["n_reocr_rescatadas"])
        entrada_vista = (registro_vista or {}).get(id(corregida))
        if entrada_vista is not None and entrada_vista[0] is corregida:
            # solo si la imagen final es una que salió de ``pre.corregir`` con su geo (otras rutas del escalafón cambian los píxeles)
            from legereocr.pre.vista import vista_de
            corregida = vista_de(corregida, entrada_vista[1],
                                 [tuple(ln.caja) for ln in pagina.lineas if ln.texto.strip()])
        return pagina, corregida

    def _pagina_nativa_aplica(self, hotwords: list[str] | None) -> bool:
        """¿Este intento puede ir al motor nativo (``LEGERE_MOTOR=pagina``)? Solo el camino que el motor porta entero:
        perfil ``equilibrado`` con los modelos latinos de siempre, sin beam, sin hotwords y sin los modos opt-in de recorte."""
        p = self._perfil
        if getattr(p, "motor", "") != "pagina" or self._pagina_nat is False:
            return False
        if (p.nombre != "equilibrado" or p.det_modelo != "det_v6_tiny" or p.rec_modelo != "rec_latin"
                or getattr(p, "dispositivo", "auto") not in ("auto", "cpu") or p.int8 or p.rec_int8 or p.det_int8):
            return False
        if hotwords or self._cjk or _beam_modo(p) != "off" or self._idioma_fuera_del_latino():
            return False
        if (partir_huecos_activo() or modo_invertido() != "off" or not ajuste_vertical_activo()
                or not partir_reglas_activo() or _JPEG_BLOQUES.get() or vistas_configuradas()):
            return False
        return abs(float(p.umbral_confianza) - 0.5) < 1e-9

    def _idioma_fuera_del_latino(self) -> bool:
        return bool(self._idioma) and self._idioma not in ("es", "en", "fr", "pt", "it", "de", "ca", "la")

    def _asegurar_pagina_nativa(self):
        """``PaginaNativa`` de esta instancia (una vez) o ``None`` si no se puede (módulo ausente, modelos)."""
        valor = self._pagina_nat
        if valor is None:
            with self._candado_nativa:
                if self._pagina_nat is None:
                    self._verificar_abierto()
                    try:
                        from legereocr.motores import pagina_nativa as pn
                        from legereocr.motores.sesiones import trabajadores_propio

                        # todo archivo que el motor abre (también uvdoc), una vez por proceso
                        pn.verificar_archivos(self._modelos_dir, self._perfil.rec_modelo)
                        total = trabajadores_propio(self._perfil)
                        entorno = os.environ.get("LEGERE_PAGINA_HILOS", "").strip()
                        hilos_pool = int(entorno) if entorno.isdigit() and int(entorno) > 0 else max(
                            1, int(getattr(self._perfil, "intra_op", 1) or 1))
                        self._pagina_nat = pn.PaginaNativa(self._modelos_dir, self._perfil.umbral_confianza, total,
                                                           hilos_pool)
                    except BaseException as exc:      # noqa: BLE001 - el pánico de pyo3 no deriva de Exception
                        if not (isinstance(exc, _errores_nativa_arranque()) or _es_panico_nativo(exc)):
                            raise
                        _log.warning("LEGERE_MOTOR=pagina: el motor nativo no está disponible (%s: %s); "
                                     "se usa el camino de siempre", type(exc).__name__, _recortar(exc))
                        self._pagina_nat = False
            valor = self._pagina_nat
        self._verificar_abierto()
        return valor or None

    def _leer_nativa(self, nativa, img: np.ndarray, limite_det: int, **opciones) -> dict | None:
        """``nativa.leer(...)`` o ``None``: la página sigue por el camino de siempre y ya no vuelve al motor nativo.

        - La página que el motor no lee (``RuntimeError("página: …")``, p. ej. pasa ``TESELA_MAX_CAJAS`` o
          ``TESELA_MAX_RECORTES``), la que rechaza por forma o tamaño (``ValueError``), la que pasa su tope fijo
          de píxeles o la que no cabe bajo el tope de memoria del proceso (``SinMemoria``, el motor
          aborta el proceso si una reserva falla): aviso y respaldo; el motor sigue con las demás.
        - Un pánico de Rust (``pyo3_runtime.PanicException`` deriva de ``BaseException``) o cualquier otro error
          del motor: aviso, respaldo y el motor queda apagado para esta instancia (tras un pánico su estado no está
          garantizado). ``KeyboardInterrupt`` y ``SystemExit`` nunca se tragan."""
        from legereocr.motores.pagina_nativa import (MAX_PIXELES_LLAMADA, PaginaSinMemoria, SinMemoria, es_corte,
                                                     es_sin_memoria)

        alto, ancho = img.shape[:2]
        if alto * ancho > MAX_PIXELES_LLAMADA:
            self._respaldo_nativa("tamano", f"{ancho}x{alto} px pasa el tope de {MAX_PIXELES_LLAMADA} del motor")
            return None
        # el presupuesto del documento (``LEGERE_MAX_SEGUNDOS``, en el servicio el 80 % del plazo) corta la llamada
        # en vuelo, con su gracia, sin matar el proceso
        presupuesto = _PRESUPUESTO_NATIVA.get()
        restante = presupuesto.restante_corte() if presupuesto is not None else None
        if restante is not None and restante <= 0:
            raise _CorteNativo(presupuesto, "trabajo cancelado" if presupuesto.cancelado
                               else "el presupuesto ya había vencido")
        plazo_ms = 0 if restante is None else max(1, math.ceil(restante * 1000))
        # con el corte del trabajo (servicio), cancelarlo levanta la ``Cancelacion`` de esta llamada en vuelo
        corte = presupuesto.corte if presupuesto is not None else None
        if corte is not None:
            opciones["corte"] = corte
        try:
            return nativa.leer(img, limite_det, plazo_ms=plazo_ms, **opciones)
        except BaseException as exc:      # noqa: BLE001 - el pánico de pyo3 no deriva de Exception
            panico = _es_panico_nativo(exc)
            if not panico and not isinstance(exc, Exception):
                raise
            self._verificar_abierto()     # cerrada a mitad de la llamada: el error de siempre, no un respaldo
            if not panico and presupuesto is not None and es_corte(exc):
                # la página no se relee por Python (pasaría el plazo): sale como la marca del resultado parcial
                raise _CorteNativo(presupuesto, str(exc)) from None
            if panico:
                motivo = "panico"
            elif isinstance(exc, SinMemoria) or es_sin_memoria(exc):
                # no cabe bajo el tope del proceso (el motor no llegó a reservar); el motor no consiguió
                # una reserva (Tesela: error limpio, no aborto). La página va por Python; el motor sigue.
                motivo = "memoria"
                soltar = getattr(nativa, "soltar_reservas", None)
                if callable(soltar) and not isinstance(exc, SinMemoria):
                    soltar()
                try:
                    self._reservar_ort(nativa, alto, ancho)
                except PaginaSinMemoria:
                    self._contar_respaldo("memoria_sin_respaldo")
                    raise
            elif isinstance(exc, RuntimeError) and str(exc).startswith("página:"):
                motivo = "pagina"
            elif isinstance(exc, ValueError):
                motivo = "entrada"
            else:
                motivo = "motor"
            self._respaldo_nativa(motivo, f"{type(exc).__name__}: {_recortar(exc)}",
                                  apagar=motivo in ("panico", "motor"))
            return None

    def _contar_respaldo(self, motivo: str) -> None:
        with self._candado_nativa:
            self._respaldos_nativa[motivo] = self._respaldos_nativa.get(motivo, 0) + 1

    def _reservar_ort(self, nativa, alto: int, ancho: int) -> None:
        """Antes de cargar o usar ORT con el motor residente, bajo un tope que mata: la reserva dura lo que dure la
        página (nivel 2 incluido), o ``PaginaSinMemoria`` si no cabe. Sin esos topes no hace nada."""
        admitir = getattr(nativa, "admitir_respaldo", None)
        if _RESERVA_ORT.get() is None and callable(admitir):
            reservado = admitir(alto, ancho)
            if reservado:
                _RESERVA_ORT.set((nativa, reservado))

    @staticmethod
    def _soltar_ort() -> None:
        reserva = _RESERVA_ORT.get()
        if reserva is not None:
            _RESERVA_ORT.set(None)
            reserva[0].soltar_respaldo(reserva[1])

    def _cabe_ort(self, img: np.ndarray) -> bool:
        """¿Un paso opcional que usa ORT directamente cabe? (El que no, se omite: la lectura que ya hay queda.)"""
        from legereocr.motores.pagina_nativa import PaginaSinMemoria

        if self._pagina_nat:
            try:
                self._reservar_ort(self._pagina_nat, *img.shape[:2])
            except PaginaSinMemoria as exc:
                _log.warning("LEGERE_MOTOR=pagina: paso opcional omitido (%s)", _recortar(exc))
                return False
        return True

    def _ocr_opcional(self, img: np.ndarray, dpi_efectivo: int, hotwords: list[str] | None = None) -> "_IntentoOcr":
        """``_ocr_nucleo`` de un reintento (nivel 2, deconvolución, rescate…). El que no cabe bajo un tope que mata
        da una lectura vacía, que no gana a ninguna, en vez de tirar el texto que la página ya tiene."""
        from legereocr.motores.pagina_nativa import PaginaSinMemoria

        try:
            return self._ocr_nucleo(img, dpi_efectivo, hotwords)
        except PaginaSinMemoria as exc:
            _log.warning("LEGERE_MOTOR=pagina: reintento omitido (%s); queda la lectura anterior", _recortar(exc))
            return _IntentoOcr(todas=[], n_dudosas=0, n_volteadas=0, reocr=dict(_REOCR_CEROS), limite_det=0,
                               resumen=post.resumen_confianza([]), sin_memoria=True)

    def _respaldo_nativa(self, motivo: str, detalle: str, apagar: bool = False) -> None:
        with self._candado_nativa:
            self._respaldos_nativa[motivo] = self._respaldos_nativa.get(motivo, 0) + 1
            if apagar and self._pagina_nat:
                # sin cerrar(): otras páginas en vuelo pueden estar usándolo; se libera con su última referencia
                self._pagina_nat = False
        _NATIVA.set(False)     # el resto de ESTA página (escalón 1, nivel 2) va por Python; ``_procesar_pagina`` lo restaura
        _log.warning("LEGERE_MOTOR=pagina: el motor nativo no leyó la página (%s; %s): se lee por el camino de "
                     "siempre%s", motivo, detalle, " y el motor nativo queda apagado en esta instancia" if apagar else "")

    def _pagina_nativa_con_pre(self, img: np.ndarray, cruda, hotwords: list[str] | None, info_jpeg: dict,
                               dpi_efectivo: int):
        """Escalón 2 de ``LEGERE_MOTOR=pagina``: el preprocesado nativo y el OCR en una llamada. Devuelve
        ``(corregida, transformacion, intento, diag, ms_pre)`` o ``None`` si la página debe seguir el camino de siempre
        (foto, oscura, lavada, de poco contraste, tinta tenue o borrosa; letra diminuta; ticket candidato; o una lectura
        que dispararía el escalafón nivel 2)."""
        if (getattr(self, "_sin_pre", False) or not _pre_activo() or info_jpeg.get("desbloqueada") or _VISTA.get()
                or getattr(cruda, "exif_camara", False) or (dpi_efectivo and dpi_efectivo < PAGINA_PRE_DPI_MIN)
                or _fotometria_rescate_activo() or _pliegues_modo() or _escalada_config(self._perfil)[0]
                or not self._pagina_nativa_aplica(hotwords)):
            return None
        if self._auto_recibo_directo and recibo_auto.pasa_filtros_baratos(img.shape[0], img.shape[1]):
            return None
        from legereocr.motores.pagina_nativa import MAX_LADO_PRE, lineas_de

        if max(img.shape[:2]) > MAX_LADO_PRE:
            return None     # el pre nativo la reduciría a su lado fijo y el de Python no
        nativa = self._asegurar_pagina_nativa()
        if nativa is None:
            return None
        t = time.perf_counter()
        res = self._leer_nativa(nativa, img, 0, dpi=dpi_efectivo, pre=True, devolver_imagen=True, estricto=True)
        if res is None:
            return None
        ms = _ms(t)
        info = res.get("pre") or {}
        if info.get("rechazada") or res.get("imagen") is None:
            return None
        corregida = res["imagen"]
        alto, ancho = corregida.shape[:2]
        todas, n_dudosas, n_volteadas = lineas_de(res)
        intento = _IntentoOcr(todas=todas, n_dudosas=n_dudosas, n_volteadas=n_volteadas, reocr=dict(_REOCR_CEROS),
                              beam={}, limite_det=_limite_deteccion(self._perfil, dpi_efectivo, alto, ancho),
                              tiempos={"nativa": ms, "nativa_pagina": round(res["ms"], 1)},
                              resumen=post.resumen_confianza(todas))
        if _nivel2_activo(self._perfil) and intento.resumen["prop_conf_baja"] > NIVEL2_PROP_CONF_BAJA:
            return None                     # el escalafón nivel 2 necesita el preprocesado de Python: camino de siempre
        transformacion = Transformacion(deskew_grados=float(info.get("deskew_grados", 0.0)))
        diag = {"pre_nativo": True, **({"jpeg": info_jpeg} if info_jpeg else {}), "skew_estimado_grados": float(info.get("skew", 0.0)),
                **{k: bool(info.get(k, False)) for k in ("ruidosa", "iluminacion_desigual")}}
        return corregida, transformacion, intento, diag, 0.0

    def _ocr_nucleo_nativo(self, img: np.ndarray, dpi_efectivo: int) -> "_IntentoOcr":
        """``_ocr_nucleo`` en una sola llamada nativa; si el motor no está, el camino de siempre."""
        nativa = self._asegurar_pagina_nativa()
        if nativa is None:
            return self._ocr_nucleo(img, dpi_efectivo, None, _sin_nativa=True)
        from legereocr.motores.pagina_nativa import lineas_de

        t = time.perf_counter()
        alto, ancho = img.shape[:2]
        limite_det = _limite_deteccion(self._perfil, dpi_efectivo, alto, ancho)
        res = self._leer_nativa(nativa, img, limite_det)
        if res is None:
            return self._ocr_nucleo(img, dpi_efectivo, None, _sin_nativa=True)
        ms_nativo = _ms(t)
        todas, n_dudosas, n_volteadas = lineas_de(res)
        return _IntentoOcr(todas=todas, n_dudosas=n_dudosas, n_volteadas=n_volteadas, reocr=dict(_REOCR_CEROS),
                           beam={}, limite_det=limite_det,
                           tiempos={"nativa": ms_nativo, "nativa_pagina": round(res["ms"], 1)},
                           resumen=post.resumen_confianza(todas))

    def _ocr_nucleo(self, img: np.ndarray, dpi_efectivo: int,
                    hotwords: list[str] | None = None, *,
                    detector_perfil: tuple[Detector, Perfil] | None = None,
                    _sin_nativa: bool = False) -> "_IntentoOcr":
        """Pasos 3-7 del pipeline sobre una imagen YA corregida (un intento).

        ``_pagina_ocr`` lo ejecuta con la receta nivel 1 y, si el escalafón lo
        pide, otra vez con la nivel 2 — por eso devuelve el resultado COMPLETO
        del intento (líneas finales con dudosas al final, contadores, resumen
        de confianza y tiempos por etapa) listo para comparar y ensamblar.

        Con el beam activo (``_beam_modo``: "dudosas"/"siempre") el flujo sigue
        siendo greedy para TODO y el beam re-decodifica SOLO lo pedido, sin
        recomputar inferencia: el reconocedor expone la matriz CTC por línea
        (``devolver_logits``) y ``_beam_lineas`` la decodifica con los
        ``hotwords`` del documento (paso 5.5, antes del filtro — una dudosa
        rescatada por hotword entra al filtro ya corregida); las relecturas
        del re-OCR pasan por el mismo beam dentro de ``_reocr_dudosas``.
        """
        if detector_perfil is None and not _sin_nativa and _NATIVA.get() and self._pagina_nativa_aplica(hotwords):
            return self._ocr_nucleo_nativo(img, dpi_efectivo)
        detector, reconocedor, orientacion = self._asegurar_motores()
        perfil_det = self._perfil
        if detector_perfil is not None:     # escalada: detector grande y su lado/tiling
            detector, perfil_det = detector_perfil
        modo_beam = _beam_modo(self._perfil)
        decodificador = None
        if modo_beam != "off":
            try:
                decodificador = self._asegurar_beam()
            except ImportError as exc:    # beam pedido (LEGERE_BEAM/beam=) sin pyctcdecode: greedy con aviso
                if not self._aviso_beam_sin_paquete:
                    self._aviso_beam_sin_paquete = True
                    _log.warning("beam=%s pedido pero falta un paquete opcional (%s): se usa el greedy", modo_beam, exc)
                modo_beam = "off"
        con_logits = {"devolver_logits": True} if decodificador is not None else {}
        tiempos: dict[str, float] = {}
        alto, ancho = img.shape[:2]

        # 3. Detección con lado adaptado al DPI efectivo: a lado fijo 960 una
        #    A4 a 300 DPI queda a ~78 DPI de detección y el texto de cuerpo
        #    (~8 px) es invisible para DBNet (validación: tablas/montos/firmas con 0
        #    cajas). El DPI de detección resultante queda en el diagnóstico.
        t = time.perf_counter()
        limite_det = _limite_deteccion(perfil_det, dpi_efectivo, alto, ancho)
        cajas = detector.detectar(img, limite_lado=limite_det)
        memo_recortes = MemoRecortes(recortar_caja)
        if partir_reglas_activo():
            # una caja que incluye la regla vertical de una celda se lee como
            # «|», «[» o «(», o une dos celdas: se parte en la regla
            cajas = partir_en_reglas(img, cajas, memo_recortes, cjk=self._cjk)
        tiempos["det"] = _ms(t)

        # 4. Recortes warpeados UNA sola vez (compartidos por textline_ori y el
        #    reconocedor) + candidatas a estar boca abajo (solo PROPUESTAS).
        t = time.perf_counter()
        recortes = [memo_recortes.recortar(img, caja) for caja in cajas]
        memo_recortes = None
        if modo_invertido() != "off":
            recortes = [normalizar_polaridad(rc) for rc in recortes]     # antes del ajuste: asume tinta oscura
        if ajuste_vertical_activo() and not _JPEG_BLOQUES.get():
            # (con la página desbloqueada el ajuste a la tinta toma el ruido de los bloques por trazo: medido en JPEG
            # de calidad 4-15, benchmark/restauracion/fotometria/RESULTADOS-jpeg-oct28.md)
            # la caja del detector es más alta que el texto (más a menor DPI de
            # detección): el recorte se ajusta a la banda de tinta para que el
            # rec vea la misma razón texto/alto (asteriscos, montos)
            recortes = [ajustar_vertical(rc) for rc in recortes]
        if partir_huecos_activo():
            # justificado en columnas angostas: el rec lee los huecos anchos
            # como «_» o pega las palabras, así que se parte en ellos
            cajas_origen = cajas
            cajas, recortes, grupos_huecos = partir_en_huecos(cajas, recortes, con_grupos=True)
        p180: dict[int, float] = {}
        candidatas_180 = _candidatas_volteo(recortes, orientacion, p180)
        tiempos["ori_lineas"] = _ms(t)

        # 5. Reconocimiento CTC + volteo 180° verificado: las candidatas se
        #    reconocen también volteadas y gana el sentido con más confianza.
        t = time.perf_counter()
        lineas_rec = reconocedor.reconocer(img, cajas, recortes=recortes,
                                           **con_logits)
        if _JPEG_BLOQUES.get():
            self._leer_escalonado(reconocedor, img, cajas, recortes, lineas_rec)
        n_volteadas = _aplicar_volteo_verificado(candidatas_180, cajas, recortes,
                                                 lineas_rec, reconocedor, img,
                                                 devolver_logits=bool(con_logits))
        if _rescate_activo():
            n_volteadas += _aplicar_volteo_verificado(
                _candidatas_rescate(lineas_rec, recortes, set(candidatas_180), p180),
                cajas, recortes, lineas_rec, reconocedor, img,
                devolver_logits=bool(con_logits), piso=PISO_RESCATE)
        del recortes
        releer_con_vistas(reconocedor, img, cajas, lineas_rec, devolver_logits=bool(con_logits))
        tiempos["rec"] = _ms(t)
        reunir = partir_huecos_activo() and reunir_activo() and len(cajas) != len(cajas_origen)

        # 5.5. Beam selectivo: re-decodifica las matrices CTC ya
        #    calculadas — "dudosas" solo bajo el umbral, "siempre" todas.
        beam = {}
        if decodificador is not None:
            t = time.perf_counter()
            umbral_beam = (None if modo_beam in ("siempre", "texto")
                           else self._perfil.umbral_confianza)
            beam = _beam_lineas(lineas_rec, decodificador, hotwords, umbral_beam,
                                solo_texto=modo_beam == "texto")
            tiempos["beam"] = _ms(t)
        if reunir:
            lineas_rec = reunir_piezas(lineas_rec, grupos_huecos)
        lineas = [_a_linea(rec) for rec in lineas_rec]

        # 6. Filtro por confianza + re-OCR selectivo: las dudosas con contenido
        #    se reintentan a mayor resolución ANTES de ordenar
        #    — las rescatadas entran al orden de lectura como cualquier buena.
        t = time.perf_counter()
        buenas, dudosas = post.filtrar(lineas, self._perfil.umbral_confianza)
        reocr = dict(_REOCR_CEROS)
        if dudosas and _reocr_activo(self._perfil):
            rescatadas, dudosas, reocr = _reocr_dudosas(
                img, dudosas, len(lineas), reconocedor,
                self._perfil.umbral_confianza,
                decodificador=decodificador, hotwords=hotwords)
            buenas += rescatadas
        tiempos["reocr"] = _ms(t)

        # 7. Post: ordenar → fusionar; dudosas al final, numeración continua.
        t = time.perf_counter()
        ordenadas = post.fusionar(self._ordenar_lineas(buenas, img, ancho, alto))
        siguiente = max((ln.orden for ln in ordenadas), default=-1) + 1
        todas = ordenadas + [replace(ln, orden=siguiente + i)
                             for i, ln in enumerate(dudosas)]
        tiempos["post"] = _ms(t)

        return _IntentoOcr(todas=todas, n_dudosas=len(dudosas),
                           n_volteadas=n_volteadas, reocr=reocr, beam=beam,
                           limite_det=limite_det, tiempos=tiempos,
                           resumen=post.resumen_confianza(todas))


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 1)


@dataclass
class _IntentoOcr:
    """Resultado completo de un intento de OCR (pasos 3-7) para el escalafón.

    ``todas`` son las líneas finales del intento (dudosas al final con orden
    continuo); ``resumen`` es ``post.resumen_confianza(todas)`` — de ahí sale
    tanto el disparador del escalafón (``prop_conf_baja``) como el desempate.
    """

    todas: list[Linea]
    n_dudosas: int
    n_volteadas: int
    reocr: dict
    limite_det: int
    tiempos: dict = field(default_factory=dict)
    resumen: dict = field(default_factory=dict)
    sin_memoria: bool = False       # reintento que no cupo bajo un tope que mata (``_ocr_opcional``): vacío
    # Contadores del beam (claves de _BEAM_CEROS); {} con el beam apagado —
    # las claves solo aparecen en el diagnóstico cuando el beam corrió.
    beam: dict = field(default_factory=dict)

    @property
    def n_buenas(self) -> int:
        """Líneas que superaron el filtro de confianza (las NO dudosas)."""
        return len(self.todas) - self.n_dudosas


def _quitar_sueltos(intento: "_IntentoOcr", cajas_base) -> tuple["_IntentoOcr", int]:
    """Guarda H2 de ``juezl0`` (``deconv_pre.renglon_suelto``): quita de la lectura de la imagen deconvuelta los renglones sin par en la base,
    de una letra o símbolos y de confianza baja (ringing). Mantiene el orden y renumera. Devuelve ``(intento, n_quitados)``."""
    quitar = deconv_pre.renglones_sueltos(intento.todas, cajas_base)
    if not quitar:
        return intento, 0
    corte = len(intento.todas) - intento.n_dudosas
    todas = [replace(ln, orden=k) for k, ln in enumerate(ln for i, ln in enumerate(intento.todas) if i not in quitar)]
    n_dud = intento.n_dudosas - sum(1 for i in quitar if i >= corte)
    return replace(intento, todas=todas, n_dudosas=n_dud, resumen=post.resumen_confianza(todas)), len(quitar)


def _cjk_contraprueba_activa() -> bool:
    """``LEGERE_CJK_CONTRAPRUEBA=0`` apaga la lectura sin mediana de las páginas CJK «ruidosas»."""
    return _entorno.booleano("LEGERE_CJK_CONTRAPRUEBA", True)


FOTO_DOBLE_TEXTO_MIN = 0.8   # fracción del texto de la lectura corregida que la otra debe conservar para poder ganar
FOTO_DOBLE_DEFECTO = "0"       # "0" apagada, "color" solo fondo de color, "1" todas las fotos
FOTO_DOBLE_CONF = 0.97        # confianza por carácter bajo la cual una foto desabombada se relee sin corrección


def _foto_doble_activa(diag: dict | None = None) -> bool:
    """Segunda lectura (sin corrección de foto) de las fotos desabombadas flojas. ``LEGERE_FOTO_DOBLE``: ``1`` en todas las
    fotos; ``color`` solo cuando la página entró al camino de foto por el fondo de color (evidencia débil,
    ``diag["foto_solo_color"]``); ``0`` apagada. Sin valor: ``FOTO_DOBLE_DEFECTO``."""
    modo = os.environ.get("LEGERE_FOTO_DOBLE", "").strip().lower() or FOTO_DOBLE_DEFECTO
    if modo == "1":
        return True
    return modo == "color" and bool((diag or {}).get("foto_solo_color"))


FOTO_GUARDA_DEFECTO = "0"      # "0" apagada, "1" encendida
FOTO_GUARDA_SIM = 0.8          # similitud bajo la cual dos renglones «discrepan»
_CONF_DUDOSA_ALT = 0.95        # = pdf_transcrito._CONF_LINEA_DUDOSA


def _foto_guarda_modo() -> str:
    """Guarda por renglón de la foto corregida: ``LEGERE_FOTO_GUARDA`` ``0`` apagada, ``1`` encendida (ver
    ``_lineas_dudosas_foto``). Solo corre dentro de la segunda lectura (``LEGERE_FOTO_DOBLE``)."""
    v = os.environ.get("LEGERE_FOTO_GUARDA", "").strip() or FOTO_GUARDA_DEFECTO
    return "" if v == "0" else v


def _norm_texto(t: str) -> str:
    return re.sub(r"[\W_]+", "", t.lower())


def _lineas_dudosas_foto(intento: _IntentoOcr, alterno: _IntentoOcr, modo: str) -> list[list[float]]:
    """Cajas (en la imagen corregida) de los renglones de la lectura CORREGIDA que no deben teclearse porque la lectura
    SIN corrección de foto los daba como dudosos (recorte) y discrepan de ella: un renglón dudoso ahí que la corregida
    teclea con otro texto es una lectura inventada con confianza (cabecera de wr_cbb43). Los renglones se emparejan por
    texto (similitud >= 0.6) y, si no, por la posición vertical relativa dentro del texto de cada lectura.
    «Dudoso» = confianza < 0.95 (la regla de recorte del transcrito sin exigir página mal leída: en wr_cbb43 la
    lectura sin foto tiene mediana 0.97 y aun así duda del membrete)."""
    from difflib import SequenceMatcher
    a_lin = [l for l in alterno.todas if l.texto.strip()]
    c_lin = [l for l in intento.todas if l.texto.strip()]
    if not a_lin or not c_lin:
        return []
    def cy(l):
        return (l.caja[1] + l.caja[3]) / 2.0
    def rel(lineas):
        ys = [cy(l) for l in lineas]
        lo, hi = min(ys), max(ys)
        return {id(l): (cy(l) - lo) / (hi - lo) if hi > lo else 0.0 for l in lineas}
    rc, ra = rel(c_lin), rel(a_lin)
    salida = []
    for l in c_lin:
        if l.confianza >= _CONF_DUDOSA_ALT:
            continue
        nl = _norm_texto(l.texto)
        mejor, sim = None, 0.0
        for a in a_lin:
            r = SequenceMatcher(None, nl, _norm_texto(a.texto)).ratio()
            if r > sim:
                mejor, sim = a, r
        if sim < 0.6:
            cand = [a for a in a_lin if abs(ra[id(a)] - rc[id(l)]) <= 0.04]
            mejor = min(cand, key=lambda a: abs(ra[id(a)] - rc[id(l)])) if cand else None
            sim = SequenceMatcher(None, nl, _norm_texto(mejor.texto)).ratio() if mejor else 1.0
        if mejor is None or sim >= FOTO_GUARDA_SIM:
            continue
        if mejor.confianza < _CONF_DUDOSA_ALT:
            salida.append([round(float(v), 1) for v in l.caja])
    return salida


_IMPORTE = re.compile(r"\d+[.,]\d\d\b")


def _puntaje_lectura(intento: _IntentoOcr) -> float:
    """Confianza por carácter × (1 + importes por línea): elige entre dos lecturas de la misma foto sin verdad.

    La confianza sola no alcanza (una lectura con la columna de precios perdida sale «segura»); los importes con dos
    decimales ``12.34`` son lo que un ticket pierde primero cuando el recorte o la ampliación lo deshacen."""
    lineas = intento.todas
    if not lineas:
        return 0.0
    importes = sum(len(_IMPORTE.findall(l.texto)) for l in lineas)
    return _confianza_por_caracter(intento) * (1.0 + importes / len(lineas))


def _n_caracteres(intento: _IntentoOcr) -> int:
    return sum(len(l.texto.strip()) for l in intento.todas)


def _confianza_por_caracter(intento: _IntentoOcr) -> float:
    """Confianza media de las líneas del intento ponderada por su número de caracteres (0 sin texto)."""
    n = sum(len(l.texto) for l in intento.todas)
    return sum(l.confianza * len(l.texto) for l in intento.todas) / n if n else 0.0


def _gana_nivel2(reintento: _IntentoOcr, intento: _IntentoOcr) -> bool:
    """Criterio del escalafón: más líneas buenas; empate → mayor confianza media.

    El doble empate conserva el nivel 1 — no tocar es lo seguro, el mismo
    espíritu de ``MARGEN_VOLTEO`` y ``REOCR_GANANCIA_MIN``: solo se sustituye
    el resultado con evidencia de mejora. ``confianza_media`` puede ser None
    (intento sin líneas): cuenta como 0.
    """
    if reintento.n_buenas != intento.n_buenas:
        return reintento.n_buenas > intento.n_buenas
    conf_reintento = reintento.resumen.get("confianza_media") or 0.0
    conf_intento = intento.resumen.get("confianza_media") or 0.0
    return conf_reintento > conf_intento


def _a_linea(rec: LineaRec) -> Linea:
    """``LineaRec`` (motores) → ``Linea`` canónica; las palabras ya son ``tipos.Palabra``."""
    return Linea(texto=rec.texto,
                 caja=tuple(float(v) for v in rec.caja),
                 confianza=float(rec.confianza),
                 palabras=list(rec.palabras))


def _limite_deteccion(perfil: Perfil, dpi_efectivo: int,
                      alto: int, ancho: int) -> int:
    """Lado máximo de detección de ESTA página: el piso del perfil, subido si
    hace falta para no detectar por debajo de ``perfil.det_dpi_min`` DPI.

    Con ``det_dpi_min=0`` la adaptación queda desactivada (lado fijo del
    perfil). Si la página no declara DPI se asume tamaño A4. El techo
    ``DET_LADO_TECHO`` acota el coste en páginas enormes (planos). El detector
    nunca agranda la imagen: en páginas pequeñas el límite extra no cuesta nada.
    """
    base = int(getattr(perfil, "det_limite_lado", 0) or 0)
    dpi_min = int(getattr(perfil, "det_dpi_min", 0) or 0)
    if dpi_min <= 0:
        return base
    if dpi_efectivo > 0:
        objetivo = math.ceil(max(alto, ancho, 1) * dpi_min / dpi_efectivo)
    else:
        objetivo = math.ceil(_LADO_A4_PULGADAS * dpi_min)
    return max(base, min(objetivo, DET_LADO_TECHO))


def _dpi_deteccion(dpi_efectivo: int, limite: int, alto: int, ancho: int) -> int | None:
    """DPI efectivo al que el detector vio la página (None si el DPI es desconocido).

    Señal de diagnóstico para el consumidor: por debajo de ~150 hay texto
    pequeño en riesgo de no recibir caja (el techo ``DET_LADO_TECHO`` puede
    forzarlo en páginas enormes).
    """
    if dpi_efectivo <= 0:
        return None
    lado_max = max(alto, ancho, 1)
    return round(dpi_efectivo * min(limite, lado_max) / lado_max)


def _candidatas_volteo(recortes: list[np.ndarray],
                       orientacion: Orientacion,
                       p180: dict[int, float] | None = None) -> list[int]:
    """Índices de los recortes que textline_ori marca boca abajo (conf >= 0.9).

    Solo PROPONE: la decisión de voltear la toma ``_aplicar_volteo_verificado``
    contra la confianza del reconocedor (validación: 6 de 8 propuestas >= 0.9 sobre
    escaneos reales eran falsas — negritas/mayúsculas derechas). Los recortes
    casi cuadrados (< 2 de aspect ratio) no se clasifican: sin texto suficiente
    el clasificador alucina (verificado con la palabra "de").
    """
    candidatos = [i for i, rec in enumerate(recortes)
                  if rec.shape[1] >= RATIO_MINIMO_VOLTEO * rec.shape[0]]
    if not candidatos:
        return []
    crops = [recortes[i] for i in candidatos]
    if p180 is not None and hasattr(orientacion, "lineas_p180"):
        angulos, probs = orientacion.lineas_p180(crops, umbral=UMBRAL_VOLTEO_LINEA)
        p180.update(zip(candidatos, probs))
    else:
        angulos = orientacion.lineas(crops, umbral=UMBRAL_VOLTEO_LINEA)
    return [i for i, angulo in zip(candidatos, angulos) if angulo == 180]


def _rescate_activo() -> bool:
    return _entorno.booleano("LEGERE_ORI_RESCATE", True)


def _filtro_rescate_activo() -> bool:
    return _entorno.booleano("LEGERE_RESCATE_FILTRO", True)


def _candidatas_rescate(lineas: list[LineaRec], recortes: list[np.ndarray],
                        ya: set[int], p180: dict[int, float] | None = None) -> list[int]:
    """Líneas de lectura directa floja que textline_ori no propuso voltear.

    ``p180`` (índice -> probabilidad 180 de textline_ori): una línea larga con p180 baja se descarta (ver
    ``RESCATE_RATIO_LARGA``); las que no tienen probabilidad (ratio < 2) se releen siempre.
    """
    filtrar = bool(p180) and _filtro_rescate_activo()
    return [i for i, (ln, rc) in enumerate(zip(lineas, recortes))
            if i not in ya and ln.confianza < UMBRAL_RESCATE
            and rc.shape[1] >= RATIO_MINIMO_RESCATE * rc.shape[0]
            and not (filtrar and i in p180 and rc.shape[1] >= RESCATE_RATIO_LARGA * rc.shape[0]
                     and p180[i] < RESCATE_P180_MIN)]


def _aplicar_volteo_verificado(indices: list[int], cajas: list[np.ndarray],
                               recortes: list[np.ndarray],
                               lineas: list[LineaRec], reconocedor: Reconocedor,
                               img: np.ndarray | None,
                               devolver_logits: bool = False,
                               piso: float = 0.0) -> int:
    """Reconoce las candidatas a 180° también volteadas y conserva el mejor sentido.

    ``lineas`` (lectura directa, ya hecha) se MUTA: la línea ``i`` se sustituye
    por su lectura volteada solo si esta gana por ``MARGEN_VOLTEO`` de
    confianza CTC — en los datos la separación es limpia (0.98-1.00 frente a
    0.24-0.49), así que el margen solo desempata a favor de no tocar nada.
    Las candidatas son ~0.5 % de las cajas: el reconocimiento extra es ínfimo. Las que ya leen a
    ``MARGEN_VOLTEO`` del techo de confianza no se releen: no pueden ganar.
    El giro de caja es ``np.roll`` de 2 vértices (misma envolvente, no cambia
    ``Linea.caja``) y el del recorte ``cv2.rotate`` 180 — equivalente a
    re-warpear la caja girada. Devuelve cuántas líneas quedaron volteadas.
    ``devolver_logits``: la lectura volteada trae también su matriz CTC, para
    que una volteada ganadora siga siendo decodificable por beam.
    """
    indices = [i for i in indices if lineas[i].confianza + MARGEN_VOLTEO < TECHO_CONFIANZA]
    if not indices:
        return 0
    cajas_v = [np.roll(cajas[i], 2, axis=0) for i in indices]
    recortes_v = [cv2.rotate(recortes[i], cv2.ROTATE_180) for i in indices]
    extra = {"devolver_logits": True} if devolver_logits else {}
    lineas_v = reconocedor.reconocer(img, cajas_v, recortes=recortes_v, **extra)
    volteadas = 0
    for i, linea_v in zip(indices, lineas_v):
        if (linea_v.confianza > lineas[i].confianza + MARGEN_VOLTEO
                and linea_v.confianza >= piso):
            lineas[i] = linea_v
            volteadas += 1
        else:
            _log.debug("volteo 180 descartado por verificación: %d car. (%.2f) "
                       "frente a %d car. (%.2f)", len(lineas[i].texto),
                       lineas[i].confianza, len(linea_v.texto), linea_v.confianza)
    return volteadas


def _fotometria_rescate_activo() -> bool:
    """``LEGERE_FOTOMETRIA_RESCATE=1`` enciende el rescate fotométrico (``pre.rescate``); sin variable queda apagado.

    Opt-in: en páginas escaneadas reales dispara en ~17 % y lee hasta 5 recetas completas (1.84× el tiempo total,
    benchmark/restauracion/fotometria/VERIFICACION-fotometria-oct20.md)."""
    return _entorno.booleano("LEGERE_FOTOMETRIA_RESCATE", False)


def _rescate_sondeo_activo() -> bool:
    """El rescate fotométrico lee solo las recetas que el sondeo (detección reducida) prefiere; ``LEGERE_RESCATE_SONDEO=0`` lee las 5."""
    return _entorno.booleano("LEGERE_RESCATE_SONDEO", True)


_JPEG_BLOQUES: contextvars.ContextVar[bool] = contextvars.ContextVar("legere_jpeg_bloques", default=False)   # lo fija el análisis de página
PAGINA_PRE_DPI_MIN = 120      # por debajo, Python puede ampliar la letra diminuta (reescalado) y el pre nativo no


def _pagina_pre_nativo_activo() -> bool:
    """``LEGERE_PAGINA_PRE=1`` (con ``LEGERE_MOTOR=pagina``): el preprocesado también va al motor nativo (escalón 2)."""
    return _entorno.booleano("LEGERE_PAGINA_PRE", False)


_NATIVA: contextvars.ContextVar[bool] = contextvars.ContextVar("legere_nativa", default=False)   # lo fija ``_procesar_pagina(nativa=True)``
# el presupuesto de tiempo del documento, visto desde los hilos del pool (lo fija ``_con_presupuesto``)
_PRESUPUESTO_NATIVA: contextvars.ContextVar["limites.PresupuestoTiempo | None"] = contextvars.ContextVar(
    "legere_presupuesto_nativa", default=None)
# ``(PaginaNativa, bytes)`` que esta página tiene reservados para seguir por ORT bajo un tope que mata (``_reservar_ort``)
_RESERVA_ORT: contextvars.ContextVar[tuple | None] = contextvars.ContextVar("legere_reserva_ort", default=None)


class _CorteNativo(limites.TiempoAgotadoError):
    """La llamada nativa de una página se cortó al vencer el presupuesto (más su gracia): la página sale con
    ``diagnostico["tiempo_agotado"]`` (resultado parcial) y no se relee por Python."""

    def __init__(self, presupuesto: limites.PresupuestoTiempo, motivo: str):
        if presupuesto.cancelado:       # el trabajo se canceló (el servicio descarta el resultado)
            super().__init__(f"la página se cortó al cancelar el trabajo: {motivo}")
        else:
            super().__init__(f"la página se cortó al vencer el presupuesto de {presupuesto.segundos} s "
                             f"({limites.VAR_MAX_SEGUNDOS}): {motivo}")
        self.marca = {"limite_s": presupuesto.segundos, "transcurrido_s": round(presupuesto.transcurrido(), 3),
                      "corte_nativo": True}
        if presupuesto.cancelado:
            self.marca["cancelado"] = True


def _con_presupuesto(procesar, presupuesto: limites.PresupuestoTiempo):
    """``procesar`` con el presupuesto visible en el hilo del pool (``ThreadPoolExecutor`` no copia el contexto)."""
    if not presupuesto.activo:
        return procesar

    def con_presupuesto(cruda):
        ficha = _PRESUPUESTO_NATIVA.set(presupuesto)
        try:
            return procesar(cruda)
        finally:
            _PRESUPUESTO_NATIVA.reset(ficha)
    return con_presupuesto
# Errores al preparar el motor nativo que lo dejan fuera (camino de siempre): extensión ausente o vieja, modelos,
# hilos fuera de rango (``ValueError``) o una firma distinta (``TypeError``). El pánico de pyo3 va aparte.
_ERRORES_NATIVA_ARRANQUE = (ImportError, OSError, RuntimeError, ValueError, TypeError)   # + ModeloAlteradoError (_errores_nativa_arranque)


def _es_panico_nativo(exc: BaseException) -> bool:
    from legereocr.motores.pagina_nativa import es_panico
    return es_panico(exc)


def _recortar(exc: BaseException, largo: int = 300) -> str:
    texto = str(exc)
    return texto if len(texto) <= largo else texto[:largo] + "…"


_VISTA: contextvars.ContextVar[bool] = contextvars.ContextVar("legere_vista", default=False)   # lo fija ``_procesar_pagina``


def _corregir_con_vista(registro: dict | None, img, diag, **kw):
    """``pre.corregir`` y, si ``registro`` no es ``None``, guarda los datos de la vista de la imagen resultante."""
    if registro is None:
        return pre.corregir(img, diag, **kw)
    datos: dict = {}
    corregida, transformacion = pre.corregir(img, diag, vista=datos, **kw)
    if datos:
        registro[id(corregida)] = (corregida, datos)
    return corregida, transformacion


def _pre_activo() -> bool:
    """Interruptor del preprocesado condicional: ``LEGERE_PRE=0`` lo apaga.

    Palanca de MEDICIÓN (ablación de la fase 0: cuánto CER aporta
    ``pre.corregir``), no de producto — por eso no hay campo de perfil: sin
    variable, vacía o con cualquier otro valor el preprocesado queda
    encendido. Apagada la corrección, ``pre.diagnosticar`` se ejecuta igual
    (sus señales alimentan el diagnóstico de página y son baratas) pero la
    imagen no se toca (ni deskew ni recetas) y la página lo delata con
    ``diagnostico["pre_desactivado"] = True`` — clave presente SOLO cuando
    aplica, como ``escala_carga``.
    """
    return _entorno.booleano("LEGERE_PRE", True)


def _relaciones_activas(pedido: bool) -> bool:
    """Interruptor de la capa relacional: ``LEGERE_RELACIONES`` manda sobre el parámetro.

    Mismo contrato que el resto de ``LEGERE_*``: con la variable no vacía
    manda el entorno (``0`` apaga, otro valor enciende); sin variable (o
    vacía) decide el parámetro ``relaciones`` de ``analizar`` (default True —
    el costo es ~ms por página y no toca inferencia).
    """
    v = _entorno.interruptor("LEGERE_RELACIONES")
    if v is not None:
        return v
    return bool(pedido)


def _tablas_activas(pedido: bool) -> bool:
    """Interruptor del nivel 3 (tablas): ``LEGERE_TABLAS`` manda sobre el parámetro.

    Mismo contrato que ``_relaciones_activas``: con la variable no vacía manda
    el entorno (``0`` apaga, otro valor enciende); sin variable (o vacía)
    decide el parámetro ``tablas`` de ``analizar`` (default False: exige los
    modelos opcionales ``layout_s``/``tabla_slanet`` y paga inferencia extra).
    """
    v = _entorno.interruptor("LEGERE_TABLAS")
    if v is not None:
        return v
    return bool(pedido)


def _graficos_modo(pedido: "bool | str") -> str:
    """Modo de gráficos: ``""`` (apagado), ``"clasico"`` (F2) o ``"hibrido"`` (F2 + PP-Chart2Table, opt-in).
    ``LEGERE_GRAFICOS`` manda sobre el parámetro (``0`` apaga, ``hibrido`` el híbrido, cualquier otro valor F2)."""
    crudo = os.environ.get("LEGERE_GRAFICOS")
    if crudo is not None and crudo.strip() != "":
        v = crudo.strip().lower()
        return "" if v in ("0", "false", "off", "no") else ("hibrido" if v == "hibrido" else "clasico")
    if isinstance(pedido, str):
        return "hibrido" if pedido.strip().lower() == "hibrido" else ("clasico" if pedido.strip() else "")
    return "clasico" if pedido else ""


def _graficos_activos(pedido: "bool | str") -> bool:
    """Interruptor de gráficos: ``LEGERE_GRAFICOS`` manda sobre el parámetro (como ``_tablas_activas``)."""
    return bool(_graficos_modo(pedido))


def _graficos_segundos() -> float:
    """Tope de tiempo por gráfico del modelo: ``LEGERE_GRAFICOS_SEGUNDOS`` (default 120 s).

    Un valor fuera de 1-3600 se ACOTA al extremo más cercano y una errata (no es un número finito) cae al default;
    ambos casos avisan en el log."""
    crudo = os.environ.get("LEGERE_GRAFICOS_SEGUNDOS", "").strip()
    if not crudo:
        return 120.0
    try:
        v = float(crudo)
    except ValueError:
        v = float("nan")
    if v != v or v in (float("inf"), float("-inf")):
        _log.warning("LEGERE_GRAFICOS_SEGUNDOS=%r no es un número válido: se usa el default de 120 s", crudo)
        return 120.0
    acotado = min(max(v, 1.0), 3600.0)
    if acotado != v:
        _log.warning("LEGERE_GRAFICOS_SEGUNDOS=%r fuera del rango 1-3600: se acota a %g s", crudo, acotado)
    return acotado


def _graficos_regla():
    """Puerta de anclaje del modo híbrido (``LEGERE_GRAFICOS_ANCLAJE``): ``0`` la apaga (devuelve ``None``); un
    número en (0, 1] cambia la fracción mínima de etiquetas ancladas; vacío, el default. Una errata o un valor fuera de
    rango caen al default con aviso en el log."""
    from legereocr.graficos.hibrido import REGLA_ANCLAJE

    crudo = os.environ.get("LEGERE_GRAFICOS_ANCLAJE", "").strip()
    if not crudo:
        return REGLA_ANCLAJE
    try:
        v = float(crudo)
    except ValueError:
        v = float("nan")
    if v == 0.0:
        return None
    if not 0.0 < v <= 1.0:
        _log.warning("LEGERE_GRAFICOS_ANCLAJE=%r no es 0 ni un número en (0, 1]: se usa el default (%g)",
                     crudo, REGLA_ANCLAJE.umbral)
        return REGLA_ANCLAJE
    return replace(REGLA_ANCLAJE, umbral=v)


def _formulas_activas(pedido: bool) -> bool:
    """Interruptor de fórmulas: ``LEGERE_FORMULAS`` manda sobre el parámetro (como ``_tablas_activas``)."""
    v = _entorno.interruptor("LEGERE_FORMULAS")
    if v is not None:
        return v
    return bool(pedido)


def _quitar_figuras_fuera_del_papel(pagina: Pagina, imagen: np.ndarray) -> None:
    """En una foto, una region visual que cae fuera del papel (mesa estirada por el desabombado) no es figura.
    OPT-IN: ``LEGERE_PAPEL_FUERA=1``."""
    if (not _entorno.booleano("LEGERE_PAPEL_FUERA", False)):
        return
    figuras = list(getattr(pagina, "figuras", None) or [])
    if not figuras or imagen is None:
        return
    from legereocr.salidas.figuras_doc import caja_fuera_del_papel, casco_papel
    poli = (pagina.diagnostico or {}).get("foto_papel")
    if poli and _entorno.booleano("LEGERE_PAPEL_MASCARA", True):
        from legereocr.salidas.pdf_transcrito import papel_desde_poligono
        papel = papel_desde_poligono(poli, imagen.shape)
    else:
        papel = casco_papel(imagen, [ln.caja for ln in pagina.lineas if ln.texto.strip()])
    if papel is None:
        return
    dentro = [f for f in figuras if not caja_fuera_del_papel(f.caja, papel)]
    if len(dentro) != len(figuras):
        pagina.diagnostico["figuras_fuera_papel"] = len(figuras) - len(dentro)
        pagina.figuras = dentro


def _figuras_umbral() -> float:
    """Umbral de confianza de las figuras del transcrito: ``LEGERE_FIGURAS_UMBRAL``.

    Sin variable (o vacía) usa el default del módulo de tablas (más bajo que el
    de tablas para capturar logos tenues y firmas manuscritas). Una errata cae
    al default con aviso (mismo contrato tolerante que el resto de ``LEGERE_*``).
    """
    from legereocr.tablas import UMBRAL_FIGURA_DEFECTO

    crudo = os.environ.get("LEGERE_FIGURAS_UMBRAL")
    if crudo is not None and crudo.strip() != "":
        try:
            valor = float(crudo)
            if 0.0 <= valor <= 1.0:
                return valor
            raise ValueError
        except ValueError:
            _log.warning("LEGERE_FIGURAS_UMBRAL inválido (%r): se usa el "
                         "default %.2f", crudo, UMBRAL_FIGURA_DEFECTO)
    return UMBRAL_FIGURA_DEFECTO


def _pliegues_modo() -> str:
    """``LEGERE_PLIEGUES``: ``1``/``columnas`` rectifica columnas, ``uvdoc`` despliega con UVDoc; otro valor: apagado."""
    v = os.environ.get("LEGERE_PLIEGUES", "").strip().lower()
    return {"1": "columnas", "columnas": "columnas", "uvdoc": "uvdoc"}.get(v, "")


def _confianza_total(intento: "_IntentoOcr") -> float:
    """Suma de confianza x caracteres de las líneas buenas: no se deja engañar por una página que lee poco."""
    buenas = intento.todas[:len(intento.todas) - intento.n_dudosas]
    return sum(l.confianza * len(l.texto) for l in buenas)


def _sin_presupuesto_trabajo(lineas: int, variable: str, defecto: int) -> bool:
    """¿La primera pasada leyó más líneas que el tope de trabajo? La variable manda sobre ``defecto``;
    0 o negativo quita el tope. Depende solo de la página (no del reloj): misma entrada, misma salida."""
    maximo = defecto
    crudo = os.environ.get(variable, "").strip()
    if crudo:
        try:
            maximo = int(float(crudo))
        except (ValueError, OverflowError):
            _log.warning("%s=%r no es un número: se usa %d", variable, crudo, defecto)
    return maximo > 0 and lineas > maximo


def _nivel2_sin_presupuesto(segundos: float) -> bool:
    """¿La primera pasada agotó el presupuesto del nivel 2? ``LEGERE_NIVEL2_TIEMPO_MAX_S`` manda sobre
    ``NIVEL2_TIEMPO_MAX_S``; 0 o negativo quita el plazo (resultado independiente de la carga del equipo)."""
    crudo = os.environ.get("LEGERE_NIVEL2_TIEMPO_MAX_S", "").strip()
    if crudo:
        try:
            maximo = float(crudo)
            return maximo > 0 and segundos >= maximo
        except ValueError:
            _log.warning("LEGERE_NIVEL2_TIEMPO_MAX_S=%r no es un número: se usa %.1f", crudo, NIVEL2_TIEMPO_MAX_S)
    return segundos >= NIVEL2_TIEMPO_MAX_S


def _nivel2_activo(perfil) -> bool:
    """Interruptor del escalafón nivel 2: ``LEGERE_NIVEL2`` manda sobre el perfil.

    Mismo contrato que ``_reocr_activo``: ``LEGERE_NIVEL2=0`` apaga y
    cualquier otro valor no vacío enciende (pisa al perfil en ambos sentidos);
    sin variable (o vacía) decide ``perfil.nivel2`` — campo formal de
    ``perfiles.Perfil`` (default True), apagable con ``Legere(nivel2=False)``.
    El ``getattr`` con default tolera perfiles parciales de tests/terceros.
    """
    v = _entorno.interruptor("LEGERE_NIVEL2")
    if v is not None:
        return v
    return bool(getattr(perfil, "nivel2", True))


ESCALADA_DET_MODELO = "det_server"
ESCALADA_DET_LADO = 1600
DET_DEFECTO = "det_v6_tiny"      # detector de todos los perfiles (perfiles.py)
DET_RESPALDO = "det_mobile"


def _escalada_config(perfil) -> tuple[bool, float]:
    """``(activa, umbral)`` de la escalada selectiva.

    ``LEGERE_ESCALAR`` manda sobre ``perfil.escalar`` (ya aplicado por ``perfiles``);
    ``LEGERE_ESCALAR_UMBRAL`` (0-1) sobre ``perfil.escalar_umbral``. Nunca aplica a un perfil
    que ya usa el detector grande (no hay nada que escalar).
    """
    if not getattr(perfil, "escalar", False) or perfil.det_modelo == ESCALADA_DET_MODELO:
        return False, 0.0
    umbral = float(getattr(perfil, "escalar_umbral", 0.07))
    crudo = os.environ.get("LEGERE_ESCALAR_UMBRAL")
    if crudo is not None and crudo.strip():
        try:
            valor = float(crudo)
            if not 0.0 <= valor <= 1.0:
                raise ValueError("fuera de [0, 1]")
            umbral = valor
        except ValueError as exc:
            _log.warning("LEGERE_ESCALAR_UMBRAL=%r ignorada (%s)", crudo, exc)
    return True, umbral


def _escalada_lado() -> int:
    """Lado de detección de la escalada fijado por ``LEGERE_ESCALAR_LADO`` (px; 0 = el de siempre: 1600 y lo que pida el DPI)."""
    return _entorno.entero("LEGERE_ESCALAR_LADO", 0, minimo=0)


def _escalada_banda(perfil=None) -> tuple[int, int]:
    """``(alto, solape)`` en px de las franjas del detector de la escalada (``LEGERE_ESCALAR_BANDA`` /
    ``LEGERE_ESCALAR_BANDA_SOLAPE``); alto 0 = sin franjas (región entera)."""
    def _leer(nombre: str, defecto: int) -> int:
        return _entorno.entero(nombre, defecto, minimo=0)
    return _leer("LEGERE_ESCALAR_BANDA", int(getattr(perfil, "escalar_banda", 0) or 0)), _leer("LEGERE_ESCALAR_BANDA_SOLAPE", 192)


ESCALADA_COMPUERTAS = ("confianza", "solape")


def _escalada_compuerta(perfil) -> tuple[str, float]:
    """``(compuerta, umbral de solape)`` de la escalada.

    ``confianza`` (defecto): escala la página cuyo ``prop_conf_baja`` supera el umbral. ``solape``: escala si hay
    líneas flojas Y la fracción de líneas cuya caja pisa a otra es >= ``LEGERE_ESCALAR_SOLAPE`` (0.3). Medido
    (benchmark/fase0/RESULTADOS-escalada2-oct21.md): el solape de cajas predice la GANANCIA de la escalada; la
    baja confianza solo predice que la página es difícil. ``LEGERE_ESCALAR_COMPUERTA`` / ``LEGERE_ESCALAR_SOLAPE``
    mandan sobre el perfil; un valor inválido se ignora con aviso.
    """
    compuerta = str(getattr(perfil, "escalar_compuerta", "confianza"))
    crudo = (os.environ.get("LEGERE_ESCALAR_COMPUERTA") or "").strip().lower()
    if crudo:
        if crudo in ESCALADA_COMPUERTAS:
            compuerta = crudo
        else:
            _log.warning("LEGERE_ESCALAR_COMPUERTA=%r ignorada (válidos: %s)", crudo, ", ".join(ESCALADA_COMPUERTAS))
    if compuerta not in ESCALADA_COMPUERTAS:
        compuerta = "confianza"
    umbral = float(getattr(perfil, "escalar_solape", 0.3))
    crudo = os.environ.get("LEGERE_ESCALAR_SOLAPE")
    if crudo is not None and crudo.strip():
        try:
            valor = float(crudo)
            if not 0.0 <= valor <= 1.0:
                raise ValueError("fuera de [0, 1]")
            umbral = valor
        except ValueError as exc:
            _log.warning("LEGERE_ESCALAR_SOLAPE=%r ignorada (%s)", crudo, exc)
    return compuerta, umbral


def _escalada_dispara(perfil, intento: "_IntentoOcr", previa: float, umbral_conf: float) -> tuple[bool, str, dict]:
    """¿Escala esta página? Devuelve ``(dispara, motivo, diagnóstico de la compuerta)``."""
    compuerta, umbral_solape = _escalada_compuerta(perfil)
    if compuerta == "confianza":
        return previa > umbral_conf, f"prop_conf_baja {previa:.4f} > {umbral_conf:g}", {}
    cajas = [ln.caja for ln in intento.todas]
    frac = len(er.lineas_solapadas(cajas)) / len(cajas) if cajas else 0.0
    hay_flojas = intento.resumen.get("n_conf_baja", 0) > 0
    return (hay_flojas and frac >= umbral_solape,
            f"solape {frac:.4f} >= {umbral_solape:g} con líneas flojas", {"escalada_solape": round(frac, 4)})


ESCALADA_ELECCIONES = ("texto", "reemplazar")


def _escalada_eleccion(perfil) -> str:
    """Regla con la que la escalada decide entre la pasada base y la del detector grande.

    ``texto`` (defecto): se queda con la que lee MÁS texto confiable (caracteres de las líneas no
    dudosas; empate -> la base). ``reemplazar``: la pasada grande sustituye siempre (comportamiento
    original). ``LEGERE_ESCALAR_ELECCION`` manda sobre ``perfil.escalar_eleccion``; un valor
    inválido se ignora con aviso.
    """
    crudo = (os.environ.get("LEGERE_ESCALAR_ELECCION") or "").strip().lower()
    if crudo:
        if crudo in ESCALADA_ELECCIONES:
            return crudo
        _log.warning("LEGERE_ESCALAR_ELECCION=%r ignorada (válidos: %s)", crudo, ", ".join(ESCALADA_ELECCIONES))
    valor = str(getattr(perfil, "escalar_eleccion", "texto"))
    return valor if valor in ESCALADA_ELECCIONES else "texto"


def _trasladar_linea(ln: Linea, dx: float, dy: float) -> Linea:
    """Línea de un recorte -> coordenadas de la página (desplazamiento de la esquina del recorte)."""
    def mover(c):
        return (c[0] + dx, c[1] + dy, c[2] + dx, c[3] + dy)
    return replace(ln, caja=mover(ln.caja),
                   palabras=[replace(p, caja=mover(p.caja)) for p in ln.palabras])


ESCALADA_MODOS = ("pagina", "regiones")


def _escalada_modo(perfil) -> str:
    """``pagina`` (defecto: repite la página entera) o ``regiones`` (solo el vecindario de las dudosas).

    ``LEGERE_ESCALAR_MODO`` manda sobre ``perfil.escalar_modo``; un valor inválido se ignora con aviso.
    """
    crudo = (os.environ.get("LEGERE_ESCALAR_MODO") or "").strip().lower()
    if crudo:
        if crudo in ESCALADA_MODOS:
            return crudo
        _log.warning("LEGERE_ESCALAR_MODO=%r ignorada (válidos: %s)", crudo, ", ".join(ESCALADA_MODOS))
    valor = str(getattr(perfil, "escalar_modo", "pagina"))
    return valor if valor in ESCALADA_MODOS else "pagina"


def _car_buenas(intento: _IntentoOcr) -> int:
    """Caracteres de texto confiable de un intento (líneas no dudosas, blancos colapsados)."""
    buenas = intento.todas[:len(intento.todas) - intento.n_dudosas]
    return len(" ".join(" ".join(ln.texto.split()) for ln in buenas if ln.texto.strip()))


def _gana_escalada(grande: _IntentoOcr, base: _IntentoOcr) -> bool:
    """La pasada grande gana solo si lee estrictamente más texto confiable que la base.

    Medido sobre el GT de 172 (benchmark/selector/RESULTADOS-selector-oct20.md): con la misma
    compuerta, reemplazar siempre empeora (0.0477 -> 0.0491) y elegir por texto mejora (0.0446).
    """
    return _car_buenas(grande) > _car_buenas(base)


def _beam_modo(perfil) -> str:
    """Modo efectivo del beam: ``LEGERE_BEAM`` manda sobre ``perfil.beam``.

    Mismo contrato que ``_reocr_activo``/``_nivel2_activo``: con la variable
    no vacía manda el entorno (``off``/``dudosas``/``siempre``; ``0`` es
    sinónimo de ``off``; otro valor se avisa y se ignora); sin variable decide
    ``perfil.beam`` — campo formal de ``perfiles.Perfil`` (default "off" hasta
    que la medición decida). El ``getattr`` con default tolera
    perfiles parciales de tests/terceros; un valor desconocido en el perfil
    también cae a "off" con aviso (jamás revienta una página por un typo).
    """
    crudo = os.environ.get("LEGERE_BEAM")
    if crudo is not None and crudo.strip() != "":
        valor = crudo.strip().lower()
        if valor in ("0", "false", "no"):
            return "off"
        if valor in _BEAM_MODOS:
            return valor
        _log.warning("LEGERE_BEAM=%r ignorada (válidos: off/dudosas/siempre/texto)",
                     crudo)
    valor = str(getattr(perfil, "beam", "off") or "off").lower()
    if valor not in _BEAM_MODOS:
        _log.warning("Perfil.beam=%r desconocido: beam apagado "
                     "(válidos: off/dudosas/siempre/texto)", valor)
        return "off"
    return valor


def _verificar_lm_pedido(overrides: dict) -> None:
    """Un LM pedido explícitamente (``lm_ruta=`` o ``LEGERE_LM``) debe existir.

    ``FileNotFoundError`` al construir: una ruta pedida no se degrada en
    silencio a «sin LM» (``LEGERE_LM=0`` sí lo apaga a propósito).
    """
    pedidos = []
    if overrides.get("lm_ruta"):
        pedidos.append(("lm_ruta", overrides["lm_ruta"]))
    entorno = (os.environ.get("LEGERE_LM") or "").strip()
    if entorno and entorno != "0":
        pedidos.append(("LEGERE_LM", entorno))
    for origen, ruta in pedidos:
        if not Path(ruta).is_file():
            raise FileNotFoundError(f"{origen}: no existe el modelo de lenguaje {ruta}")


def _lm_efectivo(perfil) -> tuple[str | None, str | None]:
    """``(lm_ruta, unigramas)`` efectivos del beam: ``LEGERE_LM`` manda sobre el perfil.

    ``LEGERE_LM=0`` apaga el LM (los hotwords siguen funcionando); otro valor
    no vacío es la ruta de un KenLM ``.bin``/``.arpa`` — los unigramas del
    perfil solo acompañan si esa ruta es LA MISMA de ``perfil.lm_ruta`` (la
    whitelist describe al LM del perfil; adjuntarla a otro .bin sería un
    vocabulario mentiroso). Sin variable (o vacía) deciden
    ``perfil.lm_ruta``/``perfil.lm_unigramas`` — puestos SOLO por
    ``Legere(dominio=...)`` (rutas del paquete de dominio) o por el override
    ``lm_ruta=``; por defecto son None (el núcleo no adopta LMs solo).
    Solo rutas: la CARGA del .bin es de ``_asegurar_beam`` (perezosa).
    """
    crudo = (os.environ.get("LEGERE_LM") or "").strip()
    lm_perfil = getattr(perfil, "lm_ruta", None)
    unigramas = getattr(perfil, "lm_unigramas", None)
    if crudo == "0":
        return None, None
    if crudo:
        mismo = bool(lm_perfil) and Path(crudo) == Path(lm_perfil)
        return crudo, unigramas if mismo else None
    return lm_perfil, unigramas


MAX_SUSTITUCIONES_TEXTO = 2   # modo "texto": el beam solo puede cambiar hasta tantas letras de una línea


def _sustitucion_puntual(antes: str, despues: str) -> bool:
    """True si ``despues`` es ``antes`` con a lo sumo ``MAX_SUSTITUCIONES_TEXTO`` letras cambiadas (misma longitud).

    Un error confiado del rec es una letra parecida; el LM cambiando palabras enteras (nombres propios, siglas)
    es lo que empeora el texto general (XFUND), así que ese cambio se descarta.
    """
    return len(antes) == len(despues) and sum(a != b for a, b in zip(antes, despues)) <= MAX_SUSTITUCIONES_TEXTO


def _beam_lineas(lineas: list[LineaRec], decodificador,
                 hotwords: list[str] | None, umbral: float | None, *,
                 solo_texto: bool = False) -> dict:
    """Re-decodifica con beam (EN SITIO) las líneas seleccionadas; contadores.

    ``umbral=None`` decodifica todas las líneas con matriz CTC (modo
    "siempre"); con umbral solo las que NO lo alcanzan (modo "dudosas" — el
    mismo criterio de confianza del filtro: NaN cae dentro). La salida del
    beam SUSTITUYE a la del greedy en las seleccionadas — sin LM ni hotwords
    coincide con el greedy SOLO en líneas nítidas (test del mapeo); en las
    dudosas reales que este modo procesa el beam sin LM DIVERGE del greedy
    (suma de alineaciones + poda — medido e2e; un texto o
    confianza distintos pueden cruzar el umbral y cambiar la capa confiable) —
    por eso "dudosas sin LM" no se presume inocuo: es una config sin medir en
    el corpus. Con hotwords puede corregir caracteres que el modelo relegó, y
    la confianza reportada sigue siendo la probabilidad CTC honesta del texto
    elegido (puede bajar: el rescate por hotword no se disfraza de certeza).
    La matriz CTC de cada línea visitada se libera (``ctc=None``): ya nadie
    más la necesita.

    ``solo_texto`` (modo "texto"): el beam decodifica TODAS las líneas cuya lectura greedy no trae
    ningún dígito y descarta el resultado si introduce uno. Corrige errores confiados de letras
    (M leída N) sin tocar jamás una línea con cifras: el LM y los hotwords no ven ni crean números. Además solo
    acepta el cambio si es una sustitución puntual de letras (``_sustitucion_puntual``).
    """
    contadores = dict(_BEAM_CEROS)
    for linea in lineas:
        if linea.ctc is None:
            continue
        if umbral is not None and linea.confianza >= umbral:
            linea.ctc = None              # no seleccionada: liberar la matriz
            continue
        if solo_texto and any(c.isdigit() for c in linea.texto):
            linea.ctc = None              # con cifras: queda el greedy
            continue
        contadores["n_beam_decodificadas"] += 1
        previo = (linea.texto, linea.confianza, linea.posiciones_x, linea.palabras)
        if decodificador.decodificar_linea(linea, hotwords=hotwords):
            if solo_texto and (any(c.isdigit() for c in linea.texto)
                               or not _sustitucion_puntual(previo[0], linea.texto)):
                linea.texto, linea.confianza, linea.posiciones_x, linea.palabras = previo
                linea.ctc = None
                continue
            contadores["n_beam_cambiadas"] += 1
            _log.debug("beam cambió la línea: %d car. (%.2f)",
                       len(linea.texto), linea.confianza)
        linea.ctc = None
    return contadores


def _reocr_activo(perfil) -> bool:
    """Interruptor del re-OCR selectivo: ``LEGERE_REOCR`` manda sobre el perfil.

    ``LEGERE_REOCR=0`` apaga; cualquier otro valor no vacío enciende (pisa al
    perfil en ambos sentidos, como el resto de ``LEGERE_*``). Sin variable (o
    vacía) decide ``perfil.reocr`` — campo formal de ``perfiles.Perfil``
    (default True en todos los perfiles), apagable con ``Legere(reocr=False)``.
    El ``getattr`` con default tolera perfiles parciales de tests/terceros.
    """
    v = _entorno.interruptor("LEGERE_REOCR")
    if v is not None:
        return v
    return bool(getattr(perfil, "reocr", True))


def _caja_ampliada(caja: tuple[float, float, float, float],
                   ancho_img: int, alto_img: int) -> np.ndarray | None:
    """Caja 4x2 de la envolvente con margen ``REOCR_MARGEN`` del alto, acotada a la imagen.

    El margen recupera trazos que la caja de detección cortó (ascendentes,
    descendentes, primer/último glifo) — causa típica de confianza baja. Es
    proporcional al ALTO por lado (mínimo 2 px) para no arrastrar palabras
    vecinas en líneas anchas. Devuelve ``None`` si la caja trae coordenadas no
    finitas (NaN/inf) o si el recorte acotado queda degenerado (< 3 px por lado).
    """
    x0, y0, x1, y1 = caja
    if not all(map(math.isfinite, (x0, y0, x1, y1))):
        # explícito porque max/min de Python TRAGAN NaN (max(0.0, nan) → 0.0):
        # el recorte de una caja no finita sería basura geométrica silenciosa
        return None
    margen = max(2.0, REOCR_MARGEN * (y1 - y0))
    x0, y0 = max(0.0, x0 - margen), max(0.0, y0 - margen)
    x1, y1 = min(float(ancho_img), x1 + margen), min(float(alto_img), y1 + margen)
    if x1 - x0 < 3.0 or y1 - y0 < 3.0:
        return None
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def _reocr_dudosas(img: np.ndarray, dudosas: list[Linea], n_lineas: int,
                   reconocedor: Reconocedor, umbral: float,
                   decodificador=None, hotwords: list[str] | None = None,
                   ) -> tuple[list[Linea], list[Linea], dict]:
    """Reintenta las dudosas con contenido a mayor resolución antes de rendirse.

    Con ``decodificador`` (beam activo) cada relectura se re-decodifica con
    beam + ``hotwords`` ANTES del criterio de aceptación: la vía de rescate
    — la resolución extra y el boost del vocabulario empujan en
    la misma dirección, y la relectura solo sustituye si el resultado FINAL
    gana como siempre (jamás empeora).

    Para cada candidata (>= ``REOCR_MIN_ALFANUM`` caracteres alfanuméricos en
    el texto leído) se recorta su caja de la imagen corregida con margen del
    15 % del alto, se amplía ``REOCR_ESCALA``x con Lanczos y se re-reconoce —
    UN solo lote con el ``Reconocedor`` existente (misma sesión ONNX). La
    relectura sustituye texto/confianza/palabras solo si su texto también
    tiene >= ``REOCR_MIN_ALFANUM`` alfanuméricos (puros símbolos no entran a
    la capa confiable) y gana por ``REOCR_GANANCIA_MIN`` de confianza o cruza
    ``umbral``; la caja de la línea no cambia y las palabras sustituidas se
    re-anclan a su rango Y (las Y de la relectura describían la caja
    ampliada). Tope por página: ``min(REOCR_MAX_LINEAS,
    ceil(REOCR_MAX_FRACCION · n_lineas))``, priorizando las dudosas de mayor
    confianza (las más cerca del umbral son las rescatables).

    No muta ``dudosas``. Devuelve ``(rescatadas, aun_dudosas, contadores)``:
    las rescatadas son las que tras la relectura dejan de ser dudosas según
    ``post.filtrar`` (mismo criterio único de texto y confianza), ambas listas
    conservan el orden de entrada y los contadores son las claves de
    ``_REOCR_CEROS`` para el diagnóstico de página.
    """
    contadores = dict(_REOCR_CEROS)
    dudosas = list(dudosas)
    tope = min(REOCR_MAX_LINEAS, math.ceil(REOCR_MAX_FRACCION * n_lineas))
    candidatas = sorted(
        (i for i, ln in enumerate(dudosas)
         if sum(c.isalnum() for c in ln.texto) >= REOCR_MIN_ALFANUM),
        key=lambda i: -dudosas[i].confianza)[:tope]

    indices: list[int] = []
    cajas: list[np.ndarray] = []
    recortes: list[np.ndarray] = []
    alto_img, ancho_img = img.shape[:2]
    for i in candidatas:
        caja = _caja_ampliada(dudosas[i].caja, ancho_img, alto_img)
        if caja is None:
            continue
        recorte = recortar_caja(img, caja)
        recortes.append(cv2.resize(recorte, None, fx=REOCR_ESCALA,
                                   fy=REOCR_ESCALA,
                                   interpolation=cv2.INTER_LANCZOS4))
        cajas.append(caja)
        indices.append(i)
    if not indices:
        return [], dudosas, contadores

    contadores["n_reocr_intentadas"] = len(indices)
    # La caja ampliada es la que de verdad abarca el recorte: las posiciones
    # CTC (y las cajas de palabra) se interpolan sobre ella, no sobre la
    # envolvente original más estrecha.
    extra = {"devolver_logits": True} if decodificador is not None else {}
    relecturas = reconocedor.reconocer(img, cajas, recortes=recortes, **extra)
    if decodificador is not None:
        for nueva in relecturas:
            if nueva.ctc is not None:
                decodificador.decodificar_linea(nueva, hotwords=hotwords)
                nueva.ctc = None
    for i, nueva in zip(indices, relecturas):
        vieja = dudosas[i]
        if sum(c.isalnum() for c in nueva.texto) < REOCR_MIN_ALFANUM:
            # el criterio de contenido aplica también al texto NUEVO: sin él,
            # una relectura de puros símbolos ('$$' a 0.59, medido en la
            # validación interna) sustituiría a la original solo por cruzar el
            # umbral y entraría a la capa confiable de texto()/layout_texto
            _log.debug("re-OCR descartado por falta de contenido: %d car. (%.2f) "
                       "frente a %d car. (%.2f)", len(vieja.texto), vieja.confianza,
                       len(nueva.texto), nueva.confianza)
            continue
        if (nueva.confianza >= vieja.confianza + REOCR_GANANCIA_MIN
                or nueva.confianza >= umbral):
            # Las palabras de la relectura traen el rango Y de la caja
            # AMPLIADA (alto +2·margen): se re-anclan a la caja original para
            # no romper el invariante "palabra dentro de la línea" (el PDF
            # buscable deriva tamaño de fuente y línea base de las palabras).
            # Las X interpoladas sí describen los glifos reales y se conservan.
            y0, y1 = vieja.caja[1], vieja.caja[3]
            dudosas[i] = replace(
                vieja, texto=nueva.texto, confianza=float(nueva.confianza),
                palabras=[replace(p, caja=(p.caja[0], y0, p.caja[2], y1))
                          for p in nueva.palabras])
            contadores["n_reocr_mejoradas"] += 1
            _log.debug("re-OCR mejora %d car. (%.2f) → %d car. (%.2f)",
                       len(vieja.texto), vieja.confianza,
                       len(nueva.texto), nueva.confianza)
        else:
            _log.debug("re-OCR sin ganancia: %d car. (%.2f) frente a %d car. (%.2f)",
                       len(vieja.texto), vieja.confianza,
                       len(nueva.texto), nueva.confianza)
    rescatadas, aun_dudosas = post.filtrar(dudosas, umbral)
    contadores["n_reocr_rescatadas"] = len(rescatadas)
    return rescatadas, aun_dudosas, contadores


def _solapa_nativo(caja, nativas: list[Linea], umbral: float = 0.3) -> bool:
    """¿La caja (px) está cubierta en ``umbral`` o más de su área por alguna línea nativa?"""
    area = max(1e-9, (caja[2] - caja[0]) * (caja[3] - caja[1]))
    for n in nativas:
        ancho = min(caja[2], n.caja[2]) - max(caja[0], n.caja[0])
        alto = min(caja[3], n.caja[3]) - max(caja[1], n.caja[1])
        if ancho > 0 and alto > 0 and ancho * alto / area >= umbral:
            return True
    return False


def _pagina_nativa(cruda, base: dict) -> Pagina:
    """Página con capa de texto útil: una ``Linea`` por línea, sin tocar modelos.

    Si la ingesta trae ``lineas_nativas`` (geometría MEDIDA de la capa de
    texto, pt visuales), cada línea y palabra sale con su caja real escalada a
    píxeles del render (``pt · dpi/72`` — el mismo marco que ``Pagina.ancho``/
    ``alto``): el mapa, la capa relacional y las tablas funcionan también en
    páginas nativas. El TEXTO es idéntico al camino clásico (misma secuencia
    de caracteres); sin geometría, el comportamiento clásico queda intacto.
    """
    dpi = cruda.dpi_efectivo or 72
    nativas = getattr(cruda, "lineas_nativas", None)
    if nativas:
        if _entorno.booleano("LEGERE_NATIVO_DESGUIONAR", True):
            from .ingesta.pdf import unir_pares_guion
            nativas = unir_pares_guion(list(nativas))
        esc = dpi / 72.0
        lineas = []
        for ln in nativas:
            if not ln.texto.strip():
                continue
            palabras = [Palabra(texto=p.texto,
                                caja=tuple(v * esc for v in p.caja_pt),
                                confianza=1.0)
                        for p in ln.palabras if p.texto.strip()]
            lineas.append(Linea(texto=ln.texto,
                                caja=tuple(v * esc for v in ln.caja_pt),
                                confianza=1.0, palabras=palabras,
                                orden=len(lineas)))
        if _entorno.booleano("LEGERE_NATIVO_DESGUIONAR", True):
            # Mismo des-guionado de fin de renglón que las páginas OCR (``post.fusionar``): la palabra partida
            # por «-» (o U+2010, U+00AD) vuelve entera; solo con geometría medida, que es lo que decide la unión.
            lineas = [replace(ln, orden=i) for i, ln in enumerate(post.fusionar(lineas))]
    else:
        lineas = [Linea(texto=texto, caja=(0.0, 0.0, 0.0, 0.0), confianza=1.0,
                        palabras=[], orden=i)
                  for i, texto in enumerate(
                      ln for ln in cruda.texto_nativo.splitlines() if ln.strip())]
    oculto = getattr(cruda, "texto_oculto", 0)
    if oculto:
        # texto invisible/diminuto descartado en la ingesta (canal hacia el LLM)
        base = {**base, "texto_oculto_descartado": oculto}
    bidi = getattr(cruda, "bidi_descartados", 0)
    if bidi:
        # controles bidi quitados de la capa nativa (suplantación tipo Trojan Source)
        base = {**base, "bidi_descartados": bidi}
    cajas_img = getattr(cruda, "cajas_imagen", None)
    if cajas_img:
        # dónde la capa nativa tiene imágenes (sin su texto): ``comparar`` lo usa contra un escaneo
        base = {**base, "cajas_imagen": [list(c) for c in cajas_img]}
    return Pagina(indice=cruda.indice,
                  ancho=round(cruda.ancho_pt * dpi / 72.0),
                  alto=round(cruda.alto_pt * dpi / 72.0),
                  lineas=lineas,
                  transformacion=Transformacion(),
                  origen_texto="nativo",
                  calidad=_calidad.evaluar_nativa(lineas),
                  # mismas claves de calidad que una página OCR: el consumidor
                  # no tiene que ramificar por origen_texto. La calibrada se
                  # pisa con 1.0: el 1.0 de la capa nativa es "exacto por
                  # construcción", no una confianza CTC — calibrarlo (≈0.92)
                  # alarmaría sin motivo sobre texto que no pasó por el rec.
                  diagnostico={**base, "n_dudosas": 0,
                               **post.resumen_confianza(lineas),
                               "confianza_calibrada_media":
                                   1.0 if lineas else None})


def _pagina_error(indice: int, exc: Exception, base: dict) -> Pagina:
    _log.warning("página %d ilegible: %s", indice, exc)
    return Pagina(indice=indice, ancho=0, alto=0, lineas=[],
                  transformacion=Transformacion(),
                  calidad=_calidad.PAGINA_ILEGIBLE.copy(),
                  diagnostico={**base, "error": f"{type(exc).__name__}: {exc}",
                               "n_dudosas": 0, **post.resumen_confianza([])})


def _pagina_tiempo_agotado(presupuesto: limites.PresupuestoTiempo) -> Pagina:
    """Página marca del resultado PARCIAL: la primera que el presupuesto de tiempo dejó sin procesar.

    Mismo molde que ``_pagina_error`` (los consumidores ya saben saltar una página con
    ``diagnostico["error"]``) más ``diagnostico["tiempo_agotado"]``, que ``_anotar_documento``
    sube al ``Documento``.
    """
    exc = presupuesto.error()
    return Pagina(indice=presupuesto.omitida, ancho=0, alto=0, lineas=[],
                  transformacion=Transformacion(),
                  calidad=_calidad.PAGINA_ILEGIBLE.copy(),
                  diagnostico={"error": f"{type(exc).__name__}: {exc}",
                               "tiempo_agotado": presupuesto.diagnostico(),
                               "n_dudosas": 0, **post.resumen_confianza([])})


def marca_tiempo_agotado(doc: Documento) -> dict | None:
    """``diagnostico["tiempo_agotado"]`` si ``doc`` es un resultado parcial por tiempo; si no, None."""
    if doc.diagnostico.get("tiempo_agotado"):
        return doc.diagnostico["tiempo_agotado"]
    for pagina in reversed(doc.paginas):
        marca = (pagina.diagnostico or {}).get("tiempo_agotado")
        if marca:
            return marca
    return None


def _marcar_parcial(doc: Documento) -> None:
    """Sube al documento la marca de la página que cerró un resultado parcial (tiempo agotado)."""
    for pagina in reversed(doc.paginas):
        diag = pagina.diagnostico or {}
        if diag.get("tiempo_agotado"):
            doc.diagnostico["tiempo_agotado"] = dict(diag["tiempo_agotado"])
            doc.diagnostico["error"] = diag["error"]
            return


def _calidad_en_blanco(pagina: Pagina, imagen: np.ndarray | None) -> dict:
    """Calidad de una página del camino rápido: la que ``evaluar`` da a una hoja vacía, sin medirla de nuevo.

    Sin huella: las páginas en blanco no entran a la detección de duplicadas (``calidad.marcar_duplicadas``).
    """
    return {"puntaje": 0.0, "causas": ["en_blanco"], "gravedades": {"en_blanco": 1.0}, "causa_principal": "en_blanco",
            "recomendacion": "omitir", "mensaje": _calidad._mensaje("en_blanco", ["en_blanco"], "omitir", "vacia"),
            "en_blanco": True, "huella": None, "subtipo_blanco": "vacia"}


def _calidad_pagina(imagen: np.ndarray, pagina: Pagina, transformacion,
                    original: np.ndarray | None = None) -> dict:
    """Control de calidad de una página OCR; informativo: un fallo no tumba la página."""
    try:
        return _calidad.evaluar(imagen, pagina.diagnostico, pagina.lineas, transformacion,
                                pagina.ancho, pagina.alto, original=original)
    except Exception as exc:
        _log.debug("página %d: control de calidad omitido: %s", pagina.indice, exc)
        return {}


def _firmas_de_origen(ruta: str | Path, password: str | None, es_pdf: bool) -> dict | None:
    """Diagnóstico mínimo ``{"firmas": ...}`` del origen, para decidir ANTES de escribir si hay firma digital."""
    if not es_pdf:
        return None
    try:
        info = firmas.detectar_firmas(ruta, password)
    except Exception:                                  # noqa: BLE001  informativo
        return None
    return {"firmas": info} if info.get("firmado") else None


def _anotar_documento(doc: Documento, ruta: str | Path, password: str | None = None,
                      reescribe: bool = False) -> Documento:
    """Calidad del documento (duplicadas, resumen) y firmas del PDF de origen en ``doc.diagnostico``.

    ``reescribe``: la salida que se produce reescribe el PDF → avisa si estaba firmado.
    """
    _marcar_parcial(doc)
    _calidad.anotar_documento(doc)
    foliacion.anotar_documento(doc)
    union_paginas.anotar_documento(doc)
    firmas.anotar_documento(doc, ruta, password, reescribe)
    return doc


def _texto_pagina(pagina: Pagina) -> str:
    """Texto de la página en orden de lectura, SIN las líneas dudosas.

    Política única con ``salidas.layout_texto``: el ruido bajo el umbral de
    confianza no contamina el texto plano (las dudosas siguen íntegras al
    final de ``Pagina.lineas`` para quien quiera examinarlas o re-OCRearlas).
    """
    return "\n".join(linea.texto
                     for linea in post.lineas_confiables(pagina) if linea.texto)


def _pliegues_activo() -> bool:
    """Compatibilidad: ¿hay algún modo de pliegues encendido?"""
    return bool(_pliegues_modo())


class Legere(LegereEn, _LegereNucleo):
    # El cuerpo real vive en ``_LegereNucleo`` (nombres españoles, intactos); ``LegereEn`` (primero en el MRO) añade
    # los nombres ingleses y los kwargs ingleses del constructor, de ``word`` y de ``excel``. Ver docs/API-EN.md.
    __doc__ = _LegereNucleo.__doc__

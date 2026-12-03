"""Decodificación CTC por beam search con hotwords y LM opcional (pyctcdecode).

Viabilidad probada en esta máquina: ``pyctcdecode`` es agnóstico al
origen de la matriz CTC (OCR u ASR) y los hotwords funcionan INCLUSO sin KenLM
instalado — el primer escalón (solo hotwords) no necesita el LM. Este módulo
es la capa fina entre nuestra convención CTC y ``pyctcdecode``:

* labels DERIVADOS del charset respetando la convención del reconocedor
  (ver docs/DISENO.md): blank=0 → ``""`` primero; charset en 1..N; espacio en
  N+1 → ``" "`` al final. Es la MISMA tabla de ``construir_tabla_ctc`` — el
  caso de oro (tests) verifica el MAPEO comprobando que beam sin LM y sin
  hotwords reproduce el greedy sobre LÍNEAS NÍTIDAS reales. OJO: esa identidad
  NO es un invariante CTC — en distribuciones planas (las dudosas reales) el
  beam sin LM DIVERGE del greedy por diseño (suma de alineaciones por texto +
  poda ``TOKEN_MIN_LOGP`` frente a argmax por frame; medido e2e,
  RESULTADOS-FASE0 §12.1). La suite documenta la divergencia con una matriz
  plana.
* ``decodificar`` acepta la salida del rec tal cual (probabilidades del
  artefacto o logits crudos: ``softmax_si_hace_falta`` normaliza; a
  ``pyctcdecode`` SIEMPRE le llegan log-probs explícitos — ver
  ``_decodificar_completo``) y devuelve
  ``(texto, confianza, posiciones_x)`` con el MISMO mapeo frame→px del greedy
  (``posiciones_en_imagen``): los *word frames* que reporta pyctcdecode se
  interpolan por carácter sobre el contenido real del lienzo del lote.
* el LM KenLM es opcional y degradable: si la ruta no existe o ``kenlm`` no
  está instalado se decodifica SIN LM con un aviso — los hotwords siguen
  funcionando (plan B escalonado).
* integridad: el LM (y sus unigramas) que entrega un paquete de dominio llega
  con su SHA-256 fijado en el código del paquete (``fijar_sha256_lm``); antes
  de que KenLM parsee el ``.bin`` se comprueba, y un archivo alterado lanza
  ``ModeloAlteradoError`` (como un ONNX alterado). Un LM de ruta del usuario
  (``lm_ruta=``/``LEGERE_LM``) no tiene referencia: se carga como viene.

``pyctcdecode`` es dependencia opcional: importar este módulo nunca falla;
construir ``DecodificadorBeam`` sin el paquete lanza ``ImportError`` claro.
"""

from __future__ import annotations
from .. import _entorno

import hashlib
import logging
import os
import re
import threading
from pathlib import Path

import numpy as np

from .reconocimiento import construir_palabras, leer_charset, softmax_si_hace_falta

# pyctcdecode (y kenlm tras él) cuesta ~45 ms de import: se carga la primera vez
# que hace falta. ``build_ctcdecoder`` queda como atributo del módulo (None =
# paquete ausente, lo que los tests fuerzan con monkeypatch).
_PENDIENTE = object()
build_ctcdecoder = _PENDIENTE


_HOTWORDS_CACHE_LISTO = False
_candado_cache_hw = threading.Lock()


def _cachear_scorer_hotwords() -> None:
    """``decode_beams`` reconstruye el ``HotwordScorer`` (regex + trie de las palabras clave) en CADA llamada: ~3.5 ms por
    línea con las palabras del dominio, un 27 % del beam. El scorer es de solo lectura y depende solo de (palabras, peso):
    se memoiza esa construcción (mismo objeto, mismas decisiones). ``LEGERE_BEAM_CACHE_HW=0`` lo deja como estaba."""
    global _HOTWORDS_CACHE_LISTO
    if _HOTWORDS_CACHE_LISTO or (not _entorno.booleano("LEGERE_BEAM_CACHE_HW", True)):
        return
    with _candado_cache_hw:
        if _HOTWORDS_CACHE_LISTO:
            return
        try:
            import functools

            from pyctcdecode import decoder as _dec
            from pyctcdecode.language_model import HotwordScorer as _Base

            @functools.lru_cache(maxsize=16)
            def _construir(hotwords: tuple, peso: float):
                return _Base.build_scorer(list(hotwords), weight=peso)

            class _HotwordScorerCacheado(_Base):
                @classmethod
                def build_scorer(cls, hotwords=None, weight=_Base.build_scorer.__defaults__[-1]):
                    if (not _entorno.booleano("LEGERE_BEAM_CACHE_HW", True)):     # el interruptor vale también después de instalado
                        return _Base.build_scorer(hotwords, weight=weight)
                    try:
                        return _construir(tuple(hotwords or ()), float(weight))
                    except TypeError:        # palabras no hashables: sin memo
                        return _Base.build_scorer(hotwords, weight=weight)

            _dec.HotwordScorer = _HotwordScorerCacheado
        except Exception:        # pragma: no cover - versión de pyctcdecode distinta: se queda lo de siempre
            pass
        _HOTWORDS_CACHE_LISTO = True


def _constructor():
    """``build_ctcdecoder`` de pyctcdecode, o None si el paquete opcional no está."""
    global build_ctcdecoder
    if build_ctcdecoder is _PENDIENTE:
        try:
            from pyctcdecode import build_ctcdecoder as importado
        except ImportError:               # pragma: no cover - según el entorno
            importado = None
        build_ctcdecoder = importado
    return build_ctcdecoder

_log = logging.getLogger("legereocr.motores.decodificacion")

# Defaults de la decodificación (calibrables por benchmark):
BEAM_ANCHO = 24            # haz suficiente para líneas de OCR (cortas); barato
HOTWORD_PESO = 10.0        # default de pyctcdecode, probado en el smoke inicial
# Poda de candidatos por frame (default de pyctcdecode: p < ~0.7 % fuera).
# Se MIDIÓ ampliarla a -9 para dar alcance al rescate por hotword (la 'O'
# detrás de una 'Q'): en matrices de juguete el costo es despreciable, pero en
# las dudosas REALES del corpus GT (distribuciones planas de fotocopias
# degradadas) -9 multiplica el costo ~1000x (1.6 s frente a 1 ms por línea
# medido en una fuerte) y ALUCINA texto desde ruido puro ("LEY LEY LEY" desde
# una línea que el greedy lee vacía: el boost arma hotwords con frames blank).
# Los rescates legítimos viven muy por encima del piso (p(O) ~ 0.4 en el toy,
# ~0.05-0.3 en el glifo ambiguo real): -5 los conserva, corta la alucinación
# de raíz y deja el beam ~50x más barato por página.
TOKEN_MIN_LOGP = -5.0


# SHA-256 fijados por los paquetes de dominio para SUS artefactos de LM, por
# ruta absoluta (el núcleo no conoce nombres de archivos de ningún dominio).
_candado_fijados = threading.Lock()
_SHA256_FIJADOS: dict[str, frozenset[str]] = {}


def fijar_sha256_lm(ruta: str | Path, sha256: str | tuple[str, ...] | frozenset[str]) -> None:
    """Contrato de los paquetes de dominio: el artefacto ``ruta`` (``.bin`` o unigramas) que
    entregan solo se carga si su contenido coincide con ``sha256`` (fijado en SU código)."""
    conocidos = frozenset([sha256] if isinstance(sha256, str) else sha256)
    with _candado_fijados:
        _SHA256_FIJADOS[str(Path(ruta).resolve())] = conocidos


def _sha256_fijados(ruta: str | Path) -> frozenset[str] | None:
    with _candado_fijados:
        return _SHA256_FIJADOS.get(str(Path(ruta).resolve()))


def _exigir_sha256(ruta: str | Path, sha: str, conocidos: frozenset[str]) -> None:
    """``ModeloAlteradoError`` si ``sha`` no es el fijado (salvo ``LEGERE_VERIFICAR_MODELOS=0``)."""
    from .sesiones import VAR_VERIFICAR_MODELOS, _avisar_una_vez, _verificacion_activa

    if sha in conocidos:
        return
    if not _verificacion_activa():
        _avisar_una_vez(f"lm-desactivada:{ruta}:{sha}",
                        "LM %s: SHA-256 %s... NO coincide con el fijado por su dominio; se "
                        "carga porque %s=0", ruta, sha[:12], VAR_VERIFICAR_MODELOS)
        return
    from .descarga import ModeloAlteradoError

    raise ModeloAlteradoError(
        f"LM '{ruta}': SHA-256 {sha[:12]}... no coincide con el fijado por su paquete de "
        "dominio: archivo alterado o corrupto, NO se carga")


def verificar_lm(ruta: str | Path) -> None:
    """Exige el SHA-256 fijado del ``.bin`` ANTES de que KenLM lo parsee (si su dominio lo fijó).

    KenLM solo abre por ruta: esto cierra el archivo alterado EN REPOSO, no una
    sustitución en el instante entre este hash y la apertura (riesgo residual).
    Se hashea siempre de nuevo (sin caché por identidad: ~50 MB, una vez por
    decodificador), así que ni restaurar las fechas del archivo lo esquiva.
    """
    conocidos = _sha256_fijados(ruta)
    if conocidos is None:
        return
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while bloque := f.read(1 << 20):
            h.update(bloque)
    _exigir_sha256(ruta, h.hexdigest(), conocidos)


def pyctcdecode_disponible() -> bool:
    """True si el paquete opcional ``pyctcdecode`` está instalado."""
    return _constructor() is not None


def mensaje_beam_no_disponible() -> str:
    """Qué falta para el beam/LM, con el Python en uso y qué hacer (pyctcdecode fija ``numpy<2``)."""
    import sys
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    if sys.version_info >= (3, 13):
        return (f"el beam y el LM necesitan el paquete opcional 'pyctcdecode', que no se instala en Python {version} "
                "(exige numpy 1.26, sin ruedas para 3.13 o superior): use Python 3.10 a 3.12 "
                "(pip install \"legereocr[beam]\") o siga con el decodificador greedy, que no lo necesita")
    return (f"el beam y el LM necesitan el paquete opcional 'pyctcdecode' (Python {version}): "
            "pip install \"legereocr[beam]\" (baja numpy a 1.26 y OpenCV a 4.11); "
            "sin él se usa el decodificador greedy")


class DecodificadorBeam:
    """Beam search CTC sobre los logits del reconocedor, con hotwords por llamada.

    ``charset``: las N entradas del charset del modelo (lista o ruta del
    archivo una-entrada-por-línea, p. ej. ``modelos/rec_latin_charset.txt``)
    SIN blank ni espacio — esta clase los coloca según nuestra convención
    (blank=0, espacio=N+1; ``con_espacio=False`` para cabezas de N+1 clases).
    ``lm_ruta``: KenLM ``.bin``/``.arpa`` opcional; si falta el archivo o el
    paquete ``kenlm``, se degrada a decodificar sin LM (aviso, no error).
    ``unigramas_ruta``: vocabulario opcional del LM (una palabra por línea).

    El scorer de hotwords se construye POR LLAMADA dentro de pyctcdecode:
    hotwords distintos por documento sin reconstruir nada (verificado en el
    smoke inicial). Thread-safe para nuestro uso: ``decode_beams`` no muta
    estado compartido del decoder.
    """

    def __init__(self, charset: list[str] | str | Path, lm_ruta: str | Path | None = None,
                 unigramas_ruta: str | Path | None = None, con_espacio: bool = True):
        if _constructor() is None:
            raise ImportError("DecodificadorBeam: " + mensaje_beam_no_disponible())
        if isinstance(charset, (str, Path)):
            charset = leer_charset(Path(charset))
        charset = list(charset)
        if not charset:
            raise ValueError("charset vacío: se esperan las N entradas del modelo rec")
        if "" in charset:
            raise ValueError("el charset no debe traer el blank: va implícito en 0")
        if con_espacio and " " in charset:
            raise ValueError("el charset no debe traer el espacio: va implícito en N+1")
        # Convención CTC del reconocedor: blank=0, charset=1..N,
        # espacio=N+1 — idéntica a reconocimiento.construir_tabla_ctc.
        self._labels: list[str] = [""] + charset + ([" "] if con_espacio else [])
        self._indice: dict[str, int] = {c: i for i, c in enumerate(self._labels)}
        self._idx_espacio: int | None = len(self._labels) - 1 if con_espacio else None
        _cachear_scorer_hotwords()
        self._decoder = self._construir_decoder(lm_ruta, unigramas_ruta)

    @classmethod
    def desde_tabla(cls, tabla: list[str], lm_ruta: str | Path | None = None,
                    unigramas_ruta: str | Path | None = None) -> "DecodificadorBeam":
        """Constructor desde la tabla CTC YA construida (``Reconocedor.tabla_ctc``).

        Garantiza el mapeo bit-idéntico al del greedy aunque el charset venga
        de los metadatos del ONNX en vez del archivo.
        """
        if not tabla or tabla[0] != "":
            raise ValueError("tabla CTC inválida: el índice 0 debe ser el blank \"\"")
        con_espacio = tabla[-1] == " "
        charset = tabla[1:-1] if con_espacio else tabla[1:]
        return cls(charset, lm_ruta, unigramas_ruta, con_espacio=con_espacio)

    @property
    def labels(self) -> list[str]:
        """Tabla índice CTC → carácter con la que se construyó el decoder."""
        return list(self._labels)

    def _cerrar(self) -> None:
        """Suelta el decoder de pyctcdecode (y con él el KenLM cargado en memoria).

        Idempotente: una segunda llamada no hace nada. Decodificar tras cerrar
        levanta ``AttributeError`` (``_decoder`` es ``None``) — error Python
        claro, no un crash. ``Legere.cerrar`` solo lo invoca con el pool ya
        parado, así que no hay decodificaciones en vuelo.
        """
        self._decoder = None

    def _construir_decoder(self, lm_ruta, unigramas_ruta):
        lm = self._resolver_lm(lm_ruta)
        if lm is not None:
            verificar_lm(lm)   # antes de todo y fuera del try: un LM alterado no se degrada en silencio
        if lm is not None and not unigramas_ruta:
            unigramas_ruta = self._buscar_unigramas(lm)
            if unigramas_ruta is None:
                _log.warning(
                    "LM %s sin unigramas: pase lm_unigramas= o ponga el archivo "
                    "junto al .bin (<nombre>_unigramas.txt); sin ellos pyctcdecode "
                    "avisa «Unigrams not provided» y el decodificado puede salir "
                    "mucho peor", lm)
        unigramas = self._leer_unigramas(unigramas_ruta) if lm else None
        if lm is not None:
            try:
                return _constructor()(self._labels, kenlm_model_path=lm,
                                        unigrams=unigramas)
            except Exception as exc:
                # kenlm sin instalar o .bin corrupto: el OCR no se cae por el
                # LM — hotwords y beam funcionan sin él (plan B-2)
                _log.warning("LM %s inutilizable (%s): se decodifica sin LM "
                             "(los hotwords siguen funcionando)", lm, exc)
        return _constructor()(self._labels)

    @staticmethod
    def _resolver_lm(lm_ruta) -> str | None:
        """Ruta del LM; una ruta pedida que no existe es un error, no una degradación."""
        if not lm_ruta:
            return None
        ruta = Path(lm_ruta)
        if not ruta.is_file():
            raise FileNotFoundError(f"LM no encontrado en {ruta}")
        return str(ruta)

    @staticmethod
    def _buscar_unigramas(lm: str) -> Path | None:
        """Unigramas junto al .bin por convención, o ``None``.

        Candidatos, en orden: ``<nombre>_unigramas.txt``, ``<nombre>.unigramas.txt``,
        ``<nombre sin sufijo Ngram>_unigramas.txt`` (es_legal_4gram.bin →
        es_legal_unigramas.txt) y ``unigramas.txt``.
        """
        ruta = Path(lm)
        base = re.sub(r"[_.-]?\d+gram$", "", ruta.stem)
        candidatos = [f"{ruta.stem}_unigramas.txt", f"{ruta.stem}.unigramas.txt",
                      f"{base}_unigramas.txt", "unigramas.txt"]
        for nombre in candidatos:
            c = ruta.with_name(nombre)
            if c.is_file():
                return c
        return None

    @staticmethod
    def _leer_unigramas(unigramas_ruta) -> list[str] | None:
        if not unigramas_ruta:
            return None
        ruta = Path(unigramas_ruta)
        if not ruta.is_file():
            _log.warning("unigramas no encontrados en %s: se ignoran", ruta)
            return None
        datos = ruta.read_bytes()
        conocidos = _sha256_fijados(ruta)
        if conocidos is not None:   # verificado sobre los MISMOS bytes que se usan
            _exigir_sha256(ruta, hashlib.sha256(datos).hexdigest(), conocidos)
        palabras = [ln.strip() for ln in datos.decode("utf-8").splitlines()]
        return [p for p in palabras if p] or None

    # ------------------------------ decodificación ------------------------------

    def decodificar(self, logits: np.ndarray, hotwords: list[str] | None = None,
                    hotword_weight: float = HOTWORD_PESO, beam_width: int = BEAM_ANCHO,
                    *, ancho_lote: int | None = None, ancho_contenido: int | None = None,
                    x0: float = 0.0, x1: float | None = None,
                    ) -> tuple[str, float, list[float]]:
        """Beam search sobre ``logits (T, clases)`` → ``(texto, confianza, posiciones_x)``.

        ``logits`` admite la salida del rec tal cual (probabilidades del
        artefacto o logits crudos). ``confianza`` agrega como el greedy (media
        de la probabilidad por carácter — la del carácter ELEGIDO por el beam
        en sus frames, no la del argmax). ``posiciones_x`` trae el centro x
        aproximado de cada carácter del texto (espacios incluidos), derivado
        de los *word frames* del beam con el mapeo frame→px del greedy: con
        ``ancho_lote``/``ancho_contenido`` (lienzo del lote y contenido real,
        ver ``DatosCtc``) y ``x0``/``x1`` (bordes de la caja en px) las
        posiciones quedan en píxeles de la imagen; sin geometría son
        fracciones en ``[x0, x1]`` = ``[0, 1]``.

        Sin LM y sin hotwords el texto coincide con el greedy EN LÍNEAS
        NÍTIDAS (el caso de oro de la suite verifica así el mapeo de labels);
        en distribuciones planas DIVERGE por diseño — la suma de alineaciones
        puede preferir otro texto que el argmax por frame (test de la matriz
        plana). ``hotwords`` se puntúan por llamada (por documento) con
        ``hotword_weight``; funcionan sin LM.
        """
        texto, caracteres, confianzas, centros, pasos = self._decodificar_completo(
            logits, hotwords, hotword_weight, beam_width)
        if not caracteres:
            return "", 0.0, []
        if ancho_lote is None:
            ancho_lote = pasos              # sin lote: los frames SON el lienzo
        if ancho_contenido is None:
            ancho_contenido = ancho_lote    # sin padding declarado
        if x1 is None:
            x1 = x0 + 1.0                   # fracciones [x0, x0+1]
        posiciones = _centros_a_px(centros, pasos, ancho_lote, ancho_contenido,
                                   float(x0), float(x1))
        return texto, float(np.mean(confianzas)), [float(p) for p in posiciones]

    def decodificar_linea(self, linea, hotwords: list[str] | None = None,
                          hotword_weight: float = HOTWORD_PESO,
                          beam_width: int = BEAM_ANCHO) -> bool:
        """Re-decodifica una ``LineaRec`` EN SITIO con su matriz CTC (``linea.ctc``).

        Sustituye ``texto``, ``confianza``, ``posiciones_x`` y ``palabras``
        por la salida del beam, con la MISMA geometría frame→px y el MISMO
        constructor de palabras del greedy (la caja de la línea no cambia).
        Devuelve ``True`` si el texto cambió. Requiere que la línea venga de
        ``Reconocedor.reconocer(..., devolver_logits=True)``.
        """
        datos = getattr(linea, "ctc", None)
        if datos is None:
            raise ValueError("la línea no trae matriz CTC: reconocer con "
                             "devolver_logits=True para decodificar con beam")
        x0, y0, x1, y1 = linea.caja
        texto, caracteres, confianzas, centros, pasos = self._decodificar_completo(
            datos.probs, hotwords, hotword_weight, beam_width)
        cambio = texto != linea.texto
        if not caracteres:
            linea.texto, linea.confianza = "", 0.0
            linea.posiciones_x, linea.palabras = [], []
            return cambio
        posiciones = _centros_a_px(centros, pasos, datos.ancho_lote,
                                   datos.ancho_contenido, float(x0), float(x1))
        linea.texto = texto
        linea.confianza = float(np.mean(confianzas))
        linea.posiciones_x = [float(p) for p in posiciones]
        linea.palabras = construir_palabras(caracteres, np.asarray(confianzas),
                                            posiciones, linea.caja)
        return cambio

    def _decodificar_completo(self, logits, hotwords, hotword_weight, beam_width,
                              ) -> tuple[str, list[str], list[float], list[float], int]:
        """Núcleo común: ``(texto, caracteres, confianzas, centros_frame, T)``.

        ``caracteres`` incluye los espacios entre palabras (como el greedy);
        ``centros_frame`` son centros FRACCIONARIOS de frame por carácter,
        listos para ``_centros_a_px``.
        """
        probs = np.asarray(logits, dtype=np.float32)
        if probs.ndim != 2:
            raise ValueError(f"se espera una matriz CTC (T, clases); "
                             f"llegó shape {probs.shape}")
        if probs.shape[1] != len(self._labels):
            raise ValueError(
                f"charset desalineado: la matriz trae {probs.shape[1]} clases y "
                f"los labels son {len(self._labels)} (blank + charset"
                f"{' + espacio' if self._idx_espacio is not None else ''})")
        if probs.shape[0] == 0:
            return "", [], [], [], 0
        probs = softmax_si_hace_falta(probs)
        hw = [h for h in (hotwords or []) if h and str(h).strip()] or None
        # A pyctcdecode se le entregan LOG-PROBS EXPLÍCITOS, jamás probabilidades:
        # su decode_beams adivina el formato con math.isclose(suma_fila, 1)
        # (rel_tol=1e-9) y la salida del rec INT8 suma 1±1e-7 — caía en la rama
        # _log_softmax (softmax SOBRE probabilidades), todos los log-probs
        # quedaban < TOKEN_MIN_LOGP con 504 clases (log 1/504 ≈ −6.2) y el beam
        # degeneraba al argmax por frame SIN aviso: hotwords y LM muertos en el
        # objetivo real (INT8 + VNNI). Con log-probs verdaderos la rama
        # _log_softmax es identidad (logsumexp ≈ 0) y el fork no decide nada.
        # El clip espeja el MIN_TOKEN_CLIP_P=1e-15 de pyctcdecode; ``probs``
        # sigue lineal para las confianzas de _alinear_frames.
        log_probs = np.log(np.clip(probs, 1e-15, 1.0))
        beams = self._decoder.decode_beams(
            log_probs, beam_width=beam_width, token_min_logp=TOKEN_MIN_LOGP,
            hotwords=hw, hotword_weight=hotword_weight)
        if not beams:
            return "", [], [], [], probs.shape[0]
        mejor = beams[0]
        texto, frames = mejor[0], mejor[2]   # (texto, lm_state, word_frames, ...)
        if not texto:
            return "", [], [], [], probs.shape[0]
        if _entorno.booleano("LEGERE_BEAM_DIGITOS", True):
            frames, texto = self._proteger_digitos(frames, texto, probs)
        caracteres, confianzas, centros = self._alinear_frames(frames, probs)
        return texto, caracteres, confianzas, centros, probs.shape[0]

    def _palabras_greedy(self, probs: np.ndarray) -> list[tuple[str, tuple[int, int]]]:
        """Greedy (argmax por frame, colapso CTC) como ``(palabra, (f0, f1))`` semiabierto."""
        idx = probs.argmax(axis=1)
        palabras: list[tuple[str, tuple[int, int]]] = []
        actual: list[str] = []
        ini = fin = 0
        previo = 0
        for t, i in enumerate(idx):
            i = int(i)
            if i != previo and i != 0:
                c = self._labels[i]
                if c == " ":
                    if actual:
                        palabras.append(("".join(actual), (ini, fin)))
                        actual = []
                else:
                    if not actual:
                        ini = t
                    actual.append(c)
                    fin = t + 1
            elif i == previo and i != 0 and actual and self._labels[i] != " ":
                fin = t + 1
            previo = i
        if actual:
            palabras.append(("".join(actual), (ini, fin)))
        return palabras

    def _proteger_digitos(self, frames, texto: str, probs: np.ndarray):
        """El LM/hotwords corrigen LETRAS, nunca la secuencia de dígitos de un número.

        Agrupa las palabras del beam y del greedy que se solapan en frames; si
        en un grupo hay dígitos y las firmas por palabra (dígitos + separadores
        ``.,-/:``, y cuántas palabras) del beam difieren de la del greedy, el grupo conserva las palabras del greedy.
        Regla general, sin vocabulario de dominio.
        """
        greedy = self._palabras_greedy(probs)
        if not greedy or not frames:
            return frames, texto
        beam = [(p, (int(a), int(b))) for p, (a, b) in frames]
        nodos = [("b", i, w) for i, w in enumerate(beam)] +                 [("g", i, w) for i, w in enumerate(greedy)]
        padre = list(range(len(nodos)))

        def raiz(x):
            while padre[x] != x:
                padre[x] = padre[padre[x]]
                x = padre[x]
            return x
        nb = len(beam)
        for i, (_, (a0, a1)) in enumerate(beam):
            for j, (_, (b0, b1)) in enumerate(greedy):
                if a0 < b1 and b0 < a1:
                    padre[raiz(i)] = raiz(nb + j)
        grupos: dict[int, list[int]] = {}
        for k in range(len(nodos)):
            grupos.setdefault(raiz(k), []).append(k)
        cambio = False
        salida: list[tuple[int, tuple[str, tuple[int, int]]]] = []
        for miembros in grupos.values():
            bs = [nodos[k][2] for k in miembros if k < nb]
            gs = [nodos[k][2] for k in miembros if k >= nb]
            sb = [_firma_numerica(w) for w, _ in bs]
            sg = [_firma_numerica(w) for w, _ in gs]
            if gs and sb != sg and any(c.isdigit() for f in sb + sg for c in f):
                elegido = gs
                cambio = True
            else:
                elegido = bs
            salida.extend((w[1][0], w) for w in elegido)
        if not cambio:
            return frames, texto
        salida.sort(key=lambda t: t[0])
        nuevos = [w for _, w in salida]
        return nuevos, " ".join(p for p, _ in nuevos)

    def _alinear_frames(self, frames, probs: np.ndarray,
                        ) -> tuple[list[str], list[float], list[float]]:
        """Word frames de pyctcdecode → carácter a carácter (con espacios).

        pyctcdecode reporta ``(palabra, (frame_inicio, frame_fin))`` semiabierto
        por PALABRA; los caracteres se interpolan linealmente dentro de su
        rango (centro en ``f0 + (f1-f0)·(j+0.5)/k`` — el análogo continuo del
        ``t+0.5`` del greedy) y su confianza es la probabilidad MÁXIMA de ese
        carácter dentro de su sub-rango de frames AMPLIADO ±1: el
        ``_merge_beams`` de pyctcdecode conserva los frames de UNA de las
        alineaciones fusionadas, así que el borde puede venir corrido un frame
        respecto de la emisión real (verificado con un caso de juguete) — sin
        el margen, el último carácter de una palabra puede leer su
        probabilidad un frame antes de donde de verdad disparó. El espacio
        entre palabras se centra en el hueco y su confianza es
        ``max(p_espacio, p_blank)`` ahí (CTC representa el hueco con
        cualquiera de los dos).
        """
        pasos = probs.shape[0]
        caracteres: list[str] = []
        confianzas: list[float] = []
        centros: list[float] = []
        fin_previo: float | None = None
        for palabra, (f0, f1) in frames:
            f0 = max(0, min(int(f0), pasos - 1))
            f1 = max(f0 + 1, min(int(f1), pasos))
            if fin_previo is not None:
                centro = (fin_previo + f0) / 2.0
                frame = min(int(centro), pasos - 1)
                conf = float(probs[frame, 0])
                if self._idx_espacio is not None:
                    conf = max(conf, float(probs[frame, self._idx_espacio]))
                caracteres.append(" ")
                centros.append(centro)
                confianzas.append(conf)
            k = max(len(palabra), 1)
            paso = (f1 - f0) / k
            for j, caracter in enumerate(palabra):
                ini, fin = f0 + paso * j, f0 + paso * (j + 1)
                fa = max(0, min(int(ini), pasos - 1) - 1)
                fb = min(max(int(np.ceil(fin)), fa + 2) + 1, pasos)
                idx = self._indice.get(caracter)
                caracteres.append(caracter)
                centros.append((ini + fin) / 2.0)
                confianzas.append(float(probs[fa:fb, idx].max())
                                  if idx is not None else 0.0)
            fin_previo = float(f1)
        return caracteres, confianzas, centros


def _firma_numerica(texto: str) -> str:
    """Solo dígitos y separadores numéricos, en orden (lo que el LM no puede alterar)."""
    return "".join(c for c in texto if c.isdigit() or c in ".,-/:")


def _centros_a_px(centros: list[float], pasos: int, ancho_lote: int,
                  ancho_contenido: int, x0: float, x1: float) -> np.ndarray:
    """Centros fraccionarios de frame → centros x en px (espejo del greedy).

    Misma regla de tres de ``posiciones_en_imagen``: el frame ``t`` cae en el
    lienzo en ``t·ancho_lote/T`` (los centros ya vienen con su +0.5 implícito)
    y la fracción sobre el contenido real se interpola en ``[x0, x1]``.
    """
    lienzo = np.asarray(centros, dtype=np.float64) * (ancho_lote / max(pasos, 1))
    fraccion = np.clip(lienzo / max(ancho_contenido, 1e-6), 0.0, 1.0)
    return x0 + fraccion * (x1 - x0)

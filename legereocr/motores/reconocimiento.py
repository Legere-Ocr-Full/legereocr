"""Reconocedor de texto (latin_PP-OCRv5_rec_mobile) con CTC greedy y posiciones.

Convenciones verificadas en el smoke test inicial (``scripts/humo.py``):

* recortes por perspectiva (``getPerspectiveTransform``) a alto 48 con ancho
  proporcional; entrada **BGR**; normalización ``(x/255 - 0.5) / 0.5``; el
  padding a la derecha queda en 0.0 (gris medio normalizado), como RapidOCR;
* batching: lotes de ``perfil.rec_batch`` con el MISMO lienzo, el
  de cada línea (su ancho redondeado a una rejilla discreta de 64 px, tope
  1600) — shapes repetidas reutilizan los chunks del arena de ORT en vez de
  hacerlo crecer; DES-ordenado al final (``_lotes``);
* CTC: blank=0, charset=1..N, espacio=N+1 (``use_space_char``); el artefacto
  emite probabilidades (softmax solo si llegan logits).

Además del texto, cada línea trae ``posiciones_x`` (centro x aproximado por
carácter, del alineamiento CTC greedy) y ``palabras`` (cortes por el carácter
espacio, con caja interpolada por palabra).
"""

from __future__ import annotations
from .. import _entorno

import logging
import functools
import math
import os
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..paralelo import ejecutar_con_ayuda
from ..tipos import Palabra
from .deteccion import asegurar_bgr
from .espacios import insertar_espacios, umbral_espacios
from .formas import aplicar_formas, formas_activas
from .recorte import CERROJO_POLARIDAD, ESTADISTICA_POLARIDAD, fondo_oscuro, invertir, modo_invertido
from .cache_rec import cache_global, clave_linea
from .sesiones import crear_sesion, resolver_ruta_modelo, trabajadores_propio, verificar_modelo

# Reconocedores cuya salida CTC viene en orden VISUAL (izquierda→derecha) aunque la escritura
# sea de derecha a izquierda: hay que reordenarla a orden lógico (como el CTCLabelDecode
# de PaddleOCR para el diccionario árabe). Cubre ar, fa, ur, ug, ps, sd.
RECONOCEDORES_RTL = frozenset({"rec_arabic"})
_RUN_LTR = re.compile(r"[a-zA-Z0-9 :*./%+\-]")

ALTO_REC = 48
ANCHO_BASE = 320
ANCHO_TOPE = 1600        # tope del lienzo por lote: evita un arena gigante
PASO_ANCHO_LOTE = 64     # rejilla de anchos discretos: estabiliza el arena
LOTE_DEFECTO = 8
ANCHO_MIN_PROPIO = 8     # ancho mínimo que acepta el motor Tesela (una línea más angosta se rellena hasta aquí)
FACTOR_LIENZO_MAX = 2.0  # un lote no mezcla lienzos que difieran en más de este factor
# Tope de píxeles de lienzo por lote (B × ancho). Medido con el rec latin en 8 hilos: el coste por
# píxel es ~10-13 µs hasta ~4-5 mil píxeles por lote y sube a 18-24 µs con lotes de 8×1600 (las
# activaciones salen de caché). Sobre páginas reales 3200 fue el mínimo (2048-3200 plano; 6400 y
# «sin tope» son 10-25 % más lentos en el rec). 0 = sin tope (``LEGERE_REC_PX_LOTE``).
PX_LOTE_MAX = 3200
# Con pocos hilos por sesión el tope baja: las activaciones de un lote deben caber en la caché de los núcleos que lo
# calculan. Medido con 8 procesos de 1 hilo a la vez (rec de 8×320 px): el lote de 8 cuesta 5.2× más por línea que solo
# y el de 1 solo 1.5× (benchmark/RESULTADOS-ESCALADO-PROCESOS.md). 400 px/hilo da 3200 con 8 hilos (lo ya medido).
PX_POR_HILO = 400


def ancho_lote_bucket(ratio_max: float) -> int:
    """Ancho del lienzo del lote en la rejilla discreta [320, 384, ..., 1600].

    Redondear hacia arriba a múltiplos de 64 limita las shapes de entrada del
    rec a 21 valores: el arena de ORT reutiliza chunks en vez de acumular uno
    por cada ancho continuo distinto. El padding extra es marginal
    porque los lotes van ordenados por aspect ratio.
    """
    bruto = int(math.ceil(ALTO_REC * max(ratio_max, 1.0)))
    en_rejilla = PASO_ANCHO_LOTE * math.ceil(bruto / PASO_ANCHO_LOTE)
    return min(ANCHO_TOPE, max(ANCHO_BASE, en_rejilla))


def _tope_px_lote(intra_op: int | None = None) -> int:
    """``LEGERE_REC_PX_LOTE`` (entero >= 0; 0 = sin tope) o ``min(PX_LOTE_MAX, PX_POR_HILO × hilos de la sesión)``."""
    crudo = os.environ.get("LEGERE_REC_PX_LOTE", "").strip()
    if crudo:
        try:
            return max(0, int(crudo))
        except ValueError:
            logging.getLogger("legereocr.motores.reconocimiento").warning(
                "LEGERE_REC_PX_LOTE=%r ignorada (entero >= 0; 0 = sin tope)", crudo)
    if intra_op and intra_op > 0:
        return min(PX_LOTE_MAX, PX_POR_HILO * int(intra_op))
    return PX_LOTE_MAX


@dataclass
class DatosCtc:
    """Matriz CTC de UNA línea + geometría del lote, para decodificar aparte.

    ``probs``: matriz ``(T, clases)`` tras ``softmax_si_hace_falta`` (copia
    propia, no una vista del lote). ``ancho_lote``/``ancho_contenido``: el
    lienzo del lote y los píxeles con contenido real del recorte — los MISMOS
    valores con los que el greedy interpola ``posiciones_x``
    (``posiciones_en_imagen``); un decodificador externo (beam search) los
    necesita para mapear frame→px de forma idéntica.
    """

    probs: np.ndarray
    ancho_lote: int
    ancho_contenido: int


@dataclass
class LineaRec:
    """Línea reconocida, en píxeles de la imagen de entrada (sin orden de lectura)."""

    texto: str
    confianza: float                            # media de los caracteres CTC elegidos
    caja: tuple[float, float, float, float]     # x0,y0,x1,y1 (envolvente de la caja 4x2)
    posiciones_x: list[float]                   # centro x aproximado de cada carácter
    palabras: list[Palabra] = field(default_factory=list)
    ctc: DatosCtc | None = None                 # solo con reconocer(devolver_logits=True)


def recortar_caja(img: np.ndarray, caja: np.ndarray) -> np.ndarray:
    """Recorte por perspectiva, adaptado de ``get_rotate_crop_image`` de PaddleOCR/PaddleX (Apache-2.0, ver NOTICE)."""
    ancho = int(max(np.linalg.norm(caja[0] - caja[1]), np.linalg.norm(caja[2] - caja[3])))
    alto = int(max(np.linalg.norm(caja[0] - caja[3]), np.linalg.norm(caja[1] - caja[2])))
    ancho, alto = max(ancho, 1), max(alto, 1)
    destino = np.float32([[0, 0], [ancho, 0], [ancho, alto], [0, alto]])
    matriz = cv2.getPerspectiveTransform(caja.astype(np.float32), destino)
    recorte = cv2.warpPerspective(img, matriz, (ancho, alto),
                                  borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if recorte.shape[0] / max(recorte.shape[1], 1) >= 1.5:
        recorte = np.rot90(recorte)  # línea vertical: tumbarla
    return recorte


def normalizar_recorte(recorte: np.ndarray, ancho_lote: int) -> tuple[np.ndarray, int]:
    """Resize a alto 48 + padding derecho + ``(x/255-0.5)/0.5``; CHW float32.

    Devuelve ``(tensor [3,48,ancho_lote], ancho_contenido)``: el segundo valor
    delimita los píxeles con contenido real (el resto es padding).
    """
    h, w = recorte.shape[:2]
    ancho_r = max(1, min(ancho_lote, int(math.ceil(ALTO_REC * w / max(h, 1)))))
    redim = cv2.resize(recorte, (ancho_r, ALTO_REC)).astype(np.float32)
    redim = (redim / 255.0 - 0.5) / 0.5
    lienzo = np.zeros((ALTO_REC, ancho_lote, 3), dtype=np.float32)
    lienzo[:, :ancho_r] = redim
    return lienzo.transpose(2, 0, 1), ancho_r


def softmax_si_hace_falta(salida: np.ndarray) -> np.ndarray:
    """El ONNX de PP-OCR rec ya emite probabilidades (cada fila suma 1); si
    llegan logits, aplica softmax sobre la dimensión de clases.

    La detección es por SUMA POR FILA (≈1 ⇒ ya son probabilidades), NO por rango
    [0,1]: un rec cuantizado (INT8) puede emitir una probabilidad con una
    excursión numérica mínima (un −1e-5 o un 1+1e-4 por redondeo) y el guard
    viejo de min/max la tomaba por logits → softmax sobre probabilidades (doble
    softmax) → distribución aplastada y confianzas colapsadas EN SILENCIO (texto
    vacío, justo en el camino INT8 de uso real). La suma por fila es inmune a
    esa excursión. Mediana de las sumas para no dejar que una fila atípica
    decida por todas.
    """
    sumas = salida.sum(axis=-1)
    if np.isclose(np.median(sumas), 1.0, atol=1e-2):
        return salida
    desplazada = salida - salida.max(axis=-1, keepdims=True)
    exp = np.exp(desplazada)
    return exp / exp.sum(axis=-1, keepdims=True)


def decodificar_ctc(probs: np.ndarray,
                    tabla: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Greedy CTC sobre ``probs (T, C)``: colapsa repetidos y quita blanks.

    Devuelve ``(caracteres, confianzas, timesteps)`` de los elegidos no-blank;
    el timestep conservado de cada racha es el primero.
    """
    indices = probs.argmax(axis=-1)
    confianzas = probs[np.arange(len(indices)), indices]
    previos = np.concatenate(([-1], indices[:-1]))
    utiles = (indices != 0) & (indices != previos)
    ts = np.flatnonzero(utiles)
    return [tabla[indices[t]] for t in ts], confianzas[ts], ts


def posiciones_en_imagen(ts: np.ndarray, pasos: int, ancho_lote: int,
                         ancho_contenido: int, x0: float, x1: float) -> np.ndarray:
    """Timesteps CTC → centros x en píxeles de la imagen (lineal sobre la caja).

    El timestep ``t`` cae en el lienzo del lote en ``(t+0.5)·ancho_lote/T``;
    la fracción sobre el contenido real del recorte se interpola en [x0, x1].
    """
    centros = (ts.astype(np.float64) + 0.5) * (ancho_lote / max(pasos, 1))
    fraccion = np.clip(centros / max(ancho_contenido, 1e-6), 0.0, 1.0)
    return x0 + fraccion * (x1 - x0)


def construir_palabras(caracteres: list[str], confianzas: np.ndarray,
                       posiciones: np.ndarray,
                       caja: tuple[float, float, float, float]) -> list[Palabra]:
    """Corta la línea por el carácter espacio del CTC y asigna caja a cada palabra.

    Cajas interpoladas: cada palabra va de su primer a su último carácter,
    extendida medio avance típico por lado y acotada por los puntos medios con
    las palabras vecinas (sin solapes) y por la caja de la línea.
    """
    x0, y0, x1, y1 = caja
    grupos: list[tuple[int, int]] = []
    inicio: int | None = None
    for i, c in enumerate(caracteres + [" "]):
        if c == " ":
            if inicio is not None:
                grupos.append((inicio, i))
                inicio = None
        elif inicio is None:
            inicio = i
    if not grupos:
        return []

    medio = (x1 - x0) / (2.0 * max(len(caracteres), 1))
    if len(posiciones) >= 2:
        avances = np.diff(posiciones)
        positivos = avances[avances > 0]
        if len(positivos):
            medio = float(np.median(positivos)) / 2.0

    palabras: list[Palabra] = []
    for k, (a, b) in enumerate(grupos):
        p_ini, p_fin = float(posiciones[a]), float(posiciones[b - 1])
        izq = x0 if k == 0 else (float(posiciones[grupos[k - 1][1] - 1]) + p_ini) / 2.0
        der = x1 if k == len(grupos) - 1 else (p_fin + float(posiciones[grupos[k + 1][0]])) / 2.0
        px0 = max(izq, p_ini - medio)
        px1 = min(der, p_fin + medio)
        if px1 <= px0:  # posiciones degeneradas: garantizar ancho positivo
            px1 = min(x1, px0 + max(medio, 1.0))
        palabras.append(Palabra(
            texto="".join(caracteres[a:b]),
            caja=(px0, float(y0), px1, float(y1)),
            confianza=float(np.mean(confianzas[a:b])),
        ))
    return palabras


def orden_logico(caracteres: list[str]) -> list[int]:
    """Índices de ``caracteres`` (orden visual) en orden lógico de lectura RTL.

    La cadena se invierte, pero las rachas de latín/dígitos/espacio/puntuación (y cualquier
    dígito Unicode, p. ej. arábigo-índicos) conservan su sentido: son LTR dentro del texto RTL.
    """
    unidades: list[list[int]] = []
    racha: list[int] = []
    for i, c in enumerate(caracteres):
        if _RUN_LTR.match(c) or unicodedata.category(c) == "Nd":
            racha.append(i)
        else:
            if racha:
                unidades.append(racha)
                racha = []
            unidades.append([i])
    if racha:
        unidades.append(racha)
    return [i for u in unidades[::-1] for i in u]


def palabras_a_orden_logico(palabras: list[Palabra]) -> list[Palabra]:
    """Palabras RTL en orden lógico: la lista se invierte y cada palabra se reordena por dentro.

    Las cajas no cambian: cada palabra conserva su sitio en la imagen.
    """
    salida = []
    for p in reversed(palabras):
        letras = list(p.texto)
        salida.append(Palabra(texto="".join(letras[i] for i in orden_logico(letras)),
                              caja=p.caja, confianza=p.confianza))
    return salida


def leer_charset(ruta: Path) -> list[str]:
    """Charset una-entrada-por-línea SIN strip (el espacio es entrada legítima)."""
    entradas = ruta.read_text(encoding="utf-8").split("\n")
    if entradas and entradas[-1] == "":
        entradas.pop()
    return entradas


def construir_tabla_ctc(charset: list[str], clases: int) -> list[str]:
    """Tabla índice CTC → carácter, validada contra el nº de clases del modelo.

    Convención PaddleOCR: blank=0, charset=1..N, espacio=N+1 (use_space_char).
    Si la cabeza no trae espacio (N+1 clases) se acepta sin él.
    """
    if clases == len(charset) + 2:
        return [""] + charset + [" "]
    if clases == len(charset) + 1:
        return [""] + charset
    raise ValueError(f"Charset desalineado: {len(charset)} entradas frente a "
                     f"{clases} clases de salida del modelo rec")


def _polaridad(recortes: list[np.ndarray], modo: str) -> tuple[list[np.ndarray], dict[int, np.ndarray]]:
    """Decide la polaridad de cada recorte: fondo oscuro (letra clara) se invierte antes del reconocedor, que se
    entrenó sobre todo con tinta oscura. Devuelve los recortes a leer y, en los modos ``dudosas``/``ambas``, la versión
    contraria de los que merecen una segunda lectura (``{índice: recorte}``)."""
    base, alternos = list(recortes), {}
    for i, rc in enumerate(recortes):
        oscuro, dudoso = fondo_oscuro(rc)
        with CERROJO_POLARIDAD:
            ESTADISTICA_POLARIDAD["leidas"] += 1
            ESTADISTICA_POLARIDAD["invertidas"] += int(oscuro)
            ESTADISTICA_POLARIDAD["dudosas"] += int(dudoso)
        if oscuro:
            base[i] = invertir(rc)
        if (modo == "dudosas" and dudoso) or (modo == "ambas" and oscuro):
            alternos[i] = rc if oscuro else invertir(rc)
    return base, alternos


def _ancho_propio(recorte: np.ndarray) -> int:
    """Ancho de entrada de una línea en el motor Tesela: el exacto (alto 48), acotado a [8, 1600]."""
    h, w = recorte.shape[:2]
    return min(ANCHO_TOPE, max(ANCHO_MIN_PROPIO, math.ceil(ALTO_REC * w / max(h, 1))))


class Reconocedor:
    """Reconocedor CRNN/SVTR con carga perezosa; thread-safe (sesión compartida).

    ``ruta_charset`` puede ser ``None``: en ese caso se usa el charset embebido
    en los metadatos del ONNX (clave ``character``, presente en RapidOCR).
    """

    def __init__(self, ruta_modelo: str | Path, ruta_charset: str | Path | None = None,
                 perfil=None, rtl: bool = False, permitidos=None, sustituciones=None):
        # ``permitidos``: conjunto de caracteres que el modelo puede emitir; el resto de
        # columnas CTC se descarta y las probabilidades se renormalizan (equivale a
        # restringir el diccionario sin tocar el ONNX). ``None`` = charset completo.
        self._permitidos = frozenset(permitidos) if permitidos is not None else None
        self._columnas: np.ndarray | None = None
        self._ruta = Path(ruta_modelo)
        self._sustituciones = dict(sustituciones) if sustituciones else None
        self._rtl = bool(rtl)       # salida visual de un modelo RTL → texto en orden lógico
        self._ruta_charset = Path(ruta_charset) if ruta_charset else None
        self._perfil = perfil
        self._lote = int(getattr(perfil, "rec_batch", 0) or LOTE_DEFECTO)
        self._candado = threading.Lock()
        self._sesion = None
        self._nombre_entrada: str | None = None
        self._tabla: list[str] | None = None
        self._cerrado = False
        self._propio = str(getattr(perfil, "motor", "") or "").lower() == "propio"

    def _cargar_charset(self, sesion) -> list[str]:
        if self._ruta_charset is not None and self._ruta_charset.is_file():
            return leer_charset(self._ruta_charset)
        meta = sesion.get_modelmeta().custom_metadata_map or {}
        crudo = meta.get("character", "")
        if crudo.strip():
            entradas = crudo.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            if entradas and entradas[-1] == "":
                entradas.pop()
            return entradas
        raise FileNotFoundError(
            f"Sin charset: no existe {self._ruta_charset} y el ONNX no embebe 'character'")

    def _exigir_abierto(self) -> None:
        # Fuera Y dentro del candado: una precarga que esperaba el candado mientras
        # ``_cerrar`` soltaba la sesión no debe resucitarla después.
        if self._cerrado:
            raise RuntimeError("Reconocedor cerrado: la sesión ONNX ya se liberó "
                               "(no reutilizar tras Legere.cerrar())")

    def _abrir_propio(self):
        """Abre el ``Rec`` de la extensión ``tesela``; devuelve ``(rec, charset, clases)``."""
        try:
            from legereocr.motores import extension_nativa
            tesela = extension_nativa.importar()
        except ImportError as exc:
            raise RuntimeError(
                f"LEGERE_MOTOR=propio requiere el módulo 'tesela' (extensión de Tesela; {exc}): "
                "constrúyalo con maturin y póngalo en PYTHONPATH, o use LEGERE_MOTOR=auto|ort|openvino"
            ) from exc
        ruta = resolver_ruta_modelo(self._ruta, self._perfil)
        if ruta.stem.endswith("_int8"):
            raise RuntimeError("LEGERE_MOTOR=propio no admite el rec INT8 (solo f32)")
        if not ruta.is_file():
            raise FileNotFoundError(f"Modelo ONNX inexistente: {ruta}")
        self._sha_modelo = verificar_modelo(ruta)
        rec = tesela.Rec(str(ruta), trabajadores=trabajadores_propio(self._perfil))
        if self._ruta_charset is not None and self._ruta_charset.is_file():
            charset = leer_charset(self._ruta_charset)
        else:   # el charset va en los metadatos del ONNX: sesión mínima, solo para leerlos
            import onnxruntime as ort
            opciones = ort.SessionOptions()
            opciones.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            opciones.intra_op_num_threads = 1
            charset = self._cargar_charset(ort.InferenceSession(str(ruta), opciones,
                                                                providers=["CPUExecutionProvider"]))
        return rec, charset, rec.clases

    def _asegurar_sesion(self):
        self._exigir_abierto()
        if self._sesion is None:
            with self._candado:
                self._exigir_abierto()
                if self._sesion is None:
                    if getattr(self, "_propio", False):
                        sesion, charset, clases = self._abrir_propio()
                        nombre = None
                    else:
                        sesion = crear_sesion(self._ruta, self._perfil, rol="rec")
                        nombre = sesion.get_inputs()[0].name
                        charset = self._cargar_charset(sesion)
                        clases = sesion.get_outputs()[0].shape[-1]
                        if not isinstance(clases, int):  # dimensión simbólica: sondear
                            sonda = np.zeros((1, 3, ALTO_REC, ANCHO_BASE), dtype=np.float32)
                            clases = sesion.run(None, {nombre: sonda})[0].shape[-1]
                    tabla = construir_tabla_ctc(charset, clases)
                    if self._permitidos is not None:
                        # blank (0), los permitidos y el espacio final si la cabeza lo trae
                        cols = [0] + [i for i, c in enumerate(tabla)
                                      if i and c in self._permitidos]
                        if len(tabla) > len(charset) + 1 and cols[-1] != len(tabla) - 1:
                            cols.append(len(tabla) - 1)
                        self._columnas = np.asarray(cols, dtype=np.intp)
                        tabla = [tabla[i] for i in cols]
                    if self._sustituciones:   # letra ausente del diccionario → su parecida (1 a 1)
                        tabla = [self._sustituciones.get(c, c) for c in tabla]
                    self._tabla = tabla
                    self._nombre_entrada = nombre
                    self._sesion = sesion  # última asignación: publica estado completo
        return self._sesion

    def _cerrar(self) -> None:
        """Libera la sesión ONNX (suelta la referencia → corre el finalizador nativo).

        Idempotente y marca ``_cerrado``: cualquier ``reconocer`` posterior
        levanta ``RuntimeError`` claro en vez de un crash nativo. La tabla CTC
        se conserva (es metadato barato: quien ya la leyó para el beam no la
        pierde). El llamador garantiza que no hay inferencias en vuelo.
        """
        with self._candado:
            self._cerrado = True
            self._sesion = None

    @property
    def tabla_ctc(self) -> list[str]:
        """Tabla CTC índice→carácter del modelo (carga la sesión si hace falta).

        La MISMA lista del greedy: blank ``""`` en 0, charset en 1..N y — si
        la cabeza la trae — ``" "`` en N+1. Fuente de verdad para construir
        decodificadores externos (``decodificacion.DecodificadorBeam``) con un
        mapeo idéntico, venga el charset del archivo o del metadato del ONNX.
        """
        self._asegurar_sesion()
        return list(self._tabla)

    def reconocer(self, img_bgr: np.ndarray, cajas: list[np.ndarray],
                  recortes: list[np.ndarray] | None = None,
                  devolver_logits: bool = False) -> list[LineaRec]:
        """Reconoce los recortes de ``cajas`` (4x2) y devuelve líneas en su orden.

        ``recortes``: recortes BGR ya materializados (uno por caja, en el mismo
        orden). Permite al pipeline integrado warpear cada caja UNA sola vez
        (orientación de línea + reconocimiento comparten el recorte); si es
        ``None`` se calculan aquí con ``recortar_caja``.

        ``devolver_logits``: cada línea trae además su matriz CTC y la
        geometría del lote en ``LineaRec.ctc`` (``DatosCtc``) — la materia
        prima para re-decodificarla con beam search SIN recomputar la
        inferencia. Cuesta una copia ``(T, clases)`` float32 por línea: solo
        pedirlo cuando un decodificador externo va a usarse de verdad.
        """
        if not len(cajas):
            return []
        cajas_f = [np.asarray(c, dtype=np.float32).reshape(4, 2) for c in cajas]
        if recortes is None:
            img = asegurar_bgr(np.asarray(img_bgr))
            recortes = [recortar_caja(img, caja) for caja in cajas_f]
        elif len(recortes) != len(cajas_f):
            raise ValueError(f"recortes ({len(recortes)}) y cajas ({len(cajas_f)}) "
                             "deben tener la misma longitud")
        modo = modo_invertido()
        if modo == "off":
            return self._leer(cajas_f, recortes, devolver_logits)
        base, alternos = _polaridad(recortes, modo)
        lineas = self._leer(cajas_f, base, devolver_logits)
        if alternos:
            idx = sorted(alternos)
            otras = self._leer([cajas_f[i] for i in idx], [alternos[i] for i in idx], devolver_logits)
            for i, otra in zip(idx, otras):
                if otra.confianza > lineas[i].confianza:
                    lineas[i] = otra
        return lineas

    def _leer(self, cajas_f: list[np.ndarray], recortes: list[np.ndarray], devolver_logits: bool) -> list[LineaRec]:
        """Lee los recortes tal cual (la polaridad ya está decidida) y devuelve las líneas en su orden."""
        sesion = self._asegurar_sesion()
        if getattr(self, "_propio", False):
            return self._leer_propio(sesion, cajas_f, recortes, devolver_logits)
        ratios = [r.shape[1] / r.shape[0] for r in recortes]
        resultados: list[LineaRec | None] = [None] * len(recortes)

        def correr_lote(idx_lote: list[int], ancho_lote: int) -> None:
            tensores, anchos = zip(*(normalizar_recorte(recortes[i], ancho_lote)
                                     for i in idx_lote))
            salida = sesion.run(None, {self._nombre_entrada: np.stack(tensores)})[0]
            probs = softmax_si_hace_falta(salida)
            if self._columnas is not None:
                probs = probs[..., self._columnas]
                probs = probs / np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)
            for fila, i in enumerate(idx_lote):
                resultados[i] = self._construir_linea(probs[fila], ancho_lote,
                                                      anchos[fila], cajas_f[i],
                                                      guardar_ctc=devolver_logits,
                                                      tensor=tensores[fila])

        lotes = self._lotes(ratios)
        conc = int(getattr(self._perfil, "rec_conc", 1) or 1)
        if conc > 1 and len(lotes) > 1:
            ejecutar_con_ayuda([functools.partial(correr_lote, idx, ancho) for idx, ancho in lotes], conc)
        else:
            for idx_lote, ancho_lote in lotes:
                correr_lote(idx_lote, ancho_lote)
        return [r for r in resultados if r is not None]

    def _leer_propio(self, rec, cajas_f: list[np.ndarray], recortes: list[np.ndarray],
                     devolver_logits: bool) -> list[LineaRec]:
        """Motor Tesela: todas las líneas en una llamada, con el ancho de `_anchos_regla` (por defecto, el lienzo de ORT)."""
        regla = os.environ.get("LEGERE_PROPIO_RELLENO", "lote").strip().lower()
        if regla.startswith("dual:"):
            # lee a ancho exacto y relee SOLO las de confianza < T con otra regla de relleno (por línea); gana la más confiada
            otra, t = regla[5:].rsplit(":", 1)
            lineas = self._leer_anchos(rec, cajas_f, recortes, self._anchos_regla(recortes, "exacto"), devolver_logits)
            idx = [i for i, ln in enumerate(lineas) if ln.confianza < float(t)]
            if idx:
                sub = [recortes[i] for i in idx]
                segundas = self._leer_anchos(rec, [cajas_f[i] for i in idx], sub,
                                             self._anchos_regla(sub, otra), devolver_logits)
                for i, ln in zip(idx, segundas):
                    if ln.confianza > lineas[i].confianza:
                        lineas[i] = ln
            return lineas
        return self._leer_anchos(rec, cajas_f, recortes, self._anchos_regla(recortes, regla), devolver_logits)

    def _leer_anchos(self, rec, cajas_f, recortes, anchos_regla, devolver_logits) -> list[LineaRec]:
        tensores, anchos = [], []
        for recorte, ancho in zip(recortes, anchos_regla):
            tensor, ancho_c = normalizar_recorte(recorte, ancho)
            tensores.append(tensor)
            anchos.append((ancho, ancho_c))
        # Caché exacta (motores/cache_rec.py): una línea idéntica bit a bit ya leída en este proceso no se vuelve a correr.
        cache = cache_global()
        sha = getattr(self, "_sha_modelo", None)
        claves = ([clave_linea(sha, rc, a) for rc, a in zip(recortes, anchos_regla)]
                  if cache.activa and sha else [None] * len(recortes))
        salidas: list = [None if k is None else cache.obtener(k) for k in claves]
        pendientes: list[int] = []
        vistos: dict[bytes, int] = {}          # líneas repetidas DENTRO de esta llamada: se corre la primera
        for i, s in enumerate(salidas):
            if s is None:
                if claves[i] is not None and claves[i] in vistos:
                    continue
                if claves[i] is not None:
                    vistos[claves[i]] = i
                pendientes.append(i)
        if pendientes:
            nuevas = rec.correr([tensores[i][None] for i in pendientes])
            for i, s in zip(pendientes, nuevas):
                salidas[i] = s
                if claves[i] is not None:
                    cache.poner(claves[i], s)
        for i, s in enumerate(salidas):
            if s is None:
                salidas[i] = salidas[vistos[claves[i]]]
        lineas = []
        for i, salida in enumerate(salidas):
            probs = softmax_si_hace_falta(salida)
            if self._columnas is not None:
                probs = probs[..., self._columnas]
                probs = probs / np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)
            lineas.append(self._construir_linea(probs[0], anchos[i][0], anchos[i][1], cajas_f[i],
                                                guardar_ctc=devolver_logits, tensor=tensores[i]))
        return lineas

    def _anchos_regla(self, recortes: list[np.ndarray], regla: str = "exacto") -> list[int]:
        """Ancho de entrada por línea en el motor Tesela según ``LEGERE_PROPIO_RELLENO`` (diagnóstico).

        ``lote`` (defecto: el MISMO lienzo que ORT, reparto en lotes; salida idéntica a ORT) | ``exacto`` (sin relleno) | ``bucket`` (rejilla de 64
        propia de la línea, mín. 320) | ``mas:N`` (exacto + N px a la derecha) | ``min:N`` (max(exacto, N)).
        """
        exactos = [_ancho_propio(r) for r in recortes]
        if regla in ("", "exacto"):
            return exactos
        ratios = [r.shape[1] / max(r.shape[0], 1) for r in recortes]
        if regla == "lote":
            anchos = list(exactos)
            for idx, ancho in self._lotes(ratios):
                for i in idx:
                    anchos[i] = ancho
            return anchos
        if regla == "bucket":
            return [ancho_lote_bucket(x) for x in ratios]
        modo, _, n = regla.partition(":")
        n = int(n)
        if modo == "mas":
            return [min(ANCHO_TOPE, e + n) for e in exactos]
        if modo == "min":
            return [min(ANCHO_TOPE, max(e, n)) for e in exactos]
        raise ValueError(f"LEGERE_PROPIO_RELLENO={regla!r} desconocida")

    def _lotes(self, ratios: list[float]) -> list[tuple[list[int], int]]:
        """Reparte los recortes en lotes ``(índices, ancho del lienzo)``.

        Por defecto el lienzo de cada línea depende SOLO de su aspect ratio y
        los lotes agrupan líneas con el mismo lienzo: una línea corta no se lee
        en un lienzo ancho (el relleno derecho le hacía perder espacios y la
        lectura dependía de las otras líneas de la página; auditoría 2026-10
        §5.6). ``LEGERE_LOTE_PROPIO=0`` restaura el lienzo único por lote,
        ordenado por ratio, con el ancho del más ancho.
        """
        if (not _entorno.booleano("LEGERE_LOTE_PROPIO", True)):
            orden = sorted(range(len(ratios)), key=ratios.__getitem__)
            return [(orden[i:i + self._lote],
                     ancho_lote_bucket(max(ratios[j] for j in orden[i:i + self._lote])))
                    for i in range(0, len(orden), self._lote)]
        orden = sorted(range(len(ratios)), key=ratios.__getitem__)
        lotes: list[tuple[list[int], int]] = []
        actual: list[int] = []
        for i in orden:
            if actual and (len(actual) >= self._lote
                           or ancho_lote_bucket(ratios[i]) > FACTOR_LIENZO_MAX * ancho_lote_bucket(ratios[actual[0]])):
                lotes.append((actual, ancho_lote_bucket(ratios[actual[-1]])))
                actual = []
            actual.append(i)
        if actual:
            lotes.append((actual, ancho_lote_bucket(ratios[actual[-1]])))
        return self._partir_por_pixeles(lotes)

    def _partir_por_pixeles(self, lotes: list[tuple[list[int], int]]) -> list[tuple[list[int], int]]:
        """Parte cada lote en trozos de a lo sumo ``tope // ancho`` líneas (mín. 1); el tope sale de ``_tope_px_lote``.

        Los trozos CONSERVAN el lienzo del lote original: cada línea ve exactamente el mismo
        tensor (mismo relleno) y solo cambia cuántas se procesan juntas.
        """
        tope_px = _tope_px_lote(getattr(self._perfil, "intra_op", None))
        if not tope_px:
            return lotes
        salida: list[tuple[list[int], int]] = []
        for idx, ancho in lotes:
            n = max(1, tope_px // ancho)
            salida.extend((idx[k:k + n], ancho) for k in range(0, len(idx), n))
        return salida

    def _construir_linea(self, probs: np.ndarray, ancho_lote: int,
                         ancho_contenido: int, caja: np.ndarray,
                         guardar_ctc: bool = False,
                         tensor: np.ndarray | None = None) -> LineaRec:
        envolvente = (float(caja[:, 0].min()), float(caja[:, 1].min()),
                      float(caja[:, 0].max()), float(caja[:, 1].max()))
        # copia propia: la fila es una vista del lote completo y retenerla
        # ancla en memoria el array (B, T, C) entero
        datos = (DatosCtc(probs.copy(), ancho_lote, ancho_contenido)
                 if guardar_ctc else None)
        caracteres, confianzas, ts = decodificar_ctc(probs, self._tabla)
        if caracteres and formas_activas():
            caracteres, confianzas, _ = aplicar_formas(caracteres, confianzas, probs,
                                                       self._tabla, ts)
        umbral_esp = umbral_espacios() if tensor is not None else None
        if caracteres and umbral_esp is not None and not self._rtl:
            caracteres, confianzas, ts = insertar_espacios(caracteres, confianzas, ts, probs, tensor,
                                                           ancho_lote, ancho_contenido, umbral_esp)
        if not caracteres or not "".join(caracteres).strip():
            # solo espacios: línea vacía (medido oct-2026: 48 de 134 767 líneas del corpus real, 9 llegaban a la
            # página como líneas sin texto; el CER del banco GT no cambia)
            return LineaRec("", 0.0, envolvente, [], [], ctc=datos)
        # En líneas verticales (recorte rotado 90) la interpolación x es solo
        # aproximada: el eje del recorte corre a lo largo de la caja, no de x.
        posiciones = posiciones_en_imagen(ts, probs.shape[0], ancho_lote,
                                          ancho_contenido,
                                          envolvente[0], envolvente[2])
        palabras = construir_palabras(caracteres, confianzas, posiciones, envolvente)
        posiciones_x = [float(p) for p in posiciones]
        if self._rtl:
            # las palabras salen de la geometría VISUAL; luego todo pasa a orden lógico
            palabras = palabras_a_orden_logico(palabras)
            orden = orden_logico(caracteres)
            caracteres = [caracteres[i] for i in orden]
            posiciones_x = [posiciones_x[i] for i in orden]
        return LineaRec(
            texto="".join(caracteres),
            confianza=float(np.mean(confianzas)),
            caja=envolvente,
            posiciones_x=posiciones_x,
            palabras=palabras,
            ctc=datos,
        )

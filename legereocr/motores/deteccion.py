"""Detector de líneas de texto DBNet (PP-OCRv5 det) sobre ONNX Runtime.

Pre/post-proceso idéntico al verificado en el smoke test inicial
(``scripts/humo.py``, confianza media 0.988 sobre un escaneo real):

* entrada **BGR**; resize al lado máximo del perfil (default 960) con redondeo
  a múltiplo de 32; normalización ImageNet aplicada al array BGR/255 tal cual
  (convención de entrenamiento de PaddleOCR, sin reordenar canales); NCHW f32;
* salida: mapa de probabilidad → binarizar > 0.3, dilatación 2x2, contornos
  ``RETR_LIST``, ``minAreaRect``, score >= 0.6 (modo "slow", el default del
  producto: media del mapa dentro del POLÍGONO exacto del contorno; modo
  "fast": media dentro del minAreaRect — en texto tenue el rect arrastra fondo
  de probabilidad baja y descarta cajas reales, medido con GT en fase 0;
  ver ``perfil.det_score_modo`` y ``SCORE_MODO_DEFECTO``), unclip 1.5 sin
  pyclipper (distancia = área·ratio/perímetro, expansión del rectángulo con
  mismo centro y ángulo) y reescalado a píxeles originales con ratios x/y
  separados.

Páginas muy grandes: si ambos lados superan 1.6x el límite y ``perfil.tiling``
está activo, mosaico 2x2 con solape de 96 px y fusión de cajas en dos pasos:
primero los fragmentos PARCIALES de una línea partida por la junta vertical se
UNEN por solape en el eje de línea (solape vertical > 60 % del alto menor +
contigüidad horizontal en la zona de junta — ninguno de los dos tiles ve la
línea completa, así que su IoU es bajo y el dedupe solo no los captura:
corrección posterior a la revisión), y después el dedupe clásico por IoU > 0.3 /
contención > 70 % elimina los duplicados de líneas que un tile sí vio enteras.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
from pathlib import Path

import cv2
import numpy as np

from .. import _entorno
from .sesiones import crear_sesion, opciones_run_det, resolver_ruta_modelo, trabajadores_propio, verificar_modelo


class _SesionDetPropia:
    """Imita ``InferenceSession.run`` del det con ``tesela.Det`` (PP-OCRv6 tiny nativo, f32)."""

    def __init__(self, ruta: Path, hilos: int):
        from legereocr.motores import extension_nativa
        self._det = extension_nativa.importar().Det(str(ruta), hilos=hilos)

    def run(self, _salidas, entrada: dict, _opciones=None):
        (tensor,) = entrada.values()
        return [self._det.correr(np.ascontiguousarray(tensor, dtype=np.float32))]


def _det_propio_pedido(perfil, ruta: Path) -> bool:
    """``LEGERE_MOTOR=propio`` + ``LEGERE_PROPIO_DET=1`` y el det es el v6 tiny (el único que el motor Tesela trae)."""
    return (str(getattr(perfil, "motor", "") or "").lower() == "propio"
            and _entorno.booleano("LEGERE_PROPIO_DET", False)
            and ruta.stem == "PP-OCRv6_tiny_det")

_log = logging.getLogger("legereocr.motores.deteccion")

LIMITE_LADO_DEFECTO = 960
UMBRAL_BINARIO = 0.3
UMBRAL_CAJA = 0.6
# Política por defecto del PRODUCTO (perfiles y Detector sin perfil): score
# "slow" — el polígono exacto del contorno. Medido con GT en fase 0: el
# "fast" clásico (media del minAreaRect) descarta cajas tenues en páginas
# degradadas (cobertura fuerte 66→87 % al cambiar) sin que las limpias se
# muevan (>±0.0004 de CER). ``postprocesar`` como primitiva conserva "fast"
# explícito en su firma; la política vive aquí.
SCORE_MODO_DEFECTO = "slow"
RATIO_UNCLIP = 1.5
# Umbrales DB por modelo, clave = nombre del archivo ONNX (sin extensión). Los v5
# usan los de arriba (afinados en fase 0); PP-OCRv6 trae los suyos en su
# inference.yml oficial (thresh 0.2 / box_thresh 0.45 / unclip_ratio 1.4).
PARAMETROS_DET: dict[str, dict[str, float]] = {
    "PP-OCRv6_medium_det": {"umbral_binario": 0.2, "umbral_caja": 0.45,
                            "ratio_unclip": 1.4},
    "PP-OCRv6_small_det": {"umbral_binario": 0.2, "umbral_caja": 0.45,
                           "ratio_unclip": 1.4},
    # tiny: su inference.yml oficial trae box_thresh 0.4 (los otros dos, 0.45)
    "PP-OCRv6_tiny_det": {"umbral_binario": 0.2, "umbral_caja": 0.4,
                          "ratio_unclip": 1.4},
}
LADO_MIN_CAJA = 3.0
# Rescate de dígitos sueltos en columna (ÍTEM 1, 2, 3...): un contorno que el
# mapa de probabilidad apenas marca (score >= SCORE_RESCATE, lado >= LADO_MIN_RESCATE)
# se acepta SOLO si queda alineado en vertical con >= MIN_VECINOS cajas ya
# aceptadas de altura parecida (una columna de ítems); la caja se arma con la
# altura de esas vecinas y el reconocedor + el filtro de dudosas juzgan después.
SCORE_RESCATE = 0.25
LADO_MIN_RESCATE = 1.5
MIN_VECINOS_RESCATE = 2
MAX_ANCHO_ALTO_RESCATE = 2.0     # ancho de la vecina <= 2 x su alto (ítem corto)
MAX_CONTORNOS = 1000
FACTOR_TILING = 1.6
TOL_BORDE_FRANJA = 48   # px reducidos: una caja "toca" el borde de su franja si llega a menos de esto
IOU_X_FUSION_COSTURA = 0.5   # solape en x (IoU de intervalos) para que dos fragmentos de franjas vecinas sean UNA caja
FRACCION_SOLAPE_FUSION = 0.6   # fracción del solape real entre franjas que ambos fragmentos deben cubrir en y
CRECIMIENTO_FUSION_COSTURA = 16   # px reducidos que la unión debe crecer sobre el más alto de los dos (si no, es la misma caja vista dos veces)
COBERTURA_FUSION_COSTURA = 0.8   # el área de la unión de los dos fragmentos / la de su envolvente (rectángulo coherente)
MARGEN_COSTURA = 16   # px reducidos que cada franja acepta más allá de su zona propia (ver _detectar_bandas)
SOLAPE_TILES = 96
IOU_FUSION = 0.3
CONTENCION_FUSION = 0.7
# Unión de fragmentos de una MISMA línea partida por la junta del mosaico
# (corrección posterior a la revisión): dos detecciones parciales de la línea
# comparten >60 % del alto (misma fila física) y se tocan/solapan en X dentro
# de la zona de junta — sus extremos están recortados por los bordes de tile
# (junta ± SOLAPE_TILES/2), así que su punto de contacto cae junto a la junta.
SOLAPE_LINEA_FUSION = 0.6   # solape vertical mínimo, fracción del alto menor
HUECO_LINEA_FUSION = 0.5    # hueco horizontal máximo entre fragmentos, x alto menor

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def asegurar_bgr(img: np.ndarray) -> np.ndarray:
    """Normaliza la entrada a 3 canales BGR (acepta gris y BGRA)."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    raise ValueError(f"Imagen no soportada: shape {img.shape}")


def preprocesar(img_bgr: np.ndarray, limite_lado: int) -> tuple[np.ndarray, float, float]:
    """Resize a múltiplo de 32 (sin agrandar) + normalización det, NCHW.

    Devuelve ``(tensor [1,3,H,W], ratio_x, ratio_y)``; los ratios reescalan
    coordenadas del mapa de salida a píxeles de la imagen original.
    """
    alto, ancho = img_bgr.shape[:2]
    escala = min(1.0, limite_lado / max(alto, ancho))
    alto_r = max(32, int(round(int(alto * escala) / 32) * 32))
    ancho_r = max(32, int(round(int(ancho * escala) / 32) * 32))
    redim = cv2.resize(img_bgr, (ancho_r, alto_r))

    # mismas operaciones float32 que ((x / 255 - media) / desv), pero in situ y escritas ya en NCHW: sin temporales ni copia
    tensor = np.empty((1, 3, alto_r, ancho_r), dtype=np.float32)
    for c in range(3):
        canal = tensor[0, c]
        canal[...] = redim[:, :, c]
        canal /= 255.0
        canal -= _MEAN[c]
        canal /= _STD[c]
    return tensor, ancho / ancho_r, alto / alto_r


def _ordenar_puntos(puntos: np.ndarray) -> np.ndarray:
    """Ordena 4 vértices como [sup-izq, sup-der, inf-der, inf-izq].

    Mismo orden que con ``np.argsort`` (estable en 4 elementos), pero sobre listas de Python: con
    arreglos tan chicos el costo es el de las llamadas a numpy, no el de ordenar.
    """
    p = puntos.tolist()
    p.sort(key=lambda v: v[0])
    izq = sorted(p[:2], key=lambda v: v[1])
    der = sorted(p[2:], key=lambda v: v[1])
    return np.array([izq[0], der[0], der[1], izq[1]], dtype=np.float32)


def _expandir_caja(caja: np.ndarray, ratio: float) -> np.ndarray | None:
    """Unclip sin pyclipper: crece el minAreaRect la distancia área·ratio/perímetro.

    Para un rectángulo es el mismo offset que aplica pyclipper en RapidOCR
    (la distancia se suma a cada lado manteniendo centro y ángulo).
    """
    (cx, cy), (w, h), ang = cv2.minAreaRect(caja.astype(np.float32))
    perimetro = 2.0 * (w + h)
    if perimetro <= 0:
        return None
    distancia = (w * h) * ratio / perimetro
    expandida = cv2.boxPoints(((cx, cy), (w + 2 * distancia, h + 2 * distancia), ang))
    return _ordenar_puntos(expandida)


def _puntuar_poligono(mapa: np.ndarray, puntos: np.ndarray) -> float:
    """Media del mapa de probabilidad dentro del polígono ``puntos`` (N×2).

    Adaptado de ``box_score_fast`` / ``box_score_slow`` de PaddleX (Apache-2.0, ver NOTICE).
    """
    h, w = mapa.shape[:2]
    (xmin, ymin), (xmax, ymax) = puntos.min(axis=0).tolist(), puntos.max(axis=0).tolist()
    x0 = min(max(math.floor(xmin), 0), w - 1)
    x1 = min(max(math.ceil(xmax), 0), w - 1)
    y0 = min(max(math.floor(ymin), 0), h - 1)
    y1 = min(max(math.ceil(ymax), 0), h - 1)
    mascara = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    desplazada = (puntos - [x0, y0]).astype(np.int32)
    cv2.fillPoly(mascara, [desplazada.reshape(-1, 1, 2)], 1)
    return float(cv2.mean(mapa[y0:y1 + 1, x0:x1 + 1], mascara)[0])


def _puntuar_caja(mapa: np.ndarray, caja: np.ndarray) -> float:
    """Media del mapa dentro del minAreaRect de la caja (score_mode "fast")."""
    return _puntuar_poligono(mapa, caja)


def postprocesar(mapa_prob: np.ndarray, ratio_x: float, ratio_y: float,
                 ancho_orig: int, alto_orig: int,
                 umbral_caja: float = UMBRAL_CAJA,
                 score_modo: str = "fast",
                 umbral_binario: float = UMBRAL_BINARIO,
                 ratio_unclip: float = RATIO_UNCLIP) -> list[np.ndarray]:
    """Mapa de probabilidad → cajas 4x2 float32 en píxeles de la imagen original.

    ``score_modo``: "fast" puntúa la media del mapa dentro del minAreaRect del
    contorno; "slow" la puntúa dentro del POLÍGONO exacto del contorno (como el
    box_score_slow de PaddleOCR) — en trazos tenues o irregulares el rect mete
    fondo de probabilidad baja al promedio y el modo fast descarta la caja.
    """
    binario = (mapa_prob > umbral_binario).astype(np.uint8)
    binario = cv2.dilate(binario, np.ones((2, 2), np.uint8))
    contornos, _ = cv2.findContours(binario, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # El filtro barato de motas va ANTES del tope: si el tope truncara primero,
    # el ruido sal-y-pimienta (en el orden abajo-arriba de findContours) podría
    # expulsar líneas de texto reales según su posición en la página.
    todos = [(cv2.minAreaRect(c), c) for c in contornos]
    candidatos = [(rect, contorno) for rect, contorno in todos
                  if min(rect[1]) >= LADO_MIN_CAJA]
    pequenos = [(rect, contorno) for rect, contorno in todos
                if LADO_MIN_RESCATE <= min(rect[1]) < LADO_MIN_CAJA]
    if len(candidatos) > MAX_CONTORNOS:
        _log.warning("detección: %d candidatos tras filtrar motas; se conservan "
                     "los %d de mayor área (página extremadamente ruidosa)",
                     len(candidatos), MAX_CONTORNOS)
        candidatos.sort(key=lambda rc: rc[0][1][0] * rc[0][1][1], reverse=True)
        del candidatos[MAX_CONTORNOS:]

    cajas: list[np.ndarray] = []
    puntaje_poligono: dict[int, float] = {}      # el rescate re-puntúa el mismo polígono: mismo valor
    for rect, contorno in candidatos:
        caja = _ordenar_puntos(cv2.boxPoints(rect))
        if score_modo == "slow":
            score = _puntuar_poligono(mapa_prob, contorno.reshape(-1, 2))
            puntaje_poligono[id(contorno)] = score
        else:
            score = _puntuar_caja(mapa_prob, caja)
        if score < umbral_caja:
            continue
        expandida = _expandir_caja(caja, ratio_unclip)
        if expandida is None:
            continue
        expandida[:, 0] = np.clip(expandida[:, 0] * ratio_x, 0, ancho_orig - 1)
        expandida[:, 1] = np.clip(expandida[:, 1] * ratio_y, 0, alto_orig - 1)
        # tras reescalar, descarta cajas degeneradas (más finas que ~5 px reales)
        if min(cv2.minAreaRect(expandida)[1]) < LADO_MIN_CAJA + 2:
            continue
        cajas.append(expandida.astype(np.float32))
    if len(cajas) >= MIN_VECINOS_RESCATE:
        def _puntaje(contorno: np.ndarray) -> float:
            p = puntaje_poligono.get(id(contorno))
            return p if p is not None else _puntuar_poligono(mapa_prob, contorno.reshape(-1, 2))

        rescatables = [(rect, contorno) for rect, contorno in candidatos + pequenos
                       if _puntaje(contorno) >= SCORE_RESCATE]
        cajas += _rescatar_en_columna(cajas, rescatables, mapa_prob, ratio_x,
                                      ratio_y, ancho_orig, alto_orig)
    return cajas


def _rescatar_en_columna(cajas: list[np.ndarray], rescatables: list,
                         mapa_prob: np.ndarray, ratio_x: float, ratio_y: float,
                         ancho_orig: int, alto_orig: int) -> list[np.ndarray]:
    """Cajas para los contornos débiles alineados en columna con cajas aceptadas.

    Un contorno ya cubierto por una caja aceptada (su centro cae dentro) no se
    toca. Para el resto se exige una columna: >= ``MIN_VECINOS_RESCATE`` cajas
    cuyo centro X difiera menos de 0.6 de su ancho y de altura parecida (±35 %
    de la mediana); la caja nueva toma centro del contorno y ancho/alto de la
    mediana de esas vecinas.
    """
    envolventes = [_envolvente(c) for c in cajas]
    nuevas: list[np.ndarray] = []
    for rect, _contorno in rescatables:
        (cx, cy), _dims, _ang = rect
        cx, cy = cx * ratio_x, cy * ratio_y
        if any(e[0] <= cx <= e[2] and e[1] <= cy <= e[3] for e in envolventes):
            continue
        vecinas = [e for e in envolventes
                   if abs(cx - (e[0] + e[2]) / 2) <= 0.6 * (e[2] - e[0])
                   and abs(cy - (e[1] + e[3]) / 2) <= 8 * (e[3] - e[1])]
        if len(vecinas) < MIN_VECINOS_RESCATE:
            continue
        # Solo ÍTEMS cortos y parejos (1, 2, 3...): las líneas de texto son anchas y
        # de ancho dispar; una mota entre dos renglones no es un dígito.
        cortas = [e for e in vecinas
                  if e[2] - e[0] <= MAX_ANCHO_ALTO_RESCATE * (e[3] - e[1])]
        if len(cortas) < MIN_VECINOS_RESCATE:
            continue
        altos = sorted(e[3] - e[1] for e in cortas)
        anchos = sorted(e[2] - e[0] for e in cortas)
        alto_m, ancho_m = altos[len(altos) // 2], anchos[len(anchos) // 2]
        if (sum(1 for e in cortas if 0.65 * alto_m <= e[3] - e[1] <= 1.35 * alto_m)
                < MIN_VECINOS_RESCATE
                or sum(1 for e in cortas if 0.65 * ancho_m <= e[2] - e[0] <= 1.35 * ancho_m)
                < MIN_VECINOS_RESCATE):
            continue
        x0, x1 = max(0.0, cx - ancho_m / 2), min(ancho_orig - 1.0, cx + ancho_m / 2)
        y0, y1 = max(0.0, cy - alto_m / 2), min(alto_orig - 1.0, cy + alto_m / 2)
        if x1 - x0 < LADO_MIN_CAJA + 2 or y1 - y0 < LADO_MIN_CAJA + 2:
            continue
        nuevas.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32))
        envolventes.append((x0, y0, x1, y1))
    return nuevas


def ordenar_topdown(cajas: list[np.ndarray]) -> list[np.ndarray]:
    """Orden de lectura aproximado (sorted_boxes de PaddleOCR): arriba-abajo, izq-der."""
    ordenadas = sorted(cajas, key=lambda c: (c[0][1], c[0][0]))
    for i in range(len(ordenadas) - 1):
        for j in range(i, -1, -1):
            if (abs(ordenadas[j + 1][0][1] - ordenadas[j][0][1]) < 10
                    and ordenadas[j + 1][0][0] < ordenadas[j][0][0]):
                ordenadas[j], ordenadas[j + 1] = ordenadas[j + 1], ordenadas[j]
            else:
                break
    return ordenadas


def _interseccion(a: tuple[float, float, float, float],
                  b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def _area(e: tuple[float, float, float, float]) -> float:
    return (e[2] - e[0]) * (e[3] - e[1])


def _iou_aabb(a: tuple[float, float, float, float],
              b: tuple[float, float, float, float]) -> float:
    """IoU de envolventes alineadas a ejes (suficiente para deduplicar tiles)."""
    inter = _interseccion(a, b)
    if inter <= 0:
        return 0.0
    return inter / max(_area(a) + _area(b) - inter, 1e-9)


FILAS_BLOQUE_COSTURA = 256     # filas de la matriz de IoU por bloque (memoria acotada con miles de cajas)


def _dedupe_costura(todas: list[tuple[np.ndarray, int, float]]) -> list[bool]:
    """Quién sobrevive al dedupe de costura de ``_detectar_bandas``: ``todas`` son (caja, franja, contexto).

    Igual al recorrido par a par (por cada i vivo, cada j > i vivo de OTRA franja con IoU de envolventes > 0.5
    elimina al de menos contexto, j si empatan), pero los pares candidatos salen de una matriz de IoU por bloques:
    el recorrido en Python era O(n²) llamadas (0.9 s con 400 cajas, 10 s con 1500)."""
    n = len(todas)
    sobrevive = [True] * n
    if n < 2:
        return sobrevive
    env = np.array([[c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()] for c, _, _ in todas],
                   dtype=np.float64)
    franja = np.array([k for _, k, _ in todas])
    area = (env[:, 2] - env[:, 0]) * (env[:, 3] - env[:, 1])
    pares: dict[int, np.ndarray] = {}
    for b0 in range(0, n, FILAS_BLOQUE_COSTURA):
        b1 = min(n, b0 + FILAS_BLOQUE_COSTURA)
        e = env[b0:b1, None, :]
        inter = (np.maximum(0.0, np.minimum(e[..., 2], env[None, :, 2]) - np.maximum(e[..., 0], env[None, :, 0]))
                 * np.maximum(0.0, np.minimum(e[..., 3], env[None, :, 3]) - np.maximum(e[..., 1], env[None, :, 1])))
        iou = inter / np.maximum(area[b0:b1, None] + area[None, :] - inter, 1e-9)
        cand = (inter > 0) & (iou > 0.5) & (franja[b0:b1, None] != franja[None, :])
        cand &= np.arange(n)[None, :] > np.arange(b0, b1)[:, None]
        for fila in np.flatnonzero(cand.any(axis=1)):
            pares[b0 + int(fila)] = np.flatnonzero(cand[fila])
    for i in sorted(pares):
        if not sobrevive[i]:
            continue
        di = todas[i][2]
        for j in pares[i]:
            if sobrevive[j]:
                sobrevive[j if di >= todas[j][2] else i] = False
                if not sobrevive[i]:
                    break
    return sobrevive


def _unir_fragmentos_de_costura(items: list[dict], solapes: dict[int, float]) -> list[dict]:
    """Une, antes del dedupe de costura, las cajas partidas por el borde de dos franjas vecinas.

    Una caja más alta que el solape no cabe entera en ninguna franja: la de arriba llega hasta su borde inferior y la de
    abajo empieza en su borde superior, las dos sobre la MISMA zona de solape. Son una sola caja si ambas tocan el
    borde de su franja (``TOL_BORDE_FRANJA``), cubren casi todo el solape real (``FRACCION_SOLAPE_FUSION``) y
    coinciden en x (IoU de intervalos >= ``IOU_X_FUSION_COSTURA``) y juntas crecen (``CRECIMIENTO_FUSION_COSTURA``) sobre la
    más alta: si no, es la misma caja entera vista por las dos. Una línea normal nunca cumple: la franja que la
    corta la ve entera a un solape de distancia del borde de la otra. Cada ``item`` es un dict con ``caja`` (4x2, en
    coordenadas globales), ``k`` (franja), ``arriba``/``abajo`` (toca el borde) y ``ctx``; ``solapes[k]`` es el solape
    real entre las franjas k y k+1. La unión es la envolvente alineada a ejes y puede encadenarse (franja de en medio).
    Solo se comparan las cajas que tocan un borde: el costo no crece con el total de cajas de la página."""
    if not solapes:
        return items
    for k in sorted(solapes):
        arriba = [i for i, it in enumerate(items) if it["k"] == k and it["abajo"]]
        abajo = [i for i, it in enumerate(items) if it["k"] == k + 1 and it["arriba"]]
        if not arriba or not abajo:
            continue
        env_a = np.array([_envolvente(items[i]["caja"]) for i in arriba])
        env_b = np.array([_envolvente(items[i]["caja"]) for i in abajo])
        ix = (np.minimum(env_a[:, None, 2], env_b[None, :, 2]) - np.maximum(env_a[:, None, 0], env_b[None, :, 0]))
        ux = (np.maximum(env_a[:, None, 2], env_b[None, :, 2]) - np.minimum(env_a[:, None, 0], env_b[None, :, 0]))
        iou_x = np.where(ux > 0, np.maximum(ix, 0.0) / np.maximum(ux, 1e-9), 0.0)
        iy = np.minimum(env_a[:, None, 3], env_b[None, :, 3]) - np.maximum(env_a[:, None, 1], env_b[None, :, 1])
        ancho_a, alto_a = env_a[:, 2] - env_a[:, 0], env_a[:, 3] - env_a[:, 1]
        ancho_b, alto_b = env_b[:, 2] - env_b[:, 0], env_b[:, 3] - env_b[:, 1]
        inter = np.maximum(ix, 0.0) * np.maximum(iy, 0.0)
        union = (ancho_a * alto_a)[:, None] + (ancho_b * alto_b)[None, :] - inter
        alto_env = np.maximum(env_a[:, None, 3], env_b[None, :, 3]) - np.minimum(env_a[:, None, 1], env_b[None, :, 1])
        cobertura = union / np.maximum(ux * alto_env, 1e-9)
        ok = ((iou_x >= IOU_X_FUSION_COSTURA) & (iy >= FRACCION_SOLAPE_FUSION * solapes[k])
              & (cobertura >= COBERTURA_FUSION_COSTURA)
              & (alto_env - np.maximum(alto_a[:, None], alto_b[None, :]) >= CRECIMIENTO_FUSION_COSTURA))
        consumidos: set[int] = set()
        nuevos: list[dict] = []
        for fa, fb in _emparejar_por_rango(ok, iou_x):
            ia, ib = arriba[fa], abajo[fb]
            consumidos.update((ia, ib))
            ea, eb = env_a[fa], env_b[fb]
            x0, y0 = min(ea[0], eb[0]), min(ea[1], eb[1])
            x1, y1 = max(ea[2], eb[2]), max(ea[3], eb[3])
            nuevos.append({"caja": np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32),
                           "k": k + 1, "arriba": items[ia]["arriba"], "abajo": items[ib]["abajo"],
                           "ctx": max(items[ia]["ctx"], items[ib]["ctx"]), "unida": True})
        if consumidos:
            items = [it for i, it in enumerate(items) if i not in consumidos] + nuevos
    return items


def _emparejar_por_rango(ok: np.ndarray, peso: np.ndarray) -> list[tuple[int, int]]:
    """Emparejamiento voraz por ``peso`` descendente (empates: orden de fila y columna) entre los pares ``ok``.

    Mismo resultado que recorrer los pares ordenados y saltar los ya usados, pero por rondas en numpy: un par que es el
    mejor de su fila Y de su columna entre lo libre es justo el que el recorrido voraz tomaría (nada anterior lo toca).
    El recorrido par a par es cuadrático en Python (3000 fragmentos en la costura: 5.7 s); las rondas, no."""
    pares = np.argwhere(ok)
    if not len(pares):
        return []
    orden = np.argsort(-peso[ok], kind="stable")
    sin_par = len(pares)
    rango = np.full(ok.shape, sin_par, dtype=np.int64)
    rango[pares[orden, 0], pares[orden, 1]] = np.arange(sin_par)
    filas, cols = np.arange(ok.shape[0]), np.arange(ok.shape[1])
    elegidos: list[tuple[int, int, int]] = []
    while len(filas) and len(cols):
        mejor_col = rango.argmin(1)
        mejor_fila = rango.argmin(0)
        r = np.arange(len(filas))
        mutuos = np.nonzero((rango[r, mejor_col] < sin_par) & (mejor_fila[mejor_col] == r))[0]
        if not len(mutuos):
            break
        elegidos.extend(zip(rango[mutuos, mejor_col[mutuos]].tolist(), filas[mutuos].tolist(),
                            cols[mejor_col[mutuos]].tolist()))
        libre_f = np.ones(len(filas), dtype=bool)
        libre_f[mutuos] = False
        libre_c = np.ones(len(cols), dtype=bool)
        libre_c[mejor_col[mutuos]] = False
        filas, cols = filas[libre_f], cols[libre_c]
        rango = rango[libre_f][:, libre_c]
    elegidos.sort()
    return [(fa, fb) for _, fa, fb in elegidos]


def _envolvente(caja: np.ndarray) -> tuple[float, float, float, float]:
    return (float(caja[:, 0].min()), float(caja[:, 1].min()),
            float(caja[:, 0].max()), float(caja[:, 1].max()))


def _fusionar_fragmentos_de_junta(cajas: list[np.ndarray],
                                  juntas_x: tuple[float, ...]) -> list[np.ndarray]:
    """Une fragmentos de una misma línea física partida por una junta vertical.

    Una línea más ancha que la franja compartida del mosaico (2x
    ``SOLAPE_TILES``) no cabe completa en NINGÚN tile: cada tile emite una
    detección PARCIAL y entre los dos fragmentos el IoU y la contención quedan
    bajo los umbrales del dedupe — ambos sobrevivían y el tramo de la junta se
    leía dos veces (revisión). Aquí se unen ANTES del dedupe: dos cajas
    son fragmentos de la misma línea si comparten > ``SOLAPE_LINEA_FUSION``
    del alto menor (misma fila), su hueco horizontal no pasa de
    ``HUECO_LINEA_FUSION`` x ese alto (contiguas o solapadas) y el punto de
    contacto cae a <= ``SOLAPE_TILES`` de una junta (los extremos recortados
    por los bordes de tile viven en junta ± SOLAPE_TILES/2 más el unclip). La
    unión es la envolvente alineada a ejes — las líneas llegan deskewadas, la
    pérdida de ángulo es marginal. Se itera hasta punto fijo (una línea puede
    caer en cadena de fragmentos); solo participan las cajas que tocan la
    zona de junta, así una página ruidosa no paga el barrido cuadrático.
    """
    zona = 2.0 * SOLAPE_TILES
    cerca: list[np.ndarray] = []
    lejos: list[np.ndarray] = []
    for caja in cajas:
        e = _envolvente(caja)
        if any(e[0] <= jx + zona and e[2] >= jx - zona for jx in juntas_x):
            cerca.append(caja)
        else:
            lejos.append(caja)
    fusionado = bool(cerca)
    while fusionado:
        fusionado = False
        for i in range(len(cerca)):
            ea = _envolvente(cerca[i])
            for j in range(i + 1, len(cerca)):
                eb = _envolvente(cerca[j])
                alto_menor = min(ea[3] - ea[1], eb[3] - eb[1])
                if alto_menor <= 0:
                    continue
                solape_y = min(ea[3], eb[3]) - max(ea[1], eb[1])
                if solape_y <= SOLAPE_LINEA_FUSION * alto_menor:
                    continue
                hueco_x = max(ea[0], eb[0]) - min(ea[2], eb[2])
                if hueco_x > HUECO_LINEA_FUSION * alto_menor:
                    continue
                contacto = (max(ea[0], eb[0]) + min(ea[2], eb[2])) / 2.0
                if not any(abs(contacto - jx) <= SOLAPE_TILES for jx in juntas_x):
                    continue
                x0, y0 = min(ea[0], eb[0]), min(ea[1], eb[1])
                x1, y1 = max(ea[2], eb[2]), max(ea[3], eb[3])
                cerca[i] = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                                    dtype=np.float32)
                del cerca[j]
                fusionado = True
                break
            if fusionado:
                break
    return lejos + cerca


def fusionar_cajas(cajas: list[np.ndarray],
                   umbral_iou: float = IOU_FUSION,
                   juntas_x: tuple[float, ...] = ()) -> list[np.ndarray]:
    """Fusión de cajas de tiles solapados: une fragmentos de junta y deduplica.

    Con ``juntas_x`` (posiciones x de las juntas verticales del mosaico),
    primero une los fragmentos PARCIALES de una misma línea partida por la
    junta (``_fusionar_fragmentos_de_junta``: solape vertical en el eje de
    línea + contigüidad horizontal en la zona de junta — el dedupe por IoU no
    los ve porque ningún fragmento contiene al otro). Después deduplica:
    gana la de mayor área (greedy); duplicado = IoU > umbral o intersección
    > 70 % de la caja menor — este segundo criterio captura la detección
    parcial de una línea que el tile vecino SÍ vio completa.
    """
    if len(cajas) <= 1:
        return list(cajas)
    if juntas_x:
        cajas = _fusionar_fragmentos_de_junta(cajas, juntas_x)
        if len(cajas) <= 1:
            return cajas
    envolventes = [_envolvente(c) for c in cajas]
    areas = [_area(e) for e in envolventes]
    orden = sorted(range(len(cajas)), key=lambda i: areas[i], reverse=True)
    elegidas: list[int] = []
    for i in orden:
        duplicada = False
        for j in elegidas:
            inter = _interseccion(envolventes[i], envolventes[j])
            if inter <= 0:
                continue
            iou = inter / max(areas[i] + areas[j] - inter, 1e-9)
            contencion = inter / max(min(areas[i], areas[j]), 1e-9)
            if iou > umbral_iou or contencion > CONTENCION_FUSION:
                duplicada = True
                break
        if not duplicada:
            elegidas.append(i)
    return [cajas[i] for i in elegidas]


MEMO_LADO_MAX = 1024       # solo se recuerdan las detecciones baratas (jueces y compuertas); la del cuerpo no se repite
MEMO_ENTRADAS = 6          # detecciones recordadas por detector


def _memo_activo() -> bool:
    """``LEGERE_DET_MEMO=0`` apaga la memoria exacta del det (ablación de benchmark)."""
    return os.environ.get("LEGERE_DET_MEMO", "1").strip() != "0"


class Detector:
    """Detector DBNet con carga perezosa; thread-safe (sesión ORT compartida).

    ``perfil`` aporta ``det_limite_lado`` (default 960), ``tiling`` (default
    False), ``det_score_modo`` ("slow"/"fast", default ``SCORE_MODO_DEFECTO``),
    ``det_umbral_caja`` (0 = ``UMBRAL_CAJA``) y las opciones de sesión
    (``intra_op``, ``arena``).
    """

    def __init__(self, ruta_modelo: str | Path, perfil=None, banda_alto: int = 0, banda_solape: int = 192):
        self._ruta = Path(ruta_modelo)
        self._perfil = perfil
        # Bandas (opt-in): la región, ya reducida al lado del perfil, se detecta en franjas de ancho completo y
        # ``banda_alto`` px de alto (múltiplo de 32) que se solapan ``banda_solape`` px: las activaciones del
        # detector grande pesan ~0.5 KB/px, así que la RAM pico sigue a la franja y no a la región.
        self._banda_alto = max(0, int(banda_alto)) // 32 * 32
        self._banda_solape = max(0, int(banda_solape)) // 32 * 32
        self._limite = int(getattr(perfil, "det_limite_lado", 0)
                           or LIMITE_LADO_DEFECTO)
        self._tiling = bool(getattr(perfil, "tiling", False))
        self._score_modo = str(getattr(perfil, "det_score_modo", "")
                               or SCORE_MODO_DEFECTO)
        propios = PARAMETROS_DET.get(self._ruta.stem, {})
        self._umbral_binario = propios.get("umbral_binario", UMBRAL_BINARIO)
        self._ratio_unclip = propios.get("ratio_unclip", RATIO_UNCLIP)
        self._umbral_caja = float(getattr(perfil, "det_umbral_caja", 0)
                                  or propios.get("umbral_caja", UMBRAL_CAJA))
        self._candado = threading.Lock()
        self._memo_exacto: tuple = ()      # (clave, cajas) de las últimas llamadas baratas; ver ``detectar``
        self._sesion = None
        self._nombre_entrada: str | None = None
        self._opciones_run = None   # solo con LEGERE_ARENA_DET=shrink
        self._cerrado = False

    def _exigir_abierto(self) -> None:
        # Fuera Y dentro del candado: una precarga que esperaba el candado mientras
        # ``_cerrar`` soltaba la sesión no debe resucitarla después.
        if self._cerrado:
            raise RuntimeError("Detector cerrado: la sesión ONNX ya se liberó "
                               "(no reutilizar tras Legere.cerrar())")

    def _asegurar_sesion(self):
        self._exigir_abierto()
        if self._sesion is None:
            with self._candado:
                self._exigir_abierto()
                if self._sesion is None:
                    if _det_propio_pedido(self._perfil, resolver_ruta_modelo(self._ruta, self._perfil)):
                        ruta = resolver_ruta_modelo(self._ruta, self._perfil)
                        verificar_modelo(ruta)
                        sesion = _SesionDetPropia(ruta, trabajadores_propio(self._perfil))
                        self._opciones_run = None
                        self._nombre_entrada = "x"
                    else:
                        sesion = crear_sesion(self._ruta, self._perfil, rol="det")
                        self._opciones_run = opciones_run_det(sesion)
                        self._nombre_entrada = sesion.get_inputs()[0].name
                    self._sesion = sesion  # última asignación: publica estado completo
        return self._sesion

    def _cerrar(self) -> None:
        """Libera la sesión ONNX (suelta la referencia → corre el finalizador nativo).

        Idempotente y marca ``_cerrado``: cualquier ``detectar`` posterior
        levanta ``RuntimeError`` (error Python claro) en vez de un crash nativo
        por usar una sesión liberada. No es thread-safe respecto a inferencias
        en vuelo: el llamador (``Legere.cerrar``) garantiza que el pool ya paró.
        """
        with self._candado:
            self._cerrado = True
            self._sesion = None

    def detectar(self, img_bgr: np.ndarray,
                 limite_lado: int | None = None) -> list[np.ndarray]:
        """Cajas 4x2 float32 en píxeles de ``img_bgr``, ordenadas arriba-abajo.

        ``img_bgr``: uint8 BGR en rango 0-255 (también acepta gris o BGRA).
        ``limite_lado``: pisa SOLO para esta llamada el ``det_limite_lado`` del
        perfil — el pipeline integrado lo adapta por página para no detectar
        nunca por debajo de un DPI efectivo mínimo (api ``_limite_deteccion``).
        """
        img = asegurar_bgr(np.asarray(img_bgr))
        alto, ancho = img.shape[:2]
        if alto < 2 or ancho < 2:
            return []
        limite = int(limite_lado) if limite_lado else self._limite
        clave = None
        if limite <= MEMO_LADO_MAX and _memo_activo():
            # misma imagen byte a byte, mismo límite: el det es determinista, así que se devuelven las cajas ya calculadas
            clave = (img.shape, img.dtype.str, limite, hashlib.sha256(np.ascontiguousarray(img)).digest())
            for k, cajas in self._memo_exacto:
                if k == clave:
                    return [c.copy() for c in cajas]
        umbral_px = limite * FACTOR_TILING
        if self._tiling and alto > umbral_px and ancho > umbral_px:
            cajas = self._detectar_tiles(img, limite)
        else:
            cajas = self._detectar_region(img, limite)
        cajas = ordenar_topdown(cajas)
        if clave is not None:       # lista nueva y asignación atómica: varios hilos pueden usar el mismo detector
            self._memo_exacto = (self._memo_exacto + ((clave, [np.array(c, copy=True) for c in cajas]),))[-MEMO_ENTRADAS:]
        return cajas

    def _detectar_region(self, img: np.ndarray, limite: int) -> list[np.ndarray]:
        if self._banda_alto >= 64 and self._banda_alto > self._banda_solape:
            alto_r = max(32, int(round(int(img.shape[0] * min(1.0, limite / max(img.shape[:2]))) / 32) * 32))
            if alto_r > self._banda_alto + self._banda_solape // 2:
                return self._detectar_bandas(img, limite)
        sesion = self._asegurar_sesion()
        tensor, ratio_x, ratio_y = preprocesar(img, limite)
        entrada = {self._nombre_entrada: tensor}
        if self._opciones_run is not None:
            mapa = sesion.run(None, entrada, self._opciones_run)[0][0, 0]
        else:
            mapa = sesion.run(None, entrada)[0][0, 0]
        alto, ancho = img.shape[:2]
        return postprocesar(mapa, ratio_x, ratio_y, ancho, alto,
                            umbral_caja=self._umbral_caja,
                            score_modo=self._score_modo,
                            umbral_binario=self._umbral_binario,
                            ratio_unclip=self._ratio_unclip)

    def _detectar_bandas(self, img: np.ndarray, limite: int) -> list[np.ndarray]:
        """Detección por franjas horizontales de ancho completo, a la MISMA resolución que la pasada entera.

        La imagen se reduce UNA vez al lado ``limite`` (igual que ``preprocesar``) y se corta en franjas de
        ``banda_alto`` px que se solapan ``banda_solape``. Cada franja corre sola (activaciones de franja, no de
        región). Una línea de texto es horizontal: con solape mayor que el doble de su alto, alguna franja la ve
        entera, y cada franja se queda con las cajas cuyo CENTRO cae en su zona propia (hasta la mitad del solape
        con la vecina), sin cortes de línea en las costuras. Solo se deduplica en la costura (cajas de franjas
        distintas con IoU > 0.5): la pasada entera conserva cajas solapadas de líneas distintas (señal de la escalada).
        """
        alto, ancho = img.shape[:2]
        escala = min(1.0, limite / max(alto, ancho))
        alto_r = max(32, int(round(int(alto * escala) / 32) * 32))
        ancho_r = max(32, int(round(int(ancho * escala) / 32) * 32))
        redim = cv2.resize(img, (ancho_r, alto_r))
        bh = min(self._banda_alto, alto_r)
        paso = bh - self._banda_solape
        inicios = list(range(0, max(alto_r - bh, 0) + 1, paso))
        if inicios[-1] + bh < alto_r:
            inicios.append(alto_r - bh)
        sesion = self._asegurar_sesion()
        items: list[dict] = []
        for k, y0 in enumerate(inicios):
            franja = redim[y0:y0 + bh]
            tensor, _, _ = preprocesar(franja, max(franja.shape[:2]))
            entrada = {self._nombre_entrada: tensor}
            if self._opciones_run is not None:
                mapa = sesion.run(None, entrada, self._opciones_run)[0][0, 0]
            else:
                mapa = sesion.run(None, entrada)[0][0, 0]
            del tensor
            cajas = postprocesar(mapa, 1.0, 1.0, franja.shape[1], franja.shape[0],
                                 umbral_caja=self._umbral_caja, score_modo=self._score_modo,
                                 umbral_binario=self._umbral_binario, ratio_unclip=self._ratio_unclip)
            for caja in cajas:
                cy = float(caja[:, 1].mean())
                items.append({"caja": caja + np.array([0, y0], dtype=np.float32), "k": k,
                              # distancia del centro al borde de SU franja: la franja que ve la caja más adentro tiene más contexto
                              "ctx": min(cy, bh - cy), "unida": False,
                              "arriba": k > 0 and float(caja[:, 1].min()) <= TOL_BORDE_FRANJA,
                              "abajo": k < len(inicios) - 1 and float(caja[:, 1].max()) >= bh - TOL_BORDE_FRANJA})
        # Cajas más altas que el solape: cada franja ve un pedazo; se unen antes de repartir por zonas.
        solapes = {k: float(inicios[k] + bh - inicios[k + 1]) for k in range(len(inicios) - 1)}
        items = _unir_fragmentos_de_costura(items, solapes)
        todas: list[tuple[np.ndarray, int, float]] = []
        for it in items:
            k = it["k"]
            propia0 = 0.0 if k == 0 else (inicios[k] + inicios[k - 1] + bh) / 2.0
            propia1 = float(alto_r) if k == len(inicios) - 1 else (inicios[k + 1] + inicios[k] + bh) / 2.0
            cy = float(it["caja"][:, 1].mean())
            if it["unida"] or propia0 - MARGEN_COSTURA <= cy < propia1 + MARGEN_COSTURA:
                todas.append((it["caja"], k, it["ctx"]))
        # Costura: dos franjas calculan el centro de la misma línea con ~1 px de diferencia; con zonas de corte
        # exactas esa línea se perdía (ninguna se la quedaba) o salía duplicada. Cada franja acepta un margen de
        # ``MARGEN_COSTURA`` px más allá de su zona y, de las parejas de franjas distintas con IoU > 0.5, queda la
        # de más contexto; una caja sin pareja (la otra franja no la vio) se conserva.
        sobrevive = _dedupe_costura(todas)
        factor = np.array([ancho / ancho_r, alto / alto_r], dtype=np.float32)
        return [(c * factor).astype(np.float32) for (c, _, _), ok in zip(todas, sobrevive) if ok]

    def _detectar_tiles(self, img: np.ndarray, limite: int) -> list[np.ndarray]:
        """Mosaico 2x2 con solape: cada tile conserva más resolución que la
        página entera reescalada al límite; los fragmentos de línea partidos
        por la junta vertical se unen y los duplicados del solape se fusionan
        por IoU/contención."""
        alto, ancho = img.shape[:2]
        medio = SOLAPE_TILES // 2
        mx, my = ancho // 2, alto // 2
        rangos_x = ((0, min(ancho, mx + medio)), (max(0, mx - medio), ancho))
        rangos_y = ((0, min(alto, my + medio)), (max(0, my - medio), alto))

        todas: list[np.ndarray] = []
        for y0, y1 in rangos_y:
            for x0, x1 in rangos_x:
                for caja in self._detectar_region(img[y0:y1, x0:x1], limite):
                    todas.append(caja + np.array([x0, y0], dtype=np.float32))
        return fusionar_cajas(todas, juntas_x=(float(mx),))

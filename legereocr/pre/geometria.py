"""Correcciones geométricas: deskew fino (±15°) y rotación sin recorte.

La orientación gruesa (90/180/270) es responsabilidad de ``motores.orientacion``;
este módulo solo trata la inclinación fina de las líneas de texto.
"""

from __future__ import annotations
from .. import _entorno

import math
import os

import cv2
import numpy as np

from ..gris_bgr import en_un_canal

# Más allá de ±15° deja de ser skew fino: es un problema de orientación.
SKEW_MAXIMO = 15.0

_LADO_TRABAJO = 900    # lado mayor (px) al que se reduce para estimar: precisión/costo
_MAX_PUNTOS = 20_000   # tope de píxeles de tinta para la proyección de perfiles
_MIN_PUNTOS = 300      # con menos tinta no hay evidencia de texto
_BLANCO = (255, 255, 255, 255)


def reducir_lado(img: np.ndarray, lado_max: int) -> np.ndarray:
    """Reduce con INTER_AREA hasta que el lado mayor quede ≤ ``lado_max``.

    Nunca amplía; si la imagen ya cabe se devuelve el MISMO array (sin copia).
    """
    alto, ancho = img.shape[:2]
    lado = max(alto, ancho)
    if lado <= lado_max:
        return img
    escala = lado_max / lado
    tamano = (max(1, round(ancho * escala)), max(1, round(alto * escala)))
    return cv2.resize(img, tamano, interpolation=cv2.INTER_AREA)


def estimar_skew(gris: np.ndarray) -> float:
    """Inclinación fina de las líneas de texto, en grados dentro de [-15, 15].

    Positivo = texto girado en sentido antihorario (mismo convenio que
    ``rotar_sin_recorte``); se endereza rotando por ``-skew``. Estrategia
    híbrida: ángulo grueso por mediana ponderada de ``minAreaRect`` sobre
    barras de línea (tinta cerrada horizontalmente, robusto a sellos y
    márgenes) y refinado por proyección de perfiles (máxima concentración
    de filas). Sin evidencia suficiente devuelve 0.0 — nunca se rota sin
    pruebas.
    """
    if gris.ndim == 3:
        codigo = cv2.COLOR_BGRA2GRAY if gris.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        gris = cv2.cvtColor(gris, codigo)
    if gris.dtype != np.uint8:
        gris = np.clip(gris, 0, 255).astype(np.uint8)
    g = reducir_lado(gris, _LADO_TRABAJO)
    if min(g.shape[:2]) < 32:
        return 0.0

    # binarización adaptativa: sobrevive a iluminación desigual donde Otsu global falla
    tinta = cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    tinta = _sin_lineas_diagonales(tinta)
    ys, xs = np.nonzero(tinta)
    if xs.size < _MIN_PUNTOS:
        return 0.0
    if xs.size > _MAX_PUNTOS:
        salto = xs.size // _MAX_PUNTOS + 1   # submuestreo determinista
        xs, ys = xs[::salto], ys[::salto]
    xs = xs.astype(np.float32)
    ys = ys.astype(np.float32)

    grueso = _skew_por_barras(tinta)
    if grueso is None:
        grueso = _mejor_angulo(xs, ys, -SKEW_MAXIMO, SKEW_MAXIMO, 2.0)
        grueso = _mejor_angulo(xs, ys, grueso - 1.2, grueso + 1.2, 0.4)
    grueso = float(np.clip(grueso, -SKEW_MAXIMO, SKEW_MAXIMO))
    fino = _mejor_angulo(xs, ys, grueso - 0.8, grueso + 0.8, 0.1)
    if abs(fino) > SKEW_MAXIMO:
        return 0.0
    # el paso de búsqueda es 0.1°: redondear limpia el ruido flotante del arange
    valor = round(float(fino), 2)
    return valor if valor != 0.0 else 0.0   # normaliza -0.0


_DIAG_LARGO = 0.6         # largo mínimo (fracción del lado mayor) de una raya para tratarla como pliegue o borde
_DIAG_DESVIO = 20.0       # grados respecto del eje más cercano a partir de los cuales una raya no puede ser texto ni tabla
_DIAG_PUNTOS = 20_000
_DIAG_MAX_RAYAS = 2


def _pico_diagonal(xs: np.ndarray, ys: np.ndarray, grados: np.ndarray, minimo: float) -> tuple[float, float, float] | None:
    """(votos, ángulo en rad, rho) de la mejor raya entre los ángulos dados, o ``None`` si ninguna cumple."""
    mejor = None
    for g in grados:
        rad = math.radians(float(g))
        rho = np.rint((-xs * math.sin(rad) + ys * math.cos(rad)) / 2.0).astype(np.int32)    # celdas de 2 px
        base = int(rho.min())
        perfil = np.bincount(rho - base).astype(np.float64)
        if perfil.size < 14:
            continue
        suma = perfil[:-1] + perfil[1:]                       # ventana de 4 px: tolera el grosor y el redondeo
        i = int(np.argmax(suma))
        vecinos = np.concatenate([suma[max(0, i - 8):max(0, i - 3)], suma[i + 4:i + 9]])
        if vecinos.size == 0:
            continue
        votos = float(suma[i]) - float(vecinos.mean())          # lo que la raya aporta sobre la tinta de alrededor
        if votos >= minimo and (mejor is None or votos > mejor[0]):
            mejor = (votos, rad, float((i + base) * 2.0 + 1.0))
    return mejor


def _sin_lineas_diagonales(tinta: np.ndarray) -> np.ndarray:
    """Borra de la tinta las rayas largas y rectas que NO están cerca de un eje.

    Una inclinación de página son ±15° como mucho; una raya larga y fina a 20°-70° de los ejes (el pliegue de la hoja, el
    borde de una sombra) no es texto ni tabla, pero une las barras de línea en una sola mancha enorme y el ángulo sale de
    ella. Se busca con un acumulador de Hough restringido a esos ángulos sobre la tinta a media escala (cada píxel vota
    por su distancia a la recta): una raya es un pico que sobresale de la tinta vecina por ``_DIAG_LARGO`` del lado mayor. Opt-in: se enciende con ``LEGERE_SKEW_PLIEGUE=1`` (apagado por defecto: 0 de 40 imágenes frescas cambian); sin rayas así devuelve el MISMO array.
    """
    if (not _entorno.booleano("LEGERE_SKEW_PLIEGUE", False)):
        return tinta
    alto, ancho = tinta.shape[:2]
    chica = cv2.resize(tinta, (max(1, ancho // 2), max(1, alto // 2)), interpolation=cv2.INTER_AREA) > 60
    ys, xs = np.nonzero(chica)
    if xs.size < _MIN_PUNTOS:
        return tinta
    salto = xs.size // _DIAG_PUNTOS + 1
    xs = xs[::salto].astype(np.float32)
    ys = ys[::salto].astype(np.float32)
    minimo = _DIAG_LARGO * max(chica.shape[:2]) * 0.8 / salto
    barrido = np.arange(_DIAG_DESVIO, 90.0 - _DIAG_DESVIO + 0.1, 2.0)
    grueso = np.concatenate([barrido, -barrido])
    if _pico_diagonal(xs, ys, grueso, minimo) is None:
        return tinta
    fy, fx = np.nonzero(tinta)
    fx = fx.astype(np.float32)
    fy = fy.astype(np.float32)
    borrar = np.zeros(fx.size, bool)
    salida_xs, salida_ys = xs, ys
    for _ in range(_DIAG_MAX_RAYAS):
        pico = _pico_diagonal(salida_xs, salida_ys, grueso, minimo)
        if pico is None:
            break
        fino = np.degrees(pico[1]) + np.arange(-2.0, 2.01, 0.5)
        pico = _pico_diagonal(salida_xs, salida_ys, fino, minimo) or pico
        _, rad, rho = pico
        # la rho está en la escala de media resolución: los píxeles completos se pasan a ella (banda de ±1.5 = 3 px reales)
        borrar |= np.abs(-(fx / 2.0) * math.sin(rad) + (fy / 2.0) * math.cos(rad) - rho) <= 1.5
        mantener = np.abs(-salida_xs * math.sin(rad) + salida_ys * math.cos(rad) - rho) > 2.0
        salida_xs, salida_ys = salida_xs[mantener], salida_ys[mantener]
        if salida_xs.size < _MIN_PUNTOS:
            break
    if not borrar.any():
        return tinta
    salida = tinta.copy()
    salida[fy[borrar].astype(np.int32), fx[borrar].astype(np.int32)] = 0
    return salida


def rotar_sin_recorte(img: np.ndarray, grados: float) -> np.ndarray:
    """Rota ``grados`` (positivo = antihorario) expandiendo el lienzo, borde blanco."""
    if abs(grados) < 1e-7:
        return img.copy()
    alto, ancho = img.shape[:2]
    centro = (ancho / 2.0, alto / 2.0)
    matriz = cv2.getRotationMatrix2D(centro, grados, 1.0)
    coseno, seno = abs(matriz[0, 0]), abs(matriz[0, 1])
    nuevo_ancho = int(math.ceil(alto * seno + ancho * coseno))
    nuevo_alto = int(math.ceil(alto * coseno + ancho * seno))
    matriz[0, 2] += nuevo_ancho / 2.0 - centro[0]
    matriz[1, 2] += nuevo_alto / 2.0 - centro[1]
    def girar(x: np.ndarray) -> np.ndarray:
        return cv2.warpAffine(
            x,
            matriz,
            (nuevo_ancho, nuevo_alto),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=_BLANCO if x.ndim == 3 else _BLANCO[0],
        )

    # página gris guardada como BGR: se gira UN canal y se replica (idéntico bit a bit, ver gris_bgr)
    return en_un_canal(girar, img)


def mascara_hoja(forma: tuple, grados: float) -> np.ndarray | None:
    """Máscara (255 = dentro) de la hoja original girada ``grados`` dentro del lienzo de ``rotar_sin_recorte``.

    ``forma`` es la del lienzo YA girado; el tamaño de la hoja se deduce invirtiendo la expansión del lienzo.
    ``None`` si no hay giro o el ángulo no se puede invertir.
    """
    if abs(grados) < 1e-7:
        return None
    alto, ancho = int(forma[0]), int(forma[1])
    rad = math.radians(grados)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    det = c * c - s * s
    if det < 0.1:
        return None
    w0 = max(round((c * ancho - s * alto) / det), 1)
    h0 = max(round((c * alto - s * ancho) / det), 1)
    matriz = cv2.getRotationMatrix2D((w0 / 2.0, h0 / 2.0), grados, 1.0)
    matriz[0, 2] += ancho / 2.0 - w0 / 2.0
    matriz[1, 2] += alto / 2.0 - h0 / 2.0
    return cv2.warpAffine(np.full((h0, w0), 255, np.uint8), matriz, (ancho, alto),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def rellenar_cunas(img: np.ndarray, grados: float) -> np.ndarray:
    """Pinta con el color del papel las cuñas que ``rotar_sin_recorte`` dejó en blanco.

    Solo para la imagen que se MIRA (PDF presentable, ``enhance``): el OCR sigue leyendo el borde blanco. Cada cuña toma la
    mediana de los píxeles de papel (sin tinta) de la franja de hoja que la bordea; dentro de la hoja no se toca nada.
    """
    hoja = mascara_hoja(img.shape, grados)
    if hoja is None:
        return img
    cuna = (hoja < 250).astype(np.uint8)
    cuna = cv2.dilate(cuna, np.ones((3, 3), np.uint8), iterations=2)       # el borde mezclado blanco/papel también
    if not cuna.any():
        return img
    gris = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ancho_franja = max(12.0, 0.03 * min(img.shape[:2]))
    n, etiquetas = cv2.connectedComponents(cuna, connectivity=4)
    salida = img.copy()
    global_ = None
    for k in range(1, n):
        comp = etiquetas == k
        if int(comp.sum()) < 4:
            continue
        dist = cv2.distanceTransform((~comp).astype(np.uint8), cv2.DIST_L2, 3)
        franja = (dist >= 3) & (dist <= ancho_franja) & (cuna == 0)
        g = gris[franja]
        if g.size < 50:
            continue
        papel = franja & (gris >= np.percentile(g, 50))
        color = np.median(img[papel], axis=0)
        salida[comp] = np.round(color).astype(img.dtype)
    return salida


def _skew_por_barras(tinta: np.ndarray) -> float | None:
    """Mediana ponderada (por largo) del ángulo de cada barra de línea, o None.

    Cierra la tinta con un kernel horizontal para fundir palabras en barras;
    cada barra elongada vota con su ``minAreaRect``, lo que aísla el skew del
    bloque de texto frente a sellos, perforaciones o márgenes sucios.
    """
    ancho = tinta.shape[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, ancho // 40), 1))
    barras = cv2.morphologyEx(tinta, cv2.MORPH_CLOSE, kernel)
    contornos, _ = cv2.findContours(barras, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angulos: list[float] = []
    pesos: list[float] = []
    for contorno in contornos:
        angulo, largo, corto = _lado_largo(cv2.minAreaRect(contorno))
        if corto < 2.0 or largo < ancho * 0.08 or largo < 3.0 * corto:
            continue   # blobs cortos o poco alargados: no son líneas de texto
        if abs(angulo) > SKEW_MAXIMO + 3.0:
            continue
        angulos.append(angulo)
        pesos.append(largo)
    if not angulos:
        return None
    orden = np.argsort(angulos)
    acumulado = np.cumsum(np.asarray(pesos, dtype=np.float64)[orden])
    indice = int(np.searchsorted(acumulado, acumulado[-1] / 2.0))
    return float(np.asarray(angulos, dtype=np.float64)[orden][min(indice, len(angulos) - 1)])


def _lado_largo(rect) -> tuple[float, float, float]:
    """(ángulo antihorario en [-45, 45], largo, corto) del lado largo de un minAreaRect.

    Se calcula desde ``boxPoints`` y no desde ``rect[2]`` porque el convenio
    del ángulo de minAreaRect cambió entre versiones de OpenCV.
    """
    puntos = cv2.boxPoints(rect)
    lado_a = puntos[1] - puntos[0]
    lado_b = puntos[2] - puntos[1]
    norma_a = float(np.hypot(lado_a[0], lado_a[1]))
    norma_b = float(np.hypot(lado_b[0], lado_b[1]))
    if norma_a >= norma_b:
        vector, largo, corto = lado_a, norma_a, norma_b
    else:
        vector, largo, corto = lado_b, norma_b, norma_a
    # y crece hacia abajo: se niega dy para que positivo sea antihorario visual
    angulo = math.degrees(math.atan2(-float(vector[1]), float(vector[0])))
    angulo = (angulo + 90.0) % 180.0 - 90.0
    if angulo > 45.0:
        angulo -= 90.0
    elif angulo < -45.0:
        angulo += 90.0
    return angulo, largo, corto


def _mejor_angulo(xs: np.ndarray, ys: np.ndarray, desde: float, hasta: float, paso: float) -> float:
    """Ángulo en [desde, hasta] que maximiza la concentración del perfil de filas.

    Para cada candidato θ se proyectan los puntos de tinta sobre la fila que
    ocuparían tras enderezar por -θ; el histograma más concentrado (mayor suma
    de cuadrados, con total de puntos constante) señala el skew real.
    """
    desde = max(desde, -SKEW_MAXIMO)
    hasta = min(hasta, SKEW_MAXIMO)
    mejor, mejor_puntaje = 0.0, -1.0
    for angulo in np.arange(desde, hasta + paso / 2.0, paso):
        rad = math.radians(float(angulo))
        filas = np.rint(xs * math.sin(rad) + ys * math.cos(rad)).astype(np.int32)
        filas -= filas.min()
        perfil = np.bincount(filas).astype(np.float64)
        puntaje = float(perfil @ perfil)
        if puntaje > mejor_puntaje:
            mejor, mejor_puntaje = float(angulo), puntaje
    return mejor

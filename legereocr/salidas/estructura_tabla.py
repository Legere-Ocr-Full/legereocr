"""Reconstrucción ESTRUCTURAL de tablas a partir de la red de líneas dibujadas.

En vez de "poner el texto y dibujar líneas encima" (que solapa texto y líneas),
se construye la estructura de la tabla como en Word: se detectan las líneas
reales de los recuadros, se derivan las CELDAS (los rectángulos que las líneas
encierran) y la rejilla lógica (filas × columnas con spans), y luego se mete el
texto OCR en cada celda. De ahí salen tanto el PDF (rejilla vectorial + texto en
celdas) como el .docx (tablas nativas de Word).

Geometría pura sobre la imagen corregida (px); sin modelos. Robusto para formas
RULADAS (con líneas visibles); una tabla sin bordes no produce celdas (cae al
texto suelto, como debe).
"""
from __future__ import annotations
from .. import _entorno

import os
from dataclasses import dataclass, field


# Largo mínimo de una línea = fracción del lado de la página (filtra marcas).
# Para la ESTRUCTURA se usa un mínimo bajo (capta divisores internos cortos);
# el ruido corto no forma celdas cerradas, así que no inventa estructura.
_MIN_FRAC_LINEA = 0.015
_GROSOR_MAX_PX = 8
# Engrosado transversal previo al cierre de huecos (px): tolera el giro leve del escaneo.
_TRANSVERSAL_PX = 5
# Puente de huecos: tras aislar la línea se CIERRA a lo largo de su dirección
# para unir trazos discontinuos (líneas punteadas, gaps del escaneo) y que las
# celdas cierren. Fracción del lado.
_CIERRE_FRAC = 0.02
# Una celda válida mide al menos esto (px) — descarta intersecciones/ruido.
_MIN_CELDA_PX = 14
# Tolerancia para agrupar bordes de celda casi colineales en una sola frontera
# lógica (px): bordes a menos de esto cuentan como la misma fila/columna.
_TOL_FRONTERA_PX = 22
# Filtros anti-ruido de una tabla reconstruida (descartan casillas sueltas,
# marcas y micro-rejillas que no son tablas de verdad).
_MIN_CELDAS_TABLA = 3
_MIN_CELDAS_TEXTO = 2
_MIN_FRAC_AREA_TABLA = 0.008      # área mínima de la tabla = 0.8% de la página
# Tope de posiciones lógicas (filas×columnas): por encima la "tabla" es una
# rejilla sobre-segmentada de una página densa (ruido), no una tabla usable.
_MAX_POSICIONES_GRID = 200


@dataclass
class CeldaVisual:
    """Celda física (rectángulo entre líneas) con su posición lógica y texto."""

    caja: tuple[float, float, float, float]      # x0, y0, x1, y1 (px corregidos)
    fila: int = 0
    columna: int = 0
    rowspan: int = 1
    colspan: int = 1
    palabras: list = field(default_factory=list)  # Palabra (orden de lectura)
    caja_recta: tuple | None = None               # caja en la imagen ENDEREZADA (solo si hubo giro)

    def texto(self) -> str:
        return " ".join(p.texto for p in self.palabras if p.texto.strip()).strip()


@dataclass
class TablaVisual:
    """Tabla reconstruida: celdas físicas + rejilla lógica + fronteras de la malla."""

    caja: tuple[float, float, float, float]
    n_filas: int
    n_columnas: int
    celdas: list[CeldaVisual]
    fronteras_x: list[float]
    fronteras_y: list[float]
    giro: float = 0.0                             # grados que se enderezó la imagen (0 = ninguno)
    bandas_virtuales: bool = False                # alguna banda sin reglas se partió en filas por el texto


# Giro residual mínimo (grados) que se corrige antes de buscar las reglas, y máximo que se cree.
_GIRO_MIN_GRADOS = 0.2
_GIRO_MAX_GRADOS = 3.0


def _binarizar(gris):
    """Ink (255)/papel (0) por Otsu global (sin ruido de sal en los blancos)."""
    import cv2

    _, binaria = cv2.threshold(gris, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binaria


def _mascaras_de_reglas(imagen, reglas):
    """``(H, V)`` desde las reglas vectoriales (px de ``imagen``): exactas, sin umbral."""
    import numpy as np

    alto, ancho = imagen.shape[:2]
    horiz = np.zeros((alto, ancho), np.uint8)
    vert = np.zeros((alto, ancho), np.uint8)
    kx = max(12, int(ancho * _MIN_FRAC_LINEA))
    ky = max(12, int(alto * _MIN_FRAC_LINEA))
    for x0, y0, x1, y1 in reglas:
        ix0, ix1 = int(max(0, round(x0))), int(min(ancho, round(x1) + 1))
        iy0, iy1 = int(max(0, round(y0))), int(min(alto, round(y1) + 1))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        if (x1 - x0) >= (y1 - y0):
            if (x1 - x0) >= kx:
                cy = (iy0 + iy1) // 2
                horiz[max(0, cy - 1):cy + 2, ix0:ix1] = 255
        elif (y1 - y0) >= ky:
            cx = (ix0 + ix1) // 2
            vert[iy0:iy1, max(0, cx - 1):cx + 2] = 255
    return horiz, vert


def _modo_reglas_finas() -> int:
    """``LEGERE_TABLAS_REGLAS_FINAS`` (opt-in): 0 apagado; 1 suma a la tinta las reglas grises finas que el umbral
    global pierde; 2 y 3, variantes con filtros (ver ``_tinta_fina`` y ``mascaras_lineas``); 4, el modo 3 como
    CANDIDATO que solo se acepta si ajusta al OCR claramente mejor que la rejilla de defecto
    (``construir_tablas_afinadas``)."""
    import os
    v = (os.environ.get("LEGERE_TABLAS_REGLAS_FINAS") or "").strip()
    return int(v) if v in ("1", "2", "3", "4") else 0


def _reglas_finas_activas() -> bool:
    return _modo_reglas_finas() > 0


# Realce local de reglas finas: una regla es un trazo más oscuro que su entorno inmediato en al menos este contraste
# (niveles de gris) y más delgado que _GROSOR_FINO_PX. Un escalón de sombreado (cebra) no es regla: el cierre no lo toca.
_CONTRASTE_REGLA_FINA = 28
_GROSOR_FINO_PX = 9
_CONTRASTE_POR_MODO = {1: _CONTRASTE_REGLA_FINA, 2: 14, 3: 8, 4: 8}


def _tinta_fina(gris, contraste: int = _CONTRASTE_REGLA_FINA, palabras=None):
    """``(H, V)``: trazos finos más oscuros que su entorno, para sumarlos a la tinta binarizada de cada dirección.

    Con ``palabras`` la tinta fina dentro de sus cajas (trazos de letras, subrayados pegados al texto, líneas de
    puntos del renglón) se descarta: una regla verdadera cae en el hueco entre renglones, no atraviesa palabras.
    """
    import cv2

    g = cv2.GaussianBlur(gris, (3, 3), 0)
    h = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, _GROSOR_FINO_PX)))
    v = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (_GROSOR_FINO_PX, 1)))
    fh = (h >= contraste).astype("uint8") * 255
    fv = (v >= contraste).astype("uint8") * 255
    if palabras:
        libre = _mascara_palabras(gris.shape, palabras)
        fh[libre > 0] = 0
        fv[libre > 0] = 0
    return fh, fv


def _mascara_palabras(forma, palabras, frac_y: float = 0.22):
    """Máscara 255 en el NÚCLEO de las cajas de las palabras (``caja`` x0,y0,x1,y1).

    La caja del detector va holgada: se encoge ``frac_y`` del alto por arriba y por abajo para que una regla pegada
    al renglón no caiga dentro y la que atraviesa las letras sí.
    """
    import numpy as np

    m = np.zeros(forma, np.uint8)
    alto, ancho = forma
    for p in palabras:
        x0, y0, x1, y1 = p.caja
        d = (y1 - y0) * frac_y
        ya, yb = int(y0 + d), int(y1 - d)
        if yb > ya:
            m[max(0, ya):min(alto, yb + 1), max(0, int(x0)):min(ancho, int(x1) + 1)] = 255
    return m


# Puente (px) entre trozos de una regla fina discontinua, antes de aislarla.
_PUENTE_FINO_PX = 15
# Con reglas finas (modo >= 3) las verticales se puentean más lejos: en una tabla de cebra la regla casi no se ve en las
# filas sombreadas y debe cruzarlas desde las blancas.
_CIERRE_VERTICAL_FINO_FRAC = 0.06
# Un bloque sólido (banda de cabecera oscura, sello) mide al menos esto en ambas direcciones; no es una regla: se
# conservan solo sus bordes, que sí delimitan filas y columnas.
_BLOQUE_SOLIDO_PX = 11


def _sin_bloques_solidos(binaria):
    """``(binaria_h, binaria_v, banda)``: la tinta sin el interior de los bloques sólidos; ``banda`` es su máscara.

    Una cabecera de fondo oscuro sale de Otsu como una franja gruesa que se come las celdas de la cabecera y sus
    reglas. Se quita el interior del bloque (queda un anillo de 2 px que marca arriba/abajo/lados). ``banda`` es
    ``None`` si no hay bloques.
    """
    import cv2

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (_BLOQUE_SOLIDO_PX, _BLOQUE_SOLIDO_PX))
    bloque = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, k)
    if not bloque.any():
        return binaria, binaria, None
    interior = cv2.erode(bloque, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    sin = cv2.bitwise_and(binaria, cv2.bitwise_not(interior))
    return sin, sin, cv2.dilate(bloque, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))


def _reglas_claras_en_banda(gris, banda, palabras=None):
    """Reglas verticales finas CLARAS (separadores de columna) dentro de una franja oscura, como máscara 255."""
    import cv2

    g = cv2.GaussianBlur(gris, (3, 3), 0)
    claras = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (_GROSOR_FINO_PX, 1)))
    m = ((claras >= _CONTRASTE_CLARA_EN_BANDA).astype("uint8") * 255)
    m[banda == 0] = 0
    if palabras:
        m[_mascara_palabras(gris.shape, palabras) > 0] = 0
    return m


_CONTRASTE_CLARA_EN_BANDA = 30
# Escalón de fondo (cebra: filas alternas sombreadas): salto de gris medio entre las franjas de arriba y abajo.
_ESCALON_PX = 4
_CONTRASTE_ESCALON = 14


def _escalones_de_fondo(gris, palabras=None):
    """``(H, V)``: bordes entre franjas de distinto sombreado (filas/columnas de cebra), como máscaras 255.

    Un escalón de gris medio >= ``_CONTRASTE_ESCALON`` entre dos franjas de ``_ESCALON_PX`` px. Con cebra la
    separación de filas es ese borde, no una regla. La apertura larga posterior descarta lo que no es una línea larga.
    """
    import cv2
    import numpy as np

    g = cv2.GaussianBlur(gris, (0, 0), 1.0).astype(np.float32)
    n = _ESCALON_PX
    ky = np.concatenate([np.ones(n), -np.ones(n)]).astype(np.float32).reshape(-1, 1) / n
    ry = np.abs(cv2.filter2D(g, -1, ky, anchor=(0, n)))
    rx = np.abs(cv2.filter2D(g, -1, ky.T.copy(), anchor=(n, 0)))
    eh = (ry >= _CONTRASTE_ESCALON).astype("uint8") * 255
    ev = (rx >= _CONTRASTE_ESCALON).astype("uint8") * 255
    # los bordes de bloques oscuros ya los trata _sin_bloques_solidos; aquí solo escalones suaves
    suave = (cv2.morphologyEx(gris, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 150).astype("uint8")
    eh &= suave * 255
    ev &= suave * 255
    if palabras:
        libre = _mascara_palabras(gris.shape, palabras)
        eh[libre > 0] = 0
        ev[libre > 0] = 0
    return eh, ev


def mascaras_lineas(imagen, palabras=None, reglas_finas=None):
    """``(H, V)``: máscaras de líneas horizontales y verticales.

    Si la imagen es una ``ImagenNativa`` con reglas vectoriales, salen de ellas (exactas:
    una línea gris fina no depende de ningún umbral); si no, morfología sobre píxeles.
    """
    import cv2

    reglas = getattr(imagen, "reglas_px", None)
    if reglas:
        horiz, vert = _mascaras_de_reglas(imagen, reglas)
        alto, ancho = horiz.shape
        cx = max(5, int(ancho * _CIERRE_FRAC))
        cy = max(5, int(alto * _CIERRE_FRAC))
        horiz = cv2.morphologyEx(horiz, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, (cx, 1)))
        vert = cv2.morphologyEx(vert, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (1, cy)))
        return horiz, vert

    gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    binaria = _binarizar(gris)
    alto, ancho = binaria.shape
    kx = max(12, int(ancho * _MIN_FRAC_LINEA))
    ky = max(12, int(alto * _MIN_FRAC_LINEA))
    bin_h = bin_v = binaria
    modo = reglas_finas if reglas_finas is not None else _modo_reglas_finas()
    if modo == 4:
        modo = 0                       # el modo 4 solo lo activa ``construir_tablas_afinadas``
    if modo > 0:
        fina_h, fina_v = _tinta_fina(gris, contraste=_CONTRASTE_POR_MODO[modo],
                                     palabras=palabras if modo >= 2 else None)
        base_h = base_v = binaria
        if modo >= 2:
            fina_h = cv2.morphologyEx(fina_h, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (_PUENTE_FINO_PX, 1)))
            fina_v = cv2.morphologyEx(fina_v, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, _PUENTE_FINO_PX)))
            if modo >= 3:
                esc_h, esc_v = _escalones_de_fondo(gris, palabras)
                fina_h = cv2.bitwise_or(fina_h, esc_h)
                fina_v = cv2.bitwise_or(fina_v, esc_v)
            base_h, base_v, banda = _sin_bloques_solidos(binaria)
            if banda is not None:
                claras = _reglas_claras_en_banda(gris, banda, palabras)
                fina_v = cv2.bitwise_or(fina_v, claras)
        bin_h, bin_v = cv2.bitwise_or(base_h, fina_h), cv2.bitwise_or(base_v, fina_v)
    horiz = cv2.morphologyEx(bin_h, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
    vert = cv2.morphologyEx(bin_v, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (1, ky)))
    # puentear huecos a lo largo de cada línea (trazos discontinuos / gaps). Se engrosa antes un
    # par de px en la dirección transversal: en un escaneo con ligero giro la línea se desplaza
    # de columna a columna y un cierre exactamente colineal no unía sus trozos.
    cx = max(5, int(ancho * _CIERRE_FRAC))
    cy = max(5, int(alto * (_CIERRE_VERTICAL_FINO_FRAC if modo >= 3 else _CIERRE_FRAC)))
    horiz = cv2.dilate(horiz, cv2.getStructuringElement(cv2.MORPH_RECT, (1, _TRANSVERSAL_PX)))
    vert = cv2.dilate(vert, cv2.getStructuringElement(cv2.MORPH_RECT, (_TRANSVERSAL_PX, 1)))
    horiz = cv2.morphologyEx(horiz, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (cx, 1)))
    vert = cv2.morphologyEx(vert, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (1, cy)))
    return horiz, vert


def angulo_reglas(imagen) -> float:
    """Giro residual (grados) de las reglas horizontales de un escaneo; 0.0 si no hay o es leve.

    Una regla inclinada se emborrona en una banda gruesa tras la apertura y el cierre, y las celdas
    de ese lado salen corridas y solapadas. Solo aplica a imágenes de píxeles (las reglas de un PDF
    nativo son exactas). El signo es el de ``cv2.getRotationMatrix2D``: girar la imagen ese ángulo la
    endereza.
    """
    import math

    import cv2
    import numpy as np

    if getattr(imagen, "reglas_px", None):
        return 0.0
    gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    binaria = _binarizar(gris)
    alto, ancho = binaria.shape
    kx = max(40, int(ancho * 0.04))
    horiz = cv2.morphologyEx(binaria, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
    horiz = cv2.dilate(horiz, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
    contornos, _ = cv2.findContours(horiz, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pesos, angulos = [], []
    for c in contornos:
        x, _y, w, h = cv2.boundingRect(c)
        if w < 0.12 * ancho or h > 0.25 * w:
            continue
        vx, vy, *_ = cv2.fitLine(c, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        if abs(vx) < 1e-6:
            continue
        pesos.append(float(w))
        angulos.append(math.degrees(math.atan2(float(vy), float(vx))))
    if not angulos:
        return 0.0
    orden = np.argsort(angulos)
    acum = np.cumsum(np.asarray(pesos)[orden])
    mediano = float(np.asarray(angulos)[orden][int(np.searchsorted(acum, acum[-1] / 2))])
    return mediano if _GIRO_MIN_GRADOS <= abs(mediano) <= _GIRO_MAX_GRADOS else 0.0


def enderezar(imagen, grados: float):
    """``(imagen_recta, M)``: la imagen girada ``grados`` y la matriz 2x3 de ese giro."""
    import cv2

    alto, ancho = imagen.shape[:2]
    m = cv2.getRotationMatrix2D((ancho / 2.0, alto / 2.0), grados, 1.0)
    recta = cv2.warpAffine(imagen, m, (ancho, alto), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)
                           if imagen.ndim == 3 else 255)
    return recta, m


def _aplicar(m, x: float, y: float) -> tuple[float, float]:
    return (m[0][0] * x + m[0][1] * y + m[0][2], m[1][0] * x + m[1][1] * y + m[1][2])


def _inversa(m):
    import cv2

    return cv2.invertAffineTransform(m)


def detectar_celdas(imagen, palabras=None, reglas_finas=None) -> list[tuple]:
    """Rectángulos de celda: componentes encerrados por la red de líneas.

    ``grid = H | V``; las celdas son los huecos (``~grid``) que NO tocan el
    borde de la imagen (el fondo y los márgenes sí lo tocan) y no son ruido.
    Devuelve cajas ``(x0, y0, x1, y1)`` en px.
    """
    import cv2
    import numpy as np

    horiz, vert = mascaras_lineas(imagen, palabras, reglas_finas)
    grid = cv2.bitwise_or(horiz, vert)
    # dilatar un poco la malla para cerrar microhuecos en las intersecciones
    grid = cv2.dilate(grid, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    huecos = cv2.bitwise_not(grid)
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(huecos, 8)
    alto, ancho = grid.shape
    celdas: list[tuple] = []
    for i in range(1, n):
        x, y, w, h, _area = stats[i]
        if x <= 1 or y <= 1 or x + w >= ancho - 1 or y + h >= alto - 1:
            continue                         # toca el borde → fondo/margen
        if w < _MIN_CELDA_PX or h < _MIN_CELDA_PX:
            continue                         # ruido / intersección
        celdas.append((float(x), float(y), float(x + w), float(y + h)))
    return _sin_contenedores(celdas)


def _sin_contenedores(celdas: list[tuple]) -> list[tuple]:
    """Quita las celdas que CONTIENEN a otras (tablas anidadas en un recuadro).

    El hueco de un recuadro con una tabla dentro es un anillo: su caja cubre a las celdas
    internas y se llevaría el texto de todas. El anillo no es una celda; su texto propio queda
    fuera (párrafos) y las celdas internas forman su tabla. Un recuadro con UNA casilla pequeña
    dentro sí es una celda: solo se descarta si encierra ≥ 2 celdas o una de ≥ 25 % de su área.
    """
    if len(celdas) < 2:
        return celdas
    import numpy as np

    c = np.asarray(celdas, dtype=float)
    area = (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    t = 3.0
    fuera = np.zeros(len(celdas), bool)
    for i in range(len(celdas)):
        dentro = ((c[:, 0] >= c[i, 0] - t) & (c[:, 1] >= c[i, 1] - t)
                  & (c[:, 2] <= c[i, 2] + t) & (c[:, 3] <= c[i, 3] + t))
        dentro[i] = False
        n = int(dentro.sum())
        if n >= 2 or (n == 1 and area[dentro][0] >= 0.25 * area[i]):
            fuera[i] = True
    return [celdas[i] for i in range(len(celdas)) if not fuera[i]]


def _fronteras(valores: list[float]) -> list[float]:
    """Agrupa coordenadas casi iguales (``_TOL_FRONTERA_PX``) en fronteras únicas."""
    if not valores:
        return []
    ordenados = sorted(valores)
    grupos = [[ordenados[0]]]
    for v in ordenados[1:]:
        if v - grupos[-1][-1] <= _TOL_FRONTERA_PX:
            grupos[-1].append(v)
        else:
            grupos.append([v])
    return [sum(g) / len(g) for g in grupos]


def _indice(valor: float, fronteras: list[float]) -> int:
    """Índice de la frontera más cercana (para mapear un borde de celda a fila/col)."""
    mejor, dist = 0, float("inf")
    for i, f in enumerate(fronteras):
        d = abs(valor - f)
        if d < dist:
            mejor, dist = i, d
    return mejor


def construir_tablas(imagen, palabras, reglas_finas=None) -> list[TablaVisual]:
    """Tablas reconstruidas de la imagen: celdas físicas → rejilla lógica + texto.

    Agrupa las celdas detectadas en tablas (por componentes de la malla), deriva
    fila/columna/spans de cada celda contra las fronteras comunes y reparte las
    ``palabras`` (por contención del centro). Una región sin celdas no produce
    tabla.
    """
    grados = angulo_reglas(imagen)
    m = inv = None
    base = imagen
    if grados:
        base, m = enderezar(imagen, grados)
        inv = _inversa(m)
        palabras = _palabras_giradas(palabras, m)
    cajas = detectar_celdas(base, palabras, reglas_finas)
    if not cajas:
        return []
    tinta = _binarizar(base if base.ndim == 2 else __import__("cv2").cvtColor(base, 6))
    alto_pag, ancho_pag = imagen.shape[:2]
    area_pagina = float(alto_pag * ancho_pag) or 1.0
    grupos = _agrupar_en_tablas(cajas)
    tablas: list[TablaVisual] = []
    for grupo in grupos:
        if len(grupo) < 2:                   # una sola celda no es tabla
            continue
        xs = _fronteras([c[0] for c in grupo] + [c[2] for c in grupo])
        ys = _fronteras([c[1] for c in grupo] + [c[3] for c in grupo])
        if len(xs) < 2 or len(ys) < 2:
            continue
        celdas: list[CeldaVisual] = []
        for x0, y0, x1, y1 in grupo:
            c0 = _indice(x0, xs); c1 = _indice(x1, xs)
            f0 = _indice(y0, ys); f1 = _indice(y1, ys)
            celdas.append(CeldaVisual(
                caja=(x0, y0, x1, y1), fila=f0, columna=c0,
                rowspan=max(1, f1 - f0), colspan=max(1, c1 - c0)))
        _repartir_palabras(celdas, palabras)
        celdas = _partir_filas_fundidas(celdas, ys, tinta)
        n_ys = len(ys)
        celdas, ys = _partir_bandas_sin_reglas(celdas, ys, xs)
        virtuales = len(ys) != n_ys
        celdas, ys = _sin_cola_ancha(celdas, ys, len(xs) - 1)
        gx0 = min(c.caja[0] for c in celdas); gy0 = min(c.caja[1] for c in celdas)
        gx1 = max(c.caja[2] for c in celdas); gy1 = max(c.caja[3] for c in celdas)
        # filtros anti-ruido: casillas sueltas, marcas y micro-rejillas fuera
        if (len(celdas) < _MIN_CELDAS_TABLA
                or sum(1 for c in celdas if c.texto()) < _MIN_CELDAS_TEXTO
                or (gx1 - gx0) * (gy1 - gy0) < _MIN_FRAC_AREA_TABLA * area_pagina):
            continue
        if grados:
            for c in celdas:
                c.caja_recta = c.caja
                c.caja = _caja_de_vuelta(c.caja, inv)
                c.palabras = [p.original for p in c.palabras]
            caja_t = _caja_de_vuelta((gx0, gy0, gx1, gy1), inv)
        else:
            caja_t = (gx0, gy0, gx1, gy1)
        tablas.append(TablaVisual(
            caja=caja_t, n_filas=len(ys) - 1, n_columnas=len(xs) - 1,
            celdas=celdas, fronteras_x=xs, fronteras_y=ys, giro=grados, bandas_virtuales=virtuales))
    tablas.sort(key=lambda t: (t.caja[1], t.caja[0]))
    return tablas


class _PalabraGirada:
    """Palabra con la caja en la imagen enderezada; ``original`` es la palabra real."""

    def __init__(self, original, caja):
        self.original = original
        self.caja = caja
        self.texto = original.texto
        self.confianza = original.confianza


def _palabras_giradas(palabras, m) -> list:
    out = []
    for p in palabras:
        xs, ys = zip(*(_aplicar(m, x, y) for x in (p.caja[0], p.caja[2]) for y in (p.caja[1], p.caja[3])))
        out.append(_PalabraGirada(p, (min(xs), min(ys), max(xs), max(ys))))
    return out


def _caja_de_vuelta(caja, inv) -> tuple[float, float, float, float]:
    """Caja de la imagen enderezada -> imagen original: centro mapeado, mismo tamaño."""
    cx, cy = _aplicar(inv, (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2)
    mx, my = (caja[2] - caja[0]) / 2, (caja[3] - caja[1]) / 2
    return (cx - mx, cy - my, cx + mx, cy + my)


def _agrupar_en_tablas(cajas: list[tuple]) -> list[list[tuple]]:
    """Agrupa celdas que se tocan/solapan (misma malla) en tablas (union-find)."""
    n = len(cajas)
    padre = list(range(n))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    def adyacentes(a, b) -> bool:
        # solapan o se tocan con un margen (comparten borde de la malla)
        m = _TOL_FRONTERA_PX
        return (a[0] - m < b[2] and b[0] - m < a[2]
                and a[1] - m < b[3] and b[1] - m < a[3])

    for i in range(n):
        for j in range(i + 1, n):
            if adyacentes(cajas[i], cajas[j]):
                padre[raiz(i)] = raiz(j)
    grupos: dict[int, list[tuple]] = {}
    for i in range(n):
        grupos.setdefault(raiz(i), []).append(cajas[i])
    return list(grupos.values())


# Un renglón partido en una celda de varias filas: el centro de su línea debe caer así de cerca
# (fracción del alto de la fila) del centro de la fila que le toca.
_TOL_CENTRO_FILA = 0.3


def _renglones(palabras) -> list[list]:
    """Agrupa palabras en renglones por el centro vertical (tolerancia 0.6 del alto mediano)."""
    from statistics import median

    if not palabras:
        return []
    alto = float(median(p.caja[3] - p.caja[1] for p in palabras))
    grupos: list[list] = []
    for p in sorted(palabras, key=lambda p: (p.caja[1] + p.caja[3])):
        cy = (p.caja[1] + p.caja[3]) / 2
        if grupos and cy - sum((q.caja[1] + q.caja[3]) / 2 for q in grupos[-1]) / len(grupos[-1])                 <= 0.6 * alto:
            grupos[-1].append(p)
        else:
            grupos.append([p])
    return grupos


# Mínimo de filas que conserva una tabla al quitarle su cola de filas de ancho completo.
_MIN_FILAS_SIN_COLA = 3


def _sin_cola_ancha(celdas: list[CeldaVisual], ys: list[float], n_cols: int):
    """Quita del final las filas de UNA sola celda de ancho completo (recuadros pegados a la tabla).

    Un título con recuadro justo debajo de la tabla entra en su malla por adyacencia y sale como una
    última fila que abarca todas las columnas. Esas filas se sueltan (su texto vuelve al flujo) siempre
    que la tabla conserve varias filas y otras filas tengan más de una celda.
    """
    n_filas = len(ys) - 1
    if n_cols < 2 or not any(c.colspan < n_cols for c in celdas):
        return celdas, ys
    while n_filas > _MIN_FILAS_SIN_COLA:
        ultima = [c for c in celdas if c.fila + c.rowspan >= n_filas]
        if not ultima or any(c.colspan < n_cols or c.rowspan != 1 for c in ultima):
            break
        celdas = [c for c in celdas if c not in ultima]
        ys = ys[:-1]
        n_filas -= 1
    return celdas, ys


# Una regla «perdida» deja restos de tinta: la fracción del ancho de la celda con tinta en la banda
# de la frontera (± px) debe pasar de este mínimo; una celda fundida de verdad casi no tiene.
_BANDA_RESTO_PX = 3
_MIN_RESTO_REGLA = 0.45


def _resto_de_regla(tinta, x0: float, x1: float, y: float) -> float:
    a, b = int(max(0, y - _BANDA_RESTO_PX)), int(min(tinta.shape[0], y + _BANDA_RESTO_PX + 1))
    c, d = int(max(0, x0)), int(min(tinta.shape[1], x1))
    if b <= a or d <= c:
        return 0.0
    return float((tinta[a:b, c:d].max(axis=0) > 0).mean())


def _partir_filas_fundidas(celdas: list[CeldaVisual], ys: list[float],
                           tinta=None) -> list[CeldaVisual]:
    """Deshace una celda de varias filas que en verdad son filas separadas con una regla perdida.

    Pasa en un escaneo cuando una regla fina no sale de la binarización en una columna y sí en la
    vecina: la celda abarca las filas que las otras columnas sí separan. Solo se parte si cada fila
    que cubre tiene exactamente UN renglón de texto centrado en ella (un párrafo largo o un logo con
    varias líneas no cumple y se deja como está) y la frontera conserva restos de la regla.
    """
    salida: list[CeldaVisual] = []
    for c in celdas:
        if c.rowspan < 2 or len(c.palabras) < c.rowspan:
            salida.append(c)
            continue
        renglones = _renglones(c.palabras)
        if len(renglones) != c.rowspan:
            salida.append(c)
            continue
        if tinta is not None and any(
                _resto_de_regla(tinta, c.caja[0], c.caja[2], ys[c.fila + k]) < _MIN_RESTO_REGLA
                for k in range(1, c.rowspan)):
            salida.append(c)
            continue
        trozos, ok = [], True
        for k, r in enumerate(renglones):
            f0, f1 = c.fila + k, c.fila + k + 1
            alto = ys[f1] - ys[f0]
            cy = sum((p.caja[1] + p.caja[3]) / 2 for p in r) / len(r)
            if abs(cy - (ys[f0] + ys[f1]) / 2) > _TOL_CENTRO_FILA * alto:
                ok = False
                break
            trozos.append(CeldaVisual(
                caja=(c.caja[0], ys[f0], c.caja[2], ys[f1]), fila=f0, columna=c.columna,
                rowspan=1, colspan=c.colspan, palabras=sorted(r, key=lambda p: p.caja[0])))
        salida.extend(trozos if ok else [c])
    return salida


def _bandas_activas() -> bool:
    return _entorno.booleano("LEGERE_TABLAS_TRES_REGLAS", True)


# Una banda sin reglas verticales ni horizontales (tabla de tres reglas) se parte en filas si los renglones de
# texto se alinean en >= 2 columnas y cada frontera de columna cae en un canal vertical libre de texto.
_BANDA_MIN_COLS_CON_TEXTO = 2
_BANDA_CANAL_MIN = 0.6          # ancho mínimo del canal libre, en alturas de palabra
_BANDA_CRUCE_MAX = 0.25         # fracción de una palabra a cada lado de una frontera que la delata como cruzada


def _canal_libre(palabras, x: float, alto: float) -> bool:
    """¿Hay un hueco de >= ``_BANDA_CANAL_MIN`` alturas, sin ninguna palabra, que contenga o roce la frontera ``x``?"""
    intervalos = sorted((p.caja[0], p.caja[2]) for p in palabras)
    fin_prev = -1e18
    for a, b in intervalos + [(1e18, 1e18)]:
        if a - fin_prev >= _BANDA_CANAL_MIN * alto and fin_prev - 0.5 * alto <= x <= a + 0.5 * alto:
            return True
        fin_prev = max(fin_prev, b)
    return False


def _filas_de_banda(palabras, col_de, alto: float) -> list[tuple[float, float]] | None:
    """Intervalos y (arriba, abajo) de las filas de la banda, o ``None`` si no es una banda de tabla.

    Une los intervalos verticales de las palabras; entre dos grupos hay una frontera de fila solo si al menos dos
    columnas tienen texto en la fila de arriba y en la de abajo (un renglón envuelto de UNA columna se pega a su fila).
    """
    ivs = sorted((p.caja[1], p.caja[3], col_de(p)) for p in palabras)
    grupos: list[list] = []
    for iv in ivs:
        if grupos and iv[0] <= grupos[-1][1]:
            grupos[-1][1] = max(grupos[-1][1], iv[1])
            grupos[-1][2].append(iv)
        else:
            grupos.append([iv[0], iv[1], [iv]])
    if len(grupos) < 2:
        return None
    cortes = []
    actual = grupos[0]
    cols = {c for _, _, c in actual[2]}
    for h in grupos[1:]:
        cols_h = {c for _, _, c in h[2]}
        if len(cols & cols_h) >= _BANDA_MIN_COLS_CON_TEXTO:
            cortes.append((actual[1] + h[0]) / 2)
            actual, cols = h, cols_h
        else:                                   # continuación de un renglón envuelto: sigue la misma fila
            actual = [actual[0], max(actual[1], h[1]), actual[2] + h[2]]
            cols |= cols_h
    return cortes or None


def _partir_bandas_sin_reglas(celdas: list[CeldaVisual], ys: list[float], xs: list[float]):
    """Parte en filas una celda ancha (colspan >= 2, una fila) que en verdad es el cuerpo de una tabla de tres reglas.

    Sin reglas entre renglones ni entre columnas, el cuerpo sale como UNA celda con todo el texto. Se parte cuando
    (1) el texto cae en >= 2 columnas de la malla vecina, ninguna palabra cruza una frontera de columna y cada
    frontera está en un canal libre; (2) los renglones se alinean: la frontera de fila exige texto pegado a ambos lados
    en >= 2 columnas. Un párrafo (sin canales) o una celda que envuelve (una columna) no se parte. Las filas y
    columnas nuevas son virtuales (sin borde). ``LEGERE_TABLAS_TRES_REGLAS=0`` lo apaga.
    """
    if not _bandas_activas():
        return celdas, ys
    from statistics import median

    for c in list(celdas):
        if c.rowspan != 1 or c.colspan < 2 or len(c.palabras) < 4:
            continue
        fronts = xs[c.columna: c.columna + c.colspan + 1]
        alto = float(median(p.caja[3] - p.caja[1] for p in c.palabras)) or 1.0
        interiores = fronts[1:-1]

        def col_de(p, fronts=fronts):
            cx = (p.caja[0] + p.caja[2]) / 2
            return sum(1 for f in fronts[1:-1] if cx > f)
        if any(min(f - p.caja[0], p.caja[2] - f) > _BANDA_CRUCE_MAX * (p.caja[2] - p.caja[0])
               for f in interiores for p in c.palabras if p.caja[0] < f < p.caja[2]):
            continue
        if len({col_de(p) for p in c.palabras}) < _BANDA_MIN_COLS_CON_TEXTO:
            continue
        if not all(_canal_libre(c.palabras, f, alto) for f in interiores):
            continue
        cortes = _filas_de_banda(c.palabras, col_de, alto)
        if not cortes:
            continue
        k = len(cortes) + 1
        y0, y1 = ys[c.fila], ys[c.fila + 1]
        cortes = [min(max(v, y0 + 1), y1 - 1) for v in cortes]
        if any(b <= a for a, b in zip([y0] + cortes, cortes + [y1])):
            continue
        # filas nuevas: las celdas de abajo bajan k-1 y las que cruzan esta fila crecen
        ys = ys[: c.fila + 1] + cortes + ys[c.fila + 1:]
        nuevas = []
        for o in celdas:
            if o is c:
                continue
            if o.fila > c.fila:
                o.fila += k - 1
            elif o.fila + o.rowspan > c.fila + 1:
                o.rowspan += k - 1
        lim = [y0] + cortes + [y1]
        for j in range(k):
            for ci in range(c.colspan):
                pals = [p for p in c.palabras
                        if lim[j] <= (p.caja[1] + p.caja[3]) / 2 <= lim[j + 1] and col_de(p) == ci]
                nuevas.append(CeldaVisual(
                    caja=(fronts[ci], lim[j], fronts[ci + 1], lim[j + 1]), fila=c.fila + j,
                    columna=c.columna + ci, palabras=sorted(pals, key=lambda p: p.caja[0])))
        celdas = [o for o in celdas if o is not c] + nuevas
    return celdas, ys


def _repartir_palabras(celdas: list[CeldaVisual], palabras) -> None:
    """Asigna cada palabra a la celda física que contiene su centro."""
    from legereocr.tablas.cruce import es_trazo_espurio

    for p in palabras:
        if es_trazo_espurio(p.texto, p.confianza):
            continue                    # resto de regla leído como «-»: la celda sigue vacía
        x0, y0, x1, y1 = p.caja
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        mejor, dist = None, float("inf")
        for celda in celdas:
            bx0, by0, bx1, by1 = celda.caja
            if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                # en un escaneo girado las cajas de celdas vecinas se solapan: gana la celda cuyo
                # centro queda más cerca del de la palabra (en unidades de su propio tamaño)
                d = (((cx - (bx0 + bx1) / 2) / max(1.0, bx1 - bx0)) ** 2
                     + ((cy - (by0 + by1) / 2) / max(1.0, by1 - by0)) ** 2)
                if d < dist:
                    mejor, dist = celda, d
        if mejor is not None:
            mejor.palabras.append(p)
    for celda in celdas:
        # por renglones (centro vertical) y, dentro de cada uno, de izquierda a derecha: ordenar por el borde
        # superior invierte «norte india» cuando la segunda palabra tiene ascendente más alto
        celda.palabras = [p for r in _renglones(celda.palabras) for p in sorted(r, key=lambda p: p.caja[0])]


# Modo 4: una rejilla de reglas finas reemplaza a la de defecto solo si ajusta al OCR al menos así de bien y esto mejor.
_AJUSTE_FINO_MIN = 0.8
_AJUSTE_FINO_GANANCIA = 0.15
_AJUSTE_FINO_NUEVA_MIN = 0.85
# Una rejilla con MÁS filas que la de defecto, que ajusta casi igual de bien (>= este mínimo), la sustituye.
_AJUSTE_FINO_MAS_FILAS_MIN = 0.9
_FINA_CUBRE_MIN = 0.9      # fracción de la tabla de defecto que la fina debe seguir cubriendo
_FINA_AREA_MAX = 1.3       # y cuánto más grande puede ser (si no, funde otra tabla)


def _cubierta_frac(a, b) -> float:
    """Fracción del área de ``a`` que cubre ``b``."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return max(0.0, w) * max(0.0, h) / area


def construir_tablas_afinadas(imagen, palabras, lineas, regiones=None) -> tuple[list[TablaVisual], bool]:
    """``(tablas, uso_fino)``: ``construir_tablas`` y, con ``LEGERE_TABLAS_REGLAS_FINAS=4``, las rejillas de reglas
    finas que ajustan al OCR (``tablas.ajuste``) claramente mejor que la de defecto en el mismo sitio.

    Una regla fina con umbral bajo también recoge trazos de letras y bordes de fotos: en un documento fotografiado
    la rejilla fina sale rota (franjas a lo largo del texto). El ajuste lo delata (líneas cortadas por fronteras,
    celdas vacías), así que la fina solo manda cuando es evidentemente mejor. Una tabla que la de defecto no vio
    solo entra si coincide con una de ``regiones`` (las del otro motor: SLANet): sin esa corroboración la rejilla
    fina inventa tablas sobre columnas de prosa.
    """
    base = construir_tablas(imagen, palabras)
    if _modo_reglas_finas() != 4 or not lineas:
        return base, False
    from legereocr.tablas.ajuste import _cajas_en, ajuste, fusiones

    fino = construir_tablas(imagen, palabras, reglas_finas=3)
    aj_base = [ajuste(t.celdas, lineas, t.caja) for t in base]
    elegidas, quitar, uso = [], set(), False
    for tf in fino:
        aj_f = ajuste(tf.celdas, lineas, tf.caja)
        if any(fusiones(tf.celdas, _cajas_en(lineas, tf.caja))):
            continue                   # el OCR delata filas o columnas fundidas: a la fina le faltan reglas
        solapan = [i for i, tb in enumerate(base)
                   if _cubierta_frac(tb.caja, tf.caja) > 0.5 or _cubierta_frac(tf.caja, tb.caja) > 0.5]
        if not solapan:
            ok = aj_f >= _AJUSTE_FINO_NUEVA_MIN and any(
                _cubierta_frac(tf.caja, r) > 0.5 or _cubierta_frac(r, tf.caja) > 0.5 for r in regiones or [])
        else:
            mejor_base = max(aj_base[i] for i in solapan)
            filas_base = max(base[i].n_filas for i in solapan)
            cols_base = max(base[i].n_columnas for i in solapan)
            # la fina no puede perder parte de la tabla (un logo sin regla cerrada) ni fundir otra tabla contigua
            area_f = max(1e-6, (tf.caja[2] - tf.caja[0]) * (tf.caja[3] - tf.caja[1]))
            area_b = sum((base[i].caja[2] - base[i].caja[0]) * (base[i].caja[3] - base[i].caja[1]) for i in solapan)
            cabe = (all(_cubierta_frac(base[i].caja, tf.caja) >= _FINA_CUBRE_MIN for i in solapan)
                    and area_f <= _FINA_AREA_MAX * area_b)
            ok = cabe and ((aj_f >= _AJUSTE_FINO_MIN and aj_f >= mejor_base + _AJUSTE_FINO_GANANCIA) or (
                tf.n_filas > filas_base and tf.n_columnas <= cols_base
                and aj_f >= _AJUSTE_FINO_MAS_FILAS_MIN and aj_f >= mejor_base))
        if ok:
            elegidas.append(tf)
            quitar.update(solapan)
            uso = True
    if not uso:
        return base, False
    salida = [t for i, t in enumerate(base) if i not in quitar] + elegidas
    salida.sort(key=lambda t: (t.caja[1], t.caja[0]))
    return salida, True

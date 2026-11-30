"""Geometría de las cajas antes del reconocimiento: partir en reglas verticales y ajuste vertical a la tinta.

Ambos arreglos son de forma, no de contenido (agnósticos de dominio), y nacen de la auditoría de causas raíz
(2026-10, §5.2 y §5.3): una caja que incluye la regla vertical de una celda hace que el reconocedor lea la regla como
``|``, ``[`` o ``(`` o una dos celdas en un solo renglón; una caja demasiado alta respecto del texto deja pocos frames
CTC por carácter y los asteriscos repetidos colapsan.

Tercer arreglo (texto justificado): una caja con huecos entre palabras de ~1 alto o más (justificado en columnas
angostas) se parte en ellos; el reconocedor CTC no entrena con huecos tan anchos y los lee como ``_`` o pega las
palabras (medido: bien hasta ~1.4 veces el alto de línea, roto desde ~2).

Kill-switches: ``LEGERE_PARTIR_REGLAS=0`` y ``LEGERE_AJUSTE_VERTICAL=0``. El tercero es opt-in
(``LEGERE_PARTIR_HUECOS=1``): la verificación independiente (``benchmark/justificado/RESULTADOS.md``) midió que
mejora XFUND y el texto justificado, pero empeora el Markdown de OmniDocBench (prueba), la posición en Word (las
piezas quedan como líneas sueltas) y la letra monoespaciada (su espacio normal ya supera el umbral).
"""

from __future__ import annotations
from .. import _entorno


import math
import os
import threading

import cv2
import numpy as np
from ..percentil import percentil

FRAC_REGLA = 0.85         # fracción del alto que una columna debe estar entintada para ser regla (el unclip deja a
#                           cualquier carácter muy por debajo: solo una regla cruza la caja entera)
FRAC_REGLA_CJK = 0.97     # en ideogramas, el trazo vertical de 日 中 上 cubre ~90 % del alto: solo una regla llega al 97 %
FONDO_CLARO_MAX = 0.30    # fuera de las bandas, fracción máxima de píxeles oscuros (fondo oscuro o texto invertido:
#                           los «huecos» entre letras no son reglas)
MARGEN_CORTE = 2          # px descartados a cada lado de la regla (el antialias se lee como «(» o «|»)
FACTOR_HUECO = 0.5        # hueco sin tinta (en altos del recorte) que parte una caja; un espacio normal mide ~0.3
FACTOR_MEDIANA = 2.5      # ...y el hueco típico (mediana) entre letras de la misma línea, en veces
FACTOR_UNION = 1e9        # tras el rec, las piezas separadas por menos de esto (en altos) vuelven a ser UNA línea; el defecto
#                           las une todas (con 1.0, los huecos mayores quedan como líneas propias: gana columnas, pero
#                           el p90 de posición del Word empeora de 5.4 a 17.7 pt)
ANCHO_MIN_HUECO = 5.0     # solo se parten cajas largas (>= 5 altos): una palabra suelta de pocas letras no se parte
MARGEN_HUECO = 2          # px de aire que conserva cada pieza junto al hueco
RACHA_REGLA = 0.5         # una regla tiene una racha continua de tinta de al menos esta fracción del ancho
MARGEN_TINTA = 0.15       # margen del ajuste vertical, proporcional al alto de la banda de tinta


def _activo(variable: str) -> bool:
    return os.environ.get(variable, "").strip() != "0"


def partir_reglas_activo() -> bool:
    return _activo("LEGERE_PARTIR_REGLAS")


def ajuste_vertical_activo() -> bool:
    return _activo("LEGERE_AJUSTE_VERTICAL")


def partir_huecos_activo() -> bool:
    return _entorno.booleano("LEGERE_PARTIR_HUECOS", False)


def reunir_activo() -> bool:
    """Con el partido activo, las piezas se re-unen tras el reconocedor (``LEGERE_REUNIR_HUECOS=0`` las deja sueltas)."""
    return _entorno.booleano("LEGERE_REUNIR_HUECOS", True)


def _factor_union() -> float:
    return _entorno.real("LEGERE_FACTOR_UNION", FACTOR_UNION)


def _factor_hueco() -> float:
    return _entorno.real("LEGERE_FACTOR_HUECO", FACTOR_HUECO)


def _gris(rc: np.ndarray) -> np.ndarray:
    if rc.ndim == 2:
        return rc
    return cv2.cvtColor(rc, cv2.COLOR_BGRA2GRAY if rc.shape[2] == 4 else cv2.COLOR_BGR2GRAY)


def bandas_regla(rc: np.ndarray, frac: float = FRAC_REGLA) -> list[tuple[int, int]]:
    """Columnas ``[x0, x1]`` del recorte rectificado entintadas en >= 85 % de su alto y finas (<= 0.2·alto)."""
    g = _gris(rc)
    h, w = g.shape[:2]
    if h < 12 or w < h:
        return []
    fondo = percentil(g, 90)
    tinta = percentil(g, 2)
    if fondo - tinta < 40:
        return []
    oscuro = g < (fondo + tinta) / 2.0
    y0, y1 = int(0.04 * h), max(int(math.ceil(0.96 * h)), int(0.04 * h) + 1)
    candidatas = oscuro[y0:y1].mean(axis=0) >= frac
    bandas: list[tuple[int, int]] = []
    x = 0
    while x < w:
        if candidatas[x]:
            ini = x
            while x + 1 < w and candidatas[x + 1]:
                x += 1
            if x - ini + 1 <= max(3, 0.2 * h):
                bandas.append((ini, x))
        x += 1
    if bandas:
        fuera = np.ones(w, bool)
        for a, b in bandas:
            fuera[max(0, a - 1):b + 2] = False
        oscuro_fuera = float(oscuro[:, fuera].mean()) if fuera.any() else 1.0
        if oscuro_fuera >= FONDO_CLARO_MAX:
            return []
    return bandas


def _sub_caja(caja: np.ndarray, fa: float, fb: float) -> np.ndarray:
    p0, p1, p2, p3 = caja
    return np.array([p0 + (p1 - p0) * fa, p0 + (p1 - p0) * fb,
                     p3 + (p2 - p3) * fb, p3 + (p2 - p3) * fa], dtype=np.float32)


def _regla_continua(img: np.ndarray, caja: np.ndarray, rc: np.ndarray, banda: tuple[int, int]) -> bool:
    """Una regla real sigue por encima Y por debajo de la caja; el trazo vertical de un ideograma termina dentro de ella.

    Solo para caja casi horizontal y alineada a ejes; si está inclinada no se puede mapear la banda sin warpear y se
    acepta (comportamiento anterior). Mira 4 px fuera de la caja en las columnas de la banda.
    """
    xs, ys = caja[:, 0], caja[:, 1]
    alto = float(ys.max() - ys.min())
    if abs(float(caja[0, 1] - caja[1, 1])) > 0.05 * alto:
        return True
    g = _gris(img)
    h_img, w_img = g.shape[:2]
    w = rc.shape[1]
    x0, x1 = float(xs.min()), float(xs.max())
    a = int(max(0, math.floor(x0 + banda[0] / w * (x1 - x0)) - 1))
    b = int(min(w_img, math.ceil(x0 + (banda[1] + 1) / w * (x1 - x0)) + 1))
    gr = _gris(rc)
    corte = (percentil(gr, 90) + percentil(gr, 2)) / 2.0
    arriba = g[max(0, int(ys.min()) - 4):int(ys.min()), a:b]
    abajo = g[int(math.ceil(ys.max())):min(h_img, int(math.ceil(ys.max())) + 4), a:b]
    return all(t.size > 0 and float((t < corte).any(axis=1).mean()) >= 0.5 for t in (arriba, abajo))


class MemoRecortes:
    """Recorta una sola vez por caja: ``partir_en_reglas`` ya recorta cada caja horizontal para buscar reglas, y las que
    pasan intactas se vuelven a recortar después para el reconocedor. Mismo recorte (la caja es la misma, bit a bit)."""

    def __init__(self, recortar) -> None:
        self._recortar = recortar
        self._tabla: dict[bytes, np.ndarray] = {}

    @staticmethod
    def _clave(caja) -> bytes:
        c = np.ascontiguousarray(caja)      # dtype y forma entran en la clave: dos cajas float64 distintas no colisionan en float32
        return c.dtype.str.encode() + repr(c.shape).encode() + c.tobytes()

    def __call__(self, img: np.ndarray, caja) -> np.ndarray:
        rc = self._recortar(img, caja)
        self._tabla[self._clave(caja)] = rc
        return rc

    def recortar(self, img: np.ndarray, caja) -> np.ndarray:
        rc = self._tabla.get(self._clave(caja))
        return rc if rc is not None else self._recortar(img, caja)


def partir_en_reglas(img: np.ndarray, cajas: list[np.ndarray],
                     recortar, cjk: bool = False) -> list[np.ndarray]:
    """Parte cada caja horizontal en las reglas verticales que la cruzan; descarta los tramos sin tinta.

    ``recortar(img, caja)`` es el recorte por perspectiva del reconocedor. Las cajas verticales (recorte rotado) y
    las que no tienen reglas pasan intactas; si todos los tramos se descartan se conserva la caja original.
    """
    salida: list[np.ndarray] = []
    for caja in cajas:
        caja = np.asarray(caja, dtype=np.float32).reshape(4, 2)
        ancho = max(np.linalg.norm(caja[0] - caja[1]), np.linalg.norm(caja[2] - caja[3]))
        alto = max(np.linalg.norm(caja[0] - caja[3]), np.linalg.norm(caja[1] - caja[2]))
        if alto / max(ancho, 1) >= 1.5:
            salida.append(caja)
            continue
        rc = recortar(img, caja)
        bandas = bandas_regla(rc, FRAC_REGLA_CJK if cjk else FRAC_REGLA)
        if cjk:
            bandas = [b for b in bandas if _regla_continua(img, caja, rc, b)]
        if not bandas:
            salida.append(caja)
            continue
        w, h = rc.shape[1], rc.shape[0]
        cortes, ini = [], 0
        for a, b in bandas:
            cortes.append((ini, a - 1 - MARGEN_CORTE))
            ini = b + 1 + MARGEN_CORTE
        cortes.append((ini, w - 1))
        g = _gris(rc)
        umbral = (percentil(g, 90) + percentil(g, 2)) / 2.0
        piezas = []
        for a, b in cortes:
            if b - a + 1 < 0.35 * h:                                          # sin espacio para texto
                continue
            if (g[:, a:b + 1] < umbral).sum() < 0.02 * h * (b - a + 1):       # sin tinta
                continue
            piezas.append(_sub_caja(caja, a / w, (b + 1) / w))
        salida.extend(piezas if piezas else [caja])
    return salida


def tramos_de_tinta(rc: np.ndarray, factor: float | None = None) -> list[tuple[int, int]]:
    """Tramos ``[x0, x1]`` del recorte separados por huecos sin tinta de al menos ``factor`` altos.

    Un solo tramo (o ninguno) significa que no hay hueco ancho. Los bordes vacíos no cuentan como hueco.
    """
    factor = _factor_hueco() if factor is None else factor
    g = _gris(rc)
    h, w = g.shape[:2]
    if h < 12 or w < ANCHO_MIN_HUECO * h:
        return []
    fondo = percentil(g, 90)
    tinta = percentil(g, 2)
    if fondo - tinta < 40:
        return []
    oscuro = g < (fondo + tinta) / 2.0
    if float(oscuro.mean()) > 0.5:          # fondo oscuro / texto invertido: no hay «huecos» fiables
        return []
    con_tinta = oscuro.sum(axis=0) >= max(1, int(0.04 * h))
    xs = np.flatnonzero(con_tinta)
    if len(xs) < 2:
        return []
    huecos = np.diff(xs) - 1
    huecos = huecos[huecos > 0]
    if len(huecos) == 0:
        return []
    # monoespaciadas (Courier): las «i» y «l» dejan huecos internos de ~0.5 altos del recorte ajustado; el hueco debe
    # superar también varias veces el hueco típico entre letras DE ESA LINEA
    umbral = max(factor * h, FACTOR_MEDIANA * float(np.median(huecos)))
    tramos, ini, prev = [], int(xs[0]), int(xs[0])
    for x in xs[1:]:
        x = int(x)
        if x - prev - 1 >= umbral:
            tramos.append((ini, prev))
            ini = x
        prev = x
    tramos.append((ini, prev))
    return tramos


def partir_en_huecos(cajas: list[np.ndarray], recortes: list[np.ndarray], con_grupos: bool = False):
    """Parte cada caja horizontal y su recorte en los huecos anchos entre palabras (texto justificado).

    Se llama DESPUES del ajuste vertical: las piezas son cortes del recorte ya ajustado de la linea (no se re-warpea),
    porque el ajuste sobre palabras sueltas cortas degrada la lectura (``seguimiento`` -> ``sequimiento``). Las cajas
    verticales y las que no tienen hueco ancho pasan intactas.

    ``con_grupos=True`` devuelve además, por pieza, un identificador de grupo creciente: las piezas de una misma caja
    separadas por menos de ``FACTOR_UNION`` altos comparten grupo (para ``reunir_piezas``).
    """
    cajas_o: list[np.ndarray] = []
    recortes_o: list[np.ndarray] = []
    grupos: list[int] = []
    id_grupo = -1
    for caja, rc in zip(cajas, recortes):
        caja = np.asarray(caja, dtype=np.float32).reshape(4, 2)
        ancho = max(np.linalg.norm(caja[0] - caja[1]), np.linalg.norm(caja[2] - caja[3]))
        alto = max(np.linalg.norm(caja[0] - caja[3]), np.linalg.norm(caja[1] - caja[2]))
        tramos = [] if alto / max(ancho, 1) >= 1.5 else tramos_de_tinta(rc)
        if len(tramos) < 2:
            cajas_o.append(caja)
            recortes_o.append(rc)
            id_grupo += 1
            grupos.append(id_grupo)
            continue
        w = rc.shape[1]
        h = rc.shape[0]
        union = _factor_union() * h
        fin_ant = 0
        for k, (a, b) in enumerate(tramos):
            a_pieza_ini = a
            a = 0 if k == 0 else max(0, a - MARGEN_HUECO)
            b = w - 1 if k == len(tramos) - 1 else min(w - 1, b + MARGEN_HUECO)
            cajas_o.append(_sub_caja(caja, a / w, (b + 1) / w))
            recortes_o.append(rc[:, a:b + 1])
            if k == 0 or a_pieza_ini - fin_ant >= union:
                id_grupo += 1
            grupos.append(id_grupo)
            fin_ant = tramos[k][1]
    if con_grupos:
        return cajas_o, recortes_o, grupos
    return cajas_o, recortes_o


def reunir_piezas(lineas, grupos: list[int]):
    """Vuelve a unir en UNA línea las piezas contiguas de un mismo grupo (texto con espacio, caja envolvente).

    Se parte solo para el reconocedor: el orden de lectura, el Markdown y el Word ven la misma geometría que sin
    partir. Las palabras (con sus cajas) y las posiciones de cada pieza se conservan; la confianza es la media
    ponderada por caracteres. La matriz CTC de una línea reunida se descarta (el beam ya corrió por pieza).
    """
    salida, i, n = [], 0, len(lineas)
    while i < n:
        j = i
        while j + 1 < n and grupos[j + 1] == grupos[i]:
            j += 1
        if j == i:
            salida.append(lineas[i])
        else:
            piezas = [p for p in lineas[i:j + 1] if p.texto]
            base = lineas[i]
            if not piezas:
                piezas = [base]
            cajas_p = [p.caja for p in lineas[i:j + 1]]
            nuevo = type(base)(
                texto=" ".join(p.texto for p in piezas),
                confianza=float(sum(p.confianza * max(len(p.texto), 1) for p in piezas)
                                / sum(max(len(p.texto), 1) for p in piezas)),
                caja=(min(c[0] for c in cajas_p), min(c[1] for c in cajas_p),
                      max(c[2] for c in cajas_p), max(c[3] for c in cajas_p)),
                posiciones_x=[],
                palabras=[w for p in piezas for w in p.palabras],
                ctc=None)
            # los espacios entre piezas no tienen posición propia: el punto medio con la vecina
            pos = []
            for p_k, p in enumerate(piezas):
                pos.extend(float(x) for x in p.posiciones_x)
                if p_k < len(piezas) - 1:
                    sig = piezas[p_k + 1].posiciones_x
                    ult = p.posiciones_x[-1] if len(p.posiciones_x) else p.caja[2]
                    pri = sig[0] if len(sig) else piezas[p_k + 1].caja[0]
                    pos.append((float(ult) + float(pri)) / 2.0)
            nuevo.posiciones_x = pos
            salida.append(nuevo)
        i = j + 1
    return salida


def _racha_mayor(fila: np.ndarray) -> int:
    """Longitud de la racha más larga de píxeles verdaderos de una fila (vectorizada)."""
    f = np.concatenate(([0], np.asarray(fila, dtype=bool).view(np.int8), [0]))
    d = np.diff(f)
    ini, fin = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return int((fin - ini).max()) if ini.size else 0


def regla_horizontal_continua() -> bool:
    """Una fila entintada >= 80 % solo es regla si su tinta es CONTINUA (``LEGERE_REGLA_CONTINUA=0`` restaura el
    criterio anterior: toda fila con >= 80 % cuenta). Texto en negrita y borroso llega al 80 % en la altura de las
    minúsculas y partía la banda de tinta: el recorte perdía las letras altas y las colas."""
    return _entorno.booleano("LEGERE_REGLA_CONTINUA", True)


def _es_tachado(perfil: np.ndarray, cont: np.ndarray, h: int) -> np.ndarray:
    """Filas continuas que cruzan la zona media del texto: hay tinta de texto pegada ARRIBA y ABAJO del grupo de filas
    continuas (una regla de borde tiene tinta solo de un lado)."""
    res = np.zeros(h, bool)
    texto = (perfil < 0.8) & (perfil >= 0.25 * max(float(perfil[~cont].max()) if (~cont).any() else 0.0, 1e-9))
    g = max(2, int(round(0.08 * h)))
    y = 0
    while y < h:
        if cont[y]:
            ini = y
            while y + 1 < h and cont[y + 1]:
                y += 1
            fin = y
            arriba = texto[max(0, ini - g):ini].any()
            abajo = texto[fin + 1:fin + 1 + g].any()
            if arriba and abajo:
                res[ini:fin + 1] = True
        y += 1
    return res


def ajustar_vertical(rc: np.ndarray, margen: float = MARGEN_TINTA) -> np.ndarray:
    """Recorta las filas sobrantes: banda de tinta principal más un margen proporcional a su alto.

    Normaliza la razón alto-del-texto / alto-de-la-caja que el detector deja variable (más alta a menor DPI de
    detección). Las columnas-regla no cuentan como tinta, las filas-regla (reglas horizontales de tabla, >= 80 % del
    ancho entintado) separan bandas, y solo recorta si la banda elegida contiene el centro de la caja.

    Regla continua (``LEGERE_REGLA_CONTINUA=0`` la apaga): solo es regla la fila cuya tinta es continua (>= mitad del ancho),
    más el halo borroso pegado a ella; una fila continua con texto arriba Y abajo es tachado y no se anula.
    """
    g = _gris(rc)
    h, w = g.shape[:2]
    if h < 16 or w < h:
        return rc
    if regla_horizontal_continua() and fondo_oscuro(rc, g)[0]:
        g = 255 - g          # letra clara sobre banda oscura: el perfil de tinta se calcula invertido (sale el recorte original)
    fondo, tinta = percentil(g, 90), percentil(g, 2)
    if fondo - tinta < 40:
        return rc
    osc = g < (fondo + tinta) / 2.0
    no_regla = osc.mean(axis=0) < 0.85
    if not no_regla.any():
        return rc
    perfil = osc[:, no_regla].mean(axis=1)
    filas = np.flatnonzero(perfil >= 0.8)
    if not regla_horizontal_continua():
        perfil[filas] = 0.0
    else:
        cont = np.zeros(h, bool)
        for y in filas:
            cont[y] = _racha_mayor(osc[y]) >= RACHA_REGLA * w
        anular = cont.copy()
        if cont.any():
            anular &= ~_es_tachado(perfil, cont, h)          # tachado: la raya cruza el texto, no es borde
            d = max(1, int(round(0.05 * h)))                 # halo borroso pegado a una regla verdadera
            cerca = np.convolve(anular.astype(np.int8), np.ones(2 * d + 1, np.int8), mode="same") > 0
            anular |= (perfil >= 0.8) & cerca
        perfil[anular] = 0.0
    nucleo = perfil >= 0.25 * perfil.max()
    bandas, y = [], 0
    while y < h:
        if nucleo[y]:
            ini = y
            while y + 1 < h and nucleo[y + 1]:
                y += 1
            bandas.append((ini, y, float(perfil[ini:y + 1].sum())))
        y += 1
    a, b, _ = max(bandas, key=lambda t: t[2])
    while a > 0 and perfil[a - 1] > 0.01:
        a -= 1
    while b < h - 1 and perfil[b + 1] > 0.01:
        b += 1
    if not (a <= h / 2.0 <= b + 1):
        return rc
    m = int(round(margen * (b - a + 1)))
    y0, y1 = max(0, a - m), min(h, b + 1 + m)
    if y1 - y0 >= 0.9 * h:
        return rc
    return rc[y0:y1]


# --- Polaridad: texto claro sobre fondo oscuro ------------------------------------------------------------------------
CONTRASTE_MIN_POLARIDAD = 40    # diferencia mínima de luminancia entre las dos clases de Otsu para hablar de «tinta»
MARGEN_DUDOSA = 25.0            # |mediana del borde − umbral de Otsu| bajo esto = polaridad dudosa (modo «ambas»)
ESTADISTICA_POLARIDAD = {"leidas": 0, "invertidas": 0, "dudosas": 0}
CERROJO_POLARIDAD = threading.Lock()     # el `+=` desde hilos no es atómico


def modo_invertido() -> str:
    """``LEGERE_INVERTIDO``: sin fijar o ``0`` = apagado (defecto); ``1`` invierte los renglones de fondo oscuro antes del
    reconocedor; ``2`` lee las dos polaridades de los dudosos y se queda con la de mayor confianza; ``3`` lee las dos
    en TODOS los oscuros. Medido (benchmark/invertido): el reconocedor ya lee bien la letra clara, así que no gana."""
    v = os.environ.get("LEGERE_INVERTIDO", "").strip().lower()
    return {"1": "auto", "2": "dudosas", "3": "ambas"}.get(v, "off")


def _histograma(g: np.ndarray) -> np.ndarray:
    return cv2.calcHist([g], [0], None, [256], [0, 256]).ravel().astype(np.float64)


def _mediana_hist(hist: np.ndarray, n: int) -> float:
    """Mediana exacta (la de ``np.median``: promedio de los dos centrales si ``n`` es par) desde el histograma de uint8."""
    acum = np.cumsum(hist)
    a = int(np.searchsorted(acum, (n - 1) // 2, side="right"))
    b = int(np.searchsorted(acum, n // 2, side="right"))
    return (a + b) / 2.0


def medida_polaridad(rc: np.ndarray, g: np.ndarray | None = None) -> tuple[float, float, float, float]:
    """``(mediana del borde, umbral de Otsu, contraste entre clases, fracción oscura)`` en luminancia.

    Luminancia y no un solo canal: una cabecera azul o roja con letra blanca también es «fondo oscuro». Todo sale de
    histogramas (corre en cada recorte con la regla continua): mismos valores que con máscaras y ``np.median``."""
    g = _gris(rc) if g is None else g
    h, w = g.shape[:2]
    if h < 6 or w < 6:
        return 255.0, 0.0, 0.0, 0.0
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ti, n = int(t), g.size
    hist = _histograma(g)
    n_osc = int(hist[:ti + 1].sum())
    if n_osc in (0, n):
        return float(np.median(g)), float(t), 0.0, n_osc / n
    v = np.arange(256, dtype=np.float64)
    s_osc, s_tot = float(hist[:ti + 1] @ v[:ti + 1]), float(hist @ v)
    contraste = (s_tot - s_osc) / (n - n_osc) - s_osc / n_osc
    b = max(1, h // 8)
    borde = np.concatenate([g[:b].ravel(), g[-b:].ravel(), g[:, :b].ravel(), g[:, -b:].ravel()])
    return _mediana_hist(_histograma(borde), borde.size), float(t), contraste, n_osc / n


def fondo_oscuro(rc: np.ndarray, g: np.ndarray | None = None) -> tuple[bool, bool]:
    """``(oscuro, dudoso)``: el borde es más oscuro que el umbral de Otsu; dudoso si está a menos de ``MARGEN_DUDOSA``."""
    m, t, contraste, frac_oscura = medida_polaridad(rc, g)
    if contraste < CONTRASTE_MIN_POLARIDAD or frac_oscura < 0.5:      # un fondo oscuro es la MAYORÍA del recorte
        return False, False
    return m < t, abs(t - m) <= MARGEN_DUDOSA


def invertir(rc: np.ndarray) -> np.ndarray:
    return 255 - rc if rc.dtype == np.uint8 else (255 - rc.astype(np.int16)).clip(0, 255).astype(rc.dtype)


def normalizar_polaridad(rc: np.ndarray) -> np.ndarray:
    """El recorte con tinta oscura sobre fondo claro: si el fondo es oscuro (letra clara) se invierte."""
    return invertir(rc) if fondo_oscuro(rc)[0] else rc

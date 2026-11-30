"""Geometria de la escalada por REGIONES (api._pagina_ocr §9, modo ``regiones``).

La escalada de pagina entera repite todo con el detector grande. Medido (benchmark/fase0/
RESULTADOS-escalada2-oct21.md, E0) que la ganancia sale de lineas que el detector pequeno cortó o fundió
mal, no de leer mejor la misma linea; por eso solo se repite lo que rodea a las lineas dudosas.

Todo aqui es geometria pura (cajas ``(x0, y0, x1, y1)`` en px de la imagen corregida), sin ONNX.
"""
from __future__ import annotations

from collections.abc import Sequence

Caja = tuple[float, float, float, float]


def _toca(a: Caja, b: Caja) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _dentro(a: Caja, b: Caja) -> bool:
    """``a`` esta contenida en ``b``."""
    return a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3]


def _union(a: Caja, b: Caja) -> Caja:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def altura_mediana(cajas: Sequence[Caja]) -> float:
    alturas = sorted(c[3] - c[1] for c in cajas if c[3] > c[1])
    return alturas[len(alturas) // 2] if alturas else 0.0


def regiones_de_lineas(cajas_todas: Sequence[Caja], indices_malos: Sequence[int], ancho: int, alto: int, *,
                       margen_v: float = 1.0, margen_h: float = 1.0, minimo: int = 192,
                       extra: Sequence[Caja] = ()) -> list[Caja]:
    """Rectangulos que cubren las lineas ``indices_malos`` y su vecindario.

    Cada linea mala se amplia ``margen_v`` y ``margen_h`` veces la altura mediana de linea; los rectangulos que
    se tocan se funden y se amplian hasta contener ENTERA toda linea que cortan (asi ninguna linea queda partida
    por el borde del recorte: o esta dentro, y se reemplaza, o fuera, y se conserva). ``extra`` son cajas malas que no son lineas (p. ej. tinta sin caja). Un rectangulo menor que
    ``minimo`` px por lado se agranda al centro antes de fundir. Devuelve rectangulos ENTEROS sin tocarse entre si.
    """
    if not indices_malos and not extra:
        return []
    h = altura_mediana(cajas_todas) or 20.0
    mv, mh = margen_v * h, margen_h * h
    regs: list[Caja] = []
    for x0, y0, x1, y1 in [cajas_todas[i] for i in indices_malos] + list(extra):
        x0, y0, x1, y1 = max(0.0, x0 - mh), max(0.0, y0 - mv), min(float(ancho), x1 + mh), min(float(alto), y1 + mv)
        if x1 - x0 < minimo:
            c = (x0 + x1) / 2
            x0, x1 = max(0.0, c - minimo / 2), min(float(ancho), c + minimo / 2)
        if y1 - y0 < minimo:
            c = (y0 + y1) / 2
            y0, y1 = max(0.0, c - minimo / 2), min(float(alto), c + minimo / 2)
        regs.append((x0, y0, x1, y1))
    cambio = True
    while cambio:
        cambio = False
        # 1) funde los que se tocan
        fundidos: list[Caja] = []
        for r in regs:
            for k, f in enumerate(fundidos):
                if _toca(r, f):
                    fundidos[k] = _union(r, f)
                    cambio = True
                    break
            else:
                fundidos.append(r)
        regs = fundidos
        # 2) incluye enteras las lineas cortadas por el borde
        for k, r in enumerate(regs):
            for c in cajas_todas:
                if _toca(c, r) and not _dentro(c, r):
                    r = _union(r, c)
                    cambio = True
            regs[k] = r
    return regs


def fraccion_area(regiones: Sequence[Caja], ancho: int, alto: int) -> float:
    """Fraccion de la pagina que cubren las regiones (se asume que no se solapan)."""
    return sum((r[2] - r[0]) * (r[3] - r[1]) for r in regiones) / max(1.0, float(ancho * alto))


def indices_dentro(cajas: Sequence[Caja], region: Caja) -> list[int]:
    """Indices de las cajas cuyo centro cae dentro de la region."""
    out = []
    for i, c in enumerate(cajas):
        cx, cy = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
        if region[0] <= cx <= region[2] and region[1] <= cy <= region[3]:
            out.append(i)
    return out


def lineas_solapadas(cajas: Sequence[Caja], umbral: float = 0.25) -> list[int]:
    """Indices de las lineas cuya caja se solapa con otra mas de ``umbral`` del area de la menor.

    Dos cajas de linea que se pisan son la huella de un detector confundido (texto inclinado o curvo, lineas
    fundidas): suelen salir con confianza alta y por eso no las delata el filtro de dudosas.
    """
    orden = sorted(range(len(cajas)), key=lambda i: cajas[i][1])
    malas: set[int] = set()
    for pos, i in enumerate(orden):
        a = cajas[i]
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        for j in orden[pos + 1:]:
            b = cajas[j]
            if b[1] >= a[3]:
                break
            ix = min(a[2], b[2]) - max(a[0], b[0])
            iy = min(a[3], b[3]) - max(a[1], b[1])
            if ix <= 0 or iy <= 0:
                continue
            menor = min(area_a, (b[2] - b[0]) * (b[3] - b[1]))
            if menor > 0 and ix * iy / menor > umbral:
                malas.update((i, j))
    return sorted(malas)


def tinta_sin_caja(img_bgr, cajas: Sequence[Caja], h_med: float, *, lado: int = 1000
                   ) -> tuple[list[Caja], float, float]:
    """Manchas de tinta que ninguna caja cubre: ``(cajas de las manchas, fraccion de tinta sin cubrir,
    fraccion de tinta sin cubrir que tiene forma de renglon de texto)``.

    «Forma de renglon»: mancha de altura entre 0.5 y 3 alturas de linea y al menos el doble de ancha que alta
    (descarta logos, fotos, sellos y reglas finas).

    Trabaja sobre una copia reducida (lado mayor ``lado``). Tinta = oscuro frente al fondo local; se descartan
    motas menores que media letra y se unen horizontalmente las letras vecinas. Pensado como PROPUESTA de
    regiones a repetir: no decide nada por si solo.
    """
    import cv2
    import numpy as np

    img = np.asarray(img_bgr)
    alto, ancho = img.shape[:2]
    f = min(1.0, lado / max(alto, ancho, 1))
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if f < 1.0:
        gris = cv2.resize(gris, (max(1, int(ancho * f)), max(1, int(alto * f))), interpolation=cv2.INTER_AREA)
    k = max(3, int(h_med * f) | 1)
    fondo = cv2.morphologyEx(gris, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    dif = cv2.subtract(fondo, gris)
    _, tinta = cv2.threshold(dif, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if tinta.sum() == 0:
        return [], 0.0, 0.0
    total = float(np.count_nonzero(tinta))
    cubierta = np.zeros_like(tinta)
    pad = max(1, int(0.15 * h_med * f))
    for x0, y0, x1, y1 in cajas:
        cubierta[max(0, int(y0 * f) - pad):int(y1 * f) + pad + 1, max(0, int(x0 * f) - pad):int(x1 * f) + pad + 1] = 255
    huerfana = cv2.bitwise_and(tinta, cv2.bitwise_not(cubierta))
    frac = float(np.count_nonzero(huerfana)) / total
    ancho_junta = max(3, int(1.2 * h_med * f))
    huerfana = cv2.morphologyEx(huerfana, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (ancho_junta, max(1, int(0.3 * h_med * f)))))
    n, _, stats, _ = cv2.connectedComponentsWithStats(huerfana, connectivity=8)
    minimo = max(2.0, 0.5 * h_med * f)
    out: list[Caja] = []
    px_texto = 0
    hr = max(1.0, h_med * f)
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if h >= minimo and w >= minimo and area >= minimo * minimo * 0.5:
            out.append((x / f, y / f, (x + w) / f, (y + h) / f))
            if 0.5 * hr <= h <= 3.0 * hr and w >= 2 * h:
                px_texto += int(np.count_nonzero(huerfana[y:y + h, x:x + w]))
    return out, frac, px_texto / total

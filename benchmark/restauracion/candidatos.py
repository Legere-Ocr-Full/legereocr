"""Registro de candidatos de restauración (imagen BGR uint8 -> imagen BGR uint8)."""
from __future__ import annotations

_REG = {"base": None}


def registrar(nombre):
    def deco(f):
        _REG[nombre] = f
        return f
    return deco


def obtener(nombre):
    if nombre not in _REG:
        raise SystemExit(f"candidato desconocido: {nombre} (hay: {sorted(_REG)})")
    return _REG[nombre]


# ---------------------------------------------------------------------------------------------------
# alabeo_x: inclinación de línea que varía con X (pliegues verticales). Clásico, numpy/cv2.
import cv2
import numpy as np

_ANGULOS = np.arange(-14.0, 14.01, 0.5)


def _tinta(gris):
    g = cv2.GaussianBlur(gris, (0, 0), 1.0)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return bw


def perfil_pendiente(img, ancho_trabajo=1100, franja=0.07, min_tinta=0.004):
    """Ángulo local (grados) por columna de trabajo: (xs, theta) con theta NaN donde no hay base."""
    gris = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gris.shape
    f = ancho_trabajo / w
    chico = cv2.resize(gris, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    bw = _tinta(chico).astype(np.float32) / 255.0
    H, W = bw.shape
    fw = max(24, int(W * franja)); paso = fw // 2
    centros, thetas, pesos = [], [], []
    for x0 in range(0, W - fw + 1, paso):
        tira = bw[:, x0:x0 + fw]
        tinta = float(tira.mean())
        centros.append((x0 + fw / 2) / f)
        if tinta < min_tinta:
            thetas.append(np.nan); pesos.append(0.0); continue
        mejor, mejor_s = 0.0, -1.0
        for ang in _ANGULOS:
            s = np.tan(np.radians(ang))
            # cizalla vertical: y' = y + (x - xc)·s
            M = np.float32([[1, 0, 0], [s, 1, -s * fw / 2]])
            t = cv2.warpAffine(tira, M, (fw, H), flags=cv2.INTER_LINEAR)
            p = t.sum(1)
            sc = float((p * p).sum())
            if sc > mejor_s:
                mejor_s, mejor = sc, ang
        thetas.append(mejor); pesos.append(tinta)
    return np.array(centros), np.array(thetas), np.array(pesos)


def _suavizar(theta):
    t = theta.copy()
    ok = ~np.isnan(t)
    if ok.sum() < 3:
        return None
    idx = np.arange(len(t))
    t[~ok] = np.interp(idx[~ok], idx[ok], t[ok])
    med = np.array([np.median(t[max(0, i - 2):i + 3]) for i in range(len(t))])
    return cv2.GaussianBlur(med.reshape(1, -1), (0, 0), 1.0).ravel()


@registrar("alabeo_x")
def alabeo_x(img, umbral_grados=1.2):
    h, w = img.shape[:2]
    xs, th, pe = perfil_pendiente(img)
    s = _suavizar(th)
    if s is None:
        return img
    ref = float(np.median(s))
    dev = s - ref
    if float(np.abs(dev).max()) < umbral_grados:
        return img                              # sin variación local: página intacta
    # pendiente(x) → desplazamiento vertical acumulado, por columna de la imagen original
    colx = np.arange(w, dtype=np.float32)
    pend = np.interp(colx, xs, np.tan(np.radians(dev))).astype(np.float32)
    c = np.cumsum(pend)
    c -= c[w // 2]                                # el centro no se mueve
    # dst(x, y) = src(x, y + c(x)) endereza líneas; margen vertical para no recortar
    m = int(np.ceil(np.abs(c).max())) + 2
    pad = cv2.copyMakeBorder(img, m, m, 0, 0, cv2.BORDER_CONSTANT,
                             value=(255,) * (3 if img.ndim == 3 else 1) if img.ndim == 3 else 255)
    H2 = pad.shape[0]
    mapx = np.tile(colx, (H2, 1))
    mapy = (np.arange(H2, dtype=np.float32)[:, None] + c[None, :]).astype(np.float32)
    return cv2.remap(pad, mapx, mapy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def campo_pendiente(img, ancho_trabajo=1100, cw=0.07, ch=0.10, min_tinta=0.006):
    """Pendiente local (grados) en una rejilla (filas × columnas) y los centros de celda en px originales."""
    gris = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gris.shape
    f = ancho_trabajo / w
    chico = cv2.resize(gris, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    bw = _tinta(chico).astype(np.float32) / 255.0
    H, W = bw.shape
    fw, fh = max(24, int(W * cw)), max(48, int(H * ch))
    pw, ph = fw // 2, fh // 2
    xs0 = list(range(0, W - fw + 1, pw)); ys0 = list(range(0, H - fh + 1, ph))
    ang = np.full((len(ys0), len(xs0)), np.nan, np.float32)
    for j, y0 in enumerate(ys0):
        for i, x0 in enumerate(xs0):
            cel = bw[y0:y0 + fh, x0:x0 + fw]
            if cel.mean() < min_tinta:
                continue
            mejor, ms = 0.0, -1.0
            for a in _ANGULOS:
                s = np.tan(np.radians(a))
                M = np.float32([[1, 0, 0], [s, 1, -s * fw / 2]])
                p = cv2.warpAffine(cel, M, (fw, fh), flags=cv2.INTER_LINEAR).sum(1)
                sc = float((p * p).sum())
                if sc > ms:
                    ms, mejor = sc, a
            ang[j, i] = mejor
    cx = (np.array(xs0) + fw / 2) / f; cy = (np.array(ys0) + fh / 2) / f
    return cx, cy, ang


def _rellenar_2d(ang):
    ok = ~np.isnan(ang)
    if ok.sum() < 6:
        return None
    ref = float(np.median(ang[ok]))
    a = np.where(ok, ang, ref).astype(np.float32)
    # celdas atípicas aisladas (estimador ruidoso): mediana 3×3 solo donde hay base
    med = cv2.medianBlur(a, 3) if min(a.shape) >= 3 else a
    a = np.where(ok, med, a)
    return cv2.GaussianBlur(a, (0, 0), 0.8), ref


@registrar("alabeo_2d")
def alabeo_2d(img, umbral_grados=1.5):
    h, w = img.shape[:2]
    cx, cy, ang = campo_pendiente(img)
    r = _rellenar_2d(ang)
    if r is None:
        return img
    a, ref = r
    dev = a - ref
    if float(np.abs(dev).max()) < umbral_grados:
        return img
    # rejilla → campo denso (1/8 de resolución) y pendiente acumulada a lo largo de x
    gw, gh = max(2, w // 8), max(2, h // 8)
    xs = (np.arange(gw) * 8.0 + 4); ys = (np.arange(gh) * 8.0 + 4)
    s_small = np.tan(np.radians(cv2.resize(dev.astype(np.float32), (len(cx), len(cy)), interpolation=cv2.INTER_LINEAR)))
    # interpolación bilineal sobre los centros (fuera de ellos, valor del borde)
    ix = np.interp(xs, cx, np.arange(len(cx))); iy = np.interp(ys, cy, np.arange(len(cy)))
    mapa = cv2.remap(s_small.astype(np.float32), np.tile(ix.astype(np.float32), (gh, 1)),
                     np.tile(iy.astype(np.float32)[:, None], (1, gw)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    c_small = np.cumsum(mapa, axis=1) * 8.0
    c_small -= c_small[:, gw // 2:gw // 2 + 1]
    m = int(np.ceil(np.abs(c_small).max())) + 2
    c = cv2.resize(c_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    pad = cv2.copyMakeBorder(img, m, m, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cpad = cv2.copyMakeBorder(c, m, m, 0, 0, cv2.BORDER_REPLICATE)
    H2 = pad.shape[0]
    mapx = np.tile(np.arange(w, dtype=np.float32), (H2, 1))
    mapy = np.arange(H2, dtype=np.float32)[:, None] + cpad
    return cv2.remap(pad, mapx, mapy.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

"""Variantes de lectura del arco (laboratorio). Cada una: ``fn(img_bgr, cand, motores, verdad) -> [(texto, conf, zona)]``.

Nombres que empiezan por ``o`` reciben la geometría de la VERDAD (oráculo). ``verdad`` solo la usan las variantes
``o_*`` que piden más de la geometría (radio interior, tramo del arco)."""
from __future__ import annotations

import math

import cv2
import numpy as np

from legereocr import sellos as S


def base(img, c, motores, v):
    r = S.leer_sello(img, c, motores)
    return [(l["texto"], l["confianza"], l["zona"]) for l in r["lineas"]]


def arco_base(img, c, motores):
    disco, R, cc, A = preparar(img, c)
    r_int = S._radio_anillo_interior(disco[..., 0], R)
    return [(l.texto, l.conf, "arco") for l in S._leer_anillo(disco, R, r_int, motores)]


def tinta_aislada2(img, pct_ref=90, suave=0.7, gamma=1.0, k_ref=0.6):
    """Aislado por PROYECCION cromática: la absorción por canal (papel - pixel) se proyecta sobre la dirección de croma de
    la tinta del sello (estimada con sus pixeles más cromáticos); el texto negro absorbe igual en los tres canales y
    proyecta ~0, el sello desvaído proyecta poco pero distinto de 0 y se normaliza por su propio nivel."""
    f = img.astype(np.float32)
    papel = np.percentile(f.reshape(-1, 3), 92, axis=0)
    delta = np.maximum(100.0 * np.log((papel[None, None, :] + 8.0) / (f + 8.0)), 0)      # densidad óptica: el negro absorbe igual en los 3 canales aunque el papel sea crema
    cro = delta - delta.mean(axis=2, keepdims=True)
    mag = np.linalg.norm(cro, axis=2)
    if (mag > 8).sum() < 40:
        return S.tinta_aislada(img, True)
    umbral = np.percentile(mag, 97)
    vec = np.median(cro[mag >= umbral], axis=0)
    n = float(np.linalg.norm(vec))
    if n < 1e-3:
        return S.tinta_aislada(img, True)
    u = vec / n
    sc = np.maximum((cro * u[None, None, :]).sum(axis=2), 0)
    sc = cv2.GaussianBlur(sc, (0, 0), suave) if suave else sc
    act = sc[sc > 3.0]
    ref = float(np.percentile(act, pct_ref)) if act.size > 50 else float(sc.max() + 1e-3)
    tinta = np.clip(sc / max(k_ref * ref, 6.0), 0, 1) ** gamma
    out = (255 * (1 - tinta)).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def tinta_aislada3(img, k_gate=0.35, dil=3, k_dark=1.0):
    """Como ``tinta_aislada2`` pero el detalle sale de la LUMINANCIA (el croma del JPEG está submuestreado) y la
    proyección cromática solo abre la compuerta: letras nítidas, sin texto negro, también con tinta desvaída."""
    f = img.astype(np.float32)
    papel = np.percentile(f.reshape(-1, 3), 92, axis=0)
    delta = np.maximum(100.0 * np.log((papel[None, None, :] + 8.0) / (f + 8.0)), 0)      # densidad óptica: el negro absorbe igual en los 3 canales aunque el papel sea crema
    cro = delta - delta.mean(axis=2, keepdims=True)
    mag = np.linalg.norm(cro, axis=2)
    if (mag > 8).sum() < 40:
        return S.tinta_aislada(img, True)
    vec = np.median(cro[mag >= np.percentile(mag, 97)], axis=0)
    n = float(np.linalg.norm(vec))
    if n < 1e-3:
        return S.tinta_aislada(img, True)
    sc = np.maximum((cro * (vec / n)[None, None, :]).sum(axis=2), 0)
    sc = cv2.GaussianBlur(sc, (0, 0), 1.0)
    act = sc[sc > 3.0]
    ref = float(np.percentile(act, 90)) if act.size > 50 else float(sc.max() + 1e-3)
    gate = (sc >= max(k_gate * ref, 4.0)).astype(np.uint8)
    if dil > 1:
        gate = cv2.dilate(gate, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil, dil)))
    gate = cv2.GaussianBlur(gate.astype(np.float32), (0, 0), 0.8)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    oscuro = np.clip((float(np.percentile(g, 92)) - g), 0, None)
    in_gate = oscuro[gate > 0.5]
    dref = float(np.percentile(in_gate, 90)) if in_gate.size > 50 else 60.0
    tinta = np.clip(oscuro / max(k_dark * dref, 10.0), 0, 1) * gate
    return cv2.cvtColor((255 * (1 - tinta)).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def preparar(img, c, iso_modo="iso"):
    """Mismo recorte y aislado de ``leer_sello``; devuelve (disco, R, cc, A) con A la afín imagen->disco (2x2, desplazada)."""
    x0, y0, x1, y1 = c.caja
    m = int(0.08 * max(x1 - x0, y1 - y0))
    H, W = img.shape[:2]
    ox, oy = max(0, x0 - m), max(0, y0 - m)
    roi = img[oy:min(H, y1 + m), ox:min(W, x1 + m)]
    if iso_modo.startswith("iso2") and c.color:
        pr = [float(t) for t in iso_modo.split(":")[1:]]
        iso = tinta_aislada2(roi, k_ref=pr[0], suave=pr[1], gamma=pr[2]) if pr else tinta_aislada2(roi)
    elif iso_modo.startswith("iso3") and c.color:
        kg = float(iso_modo.split(":")[1]) if ":" in iso_modo else 0.35
        iso = tinta_aislada3(roi, k_gate=kg)
    else:
        iso = S.tinta_aislada(roi, c.color) if iso_modo in ("iso", "iso2") else roi
    ang = c.angulo if c.forma == "ovalado" else 0.0
    ejes = c.ejes if c.forma == "ovalado" else (max(c.ejes),) * 2
    cc = S.Candidato(c.forma, c.caja, (c.centro[0] - ox, c.centro[1] - oy), ejes, ang, c.color)
    R = max(int(round(max(ejes))), 24)
    th = math.radians(ang)
    A = np.diag([R / ejes[0], R / ejes[1]]) @ np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    global ULTIMA_VALIDA
    t = np.array([R, R]) - A @ np.array(cc.centro)
    ULTIMA_VALIDA = cv2.warpAffine(np.ones(iso.shape[:2], np.float32), np.hstack([A, t[:, None]]).astype(np.float32), (2 * R, 2 * R),
                                   flags=cv2.INTER_LINEAR, borderValue=0)
    return S._disco(iso, cc, R), R, cc, A


def compas_verdad(v, c, A):
    """Ángulo de brújula (horario desde arriba, grados) en el DISCO del punto «arriba» del sello de la verdad."""
    g = math.radians(v["giro"])
    a, b = v["geom"]["ejes"]
    x, y = 0.0, -b
    xr, yr = x * math.cos(g) + y * math.sin(g), -x * math.sin(g) + y * math.cos(g)
    vx, vy = A @ np.array([xr, yr])
    return math.degrees(math.atan2(vx, -vy))


def desenrollar(disco, R, r_ext, r_int, th0, th1, alto_px=64, bordes=cv2.BORDER_CONSTANT):
    """Tira del anillo r_int..r_ext (en unidades de R) entre las brújulas th0..th1 (grados, horario), borde exterior arriba."""
    ancho = max(8, int(round(math.radians(th1 - th0) * 0.5 * (r_ext + r_int) * R * (alto_px / max((r_ext - r_int) * R, 1)))))
    t = np.linspace(th0, th1, ancho, dtype=np.float32) * math.pi / 180
    r = np.linspace(r_ext, r_int, alto_px, dtype=np.float32) * R
    TT, RR = np.meshgrid(t, r)
    mx = (R + RR * np.sin(TT)).astype(np.float32)
    my = (R - RR * np.cos(TT)).astype(np.float32)
    return cv2.remap(disco, mx, my, cv2.INTER_CUBIC, borderMode=bordes, borderValue=(255, 255, 255))


def leer_tira(tira, motores, giro180=False, realce=None):
    t = np.ascontiguousarray(tira[::-1, ::-1]) if giro180 else tira
    t = _realzar(t, realce)
    m = int(0.2 * t.shape[0])
    t = cv2.copyMakeBorder(t, m, m, m, m, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    caja = np.array([[0, 0], [t.shape[1], 0], [t.shape[1], t.shape[0]], [0, t.shape[0]]], np.float32)
    r = motores[1].reconocer(t, [caja], recortes=[t])[0]
    return r.texto.strip(), float(r.confianza)


def o_seg(img, c, motores, v, realce=None, alto=64, iso="iso", rot_centro=False):
    """Oráculo de geometría Y segmentación: cada arco se desenrolla exacto (centro, radios, tramo) y se lee de una vez."""
    disco, R, cc, A = preparar(img, c, iso)
    out = []
    base_c = compas_verdad(v, c, A)
    rint = v["r_int_rel"]
    anillos = v.get("anillos") or []
    if not anillos:
        anillos = [{"r_rel": v["r_banda_rel"], "centro_deg": 0.0, "span": v["span_sup"], "abajo": False, "ext": 0.93}]
        if v.get("arco_inf"):
            anillos.append({"r_rel": v["r_banda_rel"], "centro_deg": 180.0, "span": v["span_inf"], "abajo": True, "ext": 0.93})
    for an in anillos:
        medio, semi = an["r_rel"], an.get("semi")
        if semi is None:
            semi = (0.93 - rint) / 2 if an["r_rel"] > (rint + 0.93) / 2 - 0.02 else (an["r_rel"] - rint)
        th = base_c + an["centro_deg"]
        tira = desenrollar(disco, R, min(medio + semi, 0.99), max(medio - semi, 0.05), th - an["span"] / 2 - 4, th + an["span"] / 2 + 4, alto_px=alto)
        t, cf = leer_tira(tira, motores, giro180=an["abajo"], realce=realce)
        if t:
            out.append((t, cf, "arco"))
    out += centro_rot(disco, R, rint, motores, base_c if rot_centro else 0.0, 160.0, realce=realce)
    return out


def _realzar(ce, modo):
    if modo == "clahe":
        g = cv2.cvtColor(ce, cv2.COLOR_BGR2GRAY)
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    if modo == "norm":                      # estira el contraste al rango real de la tinta (sello desvaído)
        g = cv2.cvtColor(ce, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lo, hi = np.percentile(g, 1), np.percentile(g, 97)
        g = np.clip((g - lo) / max(hi - lo, 20.0), 0, 1) * 255
        return cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if modo == "gris":
        return cv2.cvtColor(cv2.cvtColor(ce, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return ce


def centro_rot(disco, R, rint, motores, rot=0.0, px=100.0, rel=0.97, realce=None):
    """Centro del sello girado ``rot`` grados (antihorario visual) y escalado a ``px`` de radio; se lee a 0/180."""
    if rot:
        disco = cv2.warpAffine(disco, cv2.getRotationMatrix2D((R, R), rot, 1.0), (2 * R, 2 * R), flags=cv2.INTER_CUBIC,
                               borderValue=(255, 255, 255))
    rc = int(rint * R * rel)
    centro = disco[R - rc:R + rc, R - rc:R + rc]
    escala = max(1.0, px / max(rc, 1))
    if escala > 1:
        centro = cv2.resize(centro, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC)
    centro = _realzar(centro, realce)
    return [(l.texto, l.conf, "centro") for l in S._leer_recto(centro, motores, "centro")]


def _rot_verdad(v, c, A):
    return compas_verdad(v, c, A)


def o_rot(px=100.0, iso="iso", realce=None, arco=False):
    def f(img, c, motores, v):
        disco, R, cc, A = preparar(img, c, iso)
        a = arco_base(img, c, motores) if arco else []
        return a + centro_rot(disco, R, v["r_int_rel"], motores, _rot_verdad(v, c, A), px, realce=realce)
    return f


def estimar_giro_centro(disco, R, rint, paso=3.0):
    """Giro (grados, antihorario visual, en [-90, 90)) que deja horizontales las líneas del centro: máxima varianza del
    perfil de filas de la tinta, en un disco algo menor que el anillo interior."""
    rc = int(rint * R * 0.97)
    ce = cv2.cvtColor(disco[R - rc:R + rc, R - rc:R + rc], cv2.COLOR_BGR2GRAY)
    n = ce.shape[0]
    yy, xx = np.mgrid[:n, :n]
    dentro = ((xx - n / 2) ** 2 + (yy - n / 2) ** 2) < (0.86 * n / 2) ** 2
    tinta = ((ce < 140) & dentro).astype(np.float32)
    if tinta.sum() < 20:
        return 0.0

    def puntaje(a):
        M = cv2.getRotationMatrix2D((n / 2, n / 2), a, 1.0)
        r = cv2.warpAffine(tinta, M, (n, n), flags=cv2.INTER_LINEAR)
        return float(np.var(r.sum(axis=1)))
    mejor = max(np.arange(-90, 90, paso), key=puntaje)
    fino = max(np.arange(mejor - paso, mejor + paso + 0.1, 1.0), key=puntaje)
    return float((fino + 90) % 180 - 90)


def x_rot_proj(px=100.0):
    def f(img, c, motores, v):
        disco, R, cc, A = preparar(img, c)
        arco = arco_base(img, c, motores)
        r_int = S._radio_anillo_interior(disco[..., 0], R) or 0.5
        return arco + centro_rot(disco, R, r_int, motores, estimar_giro_centro(disco, R, r_int), px)
    return f


ULTIMA_VALIDA = None


def estimar_anillos(disco, R, umbral=0.5, sep=0.045, valida=None):
    """Radios relativos (de fuera adentro) de las líneas de anillo del sello: picos del perfil radial de tinta."""
    g = disco[..., 0]
    oscuro = (g < 128).astype(np.float32)
    polar = cv2.warpPolar(oscuro, (R, 360), (R, R), R, cv2.WARP_POLAR_LINEAR)
    if valida is not None:                 # sello cortado: el perfil se mide solo sobre las direcciones visibles
        pv = cv2.warpPolar(valida.astype(np.float32), (R, 360), (R, R), R, cv2.WARP_POLAR_LINEAR)
        vis = pv.mean(axis=0)
        perfil = cv2.GaussianBlur((polar * (pv > 0.5)).sum(axis=0).reshape(1, -1) / np.maximum((pv > 0.5).sum(axis=0), 1), (0, 0), 1.0).ravel()
        perfil = np.where(vis > 0.35, perfil, 0.0)
    else:
        perfil = cv2.GaussianBlur(polar.mean(axis=0).reshape(1, -1), (0, 0), 1.0).ravel()
    picos = []
    for i in range(int(0.25 * R), min(R - 1, int(1.02 * R))):
        if perfil[i] >= umbral and perfil[i] >= perfil[i - 1] and perfil[i] > perfil[i + 1]:
            picos.append((i / R, float(perfil[i])))
    picos.sort(reverse=True)
    out = []
    for r, v in picos:                    # de fuera adentro; si dos picos están pegados se queda el más fuerte
        if out and out[-1][0] - r < sep:
            if v > out[-1][1]:
                out[-1] = (r, v)
            continue
        out.append((r, v))
    return [r for r, _ in out]


def leer_banda(disco, R, r_ext, r_int, motores, escala=None):
    """Lee una banda de anillo entera (como ``sellos._leer_anillo`` pero con borde exterior propio)."""
    escala = escala or max(1.0, 150.0 / R)
    alto = max(16, int(round((r_ext - r_int) * R * escala)))
    tira = desenrollar(disco, R, r_ext, r_int, 0.0, 360.0, alto_px=alto)
    tira = S._quitar_reglas(tira)
    cols = (tira[..., 0] < 150).sum(axis=0) >= max(2, int(0.04 * tira.shape[0]))
    if cols.any() and not cols.all():
        doble = np.concatenate([cols, cols])
        mejor, mejor_i, i = 0, 0, 0
        while i < len(cols):
            if not doble[i]:
                j = i
                while j < len(doble) and not doble[j]:
                    j += 1
                if j - i > mejor:
                    mejor, mejor_i = j - i, i
                i = j
            else:
                i += 1
        tira = np.roll(tira, -(mejor_i + mejor // 2) % tira.shape[1], axis=1)
    return S._leer_tira_piezas(tira, motores) if hasattr(S, "_leer_tira_piezas") else _piezas_leer(tira, motores)


def _piezas_leer(tira, motores):
    rec = motores[1]
    cands = []
    for (x0, y0, x1, y1) in S._piezas(tira):
        mx, my = int(0.25 * (y1 - y0)), int(0.18 * (y1 - y0))
        cr = cv2.copyMakeBorder(tira[max(0, y0 - my):y1 + my, max(0, x0 - mx):x1 + mx], my, my, mx, mx,
                                cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cands.append(((x0, x1), cr))
    if not cands:
        return []
    cajas = [np.array([[0, 0], [c.shape[1], 0], [c.shape[1], c.shape[0]], [0, c.shape[0]]], np.float32) for _, c in cands]
    r_a = rec.reconocer(tira, cajas, recortes=[c for _, c in cands])
    r_b = rec.reconocer(tira, cajas, recortes=[np.ascontiguousarray(c[::-1, ::-1]) for _, c in cands])
    lectura = []
    for (xs, _), la, lb in zip(cands, r_a, r_b):
        ga, gb = S._valor(la.confianza, len(la.texto.strip())), S._valor(lb.confianza, len(lb.texto.strip()))
        l, giro = (la, False) if ga >= gb else (lb, True)
        t = l.texto.strip()
        if t and l.confianza >= S._CONF_MIN:
            lectura.append(((xs[0] + xs[1]) / 2, t, float(l.confianza), giro))
    out, i = [], 0
    while i < len(lectura):
        j = i
        while j < len(lectura) and lectura[j][3] == lectura[i][3]:
            j += 1
        racha = lectura[i:j][::-1] if lectura[i][3] else lectura[i:j]
        out += [(t, c, "arco") for x, t, c, _ in racha]
        i = j
    return out


def x_bandas(rel=0.97, px=160.0, ancho_min=0.09, realce=None, rot=None):
    """Segmentación estimada: radios de anillo por perfil radial, una lectura por banda entre anillos, centro dentro del último."""
    def f(img, c, motores, v):
        disco, R, cc, A = preparar(img, c)
        radios = estimar_anillos(disco, R)
        out = []
        if len(radios) >= 2:
            for ro, ri in zip(radios[:-1], radios[1:]):
                if ro - ri >= ancho_min:
                    out += leer_banda(disco, R, ro - 0.01, ri + 0.01, motores)
            r_int = radios[-1]
        else:
            r_int = S._radio_anillo_interior(disco[..., 0], R) or 0.5
            out += arco_base(img, c, motores)
        giro = 0.0
        if rot == "proj":
            giro = estimar_giro_centro(disco, R, r_int)
        out += centro_rot(disco, R, r_int, motores, giro, px, realce=realce)
        return out
    return f


import functools as _ft  # noqa: E402


def piezas_h(tira, hueco_frac):
    """Como ``sellos._piezas`` pero con el hueco mínimo (fracción del alto de la tira) como parámetro."""
    oscuro = tira[..., 0] < 150
    alto = tira.shape[0]
    cols = oscuro.sum(axis=0) >= max(2, int(0.04 * alto))
    hueco_min = max(3, int(hueco_frac * alto))
    piezas, x, w = [], 0, tira.shape[1]
    while x < w:
        if not cols[x]:
            x += 1
            continue
        ini, ult, x = x, x, x + 1
        while x < w and x - ult <= hueco_min:
            if cols[x]:
                ult = x
            x += 1
        piezas.append((ini, ult + 1))
    out = []
    for x0, x1 in piezas:
        filas = oscuro[:, x0:x1].sum(axis=1)
        if filas.max() < 3:
            continue
        ys = np.nonzero(filas >= 0.22 * filas.max())[0]
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        h = y1 - y0
        if h < 0.2 * alto or (x1 - x0) < 0.5 * h:
            continue
        out.append((x0, y0, x1, y1))
    return out


def _rodar(tira):
    cols = (tira[..., 0] < 150).sum(axis=0) >= max(2, int(0.04 * tira.shape[0]))
    if cols.any() and not cols.all():
        doble = np.concatenate([cols, cols])
        mejor, mejor_i, i = 0, 0, 0
        while i < len(cols):
            if not doble[i]:
                j = i
                while j < len(doble) and not doble[j]:
                    j += 1
                if j - i > mejor:
                    mejor, mejor_i = j - i, i
                i = j
            else:
                i += 1
        tira = np.roll(tira, -(mejor_i + mejor // 2) % tira.shape[1], axis=1)
    return tira


def leer_tira_dp(tira, motores, huecos=(0.12, 0.2, 0.3, 0.45, 0.7, 1.0)):
    """Hipótesis de segmentación: trozos candidatos con varios huecos mínimos; cada trozo único se lee en los dos sentidos
    y se elige el subconjunto sin solape de mayor peso total (confianza^4 x letras): una línea mezclada sale peor
    leída que sus dos mitades bien cortadas, y un resto suelto de anillo no suma."""
    rec = motores[1]
    uniq = {}
    for h in huecos:
        for (x0, y0, x1, y1) in piezas_h(tira, h):
            uniq.setdefault((x0 // 3, x1 // 3), (x0, y0, x1, y1))
    cands = list(uniq.values())
    if not cands:
        return []
    crops = []
    for (x0, y0, x1, y1) in cands:
        mx, my = int(0.25 * (y1 - y0)), int(0.18 * (y1 - y0))
        crops.append(cv2.copyMakeBorder(tira[max(0, y0 - my):y1 + my, max(0, x0 - mx):x1 + mx], my, my, mx, mx,
                                        cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    cajas = [np.array([[0, 0], [c.shape[1], 0], [c.shape[1], c.shape[0]], [0, c.shape[0]]], np.float32) for c in crops]
    r_a = rec.reconocer(tira, cajas, recortes=crops)
    r_b = rec.reconocer(tira, cajas, recortes=[np.ascontiguousarray(c[::-1, ::-1]) for c in crops])
    items = []
    for (x0, y0, x1, y1), la, lb in zip(cands, r_a, r_b):
        ga, gb = S._valor(la.confianza, len(la.texto.strip())), S._valor(lb.confianza, len(lb.texto.strip()))
        l, giro, g = (la, False, ga) if ga >= gb else (lb, True, gb)
        t = l.texto.strip()
        if t and l.confianza >= S._CONF_MIN and g > 0:
            items.append((x0, x1, t, float(l.confianza), giro, g))
    items.sort(key=lambda it: it[1])
    n = len(items)
    mejor = [0.0] * (n + 1)
    prev = [-1] * n
    for i, it in enumerate(items):          # programación dinámica de intervalos con peso
        j = i - 1
        while j >= 0 and items[j][1] > it[0] + 2:
            j -= 1
        prev[i] = j
    elegido = [None] * (n + 1)
    for i in range(1, n + 1):
        it = items[i - 1]
        con = it[5] + mejor[prev[i - 1] + 1]
        if con > mejor[i - 1]:
            mejor[i], elegido[i] = con, (True, prev[i - 1] + 1)
        else:
            mejor[i], elegido[i] = mejor[i - 1], (False, i - 1)
    sel, i = [], n
    while i > 0:
        tomar, ant = elegido[i]
        if tomar:
            sel.append(items[i - 1])
        i = ant
    sel.sort(key=lambda it: it[0])
    out, i = [], 0
    while i < len(sel):
        j = i
        while j < len(sel) and sel[j][4] == sel[i][4]:
            j += 1
        racha = sel[i:j][::-1] if sel[i][4] else sel[i:j]
        out += [(t, c, "arco") for _, _, t, c, _, _ in racha]
        i = j
    return out


def xdp(escala=None, ancho_min=0.09, iso="iso", huecos=(0.12, 0.2, 0.3, 0.45, 0.7, 1.0), margen=0.01, valida=False, umbral=0.5):
    def f(img, c, motores, v):
        disco, R, cc, A = preparar(img, c, iso)
        radios = estimar_anillos(disco, R, umbral=umbral, valida=ULTIMA_VALIDA if valida else None)
        out = []
        if len(radios) >= 2:
            for ro, ri in zip(radios[:-1], radios[1:]):
                if ro - ri >= ancho_min:
                    esc = escala or max(1.0, 150.0 / R)
                    alto = max(16, int(round((ro - ri) * R * esc)))
                    tira = _rodar(S._quitar_reglas(desenrollar(disco, R, ro - margen, ri + margen, 0.0, 360.0, alto_px=alto)))
                    out += leer_tira_dp(tira, motores, huecos)
        else:
            out += arco_base(img, c, motores)
        return out
    return f


def xa(escala=None, ancho_min=0.09, realce=None):
    """Solo el arco, por bandas entre anillos (escala fija o la de siempre si None)."""
    def f(img, c, motores, v):
        disco, R, cc, A = preparar(img, c)
        radios = estimar_anillos(disco, R)
        out = []
        if len(radios) >= 2:
            for ro, ri in zip(radios[:-1], radios[1:]):
                if ro - ri >= ancho_min:
                    out += leer_banda(disco, R, ro - 0.01, ri + 0.01, motores, escala)
        else:
            out += arco_base(img, c, motores)
        return out
    return f


def xc(rot=None, px=160.0, realce="clahe"):
    """Solo el centro: dentro del último anillo; con giro estimado por proyección si rot == 'proj'."""
    def f(img, c, motores, v):
        disco, R, cc, A = preparar(img, c)
        radios = estimar_anillos(disco, R)
        r_int = radios[-1] if len(radios) >= 2 else (S._radio_anillo_interior(disco[..., 0], R) or 0.5)
        giro = estimar_giro_centro(disco, R, r_int) if rot == "proj" else 0.0
        return centro_rot(disco, R, r_int, motores, giro, px, realce=realce)
    return f

def _prod(clasico):
    def f(img, c, motores, v):
        r = S.leer_sello(img, c, motores, clasico=clasico)
        return [(l["texto"], l["confianza"], l["zona"]) for l in r["lineas"]]
    return f


def _prod_full(img, c, motores, v):
    ant = S._SUFICIENTE
    S._SUFICIENTE = (2.0, 10 ** 6)
    try:
        r = S.leer_sello(img, c, motores)
    finally:
        S._SUFICIENTE = ant
    return [(l["texto"], l["confianza"], l["zona"]) for l in r["lineas"]]


def _neg(modo: str):
    """Sello NEGRO sobre texto de la página: variantes de aislado de la tinta del sello (parchea S.tinta_aislada)."""
    def f(img, c, motores, v):
        orig = S.tinta_aislada

        def ta(im, color):
            if color:
                return orig(im, color)
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            if modo.startswith("op"):                       # opening de grises: quita trazos finos (texto de página)
                k = int(modo[2:])
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                g = 255 - cv2.morphologyEx(255 - g, cv2.MORPH_OPEN, ker)
            return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        S.tinta_aislada = ta
        try:
            r = S.leer_sello(img, c, motores)
        finally:
            S.tinta_aislada = orig
        return [(l["texto"], l["confianza"], l["zona"]) for l in r["lineas"]]
    return f


VARIANTES = {"neg_op3": _neg("op3"), "neg_op4": _neg("op4"), "neg_op5": _neg("op5"), "neg_op7": _neg("op7"),
             "xa_u60": xdp(huecos=(0.35,), margen=0.02, valida=True, umbral=0.6),
             "xa_u70": xdp(huecos=(0.35,), margen=0.02, valida=True, umbral=0.7),
             "xa_u35": xdp(huecos=(0.35,), margen=0.02, valida=True, umbral=0.35),
             "xa_u35_i2": xdp(huecos=(0.35,), margen=0.02, valida=True, umbral=0.35, iso="iso2"),
             "xa_u25_i2": xdp(huecos=(0.35,), margen=0.02, valida=True, umbral=0.25, iso="iso2"),
             "xa_u50_i2": xdp(huecos=(0.35,), margen=0.02, valida=True, umbral=0.5, iso="iso2"),
             "prod_full": _prod_full, "xa_par": xdp(huecos=(0.35,), margen=0.02, valida=True),
             "xa_dpF": xdp(huecos=(0.35,), margen=0.025), "xa_dpC_i2": xdp(huecos=(0.35,), margen=0.02, iso="iso2"),
             "xa_dpC_i2d": xdp(huecos=(0.35,), margen=0.02, iso="iso2:1.4:0.5:1"),
             "xa_dpA": xdp(huecos=(0.3, 0.45, 0.7, 1.0)), "xa_dpB": xdp(huecos=(0.35, 0.5, 0.8), margen=0.02),
             "xa_dpC": xdp(huecos=(0.35,), margen=0.02), "xa_dpD": xdp(huecos=(0.35,), margen=0.01),
             "xa_dpE": xdp(huecos=(0.3, 0.45, 0.7, 1.0), margen=0.03),
             "prod": _prod(False), "clasico": _prod(True), "o_prod": _prod(False), "o_clasico": _prod(True),
             "o_seg_i2a": _ft.partial(o_seg, iso="iso2:1.0:0:1"), "o_seg_i2b": _ft.partial(o_seg, iso="iso2:0.6:0:1"),
             "o_seg_i2c": _ft.partial(o_seg, iso="iso2:1.0:0.7:1"), "o_seg_i2d": _ft.partial(o_seg, iso="iso2:1.4:0.5:1"),
             "xa_dp": xdp(), "xa_dp_i3b": xdp(iso="iso3:0.55"), "o_seg_i3": _ft.partial(o_seg, iso="iso3"), "o_seg_i3b": _ft.partial(o_seg, iso="iso3:0.55"),
             "o_seg_i3c": _ft.partial(o_seg, iso="iso3:0.75"), "o_seg_i2": _ft.partial(o_seg, iso="iso2"),
             "xa_e1.0": xa(1.0), "xa_e1.5": xa(1.5), "xa_e2.0": xa(2.0), "xa_e3.0": xa(3.0),
             "xc_clahe": xc(), "xc_proj_clahe": xc("proj"), "xc_proj_clahe240": xc("proj", 240.0),
             "o_seg_norm": _ft.partial(o_seg, realce="norm"), "o_seg_clahe": _ft.partial(o_seg, realce="clahe"),
             "o_seg_a96": _ft.partial(o_seg, alto=96), "x_bandas": x_bandas(), "x_bandas_proj": x_bandas(rot="proj"),"x_rot_proj": x_rot_proj(100), "x_rot_proj160": x_rot_proj(160), "base": base, "o_geo": base, "o_seg": o_seg, "o_rot": o_rot(100, arco=True), "o_rot160": o_rot(160, arco=True), "o_rot240": o_rot(240, arco=True),
             "oc_160": o_rot(160), "oc_raw160": o_rot(160, "raw"), "oc_clahe160": o_rot(160, realce="clahe"),
             "oc_raw_clahe160": o_rot(160, "raw", "clahe"), "oc_norm160": o_rot(160, realce="norm"),
             "oc_raw_norm160": o_rot(160, "raw", "norm"), "oc_raw_gris160": o_rot(160, "raw", "gris"), "oc_320": o_rot(320),
             "o_rot_n": None}
del VARIANTES["o_rot_n"]

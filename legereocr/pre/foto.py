"""Fotos de celular de documentos: detección, perspectiva, curvatura e iluminación.

Todo es opt-in por diagnóstico: ``detectar_foto`` decide si la imagen es una foto
(página con fondo visible alrededor); solo entonces ``corregir_foto`` aplica sus
piezas. Un escaneo plano (la página llena el cuadro) no enciende nada y sale
INTACTO. Cada pieza tiene su kill-switch:

- ``LEGERE_FOTO=0``            apaga la detección (y con ella todo lo de este módulo).
- ``LEGERE_FOTO_PERSPECTIVA=1``  ACTIVA la homografía clásica por cuadrilátero (opt-in:
  medida peor que no hacer nada, CER 0.42 vs 0.23; solo se usa si falta UVDoc).
- ``LEGERE_FOTO_CURVATURA=0``   apaga el desabombado con UVDoc.
- ``LEGERE_FOTO_SOMBRAS=1``     ACTIVA la normalización de iluminación (opt-in: sin efecto
  sobre UVDoc en CORD/SmartDoc/fuerte y peor sobre la perspectiva; RESULTADOS-ABLACION).
"""

from __future__ import annotations
from .. import _entorno

import os
import threading

import cv2
import numpy as np

from . import geometria

_LADO_DETECCION = 320
OCUPACION_MAX = 0.95       # la página ocupa menos de esto del cuadro → hay fondo alrededor
OCUPACION_MIN = 0.30       # menos de esto no es "la página" (marco oscuro de un escaneo degradado); renders de foto del banco UVDoc: >= 0.32
_LADO_MIN_IMAGEN = 32        # menos de esto no hay página que segmentar
SAT_FONDO_OSCURO = 100.0   # opt-in (LEGERE_FOTO_FONDO_COLOR=1 la enciende; un número = umbral): marcos de escáner 0 (GT, 9/9); telas oscuras 228-234 (SmartDoc, 8/8)
FRACCION_BORDE_PAPEL = 0.25   # fracción de la banda exterior de un lado que debe ser papel para decir que el papel toca el borde
PAD_BORDE_PAPEL = 0.12        # margen (fracción del lado mayor) con que se amplía el cuadro por los lados donde el papel toca el borde
_SEMILLA_GRABCUT = 12345    # fija la segmentación: la misma imagen da siempre el mismo cuadrilátero
# Viñeteo: un escaneo plano con las esquinas oscuras (sombra radial) deja un anillo de brillo medio, y GrabCut halla una
# «página» que es una ELIPSE blanda (llena ~π/4 de su rectángulo mínimo), de ~40-50 % del cuadro y sin borde real. Una foto
# de verdad tiene un borde recto (rectitud alta) o nítido. Medido (crudopre2): 24/26 de la condición v70 caen aquí; las
# fotos reales del banco SmartDoc, tickets y UVDoc, no.
VINETA_OCUPACION_MAX = 0.50
VINETA_RECTITUD_MAX = 0.85   # área del contorno / área del rectángulo mínimo
VINETA_R2_MIN = 0.90         # el perfil radial debe explicar >= 90 % de la variación del fondo (viñetas medidas >= 0.92; recibos/fotos <= 0.86)
VINETA_CENTRO_TOL = 0.08     # el centro del perfil, a lo más esto del centro del cuadro (fracción del lado)
VINETA_BORDE_MAX = 4.0       # mediana del gradiente sobre el contorno (320 px)
LADO_MIN_PAGINA = 0.30     # cada lado de la cuadrícula ≥ esta fracción del lado de la imagen

FONDO_PAGINA_ANILLO = 0.30   # el color modal del anillo llena >= esta fracción del anillo...
FONDO_PAGINA_INTERIOR = 0.10  # ...y >= esta fracción del interior del cuadrilátero: el «fondo» es el de la propia página
RECTO_OCUPACION_MIN = 0.68   # cuadrilátero casi lleno, sin giro ni perspectiva: no hay hoja que enderezar
RECTO_PERSPECTIVA_MAX = 1.04
RECTO_GIRO_MAX = 1.0         # grados
ANILLO_PLANO_MIN = 0.30      # fracción del anillo en bloques 8x8 exactamente planos (rango <= 2, sin saturar): render digital
# H5 (segunda vuelta): un borde de papel no corta renglones. Solo con anillo LISO (rango <= LISO_TOL, tolera el degradado y el JPEG
# suave de una diapositiva) corre el detector de texto sobre la imagen original y pregunta si el cuadrilátero atraviesa renglones.
LISO_TOL = 4
ANILLO_LISO_MIN = 0.80
DET_LADO_CRUCE = 736
CRUCE_MIN = 0.25             # fracción de la caja por dentro Y por fuera (>= CRUCE_MIN y <= 1 - CRUCE_MIN) para decir que la corta
# H7 (tercera vuelta): una caja «cruza» el borde solo si lo que queda FUERA del cuadrilátero trae tinta. En una diapositiva el texto sigue
# afuera; en una foto pegada sobre fondo liso, afuera es relleno y el renglón termina en el borde.
CRUCE_MAX = 0.85             # solo cuentan las cajas con a lo más esta fracción dentro del cuadrilátero (el resto apenas se asoma por el margen del detector)
TINTA_MIN = 0.40             # fracción de la parte de afuera con trazo fino (top-hat + black-hat > TINTA_UMBRAL) para decir que hay tinta
TINTA_UMBRAL = 60
NITIDEZ_MIN = 0.40           # borde de papel: media, sobre los 4 lados, de la fracción del lado con un salto >= NITIDEZ_SALTO entre ambos lados del borde
NITIDEZ_SALTO = 20
TINTA_AREA_MIN = 30          # píxeles mínimos de la parte de afuera para medir
# H2 (quinta vuelta): sobre un fondo LISO (plano de luz ajustado al anillo, residuo ~ ruido) el papel se segmenta por distancia al fondo
# (Otsu) y no con GrabCut, cuya semilla central parte un recibo chico o descentrado y devuelve el trozo de FONDO opuesto.
FONDO_LISO_SIGMA_MAX = 6.0       # ruido (MAD) del anillo respecto del plano ajustado
FONDO_LISO_ANILLO_MIN = 0.90     # fracción del anillo dentro de 3 sigma del plano
FONDO_LISO_UMBRAL_MIN = 10.0     # distancia mínima (max canal) al plano para ser papel
FONDO_LISO_FRAC_PAPEL = 0.30     # umbral final = esta fracción del nivel del papel (sobre el piso)
FONDO_LISO_LADO_MIN = 0.12       # lado mayor del papel, fracción del lado mayor de la imagen (un recibo chico sobre una mesa grande)
FONDO_LISO_PAD = 0.05            # margen del recorte al papel (fracción del lado mayor del papel)
FONDO_OSCURO_OCUPACION_MAX = 0.55  # con anillo oscuro (¿marco de escáner?) solo vale un papel que deja fondo de sobra
FONDO_LISO_SOLIDEZ_MIN = 0.90    # área de la mancha / área de su casco: un papel es macizo; el contenido de una diapositiva no
FONDO_LISO_RECTITUD_MIN = 0.88   # área del casco / área del rectángulo mínimo
FONDO_LISO_OCUPACION_MIN = 0.015  # el papel puede ser chico (un recibo en una mesa grande)
FONDO_LISO_INCLINACION_MIN = 1.5  # grados: un recorte de figura dentro de una diapositiva es EXACTAMENTE recto; un papel sobre una mesa casi nunca
FONDO_LISO_CONTRASTE_MIN = 35.0  # distancia media papel-fondo (max canal): borde real aunque esté desenfocado
_DET_NOMBRES = ("PP-OCRv6_tiny_det.onnx", "ch_PP-OCRv5_det_mobile.onnx")
_detectores: dict = {}
_candado_det = threading.Lock()


# H10 (cuarta vuelta): una foto PEGADA en una página (recibo sobre un informe) trae estadística de cámara adentro del cuadrilátero; una
# diapositiva trae rellenos limpios y degradados exactos. Medido en el interior (erosionado 3 %) de los cuadriláteros que las reglas
# de segunda y tercera vuelta descartan: fotos pegadas liso <= 0.65 (p50 0.1-0.2) y diapositivas liso >= 0.38 (p50 0.7).
INT_LISO_MAX = 0.50          # fracción de bloques 8x8 del interior con rango <= LISO_TOL (relleno digital)
INT_TEX_MIN = 0.10           # fracción de bloques con energía fina (desv. del pasa-altos s=1.2 en [1.2, 10))
INT_NAT_MIN = 0.20           # fracción de bloques con rango medio (4, 40]: textura natural, no escalón ni relleno
INT_RUIDO_MIN = 0.30         # mediana de la desv. del pasa-altos en bloques casi planos (rango <= 14): ruido de sensor


def _validar_activo() -> bool:
    return _activo("LEGERE_FOTO_VALIDAR")


def _validar2_activo() -> bool:
    """Reglas de la 2.ª a la 4.ª vuelta (renglones cortados, borde sin filo y el filtro H10 de foto pegada). ``LEGERE_FOTO_VALIDAR2=0`` las apaga."""
    return _entorno.booleano("LEGERE_FOTO_VALIDAR2", _VALIDAR2_DEFECTO != "0")


def _rango_bloques(im: np.ndarray, H8: int, W8: int) -> np.ndarray:
    """Rango (máx - mín, el mayor entre canales) de cada bloque 8x8 de ``im[:H8, :W8]``. Igual que ``reshape(...).max(axis=(1, 3))`` sobre int16,
    pero reduciendo por ejes contiguos en uint8: ~10x más rápido."""
    c = im.shape[2]
    b = im[:H8, :W8].reshape(H8 // 8, 8, W8 // 8, 8 * c)
    mx = b.max(axis=1).reshape(H8 // 8, W8 // 8, 8, c).max(axis=2)
    mn = b.min(axis=1).reshape(H8 // 8, W8 // 8, 8, c).min(axis=2)
    return (mx.astype(np.int16) - mn).max(-1)


def interior_de_foto(img: np.ndarray, q: np.ndarray) -> bool:
    """H10: ¿el INTERIOR del cuadrilátero ``q`` tiene estadística de cámara (textura natural + ruido de sensor, sin rellenos digitales)?
    Si sí, es una foto pegada y se conserva el trato de foto aunque el borde parezca el de una diapositiva."""
    h, w = img.shape[:2]
    k = min(1.0, 1200.0 / max(h, w))
    im = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    H8, W8 = im.shape[0] // 8 * 8, im.shape[1] // 8 * 8
    if H8 < 16 or W8 < 16:
        return False
    rango = _rango_bloques(im, H8, W8)
    # máscara a la resolución del bloque (1/8) y erosionada 3 % del lado mayor: lo barato frente a erosionar a resolución completa
    mg = np.zeros((H8 // 8, W8 // 8), np.uint8)
    cv2.fillConvexPoly(mg, np.round(np.asarray(q) * k / 8.0).astype(np.int32), 1)
    s = max(1, int(round(0.03 * max(im.shape[:2]) / 8.0)))
    mb = cv2.erode(mg, np.ones((2 * s + 1, 2 * s + 1), np.uint8)) > 0
    n = int(mb.sum())
    if n < 20:
        return False
    liso = float((rango[mb] <= LISO_TOL).mean())
    if liso > INT_LISO_MAX:
        return False                  # relleno digital: sale sin medir la textura fina (lo común en diapositivas)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hb = (g - cv2.GaussianBlur(g, (0, 0), 1.2))[:H8, :W8].reshape(H8 // 8, 8, W8 // 8, 8).std(axis=(1, 3))
    tex = float((mb & (hb >= 1.2) & (hb < 10)).sum() / n)
    nat = float((mb & (rango > LISO_TOL) & (rango <= 40)).sum() / n)
    plano = mb & (rango <= 14)
    ruido = float(np.median(hb[plano])) if int(plano.sum()) >= 10 else 0.0
    return bool(liso <= INT_LISO_MAX and tex >= INT_TEX_MIN and nat >= INT_NAT_MIN and ruido >= INT_RUIDO_MIN)


def _fondo_de_pagina(img: np.ndarray, q: np.ndarray) -> bool:
    """H2: ¿lo de «afuera» es el fondo de color de la propia página? Un fondo de mesa/pared no vuelve a aparecer, exacto, dentro
    de la hoja; el relleno plano de una página digital (gris, azul) sí: su color exacto (6 bits) domina el anillo del cuadro y
    además llena el interior del cuadrilátero que GrabCut tomó por «papel»."""
    h, w = img.shape[:2]
    k = min(1.0, 600.0 / max(h, w))
    im = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    H, W = im.shape[:2]
    clave = (im >> 2).astype(np.int32)
    clave = clave[..., 0] * 10000 + clave[..., 1] * 100 + clave[..., 2]
    anillo = _anillo(clave, 0.04)
    vals, cuentas = np.unique(clave[anillo], return_counts=True)
    modal = vals[int(np.argmax(cuentas))]
    if cuentas.max() < FONDO_PAGINA_ANILLO * int(anillo.sum()):
        return False
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, np.round(np.asarray(q) * k).astype(np.int32), 1)
    s = max(3, int(0.03 * max(H, W)))
    dentro = cv2.erode(m, np.ones((2 * s + 1, 2 * s + 1), np.uint8)) > 0
    if not dentro.any():
        return False
    return bool((clave[dentro] == modal).mean() >= FONDO_PAGINA_INTERIOR)


def _anillo_plano(img: np.ndarray) -> float:
    """H3: fracción del anillo en bloques de 8x8 exactamente planos (rango <= 2 por canal, sin saturar a 0/255). El fondo de una
    foto siempre trae ruido del sensor; el relleno de una página digital no. Una mesa desenfocada llega a ~0.5 en casos raros:
    por eso es señal de apoyo (con el cuadrilátero recto y casi lleno), no compuerta sola."""
    h, w = img.shape[:2]
    k = min(1.0, 1200.0 / max(h, w))
    im = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    if im.ndim == 2:
        im = im[..., None]
    H8, W8 = im.shape[0] // 8 * 8, im.shape[1] // 8 * 8
    b = im[:H8, :W8].astype(np.int16).reshape(H8 // 8, 8, W8 // 8, 8, im.shape[2])
    rango = (b.max(axis=(1, 3)) - b.min(axis=(1, 3))).max(-1)
    medio = b.mean(axis=(1, 3)).mean(-1)
    plano = (rango <= 2) & (medio >= 8) & (medio <= 247)
    anillo = plano[_anillo(plano, 0.06)]
    return float(anillo.mean()) if anillo.size else 0.0      # imagen menor que un bloque: sin anillo que medir


def _recto_casi_lleno(ocup: float, perspectiva: float, q: np.ndarray) -> bool:
    """H4: un cuadrilátero que cubre casi todo el cuadro, sin perspectiva y sin giro apreciable no es una hoja sobre una mesa;
    recortarlo solo pierde los bordes de la imagen. Solo con anillo digital (plano exacto): un recibo recto que llena el cuadro
    sí gana con el recorte a la hoja (CORD, WildReceipt)."""
    d = q[1] - q[0]
    giro = abs(float(np.degrees(np.arctan2(d[1], d[0]))))
    return bool(ocup >= RECTO_OCUPACION_MIN and perspectiva < RECTO_PERSPECTIVA_MAX and giro < RECTO_GIRO_MAX)


def _anillo_liso(img: np.ndarray) -> float:
    """H5: fracción del anillo en bloques 8x8 de rango <= ``LISO_TOL``. Un relleno digital (color o degradado) da >= 0.9; una mesa o
    pared con textura da < 0.5 (medido: 1 de 607 fotos reales con cuadrilátero >= 0.8)."""
    h, w = img.shape[:2]
    k = min(1.0, 1200.0 / max(h, w))
    im = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    if im.ndim == 2:
        im = im[..., None]
    H8, W8 = im.shape[0] // 8 * 8, im.shape[1] // 8 * 8
    if H8 < 16 or W8 < 16:
        return 0.0
    rango = _rango_bloques(im, H8, W8)
    return float((rango[_anillo(rango, 0.06)] <= LISO_TOL).mean())


def _detector_texto(modelos_dir=None):
    """Detector DBNet (cargado una vez por carpeta) o None si no hay modelo: sin él H5 no actúa (se comporta como antes)."""
    from pathlib import Path

    from ..perfiles import candidatas_modelos
    carpetas = ([Path(modelos_dir)] if modelos_dir else []) + candidatas_modelos()
    clave = str(carpetas[0]) if carpetas else ""
    if clave in _detectores:
        return _detectores[clave]
    with _candado_det:
        if clave not in _detectores:
            det = None
            for c in carpetas:
                ruta = next((c / n for n in _DET_NOMBRES if (c / n).is_file()), None)
                if ruta is not None:
                    from ..motores.deteccion import Detector
                    det = Detector(ruta)
                    break
            _detectores[clave] = det
        return _detectores[clave]


def _tinta_fuera(gris: np.ndarray, q: np.ndarray, c: np.ndarray) -> float | None:
    """Fracción de la parte de la caja ``c`` (polígono girado del detector) que queda fuera del cuadrilátero ``q`` y trae TRAZO: píxeles donde
    un top-hat o black-hat (ventana ~ la mitad del lado corto de la caja) supera ``TINTA_UMBRAL``. Un escalón (el borde del papel) no responde;
    un relleno liso o con JPEG suave tampoco; las letras sí. None si la parte de afuera es demasiado pequeña."""
    h, w = gris.shape[:2]
    x0, y0 = np.floor(c.min(0)).astype(int) - 2
    x1, y1 = np.ceil(c.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    sub = gris[y0:y1, x0:x1]
    mb = np.zeros(sub.shape, np.uint8)
    cv2.fillPoly(mb, [np.round(c - [x0, y0]).astype(np.int32)], 1)
    mq = np.zeros_like(mb)
    cv2.fillPoly(mq, [np.round(q - [x0, y0]).astype(np.int32)], 1)
    fu = (mb > 0) & (mq == 0)
    if int(fu.sum()) < TINTA_AREA_MIN:
        return None
    lado = float(min(np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)))
    sc = min(1.0, 24.0 / max(lado, 1.0))
    if sc < 1.0:
        sub = cv2.resize(sub, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        fu = cv2.resize(fu.astype(np.uint8), (sub.shape[1], sub.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    if not fu.any():
        return None
    k = int(max(3, 0.5 * lado * sc)) | 1
    sub = cv2.copyMakeBorder(sub, k, k, k, k, cv2.BORDER_REPLICATE)
    ker = np.ones((k, k), np.uint8)
    th = np.maximum(cv2.morphologyEx(sub, cv2.MORPH_TOPHAT, ker), cv2.morphologyEx(sub, cv2.MORPH_BLACKHAT, ker))[k:-k, k:-k]
    return float((th[fu] > TINTA_UMBRAL).mean())


def _nitidez_cuadrilatero(img: np.ndarray, q: np.ndarray, off: int = 5, n: int = 200) -> float | None:
    """Media, sobre los 4 lados de ``q``, de la fracción del lado donde hay un salto >= ``NITIDEZ_SALTO`` entre 5 px por dentro y 5 px por fuera.
    Una hoja pegada sobre un fondo liso tiene un borde NÍTIDO en todo su contorno (medido 0.73-1.0 en las adversariales); el cuadrilátero
    de GrabCut sobre una diapositiva corta degradados, formas y texto (0.0-0.4)."""
    h, w = img.shape[:2]
    k = min(1.0, 1200.0 / max(h, w))
    im = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    im = cv2.GaussianBlur(im, (0, 0), 1.0).astype(np.int16)
    if im.ndim == 2:
        im = im[..., None]
    qk = np.asarray(q, np.float32) * k
    c = qk.mean(0)
    H, W = im.shape[:2]
    res = []
    for i in range(4):
        a, b = qk[i], qk[(i + 1) % 4]
        p = a + (b - a) * np.linspace(0.1, 0.9, n)[:, None]
        nr = np.array([b[1] - a[1], a[0] - b[0]], np.float32)
        nr /= (np.linalg.norm(nr) + 1e-9)
        if float(np.dot(nr, (a + b) / 2 - c)) < 0:
            nr = -nr
        pi, po = p - nr * off, p + nr * off
        ok = np.ones(n, bool)
        for pp in (pi, po):
            ok &= (pp[:, 0] >= 0) & (pp[:, 0] < W) & (pp[:, 1] >= 0) & (pp[:, 1] < H)
        if ok.sum() < 20:
            continue
        vi = im[pi[ok, 1].astype(int), pi[ok, 0].astype(int)]
        vo = im[po[ok, 1].astype(int), po[ok, 0].astype(int)]
        res.append(float((np.abs(vi - vo).max(-1) >= NITIDEZ_SALTO).mean()))
    return float(np.mean(res)) if res else None


def renglones_cortados(img: np.ndarray, q: np.ndarray, modelos_dir=None) -> dict | None:
    """H5+H7: cuenta los renglones que el cuadrilátero ``q`` deja parcial o totalmente fuera (``fr`` <= ``CRUCE_MAX``) y mide la TINTA de lo que
    queda afuera (``tinta``, la mayor entre las cajas). None si no hay modelo de detección o falla."""
    det = _detector_texto(modelos_dir)
    if det is None:
        return None
    try:
        cajas = det.detectar(img, DET_LADO_CRUCE)
    except Exception:           # noqa: BLE001 - un fallo del detector nunca tumba el diagnóstico
        return None
    gris = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    qf = np.asarray(q, np.float32)
    n = cruzan = 0
    tinta = 0.0
    for c in cajas:
        c = np.asarray(c, np.float32)
        a = cv2.contourArea(c)
        if a < 1:
            continue
        n += 1
        inter, _ = cv2.intersectConvexConvex(qf, cv2.convexHull(c))
        fr = float(inter) / a if inter > 0 else 0.0
        if fr > CRUCE_MAX:
            continue
        cruzan += 1
        t = _tinta_fuera(gris, qf, c)
        if t is not None:
            tinta = max(tinta, t)
    return {"renglones": n, "cruzan": cruzan, "tinta": tinta}


def cuadrilatero_dudoso(img: np.ndarray, pag: dict, perspectiva: float, modelos_dir=None) -> str | None:
    """Motivo por el que el cuadrilátero NO es una hoja (``fondo_de_pagina``, ``recto_casi_lleno``, ``renglones_cortados``) o None.
    Apagable con ``LEGERE_FOTO_VALIDAR=0``."""
    if not _validar_activo():
        return None
    q = np.asarray(pag["esquinas"], np.float32)
    try:
        if _fondo_de_pagina(img, q):
            return "fondo_de_pagina"
    except (cv2.error, ValueError):
        pass
    if _recto_casi_lleno(pag["ocupacion"], perspectiva, q) and _anillo_plano(img) >= ANILLO_PLANO_MIN:
        return "recto_casi_lleno"
    if not _validar2_activo():
        return None
    try:
        liso = _anillo_liso(img)
        if liso >= ANILLO_LISO_MIN:
            if interior_de_foto(img, q):
                return None           # H10: foto pegada, no diapositiva (y ahorra el detector de texto)
            nit = _nitidez_cuadrilatero(img, q)
            if nit is not None and nit < NITIDEZ_MIN:
                return "borde_sin_filo"
            r = renglones_cortados(img, q, modelos_dir)
            if r and r["tinta"] >= TINTA_MIN:
                return "renglones_cortados"
    except (cv2.error, ValueError):
        pass
    return None


_VALIDAR2_DEFECTO = "1"


def _activo(nombre: str) -> bool:
    return os.environ.get(nombre, "").strip() != "0"


def foto_activa() -> bool:
    return _activo("LEGERE_FOTO")


def _ordenar(pts: np.ndarray) -> np.ndarray:
    """Esquinas en el orden arriba-izq, arriba-der, abajo-der, abajo-izq."""
    pts = pts.reshape(4, 2).astype(np.float32)
    suma, resta = pts.sum(axis=1), pts[:, 0] - pts[:, 1]
    return np.array([pts[np.argmin(suma)], pts[np.argmax(resta)],
                     pts[np.argmax(suma)], pts[np.argmin(resta)]], np.float32)


def _anillo(g: np.ndarray, frac: float = 0.04) -> np.ndarray:
    """Máscara booleana del anillo exterior del cuadro (``frac`` del lado menor)."""
    h, w = g.shape[:2]
    e = max(2, int(round(frac * min(h, w))))
    m = np.zeros((h, w), bool)
    m[:e, :] = m[-e:, :] = m[:, :e] = m[:, -e:] = True
    return m


def _sat_fondo_oscuro() -> float:
    """Saturación (HSV, 0-255) mediana del anillo a partir de la cual un anillo OSCURO es tela/mesa y no marco de escáner.
    OPT-IN: apagada por defecto (``inf``: un anillo oscuro sigue siendo «marco de escáner»); ``LEGERE_FOTO_FONDO_COLOR=1``
    usa ``SAT_FONDO_OSCURO`` y un número > 1 es el umbral. Gana en CER de tickets (``benchmark/fotos/RESULTADOS-SDFOTO2-oct23.md``)
    pero teclea con confianza texto inventado donde antes salía un recorte legible (cabecera de wr_cbb43): opt-in hasta
    que eso se resuelva."""
    v = os.environ.get("LEGERE_FOTO_FONDO_COLOR", "").strip()
    if not v:
        return float("inf")
    try:
        x = float(v)
    except ValueError:
        return SAT_FONDO_OSCURO
    if x == 1:
        return SAT_FONDO_OSCURO
    return x if x > 0 else float("inf")


def _borde_es_papel(g: np.ndarray, usar_color: bool | None = None) -> bool:
    """Compuerta barata: ¿el anillo del cuadro NO parece un fondo de foto?

    Un escaneo tiene márgenes blancos (anillo claro) o marco negro de escáner
    (anillo oscuro y sin color); una foto muestra mesa/pared/tela de brillo medio
    (o una tela oscura pero saturada) y poco papel en el borde. Medido en 50 renders de fotos (UVDoc benchmark: anillo
    claro ≤ 0.29, mediana 58-153) y 172 escaneos fase 0: solo los anillos de
    brillo medio y con pocos píxeles claros pasan a la segmentación.
    """
    gris = g if g.ndim == 2 else cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    m = _anillo(gris)
    anillo = gris[m]
    if float((anillo >= 170).mean()) >= 0.35:
        return True
    mediana = float(np.median(anillo))
    if 45.0 <= mediana <= 175.0:
        return False
    # Anillo oscuro (< 45): el marco negro de un escáner es ACROMÁTICO; una tela o mesa oscura (p. ej. roja) tiene color.
    # Recibe la imagen en color para distinguirlos; en gris no hay con qué y se conserva «marco de escáner».
    if mediana < 45.0 and g.ndim == 3 and usar_color is not False:
        sat = float(np.median(cv2.cvtColor(g, cv2.COLOR_BGR2HSV)[..., 1][m]))
        return not sat >= (SAT_FONDO_OSCURO if usar_color else _sat_fondo_oscuro())
    return True


def _segmentar_fondo_liso(col: np.ndarray) -> tuple[np.ndarray, dict] | None:
    """H2: máscara del papel sobre un fondo liso, o None si el anillo no es liso. Ajusta un plano de luz por canal al anillo (robusto,
    3 pasadas), mide la distancia (max canal) de cada píxel al plano y umbraliza con Otsu (con piso). Se queda con la mancha mayor."""
    h, w = col.shape[:2]
    if h < 16 or w < 16:
        return None
    anillo = _anillo(col, 0.04)
    ys, xs = np.nonzero(anillo)
    X = np.stack([np.ones(len(xs)), xs / w, ys / h], 1)
    pix = col[anillo].astype(np.float64)
    keep = np.ones(len(xs), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(X[keep], pix[keep], rcond=None)[0]
        res = np.abs(pix - X @ coef).max(1)
        mad = 1.4826 * float(np.median(res[keep])) + 1e-6
        keep = res <= max(3 * mad, 4.0)
    sigma = max(mad, 1.0)
    if keep.mean() < FONDO_LISO_ANILLO_MIN or sigma > FONDO_LISO_SIGMA_MAX:
        return None
    yy, xx = np.mgrid[0:h, 0:w]
    plano = np.stack([np.ones(h * w), (xx / w).ravel(), (yy / h).ravel()], 1) @ coef
    d = np.abs(col.astype(np.float64) - plano.reshape(h, w, 3)).max(2)
    t, _ = cv2.threshold(np.clip(d, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    piso = max(FONDO_LISO_UMBRAL_MIN, 5 * sigma)
    alto = d > max(float(t), piso)
    # Otsu parte el papel cuando es grisáceo y tiene tinta: el umbral final es una fracción del nivel del papel (mediana de d en la mancha de Otsu)
    nivel = float(np.median(d[alto])) if alto.any() else 0.0
    umbral = max(piso, FONDO_LISO_FRAC_PAPEL * nivel)
    m = cv2.morphologyEx((d > umbral).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, et, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    b = (et == i).astype(np.uint8)
    return b, {"sigma": sigma, "contraste": float(d[b > 0].mean())}


def _segmentar_pagina(g: np.ndarray) -> np.ndarray:
    """Máscara (uint8 0/1) de la página con GrabCut sobre el gris/color reducido.

    Semilla: el anillo exterior es fondo seguro; el rectángulo interior al 12 %
    es página probable; lo demás es incierto. Se queda con la componente más
    grande y rellena huecos (tinta).
    """
    h, w = g.shape[:2]
    mascara = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    mascara[_anillo(g, 0.02)] = cv2.GC_BGD
    y0, y1, x0, x1 = int(h * 0.12), int(h * 0.88), int(w * 0.12), int(w * 0.88)
    mascara[y0:y1, x0:x1] = cv2.GC_PR_FGD
    mascara[int(h * 0.3):int(h * 0.7), int(w * 0.3):int(w * 0.7)] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    # GrabCut inicializa sus mezclas con kmeans y el generador de OpenCV (uno por hilo): sin semilla el cuadrilátero de la MISMA
    # imagen dependía de lo procesado antes en ese hilo (30 % de las fotos de SmartDoc y CORD cambiaban con el orden del lote).
    cv2.setRNGSeed(_SEMILLA_GRABCUT)
    cv2.grabCut(g, mascara, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
    m = ((mascara == cv2.GC_FGD) | (mascara == cv2.GC_PR_FGD)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return m
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (etiquetas == i).astype(np.uint8)


def _anillo_oscuro(rapida: np.ndarray) -> bool:
    """Anillo del cuadro oscuro (mediana de gris < 45) y sin papel claro: mesa oscura o marco de escáner."""
    gris = rapida if rapida.ndim == 2 else cv2.cvtColor(rapida, cv2.COLOR_BGR2GRAY)
    anillo = gris[_anillo(gris)]
    return bool(float(np.median(anillo)) < 45.0 and float((anillo >= 170).mean()) < 0.35)


def _fondo_liso_activo() -> bool:
    """``LEGERE_FOTO_FONDO_LISO=1`` enciende la segmentación por distancia al fondo liso; por omisión, GrabCut. Opt-in: en fotos
    reales casi no actúa (la puerta del anillo liso pasa en 1 de 100 mesas reales; SmartDoc 2015: 1 cuadro de 300), verificación 5."""
    return _entorno.booleano("LEGERE_FOTO_FONDO_LISO", False)


def _papel_sobre_fondo_liso(col: np.ndarray) -> np.ndarray | None:
    """Mancha de papel (uint8 0/1) si el anillo es liso y la mancha es un papel de verdad: maciza, casi un rectángulo, no pegada
    al marco y con contraste real contra el fondo. Si no, None y se usa GrabCut como siempre."""
    r = _segmentar_fondo_liso(col)
    if r is None:
        return None
    b, info = r
    cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    ah = cv2.contourArea(hull)
    if ah < 1 or cv2.contourArea(c) / ah < FONDO_LISO_SOLIDEZ_MIN:
        return None
    if _rectitud(hull) < FONDO_LISO_RECTITUD_MIN or info["contraste"] < FONDO_LISO_CONTRASTE_MIN:
        return None
    h, w = b.shape
    x, y, bw, bh = cv2.boundingRect(c)
    if min(x, y, w - x - bw, h - y - bh) < 2:
        return None           # toca el marco: el anillo no era todo fondo
    q = _cuadrilatero(hull)
    if q is not None:
        ang = [abs(((np.degrees(np.arctan2(*(q[(i + 1) % 4] - q[i])[::-1])) + 45.0) % 90.0) - 45.0) for i in range(4)]
        if max(ang) < FONDO_LISO_INCLINACION_MIN:
            return None       # rectángulo alineado con los ejes: una figura (bandera, portada, gráfico) dentro de una diapositiva, no un papel
    return cv2.dilate(b, np.ones((3, 3), np.uint8))   # el umbral deja el borde borroso (1 px a 320) por dentro: mejor sobrar que cortar


def detectar_pagina(img: np.ndarray) -> dict | None:
    """Cuadrilátero de la página en coordenadas de ``img``, o None si no hay uno fiable.

    Devuelve ``{"esquinas": 4×2 float32 (TL,TR,BR,BL), "ocupacion": área/total,
    "contraste_fondo": diferencia de brillo página-fondo}``. Si el anillo del
    cuadro ya es papel (escaneo plano) devuelve None sin segmentar.
    """
    # compuerta con submuestreo por saltos (≈1 ms): el escaneo plano no paga más
    paso = max(1, max(img.shape[:2]) // _LADO_DETECCION)
    rapida = img[::paso, ::paso]
    oscuro_liso = False
    if _borde_es_papel(rapida):
        if not (_fondo_liso_activo() and _anillo_oscuro(rapida)):
            return None
        oscuro_liso = True     # anillo oscuro: marco de escáner O mesa oscura. Solo pasa si el papel segmentado es chico (el marco deja la página casi llena)
    k = min(1.0, _LADO_DETECCION / max(img.shape[:2]))
    chico = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    g = chico if chico.ndim == 2 else cv2.cvtColor(chico, cv2.COLOR_BGR2GRAY)
    color = chico if chico.ndim == 3 else cv2.cvtColor(chico, cv2.COLOR_GRAY2BGR)
    liso = _papel_sobre_fondo_liso(color) if _fondo_liso_activo() else None
    if oscuro_liso and liso is None:
        return None
    blob = liso if liso is not None else _segmentar_pagina(color)
    cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    h, w = g.shape[:2]
    ocup = cv2.contourArea(hull) / float(h * w)
    if ocup < (FONDO_LISO_OCUPACION_MIN if liso is not None else OCUPACION_MIN):
        return None
    if oscuro_liso and ocup > FONDO_OSCURO_OCUPACION_MAX:
        return None
    quad = _cuadrilatero(hull)
    if quad is None:
        return None
    dentro = blob > 0
    fuera = ~dentro
    contraste = (abs(float(g[dentro].mean()) - float(g[fuera].mean()))
                 if fuera.sum() >= 0.02 * h * w else 0.0)
    return {"esquinas": quad / k, "ocupacion": float(ocup), "fondo_liso": liso is not None,
            "contraste_fondo": float(contraste), "mascara": blob,
            "rectitud": _rectitud(max(cs, key=cv2.contourArea)), "borde": _nitidez_borde(g, blob)}


def _rectitud(contorno: np.ndarray) -> float:
    """Área del contorno / área de su rectángulo mínimo: ~1 en una página, ~π/4 en una elipse."""
    (_, _), (ancho, alto), _ = cv2.minAreaRect(contorno)
    return float(cv2.contourArea(contorno) / max(ancho * alto, 1.0))


def _nitidez_borde(g: np.ndarray, blob: np.ndarray) -> float | None:
    """Mediana del gradiente (Sobel/8 sobre el gris suavizado) a lo largo del contorno de la máscara, sin el tramo pegado
    al marco de la imagen. Alta en el borde real de un papel sobre una mesa; ~1 en el anillo suave de un viñeteo."""
    suave = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5)
    mag = np.hypot(cv2.Sobel(suave, cv2.CV_32F, 1, 0), cv2.Sobel(suave, cv2.CV_32F, 0, 1)) / 8.0
    borde = (cv2.dilate(blob, np.ones((3, 3), np.uint8)) - cv2.erode(blob, np.ones((3, 3), np.uint8))) > 0
    borde[:3, :] = borde[-3:, :] = False
    borde[:, :3] = borde[:, -3:] = False
    return float(np.median(mag[borde])) if int(borde.sum()) >= 10 else None


def perfil_radial(img: np.ndarray, lado: int = 96) -> dict:
    """Perfil radial de la luz de fondo: ajusta el fondo (máximo local, sin tinta) a ``a + b·rho² + c·rho⁴`` con el centro libre en
    una rejilla chica. Devuelve ``r2`` (qué parte de la variación del fondo explica), ``resid`` (residuo relativo al nivel), ``b``
    (signo del término cuadrático: < 0 = esquinas más oscuras) y el centro ``cx, cy`` (fracción del cuadro). La viñeta de una cámara
    es un perfil suave y centrado que explica casi todo el fondo; un recibo sobre una mesa o una foto de fondo en una página
    digital dejan un residuo alto (el fondo es un escalón, no un anillo)."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = lado / max(g.shape[:2])
    ch = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g
    ch = cv2.dilate(ch, np.ones((3, 3), np.uint8), iterations=2).astype(np.float64)
    h, w = ch.shape
    yy, xx = np.mgrid[0:h, 0:w]
    xx = xx / max(w - 1.0, 1.0)
    yy = yy / max(h - 1.0, 1.0)
    z = ch.ravel()
    var = float(z.var()) + 1e-9
    mejor = None
    for cx in (0.35, 0.425, 0.5, 0.575, 0.65):
        for cy in (0.35, 0.425, 0.5, 0.575, 0.65):
            rho2 = ((xx - cx) ** 2 + (yy - cy) ** 2).ravel()
            A = np.stack([np.ones_like(rho2), rho2, rho2 ** 2], 1)
            coef, *_ = np.linalg.lstsq(A, z, rcond=None)
            sse = float(((z - A @ coef) ** 2).mean())
            if mejor is None or sse < mejor[0]:
                mejor = (sse, coef, cx, cy)
    sse, coef, cx, cy = mejor
    nivel = float(z.mean()) + 1e-9
    return {"r2": 1.0 - sse / var, "resid": float(np.sqrt(sse)) / nivel, "b": float(coef[1]) / nivel, "cx": cx, "cy": cy}


def _perfil_de_camara(img: np.ndarray) -> bool:
    """¿El fondo de la imagen es una viñeta de cámara (perfil radial suave, centrado, esquinas oscuras)? Quinta vuelta: la compuerta
    de borde/rectitud/ocupación sola tomaba por viñeta un recibo sobre una mesa (CORD, SmartDoc: la foto dejaba de encuadrarse) y una
    página digital con foto de fondo (DocLayNet); ahí el R² del perfil es < 0.87, en las viñetas (sintéticas) >= 0.92."""
    try:
        p = perfil_radial(img)
    except (cv2.error, ValueError, np.linalg.LinAlgError):
        return False
    return bool(p["r2"] >= VINETA_R2_MIN and p["b"] < 0
                and abs(p["cx"] - 0.5) <= VINETA_CENTRO_TOL and abs(p["cy"] - 0.5) <= VINETA_CENTRO_TOL)


def _es_vineta(pag: dict, img: np.ndarray | None = None) -> bool:
    """¿La «página» segmentada es el claro de un viñeteo y no una hoja sobre un fondo? Apagable con ``LEGERE_FOTO_VINETA=0``.
    ``LEGERE_FOTO_VINETA_PERFIL=0`` quita la segunda señal (perfil radial) y deja solo la compuerta de forma/borde."""
    if not _activo("LEGERE_FOTO_VINETA"):
        return False
    borde = pag.get("borde")
    forma = bool(pag["ocupacion"] <= VINETA_OCUPACION_MAX and pag.get("rectitud", 1.0) <= VINETA_RECTITUD_MAX
                 and borde is not None and borde < VINETA_BORDE_MAX)
    if not forma or img is None or not _activo("LEGERE_FOTO_VINETA_PERFIL"):
        return forma
    return _perfil_de_camara(img)


def _cuadrilatero(hull: np.ndarray) -> np.ndarray | None:
    """Reduce el casco convexo a 4 esquinas (approxPolyDP; si no, rectángulo mínimo)."""
    per = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(hull, eps * per, True)
        if len(ap) == 4:
            return _ordenar(ap)
    if len(hull) >= 4:
        return _ordenar(cv2.boxPoints(cv2.minAreaRect(hull)))
    return None


def _solo_por_color(img: np.ndarray) -> bool:
    """¿La página entra al camino de foto SOLO por el criterio de fondo de color (anillo oscuro y saturado)? Es la
    evidencia débil: sin ese criterio la compuerta barata habría dicho «papel»."""
    if img.ndim != 3:
        return False
    paso = max(1, max(img.shape[:2]) // _LADO_DETECCION)
    rapida = img[::paso, ::paso]
    return bool(_borde_es_papel(rapida, usar_color=False) and not _borde_es_papel(rapida, usar_color=True))


def _lados_con_papel(img: np.ndarray, mascara: np.ndarray | None) -> list[str]:
    """Lados del cuadro por donde el PAPEL llega hasta el borde de la foto (``arriba``, ``abajo``, ``izq``, ``der``).

    La página segmentada nunca toca el borde (el anillo es fondo seguro), así que se mira el brillo: un lado «toca» si
    una fracción de su banda exterior es tan clara como el papel (mediana de la máscara). Medido en
    ``benchmark/fotos/RESULTADOS-SDFOTO4-oct23.md``."""
    if mascara is None or not mascara.any():
        return []
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, (mascara.shape[1], mascara.shape[0]), interpolation=cv2.INTER_AREA)
    papel = float(np.median(g[mascara > 0]))
    h, w = g.shape
    b = max(2, int(round(0.03 * min(h, w))))
    claro = g >= max(0.8 * papel, 60.0)
    franjas = {"arriba": claro[:b, :], "abajo": claro[h - b:, :], "izq": claro[:, :b], "der": claro[:, w - b:]}
    return [k for k, f in franjas.items() if float(f.mean()) >= FRACCION_BORDE_PAPEL]


def detectar_foto(img: np.ndarray, exif_camara: bool = False, modelos_dir=None) -> dict:
    """Banderas de «foto»: fondo alrededor de la página, perspectiva, luz desigual.

    ``foto`` = hay una página con fondo visible alrededor (el cuadro no es la
    página). La perspectiva y la curvatura solo se miden para informar. Un
    escaneo plano, donde la página llena el cuadro, da ``foto=False``.
    ``exif_camara`` (la imagen trae Make/Model/exposición de cámara) refuerza
    el caso dudoso: página casi llena pero con fondo mínimo.
    """
    res = {"foto": False, "foto_ocupacion": None, "foto_perspectiva": None}
    if not foto_activa() or min(img.shape[:2]) < _LADO_MIN_IMAGEN:
        return res
    try:
        pag = detectar_pagina(img)
    except (cv2.error, ValueError, ZeroDivisionError):
        return res        # imagen degenerada: nunca tumba la página, se trata como escaneo
    if pag is None:
        return res
    ocup = pag["ocupacion"]
    res["foto_ocupacion"] = round(ocup, 3)
    q = pag["esquinas"]
    lados = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    alto, ancho = img.shape[:2]
    # no cuadrícula: un recorte tan pequeño no es la página
    if max(lados) < (FONDO_LISO_LADO_MIN if pag.get("fondo_liso") else LADO_MIN_PAGINA) * max(alto, ancho):
        return res
    if min(lados) < 1.0:
        return res        # cuadrilátero degenerado (lado nulo): no es una página
    res["foto_perspectiva"] = round(max(lados[0] / lados[2], lados[2] / lados[0],
                                        lados[1] / lados[3], lados[3] / lados[1]), 3)
    limite = 0.985 if exif_camara else OCUPACION_MAX
    fondo_visible = ocup < limite
    if fondo_visible and _es_vineta(pag, img):
        res["foto_vineta"] = True
        return res            # escaneo plano con viñeteo: no hay hoja que enderezar (se trata como escaneo)
    res["foto"] = bool(fondo_visible)
    if res["foto"] and pag.get("fondo_liso"):
        res["foto_fondo_liso"] = True
    if res["foto"]:
        motivo = cuadrilatero_dudoso(img, pag, res["foto_perspectiva"], modelos_dir)
        if motivo:
            res["foto"] = False
            res["foto_descartada"] = motivo
            return res
    if res["foto"]:
        res["foto_solo_color"] = _solo_por_color(img)
        lados_papel = _lados_con_papel(img, pag.get("mascara"))
        if lados_papel:
            res["foto_borde_papel"] = lados_papel
    res["foto_esquinas"] = [[round(float(x), 1), round(float(y), 1)] for x, y in q]
    return res


# --------------------------- perspectiva (clásica) ---------------------------


def enderezar_perspectiva(img: np.ndarray, esquinas: np.ndarray) -> np.ndarray:
    """Recorta la página y la lleva a un rectángulo con una homografía.

    El tamaño de salida sale de los lados medios del cuadrilátero (sin agrandar).
    """
    q = _ordenar(np.asarray(esquinas, np.float32))
    ancho = int(round((np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2))
    alto = int(round((np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2))
    if ancho < 32 or alto < 32:
        return img.copy()
    destino = np.array([[0, 0], [ancho - 1, 0], [ancho - 1, alto - 1], [0, alto - 1]], np.float32)
    h = cv2.getPerspectiveTransform(q, destino)
    return cv2.warpPerspective(img, h, (ancho, alto), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


# ------------------------ curvatura + perspectiva (UVDoc) --------------------

# ONNX oficial PaddlePaddle/UVDoc_onnx (Apache-2.0), commit 3bcf5353…
UVDOC_ARCHIVO = "uvdoc.onnx"
UVDOC_SHA256 = "54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6"
_sesion_uvdoc: dict = {}
_candado_uvdoc = threading.Lock()


def ruta_uvdoc(modelos_dir: str | os.PathLike | None = None) -> str | None:
    """Ruta del ONNX de UVDoc o None si falta.

    Orden: ``LEGERE_UVDOC``, ``modelos_dir`` y las carpetas del resto de modelos ($LEGERE_MODELOS, ./modelos,
    junto al paquete). Sin estas últimas, una instalación con pip y ``modelos_dir=`` perdía el desabombado en silencio.
    """
    from legereocr.perfiles import candidatas_modelos

    candidatas = []
    if os.environ.get("LEGERE_UVDOC"):
        candidatas.append(os.environ["LEGERE_UVDOC"])
    if modelos_dir:
        candidatas.append(os.path.join(modelos_dir, UVDOC_ARCHIVO))
    candidatas += [os.path.join(c, UVDOC_ARCHIVO) for c in candidatas_modelos()]
    return next((c for c in candidatas if os.path.isfile(c)), None)


_MALLA_UVDOC = "auto.cast.40"       # rejilla (1, H, W, 2) en [-1, 1] que entra al GridSample final del grafo


def _con_malla(datos: bytes) -> bytes | None:
    """Los mismos bytes verificados con la rejilla de muestreo como SEGUNDA salida (cirugia del grafo en memoria; el
    archivo no se toca). ``None`` si el grafo no tiene ese tensor o falta ``onnx``."""
    try:
        import onnx
        modelo = onnx.load_from_string(datos)
        if not any(_MALLA_UVDOC in n.output for n in modelo.graph.node):
            return None
        modelo.graph.output.append(onnx.helper.make_tensor_value_info(_MALLA_UVDOC, onnx.TensorProto.FLOAT, None))
        return modelo.SerializeToString()
    except Exception:                                   # noqa: BLE001 - sin malla se cae al casco por pixeles
        return None


def _opciones_uvdoc():
    """Opciones de la sesión de UVDoc: sin arena de CPU ni patrón de memoria (salvo ``LEGERE_ARENA=1``). Con las opciones por
    defecto de ORT el arena retenía ~460 MB de activaciones (foto de 3200 px de lado largo) para el resto del proceso; sin él
    la salida es idéntica bit a bit y se devuelven al sistema al terminar cada ejecución (+4 % de tiempo en la red)."""
    import onnxruntime as ort

    from legereocr.motores.sesiones import _opciones_ligeras
    return _opciones_ligeras(ort)


def _sesion(ruta: str, malla: bool = False):
    if malla:
        clave = (ruta, "malla")
        if clave not in _sesion_uvdoc:
            base = _sesion(ruta)                        # verifica el sha256 y deja los bytes en la sesion normal
            with open(ruta, "rb") as f:
                datos = f.read()
            import hashlib
            if hashlib.sha256(datos).hexdigest() != UVDOC_SHA256:
                raise RuntimeError("uvdoc.onnx no coincide con el sha256 fijado")
            con = _con_malla(datos)
            from legereocr.motores.sesiones import abrir_sesion_bytes
            _sesion_uvdoc[clave] = abrir_sesion_bytes(con, _opciones_uvdoc()) if con is not None else base
        return _sesion_uvdoc[clave]
    sesion = _sesion_uvdoc.get(ruta)
    if sesion is not None:
        return sesion
    # Doble verificación con candado: dos workers con fotos a la vez cargaban
    # UVDoc dos veces (pico de RAM; una de las sesiones se descartaba).
    with _candado_uvdoc:
        sesion = _sesion_uvdoc.get(ruta)
        if sesion is None:
            import hashlib

            from legereocr.motores.sesiones import abrir_sesion_bytes
            with open(ruta, "rb") as f:
                datos = f.read()
            if hashlib.sha256(datos).hexdigest() != UVDOC_SHA256:
                raise RuntimeError("uvdoc.onnx no coincide con el sha256 fijado")
            # ORT recibe los MISMOS bytes verificados: reemplazar el archivo tras el hash no cambia nada.
            sesion = _sesion_uvdoc[ruta] = abrir_sesion_bytes(datos, _opciones_uvdoc())
    return sesion


def lado_maximo_pre() -> int:
    """Lado largo (px) por encima del cual las etapas caras de ``pre`` trabajan a escala reducida (D3-3, D3-4): el tope de
    trabajo de la ingesta (``LEGERE_MAX_LADO_IMG``, 3200 por defecto; sin tope, el doble), para que la ruta de ``analizar`` y
    ``mejorar`` no cambie. Solo actúa quien llama a ``pre.corregir`` directo con un ndarray más grande."""
    from legereocr.ingesta.imagenes import LADO_LARGO_OBJETIVO_PX, max_lado_trabajo
    tope = max_lado_trabajo()
    return max(LADO_LARGO_OBJETIVO_PX, tope) if tope > 0 else 2 * LADO_LARGO_OBJETIVO_PX


def _errores_ort() -> tuple:
    """Las excepciones de ejecución de ONNX Runtime (no heredan de ``RuntimeError``: ``Fail`` es una ``Exception`` a secas)."""
    try:
        import onnxruntime.capi.onnxruntime_pybind11_state as ort
    except Exception:                                   # noqa: BLE001
        return ()
    return tuple(getattr(ort, n) for n in ("Fail", "RuntimeException", "EngineError", "EPFail", "InvalidArgument") if hasattr(ort, n))


def _entrada_uvdoc(img: np.ndarray) -> tuple[np.ndarray, float]:
    """RGB float32 NCHW para UVDoc; si el lado largo pasa de ``lado_maximo_pre()``, la imagen se reduce (INTER_AREA) y se
    devuelve el factor (< 1)."""
    f = min(1.0, lado_maximo_pre() / max(img.shape[:2]))
    if f < 1.0:
        img = cv2.resize(img, (max(1, int(round(img.shape[1] * f))), max(1, int(round(img.shape[0] * f)))), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2RGB)
    return (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None], f


def _muestrear_con_malla(img: np.ndarray, malla: np.ndarray, franja: int = 512) -> np.ndarray:
    """Aplica a ``img`` (completa, BGR) la rejilla ``malla`` (h, w, 2) en [-1, 1] calculada a escala reducida: la rejilla se
    interpola bilineal a la resolución de ``img`` por franjas de filas y se muestrea con ``cv2.remap`` (relleno de ceros, como
    el GridSample del grafo)."""
    alto, ancho = img.shape[:2]
    h, w = malla.shape[:2]
    malla = np.ascontiguousarray(malla, np.float32)
    xs = (np.arange(ancho, dtype=np.float32) * ((w - 1) / max(1, ancho - 1)))[None, :]
    salida = np.empty_like(img)
    for y0 in range(0, alto, franja):
        y1 = min(alto, y0 + franja)
        ys = (np.arange(y0, y1, dtype=np.float32) * ((h - 1) / max(1, alto - 1)))[:, None]
        mx = np.broadcast_to(xs, (y1 - y0, ancho)).copy()
        my = np.broadcast_to(ys, (y1 - y0, ancho)).copy()
        gx = cv2.remap(malla[..., 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gy = cv2.remap(malla[..., 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sx = (gx + 1.0) * 0.5 * (ancho - 1)
        sy = (gy + 1.0) * 0.5 * (alto - 1)
        salida[y0:y1] = cv2.remap(img, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return salida


def _salida_de_red(y: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.clip(y.transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)[:, :, ::-1])


def _bgr3(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))


def desabombar(img: np.ndarray, modelos_dir=None) -> np.ndarray | None:
    """Endereza perspectiva y curvatura con UVDoc; None si el modelo no está disponible.

    La red recorta la página, quita el abombado y deja la salida a la resolución
    de la entrada (el muestreo de la rejilla se hace sobre la imagen completa). Con una imagen de lado largo mayor que
    ``lado_maximo_pre()`` (solo un llamador directo), la red corre sobre la imagen reducida y su rejilla se aplica a la completa.
    """
    ruta = ruta_uvdoc(modelos_dir)
    if ruta is None:
        return None
    x, f = _entrada_uvdoc(img)
    if f < 1.0:
        sal = _sesion(ruta, malla=True).run(None, {"image": x})
        if len(sal) > 1:
            return _muestrear_con_malla(_bgr3(img), sal[1][0])
        return cv2.resize(_salida_de_red(sal[0][0]), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    y = _sesion(ruta).run(None, {"image": x})[0][0].transpose(1, 2, 0)
    salida = np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8)[:, :, ::-1]
    return np.ascontiguousarray(salida)


def desabombar_con_malla(img: np.ndarray, modelos_dir=None) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Como ``desabombar`` y ademas la rejilla de muestreo (H, W, 2) en [-1, 1] (``None`` si el grafo no la expone).
    La salida es ``grid_sample(entrada, rejilla)`` con relleno de ceros: lo que cae fuera de la rejilla es vacio.
    Con una imagen mayor que ``lado_maximo_pre()`` la rejilla queda a la escala reducida (es relativa: [-1, 1])."""
    ruta = ruta_uvdoc(modelos_dir)
    if ruta is None:
        return None
    x, f = _entrada_uvdoc(img)
    sal = _sesion(ruta, malla=True).run(None, {"image": x})
    malla = sal[1][0] if len(sal) > 1 else None
    if f < 1.0:
        if malla is None:
            return cv2.resize(_salida_de_red(sal[0][0]), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR), None
        return _muestrear_con_malla(_bgr3(img), malla), malla
    return _salida_de_red(sal[0][0]), malla


def papel_mascara_activa() -> bool:
    """La mascara del papel que sale de la correccion de foto solo se calcula si se pide el fondo fuera del papel."""
    return _entorno.booleano("LEGERE_PAPEL_FUERA", False) and _entorno.booleano("LEGERE_PAPEL_MASCARA", True)


def mascara_papel_corregida(entrada_shape: tuple, esquinas, malla: np.ndarray, desplazo: tuple = (0, 0)) -> np.ndarray:
    """Mascara uint8 (255 = papel) del papel en las coordenadas de la salida de UVDoc, mapeada por la MISMA rejilla.

    ``esquinas``: cuadrilatero del papel en la imagen original; ``desplazo`` (dx, dy): relleno anadido por la izquierda/
    arriba antes de UVDoc. Lo que la rejilla toma de fuera del cuadro (vacio del desabombado) sale 0."""
    alto, ancho = entrada_shape[:2]
    m = np.zeros((alto, ancho), np.uint8)
    q = np.asarray(esquinas, np.float32) + np.array(desplazo, np.float32)
    cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 255)
    mx = ((malla[..., 0] + 1.0) * 0.5 * (ancho - 1)).astype(np.float32)
    my = ((malla[..., 1] + 1.0) * 0.5 * (alto - 1)).astype(np.float32)
    return cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def poligono_papel(mascara: np.ndarray, margen: float = 0.006) -> list[list[float]]:
    """Contorno simplificado (px de la imagen corregida) de la mayor region de papel de ``mascara`` (255 = papel),
    abierto ``margen`` (fraccion del lado mayor) hacia fuera para no morder el borde del texto. ``[]`` si no hay papel
    o si el papel es casi todo el cuadro (nada que recortar)."""
    alto, ancho = mascara.shape[:2]
    k = max(3, int(round(margen * max(alto, ancho))) * 2 + 1)
    m = cv2.dilate((mascara > 127).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return []
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.02 * alto * ancho or cv2.contourArea(c) > 0.995 * alto * ancho:
        return []
    c = cv2.approxPolyDP(c, 0.002 * max(alto, ancho), True)
    return [[float(x), float(y)] for x, y in c.reshape(-1, 2)]


# ------------------------------- iluminación --------------------------------


def normalizar_iluminacion(img: np.ndarray) -> np.ndarray:
    """Divide por el fondo de iluminación (flat-field) para quitar sombras de foto."""
    from .recetas import aplanar_fondo
    return aplanar_fondo(img)


def _modo_escala_uvdoc() -> str:
    return os.environ.get("LEGERE_FOTO_UVDOC_ESCALA", "").strip() or "0"


def _a_densidad_original(salida: np.ndarray, diag: dict, forma_entrada: tuple) -> np.ndarray:
    """UVDoc devuelve la página estirada a TODO el cuadro de entrada: una página que ocupa el 30 % del cuadro sale
    ampliada ~1.8x (y con otra proporción), borrosa por el remuestreo. Se devuelve a la densidad de píxeles de la foto
    original (tamaño del cuadrilátero de la página). Modo 0 (defecto actual): no se toca; 1: tamaño del cuadrilátero;
    2: solo la escala por la raíz de la ocupación (conserva la proporción de UVDoc)."""
    modo = _modo_escala_uvdoc()
    if modo == "0":
        return salida
    alto, ancho = salida.shape[:2]
    if modo == "1" and diag.get("foto_esquinas"):
        q = np.asarray(diag["foto_esquinas"], np.float32)
        wq = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2.0
        hq = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2.0
        nw, nh = int(round(min(wq, ancho))), int(round(min(hq, alto)))
    elif modo == "2" and diag.get("foto_ocupacion"):
        f = min(1.0, float(diag["foto_ocupacion"]) ** 0.5)
        nw, nh = int(round(ancho * f)), int(round(alto * f))
    else:
        return salida
    if nw < 32 or nh < 32 or (nw >= ancho and nh >= alto):
        return salida
    return cv2.resize(salida, (nw, nh), interpolation=cv2.INTER_AREA)


def _pad_activo() -> bool:
    """OPT-IN (``LEGERE_FOTO_PAD=1``): pierde en SmartDoc (colorpad +0.0234 [+0.0029, +0.0490]) y gana poco en tickets."""
    return _entorno.booleano("LEGERE_FOTO_PAD", False)


def _ampliar_borde_papel(img: np.ndarray, diag: dict) -> np.ndarray:
    """Si el papel toca el borde de la foto, UVDoc ve la página cortada y recorta el primer renglón (wr_d5fb: «USA
    GASOLINE» desaparecía). Se amplía el cuadro replicando el borde por los lados donde toca: la red ve papel que sigue."""
    lados = diag.get("foto_borde_papel") or []
    if not lados:
        return img
    p = int(round(PAD_BORDE_PAPEL * max(img.shape[:2])))
    if p < 1:
        return img
    return cv2.copyMakeBorder(img, p if "arriba" in lados else 0, p if "abajo" in lados else 0,
                              p if "izq" in lados else 0, p if "der" in lados else 0, cv2.BORDER_REPLICATE)


def corregir_foto(img: np.ndarray, diag: dict, modelos_dir=None) -> tuple[np.ndarray, list[str]]:
    """Aplica las piezas de foto según ``diag['foto']``; devuelve (imagen, pasos aplicados).

    Orden: UVDoc (perspectiva + curvatura); la homografía clásica solo con
    ``LEGERE_FOTO_PERSPECTIVA=1`` y sin modelo; luego iluminación (solo si hubo
    corrección geométrica y ``LEGERE_FOTO_SOMBRAS=1``). Con ``foto`` falsa devuelve la imagen tal cual (misma referencia).
    """
    if not diag.get("foto"):
        return img, []
    salida, pasos = img, []
    if diag.get("foto_fondo_liso") and diag.get("foto_esquinas"):
        # el papel segmentado sobre fondo liso: se recorta con margen ANTES de UVDoc (que ve la hoja entera y no un recibo perdido en la mesa)
        q = np.asarray(diag["foto_esquinas"], np.float32)
        h, w = img.shape[:2]
        pad = max(8, int(round(FONDO_LISO_PAD * float((q.max(0) - q.min(0)).max()))))
        x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - pad, 0)
        x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + pad, [w, h])
        if x1 - x0 >= 32 and y1 - y0 >= 32 and (x1 - x0) * (y1 - y0) < 0.9 * w * h:
            salida, pasos = img[y0:y1, x0:x1].copy(), ["recorte_papel"]
            diag["foto_esquinas_origen"] = diag["foto_esquinas"]
            diag["foto_esquinas"] = [[round(float(a) - x0, 1), round(float(b) - y0, 1)] for a, b in q]
            diag["foto_borde_papel"] = []
            diag["foto_recorte"] = [int(x0), int(y0), int(x1), int(y1)]
    if _activo("LEGERE_FOTO_CURVATURA"):
        entrada_uvdoc = _ampliar_borde_papel(salida, diag) if _pad_activo() else salida
        malla = None
        try:
            if papel_mascara_activa() and diag.get("foto_esquinas"):
                r = desabombar_con_malla(entrada_uvdoc, modelos_dir)
                d, malla = r if r is not None else (None, None)
            else:
                d = desabombar(entrada_uvdoc, modelos_dir)
        except (cv2.error, ValueError, ZeroDivisionError, MemoryError) + _errores_ort() as exc:
            d = None      # imagen degenerada para la red o fallo de ejecución de ORT (memoria): se deja tal cual, y se anota
            diag["foto_uvdoc_error"] = type(exc).__name__
        if d is not None:
            salida, pasos = d, pasos + ["uvdoc"]
            if malla is not None:
                lados = diag.get("foto_borde_papel") or []
                p = int(round(PAD_BORDE_PAPEL * max(img.shape[:2]))) if entrada_uvdoc is not img else 0
                mascara = mascara_papel_corregida(entrada_uvdoc.shape, diag["foto_esquinas"],
                                                  malla, (p if "izq" in lados else 0, p if "arriba" in lados else 0))
            salida = _a_densidad_original(salida, diag, entrada_uvdoc.shape[:2])
            if malla is not None:
                if mascara.shape[:2] != salida.shape[:2]:
                    mascara = cv2.resize(mascara, (salida.shape[1], salida.shape[0]), interpolation=cv2.INTER_AREA)
                diag["_papel_mascara"] = mascara
            if entrada_uvdoc is not img:
                diag["foto_pad"] = list(diag.get("foto_borde_papel") or [])
    if (not pasos and _entorno.booleano("LEGERE_FOTO_PERSPECTIVA", False)
            and diag.get("foto_esquinas")):
        salida = enderezar_perspectiva(salida, np.array(diag["foto_esquinas"], np.float32))
        pasos = ["perspectiva"]
    # las sombras solo se normalizan sobre la página ya recortada: sobre la foto
    # entera el fondo de mesa domina el flat-field y empeora (RESULTADOS-FOTOS)
    modo_sombras = os.environ.get("LEGERE_FOTO_SOMBRAS", "").strip()
    if pasos and modo_sombras == "1":
        salida = normalizar_iluminacion(salida)
        pasos.append("sombras")
    return salida, pasos

"""Códigos QR y de barras (QR, Data Matrix, PDF417, Aztec, EAN/UPC, Code 128/39/93, ITF, Codabar…).

Extra OPCIONAL ``[codigos]`` (``zxing-cpp``): import perezoso con receta si falta. Sin él, ``leer_codigos``
cae a ``cv2.QRCodeDetector`` (solo QR; ya viene con opencv) y avisa una vez. Medido en
``benchmark/codigos/medir.py`` (ver docs/DISENO.md).

ENTRADA HOSTIL: el contenido decodificado es TEXTO NO CONFIABLE (un QR puede traer cualquier cosa: una URL de
phishing, secuencias de escape, 1 MB de basura). Aquí nunca se interpreta, no se abre ni se resuelve nada;
se limita (``MAX_TEXTO`` caracteres, ``MAX_CODIGOS`` por página), se le quitan los caracteres de control y de
dirección bidireccional, y quien lo muestre debe escaparlo (hOCR/ALTO/Markdown/CSV) como el resto del texto.

Coordenadas: píxeles de la imagen que se pasa (la CORREGIDA de la página, como el resto de cajas).
"""
from __future__ import annotations
from . import _entorno


import logging
import os
import unicodedata
from dataclasses import asdict, dataclass

import numpy as np

_log = logging.getLogger("legereocr.codigos")

__all__ = ["Codigo", "leer_codigos", "disponible", "anotar_pagina", "MAX_TEXTO", "MAX_CODIGOS"]

def _entero_positivo_env(var: str, defecto: int) -> int:
    """Entero > 0 de ``var``; una errata (no entero, <= 0) avisa y rige el default, nunca tumba el import."""
    crudo = os.environ.get(var, "").strip()
    if not crudo:
        return defecto
    try:
        valor = int(crudo)
        if valor <= 0:
            raise ValueError("debe ser > 0")
    except ValueError as exc:
        _log.warning("%s=%r ignorada (%s): rige %d", var, crudo, exc, defecto)
        return defecto
    return valor


MAX_TEXTO = _entero_positivo_env("LEGERE_CODIGOS_MAX_TEXTO", 2048)
MAX_CODIGOS = _entero_positivo_env("LEGERE_CODIGOS_MAX", 64)
_MAX_LADO = 6000          # px: por encima se reduce antes de decodificar (acota tiempo y memoria)

# Simbologías que se buscan. Se dejan fuera las raras que, medido, aparecen como falsos positivos en tramas y
# fotos (DataBar apilado/expandido, Telepen, DXFilmEdge, MaxiCode).
_FORMATOS = ("QRCode|MicroQRCode|RMQRCode|DataMatrix|PDF417|Aztec|Code128|Code39|Code93|EAN13|EAN8|UPCA|UPCE|"
             "ITF|Codabar|DataBar|DataBarLimited")
_ANGULOS_FONDO = (10.0, -10.0, 20.0, -20.0)         # giros que el decodificador no cubre por sí mismo

_RECETA = ("la lectura completa de códigos necesita zxing-cpp (dependencia opcional): instálalo con "
           "pip install zxing-cpp  (extra codigos)")
_avisado = False


@dataclass(frozen=True)
class Codigo:
    tipo: str                                   # "QRCode", "EAN13", "Code128", "DataMatrix", "PDF417"…
    texto: str                                  # contenido decodificado: NO CONFIABLE, ya saneado
    caja: tuple[float, float, float, float]     # x0, y0, x1, y1 en px de la imagen
    motor: str                                  # "zxing" | "cv2"
    truncado: bool = False                      # el contenido pasó de MAX_TEXTO
    puntos: tuple = ()                          # esquinas ((x, y) ×4) del código, tal como las ve el motor

    def a_dict(self) -> dict:
        d = asdict(self)
        d["caja"] = [round(float(v), 1) for v in self.caja]
        d["puntos"] = [[round(float(x), 1), round(float(y), 1)] for x, y in self.puntos]
        return d


def _zxing():
    try:
        import zxingcpp
    except ImportError:
        return None
    return zxingcpp


def disponible() -> bool:
    """True si ``zxing-cpp`` está instalado (el extra ``[codigos]``)."""
    return _zxing() is not None


def receta() -> str:
    return _RECETA


def sanear(texto: str) -> tuple[str, bool]:
    """(texto sin controles ni marcas bidireccionales, truncado). Conserva salto de línea y tabulador."""
    limpio = []
    for c in texto:
        cat = unicodedata.category(c)
        if c in "\n\t" or (cat not in ("Cc", "Cf", "Cs", "Co") and c != "￾"):
            limpio.append(c)
        elif c == "\r":
            limpio.append("\n")
    s = "".join(limpio)
    return (s[:MAX_TEXTO], True) if len(s) > MAX_TEXTO else (s, False)


def _gris(imagen: np.ndarray) -> np.ndarray:
    import cv2
    if imagen.ndim == 3:
        return cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    return imagen


def _caja_de(posicion, escala: float, inversa=None):
    pts = [(posicion.top_left.x, posicion.top_left.y), (posicion.top_right.x, posicion.top_right.y),
           (posicion.bottom_right.x, posicion.bottom_right.y), (posicion.bottom_left.x, posicion.bottom_left.y)]
    if inversa is not None:
        pts = [(inversa[0, 0] * x + inversa[0, 1] * y + inversa[0, 2],
                inversa[1, 0] * x + inversa[1, 1] * y + inversa[1, 2]) for x, y in pts]
    pts = [(x / escala, y / escala) for x, y in pts]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys)), tuple(pts)


def _tipo(resultado) -> str:
    return getattr(resultado.format, "name", None) or str(resultado.format)


def _con_zxing(zx, gris: np.ndarray, escala: float, binarizador=None, angulo: float = 0.0) -> list[Codigo]:
    import cv2
    img = gris
    if escala != 1.0:
        interp = cv2.INTER_AREA if escala < 1 else cv2.INTER_CUBIC
        img = cv2.resize(gris, None, fx=escala, fy=escala, interpolation=interp)
    inversa = None
    if angulo:
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, 1.0)
        c, sn = abs(m[0, 0]), abs(m[0, 1])
        nw, nh = int(h * sn + w * c), int(h * c + w * sn)
        m[0, 2] += nw / 2 - w / 2
        m[1, 2] += nh / 2 - h / 2
        img = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=255)
        inversa = cv2.invertAffineTransform(m)
    kw = {"formats": zx.barcode_formats_from_str(_FORMATOS)}
    if binarizador is not None:
        kw["binarizer"] = binarizador
    salida = []
    for r in zx.read_barcodes(img, **kw):
        try:
            caja, pts = _caja_de(r.position, escala, inversa)
        except Exception:                                 # posición degenerada: se descarta
            continue
        texto, trunc = sanear(r.text)
        salida.append(Codigo(_tipo(r), texto, caja, "zxing", trunc, pts))
    return salida


def _con_cv2(gris: np.ndarray) -> list[Codigo]:
    import cv2
    det = cv2.QRCodeDetector()
    salida = []
    try:
        ok, textos, puntos, _ = det.detectAndDecodeMulti(gris)
    except cv2.error:
        return []
    if not ok or puntos is None:
        return []
    for texto, pts in zip(textos, puntos):
        if not texto:
            continue
        xs, ys = pts[:, 0], pts[:, 1]
        t, trunc = sanear(texto)
        salida.append(Codigo("QRCode", t, (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
                             "cv2", trunc, tuple((float(x), float(y)) for x, y in pts)))
    return salida


def _mismo(a: Codigo, b: Codigo) -> bool:
    if a.tipo != b.tipo or a.texto != b.texto:
        return False
    ix = min(a.caja[2], b.caja[2]) - max(a.caja[0], b.caja[0])
    iy = min(a.caja[3], b.caja[3]) - max(a.caja[1], b.caja[1])
    return ix > 0 and iy > 0


def leer_codigos(imagen: np.ndarray, *, a_fondo: bool = True) -> list[Codigo]:
    """Códigos de la imagen (BGR o gris). Nunca lanza por una imagen rara: devuelve lo que pudo leer.

    ``a_fondo``: si la pasada normal no encuentra nada, reintenta ampliada ×2 y con el binarizador global
    (rescata códigos pequeños o de poco contraste) y girado ±10°/±20° (PDF417 y 1D inclinados). Se desactiva con ``LEGERE_CODIGOS_FONDO=0``.
    """
    global _avisado
    if imagen is None or imagen.size == 0:
        return []
    gris = _gris(np.ascontiguousarray(imagen))
    escala0 = 1.0
    if max(gris.shape[:2]) > _MAX_LADO:
        import cv2
        escala0 = _MAX_LADO / max(gris.shape[:2])
        gris = cv2.resize(gris, None, fx=escala0, fy=escala0, interpolation=cv2.INTER_AREA)
    zx = _zxing()
    encontrados: list[Codigo] = []
    try:
        if zx is None:
            if not _avisado:
                _log.warning("%s; se usa cv2 (solo QR)", _RECETA)
                _avisado = True
            encontrados = _con_cv2(gris)
        else:
            pasadas = [(1.0, None, 0.0)]
            if a_fondo and _entorno.booleano("LEGERE_CODIGOS_FONDO", True):
                pasadas += [(2.0, None, 0.0), (1.0, zx.Binarizer.GlobalHistogram, 0.0), (0.5, None, 0.0)]
                pasadas += [(1.0, None, a) for a in _ANGULOS_FONDO]
            for k, (esc, binar, ang) in enumerate(pasadas):
                if k > 0 and encontrados:
                    break
                if esc > 1 and max(gris.shape[:2]) * esc > _MAX_LADO:
                    continue
                for c in _con_zxing(zx, gris, esc, binar, ang):
                    if not any(_mismo(c, e) for e in encontrados):
                        encontrados.append(c)
            if not encontrados and a_fondo:
                encontrados = [c for c in _con_cv2(gris)]
    except Exception as exc:                              # el decodificador es C++ sobre entrada hostil
        _log.warning("lectura de códigos omitida: %s", exc)
        return []
    encontrados = encontrados[:MAX_CODIGOS]
    if escala0 != 1.0:
        encontrados = [Codigo(c.tipo, c.texto, tuple(v / escala0 for v in c.caja), c.motor, c.truncado,
                              tuple((x / escala0, y / escala0) for x, y in c.puntos)) for c in encontrados]
    encontrados.sort(key=lambda c: (c.caja[1], c.caja[0]))
    return encontrados


def codigos_activos(pedido: bool = False) -> bool:
    """Interruptor: ``LEGERE_CODIGOS`` manda sobre el parámetro (0 apaga, otro valor no vacío enciende)."""
    v = _entorno.interruptor("LEGERE_CODIGOS")
    if v is not None:
        return v
    return bool(pedido)


def anotar_pagina(pagina, imagen: np.ndarray) -> None:
    """Deja los códigos en ``Pagina.diagnostico["codigos"]`` (solo si hay alguno). Nunca lanza."""
    try:
        cods = leer_codigos(imagen)
        if cods:
            pagina.diagnostico["codigos"] = [c.a_dict() for c in cods]
    except Exception as exc:
        _log.warning("página %s: códigos omitidos: %s", getattr(pagina, "indice", "?"), exc)

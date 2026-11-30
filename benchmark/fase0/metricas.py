"""Métricas de calidad OCR sobre el corpus fase 0: CER, WER y alineación por línea.

Todo se calcula sobre texto NORMALIZADO. La normalización es el contrato de
estas métricas y se aplica SIEMPRE por dentro (no hace falta pre-normalizar):

1. **NFC** (``unicodedata.normalize``): una "á" descompuesta (a + U+0301) y la
   compuesta cuentan como el mismo carácter — pypdfium2 y el charset del rec
   pueden diferir en la forma, y eso no es un error de OCR.
2. **Tildes y eñes SE CONSERVAN**: en español, perder una tilde ES un error de
   reconocimiento y queremos medirlo (no se hace strip de diacríticos).
3. **Case-SENSITIVE**: confundir la caja ("ACTA" → "Acta") es un error real del
   reconocedor y cuenta como tal.
4. Saltos de línea unificados (``\\r\\n``/``\\r`` → ``\\n``); cada línea se
   recorta y los espacios/tabs internos se colapsan a UNO; las líneas vacías
   desaparecen.
5. Para CER/WER el documento se aplana uniendo las líneas con UN espacio:
   partir una línea en dos no es error si el ORDEN de lectura global se
   conserva — y un orden de lectura roto SÍ penaliza, como debe.

Definiciones (convención estándar, divisor = longitud del ground truth):

- ``CER = Levenshtein(gt, ocr) / len(gt)`` sobre caracteres. **Sin tope**:
  puede superar 1.0 si el OCR inserta más caracteres que los que tiene el GT
  (señal útil de GT sucio o texto fantasma). GT vacío: 0.0 si el OCR también
  está vacío; si no, el número de caracteres insertados (divisor 1).
- ``WER`` igual pero sobre la secuencia de palabras (tokens separados por
  espacio tras normalizar).

La **alineación por línea** (``alinear_lineas``) empareja líneas GT con líneas
OCR por similitud Levenshtein normalizada (asignación 1:1 golosa de mayor a
menor similitud, con umbral mínimo) y produce por línea OCR el par
``(confianza, correcta sí/no)`` — el insumo crudo de la calibración de
confianza. Limitación documentada: si el OCR fusiona dos líneas GT en una (o
parte una en dos), el 1:1 la marcará ``correcta=False`` aunque el texto sea
bueno — las parejas de calibración son conservadoras por diseño.

Dependencias: ``rapidfuzz`` (extra ``benchmark`` del pyproject) y numpy.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Sequence

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

# Umbral por defecto para considerar emparejadas una línea GT y una OCR:
# similitud Levenshtein normalizada >= 0.5 (la mitad de los caracteres bien).
UMBRAL_EMPAREJADO = 0.5

# Cualquier blanco que no sea salto de linea (incluye NBSP y espacios finos
# unicode, frecuentes en capas de texto nativas) colapsa a UN espacio ASCII.
_ESPACIOS = re.compile(r"[^\S\n]+")


# ------------------------------- normalización -------------------------------


def normalizar_lineas(texto: str) -> list[str]:
    """Líneas normalizadas del texto (contrato de las métricas; ver módulo).

    NFC + saltos unificados + strip por línea + espacios internos colapsados +
    líneas vacías fuera. No toca tildes ni caja.
    """
    if not texto:
        return []
    texto = unicodedata.normalize("NFC", texto)
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    lineas = []
    for cruda in texto.split("\n"):
        linea = _ESPACIOS.sub(" ", cruda).strip()
        if linea:
            lineas.append(linea)
    return lineas


def normalizar(texto: str) -> str:
    """Texto normalizado conservando los saltos de línea (una línea por línea)."""
    return "\n".join(normalizar_lineas(texto))


def _plano(texto: str) -> str:
    """Documento aplanado para CER/WER: líneas normalizadas unidas por UN espacio."""
    return " ".join(normalizar_lineas(texto))


# --------------------------------- CER / WER ---------------------------------


def cer(gt: str, ocr: str) -> float:
    """Character Error Rate: ediciones Levenshtein / caracteres del GT normalizado."""
    gt_plano, ocr_plano = _plano(gt), _plano(ocr)
    distancia = Levenshtein.distance(gt_plano, ocr_plano)
    return distancia / max(1, len(gt_plano))


def wer(gt: str, ocr: str) -> float:
    """Word Error Rate: ediciones Levenshtein sobre palabras / palabras del GT."""
    gt_palabras = _plano(gt).split()
    ocr_palabras = _plano(ocr).split()
    distancia = Levenshtein.distance(gt_palabras, ocr_palabras)
    return distancia / max(1, len(gt_palabras))


# --------------------------- alineación por línea ----------------------------


@dataclass(frozen=True)
class ParLinea:
    """Una línea OCR con su mejor línea GT (o sin pareja si ``indice_gt is None``)."""

    indice_ocr: int
    texto_ocr: str                 # normalizado
    confianza: float
    indice_gt: int | None          # índice en las líneas GT normalizadas
    texto_gt: str | None           # normalizado
    similitud: float               # Levenshtein normalizada [0,1]; 0.0 sin pareja
    cer_linea: float | None        # None sin pareja
    correcta: bool                 # texto normalizado idéntico al GT emparejado


@dataclass(frozen=True)
class AlineacionLineas:
    """Resultado de ``alinear_lineas``: pares por línea OCR + GT sin emparejar."""

    pares: list[ParLinea]
    lineas_gt: list[str]                       # GT normalizado (referencia de índices)
    gt_sin_emparejar: list[int] = field(default_factory=list)

    def pares_calibracion(self) -> list[tuple[float, bool]]:
        """Insumo de la calibración: ``(confianza, correcta)`` por línea OCR."""
        return [(par.confianza, par.correcta) for par in self.pares]


def alinear_lineas(gt: str | Sequence[str],
                   ocr_lineas: Sequence[tuple[str, float]],
                   umbral: float = UMBRAL_EMPAREJADO) -> AlineacionLineas:
    """Empareja 1:1 líneas GT con líneas OCR por similitud Levenshtein.

    - ``gt``: texto multilínea o lista de líneas GT (se normaliza por dentro).
    - ``ocr_lineas``: pares ``(texto, confianza)`` por línea OCR, en orden de
      lectura. Las líneas OCR que normalizan a vacío se descartan.
    - ``umbral``: similitud normalizada mínima para aceptar una pareja; por
      debajo, la línea OCR queda sin pareja (``correcta=False``).

    Asignación golosa de mayor a menor similitud (1:1: cada línea GT se usa a
    lo sumo una vez). Suficiente y determinista para páginas (<~500 líneas);
    los desempates caen en el par de índices más bajo.
    """
    if isinstance(gt, str):
        lineas_gt = normalizar_lineas(gt)
    else:
        lineas_gt = [n for linea in gt for n in normalizar_lineas(linea)]

    entradas: list[tuple[int, str, float]] = []   # (índice original, norm, conf)
    for i, (texto, confianza) in enumerate(ocr_lineas):
        norm = " ".join(normalizar_lineas(texto))
        if norm:
            entradas.append((i, norm, float(confianza)))

    asignacion: dict[int, int] = {}               # posición en entradas -> índice GT
    similitudes: dict[int, float] = {}
    if lineas_gt and entradas:
        matriz = process.cdist([e[1] for e in entradas], lineas_gt,
                               scorer=Levenshtein.normalized_similarity)
        candidatos = [(float(matriz[f, c]), f, c)
                      for f in range(matriz.shape[0])
                      for c in range(matriz.shape[1])
                      if matriz[f, c] >= umbral]
        # Mayor similitud primero; el par (f, c) más bajo desempata (determinista).
        candidatos.sort(key=lambda t: (-t[0], t[1], t[2]))
        gt_libres = set(range(len(lineas_gt)))
        for sim, f, c in candidatos:
            if f in asignacion or c not in gt_libres:
                continue
            asignacion[f] = c
            similitudes[f] = sim
            gt_libres.discard(c)

    pares: list[ParLinea] = []
    for pos, (i, norm, confianza) in enumerate(entradas):
        c = asignacion.get(pos)
        if c is None:
            pares.append(ParLinea(indice_ocr=i, texto_ocr=norm, confianza=confianza,
                                  indice_gt=None, texto_gt=None, similitud=0.0,
                                  cer_linea=None, correcta=False))
        else:
            texto_gt = lineas_gt[c]
            distancia = Levenshtein.distance(texto_gt, norm)
            pares.append(ParLinea(
                indice_ocr=i, texto_ocr=norm, confianza=confianza,
                indice_gt=c, texto_gt=texto_gt, similitud=similitudes[pos],
                cer_linea=distancia / max(1, len(texto_gt)),
                correcta=norm == texto_gt))

    emparejadas = set(asignacion.values())
    sin_emparejar = [c for c in range(len(lineas_gt)) if c not in emparejadas]
    return AlineacionLineas(pares=pares, lineas_gt=lineas_gt,
                            gt_sin_emparejar=sin_emparejar)

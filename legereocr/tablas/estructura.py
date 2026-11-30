"""Estructura de tabla con SLANet-plus (RapidTable) sobre ONNX: tokens HTML → rejilla.

Pre/post-proceso EXACTO de RapidTable (rapid_table/table_structure/pp_structure/,
leído del repo RapidAI/RapidTable en jun 2026):

* pre: ``ratio = 488 / max(h, w)`` (SIN tope: los recortes chicos se AGRANDAN),
  resize a ``(int(w*ratio), int(h*ratio))``, normalización ImageNet sobre el
  array BGR/255 tal cual (convención PaddleOCR, sin reordenar canales), pad con
  ceros a lienzo 488x488 anclado arriba-izquierda, NCHW float32. Entrada ``x``.
* salidas: ``[B,T,8]`` (bbox de celda: 4 esquinas x1,y1..x4,y4 normalizadas al
  lienzo) y ``[B,T,50]`` (probabilidades de token de estructura, ya softmax).
* decodificación (``TableLabelDecode``): vocabulario embebido en el metadato
  ``character`` del ONNX (48 tokens; el de slanet-plus YA trae ``<td></td>`` y
  no trae ``<td>`` suelto, así que el ``merge_no_span_structure`` de RapidTable
  es no-op aquí) + ``sos`` al frente y ``eos`` al final → 50 clases. argmax por
  paso; se corta en ``eos``; los tokens ``<td`` / ``<td></td>`` aportan bbox.
* bboxes (convención ESPECÍFICA de slanet-plus, ``rescale_cell_bboxes``):
  coordenada_px = valor_normalizado × max(h, w) del RECORTE original — la
  combinación de su ``_bbox_decode`` (× w,h) con el reescalado 488/(lado×ratio)
  se reduce algebraicamente a eso. Verificado empíricamente con una tabla
  sintética: 16/16 celdas con bboxes en las posiciones dibujadas.

La rejilla lógica (fila/columna/rowspan/colspan) se construye del flujo de
tokens con el algoritmo estándar de ocupación (avanzar columna saltando las
ocupadas por rowspans previos). La sesión ONNX carga PEREZOSA.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from legereocr.motores.sesiones import crear_sesion

_log = logging.getLogger("legereocr.tablas.estructura")

LADO_SLANET = 488
LADO_SLANEXT = 512
# Vocabulario de estructura de la familia SLANet (48 tokens; el mismo en SLANet-plus y SLANeXt wired/wireless,
# verificado contra sus inference.yml). SLANeXt no lo embebe en el ONNX.
VOCAB_SLANET = (
    '<thead>', '</thead>', '<tbody>', '</tbody>', '<tr>', '</tr>', '<td>', '<td', '>', '</td>',
    ' colspan="2"', ' colspan="3"', ' colspan="4"', ' colspan="5"', ' colspan="6"',
    ' colspan="7"', ' colspan="8"', ' colspan="9"', ' colspan="10"', ' colspan="11"',
    ' colspan="12"', ' colspan="13"', ' colspan="14"', ' colspan="15"', ' colspan="16"',
    ' colspan="17"', ' colspan="18"', ' colspan="19"', ' colspan="20"', ' rowspan="2"',
    ' rowspan="3"', ' rowspan="4"', ' rowspan="5"', ' rowspan="6"', ' rowspan="7"',
    ' rowspan="8"', ' rowspan="9"', ' rowspan="10"', ' rowspan="11"', ' rowspan="12"',
    ' rowspan="13"', ' rowspan="14"', ' rowspan="15"', ' rowspan="16"', ' rowspan="17"',
    ' rowspan="18"', ' rowspan="19"', ' rowspan="20"',
)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_TOKENS_TD = ("<td", "<td></td>")
_RE_SPAN = re.compile(r'(colspan|rowspan)="(\d+)"')
# Tope de pasos del decoder ante una salida degenerada sin eos.
_MAX_FILAS = 512


@dataclass
class CeldaEstructura:
    """Celda lógica de la rejilla SLANet, con bbox en píxeles del RECORTE."""

    fila: int
    columna: int
    rowspan: int = 1
    colspan: int = 1
    caja: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # x0,y0,x1,y1
    confianza: float = 0.0          # prob del token de estructura de la celda
    es_encabezado: bool = False     # dentro de <thead>


@dataclass
class RejillaTabla:
    """Resultado de SLANet sobre un recorte: rejilla lógica + confianza global."""

    n_filas: int
    n_columnas: int
    celdas: list[CeldaEstructura]
    confianza: float                # media de las probs de todos los tokens
    tokens: list[str] = field(default_factory=list)  # flujo crudo (depuración)
    dims_entera: tuple[int, int] | None = None       # filas x columnas de la lectura entera, si esta salió de bandas


class EstructuraSLANet:
    """SLANet-plus: recorte BGR de una tabla → ``RejillaTabla`` (sesión perezosa)."""

    def __init__(self, ruta_onnx: str | Path, perfil=None, *,
                 vocabulario: list[str] | None = None, lado: int = LADO_SLANET,
                 bbox_por_eje: bool = False):
        """``vocabulario``/``lado``: para modelos hermanos (SLANeXt: lienzo 512 y
        vocabulario del ``inference.yml``, sin metadato embebido)."""
        self._ruta = Path(ruta_onnx)
        self._perfil = perfil
        self._lado = int(lado)
        # SLANet-plus normaliza por max(h, w); SLANeXt por cada eje (x*ancho, y*alto): medido en pubtabnet
        self._bbox_por_eje = bool(bbox_por_eje)
        self._vocab_externo = list(vocabulario) if vocabulario else None
        self._candado = threading.Lock()
        self._sesion = None
        self._vocab: list[str] | None = None     # ["sos", *48 tokens, "eos"]

    def _asegurar_sesion(self):
        if self._sesion is None:
            with self._candado:
                if self._sesion is None:
                    sesion = crear_sesion(self._ruta, self._perfil)
                    meta = sesion.get_modelmeta().custom_metadata_map or {}
                    crudo = meta.get("character", "")
                    tokens = (list(self._vocab_externo) if self._vocab_externo
                              else [t for t in crudo.splitlines() if t])
                    if not tokens:
                        raise ValueError(
                            f"El ONNX {self._ruta.name} no embebe el vocabulario "
                            "de estructura (metadato 'character'): no es el "
                            "slanet-plus.onnx de RapidTable")
                    # merge_no_span_structure de RapidTable (no-op con el vocab
                    # embebido de slanet-plus, pero se replica por fidelidad).
                    if "<td></td>" not in tokens:
                        tokens.append("<td></td>")
                    if "<td>" in tokens:
                        tokens.remove("<td>")
                    self._vocab = ["sos", *tokens, "eos"]
                    self._sesion = sesion
        return self._sesion

    # ------------------------------ pre/inferencia ------------------------------

    def _preprocesar(self, recorte_bgr: np.ndarray) -> np.ndarray:
        alto, ancho = recorte_bgr.shape[:2]
        ratio = self._lado / float(max(alto, ancho))
        alto_r = max(1, int(alto * ratio))
        ancho_r = max(1, int(ancho * ratio))
        # INTER_AREA al reducir: el bilineal por defecto aliasa los recortes grandes (x3-x6 hacia 488)
        redim = cv2.resize(recorte_bgr, (ancho_r, alto_r),
                           interpolation=cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_LINEAR)
        norm = (redim.astype(np.float32) / 255.0 - _MEAN) / _STD
        lienzo = np.zeros((self._lado, self._lado, 3), dtype=np.float32)
        lienzo[:alto_r, :ancho_r, :] = norm
        return np.ascontiguousarray(lienzo.transpose(2, 0, 1)[np.newaxis, ...])

    def rejilla(self, recorte_bgr: np.ndarray) -> RejillaTabla:
        """Tokens de estructura + bboxes de celda del recorte → rejilla lógica."""
        if recorte_bgr is None or recorte_bgr.size == 0:
            return RejillaTabla(0, 0, [], 0.0)
        if recorte_bgr.ndim == 2:
            recorte_bgr = cv2.cvtColor(recorte_bgr, cv2.COLOR_GRAY2BGR)
        alto, ancho = recorte_bgr.shape[:2]

        sesion = self._asegurar_sesion()
        entrada = self._preprocesar(recorte_bgr)
        nombre = sesion.get_inputs()[0].name
        bboxes, probs = sesion.run(None, {nombre: entrada})

        return self._decodificar(np.asarray(bboxes)[0], np.asarray(probs)[0],
                                 alto, ancho)

    # ------------------------------ decodificación ------------------------------

    def _decodificar(self, bboxes: np.ndarray, probs: np.ndarray,
                     alto: int, ancho: int) -> RejillaTabla:
        vocab = self._vocab
        assert vocab is not None
        fin = len(vocab) - 1
        indices = probs.argmax(axis=1)
        maximos = probs.max(axis=1)
        # Convención slanet-plus: normalizado×max(h,w) = píxel del recorte.
        escala_x, escala_y = ((float(ancho), float(alto)) if self._bbox_por_eje
                              else (float(max(alto, ancho)),) * 2)

        tokens: list[str] = []
        confs: list[float] = []
        datos_td: list[tuple[tuple, float]] = []   # (caja, conf) POR td emitido
        for paso, idx in enumerate(indices):
            if paso > 0 and idx == fin:
                break
            if idx == 0 or idx == fin:          # sos/eos intermedios: ignorar
                continue
            token = vocab[idx]
            conf = float(maximos[paso])
            tokens.append(token)
            confs.append(conf)
            if token in _TOKENS_TD:
                b8 = bboxes[paso]
                xs, ys = b8[0::2] * escala_x, b8[1::2] * escala_y
                caja = (float(np.clip(xs.min(), 0, ancho)),
                        float(np.clip(ys.min(), 0, alto)),
                        float(np.clip(xs.max(), 0, ancho)),
                        float(np.clip(ys.max(), 0, alto)))
                datos_td.append((caja, conf))

        # datos_td entra al constructor de la rejilla para que el emparejado
        # bbox↔celda sobreviva a tds DESCARTADOS (un td antes del primer <tr>
        # consumiría su bbox igualmente; un zip externo correría todos los
        # bboxes siguientes una posición).
        celdas = _rejilla_desde_tokens(tokens, datos_td)
        n_filas = max((c.fila + c.rowspan for c in celdas), default=0)
        n_cols = max((c.columna + c.colspan for c in celdas), default=0)
        confianza = float(np.mean(confs)) if confs else 0.0
        return RejillaTabla(n_filas, n_cols, celdas, confianza, tokens)


class ClasificadorTabla:
    """PP-LCNet x1.0 de Paddle: ¿tabla con reglas (``wired``) o sin ellas (``wireless``)?

    Pre: lado corto a 256, recorte central 224, ImageNet sobre RGB (medido en TabRecSet: 20/20 de
    ``all-line`` salen wired con RGB, 19/20 con BGR). Salida: 2 logits (0 wired, 1 wireless).
    """

    def __init__(self, ruta_onnx: str | Path, perfil=None):
        self._ruta = Path(ruta_onnx)
        self._perfil = perfil
        self._candado = threading.Lock()
        self._sesion = None

    def _asegurar_sesion(self):
        if self._sesion is None:
            with self._candado:
                if self._sesion is None:
                    self._sesion = crear_sesion(self._ruta, self._perfil)
        return self._sesion

    def con_reglas(self, recorte_bgr: np.ndarray) -> bool:
        if recorte_bgr is None or recorte_bgr.size == 0:
            return False
        if recorte_bgr.ndim == 2:
            recorte_bgr = cv2.cvtColor(recorte_bgr, cv2.COLOR_GRAY2BGR)
        alto, ancho = recorte_bgr.shape[:2]
        r = 256.0 / min(alto, ancho)
        im = cv2.resize(recorte_bgr, (max(224, int(round(ancho * r))), max(224, int(round(alto * r)))))
        y, x = (im.shape[0] - 224) // 2, (im.shape[1] - 224) // 2
        im = im[y:y + 224, x:x + 224, ::-1]
        entrada = ((im.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)[None]
        sesion = self._asegurar_sesion()
        logits = np.asarray(sesion.run(None, {sesion.get_inputs()[0].name: np.ascontiguousarray(entrada)})[0])[0]
        return bool(logits[0] > logits[1])


class DetectorCeldas:
    """RT-DETR-L de celdas de Paddle (wired o wireless): recorte BGR -> cajas de celda ``x0,y0,x1,y1``.

    Pre: resize 640x640 (cubico, sin conservar proporcion), RGB / 255, entradas ``im_shape`` y
    ``scale_factor``. El grafo ya trae el postproceso: filas ``[clase, score, x0, y0, x1, y1]`` en pixeles
    del recorte. Umbral 0.3 y NMS por IoU 0.3 (los de ``TableRecognitionPipelineV2``).
    """

    UMBRAL = 0.3
    IOU_NMS = 0.3

    def __init__(self, ruta_onnx: str | Path, perfil=None):
        self._ruta = Path(ruta_onnx)
        self._perfil = perfil
        self._candado = threading.Lock()
        self._sesion = None

    def _asegurar_sesion(self):
        if self._sesion is None:
            with self._candado:
                if self._sesion is None:
                    self._sesion = crear_sesion(self._ruta, self._perfil)
        return self._sesion

    def celdas(self, recorte_bgr: np.ndarray) -> list[tuple[float, float, float, float]]:
        return [c[:4] for c in self.celdas_con_puntaje(recorte_bgr)]

    def celdas_con_puntaje(self, recorte_bgr: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        """Como ``celdas`` pero con el puntaje del detector como quinto valor."""
        if recorte_bgr is None or recorte_bgr.size == 0:
            return []
        if recorte_bgr.ndim == 2:
            recorte_bgr = cv2.cvtColor(recorte_bgr, cv2.COLOR_GRAY2BGR)
        alto, ancho = recorte_bgr.shape[:2]
        im = cv2.resize(recorte_bgr, (640, 640), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
        entrada = np.ascontiguousarray((im.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
        sesion = self._asegurar_sesion()
        nombres = {i.name for i in sesion.get_inputs()}
        alimento = {"image": entrada}
        if "im_shape" in nombres:
            alimento["im_shape"] = np.array([[640.0, 640.0]], dtype=np.float32)
        if "scale_factor" in nombres:
            alimento["scale_factor"] = np.array([[640.0 / alto, 640.0 / ancho]], dtype=np.float32)
        salida = np.asarray(sesion.run(None, alimento)[0])
        filas = salida[salida[:, 1] > self.UMBRAL]
        return _nms([(float(f[2]), float(f[3]), float(f[4]), float(f[5]), float(f[1])) for f in filas],
                    self.IOU_NMS, ancho, alto)


def _nms(cajas: list[tuple], umbral_iou: float, ancho: int, alto: int) -> list[tuple[float, float, float, float, float]]:
    cajas = sorted(cajas, key=lambda c: -c[4])
    elegidas: list[tuple] = []
    for c in cajas:
        c = (max(0.0, c[0]), max(0.0, c[1]), min(float(ancho), c[2]), min(float(alto), c[3]), c[4])
        area = max(0.0, c[2] - c[0]) * max(0.0, c[3] - c[1])
        if area <= 0:
            continue
        ok = True
        for e in elegidas:
            iw = min(c[2], e[2]) - max(c[0], e[0])
            ih = min(c[3], e[3]) - max(c[1], e[1])
            if iw > 0 and ih > 0:
                inter = iw * ih
                a2 = (e[2] - e[0]) * (e[3] - e[1])
                if inter / (area + a2 - inter) > umbral_iou:
                    ok = False
                    break
        if ok:
            elegidas.append(c)
    return elegidas


def reasignar_cajas(rejilla: RejillaTabla, cajas: list[tuple]) -> RejillaTabla | None:
    """Pone a cada celda de la rejilla (estructura de SLANeXt) la caja del detector de celdas.

    Las cajas se ordenan como Paddle (``sort_table_cells_boxes``: bandas por Y con tolerancia de medio
    alto mediano, luego por X) y se emparejan por orden con los ``td`` en orden de emision; exige IGUAL
    cantidad. ``None`` si no cuadra (el llamador conserva la rejilla de SLANet-plus).
    """
    if not rejilla.celdas or len(cajas) != len(rejilla.celdas):
        return None
    altos = sorted(c[3] - c[1] for c in cajas)
    tol = 0.5 * max(1.0, altos[len(altos) // 2])
    por_y = sorted(cajas, key=lambda c: c[1])
    filas: list[list[tuple]] = []
    y_ref = None
    for c in por_y:
        if y_ref is None or abs(c[1] - y_ref) > tol:
            filas.append([])
            y_ref = c[1]
        filas[-1].append(c)
    ordenadas = [c for fila in filas for c in sorted(fila, key=lambda c: c[0])]
    celdas = sorted(rejilla.celdas, key=lambda c: (c.fila, c.columna))
    from dataclasses import replace as _replace
    nuevas = [_replace(c, caja=tuple(ordenadas[i])) for i, c in enumerate(celdas)]
    return RejillaTabla(rejilla.n_filas, rejilla.n_columnas, nuevas, rejilla.confianza, rejilla.tokens)


def _rejilla_desde_tokens(tokens: list[str],
                          datos_td: list[tuple[tuple, float]] | None = None,
                          ) -> list[CeldaEstructura]:
    """Flujo de tokens HTML → celdas lógicas con ocupación de spans.

    Algoritmo estándar: ``<tr>`` abre fila; cada celda se coloca en la primera
    columna LIBRE de su fila (las ocupadas por ``rowspan`` de filas previas se
    saltan) y marca su huella ``rowspan×colspan``. ``<thead>``/``</thead>``
    acotan las celdas de encabezado.

    ``datos_td``: ``(caja, conf)`` por CADA td del flujo, en orden de emisión —
    el k-ésimo td consume ``datos_td[k]`` aunque se descarte (estructura
    corrupta: td antes del primer ``<tr>``), para que el resto no se corra.
    """
    celdas: list[CeldaEstructura] = []
    ocupadas: set[tuple[int, int]] = set()
    fila = -1
    columna = 0
    en_thead = False
    n_td = 0
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == "<thead>":
            en_thead = True
        elif token == "</thead>":
            en_thead = False
        elif token == "<tr>":
            fila += 1
            columna = 0
        elif token in _TOKENS_TD:
            caja, conf = ((0.0, 0.0, 0.0, 0.0), 0.0)
            if datos_td and n_td < len(datos_td):
                caja, conf = datos_td[n_td]
            n_td += 1
            rowspan = colspan = 1
            if token == "<td":
                # Atributos hasta el token ">" (p. ej. ' colspan="2"').
                j = i + 1
                while j < len(tokens) and tokens[j] != ">":
                    m = _RE_SPAN.search(tokens[j])
                    if m:
                        valor = max(1, int(m.group(2)))
                        if m.group(1) == "colspan":
                            colspan = valor
                        else:
                            rowspan = valor
                    j += 1
                i = j  # el bucle externo avanza después del ">"
            if 0 <= fila < _MAX_FILAS:
                while (fila, columna) in ocupadas:
                    columna += 1
                for df in range(rowspan):
                    for dc in range(colspan):
                        ocupadas.add((fila + df, columna + dc))
                celdas.append(CeldaEstructura(fila=fila, columna=columna,
                                              rowspan=rowspan, colspan=colspan,
                                              caja=caja, confianza=conf,
                                              es_encabezado=en_thead))
                columna += colspan
        i += 1
    return celdas

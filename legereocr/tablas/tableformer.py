"""TableFormer (IBM, docling-models) sobre ONNX Runtime: recorte BGR de una tabla -> ``RejillaTabla``. SIN torch.

Opt-in (``estructura="tableformer"`` / ``LEGERE_TABLAS_ESTRUCTURA=tableformer``). Tres ONNX generados con
``scripts/exportar_tableformer_onnx.py`` a partir de los pesos oficiales (CDLA-Permissive-2.0, ver ``LICENSES.md``):

* ``encoder``: imagen 448x448 -> claves/valores de la atencion cruzada + rasgos para las cajas (una vez por tabla).
* ``paso``: UN paso del decodificador autorregresivo de etiquetas OTSL con cache de claves/valores (el original
  reproyecta toda la secuencia en cada paso y usa un bucle de torch). La logica de correccion de estructura, de cajas por
  span y de sincronia con las etiquetas es la de ``docling-ibm-models`` (MIT, ``tablemodel04_rs.py`` y
  ``tf_predictor.py``), portada a numpy.
* ``bbox``: decodificador de cajas por LOTE (todas las celdas de una vez; el original hace un bucle por celda).

Entrada hostil: tope de pasos por tamano de imagen y tope de tiempo por tabla (``LEGERE_TF_MAX_SEGUNDOS``); si se
agota, se entrega la secuencia parcial truncada a una fila completa (nunca se cuelga ni crece sin limite).
"""
from __future__ import annotations
from .. import _entorno

import logging
import os
import threading
import time
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

from legereocr.motores.sesiones import crear_sesion
from legereocr.tablas.estructura import CeldaEstructura, RejillaTabla

_log = logging.getLogger("legereocr.tablas.tableformer")

VERSION_MODELO = "fast"
MAX_SEGUNDOS_DEFECTO = 60.0
CONF_FIJA = 0.95
SHA256_JSON = {"fast": "4956a8b54b85d95fa829fd99104a38e59736b0595709a512c2d341efa4302f90"}   # vocabulario y normalización exportados
ANCHO_MAX = 16384        # ancho tras llevar el alto a 1024 px: acota la memoria con relaciones de aspecto extremas
# Cota del numero de etiquetas segun el tamano: en 202 tablas reales/sinteticas lo legitimo llega a 450 etiquetas por Mpx
# (p99 350) y una tabla degenerada (ruido, 229 filas) a 2100: 800 deja 1.8x de holgura sobre lo legitimo.
_ETIQUETAS_POR_MEGAPIXEL = 800
_MIN_ETIQUETAS = 160
LOTE_CAJAS = 64

INICIO = ("fcel", "ecel", "ched", "rhed", "srow")
CON_CAJA = ("fcel", "ecel", "xcel", "ched", "rhed", "srow")


def tope_pasos(alto: int, ancho: int, max_modelo: int) -> int:
    """Cota del numero de etiquetas segun el tamano de la imagen (tablas degeneradas generaban 229 filas)."""
    mpx = alto * ancho / 1e6
    return int(max(_MIN_ETIQUETAS, min(max_modelo, _ETIQUETAS_POR_MEGAPIXEL * mpx)))


def max_segundos() -> float:
    try:
        v = _entorno.real("LEGERE_TF_MAX_SEGUNDOS", MAX_SEGUNDOS_DEFECTO)
    except ValueError:
        return MAX_SEGUNDOS_DEFECTO
    return v if 0 < v < float("inf") else MAX_SEGUNDOS_DEFECTO


# --------------------------------------------------------------------------- OTSL -> HTML (para la sincronia de cajas)

def _filas_split(otsl: list[str]) -> list[list[str]]:
    return [list(g) for k, g in groupby(otsl, lambda x: x == "nl") if not k]


def _cuadrar(otsl: list[str]) -> list[str]:
    filas = _filas_split(otsl)
    ancho = max((len(f) for f in filas), default=0)
    return [t for f in filas for t in (f + ["lcel"] * (ancho - len(f)) + ["nl"])]


def _dist_abajo(filas: list[list[str]], x: int, y: int) -> int:
    d, e = 1, "ucel"
    buenos = ("fcel", "ched", "rhed", "srow", "ecel", "lcel", "nl")
    while e not in buenos and y < len(filas) - 1:
        y += 1
        d += 1
        e = filas[y][x]
    return d - 1 if e in buenos else d


def _dist_derecha(filas: list[list[str]], x: int, y: int) -> int:
    d, e = 1, "lcel"
    buenos = ("fcel", "ched", "rhed", "srow", "ecel", "ucel", "nl")
    while e not in buenos and x < len(filas[y]) - 1:
        x += 1
        d += 1
        e = filas[y][x]
    return d - 1 if e in buenos else d


def celdas_con_span(otsl: list[str]) -> list[bool]:
    """Para cada celda de inicio (en orden de lectura): True si ``otsl_to_html`` la emite como ``<td ...>`` con span (token ``>``).

    Port de ``docling_ibm_models.tableformer.otsl.otsl_to_html`` (MIT), reducido a lo que usa la comprobacion de sincronia.
    """
    if not otsl:
        return []
    if otsl[0] not in INICIO:
        return [False] * sum(1 for t in otsl if t in INICIO)
    filas = _filas_split(_cuadrar(otsl))
    registro: set[tuple[int, int]] = set()
    marcas: list[bool] = []
    for r, fila in enumerate(filas):
        for c, t in enumerate(fila):
            if t not in INICIO:
                continue
            span = False
            xr = 0
            xd = 0
            if c + 1 < len(fila) and fila[c + 1] == "lcel":
                span = True
            if r + 1 < len(filas) and filas[r + 1][c] == "ucel":
                span = True
            if c + 1 < len(fila) and fila[c + 1] == "xcel":
                xr = _dist_derecha(filas, c, r)
                xd = _dist_abajo(filas, c, r)
                span = True
                celdas = [(x, y) for x in range(c, xr + c) for y in range(r, xd + r)]
                if any(p in registro for p in celdas):
                    span = False
                else:
                    registro.update(celdas)
            marcas.append(span)
    return marcas


def sincronizar_cajas(otsl: list[str], cajas: list[list[float]]) -> list[list[float]]:
    """Port de ``_check_bbox_sync`` / ``_remove_bbox_span_desync``: si hay mas cajas que celdas, quita la que sigue a cada span."""
    marcas = celdas_con_span(otsl)
    if len(cajas) == len(marcas):
        return cajas
    borrar: set[int] = set()
    n = 0
    for span in marcas:
        n += 1
        if span:
            borrar.add(n)
    return [b for i, b in enumerate(cajas) if i not in borrar]


# --------------------------------------------------------------------------- OTSL -> RejillaTabla

def filas_otsl(otsl: list[str]) -> list[list[str]]:
    filas, actual = [], []
    for t in otsl:
        if t == "nl":
            filas.append(actual)
            actual = []
        elif t not in ("<pad>", "<unk>", "<start>", "<end>"):
            actual.append(t)
    if actual:
        filas.append(actual)
    ancho = max((len(f) for f in filas), default=0)
    return [f + ["lcel"] * (ancho - len(f)) for f in filas]


def a_rejilla(otsl: list[str], cajas: list[list[float]] | None, ancho: float, alto: float) -> RejillaTabla:
    """``cajas``: xyxy normalizadas a la imagen de ``ancho`` x ``alto`` px (la del recorte)."""
    filas = filas_otsl(otsl)
    nf, nc = len(filas), (len(filas[0]) if filas else 0)
    dueno: dict[tuple[int, int], tuple[int, int]] = {}
    caja_de: dict[tuple[int, int], list[float] | None] = {}
    k = 0
    for r, fila in enumerate(filas):
        for c, t in enumerate(fila):
            if t in CON_CAJA:
                b = cajas[k] if cajas and k < len(cajas) else None
                k += 1
                if t != "xcel":
                    caja_de[(r, c)] = b
            if t in INICIO:
                dueno[(r, c)] = (r, c)
            elif t == "lcel" and c > 0 and (r, c - 1) in dueno:
                dueno[(r, c)] = dueno[(r, c - 1)]
            elif t == "ucel" and r > 0 and (r - 1, c) in dueno:
                dueno[(r, c)] = dueno[(r - 1, c)]
            elif t == "xcel" and c > 0 and (r, c - 1) in dueno:
                dueno[(r, c)] = dueno[(r, c - 1)]
            else:                                   # lcel/ucel/xcel sin dueno: celda propia
                dueno[(r, c)] = (r, c)
    ext: dict[tuple[int, int], list[int]] = {}
    for (r, c), d in dueno.items():
        e = ext.setdefault(d, [d[0], d[1]])
        e[0], e[1] = max(e[0], r), max(e[1], c)
    thead = {r for r, fila in enumerate(filas) if "ched" in fila}
    celdas = []
    for (r, c), d in sorted(dueno.items()):
        if d != (r, c):
            continue
        b = caja_de.get((r, c))
        if b is None:
            caja = (0.0, 0.0, 0.0, 0.0)
        else:
            x0, y0, x1, y1 = b
            caja = (x0 * ancho, y0 * alto, x1 * ancho, y1 * alto)
        celdas.append(CeldaEstructura(fila=r, columna=c, rowspan=ext[d][0] - r + 1, colspan=ext[d][1] - c + 1,
                                      caja=caja, confianza=CONF_FIJA, es_encabezado=r in thead))
    return RejillaTabla(nf, nc, celdas, CONF_FIJA, list(otsl))


# --------------------------------------------------------------------------- modelo

def partes_int8() -> tuple[str, ...]:
    """Partes en INT8 dinamico (opt-in ``LEGERE_TF_INT8=paso``). Solo el paso del decodificador: en el encoder y en las cajas
    el INT8 degrada la secuencia y las cajas (medido en el informe)."""
    v = os.environ.get("LEGERE_TF_INT8", "").strip().lower()
    return ("paso",) if v in ("1", "paso", "si", "on") else ()


def faltantes(carpeta: str | Path, modo: str = VERSION_MODELO, int8: tuple[str, ...] | None = None) -> list[str]:
    """Archivos de TableFormer que no estan en ``carpeta`` (vacio = completo)."""
    carpeta = Path(carpeta)
    nombres = [*EstructuraTableFormer.archivos(modo, partes_int8() if int8 is None else int8).values(),
               f"tableformer_{modo}.json"]
    return [n for n in nombres if not (carpeta / n).is_file()]


class _ConHilos:
    """Vista del perfil con ``intra_op`` distinto (el paso del decodificador son operaciones minúsculas: los hilos solo estorban)."""

    def __init__(self, base, intra_op: int):
        self._base = base
        self._intra = int(intra_op)

    def __getattr__(self, nombre: str):
        if nombre == "intra_op":
            return self._intra
        return getattr(self._base, nombre)


class EstructuraTableFormer:
    """Contrato de ``EstructuraSLANet``: ``rejilla(recorte_bgr) -> RejillaTabla``. Sesiones ONNX perezosas."""

    def __init__(self, carpeta: str | Path, perfil=None, *, modo: str = VERSION_MODELO, hilos_paso: int = 2,
                 int8: tuple[str, ...] | None = None):
        self._hilos_paso = hilos_paso
        self._int8 = partes_int8() if int8 is None else tuple(int8)
        self._carpeta = Path(carpeta)
        self._perfil = perfil
        self._modo = modo
        self._candado = threading.Lock()
        self._s: dict | None = None
        self.ultimo: dict = {}

    @staticmethod
    def archivos(modo: str = VERSION_MODELO, int8: tuple[str, ...] = ()) -> dict[str, str]:
        return {p: f"tableformer_{modo}_{p}{'_int8' if p in int8 else ''}.onnx" for p in ("encoder", "paso", "bbox")}

    def _asegurar(self) -> dict:
        if self._s is None:
            with self._candado:
                if self._s is None:
                    import json
                    import hashlib
                    crudo = (self._carpeta / f"tableformer_{self._modo}.json").read_bytes()
                    esperado = SHA256_JSON.get(self._modo)
                    if esperado and hashlib.sha256(crudo).hexdigest() != esperado:
                        raise ValueError(f"tableformer_{self._modo}.json no coincide con el sha256 fijado en código")
                    meta = json.loads(crudo.decode("utf-8"))
                    sesiones = {p: crear_sesion(self._carpeta / a, _ConHilos(self._perfil, self._hilos_paso) if p == "paso" else self._perfil)
                                for p, a in self.archivos(self._modo, self._int8).items()}
                    vocab = meta["vocabulario_tags"]
                    self._s = {"meta": meta, "sesiones": sesiones, "vocab": vocab, "inv": {v: k for k, v in vocab.items()},
                               "media": np.asarray(meta["media"], np.float64) * 255.0,
                               "std": np.asarray(meta["std"], np.float64)}
        return self._s

    # ---- preprocesado (replica TFPredictor.resize_img + _prepare_image, incluida su transposicion (C, ancho, alto))
    def _preparar(self, bgr: np.ndarray, s: dict) -> np.ndarray:
        if bgr.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        r = 1024 / float(h)
        rgb = cv2.resize(rgb, (min(ANCHO_MAX, max(1, int(w * r))), 1024), interpolation=cv2.INTER_AREA)
        # la normalizacion es afin y el redimensionado bilineal es lineal: conmutan; se normaliza sobre los 448x448 (mas barato)
        lado = int(s["meta"]["lado"])
        chico = cv2.resize(rgb.astype(np.float32), (lado, lado), interpolation=cv2.INTER_LINEAR)
        norm = (chico - s["media"].astype(np.float32)) / s["std"].astype(np.float32)
        img = norm.transpose(2, 1, 0) / np.float32(255.0)
        return np.ascontiguousarray(img[np.newaxis], dtype=np.float32)

    def predecir(self, bgr: np.ndarray, topes: bool = True) -> tuple[list[str], list[list[float]], dict]:
        """(otsl, cajas xyxy normalizadas, info) de un recorte BGR."""
        import onnxruntime as ort

        s = self._asegurar()
        meta, ses, vocab, inv = s["meta"], s["sesiones"], s["vocab"], s["inv"]
        alto0, ancho0 = bgr.shape[:2]
        t0 = time.perf_counter()
        limite_t = max_segundos() if topes else float('inf')
        entrada = self._preparar(bgr, s)
        t_prep = time.perf_counter()
        mem_k, mem_v, bbox_enc = ses["encoder"].run(None, {"imagen": entrada})
        t_enc = time.perf_counter()
        L, H, d = int(meta["capas_dec"]), int(meta["cabezas"]), int(meta["dim"])
        mem = {f"mem_{x}{i}": ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(m[i]))
               for i in range(L) for x, m in (("k", mem_k), ("v", mem_v))}
        hd = d // H
        tope = tope_pasos(alto0, ancho0, int(meta["max_pasos"])) if topes else int(meta["max_pasos"])
        buf_k = np.empty((tope + 2, L, H, hd), np.float32)
        buf_v = np.empty((tope + 2, L, H, hd), np.float32)
        paso = ses["paso"]

        w_start, w_end = vocab["<start>"], vocab["<end>"]
        w_fcel, w_ecel, w_ched, w_rhed, w_srow = vocab["fcel"], vocab["ecel"], vocab["ched"], vocab["rhed"], vocab["srow"]
        w_nl, w_ucel, w_lcel, w_xcel = vocab["nl"], vocab["ucel"], vocab["lcel"], vocab["xcel"]
        celdas_tag = (w_fcel, w_ecel, w_ched, w_rhed, w_srow, w_nl, w_ucel)

        decoded = [w_start]
        salida: list[int] = []
        tag_h: list[np.ndarray] = []
        a_unir: dict[int, int] = {}
        skip_next, prev_ucel, linea = True, False, 0     # ``line_num`` del original nunca avanza
        primer_lcel, cur, bbox_ind = True, -1, 0
        truncada = ""
        while len(salida) < tope:
            t = len(decoded) - 1
            logits, oculto, nk, nv = paso.run(None, {
                "token": np.array([decoded[-1]], np.int64), "pos": np.array([t], np.int64),
                "past_k": buf_k[:t], "past_v": buf_v[:t], **mem})
            buf_k[t], buf_v[t] = nk[0], nv[0]
            nuevo = int(np.argmax(logits[0]))
            if linea == 0 and nuevo == w_xcel:
                nuevo = w_lcel
            if prev_ucel and nuevo == w_lcel:
                nuevo = w_fcel
            if nuevo == w_end:
                salida.append(nuevo)
                decoded.append(nuevo)
                break
            salida.append(nuevo)
            if not skip_next and nuevo in celdas_tag:
                tag_h.append(oculto[0])
                if primer_lcel is not True:
                    a_unir[cur] = bbox_ind
                bbox_ind += 1
            if nuevo != w_lcel:
                primer_lcel = True
            elif primer_lcel:
                tag_h.append(oculto[0])
                primer_lcel = False
                cur = bbox_ind
                a_unir[cur] = -1
                bbox_ind += 1
            skip_next = nuevo in (w_nl, w_ucel, w_xcel)
            prev_ucel = nuevo == w_ucel
            decoded.append(nuevo)
            if (len(salida) & 31) == 0 and time.perf_counter() - t0 > limite_t:
                truncada = "tiempo"
                break
        else:
            truncada = "pasos"
        if truncada:
            _log.warning("TableFormer: salida truncada por %s (%d etiquetas)", truncada, len(salida))

        t_pasos = time.perf_counter()
        cajas: list[list[float]] = []
        if tag_h:
            apiladas = np.stack(tag_h).astype(np.float32)
            # por trozos: la atencion de cajas materializa (celdas x 784 x 512) floats; 64 celdas = 100 MB como mucho
            crudas = np.concatenate([ses["bbox"].run(None, {"bbox_enc": bbox_enc, "tag_h": apiladas[i:i + LOTE_CAJAS]})[0]
                                     for i in range(0, len(apiladas), LOTE_CAJAS)])
            cajas = self._unir_cajas(crudas, a_unir)
        # ``_get_html_tags``: seq[1:-1] (descarta <start> y la ultima etiqueta, sea <end> o no)
        etiquetas = [inv[i] for i in decoded[1:-1]]
        etiquetas = [e for e in etiquetas if e not in ("<pad>", "<unk>", "<start>", "<end>")]
        if truncada:
            etiquetas = _truncar_a_fila(etiquetas)
        cajas = sincronizar_cajas(etiquetas, cajas) if cajas else []
        t_fin = time.perf_counter()
        info = {"pasos": len(salida), "truncada": truncada, "s": round(t_fin - t0, 3),
                "t": {"prep": round(t_prep - t0, 3), "encoder": round(t_enc - t_prep, 3), "pasos": round(t_pasos - t_enc, 3),
                      "cajas": round(t_fin - t_pasos, 3)}}
        self.ultimo = info
        return etiquetas, cajas, info

    @staticmethod
    def _unir_cajas(crudas: np.ndarray, a_unir: dict[int, int]) -> list[list[float]]:
        """Fusion de la primera y la ultima caja de cada span horizontal (``mergebboxes``) y paso cxcywh -> xyxy."""
        salida, saltar = [], []
        for i in range(len(crudas)):
            b1 = crudas[i]
            if i in a_unir:
                b2 = crudas[a_unir[i]]
                saltar.append(a_unir[i])
                nw = (b2[0] + b2[2] / 2) - (b1[0] - b1[2] / 2)
                nh = (b2[1] + b2[3] / 2) - (b1[1] - b1[3] / 2)
                izq = b1[0] - b1[2] / 2
                arriba = min(b2[1] - b2[3] / 2, b1[1] - b1[3] / 2)
                salida.append(np.array([izq + nw / 2, arriba + nh / 2, nw, nh], np.float32))
            elif i not in saltar:
                salida.append(b1)
        if not salida:
            return []
        c = np.stack(salida)
        xyxy = np.stack([c[:, 0] - 0.5 * c[:, 2], c[:, 1] - 0.5 * c[:, 3], c[:, 0] + 0.5 * c[:, 2], c[:, 1] + 0.5 * c[:, 3]], axis=1)
        return xyxy.tolist()

    def rejilla(self, recorte_bgr: np.ndarray) -> RejillaTabla:
        if recorte_bgr is None or recorte_bgr.size == 0:
            return RejillaTabla(0, 0, [], 0.0)
        otsl, cajas, _ = self.predecir(recorte_bgr)
        h, w = recorte_bgr.shape[:2]
        return a_rejilla(otsl, cajas, w, h)


def _truncar_a_fila(etiquetas: list[str]) -> list[str]:
    """Una salida cortada por tope queda en la ultima fila completa (``nl``)."""
    if "nl" not in etiquetas:
        return etiquetas
    return etiquetas[: len(etiquetas) - etiquetas[::-1].index("nl")]

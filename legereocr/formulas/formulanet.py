"""Reconocimiento de fórmulas con PP-FormulaNet_plus (Apache-2.0) exportado a ONNX.

Paddle no publica ONNX de FormulaNet: el ``.onnx`` sale de ``paddle2onnx`` (ver
``benchmark/formulas/exportar_formulanet.py``) y el grafo trae TODA la generación (bucle ``Loop``
incluido): entra ``x`` [N,1,L,L] y salen los ids de los tokens. Este módulo hace lo que Paddle hace
fuera del grafo, sin PaddlePaddle ni ``tokenizers``: recorte de márgenes, escala, normalización y la
decodificación de bytes (BPE tipo GPT-2) con la normalización de espacios de PaddleX.

Diferencia con PaddleX: no se aplica ``ftfy.fix_text`` (arregla mojibake; no cambia LaTeX limpio).
La confianza no existe (el grafo solo devuelve ids): ``reconocer`` devuelve 1.0.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

NOMBRE_ONNX = "model.onnx"
NOMBRE_VOCAB = "vocab.json"
_EOS = 2
VAR_BUCLE = "LEGERE_FNET_BUCLE"   # "1": usar el grafo original con el Loop (sin lotes dinámicos)
LOTE_DEFECTO = 8   # fórmulas por llamada: 8 rinde más que 16 (RESULTADOS-fnet-oct20.md, E0)
_MEDIA, _DESV = 0.7931, 0.1738

_TEXTO = re.compile(r"(\\(operatorname|mathrm|text|mathbf)\s?\*? {.*?})")
_NOMBRE_MAT = re.compile(r"(\\[a-zA-Z]+)\s(?=\w)|\\[a-zA-Z]+\s(?=})")
_CHINO = re.compile(r"\\text\s*{([^{}]*[\u4e00-\u9fff]+[^{}]*)}")
_LETRA, _NO_LETRA = r"[a-zA-Z]", r"[\W_^\d]"


# Caché de los grafos derivados (H3): un solo blob firmado con codificador, paso y meta.
NOMBRE_DERIVADOS = "fnet_derivados.lgf"
FORMATO_DERIVADOS = 1           # súbalo si cambia ``grafo_fnet.dividir``: invalida las entradas viejas
_MAGIA_DERIVADOS = b"LEGERE-FNET\x01"


def _empacar(enc: bytes, paso: bytes, meta: dict) -> bytes:
    m = json.dumps(meta).encode("utf-8")
    return b"".join(len(x).to_bytes(8, "big") + x for x in (enc, paso, m))


def _desempacar(blob: bytes):
    partes, i = [], 0
    for _ in range(3):
        if i + 8 > len(blob):
            return None
        n = int.from_bytes(blob[i:i + 8], "big")
        i += 8
        if n <= 0 or i + n > len(blob):
            return None
        partes.append(blob[i:i + n])
        i += n
    if i != len(blob):
        return None
    try:
        return partes[0], partes[1], json.loads(partes[2].decode("utf-8"))
    except ValueError:
        return None


def _bytes_a_unicode() -> dict[int, str]:
    """Tabla byte -> carácter imprimible del BPE de GPT-2 (OpenAI, MIT; PaddleX la usa igual)."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _recortar_margen(img: Image.Image) -> Image.Image:
    datos = np.array(img.convert("L"), dtype=np.uint8)
    mx, mn = int(datos.max()), int(datos.min())
    if mx == mn:
        return img
    datos = (datos.astype(np.float64) - mn) / (mx - mn) * 255
    tinta = 255 * (datos < 200).astype(np.uint8)
    puntos = cv2.findNonZero(tinta)
    a, b, w, h = cv2.boundingRect(puntos)
    return img.crop((a, b, w + a, h + b))


def preparar(img_bgr: np.ndarray, lado: int) -> np.ndarray | None:
    """Tensor [1,1,lado,lado] de ``_preparar`` (sin el área); ver allí."""
    r = _preparar(img_bgr, lado)
    return None if r is None else r[0]


def _preparar(img_bgr: np.ndarray, lado: int) -> tuple[np.ndarray, int] | None:
    """(tensor, área del recorte en px) o ``None``. Tensor float32 [1,1,lado,lado], como PaddleX (UniMERNetImgDecode + TestTransform + formato).

    Es el recorte de márgenes, escala del lado corto a ``lado`` (bilineal), ``thumbnail`` y relleno
    NEGRO centrado, y normalización con media/desviación del modelo. ``None`` si el recorte queda vacío.
    """
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    img = _recortar_margen(Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)))
    if img.width == 0 or img.height == 0:
        return None
    ancho, alto = img.size
    area = ancho * alto
    corto, largo = (ancho, alto) if ancho <= alto else (alto, ancho)
    nuevo_largo = int(lado * largo / corto)
    nw, nh = (lado, nuevo_largo) if ancho <= alto else (nuevo_largo, lado)
    img = img.resize((nw, nh), resample=Image.Resampling.BILINEAR)
    img.thumbnail((lado, lado))
    dw, dh = lado - img.width, lado - img.height
    pw, ph = dw // 2, dh // 2
    img = ImageOps.expand(img, (pw, ph, dw - pw, dh - ph))
    x = (np.array(img).astype(np.float32) / 255.0 - np.float32(_MEDIA)) / np.float32(_DESV)
    gris = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)   # PaddleX la aplica sobre RGB como si fuera BGR
    return np.ascontiguousarray(gris[None, None]).astype(np.float32), area


def _normalizar(s: str) -> str:
    nombres: list[str] = []
    for x in _TEXTO.findall(s):
        for m in _NOMBRE_MAT.findall(x[0]):
            if m not in ("\\operatorname", "\\mathrm", "\\text", "\\mathbf") and m.strip():
                s = s.replace(m, m + "XXXXXXX").replace(" ", "")
                nombres.append(s)
    if nombres:
        s = _TEXTO.sub(lambda _m: str(nombres.pop(0)), s)
    nuevo = s
    while True:
        s = nuevo
        nuevo = re.sub(rf"(?!\\ )({_NO_LETRA})\s+?({_NO_LETRA})", r"\1\2", s)
        nuevo = re.sub(rf"(?!\\ )({_NO_LETRA})\s+?({_LETRA})", r"\1\2", nuevo)
        nuevo = re.sub(rf"({_LETRA})\s+?({_NO_LETRA})", r"\1\2", nuevo)
        if nuevo == s:
            break
    return s.replace("XXXXXXX", " ")


def posprocesar(texto: str) -> str:
    texto = _CHINO.sub(lambda m: m.group(1), texto).replace('"', "")
    return _normalizar(texto)


def _hasta_eos(ids: list[int]) -> list[int]:
    return ids[:ids.index(_EOS)] if _EOS in ids else ids


class ReconocedorFormulaNet:
    """Imagen de una fórmula -> LaTeX con un ``model.onnx`` de PP-FormulaNet_plus exportado."""

    def __init__(self, carpeta: str | Path, hilos: int = 0, sha256_onnx: str | None = None,
                 sha256_vocab: str | None = None):
        self._carpeta = Path(carpeta)
        self._hilos = hilos
        self._sha = sha256_onnx
        self._sha_vocab = sha256_vocab
        self._candado = threading.Lock()
        self._sesion = None
        self._paso = None
        self._enc = None
        self._meta: dict = {}
        self._salidas_enc: list[str] = []
        self._entrada = ""
        self._lado = 384
        self._tokens: list[str] = []
        self._especiales: set[int] = set()
        self._inv = {c: b for b, c in _bytes_a_unicode().items()}

    def _cargar(self) -> None:
        if self._sesion is not None:
            return
        with self._candado:
            if self._sesion is not None:
                return
            import onnxruntime as ort

            from legereocr.motores.sesiones import abrir_sesion_bytes

            datos = (self._carpeta / NOMBRE_ONNX).read_bytes()
            if self._sha and hashlib.sha256(datos).hexdigest() != self._sha:
                raise ValueError(f"{self._carpeta / NOMBRE_ONNX}: SHA-256 distinto del fijado; no se carga")
            crudo = (self._carpeta / NOMBRE_VOCAB).read_bytes()
            if self._sha_vocab and hashlib.sha256(crudo).hexdigest() != self._sha_vocab:
                raise ValueError(f"{self._carpeta / NOMBRE_VOCAB}: SHA-256 distinto del fijado; no se carga")
            voc = json.loads(crudo.decode("utf-8"))
            self._tokens = list(voc["tokens"])
            self._especiales = set(int(i) for i in voc["especiales"])
            op = ort.SessionOptions()
            op.log_severity_level = 3
            if self._hilos > 0:
                op.intra_op_num_threads = self._hilos
            derivado = None if os.environ.get(VAR_BUCLE, "").strip() == "1" else self._derivados(datos)
            if derivado is not None:
                enc, paso, meta = derivado
                self._enc = abrir_sesion_bytes(enc, op)
                self._salidas_enc = [o.name for o in self._enc.get_outputs()]
                self._paso = abrir_sesion_bytes(paso, op)
                self._meta = meta
                self._entrada = self._enc.get_inputs()[0].name
                ent = self._enc.get_inputs()[0]
                self._lado = int(ent.shape[-1]) if isinstance(ent.shape[-1], int) else 384
                self._sesion = self._enc   # marca de «cargado»; la generación va por ``_paso``
                return
            sesion = abrir_sesion_bytes(datos, op)
            ent = sesion.get_inputs()[0]
            self._entrada = ent.name
            self._lado = int(ent.shape[-1]) if isinstance(ent.shape[-1], int) else 384
            self._sesion = sesion

    def _derivados(self, datos: bytes):
        """(codificador, paso, meta) del H3, de la caché firmada ``derivados/`` o recién cortados; ``None`` si no se puede.

        La entrada va firmada con la clave de la cuenta, como la caché de grafos de ORT: una ajena, alterada o de otra
        fuente no se carga, se vuelve a cortar. Sin clave utilizable se corta en cada carga y no se escribe nada.
        """
        from legereocr.motores import clave_cache

        componentes = {"formato": FORMATO_DERIVADOS, "fuente_sha256": hashlib.sha256(datos).hexdigest()}
        ruta = self._carpeta / "derivados" / NOMBRE_DERIVADOS
        leido = clave_cache.leer_firmado(ruta, componentes, magia=_MAGIA_DERIVADOS)
        if leido is not None:
            partes = _desempacar(leido)
            if partes is not None:
                return partes
        try:
            import onnx

            from .grafo_fnet import dividir

            enc, paso, meta = dividir(onnx.load_from_string(datos))
        except Exception:  # noqa: BLE001 - un grafo distinto al esperado: se usa el original
            return None
        try:
            clave_cache.crear_carpeta_cache(ruta.parent)
            clave_cache.escribir_firmado(ruta, _empacar(enc, paso, meta), componentes, magia=_MAGIA_DERIVADOS)
        except OSError:
            pass
        return enc, paso, meta

    def _correr(self, x: np.ndarray) -> list[list[int]]:
        """ids generados por fila de ``x`` [N,1,L,L] (sin cortar en EOS). Con el grafo dividido, las filas que
        emiten EOS se sueltan y el lote se achica: ningún paso gasta cómputo en filas ya terminadas."""
        if self._paso is None:
            return self._sesion.run(None, {self._entrada: x})[0].tolist()
        m = self._meta
        r = dict(zip(self._salidas_enc, self._enc.run(None, {self._entrada: x})))
        cond, car, mem = r[m["cond0"]], [r[n] for n in m["carried0"]], r[m["memoria"]]
        ent = m["body_in"]
        vivas, listas, paso = list(range(x.shape[0])), {}, 0
        while bool(cond):
            feeds = {ent[0]: np.array([paso], np.int64), ent[1]: cond, m["memoria"]: mem}
            feeds.update(zip(ent[2:], car))
            sal = self._paso.run(None, feeds)
            cond, car, paso = sal[0], list(sal[1:]), paso + 1
            ids = car[m["ids"]]
            if len(vivas) > 1:
                fin = [k for k in range(len(vivas)) if ids[k, -1] == _EOS]
                if fin and len(fin) < len(vivas):
                    for k in fin:
                        listas[vivas[k]] = ids[k].tolist()
                    n0 = len(vivas)
                    queda = [k for k in range(n0) if k not in fin]
                    car = [c[queda] if c.ndim >= 1 and c.shape[0] == n0 else c for c in car]
                    mem = mem[queda]
                    vivas = [vivas[k] for k in queda]
        for k, v in enumerate(vivas):
            listas[v] = car[m["ids"]][k].tolist()
        return [listas[k] for k in range(x.shape[0])]

    def _texto(self, ids: list[int]) -> str:
        crudo = "".join(self._tokens[i] for i in ids if i not in self._especiales and 0 <= i < len(self._tokens))
        datos = bytes(self._inv.get(c, 63) for c in crudo)
        return posprocesar(datos.decode("utf-8", errors="replace"))

    def reconocer(self, img_bgr: np.ndarray, modo: str = "estirar") -> tuple[str, float]:
        """(LaTeX, 1.0). Recorte vacío -> ("", 0.0). ``modo`` se ignora (misma firma que Pix2Text)."""
        if img_bgr is None or img_bgr.size == 0:
            return "", 0.0
        self._cargar()
        x = preparar(img_bgr, self._lado)
        if x is None:
            return "", 0.0
        return self._texto(_hasta_eos(self._correr(x)[0])), 1.0

    def reconocer_lote(self, imgs: list[np.ndarray], lote: int = LOTE_DEFECTO) -> list[tuple[str, float]]:
        """Como ``reconocer`` sobre varias fórmulas, con ``lote`` por llamada al grafo (mismo LaTeX byte a byte).

        El costo por paso del ``Loop`` es casi fijo, así que N fórmulas juntas lo reparten. Se agrupan por área del
        recorte (proxy del largo de la salida) para que ninguna espere a una mucho más larga; cada fila se corta en su
        primer EOS. Devuelve una tupla por imagen, en el orden de entrada.
        """
        res: list[tuple[str, float]] = [("", 0.0)] * len(imgs)
        prep: list[tuple[int, int, np.ndarray]] = []
        if any(i is not None and i.size for i in imgs):
            self._cargar()
        for k, im in enumerate(imgs):
            if im is None or im.size == 0:
                continue
            r = _preparar(im, self._lado)
            if r is not None:
                prep.append((r[1], k, r[0]))
        prep.sort(key=lambda t: (t[0], t[1]))
        lote = max(1, int(lote))
        for a in range(0, len(prep), lote):
            grupo = prep[a:a + lote]
            filas = self._correr(np.concatenate([g[2] for g in grupo]))
            for (_, k, _x), fila in zip(grupo, filas):
                res[k] = (self._texto(_hasta_eos(fila)), 1.0)
        return res

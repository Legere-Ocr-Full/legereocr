"""Reconocimiento de fórmulas a LaTeX con Pix2Text-MFR (TrOCR: DeiT + decodificador) sobre ONNX.

El modelo (MIT, ~120 MB) son dos grafos: ``encoder_model.onnx`` (imagen 384x384 ->
578x384) y ``decoder_model.onnx`` (sin caché de atención; por eso el decodificador se
ejecuta con los mismos pesos en numpy y caché K/V, ver ``formulas.pesos``). El vocabulario es un
BPE a nivel de bytes (tipo GPT-2) de 1868 tokens: para DECODIFICAR basta la tabla
id->token y la inversa de bytes->unicode, sin la librería ``tokenizers``.

No toca la red ni descarga nada: recibe la carpeta del modelo (ver ``formulas.modelo``). Cada
archivo se verifica contra su SHA-256 (o huella) fijado en el código sobre los MISMOS bytes que se
cargan; el ``.npz`` se lee con ``allow_pickle=False``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from pathlib import Path

import cv2
import numpy as np

from legereocr.formulas.formulanet import _bytes_a_unicode

_LADO = 384
_BOS, _EOS = 1, 2
_MAX_TOKENS_DEFECTO = 256
NOMBRE_PESOS = "decoder_pesos.npz"
NOMBRE_PASO = "decoder_paso.onnx"
_log = logging.getLogger("legereocr.formulas")
_RELLENO = 255  # blanco: las fórmulas son tinta oscura sobre papel claro


class ReconocedorFormulas:
    """Imagen de una fórmula -> LaTeX. La carga de sesiones es perezosa y segura entre hilos."""

    def __init__(self, carpeta: str | Path, hilos: int = 0, max_tokens: int = _MAX_TOKENS_DEFECTO):
        self._carpeta = Path(carpeta)
        self._hilos = hilos
        self._max_tokens = max(8, int(max_tokens))
        self._candado = threading.Lock()
        self._cod = None
        self._dec = None
        self._tokens: list[str] | None = None
        self._inv = {c: b for b, c in _bytes_a_unicode().items()}

    # -- carga -------------------------------------------------------------
    def _cargar(self) -> None:
        if self._dec is not None:
            return
        with self._candado:
            if self._dec is not None:
                return
            import onnxruntime as ort

            from legereocr.formulas.modelo import SHA256, leer_verificado
            from legereocr.motores.sesiones import abrir_sesion_bytes

            op = ort.SessionOptions()
            op.log_severity_level = 3
            if self._hilos > 0:
                op.intra_op_num_threads = self._hilos
            # Todo se verifica sobre los MISMOS bytes que se usan: nada se reabre por ruta.
            tok = json.loads(leer_verificado(self._carpeta / "tokenizer.json",
                                             SHA256["tokenizer.json"]).decode("utf-8"))
            vocab = tok["model"]["vocab"]
            tokens = [""] * (max(vocab.values()) + 1)
            for t, i in vocab.items():
                tokens[i] = t
            for a in tok.get("added_tokens", []):
                if a["id"] < len(tokens):
                    tokens[a["id"]] = a["content"]
            self._tokens = tokens
            cod = abrir_sesion_bytes(leer_verificado(self._carpeta / "encoder_model.onnx",
                                                     SHA256["encoder_model.onnx"]), op)
            dec = self._decodificador()
            self._cod = cod
            self._dec = dec   # el último: ``_dec`` es la señal de «cargado» fuera del candado

    def _decodificador(self):
        """Decodificador con pesos y grafo de un paso VERIFICADOS contra lo fijado en el código.

        Los derivados que faltan o no casan se regeneran desde ``decoder_model.onnx`` verificado.
        Si el grafo de un paso regenerado sigue sin casar (otra serialización de ``onnx``), se usa
        el decodificador numpy con los mismos pesos verificados: más lento, mismo resultado.
        """
        from legereocr.formulas.modelo import HUELLA_PESOS, SHA256_PASO, ModeloFormulasError
        from legereocr.formulas.pesos import DecodificadorNumpy, DecodificadorOrt, huella_pesos

        npz = self._carpeta / NOMBRE_PESOS
        paso = self._carpeta / NOMBRE_PASO
        pesos = self._leer_pesos(npz)
        if pesos is None or huella_pesos(pesos) != HUELLA_PESOS:
            _log.warning("%s falta o no coincide con la huella fijada: se regenera desde el "
                         "decodificador verificado", npz)
            self._regenerar(npz, paso)
            pesos = self._leer_pesos(npz)
            if pesos is None or huella_pesos(pesos) != HUELLA_PESOS:
                raise ModeloFormulasError(f"{npz}: pesos distintos de la huella fijada; no se cargan")
        datos = self._leer_paso(paso, SHA256_PASO)
        if datos is None:
            _log.warning("%s falta o no coincide con el SHA-256 fijado: se regenera", paso)
            try:
                self._regenerar(npz, paso, solo_paso=True)
            except Exception as exc:  # noqa: BLE001 - sin 'onnx' queda el decodificador numpy
                _log.warning("no se pudo regenerar %s (%s)", paso, exc)
            datos = self._leer_paso(paso, SHA256_PASO)
        if datos is None:
            _log.warning("%s sigue sin coincidir con el SHA-256 fijado: se usa el decodificador "
                         "numpy (mismos pesos verificados, más lento)", paso)
            return DecodificadorNumpy(pesos)
        return DecodificadorOrt(pesos, datos)

    @staticmethod
    def _leer_pesos(npz: Path):
        from legereocr.formulas.pesos import cargar_pesos

        try:
            return cargar_pesos(npz.read_bytes())
        except (OSError, ValueError, KeyError):   # ausente, corrupto o con objetos (pickle)
            return None

    @staticmethod
    def _leer_paso(paso: Path, esperado: str) -> bytes | None:
        try:
            datos = paso.read_bytes()
        except OSError:
            return None
        return datos if hashlib.sha256(datos).hexdigest() == esperado else None

    def _regenerar(self, npz: Path, paso: Path, *, solo_paso: bool = False) -> None:
        """Rehace los derivados desde el decodificador VERIFICADO; publicación atómica."""
        from legereocr.formulas.modelo import SHA256, leer_verificado
        from legereocr.formulas.pesos import construir_grafo_paso, extraer_pesos

        marca = f"{os.getpid()}.{threading.get_ident()}"
        tmp_npz = npz.with_name(f"{npz.stem}.{marca}.tmp.npz")
        tmp_paso = paso.with_name(f"{paso.stem}.{marca}.tmp.onnx")
        try:
            if not solo_paso:
                decoder = leer_verificado(self._carpeta / "decoder_model.onnx",
                                          SHA256["decoder_model.onnx"])
                extraer_pesos(decoder, tmp_npz)
                construir_grafo_paso(tmp_npz, tmp_paso)
                os.replace(tmp_npz, npz)
            else:
                construir_grafo_paso(npz, tmp_paso)
            os.replace(tmp_paso, paso)
        finally:
            tmp_npz.unlink(missing_ok=True)
            tmp_paso.unlink(missing_ok=True)

    # -- preproceso --------------------------------------------------------
    @staticmethod
    def preparar(img_bgr: np.ndarray, modo: str = "estirar") -> np.ndarray:
        """Tensor [1,3,384,384] float32 normalizado a [-1,1].

        ``modo="relleno"``: conserva la proporción y rellena de blanco hasta cuadrar;
        ``"estirar"``: redimensiona directo a 384x384 (lo que hace el procesador HF).
        """
        if img_bgr.ndim == 2:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        alto, ancho = rgb.shape[:2]
        if modo == "estirar":
            salida = cv2.resize(rgb, (_LADO, _LADO), interpolation=cv2.INTER_CUBIC)
        else:
            esc = _LADO / max(alto, ancho)
            w, h = max(1, round(ancho * esc)), max(1, round(alto * esc))
            red = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_CUBIC if esc > 1 else cv2.INTER_AREA)
            salida = np.full((_LADO, _LADO, 3), _RELLENO, np.uint8)
            y0, x0 = (_LADO - h) // 2, (_LADO - w) // 2
            salida[y0:y0 + h, x0:x0 + w] = red
        x = salida.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    # -- decodificación ----------------------------------------------------
    def _texto(self, ids: list[int]) -> str:
        crudo = "".join(self._tokens[i] for i in ids if i > 4 and i < len(self._tokens))
        datos = bytes(self._inv.get(c, 63) for c in crudo)
        return datos.decode("utf-8", errors="replace").strip()

    def reconocer(self, img_bgr: np.ndarray, modo: str = "estirar") -> tuple[str, float]:
        """(LaTeX, confianza media de los tokens en [0,1]). Recorte vacío -> ("", 0.0)."""
        if img_bgr is None or img_bgr.size == 0:
            return "", 0.0
        self._cargar()
        oculto = self._cod.run(None, {"pixel_values": self.preparar(img_bgr, modo)})[0]
        ids = [_BOS]
        probs: list[float] = []
        est = self._dec.iniciar(oculto)
        for _ in range(self._max_tokens):
            logits = self._dec.paso(ids[-1], est)
            sig = int(np.argmax(logits))
            if sig == _EOS:
                break
            e = np.exp(logits - logits.max())
            probs.append(float(e[sig] / e.sum()))
            ids.append(sig)
            if self._repite(ids):
                break
        return self._texto(ids[1:]), (float(np.mean(probs)) if probs else 0.0)

    @staticmethod
    def _repite(ids: list[int]) -> bool:
        """Bucle degenerado: el mismo bloque de 6 tokens 4 veces seguidas al final."""
        for n in (1, 2, 3, 4, 6):
            k = 4 if n > 1 else 12
            if len(ids) > n * k and all(ids[-n:] == ids[-n * (j + 1):-n * j or None] for j in range(1, k)):
                return True
        return False

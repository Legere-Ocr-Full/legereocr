"""Traductor Marian (Opus-MT tc-big) sobre ONNX Runtime + sentencepiece, SIN torch ni transformers.

Encoder y decoder fusionado (con caché de claves/valores) exportados a ONNX; la búsqueda (voraz o en haz) y la
tokenización son numpy + sentencepiece. Este módulo SOLO traduce una cadena: la protección de números, el glosario,
los topes y los avisos viven en ``traductor.py``. Importa onnxruntime y sentencepiece al construir, no al importar.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

MAX_TOKENS_FUENTE = 400          # por trozo; el modelo admite 512 y deja holgura para el EOS
MAX_TOKENS_SALIDA = 510          # tope duro de pasos de decodificación (el modelo admite 512 posiciones)
FACTOR_SALIDA = 1.5              # tope proporcional a la fuente: min(MAX_TOKENS_SALIDA, ceil(k × tokens_fuente) + c)
CONSTANTE_SALIDA = 20


class ErrorTraduccion(RuntimeError):
    """Fallo al cargar o ejecutar el traductor (modelo ausente o alterado, dependencia que falta)."""


class PlazoVencido(Exception):
    """El segmento agotó su plazo de reloj dentro de la decodificación (``Marian.limite``)."""


class Marian:
    """Un par de idiomas: ``encoder`` + ``decoder`` ONNX, ``source.spm``/``target.spm`` y ``vocab.json``."""

    def __init__(self, carpeta: str | Path, *, encoder: str, decoder: str, eos: int, pad: int, inicio: int,
                 cabezas: int, d_modelo: int, hilos: int = 4, verificar=None) -> None:
        try:
            import onnxruntime as ort
            import sentencepiece as spm
        except ImportError as exc:           # extra [traducir]
            raise ErrorTraduccion("la traducción necesita sentencepiece (extra traducir): pip install sentencepiece "
                                  f"({exc})") from exc
        c = Path(carpeta)
        if verificar is not None:
            for nombre in (encoder, decoder, "source.spm", "target.spm", "vocab.json"):
                verificar(c / nombre)
        self.eos, self.pad, self.inicio = int(eos), int(pad), int(inicio)
        self.cabezas = int(cabezas)
        self.dim = int(d_modelo) // self.cabezas
        op = ort.SessionOptions()
        op.intra_op_num_threads = max(1, int(hilos))
        op.inter_op_num_threads = 1
        op.enable_mem_pattern = False
        op.enable_cpu_mem_arena = False                      # mismo criterio que el resto de Legere (arena OFF)
        prov = ["CPUExecutionProvider"]
        self.enc = ort.InferenceSession(str(c / encoder), op, providers=prov)
        self.dec = ort.InferenceSession(str(c / decoder), op, providers=prov)
        self.sp_o = spm.SentencePieceProcessor(model_file=str(c / "source.spm"))
        self.sp_d = spm.SentencePieceProcessor(model_file=str(c / "target.spm"))
        self.vocab: dict[str, int] = json.loads((c / "vocab.json").read_text(encoding="utf-8"))
        self.inv = {v: k for k, v in self.vocab.items()}
        self.unk = self.vocab.get("<unk>", 1)
        self._entradas_dec = {i.name for i in self.dec.get_inputs()}
        self._salidas_dec = [o.name for o in self.dec.get_outputs()]
        self.nombres_past = sorted(n for n in self._entradas_dec if n.startswith("past_key_values"))
        self.tokens_generados = 0                            # acumulado, para el presupuesto del documento
        self.truncadas = 0                                   # decodificaciones cortadas por el tope de pasos
        self.limite: float | None = None                     # reloj (perf_counter) en que vence el segmento actual

    def _vigilar(self) -> None:
        if self.limite is not None and time.perf_counter() > self.limite:
            raise PlazoVencido()

    # ---- tokenización
    def ids(self, texto: str) -> list[int]:
        """Ids de la fuente (sin EOS). Texto vacío -> lista vacía."""
        piezas = self.sp_o.encode(texto, out_type=str)
        return [self.vocab.get(p, self.unk) for p in piezas]

    def texto(self, ids: list[int]) -> str:
        piezas = [self.inv[i] for i in ids if i not in (self.eos, self.pad) and i in self.inv]
        return self.sp_d.decode_pieces(piezas)

    # ---- decodificación
    def _paso(self, mask, enc_h, tok, past, usar_cache):
        e = {"encoder_attention_mask": mask, "input_ids": tok, "encoder_hidden_states": enc_h}
        e.update(past)
        if "use_cache_branch" in self._entradas_dec:
            e["use_cache_branch"] = np.array([usar_cache], dtype=bool)
        salida = self.dec.run(None, {k: v for k, v in e.items() if k in self._entradas_dec})
        logits = salida[0]
        nuevo = dict(past) if usar_cache else {}
        for n, v in zip(self._salidas_dec[1:], salida[1:]):
            k = n.replace("present.", "past_key_values.")
            if not usar_cache or ".decoder." in k:           # la caché cruzada solo sale bien del primer paso
                nuevo[k] = v
        return logits[:, -1, :].astype(np.float32), nuevo

    def _past_vacio(self, b):
        return {n: np.zeros((b, self.cabezas, 1, self.dim), np.float32) for n in self.nombres_past}

    def _codificar(self, ids: list[int]):
        ids = ids[:MAX_TOKENS_FUENTE] + [self.eos]
        x = np.array([ids], dtype=np.int64)
        m = np.ones_like(x)
        h = self.enc.run(None, {"input_ids": x, "attention_mask": m})[0]
        return len(ids), m, h

    def traducir_varios(self, texto: str, beam: int = 4, max_extra: float | None = None,
                        max_salida: int = MAX_TOKENS_SALIDA) -> list[str]:
        """Hipótesis finales de la búsqueda en haz, de mejor a peor (``beam=1``: voraz, una sola)."""
        ids = self.ids(texto)
        if not ids:
            return [""]
        n, m, h = self._codificar(ids)
        maxlen = min(int(max_salida), math.ceil((FACTOR_SALIDA if max_extra is None else max_extra) * n) + CONSTANTE_SALIDA)
        if beam <= 1:
            return [self.texto(self._voraz(m, h, maxlen))]
        return [self.texto(sec) for sec in self._haz(m, h, maxlen, beam)]

    def traducir_uno(self, texto: str, beam: int = 4, **kw) -> str:
        return self.traducir_varios(texto, beam, **kw)[0]

    def _voraz(self, m, h, maxlen):
        tok = np.array([[self.inicio]], dtype=np.int64)
        past = self._past_vacio(1)
        sal: list[int] = []
        for paso in range(maxlen):
            self._vigilar()
            logits, past = self._paso(m, h, tok, past, paso > 0)
            self.tokens_generados += 1
            logits[:, self.pad] = -np.inf
            s = int(np.argmax(logits[0]))
            if s == self.eos:
                return sal
            sal.append(s)
            tok = np.array([[s]], dtype=np.int64)
        self.truncadas += 1
        return sal

    def _haz(self, m, h, maxlen, nb, lp=1.0):
        m = np.repeat(m, nb, axis=0)
        h = np.repeat(h, nb, axis=0)
        tok = np.full((nb, 1), self.inicio, dtype=np.int64)
        past = self._past_vacio(nb)
        puntaje = np.zeros(nb, np.float64)
        puntaje[1:] = -1e9
        sec: list[list[int]] = [[] for _ in range(nb)]
        fin: list[tuple[float, list[int]]] = []
        terminado = False
        for paso in range(maxlen):
            self._vigilar()
            logits, past = self._paso(m, h, tok, past, paso > 0)
            self.tokens_generados += nb
            logits[:, self.pad] = -np.inf
            lg = logits - logits.max(axis=1, keepdims=True)
            lg = lg - np.log(np.exp(lg).sum(axis=1, keepdims=True))
            cand = (puntaje[:, None] + lg).reshape(-1)
            top = np.argpartition(-cand, 2 * nb)[: 2 * nb]
            top = top[np.argsort(-cand[top])]
            nuevos, idx_b, idx_t, rango = [], [], [], 0
            for c in top:
                b, t = divmod(int(c), lg.shape[1])
                if t == self.eos:
                    if rango < nb:
                        fin.append((float(cand[c]) / ((len(sec[b]) + 1) ** lp), sec[b][:]))
                    rango += 1
                    continue
                rango += 1
                nuevos.append(float(cand[c]))
                idx_b.append(b)
                idx_t.append(t)
                if len(nuevos) == nb:
                    break
            if len(nuevos) < nb:
                terminado = True
                break
            sec = [sec[b] + [t] for b, t in zip(idx_b, idx_t)]
            puntaje = np.array(nuevos)
            tok = np.array(idx_t, dtype=np.int64)[:, None]
            ib = np.array(idx_b)
            past = {k: v[ib] for k, v in past.items()}
            if len(fin) >= nb and max(f[0] for f in fin) >= puntaje.max() / ((len(sec[0]) + 1) ** lp):
                terminado = True
                break
        if not terminado:
            self.truncadas += 1
        for b in range(nb):                                     # si no terminó nada, lo mejor en curso
            fin.append((float(puntaje[b]) / (max(len(sec[b]), 1) ** lp), sec[b]))
        vistos, res = set(), []
        for _, s in sorted(fin, key=lambda f: -f[0]):
            if tuple(s) not in vistos:
                vistos.add(tuple(s))
                res.append(s)
        return res

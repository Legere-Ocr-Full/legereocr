"""PP-Chart2Table (Paddle, Apache-2.0) en ONNX Runtime: gráfico -> tabla, OPT-IN.

Dos grafos exportados una vez desde los pesos oficiales (``c2t_modelo``): visión SAM-ViT a 1024 px + proyector, y
decodificador Qwen2 de 24 capas con caché K/V (pesos ``MatMulNBits`` de 4 bits). El bucle es voraz y solo usa la API
pública de ONNX Runtime. Sin tokenizador: el prompt es fijo (ids constantes) y la salida se decodifica con el
``vocab.json`` fijado por SHA-256 (BPE de bytes).

Entrada hostil: la imagen se reescala SIEMPRE a 1024x1024 (el costo del codificador no depende de su tamaño), la
generación está acotada por fichas (``TOPE_FICHAS``), por reloj (``TOPE_SEGUNDOS``; también aborta una pasada de
ORT en curso con ``RunOptions.terminate``) y se corta si la salida entra en bucle de repetición. Cada ficha
guarda su probabilidad: de ahí sale la confianza de cada celda.

``import legereocr`` NO carga este módulo.
"""
from __future__ import annotations

import codecs
import json
import math
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import limites
from . import c2t_modelo
from .modelo import Grafico, ValorGrafico

TOPE_FICHAS = 500
TOPE_SEGUNDOS = 120.0
LADO = 1024
FICHA_IMAGEN = 151859
N_FICHAS_IMAGEN = 256
PARAR = (151645, 151643)
# <|im_start|>system\n{SISTEMA}<|im_end|><|im_start|>user\n<img>  ...256 x <imgpad>...  </img>\nChart to table<|im_end|>
# <|im_start|>assistant\n (ids del tokenizador oficial; ``tests/test_graficos_modelo.py`` los compara si hay tokenizador)
PROMPT_ANTES = (151644, 8948, 198, 2610, 1265, 1795, 279, 11221, 15516, 323, 10339, 697, 11253, 304, 7716, 13,
                151645, 151644, 872, 198, 151857)
PROMPT_DESPUES = (151858, 198, 14488, 311, 1965, 151645, 151644, 77091, 198)
_MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
_DESV = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


class ModeloGraficoError(RuntimeError):
    """Modelo ausente, alterado o inutilizable."""


@dataclass
class Generacion:
    texto: str
    prob_caracter: list[float]          # probabilidad de la ficha que produjo cada carácter de ``texto``
    motivo: str                         # fin | tope | bucle | tiempo
    fichas: int
    s_vision: float = 0.0
    s_prefill: float = 0.0
    s_dec: float = 0.0
    segundos: float = 0.0
    probs: list[float] = field(default_factory=list)


@dataclass
class Celda:
    categoria: str
    serie: str
    valor: float
    p_valor: float                      # mínima probabilidad de las fichas del número
    p_etiqueta: float                   # mínima probabilidad de las fichas de la categoría


def en_bucle(gen: list[int], minimo: int = 6, repeticiones: int = 3) -> int:
    """Longitud del periodo si los últimos tokens repiten ``repeticiones`` veces un bloque de >= ``minimo``; si no 0."""
    n = len(gen)
    for p in range(minimo, n // repeticiones + 1):
        if all(gen[n - 1 - j] == gen[n - 1 - j - p] and gen[n - 1 - j] == gen[n - 1 - j - 2 * p]
               for j in range(p)):
            return p
    return 0


def _tabla_bytes(vocab: dict[str, int]) -> dict[int, bytes]:
    """id -> bytes del BPE de bytes de GPT-2/Qwen (las fichas añadidas, >= len(vocab), no producen texto)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    deco = {chr(c): b for b, c in zip(bs, cs)}
    out: dict[int, bytes] = {}
    for tok, i in vocab.items():
        try:
            out[int(i)] = bytes(deco[ch] for ch in tok)
        except KeyError:
            continue
    return out


def preprocesar(img_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 -> ``pixel_values`` [1,3,1024,1024] float32 (bicúbico, media/desv. de CLIP), como PaddleX."""
    import cv2
    from PIL import Image

    img = img_bgr
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    h, w = img.shape[:2]
    if max(h, w) > 4 * LADO:                       # la reducción previa por área acota el costo de una imagen enorme
        f = 4 * LADO / max(h, w)
        img = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    rgb = np.ascontiguousarray(img[:, :, ::-1])
    im = Image.fromarray(rgb).resize((LADO, LADO), Image.BICUBIC)
    a = (np.asarray(im, np.float32) / 255.0 - _MEDIA) / _DESV
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None], np.float32)


class LectorModelo:
    """Sesiones de ORT del modelo + bucle de generación. Seguro entre hilos (serializa las lecturas)."""

    def __init__(self, carpeta: str | Path, hilos: int | None = None, verificar: bool = True) -> None:
        import os

        import onnxruntime as ort

        self._ort = ort
        carpeta = Path(carpeta)
        if verificar:
            c2t_modelo.verificar_modelo(carpeta)
        elif not (carpeta / "decoder.onnx").is_file():
            raise ModeloGraficoError(f"falta el modelo de gráficos en {carpeta}")
        from legereocr.motores.sesiones import _opciones_ligeras

        so = _opciones_ligeras(ort)
        so.intra_op_num_threads = int(hilos or min(8, os.cpu_count() or 4))
        so.log_severity_level = 3
        self._vis = ort.InferenceSession(str(carpeta / "vision.onnx"), so, providers=["CPUExecutionProvider"])
        self._dec = ort.InferenceSession(str(carpeta / "decoder.onnx"), so, providers=["CPUExecutionProvider"])
        self._fichas = np.load(carpeta / "fichas.npy", mmap_mode="r", allow_pickle=False)
        self._bytes = _tabla_bytes(json.loads((carpeta / "vocab.json").read_text(encoding="utf8")))
        entradas = [i.name for i in self._dec.get_inputs()]
        self._nombres_salida = [o.name for o in self._dec.get_outputs()]
        capas = sum(1 for n in entradas if n.startswith("past_") and n.endswith("_k"))
        forma = next(i.shape for i in self._dec.get_inputs() if i.name == "past_0_k")
        self._nl, self._nh, self._hd = capas, int(forma[1]), int(forma[3])
        self._cerrojo = threading.Lock()

    # ----------------------------------------------------------------------------------------------------------
    def generar(self, img_bgr: np.ndarray, tope_fichas: int = TOPE_FICHAS, tope_segundos: float = TOPE_SEGUNDOS,
                cortar_bucle: bool = True) -> Generacion:
        """Texto de la tabla del gráfico. Nunca pasa de ``tope_fichas`` ni de ``tope_segundos``."""
        h, w = img_bgr.shape[:2]
        limites.verificar_pixeles(w, h, origen="gráfico")
        tope_fichas = max(1, min(int(tope_fichas), TOPE_FICHAS))
        with self._cerrojo:
            return self._generar(img_bgr, tope_fichas, float(tope_segundos), cortar_bucle)

    def _generar(self, img_bgr, tope_fichas: int, tope_segundos: float, cortar_bucle: bool) -> Generacion:
        ort = self._ort
        t0 = time.perf_counter()
        limite = t0 + tope_segundos
        opts = ort.RunOptions()
        reloj = threading.Timer(tope_segundos, lambda: setattr(opts, "terminate", True))
        reloj.daemon = True
        reloj.start()
        gen: list[int] = []
        probs: list[float] = []
        motivo = "tope"
        t1 = t2 = t0
        try:
            pv = preprocesar(img_bgr)
            try:
                imagen = self._vis.run(None, {"pixel_values": pv}, opts)[0]
                t1 = time.perf_counter()
                ids = np.array(PROMPT_ANTES + (FICHA_IMAGEN,) * N_FICHAS_IMAGEN + PROMPT_DESPUES, np.int64)
                emb = np.asarray(self._fichas[ids], np.float32)[None].copy()
                emb[0, ids == FICHA_IMAGEN] = imagen[0]
                n = emb.shape[1]
                past = {f"past_{i}_{k}": np.zeros((1, self._nh, 0, self._hd), np.float32)
                        for i in range(self._nl) for k in ("k", "v")}
                mask = np.triu(np.full((n, n), -np.inf, np.float32), 1)[None, None]
                pos = np.arange(n, dtype=np.int64)[None]
                t2 = t1
                for k in range(tope_fichas):
                    r = self._dec.run(None, {"inputs_embeds": emb, "attention_mask": mask, "position_ids": pos,
                                             **past}, opts)
                    if k == 0:
                        t2 = time.perf_counter()
                    lg = r[0][0, -1].astype(np.float64)
                    sig = int(np.argmax(lg))
                    if sig in PARAR:
                        motivo = "fin"
                        break
                    gen.append(sig)
                    probs.append(float(1.0 / np.exp(lg - lg[sig]).sum()))
                    if cortar_bucle and k % 8 == 7:
                        p = en_bucle(gen)
                        if p:
                            del gen[len(gen) - 2 * p:]            # deja una sola copia del bloque repetido
                            del probs[len(probs) - 2 * p:]
                            motivo = "bucle"
                            break
                    if time.perf_counter() > limite:
                        motivo = "tiempo"
                        break
                    past = {nm.replace("pres_", "past_"): v for nm, v in zip(self._nombres_salida[1:], r[1:])}
                    tot = r[1].shape[2] + 1
                    emb = np.asarray(self._fichas[sig], np.float32)[None, None]
                    mask = np.zeros((1, 1, 1, tot), np.float32)
                    pos = np.array([[tot - 1]], np.int64)
            except Exception as exc:  # noqa: BLE001 - set_terminate de ORT lanza al abortar una pasada
                if time.perf_counter() < limite - 0.05:
                    raise ModeloGraficoError(f"fallo del modelo de gráficos: {type(exc).__name__}: {exc}") from exc
                motivo = "tiempo"
        finally:
            reloj.cancel()
        t3 = time.perf_counter()
        texto, pc = self._decodificar(gen, probs)
        return Generacion(texto=texto, prob_caracter=pc, motivo=motivo, fichas=len(gen),
                          s_vision=t1 - t0, s_prefill=t2 - t1, s_dec=t3 - t2, segundos=t3 - t0, probs=probs)

    def _decodificar(self, gen: list[int], probs: list[float]) -> tuple[str, list[float]]:
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        texto: list[str] = []
        pc: list[float] = []
        for tok, p in zip(gen, probs):
            trozo = dec.decode(self._bytes.get(tok, b""))
            texto.append(trozo)
            pc.extend([p] * len(trozo))
        cola = dec.decode(b"", final=True)
        if cola:
            texto.append(cola)
            pc.extend([probs[-1] if probs else 0.0] * len(cola))
        return "".join(texto), pc

    def cerrar(self) -> None:
        self._vis = self._dec = self._fichas = None


# --------------------------------------------------------------------------------------------------------------
# Texto de la tabla -> celdas con su confianza
_SEPARADOR = re.compile(r"[\s|:\-]+")
_NUM = re.compile(r"-?\d[\d.,]*")


def _miles_bien_formados(texto: str, sep: str) -> bool:
    """«1.234.567»: un primer grupo de 1 a 3 cifras y los demás de exactamente 3 (con signo opcional delante)."""
    grupos = texto.lstrip("-").split(sep)
    return 1 <= len(grupos[0]) <= 3 and all(len(g) == 3 for g in grupos[1:]) and "".join(grupos).isdigit()


def parsear_numero(s: str) -> float | None:
    """Número a la española o a la inglesa («1.234,5», «1,234.5», «12,5 %», «-3»). None si no es número."""
    t = s.strip().replace("%", "").replace("−", "-").replace(" ", "").replace("$", "")
    if not re.fullmatch(r"-?\d[\d.,]*", t):
        return None
    if "," in t and "." in t:
        miles, dec = ("." , ",") if t.rfind(",") > t.rfind(".") else (",", ".")
        entera, _, frac = t.rpartition(dec)
        if dec in entera or not _miles_bien_formados(entera, miles):
            return None
        t = entera.replace(miles, "") + "." + frac
    elif "," in t:
        if t.count(",") == 1:
            t = t.replace(",", ".")
        elif _miles_bien_formados(t, ","):
            t = t.replace(",", "")
        else:
            return None                 # «1,2,3» no es 123
    elif "." in t:
        partes = t.split(".")
        if len(partes) > 2 and len(partes[-1]) != 3:
            # «1.234.5»: el OCR cambió la coma por punto; los grupos de antes del último sí deben ser de miles
            if not _miles_bien_formados(".".join(partes[:-1]), ".") or not partes[-1]:
                return None
            t = "".join(partes[:-1]) + "." + partes[-1]
        elif len(partes) > 2:
            if not _miles_bien_formados(t, "."):
                return None             # «1.23.456» o «1..2»: no son miles
            t = t.replace(".", "")
        elif len(partes[-1]) == 3 and partes[0].lstrip("-") not in ("0", ""):
            t = t.replace(".", "")
    try:
        v = float(t)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _son_anios(celdas: list[str]) -> bool:
    """Cabecera de años: enteros entre 1800 y 2200, al menos dos y estrictamente crecientes."""
    v = [parsear_numero(c) for c in celdas]
    return (len(v) >= 2 and all(a is not None and a == int(a) and 1800 <= a <= 2200 for a in v)
            and all(v[k] < v[k + 1] for k in range(len(v) - 1)))


def _min_prob(pc: list[float], a: int, b: int) -> float:
    tr = pc[a:b]
    return min(tr) if tr else 0.0


def celdas_de_texto(texto: str, prob_caracter: list[float] | None = None) -> list[Celda]:
    """Tabla markdown de PP-Chart2Table (filas «a | b | c», con o sin pipes de borde) -> celdas
    ``(categoria, serie, valor)`` con la mínima probabilidad de las fichas de su número y de su categoría."""
    texto = texto.replace("<0x0A>", "\n")
    pc = prob_caracter if prob_caracter is not None and len(prob_caracter) == len(texto) else [1.0] * len(texto)
    filas: list[list[tuple[str, int, int]]] = []
    bordes: list[tuple[bool, bool]] = []
    pos = 0
    for ln in texto.split("\n"):
        ini = pos
        pos += len(ln) + 1
        if not ln.strip() or _SEPARADOR.fullmatch(ln.strip()):
            continue
        cel, off = [], 0
        for trozo in ln.split("|"):
            cel.append((trozo.strip(), ini + off + (len(trozo) - len(trozo.lstrip())), ini + off + len(trozo.rstrip())))
            off += len(trozo) + 1
        filas.append(cel)
        bordes.append((ln.strip().startswith("|"), ln.strip().endswith("|")))
    if len(filas) < 2:
        return []
    # los pipes de borde se quitan solo si TODAS las filas los traen; la esquina vacía de una cabecera se conserva
    if all(b[0] for b in bordes):
        filas = [f[1:] for f in filas]
    if all(b[1] for b in bordes):
        filas = [f[:-1] for f in filas]
    cabecera = [c[0] for c in filas[0]]
    solo_numeros = (len(cabecera) > 1 and bool(cabecera[0])
                    and all(parsear_numero(c) is not None for c in cabecera[1:]))
    if solo_numeros and parsear_numero(cabecera[0]) is None and _son_anios(cabecera[1:]):
        solo_numeros = False                       # «Characteristic | 2016 | 2017»: es la CABECERA de una tabla traspuesta
    datos = filas if solo_numeros else filas[1:]
    out: list[Celda] = []
    for f in datos:
        if not f:
            continue
        cat, ca, cb = f[0]
        p_et = _min_prob(pc, ca, cb) if cat else 1.0
        for j, (c, a, b) in enumerate(f[1:], 1):
            v = parsear_numero(c)
            if v is None:
                continue
            serie = "" if (solo_numeros or len(cabecera) <= 2) else (cabecera[j] if j < len(cabecera) else "")
            out.append(Celda(cat, serie, v, _min_prob(pc, a, b), p_et))
    return out


def grafico_de_celdas(celdas: list[Celda], caja: tuple[float, float, float, float], *, umbral: float = 0.0,
                      segundos: float = 0.0, avisos: list[str] | None = None) -> Grafico:
    """``Grafico`` con ``origen="modelo"``. Una celda con confianza < ``umbral`` sale ``dudoso`` (no entra en
    ``tabla()``). Confianza de la celda = mínima probabilidad de las fichas de su número."""
    valores = [ValorGrafico(c.categoria, c.serie, c.valor, round(c.p_valor, 4), origen="modelo",
                            dudoso=c.p_valor < umbral,
                            nota="" if c.p_etiqueta >= 0.5 else f"etiqueta poco segura ({c.p_etiqueta:.2f})")
               for c in celdas]
    conf = float(np.mean([v.confianza for v in valores])) if valores else 0.0
    g = Grafico("tabla_modelo", caja, valores=valores, escala="modelo", confianza=conf,
                categorias=list(dict.fromkeys(c.categoria for c in celdas)),
                series=[s for s in dict.fromkeys(c.serie for c in celdas) if s],
                avisos=list(avisos or []), segundos=segundos, origen="modelo")
    return g

"""Traductor de segmentos: protección de cifras y glosario + modelo + validación, con topes contra entrada hostil.

Por trozo (una frase, o el segmento entero si es corto): se sustituyen números/códigos/términos del glosario por
marcadores; el modelo traduce; se restauran y se EXIGE que las cifras de la fuente reaparezcan idénticas. Si la mejor
hipótesis del haz no las respeta se prueba la siguiente y, agotadas (y los 5 estilos de marcador), el trozo vuelve SIN
traducir (falla seguro: jamás se entrega una cifra distinta). Los títulos EN MAYÚSCULAS se traducen en minúsculas y se
devuelven en mayúsculas (el vocabulario del modelo no tiene muchas mayúsculas acentuadas).
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from legereocr import limites
from legereocr.traduccion import modelos
from legereocr.traduccion.marian import MAX_TOKENS_FUENTE, ErrorTraduccion, Marian, PlazoVencido
from legereocr.traduccion.perdida import contenido_perdido
from legereocr.traduccion.proteccion import (ESTILOS, Glosario, numeros_ok, proteger, restaurar)

MAX_CARACTERES_SEGMENTO = 20_000          # un segmento más largo no se traduce (aviso ``demasiado_largo``)
MAX_TOKENS_DOCUMENTO = 2_000_000          # pasos de decodificación (× haz) por llamada; pasado el tope, el resto queda igual
VAR_MAX_SEG = "LEGERE_TRADUCCION_MAX_SEG"
PLAZO_SEGMENTO = 60                       # segundos de reloj por segmento (``LEGERE_TRADUCCION_MAX_SEG``; 0 = sin plazo)
TOKENS_POR_TROZO = 180                    # fuente por encima de esto se parte en frases
PALABRAS_POR_VENTANA = 60                 # último recurso para un «párrafo» sin puntuación

_RX_FRASE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ¿¡\"(\[\d])")
_RX_ABREVIATURA = re.compile(r"(?:^|[\s(])[^\W\d_]{1,3}\.$")        # «No.», «Art.», «Sr.»: ahí no se parte
_RX_ESPACIOS = re.compile(r"[ \t  -​ 　]+")
_RX_CORCHETES_RAROS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


@dataclass
class Resultado:
    """Traducción de un texto: ``estado`` = ok | sin_marcas | fallo_seguro | vacio | sin_letras | demasiado_largo | presupuesto | tiempo."""

    texto: str
    estado: str
    trozos: int = 1
    alertas: tuple = ()            # contenido de la fuente sin contraparte que ninguna hipótesis recuperó


@dataclass
class Informe:
    """Resumen de una traducción de varios segmentos (para la CLI y los avisos)."""

    segmentos: int = 0
    traducidos: int = 0
    sin_traducir: dict = field(default_factory=dict)      # estado -> ids
    segundos: float = 0.0
    tokens_generados: int = 0
    truncadas: int = 0
    alertas: dict = field(default_factory=dict)           # id -> contenido de la fuente que no llegó a la traducción


def _frases(texto: str) -> list[str]:
    res, ini = [], 0
    for m in _RX_FRASE.finditer(texto):
        if _RX_ABREVIATURA.search(texto[ini:m.start()]):
            continue
        res.append(texto[ini:m.start()])
        ini = m.end()
    res.append(texto[ini:])
    return res


def _sin_desconocido_nuevo(fuente: str, salida: str) -> bool:
    """La salida no trae el «⁇» del token desconocido si la fuente no lo traía: sería texto corrupto sin aviso."""
    return "⁇" not in salida or "⁇" in fuente


def _hilos_por_defecto() -> int:
    import os
    return max(1, min(4, os.cpu_count() or 4))


_RX_FIN_FRASE = re.compile(r"[.:;!?]$")
_RX_ITEM = re.compile(r"^(?:\d+|[a-zA-Z])[.)]\s")


def _unir_renglones(texto: str) -> list[str]:
    """Renglones del OCR que son una sola frase se unen (si no, se traducen sin su contexto): el renglón siguiente
    continúa al previo cuando este no cierra con . : ; ! ? y aquel empieza en minúscula o dígito (sin ser un ítem
    «1.» o «a)»). Los renglones tipo campo o lista («Contrato No.: X», «1. Objeto») quedan aparte."""
    res: list[str] = []
    for linea in (l.strip() for l in texto.split("\n")):
        if not linea:
            continue
        if (res and not _RX_FIN_FRASE.search(res[-1])
                and (linea[0].islower() or linea[0].isdigit()) and not _RX_ITEM.match(linea)):
            res[-1] += " " + linea
        else:
            res.append(linea)
    return res


class Traductor:
    """Traductor local es<->en (Opus-MT tc-big en ONNX Runtime).

    ``precision``: ``"int8"`` (por defecto) o ``"fp32"``. ``plazo_segmento``: segundos de reloj por segmento (se
    comprueba dentro de la decodificación; vencido, el segmento queda con su texto y estado ``tiempo``). ``glosario``: dict origen -> destino, o ``Glosario``; entra
    por marcadores. ``modelos_dir``: raíz de modelos (``<raíz>/traduccion/<par>``); ``carpeta`` la salta y apunta
    directo a la carpeta del par.
    """

    plazo_segmento: float = 0.0           # valor de clase: los dobles de prueba sin ``__init__`` no tienen plazo

    def __init__(self, origen: str = "es", destino: str = "en", *, precision: str = "int8", beam: int = 4,
                 glosario=None, hilos: int | None = None, modelos_dir: str | Path | None = None,
                 carpeta: str | Path | None = None, max_caracteres: int = MAX_CARACTERES_SEGMENTO,
                 max_tokens: int = MAX_TOKENS_DOCUMENTO, max_segundos: float | None = None,
                 plazo_segmento: float | None = None) -> None:
        if origen == destino:
            raise ValueError("origen y destino son el mismo idioma")
        if precision not in ("int8", "fp32"):
            raise ValueError("precision debe ser 'int8' o 'fp32'")
        self.par = modelos.par_de(origen, destino)
        self.origen, self.destino = origen, destino
        self.precision = precision
        self.beam = max(1, int(beam))
        self.max_caracteres = int(max_caracteres)
        self.max_tokens = int(max_tokens)
        self.max_segundos = max_segundos
        # plazo por segmento: None = LEGERE_TRADUCCION_MAX_SEG (60 s por defecto); 0 = sin plazo
        self.plazo_segmento = (float(plazo_segmento) if plazo_segmento is not None
                               else float(limites._entero_no_negativo(VAR_MAX_SEG, PLAZO_SEGMENTO)))
        self.glosario = glosario if isinstance(glosario, Glosario) else Glosario(glosario)
        ruta = Path(carpeta) if carpeta else modelos.carpeta_de(self.par, modelos_dir)
        enc, dec = modelos.ONNX_INT8 if precision == "int8" else modelos.ONNX_FP32
        for nombre in (enc, dec):
            if not (ruta / nombre).is_file():
                raise ErrorTraduccion(f"falta {nombre} en {ruta}: ver docs/TRADUCCION.md (scripts/convertir_traduccion.py)")
        self.mt = Marian(ruta, encoder=enc, decoder=dec, eos=self.par.eos, pad=self.par.pad, inicio=self.par.pad,
                         cabezas=self.par.cabezas, d_modelo=self.par.d_modelo, hilos=hilos or _hilos_por_defecto(),
                         verificar=lambda r: modelos.verificar_archivo(self.par, r))
        self._cache: dict[str, Resultado] = {}
        self._inseguros: dict[str, bool] = {}
        self._alertas: list[str] = []
        self._t0 = time.perf_counter()

    # ---- ciclo de vida
    def cerrar(self) -> None:
        self.mt = None                        # type: ignore[assignment]
        self._cache.clear()

    def __enter__(self) -> Traductor:
        return self

    def __exit__(self, *_exc) -> None:
        self.cerrar()

    # ---- trozos
    def _partir_ventana(self, palabras: list[str]) -> list[str]:
        """Una ventana de palabras que pasa del tope de la fuente se parte por la mitad (hasta una palabra)."""
        texto = " ".join(palabras)
        if len(palabras) < 2 or self._n_tokens(texto) <= MAX_TOKENS_FUENTE - 20:
            return [texto]
        m = len(palabras) // 2
        return self._partir_ventana(palabras[:m]) + self._partir_ventana(palabras[m:])

    def _n_tokens(self, texto: str) -> int:
        return len(self.mt.sp_o.encode(texto, out_type=int))

    def _trozos(self, texto: str) -> list[str]:
        if self._n_tokens(texto) <= TOKENS_POR_TROZO:
            return [texto]
        res: list[str] = []
        for frase in _frases(texto):
            frase = frase.strip()
            if not frase:
                continue
            if self._n_tokens(frase) <= TOKENS_POR_TROZO * 2:
                res.append(frase)
                continue
            palabras = frase.split(" ")                      # sin puntuación: ventanas de palabras
            for i in range(0, len(palabras), PALABRAS_POR_VENTANA):
                res.extend(self._partir_ventana(palabras[i:i + PALABRAS_POR_VENTANA]))
        # frases cortas contiguas se juntan hasta ~un tercio del tope (el modelo rinde igual y se ahorran pasadas)
        juntos: list[str] = []
        for f in res:
            if juntos and self._n_tokens(juntos[-1] + " " + f) <= TOKENS_POR_TROZO // 2:
                juntos[-1] += " " + f
            else:
                juntos.append(f)
        return juntos

    # ---- caracteres que el modelo no sabe leer o escribir
    def _caracter_inseguro(self, c: str) -> bool:
        """``c`` sale del modelo como «⁇»: el vocabulario de la fuente no lo tiene o target.spm no puede escribirlo."""
        if c.isascii() and c.isalnum():
            return False
        v = self._inseguros.get(c)
        if v is None:
            mt = self.mt
            # una LETRA de la fuente que target.spm no tiene («ú» al pasar al inglés) es normal: se traduce; un
            # símbolo («§», «•», «€») que el destino no puede escribir saldría como «⁇» y vuelve tal cual
            sin_destino = (not c.isalpha() and mt.sp_d.piece_to_id(c) == mt.sp_d.unk_id()
                           and mt.sp_d.piece_to_id("▁" + c) == mt.sp_d.unk_id())
            v = mt.unk in mt.ids("a " + c + " b") or sin_destino
            self._inseguros[c] = v
        return v

    def _tramos_inseguros(self, texto: str, minusculas: bool = False) -> list[tuple[int, int]]:
        """Tramos de ``texto`` que el modelo no sabe leer. Con ``minusculas`` se evalúa cada letra como la verá el
        modelo (un texto en MAYÚSCULAS se le da en minúsculas): «Ó» no está en el vocabulario, «ó» sí."""
        res: list[tuple[int, int]] = []
        for i, c in enumerate(texto):
            if minusculas:
                m = c.lower()
                c = m if len(m) == 1 else c
            if not c.isspace() and self._caracter_inseguro(c):
                if res and res[-1][1] == i:
                    res[-1] = (res[-1][0], i + 1)
                else:
                    res.append((i, i + 1))
        return res

    # ---- un trozo
    def _hipotesis(self, texto: str, mayusculas: bool) -> list[str]:
        if not mayusculas:
            return self.mt.traducir_varios(texto, beam=self.beam)
        return [h.upper() for h in self.mt.traducir_varios(texto.lower(), beam=self.beam)]

    def _candidatos(self, texto: str, mayus: bool):
        """Hipótesis válidas (cifras intactas, sin «⁇» nuevo) en orden de preferencia: ``(texto, estado)``."""
        pendiente = False
        extra = self._tramos_inseguros(texto, mayus)
        for estilo in ESTILOS:
            marcado, piezas = proteger(texto, estilo, self.glosario, extra, getattr(self, "destino", "es"))
            if self._n_tokens(marcado) > MAX_TOKENS_FUENTE - 20:    # el modelo cortaría la cola sin avisar: no se traduce
                return
            if not piezas:
                pendiente = True
                break
            for hip in self._hipotesis(marcado, mayus):
                r, ok = restaurar(hip, piezas, estilo)
                if ok and numeros_ok(texto, r) and _sin_desconocido_nuevo(texto, r):
                    yield r, "ok"
        if not pendiente:
            return
        for hip in self._hipotesis(texto, mayus):
            if numeros_ok(texto, hip) and _sin_desconocido_nuevo(texto, hip):
                yield hip, "sin_marcas"

    def _trozo(self, texto: str) -> tuple[str, str]:
        """Primera hipótesis sin contenido perdido (ver ``perdida``); si todas pierden algo, la que menos y queda
        anotado en ``self._alertas`` (el trozo no se descarta: perder un mes es mejor que dejar la frase sin traducir)."""
        letras = [c for c in texto if c.isalpha()]
        mayus = len(letras) >= 4 and all(c.isupper() for c in letras)
        mejor: tuple[str, str] | None = None
        faltan_mejor: list[str] = []
        for r, estado in self._candidatos(texto, mayus):
            faltan = contenido_perdido(texto, r, getattr(self, "origen", "es"), getattr(self, "destino", "en"))
            if not faltan:
                return r, estado
            if mejor is None or len(faltan) < len(faltan_mejor):
                mejor, faltan_mejor = (r, estado), faltan
        if mejor is None:
            return texto, "fallo_seguro"
        self._alertas.extend(faltan_mejor)
        return mejor

    def _agotado(self) -> str | None:
        if self.mt.tokens_generados >= self.max_tokens:
            return "presupuesto"
        if self.max_segundos is not None and time.perf_counter() - self._t0 > self.max_segundos:
            return "presupuesto"
        return None

    # ---- API
    def traducir(self, texto: str) -> Resultado:
        """Traduce ``texto`` (un segmento). Nunca lanza por el contenido: lo que no puede traducir vuelve igual."""
        if self.mt is None:
            raise ErrorTraduccion("el traductor está cerrado")
        original = texto if isinstance(texto, str) else str(texto)
        if original in self._cache:
            return self._cache[original]
        limpio = _RX_ESPACIOS.sub(" ", _RX_CORCHETES_RAROS.sub("", original)).strip()
        if not limpio:
            res = Resultado(original, "vacio", 0)
        elif len(limpio) > self.max_caracteres:
            res = Resultado(original, "demasiado_largo", 0)
        elif not any(c.isalpha() for c in limpio):
            res = Resultado(original, "sin_letras", 0)
        else:
            self.mt.limite = time.perf_counter() + self.plazo_segmento if self.plazo_segmento > 0 else None
            try:
                res = self._segmento(limpio)
            except PlazoVencido:
                return Resultado(original, "tiempo", 0)          # no se cachea: depende de la carga del momento
            finally:
                self.mt.limite = None
        self._cache[original] = res
        return res

    def _segmento(self, limpio: str) -> Resultado:
        salida, estados = [], []
        self._alertas = []
        trozos = [t for linea in _unir_renglones(limpio) for t in self._trozos(linea)]
        for t in trozos:
            if self._agotado():
                salida.append(t)
                estados.append("presupuesto")
                continue
            if not any(c.isalpha() for c in t):
                salida.append(t)
                continue
            r, e = self._trozo(t)
            salida.append(r)
            estados.append(e)
        malo = next((e for e in ("presupuesto", "fallo_seguro") if e in estados), None)
        return Resultado(" ".join(salida), malo or ("sin_marcas" if "sin_marcas" in estados else "ok"), len(trozos),
                         tuple(self._alertas))

    def traducir_segmentos(self, segmentos: Iterable, progreso: Callable[[int, int], None] | None = None
                           ) -> tuple[dict[str, str], Informe]:
        """``{id: traducción}`` de ``salidas.traduccion.Segmento``s, más un ``Informe``. Los segmentos que no se
        pudieron traducir (falla seguro, demasiado largos, presupuesto agotado) NO entran en el dict: el original queda."""
        segs = list(segmentos)
        t0 = time.perf_counter()
        self._t0 = t0
        g0, tr0 = self.mt.tokens_generados, self.mt.truncadas
        out: dict[str, str] = {}
        inf = Informe(segmentos=len(segs))
        for i, s in enumerate(segs):
            r = self.traducir(s.texto)
            if r.estado in ("ok", "sin_marcas"):
                out[s.id] = r.texto
                if r.alertas:
                    inf.alertas[s.id] = list(r.alertas)
                inf.traducidos += 1
            elif r.estado not in ("vacio", "sin_letras"):
                inf.sin_traducir.setdefault(r.estado, []).append(s.id)
            if progreso:
                progreso(i + 1, len(segs))
        inf.segundos = time.perf_counter() - t0
        inf.tokens_generados = self.mt.tokens_generados - g0
        inf.truncadas = self.mt.truncadas - tr0
        return out, inf

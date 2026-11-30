"""Tests del decodificador beam (pyctcdecode): mapeo CTC, hotwords y API selectiva.

Tres niveles:

* sin dependencias opcionales: el modo del beam (perfil + ``LEGERE_BEAM``),
  la combinación de hotwords de ``Legere`` y la selección de ``_beam_lineas``
  (con un decodificador falso);
* con ``pyctcdecode`` (skip condicional por import — extra ``[lm]``):
  la mecánica completa sobre un charset de JUGUETE que fija la convención CTC
  nuestra (blank=0, charset 1..N, espacio=N+1) con matrices construidas a
  mano — espacio, posiciones, geometría frame→px y el rescate por hotword;
* con modelos ONNX (``slow`` + skip si falta ``modelos/``): el CASO DE ORO
  (beam sin LM y sin hotwords == greedy sobre logits reales), el rescate de
  una palabra degradada real y el e2e por la fachada ``Legere``.

Hallazgo medido al calibrar el caso degradado (jun 2026): el desenfoque
gaussiano puro NO confunde al rec — con radio hasta 2.5 sobre "CONTRATQ" la
``Q`` mantiene p≈1.0 y ningún boost puede rescatarla (la ``O`` ni siquiera
entra al haz). La degradación controlada es la SUPERPOSICIÓN de dos renders
(CONTRATQ/CONTRATO mezclados al 50 %): el último glifo queda genuinamente
ambiguo (greedy sigue eligiendo Q; p(O) queda al alcance del boost). Con el
preprocesado activo el resultado se vuelve sensible a la receta (a 0.45 de
mezcla el boost llegó a DUPLICAR la palabra) — por eso el e2e fija
``LEGERE_PRE=0``; la dosis de ``hotword_weight`` es asunto de la medición.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from legereocr.motores.reconocimiento import LineaRec, decodificar_ctc

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
RUTA_DET = MODELOS / "ch_PP-OCRv5_det_mobile.onnx"
RUTA_REC = MODELOS / "latin_PP-OCRv5_rec_mobile.onnx"
RUTA_CHARSET = MODELOS / "rec_latin_charset.txt"
_ARCHIVOS_MODELOS = (
    "ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx",
    "rec_latin_charset.txt", "PP-LCNet_x1_0_doc_ori.onnx",
    "ch_PP-LCNet_x0_25_textline_ori.onnx",
)

try:
    import pyctcdecode  # noqa: F401
    _HAY_PYCTC = True
except ImportError:
    _HAY_PYCTC = False

requiere_pyctcdecode = pytest.mark.skipif(
    not _HAY_PYCTC, reason="pyctcdecode no instalado (dependencia opcional)")
_HAY_MODELOS = all((MODELOS / nombre).exists() for nombre in _ARCHIVOS_MODELOS)
requiere_modelos = pytest.mark.skipif(not _HAY_MODELOS,
                                      reason="modelos/ no descargados")

LINEAS_ORO = [
    "El contratista entregará los informes mensuales",
    "Valor del contrato: $25.000.000 de pesos",
    "Bogotá, treinta de diciembre de dos mil veinte",
]


def _probs_de(indices: list[int], n_clases: int, p: float = 0.9,
              pisos: dict | None = None) -> np.ndarray:
    """Matriz CTC (T, C) de juguete: el índice de cada frame lleva ``p`` y el
    resto se reparte uniforme; ``pisos[(frame, idx)] = prob`` pisa celdas
    puntuales (para fabricar ambigüedad) y la fila se renormaliza."""
    resto = (1.0 - p) / (n_clases - 1)
    probs = np.full((len(indices), n_clases), resto, dtype=np.float32)
    for t, idx in enumerate(indices):
        probs[t, idx] = p
    for (t, idx), valor in (pisos or {}).items():
        probs[t, idx] = valor
    return probs / probs.sum(axis=1, keepdims=True)


def _render_gris(texto: str, tamano: int = 44, radio_blur: float = 1.2) -> np.ndarray:
    """Render PIL en escala de grises (float32) de UNA línea, con desenfoque."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    img = Image.new("L", (760, 160), 255)
    dibujo = ImageDraw.Draw(img)
    fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", tamano)
    dibujo.text((60, 50), texto, fill=0, font=fuente)
    if radio_blur:
        img = img.filter(ImageFilter.GaussianBlur(radio_blur))
    return np.asarray(img, dtype=np.float32)


def _glifo_ambiguo_bgr(alfa: float = 0.5) -> np.ndarray:
    """"CONTRATQ" degradado de verdad: superposición CONTRATQ/CONTRATO.

    El desenfoque solo no basta (ver docstring del módulo): la mezcla produce
    un último glifo donde el modelo duda Q/O — greedy sigue prefiriendo Q y
    el hotword tiene de dónde rescatar la O.
    """
    mezcla = alfa * _render_gris("CONTRATQ") + (1 - alfa) * _render_gris("CONTRATO")
    return np.repeat(mezcla.astype(np.uint8)[:, :, None], 3, axis=2)


# --------------------- sin dependencias opcionales (api) ---------------------

def test_beam_modo_entorno_manda_sobre_perfil(monkeypatch, tmp_path):
    """LEGERE_BEAM pisa al perfil; valores inválidos avisan y caen al perfil/off."""
    from dataclasses import replace

    from legereocr.api import _beam_modo
    from legereocr.perfiles import resolver_perfil

    hw = {"hilos_logicos": 8, "nucleos_fisicos": 4,
          "ram_total_mb": 8192, "ram_disponible_mb": 8192}
    # sin LM por ninguna vía (núcleo puro) el default resuelto es "off"
    monkeypatch.delenv("LEGERE_LM", raising=False)
    perfil = resolver_perfil("minimo", hw, modelos_dir=tmp_path)
    assert perfil.beam == "off"

    monkeypatch.delenv("LEGERE_BEAM", raising=False)
    assert _beam_modo(perfil) == "off"
    assert _beam_modo(replace(perfil, beam="dudosas")) == "dudosas"
    assert _beam_modo(object()) == "off"                 # perfil parcial
    assert _beam_modo(replace(perfil, beam="banana")) == "off"  # typo: aviso, no crash

    monkeypatch.setenv("LEGERE_BEAM", "siempre")
    assert _beam_modo(perfil) == "siempre"
    monkeypatch.setenv("LEGERE_BEAM", "0")
    assert _beam_modo(replace(perfil, beam="dudosas")) == "off"
    monkeypatch.setenv("LEGERE_BEAM", "DUDOSAS")
    assert _beam_modo(perfil) == "dudosas"               # case-insensitive
    monkeypatch.setenv("LEGERE_BEAM", "turbo")           # inválida: decide el perfil
    assert _beam_modo(replace(perfil, beam="dudosas")) == "dudosas"
    monkeypatch.setenv("LEGERE_BEAM", "")
    assert _beam_modo(replace(perfil, beam="siempre")) == "siempre"


def test_lm_jamas_se_adopta_solo_nucleo_puro(monkeypatch, tmp_path):
    """PUREZA DE DOMINIO: el núcleo NUNCA adopta un LM por su cuenta.

    Aunque los artefactos del LM es-legal EXISTAN en la carpeta de modelos,
    ``resolver_perfil`` y ``Legere()`` sin ``dominio=`` dejan
    ``lm_ruta``/``lm_unigramas`` en None y ``beam`` en "off" (regresión de la
    fuga corregida en la auditoría de pureza: el default auto-adoptaba
    ``modelos/lm/es_legal_4gram.bin`` si el archivo existía). El LM entra
    SOLO opt-in: ``dominio=`` / ``lm_ruta=`` / ``LEGERE_LM``.
    """
    from legereocr import Legere
    from legereocr.perfiles import resolver_perfil

    hw = {"hilos_logicos": 8, "nucleos_fisicos": 4,
          "ram_total_mb": 8192, "ram_disponible_mb": 8192}
    monkeypatch.delenv("LEGERE_LM", raising=False)
    monkeypatch.delenv("LEGERE_BEAM", raising=False)

    (tmp_path / "lm").mkdir()
    (tmp_path / "lm" / "es_legal_4gram.bin").write_bytes(b"")
    (tmp_path / "lm" / "es_legal_unigramas.txt").write_text("de\n", encoding="utf-8")

    perfil = resolver_perfil("minimo", hw, modelos_dir=tmp_path)
    assert perfil.lm_ruta is None and perfil.lm_unigramas is None
    assert perfil.beam == "off"

    ocr = Legere(perfil="minimo", modelos_dir=tmp_path)
    assert ocr.perfil.lm_ruta is None and ocr.perfil.lm_unigramas is None
    assert ocr.perfil.beam == "off"
    assert ocr.dominio is None
    assert ocr._combinar_hotwords(None) == []            # sin léxico de dominio


def test_lm_efectivo_de_perfil_y_entorno(monkeypatch, tmp_path):
    """``LEGERE_LM`` pisa al perfil; los unigramas solo acompañan a SU LM.

    La resolución es SOLO de rutas (carga perezosa en api._asegurar_beam):
    aquí basta con archivos vacíos. ``LEGERE_LM=0`` apaga; otra ruta entra SIN
    los unigramas del perfil (la whitelist describe al LM del perfil, no a
    cualquier .bin).
    """
    from dataclasses import replace

    from legereocr.api import _lm_efectivo
    from legereocr.perfiles import resolver_perfil

    hw = {"hilos_logicos": 8, "nucleos_fisicos": 4,
          "ram_total_mb": 8192, "ram_disponible_mb": 8192}
    monkeypatch.delenv("LEGERE_LM", raising=False)

    base = resolver_perfil("minimo", hw, modelos_dir=tmp_path)
    assert _lm_efectivo(base) == (None, None)
    assert _lm_efectivo(object()) == (None, None)        # perfil parcial

    lm = str(tmp_path / "mi_lm.bin")
    unigramas = str(tmp_path / "mi_unigramas.txt")
    perfil = replace(base, lm_ruta=lm, lm_unigramas=unigramas)
    assert _lm_efectivo(perfil) == (lm, unigramas)

    # LEGERE_LM pisa: 0 = sin LM; la MISMA ruta conserva los unigramas; otra no
    monkeypatch.setenv("LEGERE_LM", "0")
    assert _lm_efectivo(perfil) == (None, None)
    monkeypatch.setenv("LEGERE_LM", lm)
    assert _lm_efectivo(perfil) == (lm, unigramas)
    monkeypatch.setenv("LEGERE_LM", str(tmp_path / "otro.bin"))
    assert _lm_efectivo(perfil) == (str(tmp_path / "otro.bin"), None)


def test_lm_opt_in_activa_el_default_del_beam(monkeypatch, tmp_path):
    """Las tres vías opt-in del LM suben el default de beam a "dudosas".

    (a) ``Legere(dominio="es-legal")`` adopta las rutas del paquete de dominio
    (``rutas_lm``) y sus hotwords base; (b) ``lm_ruta=`` explícito; (c)
    ``LEGERE_LM`` con una ruta (en la resolución del perfil). En todas, el
    default sube SOLO si pyctcdecode está instalado (decisión medida) y un
    ``beam=`` explícito del usuario JAMÁS se pisa. Requiere pyctcdecode (está
    en el entorno de tests; si no, el default correcto es "off" y se omite).
    """
    import importlib.util

    from legereocr import Legere
    from legereocr.perfiles import resolver_perfil

    if importlib.util.find_spec("pyctcdecode") is None:
        pytest.skip("pyctcdecode no instalado: el default resuelto es off")
    monkeypatch.delenv("LEGERE_LM", raising=False)
    monkeypatch.delenv("LEGERE_BEAM", raising=False)
    hw = {"hilos_logicos": 8, "nucleos_fisicos": 4,
          "ram_total_mb": 8192, "ram_disponible_mb": 8192}

    (tmp_path / "lm").mkdir()
    bin_dominio = tmp_path / "lm" / "es_legal_4gram.bin"
    bin_dominio.write_bytes(b"")
    (tmp_path / "lm" / "es_legal_unigramas.txt").write_text("de\n", encoding="utf-8")

    # (a) dominio=: rutas del paquete + hotwords base + beam "dudosas"
    con_dominio = Legere(perfil="minimo", modelos_dir=tmp_path, dominio="es-legal")
    assert con_dominio.perfil.lm_ruta == str(bin_dominio)
    assert con_dominio.perfil.lm_unigramas == str(
        tmp_path / "lm" / "es_legal_unigramas.txt")
    assert con_dominio.perfil.beam == "dudosas"
    assert "CONTRATO" in con_dominio._combinar_hotwords(None)
    # dominio= con beam explícito: lo explícito manda
    assert Legere(perfil="minimo", modelos_dir=tmp_path, dominio="es-legal",
                  beam="off").perfil.beam == "off"
    (tmp_path / "propio.bin").write_bytes(b"x")   # un LM pedido debe existir (A06)
    # dominio= con LM propio del usuario: el del dominio NO lo pisa
    propio = Legere(perfil="minimo", modelos_dir=tmp_path, dominio="es-legal",
                    lm_ruta=str(tmp_path / "propio.bin"))
    assert propio.perfil.lm_ruta == str(tmp_path / "propio.bin")
    assert propio.perfil.lm_unigramas is None
    # dominio= sin artefactos instalados: declara, pero sin LM el beam es off
    vacia = tmp_path / "sin_artefactos"
    vacia.mkdir()
    sin_lm = Legere(perfil="minimo", modelos_dir=vacia, dominio="es-legal")
    assert sin_lm.perfil.lm_ruta is None and sin_lm.perfil.beam == "off"
    assert sin_lm.dominio == "es-legal"

    # (b) lm_ruta= explícito sin dominio: mismo default, sin léxico de dominio
    con_lm = Legere(perfil="minimo", modelos_dir=vacia,
                    lm_ruta=str(tmp_path / "propio.bin"))
    assert con_lm.perfil.beam == "dudosas"
    assert con_lm._combinar_hotwords(None) == []

    # (c) LEGERE_LM con ruta: la resolución sube el default; "0" no
    monkeypatch.setenv("LEGERE_LM", str(tmp_path / "propio.bin"))
    assert resolver_perfil("minimo", hw, modelos_dir=vacia).beam == "dudosas"
    monkeypatch.setenv("LEGERE_LM", "0")
    assert resolver_perfil("minimo", hw, modelos_dir=vacia).beam == "off"


def test_legere_hotwords_combinadas_y_beam_validado():
    """Legere(hotwords=...) + analizar(hotwords=...): unión sin duplicados, en orden."""
    from legereocr import Legere

    ocr = Legere(perfil="minimo", hotwords=["CDP", " NIT ", "CDP", "  "])
    assert ocr._combinar_hotwords(None) == ["CDP", "NIT"]
    assert ocr._combinar_hotwords(["ACTA", "NIT", "CONTRATO"]) == [
        "CDP", "NIT", "ACTA", "CONTRATO"]
    assert Legere(perfil="minimo")._combinar_hotwords(None) == []

    # el override beam se valida al construir (typo = error inmediato, no
    # páginas degradadas después)
    assert Legere(perfil="minimo", beam="dudosas").perfil.beam == "dudosas"
    with pytest.raises(ValueError, match="beam"):
        Legere(perfil="minimo", beam="banana")


def test_beam_lineas_seleccion_por_umbral_y_liberacion():
    """_beam_lineas: decodifica solo lo seleccionado, cuenta y libera las matrices."""
    from legereocr.api import _beam_lineas

    class DecodificadorFalso:
        """Sustituye textos según un mapa y registra qué vio."""

        def __init__(self, cambios):
            self.cambios = cambios
            self.vistas = []

        def decodificar_linea(self, linea, hotwords=None, **_):
            self.vistas.append((linea.texto, tuple(hotwords or ())))
            nuevo = self.cambios.get(linea.texto)
            if nuevo is None:
                return False
            linea.texto = nuevo
            return True

    def linea(texto, conf, con_ctc=True):
        return LineaRec(texto, conf, (0.0, 0.0, 10.0, 5.0), [], [],
                        ctc=object() if con_ctc else None)

    # modo "dudosas" (umbral): solo las de confianza < umbral CON matriz
    lineas = [linea("buena", 0.9), linea("dudosa", 0.3),
              linea("sin_matriz", 0.2, con_ctc=False), linea("otra", 0.49)]
    dec = DecodificadorFalso({"dudosa": "corregida"})
    contadores = _beam_lineas(lineas, dec, ["CDP"], umbral=0.5)
    assert contadores == {"n_beam_decodificadas": 2, "n_beam_cambiadas": 1}
    assert [v[0] for v in dec.vistas] == ["dudosa", "otra"]
    assert dec.vistas[0][1] == ("CDP",)                  # hotwords llegan al decoder
    assert [ln.texto for ln in lineas] == ["buena", "corregida", "sin_matriz", "otra"]
    assert all(ln.ctc is None for ln in lineas)          # matrices liberadas TODAS
    # NaN cae en dudosas (mismo criterio del filtro)
    nan = [linea("nan", float("nan"))]
    assert _beam_lineas(nan, DecodificadorFalso({}), None,
                        umbral=0.5)["n_beam_decodificadas"] == 1

    # modo "siempre" (umbral None): todas las que traen matriz
    lineas = [linea("buena", 0.9), linea("dudosa", 0.3)]
    contadores = _beam_lineas(lineas, DecodificadorFalso({}), None, umbral=None)
    assert contadores == {"n_beam_decodificadas": 2, "n_beam_cambiadas": 0}


def test_beam_modo_texto_no_toca_lineas_con_cifras():
    """Modo "texto": el beam lee las líneas sin dígitos (aunque sean confiables) y descarta lo que introduzca cifras."""
    from legereocr.api import _beam_lineas

    class Falso:
        def __init__(self, cambios):
            self.cambios, self.vistas = cambios, []

        def decodificar_linea(self, linea, hotwords=None, **_):
            self.vistas.append(linea.texto)
            nuevo = self.cambios.get(linea.texto)
            if nuevo is None:
                return False
            linea.texto = nuevo
            return True

    def linea(texto, conf):
        return LineaRec(texto, conf, (0.0, 0.0, 10.0, 5.0), [], [], ctc=object())

    lineas = [linea("CUMPLINIENTO", 0.98), linea("FECHA 12-03-2026", 0.99), linea("PAGO", 0.99),
              linea("NOMBRE PROPIO", 0.99)]
    dec = Falso({"CUMPLINIENTO": "CUMPLIMIENTO", "PAGO": "PAG0", "NOMBRE PROPIO": "NOMBRES PROPIOS"})
    contadores = _beam_lineas(lineas, dec, None, umbral=None, solo_texto=True)
    assert dec.vistas == ["CUMPLINIENTO", "PAGO", "NOMBRE PROPIO"]    # la línea con cifras ni se mira
    assert [ln.texto for ln in lineas] == ["CUMPLIMIENTO", "FECHA 12-03-2026", "PAGO",
                                           "NOMBRE PROPIO"]            # cero nuevo y cambio de palabras: se descartan
    assert contadores == {"n_beam_decodificadas": 3, "n_beam_cambiadas": 1}
    assert all(ln.ctc is None for ln in lineas)


def test_beam_modo_texto_es_valido():
    from legereocr import Legere

    assert Legere(perfil="minimo", beam="texto").perfil.beam == "texto"


def test_linea_rec_sin_logits_por_defecto():
    """El contrato previo no cambia: LineaRec posicional sigue valiendo, ctc=None."""
    ln = LineaRec("texto", 0.9, (0.0, 0.0, 1.0, 1.0), [], [])
    assert ln.ctc is None


def test_decodificador_sin_pyctcdecode_falla_claro(monkeypatch):
    """Sin el paquete opcional: ImportError accionable al CONSTRUIR, no después."""
    from legereocr.motores import decodificacion

    monkeypatch.setattr(decodificacion, "build_ctcdecoder", None)
    assert decodificacion.pyctcdecode_disponible() is False
    with pytest.raises(ImportError, match="pyctcdecode"):
        decodificacion.DecodificadorBeam(["a", "b"])


# ------------------------- con pyctcdecode (juguete) -------------------------

@requiere_pyctcdecode
def test_convencion_espacio_frase_de_dos_palabras():
    """Charset juguete [N, O] → labels ["", N, O, " "]: blank=0 y espacio=N+1.

    La matriz emite N·blank·O·espacio·O·blank·N: si el mapeo respeta la
    convención, greedy y beam leen exactamente "NO ON" — un espacio mal
    colocado (p. ej. espacio en 0 o blank al final) rompería la frase.
    """
    from legereocr.motores.decodificacion import DecodificadorBeam

    dec = DecodificadorBeam(["N", "O"])
    assert dec.labels == ["", "N", "O", " "]

    probs = _probs_de([1, 0, 2, 3, 2, 0, 1], n_clases=4)
    greedy = "".join(decodificar_ctc(probs, ["", "N", "O", " "])[0])
    assert greedy == "NO ON"

    texto, confianza, posiciones = dec.decodificar(probs)
    assert texto == "NO ON"                      # == greedy, espacio incluido
    assert confianza == pytest.approx(0.9, abs=0.05)
    assert len(posiciones) == len(texto)         # una posición por carácter
    assert all(b >= a for a, b in zip(posiciones, posiciones[1:]))


@requiere_pyctcdecode
def test_posiciones_x_crecientes_con_geometria_del_lote():
    """El mapeo frame→px del beam es el del greedy: contenido real + caja."""
    from legereocr.motores.decodificacion import DecodificadorBeam

    dec = DecodificadorBeam(["N", "O"])
    probs = _probs_de([1, 0, 2, 3, 2, 0, 1], n_clases=4)
    texto, _, posiciones = dec.decodificar(
        probs, ancho_lote=320, ancho_contenido=280, x0=100.0, x1=500.0)
    assert texto == "NO ON"
    assert len(posiciones) == len(texto)
    assert all(b >= a for a, b in zip(posiciones, posiciones[1:]))
    assert posiciones[0] >= 100.0 and posiciones[-1] <= 500.0
    assert posiciones[-1] > posiciones[0]        # no degeneradas

    # sin geometría: fracciones de la caja unitaria [0, 1]
    _, _, fracciones = dec.decodificar(probs)
    assert 0.0 <= min(fracciones) and max(fracciones) <= 1.0


@requiere_pyctcdecode
def test_hotword_rescata_palabra_degradada_juguete():
    """El boost de un hotword voltea una 'Q' ambigua a la 'O' correcta.

    Matriz que deletrea CONTRATQ con el último frame ambiguo (Q=0.55 frente a
    O=0.40): greedy y beam-sin-hotwords leen CONTRATQ; con el hotword
    CONTRATO el beam la rescata — y la confianza reportada sigue siendo la
    probabilidad honesta del texto elegido (no se disfraza el rescate).
    """
    from legereocr.motores.decodificacion import DecodificadorBeam

    charset = list("CONTRAQ")                    # C=1 O=2 N=3 T=4 R=5 A=6 Q=7
    dec = DecodificadorBeam(charset)
    idx = {c: i + 1 for i, c in enumerate(charset)}
    secuencia = [idx[c] for c in "CONTRA"] + [0, idx["T"]] + [idx["Q"]]
    probs = _probs_de(secuencia, n_clases=9,
                      pisos={(8, idx["Q"]): 0.55, (8, idx["O"]): 0.40})

    greedy = "".join(decodificar_ctc(probs, [""] + charset + [" "])[0])
    assert greedy == "CONTRATQ"
    sin_hotword, conf_sin, _ = dec.decodificar(probs)
    assert sin_hotword == "CONTRATQ"             # sin boost no se inventa nada
    con_hotword, conf_con, posiciones = dec.decodificar(
        probs, hotwords=["CONTRATO"], hotword_weight=10.0)
    assert con_hotword == "CONTRATO"
    assert 0.0 < conf_con <= conf_sin            # la O elegida pesa menos que la Q
    assert len(posiciones) == len("CONTRATO")


@requiere_pyctcdecode
def test_beam_sin_lm_diverge_del_greedy_en_distribucion_plana():
    """DOCUMENTA que beam sin LM/hotwords == greedy NO es un invariante CTC.

    Caso canónico (T=2, p(blank)=0.6, p(a)=0.4 por frame): el greedy elige el
    argmax por frame (blank·blank → "") pero el beam SUMA las alineaciones de
    cada texto — P("")=0.36 < P("a")=0.16+0.24+0.24=0.64 — y lee "a". La misma
    divergencia ocurre en las dudosas reales del corpus GT (distribuciones
    planas): la validación midió 24/26 dudosas fuertes reescritas por el beam
    sin LM, con cambios del texto confiable en 3/7 páginas sondeadas. El caso
    de oro (abajo) verifica el MAPEO de labels sobre líneas nítidas, donde la
    distribución es picuda y ambos coinciden — la suite no debe fijar la
    identidad como invariante general ni presumir "beam sin LM == gratis".
    """
    from legereocr.motores.decodificacion import DecodificadorBeam

    dec = DecodificadorBeam(["a"], con_espacio=False)
    plana = np.array([[0.6, 0.4], [0.6, 0.4]], dtype=np.float32)

    greedy = "".join(decodificar_ctc(plana, ["", "a"])[0])
    assert greedy == ""                          # argmax por frame: puro blank
    texto, confianza, _ = dec.decodificar(plana)
    assert texto == "a"                          # suma de alineaciones: gana "a"
    assert confianza == pytest.approx(0.4, abs=0.01)


@requiere_pyctcdecode
def test_rescate_por_hotword_sobrevive_suma_inexacta_int8():
    """REGRESIÓN: la rama probs-vs-logits de pyctcdecode no decide el resultado.

    ``decode_beams`` adivina el formato con ``math.isclose(suma_fila, 1)``
    (rel_tol 1e-9). La salida del rec INT8 real suma 1±1e-7: como
    probabilidades caía en la rama ``_log_softmax`` (doble softmax), con 504
    clases TODO quedaba bajo ``TOKEN_MIN_LOGP=-5`` (log 1/504 ≈ −6.2), solo
    sobrevivía el argmax por frame y hotwords/LM morían EN SILENCIO — justo en
    el objetivo de producción (INT8 + VNNI). La corrección pasa log-probs
    explícitos; este test fabrica la geometría real (504 clases) y multiplica
    la matriz por (1+1e-6) — el rescate por hotword debe funcionar IGUAL que
    con la suma exacta. Antes de la corrección: ×1.0 rescata, ×(1+1e-6) no.
    """
    from legereocr.motores.decodificacion import DecodificadorBeam

    charset = [chr(0x100 + i) for i in range(502)]   # 504 clases, como el rec
    for i, c in enumerate("CONTRAQ"):
        charset[i] = c
    dec = DecodificadorBeam(charset)
    assert len(dec.labels) == 504
    idx = {c: i + 1 for i, c in enumerate("CONTRAQ")}
    secuencia = [idx[c] for c in "CONTRA"] + [0, idx["T"]] + [idx["Q"]]
    probs = _probs_de(secuencia, n_clases=504,
                      pisos={(8, idx["Q"]): 0.55, (8, idx["O"]): 0.40})

    resultados = {}
    for factor in (1.0, 1.0 + 1e-6):
        m = (probs * factor).astype(np.float32)
        sin_hw, _, _ = dec.decodificar(m)
        con_hw, conf, _ = dec.decodificar(m, hotwords=["CONTRATO"],
                                          hotword_weight=10.0)
        assert sin_hw == "CONTRATQ"
        assert con_hw == "CONTRATO", \
            f"el rescate murió con suma ×{factor!r} (rama isclose de pyctcdecode)"
        resultados[factor] = conf
    # misma confianza a 1e-6: la rama elegida ya no cambia NADA del resultado
    assert resultados[1.0] == pytest.approx(resultados[1.0 + 1e-6], abs=1e-4)


@requiere_pyctcdecode
def test_validaciones_de_charset_y_tabla(tmp_path):
    """Errores claros: charset desalineado/contaminado y tabla sin blank."""
    from legereocr.motores.decodificacion import DecodificadorBeam

    # desde archivo (mismo formato del charset real: una entrada por línea)
    ruta = tmp_path / "charset.txt"
    ruta.write_text("a\nb\n", encoding="utf-8")
    dec = DecodificadorBeam(ruta)
    assert dec.labels == ["", "a", "b", " "]

    # matriz con clases que no cuadran con los labels
    with pytest.raises(ValueError, match="desalineado"):
        dec.decodificar(np.full((5, 7), 0.1, dtype=np.float32))
    with pytest.raises(ValueError, match="matriz"):
        dec.decodificar(np.zeros((2, 3, 4), dtype=np.float32))

    # el blank y el espacio van implícitos: traerlos en el charset es un error
    with pytest.raises(ValueError, match="blank"):
        DecodificadorBeam(["a", ""])
    with pytest.raises(ValueError, match="espacio"):
        DecodificadorBeam(["a", " "])
    with pytest.raises(ValueError, match="vacío"):
        DecodificadorBeam([])

    # desde_tabla: ida y vuelta exacta (con y sin espacio) y tabla inválida
    assert DecodificadorBeam.desde_tabla(["", "a", "b", " "]).labels == \
        ["", "a", "b", " "]
    assert DecodificadorBeam.desde_tabla(["", "a", "b"]).labels == ["", "a", "b"]
    with pytest.raises(ValueError, match="blank"):
        DecodificadorBeam.desde_tabla(["a", "b"])


@requiere_pyctcdecode
def test_matriz_vacia_y_solo_blanks():
    """Sin frames o con puro blank: línea vacía, sin reventar."""
    from legereocr.motores.decodificacion import DecodificadorBeam

    dec = DecodificadorBeam(["N", "O"])
    assert dec.decodificar(np.zeros((0, 4), dtype=np.float32)) == ("", 0.0, [])
    blanks = np.zeros((6, 4), dtype=np.float32)
    blanks[:, 0] = 1.0
    texto, confianza, posiciones = dec.decodificar(blanks)
    assert (texto, confianza, posiciones) == ("", 0.0, [])


# ------------------------- con modelos (slow) -------------------------

@pytest.fixture(scope="module")
def motores_reales():
    from legereocr.motores.deteccion import Detector
    from legereocr.motores.reconocimiento import Reconocedor

    return (Detector(RUTA_DET), Reconocedor(RUTA_REC, RUTA_CHARSET))


@pytest.fixture(scope="module")
def decodificador_real():
    from legereocr.motores.decodificacion import DecodificadorBeam
    from legereocr.motores.reconocimiento import leer_charset

    return DecodificadorBeam(leer_charset(RUTA_CHARSET))


def _render_pagina_bgr(lineas: list[str]) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1280, 60 * 2 + 100 * len(lineas)), "white")
    dibujo = ImageDraw.Draw(img)
    fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 38)
    for i, texto in enumerate(lineas):
        dibujo.text((60, 60 + i * 100), texto, fill="black", font=fuente)
    return np.asarray(img)[:, :, ::-1].copy()


@pytest.mark.slow
@requiere_modelos
@requiere_pyctcdecode
def test_caso_de_oro_beam_sin_lm_reproduce_al_greedy(motores_reales,
                                                     decodificador_real):
    """CASO DE ORO del mapeo: beam sin LM y sin hotwords == greedy en líneas NÍTIDAS.

    Verifica sobre logits REALES (504 clases, charset de 502) que los labels
    derivados del charset respetan la convención CTC del reconocedor: si el
    blank o el espacio estuvieran corridos un índice, el texto del beam
    divergiría del greedy en cada línea (las tres traen espacios: el espacio
    real del charset N+1 queda ejercitado de punta a punta).

    ALCANCE: la identidad vale aquí porque el render Arial nítido produce
    distribuciones picudas donde la mejor alineación domina. NO es un
    invariante general — en distribuciones planas (las dudosas reales del
    corpus) el beam sin LM diverge del greedy por diseño
    (``test_beam_sin_lm_diverge_del_greedy_en_distribucion_plana``; validación
    midió 24/26 dudosas fuertes reescritas e2e, §12.1). Este test fija el
    MAPEO, no la inocuidad del beam sin LM.
    """
    detector, reconocedor = motores_reales
    imagen = _render_pagina_bgr(LINEAS_ORO)
    cajas = detector.detectar(imagen)
    assert len(cajas) >= 3
    greedy = reconocedor.reconocer(imagen, cajas)
    con_logits = reconocedor.reconocer(imagen, cajas, devolver_logits=True)

    assert all(g.ctc is None for g in greedy)            # default: sin matrices
    comparadas = 0
    for lg, lb in zip(greedy, con_logits):
        assert lb.ctc is not None
        assert lb.ctc.probs.shape[1] == len(decodificador_real.labels) == 504
        texto, confianza, posiciones = decodificador_real.decodificar(
            lb.ctc.probs, ancho_lote=lb.ctc.ancho_lote,
            ancho_contenido=lb.ctc.ancho_contenido,
            x0=lb.caja[0], x1=lb.caja[2])
        assert texto == lg.texto                         # ORO: misma lectura
        assert confianza == pytest.approx(lg.confianza, abs=0.15)
        assert len(posiciones) == len(texto)
        assert all(b >= a for a, b in zip(posiciones, posiciones[1:]))
        if texto:
            assert posiciones[0] >= lg.caja[0] - 1e-6
            assert posiciones[-1] <= lg.caja[2] + 1e-6
            comparadas += 1
    assert comparadas >= 3
    assert any(" " in lg.texto for lg in greedy)         # espacios reales en juego

    # decodificar_linea EN SITIO: sin LM ni hotwords no cambia nada y deja
    # palabras consistentes con el texto (mismo constructor del greedy)
    linea = next(lb for lb in con_logits if " " in lb.texto)
    assert decodificador_real.decodificar_linea(linea) is False
    assert [p.texto for p in linea.palabras] == linea.texto.split()


@pytest.mark.slow
@requiere_modelos
@requiere_pyctcdecode
def test_hotword_rescata_palabra_degradada_con_modelo(motores_reales,
                                                      decodificador_real):
    """Rescate real: el glifo ambiguo Q/O cae a CONTRATO solo con el hotword.

    Calibrado a mezcla 0.4 (la MISMA del e2e): ahí el modelo duda de verdad y
    el boost alcanza con el piso de poda default (``TOKEN_MIN_LOGP=-5``). La
    mezcla 0.5 original solo se rescataba con piso -9 porque el modelo estaba
    SEGURO (p(Q)=0.9997, p(O)=0.0002): ese alcance extra es el mismo que
    alucinaba hotwords desde líneas de ruido puro del corpus GT y costaba
    ~1000x por línea — medido en validación, el piso volvió a -5.
    Un rescate que necesita pisar una certeza de 0.9997 no es rescate.
    """
    detector, reconocedor = motores_reales
    imagen = _glifo_ambiguo_bgr(alfa=0.4)
    cajas = detector.detectar(imagen)
    assert cajas, "el detector no vio la línea degradada"
    lineas = reconocedor.reconocer(imagen, cajas, devolver_logits=True)
    linea = max(lineas, key=lambda ln: len(ln.texto))
    assert linea.texto == "CONTRATQ"                     # la degradación no voltea sola

    sin_hotword, _, _ = decodificador_real.decodificar(linea.ctc.probs)
    assert sin_hotword == "CONTRATQ"                     # beam sin boost == greedy
    con_hotword, confianza, _ = decodificador_real.decodificar(
        linea.ctc.probs, hotwords=["CONTRATO"], hotword_weight=10.0)
    assert con_hotword == "CONTRATO"                     # el hotword gana con boost
    assert confianza > 0.5


@pytest.mark.slow
@requiere_modelos
@requiere_pyctcdecode
def test_reocr_con_beam_rescata_lo_que_la_resolucion_sola_no(motores_reales,
                                                             decodificador_real):
    """Las relecturas del re-OCR pasan por el beam: hotword + resolución suman.

    Con la mezcla al 60 % la relectura ampliada 2x sigue leyendo CONTRATQ
    (greedy); el MISMO re-OCR con decodificador + hotword la corrige a
    CONTRATO antes del criterio de aceptación — el branch ``decodificador``
    de ``_reocr_dudosas`` con el decoder real, medido determinista en
    0.6-0.7 de mezcla.
    """
    from legereocr.api import _reocr_dudosas
    from legereocr.tipos import Linea

    _, reconocedor = motores_reales
    imagen = _glifo_ambiguo_bgr(alfa=0.6)
    dudosa = Linea(texto="CONTRATQ", caja=(55.0, 75.0, 320.0, 125.0),
                   confianza=0.30, palabras=[])

    sin_beam, aun_sin, _ = _reocr_dudosas(imagen, [dudosa], 10, reconocedor, 0.5)
    assert [ln.texto for ln in sin_beam + aun_sin] == ["CONTRATQ"]

    con_beam, aun_con, contadores = _reocr_dudosas(
        imagen, [dudosa], 10, reconocedor, 0.5,
        decodificador=decodificador_real, hotwords=["CONTRATO"])
    assert [ln.texto for ln in con_beam + aun_con] == ["CONTRATO"]
    assert contadores["n_reocr_intentadas"] == 1


@pytest.mark.slow
@requiere_modelos
@requiere_pyctcdecode
def test_api_e2e_beam_siempre_con_hotwords(tmp_path, monkeypatch):
    """Fachada completa: beam selectivo + hotwords combinados + diagnóstico.

    ``LEGERE_PRE=0`` fija la imagen que ve el rec (la receta de contraste
    re-afina la superposición y el resultado deja de ser determinista — el
    hallazgo vive en el docstring del módulo); el resto es el pipeline real.
    """
    import cv2

    from legereocr import Legere

    monkeypatch.setenv("LEGERE_PRE", "0")
    ruta = tmp_path / "degradada.png"
    cv2.imwrite(str(ruta), _glifo_ambiguo_bgr(alfa=0.4))

    # hotword de INSTANCIA irrelevante + el bueno por LLAMADA (se combinan).
    # det_mobile fijo: con el recorte de det_v6_tiny el greedy ya lee CONTRATO y
    # no queda duda Q/O que el beam resuelva
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1, det_modelo="det_mobile",
                 beam="siempre", hotwords=["INTERVENTORIA"])
    pagina = ocr.analizar(ruta, hotwords=["CONTRATO"]).paginas[0]
    textos = [ln.texto for ln in pagina.lineas]
    assert "CONTRATO" in textos
    assert pagina.diagnostico["n_beam_decodificadas"] >= 1
    assert pagina.diagnostico["n_beam_cambiadas"] >= 1
    assert "beam" in pagina.diagnostico["tiempos_ms"]

    # con el beam apagado (el default puro: sin dominio=/lm_ruta=/LEGERE_LM el
    # beam ya es "off" — el override explícito fija la intención del test) el
    # greedy queda intacto y el diagnóstico no inventa claves (solo aparecen
    # si beam corrió)
    ocr_off = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1, det_modelo="det_mobile",
                     beam="off")
    pagina_off = ocr_off.analizar(ruta).paginas[0]
    assert "CONTRATQ" in [ln.texto for ln in pagina_off.lineas]
    assert not any("beam" in clave for clave in pagina_off.diagnostico)
    assert "beam" not in pagina_off.diagnostico["tiempos_ms"]


@pytest.mark.slow
@requiere_modelos
def test_beam_pedido_sin_pyctcdecode_degrada_a_greedy_con_aviso(tmp_path, monkeypatch, caplog):
    """Un beam pedido (``beam="texto"``) sin el paquete opcional no rompe la página: greedy y UN aviso."""
    import logging

    import cv2

    from legereocr import Legere
    from legereocr.motores import decodificacion

    monkeypatch.setenv("LEGERE_PRE", "0")
    monkeypatch.setattr(decodificacion, "build_ctcdecoder", None)
    ruta = tmp_path / "degradada.png"
    cv2.imwrite(str(ruta), _glifo_ambiguo_bgr(alfa=0.4))
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1, det_modelo="det_mobile", beam="texto")
    with caplog.at_level(logging.WARNING, logger="legereocr.api"):
        for _ in range(2):
            pagina = ocr.analizar(ruta).paginas[0]
            assert pagina.lineas
    assert not any("beam" in clave for clave in pagina.diagnostico)
    assert sum("se usa el greedy" in r.getMessage() for r in caplog.records) == 1


def test_lm_ruta_inexistente_lanza_y_unigramas_por_convencion(tmp_path, monkeypatch):
    """A06: una ruta de LM pedida que no existe es un error; los unigramas se buscan junto al .bin."""
    from legereocr import Legere
    from legereocr.motores.decodificacion import DecodificadorBeam

    monkeypatch.delenv("LEGERE_LM", raising=False)
    with pytest.raises(FileNotFoundError, match="lm_ruta"):
        Legere(perfil="minimo", modelos_dir=tmp_path, lm_ruta=str(tmp_path / "no.bin"))
    monkeypatch.setenv("LEGERE_LM", str(tmp_path / "no.bin"))
    with pytest.raises(FileNotFoundError, match="LEGERE_LM"):
        Legere(perfil="minimo", modelos_dir=tmp_path)
    monkeypatch.setenv("LEGERE_LM", "0")
    Legere(perfil="minimo", modelos_dir=tmp_path).cerrar()   # "0" apaga a propósito
    with pytest.raises(FileNotFoundError):
        DecodificadorBeam._resolver_lm(tmp_path / "no.bin")

    (tmp_path / "x_4gram.bin").write_bytes(b"x")
    assert DecodificadorBeam._buscar_unigramas(str(tmp_path / "x_4gram.bin")) is None
    uni = tmp_path / "x_unigramas.txt"
    uni.write_text("hola", encoding="utf-8")
    assert DecodificadorBeam._buscar_unigramas(str(tmp_path / "x_4gram.bin")) == uni


def test_hotwords_explicitos_sin_lm_activan_beam_dudosas(tmp_path, monkeypatch):
    """A05: hotwords= sin LM activan el beam selectivo (medido: CER GT no empeora)."""
    from legereocr import Legere
    from legereocr.motores.decodificacion import pyctcdecode_disponible

    monkeypatch.delenv("LEGERE_BEAM", raising=False)
    monkeypatch.delenv("LEGERE_LM", raising=False)
    esperado = "dudosas" if pyctcdecode_disponible() else "off"
    assert Legere(perfil="minimo", modelos_dir=tmp_path,
                  hotwords=["OSPINA"]).perfil.beam == esperado
    assert Legere(perfil="minimo", modelos_dir=tmp_path,
                  hotwords=["OSPINA"], beam="off").perfil.beam == "off"
    assert Legere(perfil="minimo", modelos_dir=tmp_path).perfil.beam == "off"
    monkeypatch.setenv("LEGERE_BEAM", "0")
    assert Legere(perfil="minimo", modelos_dir=tmp_path,
                  hotwords=["OSPINA"]).perfil.beam == "off"


# ------------- protección de dígitos del beam (LEGERE_BEAM_DIGITOS) -------------

def _greedy_juguete(texto: str, charset: list[str], rep: int = 3):
    """Matriz CTC nítida (blank entre caracteres) del ``texto`` y sus word frames."""
    from legereocr.motores.decodificacion import DecodificadorBeam
    dec = DecodificadorBeam(charset)
    idx = {c: i for i, c in enumerate(dec.labels)}
    frames_idx: list[int] = []
    for c in texto:
        frames_idx += [idx[c]] * rep + [0]
    return dec, _probs_de(frames_idx, len(dec.labels), p=0.95)


@requiere_pyctcdecode
def test_proteger_digitos_conserva_el_numero_del_greedy():
    charset = list("0123456789.,ABCDEFGHIKOPQ")
    dec, probs = _greedy_juguete("PAGO 7.680.000 OK", charset)
    greedy = dec._palabras_greedy(probs)
    assert [w for w, _ in greedy] == ["PAGO", "7.680.000", "OK"]
    # beam hostil: pierde los separadores y la cola del monto, y cambia una letra
    f = {w: r for w, r in greedy}
    beam = [("PAGQ", f["PAGO"]), ("7680", f["7.680.000"]), ("OK", f["OK"])]
    frames, texto = dec._proteger_digitos(beam, "PAGQ 7680 OK", probs)
    assert texto == "PAGQ 7.680.000 OK"          # letras: beam; número: greedy
    assert [r for _, r in frames] == [f["PAGO"], f["7.680.000"], f["OK"]]


@requiere_pyctcdecode
def test_proteger_digitos_acepta_beam_si_el_numero_es_identico():
    charset = list("0123456789.,ABCDEFGHIKOPQ")
    dec, probs = _greedy_juguete("PAGO 7.680.000", charset)
    greedy = dec._palabras_greedy(probs)
    beam = [("PAGQ", greedy[0][1]), ("$7.680.000", greedy[1][1])]
    frames, texto = dec._proteger_digitos(beam, "PAGQ $7.680.000", probs)
    assert texto == "PAGQ $7.680.000"
    # un espacio de más dentro de un número tampoco pasa
    beam = [("PAGO", greedy[0][1]), ("7.680", (greedy[1][1][0], greedy[1][1][0] + 12)),
            ("000", (greedy[1][1][0] + 12, greedy[1][1][1]))]
    _, texto = dec._proteger_digitos(beam, "PAGO 7.680 000", probs)
    assert texto == "PAGO 7.680.000"


@requiere_pyctcdecode
def test_decodificar_kill_switch_beam_digitos(monkeypatch):
    """Con LEGERE_BEAM_DIGITOS=0 no se llama a la protección."""
    charset = list("0123456789.,ABCDEFGHIKOPQ")
    dec, probs = _greedy_juguete("PAGO 7.680.000", charset)
    llamadas = []
    original = type(dec)._proteger_digitos

    def espia(self, frames, texto, p):
        llamadas.append(1)
        return original(self, frames, texto, p)
    monkeypatch.setattr(type(dec), "_proteger_digitos", espia)
    monkeypatch.setenv("LEGERE_BEAM_DIGITOS", "0")
    dec.decodificar(probs)
    assert not llamadas
    monkeypatch.delenv("LEGERE_BEAM_DIGITOS")
    texto, _, pos = dec.decodificar(probs)
    assert llamadas and texto == "PAGO 7.680.000" and len(pos) == len(texto)


@requiere_pyctcdecode
def test_cache_hotword_scorer_mismo_objeto_y_mismas_decisiones():
    """La memoización del HotwordScorer devuelve el mismo objeto para (palabras, peso) y no cambia el decodificado."""
    from pyctcdecode import decoder as dec
    from pyctcdecode.language_model import HotwordScorer as Base

    from legereocr.motores import decodificacion as dm

    dm._cachear_scorer_hotwords()
    clase = dec.HotwordScorer
    if clase is Base:        # LEGERE_BEAM_CACHE_HW=0 en el entorno
        pytest.skip("caché desactivada por entorno")
    a = clase.build_scorer(["contrato", "municipio"], weight=7.0)
    b = clase.build_scorer(["contrato", "municipio"], weight=7.0)
    c = clase.build_scorer(["contrato"], weight=7.0)
    assert a is b and a is not c
    ref = Base.build_scorer(["contrato", "municipio"], weight=7.0)
    for frase in ("el contrato del municipio", "sin palabras clave"):
        assert a.score(frase) == ref.score(frase)
    assert clase.build_scorer(None).__class__ is Base

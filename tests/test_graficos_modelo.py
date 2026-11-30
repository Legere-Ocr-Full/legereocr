"""PP-Chart2Table opt-in: bucle de generación acotado, parseo de la tabla con su confianza, modo
híbrido, verificación del modelo y cableado. Las pruebas rápidas usan sesiones de ORT FALSAS; las lentas, el modelo
real si está instalado (``LEGERE_MODELOS``/``modelos``)."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from legereocr.graficos import c2t_modelo
from legereocr.graficos.chart2table import (FICHA_IMAGEN, N_FICHAS_IMAGEN, PARAR, PROMPT_ANTES, PROMPT_DESPUES,
                                            TOPE_FICHAS, Generacion, LectorModelo, _tabla_bytes, celdas_de_texto,
                                            en_bucle, grafico_de_celdas, parsear_numero, preprocesar)
from legereocr.graficos.hibrido import PUERTA_F2, f2_basta, leer_hibrido
from legereocr.graficos.modelo import Grafico


# ------------------------------------------------------------------------------------------------ sesiones falsas
class _Opciones:
    terminate = False


class _OrtFalso:
    RunOptions = _Opciones


class _Fichas:
    def __getitem__(self, k):
        k = np.asarray(k)
        return np.zeros(k.shape + (4,), np.float32)


class _Vision:
    def __init__(self, espera=0.0):
        self.espera = espera

    def run(self, _salidas, _entrada, opts):
        fin = time.perf_counter() + self.espera
        while time.perf_counter() < fin:
            if opts.terminate:
                raise RuntimeError("terminated")
            time.sleep(0.01)
        return [np.zeros((1, N_FICHAS_IMAGEN, 4), np.float32)]


class _Decoder:
    """Emite la secuencia ``fichas`` (cíclica si ``ciclo``) y luego PARAR; cada paso puede tardar ``paso`` s."""

    def __init__(self, fichas, ciclo=False, paso=0.0, vocab=200000):
        self.fichas, self.ciclo, self.paso, self.vocab = list(fichas), ciclo, paso, vocab
        self.k = 0
        self.pasos = 0

    def run(self, _s, feeds, opts):
        if opts.terminate:
            raise RuntimeError("terminated")
        if self.paso:
            time.sleep(self.paso)
        self.pasos += 1
        lg = np.zeros((1, 1, self.vocab), np.float32)
        if self.k < len(self.fichas) or self.ciclo:
            lg[0, 0, self.fichas[self.k % len(self.fichas)]] = 20.0
        else:
            lg[0, 0, PARAR[0]] = 20.0
        self.k += 1
        pasado = feeds["past_0_k"].shape[2]
        n = feeds["inputs_embeds"].shape[1]
        pres = np.zeros((1, 1, pasado + n, 2), np.float32)
        return [lg, pres, pres]


def _lector(decoder, vision=None, vocab_bytes=None):
    lec = object.__new__(LectorModelo)
    lec._ort = _OrtFalso
    lec._vis = vision or _Vision()
    lec._dec = decoder
    lec._fichas = _Fichas()
    lec._bytes = vocab_bytes or {i: bytes([97 + i % 26]) for i in range(30)}
    lec._nombres_salida = ["logits", "pres_0_k", "pres_0_v"]
    lec._nl, lec._nh, lec._hd = 1, 1, 2
    lec._cerrojo = threading.Lock()
    return lec


IMG = np.full((60, 80, 3), 255, np.uint8)


# ------------------------------------------------------------------------------------------------ bucle acotado
def test_se_detiene_en_parar_y_guarda_la_probabilidad_de_cada_ficha():
    g = _lector(_Decoder([1, 2, 3])).generar(IMG)
    assert g.motivo == "fin" and g.fichas == 3 and g.texto == "bcd"
    assert len(g.prob_caracter) == 3 and all(0.99 < p <= 1.0 for p in g.prob_caracter)


def test_tope_de_fichas_corta_un_decoder_que_no_termina():
    dec = _Decoder(list(range(1, 29)), ciclo=True)
    g = _lector(dec).generar(IMG, tope_fichas=40, cortar_bucle=False)
    assert g.motivo == "tope" and g.fichas == 40 and dec.pasos == 40


def test_el_tope_pedido_no_supera_el_tope_absoluto():
    dec = _Decoder(list(range(1, 29)), ciclo=True)
    g = _lector(dec).generar(IMG, tope_fichas=10 ** 6, cortar_bucle=False)
    assert g.fichas == TOPE_FICHAS == 500


def test_salida_en_bucle_se_corta_y_deja_una_sola_copia():
    dec = _Decoder([1, 2, 3, 4, 5, 6, 7], ciclo=True)
    g = _lector(dec).generar(IMG)
    assert g.motivo == "bucle" and g.fichas < 60 and dec.pasos < 60
    assert g.texto.count("bcdefgh") == 1 or len(g.texto) <= 14


def test_en_bucle_detecta_periodos_y_no_confunde_texto_normal():
    assert en_bucle([1, 2, 3, 4, 5, 6] * 3) == 6
    assert en_bucle(list(range(40))) == 0
    assert en_bucle([7] * 5) == 0                       # menos de 6 fichas por periodo: no es bucle de bloque


def test_tope_de_tiempo_corta_entre_fichas():
    dec = _Decoder(list(range(1, 29)), ciclo=True, paso=0.05)
    t0 = time.perf_counter()
    g = _lector(dec).generar(IMG, tope_segundos=0.4, cortar_bucle=False)
    assert g.motivo == "tiempo" and time.perf_counter() - t0 < 3.0 and 0 < g.fichas < 20


def test_tope_de_tiempo_aborta_una_pasada_larga_de_ort_sin_lanzar():
    """Una sola pasada (visión) que no termina se aborta con ``RunOptions.terminate``; no sale excepción."""
    t0 = time.perf_counter()
    g = _lector(_Decoder([1]), vision=_Vision(espera=30.0)).generar(IMG, tope_segundos=0.3)
    assert g.motivo == "tiempo" and g.fichas == 0 and g.texto == "" and time.perf_counter() - t0 < 5.0


def test_un_fallo_real_del_modelo_no_se_disfraza_de_tiempo():
    class Roto:
        def run(self, *_a):
            raise RuntimeError("boom")

    from legereocr.graficos.chart2table import ModeloGraficoError

    with pytest.raises(ModeloGraficoError, match="boom"):
        _lector(Roto()).generar(IMG, tope_segundos=60)


def test_imagen_sobre_el_tope_de_pixeles_se_rechaza_antes_del_modelo(monkeypatch):
    from legereocr.limites import SeguridadError

    monkeypatch.setenv("LEGERE_MAX_PIXELS", "1000")
    dec = _Decoder([1])
    with pytest.raises(SeguridadError):
        _lector(dec).generar(IMG)
    assert dec.pasos == 0


def test_preprocesar_siempre_da_1024_y_acota_imagenes_enormes():
    for forma in ((40, 40, 3), (50, 3000, 3), (9000, 60, 3), (30, 30)):
        pv = preprocesar(np.random.default_rng(0).integers(0, 255, forma, dtype=np.uint8))
        assert pv.shape == (1, 3, 1024, 1024) and pv.dtype == np.float32 and np.isfinite(pv).all()
    t0 = time.perf_counter()
    preprocesar(np.zeros((6000, 6000, 3), np.uint8))
    assert time.perf_counter() - t0 < 5.0


# ------------------------------------------------------------------------------------------------ texto -> celdas
def test_decodificacion_de_bytes_une_utf8_partido_entre_fichas():
    # «ó» = 0xC3 0xB3 repartido en dos fichas; el carácter completo se asigna a la ficha que lo cierra
    lec = _lector(_Decoder([]), vocab_bytes={1: b"a", 2: b"\xc3", 3: b"\xb3"})
    texto, pc = lec._decodificar([1, 2, 3], [0.9, 0.8, 0.7])
    assert texto == "aó" and pc == [0.9, 0.7]


def test_tabla_de_bytes_gpt2_inversa():
    t = _tabla_bytes({"a": 5, "Ġa": 6, "Ċ": 7, "no_es_bpe_香": 8})
    assert t[5] == b"a" and t[6] == b" a" and t[7] == b"\n" and 8 not in t


@pytest.mark.parametrize("s,v", [("12", 12.0), ("1,234.5", 1234.5), ("1.234,5", 1234.5), ("12,5 %", 12.5),
                                 ("-3", -3.0), ("$7", 7.0), ("abc", None), ("", None), ("1e999", None)])
def test_parsear_numero(s, v):
    assert parsear_numero(s) == v


def test_celdas_de_una_serie_con_su_probabilidad():
    texto = "  | Miles\nA | 10\nB | 20.5\n"
    pc = [1.0] * len(texto)
    pc[texto.index("20.5") + 1] = 0.3               # la «0» de 20.5 es dudosa
    pc[texto.index("B")] = 0.6
    cel = celdas_de_texto(texto, pc)
    assert [(c.categoria, c.serie, c.valor) for c in cel] == [("A", "", 10.0), ("B", "", 20.5)]
    assert cel[0].p_valor == 1.0 and cel[1].p_valor == pytest.approx(0.3) and cel[1].p_etiqueta == pytest.approx(0.6)


def test_cabecera_de_anios_con_esquina_vacia_no_se_toma_por_datos():
    cel = celdas_de_texto("  | 2016 | 2017\nMeta | 3 | 4\nReal | 5 | 6")
    assert [(c.categoria, c.serie, c.valor) for c in cel] == [("Meta", "2016", 3.0), ("Meta", "2017", 4.0),
                                                                ("Real", "2016", 5.0), ("Real", "2017", 6.0)]


def test_celdas_con_varias_series_toman_el_nombre_de_la_cabecera():
    texto = "| año | uno | dos |\n| --- | --- | --- |\n| 0 | 1.5 | 2.5 |\n| 1 | 3 | 4 |"
    cel = celdas_de_texto(texto)
    assert [(c.categoria, c.serie, c.valor) for c in cel] == [("0", "uno", 1.5), ("0", "dos", 2.5),
                                                                ("1", "uno", 3.0), ("1", "dos", 4.0)]


def test_cabecera_numerica_cuenta_como_datos_y_la_basura_no_da_celdas():
    assert len(celdas_de_texto("x | 1 | 2\ny | 3 | 4")) == 4
    assert celdas_de_texto("") == [] and celdas_de_texto("solo una linea") == [] and celdas_de_texto("a|b\nc|d") == []


def test_longitud_de_probabilidades_incoherente_no_rompe():
    assert len(celdas_de_texto("a | b\nc | 3", [0.5, 0.5])) == 1


def test_grafico_de_celdas_marca_origen_confianza_y_dudosos():
    cel = celdas_de_texto("t | v\nA | 10\nB | 20", [1.0] * 6 + [0.9] * 3 + [0.2] * 5 + [0.1] * 2)
    g = grafico_de_celdas(cel, (0, 0, 80, 60), umbral=0.5, segundos=1.5)
    assert g.origen == "modelo" and g.tipo == "tabla_modelo" and g.escala == "modelo"
    assert all(v.origen == "modelo" for v in g.valores) and len(g.valores) == 2
    assert [v.dudoso for v in g.valores] == [v.confianza < 0.5 for v in g.valores]
    assert g.tabla(True) and len(g.tabla()) == sum(not v.dudoso for v in g.valores)
    assert g.a_dict()["origen"] == "modelo" and json.dumps(g.a_dict())
    assert Grafico("desconocido", (0, 0, 1, 1)).origen == "clasico"


# ------------------------------------------------------------------------------------------------ híbrido
def _barras_f2():
    from tests.test_graficos_lector import _barras

    return _barras([40, 80, 60], ["uno", "dos", "tres"], impresos=True)


class _LectorFalso:
    def __init__(self, texto="t | v\nA | 10\nB | 20\n", fallo=None):
        self.texto, self.fallo, self.llamadas = texto, fallo, 0

    def generar(self, img, tope_fichas=500, tope_segundos=120.0):
        self.llamadas += 1
        if self.fallo:
            raise self.fallo
        return Generacion(texto=self.texto, prob_caracter=[0.9] * len(self.texto), motivo="fin", fichas=7)


def test_puerta_de_f2():
    assert f2_basta(3, 3, 0.9) and f2_basta(1, 2, 0.0) and not f2_basta(1, 3, 0.9)
    assert not f2_basta(0, 0, 1.0) and not f2_basta(0, 5, 1.0)
    assert f2_basta(2, 2, 0.5, (1, 0.5, 0.0)) and not f2_basta(2, 2, 0.4, (1, 0.5, 0.0))
    assert len(PUERTA_F2) == 3


def test_hibrido_deja_a_f2_lo_que_f2_lee_bien_y_no_llama_al_modelo():
    img, lineas = _barras_f2()
    lec = _LectorFalso()
    g = leer_hibrido(img, lineas, lec)
    assert lec.llamadas == 0 and g.origen == "clasico" and g.tipo.startswith("barras") and g.tabla()


def test_hibrido_llama_al_modelo_cuando_f2_sale_vacio():
    img = np.full((120, 160, 3), 255, np.uint8)
    lec = _LectorFalso()
    g = leer_hibrido(img, [], lec, regla=None)
    assert lec.llamadas == 1 and g.origen == "modelo" and g.tipo == "tabla_modelo"
    assert g.tabla() == [["A", "", 10.0], ["B", "", 20.0]] and g.confianza > 0.5
    assert any("modelo: fin" in a for a in g.avisos) and g.segundos >= 0


def test_hibrido_forzar_modelo_ignora_la_puerta():
    img, lineas = _barras_f2()
    lec = _LectorFalso()
    assert leer_hibrido(img, lineas, lec, forzar_modelo=True, regla=None).origen == "modelo" and lec.llamadas == 1


def test_hibrido_con_caja_recorta_para_el_modelo():
    vistas = []

    class Lec(_LectorFalso):
        def generar(self, img, **k):
            vistas.append(img.shape[:2])
            return super().generar(img, **k)

    img = np.full((200, 300, 3), 255, np.uint8)
    g = leer_hibrido(img, [], Lec(), caja=(50, 20, 250, 120))
    assert vistas == [(100, 200)] and g.caja == (0.0, 0.0, 200.0, 100.0)


def test_hibrido_si_el_modelo_falla_o_no_da_tabla_queda_f2_con_aviso():
    img = np.full((120, 160, 3), 255, np.uint8)
    g = leer_hibrido(img, [], _LectorFalso(fallo=RuntimeError("se cayó")))
    assert g.origen == "clasico" and not g.tabla() and any("fallo RuntimeError" in a for a in g.avisos)
    g = leer_hibrido(img, [], _LectorFalso(texto="nada que leer"))
    assert g.origen == "clasico" and any("sin tabla" in a for a in g.avisos)


def test_hibrido_umbral_deja_dudosos_los_numeros_poco_seguros():
    img = np.full((120, 160, 3), 255, np.uint8)
    lec = _LectorFalso()
    g = leer_hibrido(img, [], lec, umbral=0.95, regla=None)
    assert g.origen == "modelo" and g.tabla() == [] and len(g.tabla(True)) == 2


# ------------------------------------------------------------------------------------------------ verificación
def test_constantes_del_modelo_estan_fijadas():
    assert c2t_modelo.URL.startswith("https://") and len(c2t_modelo.COMMIT) == 40
    assert c2t_modelo.LICENCIA == "Apache-2.0"
    for tabla in (c2t_modelo.SHA256, c2t_modelo.SHA256_FUENTE):
        assert all(len(h) == 64 and int(h, 16) >= 0 for h in tabla.values())
    assert set(c2t_modelo.SHA256_FUENTE) == set(c2t_modelo.BYTES_FUENTE)


def test_prompt_fijo_tiene_la_forma_del_oficial():
    assert PROMPT_ANTES[-1] == 151857 and PROMPT_DESPUES[0] == 151858 and FICHA_IMAGEN not in PROMPT_ANTES
    assert len(PROMPT_ANTES) + N_FICHAS_IMAGEN + len(PROMPT_DESPUES) == 286


def test_modelo_disponible_y_verificacion_detectan_ausencia_y_alteracion(tmp_path, monkeypatch):
    c = c2t_modelo.carpeta_modelo(tmp_path)
    assert not c2t_modelo.modelo_disponible(tmp_path)
    c.mkdir(parents=True)
    pequeno = {n: f"contenido de {n}".encode() for n in c2t_modelo.SHA256}
    import hashlib

    monkeypatch.setattr(c2t_modelo, "SHA256", {n: hashlib.sha256(b).hexdigest() for n, b in pequeno.items()})
    c2t_modelo._verificados.clear()
    with pytest.raises(c2t_modelo.ModeloGraficoError, match="falta"):
        c2t_modelo.verificar_modelo(c)
    for n, b in pequeno.items():
        (c / n).write_bytes(b)
    assert c2t_modelo.modelo_disponible(tmp_path)
    c2t_modelo.verificar_modelo(c)
    (c / "vision.onnx").write_bytes(b"alterado!")
    with pytest.raises(c2t_modelo.ModeloGraficoError, match="SHA-256"):
        c2t_modelo.verificar_modelo(c)


def test_lector_modelo_no_carga_un_modelo_alterado(tmp_path):
    c = c2t_modelo.carpeta_modelo(tmp_path)
    c.mkdir(parents=True)
    for n in c2t_modelo.SHA256:
        (c / n).write_bytes(b"x")
    c2t_modelo._verificados.clear()
    with pytest.raises(c2t_modelo.ModeloGraficoError):
        LectorModelo(c)


def test_descarga_rechaza_un_sha_inesperado(tmp_path):
    fuente = tmp_path / "fuente"
    fuente.mkdir()
    for n in c2t_modelo.SHA256_FUENTE:
        (fuente / n).write_bytes(b"no es el modelo")
    with pytest.raises(c2t_modelo.ModeloGraficoError, match="SHA-256 inesperado"):
        c2t_modelo.descargar(tmp_path / "m", fuente=fuente)
    assert not (tmp_path / "m" / c2t_modelo.SUBCARPETA).exists()


def test_los_ids_del_prompt_coinciden_con_el_tokenizador_oficial():
    """Solo si hay ``transformers`` y los safetensors (``LEGERE_C2T_SAFETENSORS``): compara el prompt fijo."""
    ruta = os.environ.get("LEGERE_C2T_SAFETENSORS")
    pytest.importorskip("transformers")
    if not ruta or not (Path(ruta) / "tokenizer.json").is_file():
        pytest.skip("sin LEGERE_C2T_SAFETENSORS")
    from transformers import AutoTokenizer

    sistema = "You should follow the instructions carefully and explain your answers in detail."
    texto = (f"<|im_start|>system\n{sistema}<|im_end|><|im_start|>user\n<img>" + "<imgpad>" * 256
             + "</img>\nChart to table<|im_end|><|im_start|>assistant\n")
    ids = AutoTokenizer.from_pretrained(ruta)(texto)["input_ids"]
    assert tuple(ids) == PROMPT_ANTES + (FICHA_IMAGEN,) * N_FICHAS_IMAGEN + PROMPT_DESPUES


# ------------------------------------------------------------------------------------------------ modelo real
def _modelos_reales() -> Path:
    return Path(os.environ.get("LEGERE_MODELOS", "modelos"))


@pytest.fixture(scope="module")
def lector_real():
    if not c2t_modelo.modelo_disponible(_modelos_reales()):
        pytest.skip("modelo de gráficos no instalado")
    lec = LectorModelo(c2t_modelo.carpeta_modelo(_modelos_reales()))
    yield lec
    lec.cerrar()


@pytest.mark.slow
def test_modelo_real_lee_un_grafico_de_barras_y_da_confianza(lector_real):
    from tests.test_graficos_lector import _barras

    img, _ = _barras([40, 80, 60], ["uno", "dos", "tres"], impresos=True)
    g = lector_real.generar(img, tope_segundos=90)
    cel = celdas_de_texto(g.texto, g.prob_caracter)
    assert g.motivo in ("fin", "bucle") and len(cel) >= 2
    assert all(0.0 <= c.p_valor <= 1.0 for c in cel)


@pytest.mark.slow
@pytest.mark.parametrize("nombre", ["ruido", "enorme", "blanca"])
def test_modelo_real_con_entrada_hostil_termina_acotado(lector_real, nombre):
    rng = np.random.default_rng(1)
    img = {"ruido": rng.integers(0, 255, (900, 1200, 3), dtype=np.uint8),
           "enorme": cv2.resize(rng.integers(0, 255, (200, 300, 3), dtype=np.uint8), (9000, 6000),
                                interpolation=cv2.INTER_NEAREST),
           "blanca": np.full((50, 50, 3), 255, np.uint8)}[nombre]
    t0 = time.perf_counter()
    g = lector_real.generar(img, tope_fichas=500, tope_segundos=40)
    assert g.fichas <= 500 and g.motivo in ("fin", "tope", "bucle", "tiempo")
    assert time.perf_counter() - t0 < 40 + 25                 # tope + preproceso/visión de la última pasada


def test_cabecera_traspuesta_con_esquina_de_texto_y_anios_no_se_toma_por_datos():
    # verificación g4 (22-oct): «Characteristic | 2016 | 2017» emitía los años como valores inventados
    cel = celdas_de_texto("Characteristic | 2016 | 2017 | 2018\nAvance | 544.2 | 738.2 | 887.3")
    assert [(c.categoria, c.serie, c.valor) for c in cel] == [("Avance", "2016", 544.2), ("Avance", "2017", 738.2),
                                                               ("Avance", "2018", 887.3)]
    assert len(celdas_de_texto("x | 1 | 2\ny | 3 | 4")) == 4          # una cabecera que no son años sigue contando como datos

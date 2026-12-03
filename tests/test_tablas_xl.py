"""Piezas opcionales de estructura de tabla (SLANeXt, clasificador, celdas RT-DETR): sin modelos."""

from __future__ import annotations

import numpy as np
import pytest

from legereocr.motores.descarga import REGISTRO, sha256_conocidos_de_archivo
from legereocr.tablas import modo_estructura
from legereocr.tablas.estructura import (VOCAB_SLANET, CeldaEstructura, EstructuraSLANet,
                                         RejillaTabla, _nms, reasignar_cajas)


def _rejilla(n: int) -> RejillaTabla:
    celdas = [CeldaEstructura(fila=i // 2, columna=i % 2) for i in range(n)]
    return RejillaTabla(n_filas=(n + 1) // 2, n_columnas=2, celdas=celdas, confianza=1.0)


def test_vocabulario_slanet_tiene_48_tokens():
    assert len(VOCAB_SLANET) == 48
    assert "<td>" in VOCAB_SLANET and ' colspan="2"' in VOCAB_SLANET


def test_modo_por_defecto_es_slanet(monkeypatch):
    monkeypatch.delenv("LEGERE_TABLAS_ESTRUCTURA", raising=False)
    assert modo_estructura() == "slanet"
    from types import SimpleNamespace
    assert modo_estructura(SimpleNamespace(nombre="equilibrado")) == "auto"
    assert modo_estructura(SimpleNamespace(nombre="auto->maximo")) == "auto"
    assert modo_estructura(SimpleNamespace(nombre="minimo")) == "slanet"
    monkeypatch.setenv("LEGERE_TABLAS_ESTRUCTURA", "XL")
    assert modo_estructura() == "xl"
    assert modo_estructura(SimpleNamespace(nombre="maximo")) == "xl"


def test_modelos_opcionales_registrados_con_sha_fijado():
    for clave in ("tabla_slanext_wired", "tabla_slanext_wireless", "tabla_clasificador",
                  "tabla_celdas_wired", "tabla_celdas_wireless"):
        m = REGISTRO[clave]
        assert m.opcional
        assert all(e.url.startswith("https://") and e.sha256 for e in m.espejos)
        assert sha256_conocidos_de_archivo(m.archivo)


def test_nms_quita_duplicados_y_recorta_al_recorte():
    cajas = [(0, 0, 10, 10, 0.9), (1, 1, 10, 10, 0.5), (20, 0, 40, 10, 0.8), (-5, 30, 500, 50, 0.7)]
    salida = [c[:4] for c in _nms(cajas, 0.3, ancho=100, alto=60)]
    assert (0, 0, 10, 10) in salida and (20, 0, 40, 10) in salida
    assert (1, 1, 10, 10) not in salida
    assert (0.0, 30.0, 100.0, 50.0) in salida


def test_reasignar_cajas_ordena_por_filas_y_luego_x():
    cajas = [(60, 0, 100, 10), (0, 0, 50, 10), (60, 20, 100, 30), (0, 21, 50, 30)]
    nueva = reasignar_cajas(_rejilla(4), cajas)
    assert nueva is not None
    por_pos = {(c.fila, c.columna): c.caja for c in nueva.celdas}
    assert por_pos[(0, 0)] == (0, 0, 50, 10) and por_pos[(0, 1)] == (60, 0, 100, 10)
    assert por_pos[(1, 0)] == (0, 21, 50, 30) and por_pos[(1, 1)] == (60, 20, 100, 30)


def test_reasignar_cajas_exige_misma_cantidad():
    assert reasignar_cajas(_rejilla(4), [(0, 0, 1, 1)] * 3) is None
    assert reasignar_cajas(_rejilla(0), []) is None


def test_bbox_por_eje_escala_x_con_ancho_e_y_con_alto():
    est = EstructuraSLANet("no_existe.onnx", vocabulario=list(VOCAB_SLANET), lado=512, bbox_por_eje=True)
    est._vocab = ["sos", *[t for t in VOCAB_SLANET if t != "<td>"], "<td></td>", "eos"]
    vocab = est._vocab
    n = len(vocab)
    probs = np.zeros((4, n), dtype=np.float32)
    for paso, token in enumerate(["<tr>", "<td></td>", "</tr>", "eos"]):
        probs[paso, vocab.index(token)] = 1.0
    bboxes = np.zeros((4, 8), dtype=np.float32)
    bboxes[1] = [0.1, 0.2, 0.5, 0.2, 0.5, 0.6, 0.1, 0.6]
    rej = est._decodificar(bboxes, probs, alto=100, ancho=400)
    assert rej.n_filas == 1 and rej.n_columnas == 1
    assert rej.celdas[0].caja == pytest.approx((40.0, 20.0, 200.0, 60.0), abs=1e-3)


def _extractor_sin_modelos(tmp_path):
    import threading

    from legereocr.tablas import ExtractorTablas

    ext = object.__new__(ExtractorTablas)
    ext._modelos_dir = tmp_path
    ext._perfil_ort = None
    ext._xl = {}
    ext._xl_fallidos = set()
    ext._clasificador = None
    ext._candado_xl = threading.Lock()
    return ext


def test_slanext_alterado_cae_a_slanet_con_aviso_y_sin_reintentar(tmp_path, monkeypatch, caplog):
    import legereocr.tablas as tablas
    from legereocr.motores.descarga import ModeloAlteradoError, ruta_modelo

    monkeypatch.delenv("LEGERE_TABLAS_XL", raising=False)
    ruta = ruta_modelo("tabla_slanext_wired", tmp_path)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(b"truncado")
    llamadas = []

    def _falla(*a, **k):
        llamadas.append(1)
        raise ModeloAlteradoError("sha256 no coincide")

    monkeypatch.setattr(tablas, "EstructuraSLANet", _falla)
    ext = _extractor_sin_modelos(tmp_path)
    recorte = np.full((40, 60, 3), 255, np.uint8)
    with caplog.at_level("WARNING"):
        assert ext._estructura_xl(recorte) is None
        assert ext._estructura_xl(recorte) is None
    assert len(llamadas) == 1
    assert sum("SLANet-plus" in r.getMessage() for r in caplog.records) == 1


def test_slanext_ausente_avisa_una_vez(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("LEGERE_TABLAS_XL", raising=False)
    from legereocr import tablas
    monkeypatch.setattr(tablas, "_XL_AVISADOS", set())
    ext = _extractor_sin_modelos(tmp_path)
    recorte = np.full((40, 60, 3), 255, np.uint8)
    with caplog.at_level("DEBUG", logger="legereocr.tablas"):
        assert ext._estructura_xl(recorte) is None
        assert ext._estructura_xl(recorte) is None
    avisos = [r for r in caplog.records if "falta el modelo" in r.getMessage()]
    assert len(avisos) == 1 and avisos[0].levelno == 20     # INFO: el modelo es opcional, no un error

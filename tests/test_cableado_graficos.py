"""Cableado opt-in de gráficos (``graficos=`` / ``LEGERE_GRAFICOS``): apagado por defecto, sin tocar nada."""

import sys

import numpy as np
import pytest
from PIL import Image

from legereocr import Legere
from legereocr.api import _graficos_activos
from legereocr.tipos import Linea, Pagina, Transformacion


def _procesar(cruda, devolver_imagen=False, **_):
    pag = Pagina(indice=cruda.indice, ancho=40, alto=30,
                 lineas=[Linea(texto="a", caja=(0, 0, 5, 5), confianza=0.9, palabras=[])],
                 transformacion=Transformacion(), diagnostico={})
    return (pag, np.zeros((30, 40, 3), np.uint8)) if devolver_imagen else pag


@pytest.fixture
def legere(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_RELACIONES", "0")
    monkeypatch.delenv("LEGERE_GRAFICOS", raising=False)
    lg = Legere(perfil="equilibrado", modelos_dir=tmp_path, workers=1)
    monkeypatch.setattr(lg, "_procesar_pagina", _procesar)
    vistas = []
    monkeypatch.setattr(lg, "_adjuntar_graficos", lambda pagina, imagen: vistas.append(pagina.indice))
    lg._vistas = vistas
    yield lg
    lg.cerrar()


@pytest.fixture
def imagen(tmp_path):
    ruta = tmp_path / "p.png"
    Image.new("RGB", (40, 30), "white").save(ruta)
    return ruta


def test_interruptor_de_entorno(monkeypatch):
    monkeypatch.delenv("LEGERE_GRAFICOS", raising=False)
    assert _graficos_activos(False) is False and _graficos_activos(True) is True
    monkeypatch.setenv("LEGERE_GRAFICOS", "1")
    assert _graficos_activos(False) is True
    monkeypatch.setenv("LEGERE_GRAFICOS", "0")
    assert _graficos_activos(True) is False


def test_apagado_por_defecto_no_toca_nada_ni_carga_el_modulo(legere, imagen):
    sys.modules.pop("legereocr.graficos", None)
    doc = legere.analizar(imagen)
    assert legere._vistas == [] and not hasattr(doc.paginas[0], "graficos")
    assert "legereocr.graficos" not in sys.modules


def test_graficos_true_y_env_lo_encienden(legere, imagen, monkeypatch):
    legere.analizar(imagen, graficos=True)
    monkeypatch.setenv("LEGERE_GRAFICOS", "1")
    legere.analizar(imagen)
    assert legere._vistas == [0, 0]


def test_ocr_recorte_devuelve_cajas_en_pixeles_del_recorte(legere, monkeypatch):
    from legereocr.api import _IntentoOcr

    visto = {}

    def falso(img, dpi, *a, **k):
        visto["forma"] = img.shape[:2]
        ln = Linea(texto="100", caja=(200.0, 100.0, 300.0, 140.0), confianza=0.9,
                   palabras=[])
        return _IntentoOcr(todas=[ln], n_dudosas=0, n_volteadas=0, reocr={}, limite_det=0)

    monkeypatch.setattr(legere, "_ocr_nucleo", falso)
    recorte = np.full((300, 500, 3), 255, np.uint8)
    lineas = legere._ocr_recorte_grafico(recorte)
    f = visto["forma"][1] / 500.0                      # el recorte chico se amplía para el OCR
    assert f > 1.0 and lineas[0].caja == pytest.approx((200 / f, 100 / f, 300 / f, 140 / f), abs=1e-3)


def test_leer_grafico_respeta_el_tope_de_pixeles(legere, tmp_path, monkeypatch):
    """Ruta o matriz: una imagen por encima de ``LEGERE_MAX_PIXELS`` se rechaza antes de decodificarla u OCR-earla."""
    from legereocr.limites import SeguridadError

    ruta = tmp_path / "grande.png"
    Image.new("RGB", (200, 100), "white").save(ruta)
    monkeypatch.setenv("LEGERE_MAX_PIXELS", "1000")
    monkeypatch.setattr(legere, "_ocr_recorte_grafico", lambda img: pytest.fail("no debe llegar al OCR"))
    with pytest.raises(SeguridadError):
        legere.leer_grafico(ruta)
    with pytest.raises(SeguridadError):
        legere.leer_grafico(np.full((100, 200, 3), 255, np.uint8))


# ------------------------------------------------------------------------------------------ modo híbrido (G4)
def test_modo_de_graficos_entorno_y_parametro(monkeypatch):
    from legereocr.api import _graficos_modo

    monkeypatch.delenv("LEGERE_GRAFICOS", raising=False)
    assert [_graficos_modo(p) for p in (False, True, "hibrido", "HIBRIDO", "", "otra")] == \
        ["", "clasico", "hibrido", "hibrido", "", "clasico"]
    monkeypatch.setenv("LEGERE_GRAFICOS", "hibrido")
    assert _graficos_modo(False) == "hibrido" and _graficos_activos(False) is True
    monkeypatch.setenv("LEGERE_GRAFICOS", "0")
    assert _graficos_modo("hibrido") == "" and _graficos_activos("hibrido") is False
    monkeypatch.setenv("LEGERE_GRAFICOS", "1")
    assert _graficos_modo("hibrido") == "clasico"


def test_segundos_del_modelo_de_graficos(monkeypatch, caplog):
    import logging

    from legereocr.api import _graficos_segundos

    monkeypatch.delenv("LEGERE_GRAFICOS_SEGUNDOS", raising=False)
    assert _graficos_segundos() == 120.0
    for valor, esperado in (("30", 30.0), ("", 120.0), (" 45 ", 45.0), ("1", 1.0), ("3600", 3600.0)):
        monkeypatch.setenv("LEGERE_GRAFICOS_SEGUNDOS", valor)
        with caplog.at_level(logging.WARNING, logger="legereocr.api"):
            caplog.clear()
            assert _graficos_segundos() == esperado
            assert not caplog.records            # válido: sin aviso
    # fuera de rango: se ACOTA (nunca cae en silencio al default) y avisa
    for valor, esperado in (("0.5", 1.0), ("0", 1.0), ("-5", 1.0), ("99999", 3600.0)):
        monkeypatch.setenv("LEGERE_GRAFICOS_SEGUNDOS", valor)
        with caplog.at_level(logging.WARNING, logger="legereocr.api"):
            caplog.clear()
            assert _graficos_segundos() == esperado
            assert any("acota" in r.getMessage() for r in caplog.records)
    # errata: default con aviso
    for valor in ("abc", "nan", "inf", "1,5"):
        monkeypatch.setenv("LEGERE_GRAFICOS_SEGUNDOS", valor)
        with caplog.at_level(logging.WARNING, logger="legereocr.api"):
            caplog.clear()
            assert _graficos_segundos() == 120.0
            assert any("default" in r.getMessage() for r in caplog.records)


def test_leer_grafico_con_matriz_invalida_da_error_claro(legere):
    import numpy as np

    for malo in (np.zeros((0, 0, 3), np.uint8), np.zeros((5, 0, 3), np.uint8), np.zeros(7, np.uint8),
                 np.zeros((4, 4, 2), np.uint8), np.zeros((2, 2, 2, 3), np.uint8)):
        with pytest.raises(ValueError, match="matriz válida"):
            legere.leer_grafico(malo)


def test_hibrido_sin_el_modelo_falla_claro_y_rapido(legere, imagen, monkeypatch):
    from legereocr.api import ModelosFaltantesError

    with pytest.raises(ModelosFaltantesError, match="graficos-modelo"):
        legere.analizar(imagen, graficos="hibrido")
    monkeypatch.setenv("LEGERE_GRAFICOS", "hibrido")
    with pytest.raises(ModelosFaltantesError):
        legere.analizar(imagen)
    with pytest.raises(ModelosFaltantesError):
        legere.leer_grafico(np.full((100, 200, 3), 255, np.uint8), modelo=True)
    assert legere._vistas == []


def test_hibrido_con_el_modelo_pide_adjuntar_en_modo_hibrido(legere, imagen, monkeypatch):
    import legereocr.graficos.c2t_modelo as cm

    monkeypatch.setattr(cm, "modelo_disponible", lambda *_a, **_k: True)
    visto = []
    monkeypatch.setattr(legere, "_adjuntar_graficos", lambda pagina, imagen, hibrido=False: visto.append(hibrido))
    legere.analizar(imagen, graficos="hibrido")
    legere.analizar(imagen, graficos=True)
    assert visto == [True, False]


def test_leer_grafico_hibrido_usa_el_lector_del_modelo(legere, monkeypatch):
    import legereocr.graficos.c2t_modelo as cm
    from legereocr.graficos.chart2table import Generacion

    monkeypatch.setattr(cm, "modelo_disponible", lambda *_a, **_k: True)
    monkeypatch.setattr(legere, "_ocr_recorte_grafico", lambda img: [])

    class Lector:
        llamadas = 0

        def generar(self, img, **_k):
            Lector.llamadas += 1
            t = "t | v\nA | 3\nB | 4\n"
            return Generacion(texto=t, prob_caracter=[0.8] * len(t), motivo="fin", fichas=5)

        def cerrar(self):
            pass

    monkeypatch.setattr(legere, "_lector_modelo_graficos", lambda: Lector())
    monkeypatch.setenv("LEGERE_GRAFICOS_ANCLAJE", "0")      # la puerta de anclaje tiene sus propias pruebas
    g = legere.leer_grafico(np.full((100, 200, 3), 255, np.uint8), modelo=True)
    assert g.origen == "modelo" and g.tabla() == [["A", "", 3.0], ["B", "", 4.0]] and Lector.llamadas == 1
    assert legere.leer_grafico(np.full((100, 200, 3), 255, np.uint8)).origen == "clasico"      # por defecto, sin modelo

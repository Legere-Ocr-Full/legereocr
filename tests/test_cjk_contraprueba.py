"""CJK «ruidosa»: se lee también sin la mediana 3x3 y se queda la lectura de mayor confianza por caracter.

Sin modelos: motores falsos (la lógica de decisión y su registro en el diagnóstico).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import legereocr.api as api
from legereocr import Legere
from legereocr.api import _confianza_por_caracter, _cjk_contraprueba_activa, _IntentoOcr
from legereocr.tipos import Linea, Transformacion


@pytest.fixture(autouse=True)
def _sin_entorno(monkeypatch):
    for v in ("LEGERE_CJK_CONTRAPRUEBA", "LEGERE_NIVEL2", "LEGERE_FOTOMETRIA_RESCATE"):
        monkeypatch.delenv(v, raising=False)


class _Cruda:
    indice = 0
    exif_camara = False

    def cargar_imagen(self):
        return np.full((200, 300, 3), 255, np.uint8)

    def liberar_imagen(self):
        pass


def _intento(confs_y_largos) -> _IntentoOcr:
    lineas = [Linea(texto="あ" * n, caja=(0.0, 0.0, 1.0, 1.0), confianza=c, palabras=[]) for c, n in confs_y_largos]
    return _IntentoOcr(todas=lineas, n_dudosas=0, n_volteadas=0, reocr={"n_reocr_rescatadas": 0}, limite_det=960,
                       resumen={"prop_conf_baja": 0.0, "confianza_media": 0.9})


def _legere(monkeypatch, conf_con, conf_sin, cjk=True, ruidosa=True):
    """``corregir`` da una imagen distinta según ``diag['ruidosa']``; el OCR falso lee la confianza según la imagen."""
    lg = Legere(perfil="equilibrado", nivel2=False)
    monkeypatch.setenv("LEGERE_FOTOMETRIA_RESCATE", "0")
    monkeypatch.setattr(api, "giro_verificado_activo", lambda: False)
    monkeypatch.setattr(lg, "_asegurar_motores", lambda: (SimpleNamespace(), SimpleNamespace(), SimpleNamespace(pagina=lambda img: 0)))
    monkeypatch.setattr(api.pre, "diagnosticar", lambda img, **k: {"cjk": cjk, "ruidosa": ruidosa})
    monkeypatch.setattr(api.pre, "corregir",
                        lambda img, diag, nivel=1, modelos_dir=None: (
                            np.full((200, 300, 3), 100 if diag.get("ruidosa") else 200, np.uint8), Transformacion()))
    llamadas = []

    def nucleo(img, dpi, hotwords=None, *, detector_perfil=None):
        llamadas.append(int(img[0, 0, 0]))
        return _intento([(conf_con if img[0, 0, 0] == 100 else conf_sin, 10)])

    monkeypatch.setattr(lg, "_ocr_nucleo", nucleo)
    return lg, llamadas


def test_confianza_por_caracter_pondera_por_largo():
    assert _confianza_por_caracter(_intento([(1.0, 9), (0.0, 1)])) == pytest.approx(0.9)
    assert _confianza_por_caracter(_intento([])) == 0.0


def test_interruptor_de_entorno(monkeypatch):
    assert _cjk_contraprueba_activa() is True
    monkeypatch.setenv("LEGERE_CJK_CONTRAPRUEBA", "0")
    assert _cjk_contraprueba_activa() is False


def test_gana_sin_mediana_si_lee_con_mas_confianza(monkeypatch):
    lg, llamadas = _legere(monkeypatch, 0.80, 0.90)
    pagina, _ = lg._pagina_ocr(_Cruda(), {})
    assert llamadas == [100, 200]
    assert pagina.diagnostico["cjk_contraprueba"] is True and pagina.diagnostico["cjk_sin_mediana_gano"] is True
    assert "cjk_contraprueba" in pagina.diagnostico["tiempos_ms"]


def test_conserva_la_mediana_si_lee_mejor_o_empata(monkeypatch):
    for sin in (0.70, 0.80):
        lg, llamadas = _legere(monkeypatch, 0.80, sin)
        pagina, _ = lg._pagina_ocr(_Cruda(), {})
        assert llamadas == [100, 200]
        assert pagina.diagnostico["cjk_sin_mediana_gano"] is False


def test_latino_o_no_ruidosa_no_lee_dos_veces(monkeypatch):
    for cjk, ruidosa in ((False, True), (True, False)):
        lg, llamadas = _legere(monkeypatch, 0.80, 0.90, cjk=cjk, ruidosa=ruidosa)
        pagina, _ = lg._pagina_ocr(_Cruda(), {})
        assert len(llamadas) == 1 and "cjk_contraprueba" not in pagina.diagnostico


def test_apagada_por_entorno_no_lee_dos_veces(monkeypatch):
    monkeypatch.setenv("LEGERE_CJK_CONTRAPRUEBA", "0")
    lg, llamadas = _legere(monkeypatch, 0.80, 0.90)
    pagina, _ = lg._pagina_ocr(_Cruda(), {})
    assert llamadas == [100] and "cjk_contraprueba" not in pagina.diagnostico

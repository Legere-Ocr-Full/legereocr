"""Regresiones de la prueba de instalación limpia (OpenCV 5, extra excel ausente, aviso XL, import perezoso)."""
import logging
import subprocess
import sys

import cv2
import numpy as np
import pytest

from legereocr.graficos import prep


def _img_con_recta():
    img = np.full((200, 300, 3), 255, np.uint8)
    cv2.line(img, (10, 100), (290, 100), (0, 0, 0), 2)
    return img


@pytest.mark.parametrize("forma", ["cv4", "cv5"])
def test_inclinacion_acepta_forma_de_houghlinesp_de_opencv_4_y_5(monkeypatch, forma):
    segmentos = np.array([[10, 100, 290, 100], [20, 50, 280, 50]], np.int32)
    salida = segmentos.reshape(-1, 1, 4) if forma == "cv4" else segmentos      # OpenCV 4: (N,1,4); 5: (N,4)
    monkeypatch.setattr(cv2, "HoughLinesP", lambda *a, **k: salida)
    assert prep.inclinacion(_img_con_recta()) == pytest.approx(0.0, abs=1e-6)


def test_excel_sin_openpyxl_da_la_receta_de_instalacion(monkeypatch):
    from legereocr import api

    monkeypatch.setitem(sys.modules, "openpyxl", None)
    with pytest.raises(ImportError, match="extra excel"):
        api.Legere.excel(object(), "no_existe.pdf", "salida.xlsx")


def test_aviso_modelo_xl_ausente_es_info_y_una_vez_por_proceso(monkeypatch, caplog, tmp_path):
    import threading

    from legereocr import tablas

    monkeypatch.setattr(tablas, "_XL_AVISADOS", set())
    monkeypatch.delenv("LEGERE_TABLAS_XL", raising=False)
    caplog.set_level(logging.DEBUG, logger="legereocr.tablas")
    recorte = np.zeros((10, 10, 3), np.uint8)
    for _ in range(2):                                   # dos instancias: el aviso sale una sola vez
        ext = object.__new__(tablas.ExtractorTablas)
        ext._xl, ext._xl_fallidos, ext._candado_xl = {}, set(), threading.Lock()
        ext._modelos_dir, ext._clasificador, ext._perfil_ort = tmp_path, None, None
        assert ext._estructura_xl(recorte) is None
    avisos = [r for r in caplog.records if "estructura XL" in r.getMessage()]
    assert len(avisos) == 1
    assert avisos[0].levelno == logging.INFO


def test_import_legereocr_no_carga_descarga():
    codigo = "import sys, legereocr; print('legereocr.motores.descarga' in sys.modules)"
    r = subprocess.run([sys.executable, "-I", "-c", codigo], capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == "False", r.stderr

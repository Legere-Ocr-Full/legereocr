"""Texto CJK denso y nítido: ni la bandera «ruidosa» ni el partido en reglas deben destruirlo (benchmark/idiomas/RESULTADOS-cjk-oct20.md).

Fixtures sintéticos (trazos finos dibujados con cv2): sin modelos ni fuentes del sistema.
"""
import cv2
import numpy as np
import pytest

from legereocr.motores.recorte import partir_en_reglas
from legereocr.perfiles import es_cjk
from legereocr.pre import diagnostico


def _recorte(img, caja):
    x0, y0 = caja.min(axis=0).astype(int)
    x1, y1 = caja.max(axis=0).astype(int)
    return img[y0:y1, x0:x1]


def _pagina_densa() -> np.ndarray:
    """Retícula de «ideogramas» de trazos finos (1 px) y pegados, como una página CJK de 22 px."""
    rng = np.random.default_rng(3)
    img = np.full((240, 400, 3), 255, np.uint8)
    for fila in range(8):
        for col in range(15):
            x, y = 12 + col * 24, 14 + fila * 28
            for _ in range(7):
                a = (x + int(rng.integers(0, 20)), y + int(rng.integers(0, 20)))
                b = (x + int(rng.integers(0, 20)), y + int(rng.integers(0, 20)))
                cv2.line(img, a, b, (20, 20, 20), 1)
    return img


def test_es_cjk():
    assert all(es_cjk(c) for c in ("zh", "zh-tw", "zh-hant", "ja", "ZH"))
    assert not any(es_cjk(c) for c in (None, "", "es", "en", "ko", "ar", "inexistente"))


def test_pagina_densa_limpia_no_es_ruidosa_en_cjk():
    img = _pagina_densa()
    assert diagnostico.diagnosticar(img)["ruidosa"] is True            # latín: sin cambios (la métrica confunde trazo con ruido)
    assert diagnostico.diagnosticar(img, cjk=True)["ruidosa"] is False


def test_ruido_real_sigue_siendo_ruidoso_en_cjk():
    img = _pagina_densa()
    rng = np.random.default_rng(5)
    mascara = rng.random(img.shape[:2]) < 0.02                         # sal y pimienta en el fondo
    img[mascara] = 0
    assert diagnostico.diagnosticar(img, cjk=True)["ruidosa"] is True


def _linea_con_trazo(regla: bool) -> tuple[np.ndarray, np.ndarray]:
    img = np.full((120, 300, 3), 255, np.uint8)
    cv2.putText(img, "ab", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    cv2.putText(img, "cd", (190, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    caja = np.array([[0, 40], [299, 40], [299, 80], [0, 80]], np.float32)
    if regla:
        cv2.line(img, (150, 0), (150, 119), (0, 0, 0), 2)               # sigue por encima y por debajo de la caja
    else:
        cv2.line(img, (150, 41), (150, 79), (0, 0, 0), 2)               # trazo de ideograma: termina dentro de la caja
    return img, caja


@pytest.mark.parametrize("regla,partes_cjk,partes_latin", [(True, 2, 2), (False, 1, 2)])
def test_partir_en_reglas_distingue_regla_de_trazo(regla, partes_cjk, partes_latin):
    img, caja = _linea_con_trazo(regla)
    assert len(partir_en_reglas(img, [caja], _recorte, cjk=True)) == partes_cjk
    assert len(partir_en_reglas(img, [caja], _recorte)) == partes_latin   # comportamiento anterior intacto

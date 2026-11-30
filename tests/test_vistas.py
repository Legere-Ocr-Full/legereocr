"""Vistas de relectura (motores/vistas.py): geometría de la caja, variable de entorno y regla «mejor confianza»."""
import numpy as np
import pytest

from legereocr.motores import vistas as V
from legereocr.motores.reconocimiento import LineaRec


def _linea(texto, conf):
    return LineaRec(texto, conf, (0.0, 0.0, 10.0, 10.0), [], [])


def test_caja_modificada_escala_alto_y_conserva_centro():
    caja = np.float32([[10, 20], [110, 20], [110, 40], [10, 40]])
    c2 = V.caja_modificada(caja, esc_alto=1.5)
    assert np.allclose(c2.mean(0), caja.mean(0))
    assert np.isclose(c2[:, 1].max() - c2[:, 1].min(), 30.0, atol=1e-3)
    assert np.isclose(c2[:, 0].max() - c2[:, 0].min(), 100.0, atol=1e-3)


def test_caja_modificada_giro_mueve_esquinas():
    caja = np.float32([[0, 0], [100, 0], [100, 20], [0, 20]])
    g = V.caja_modificada(caja, giro=2.0)
    assert not np.allclose(g, caja) and np.allclose(g.mean(0), caja.mean(0))


def test_vistas_configuradas(monkeypatch):
    monkeypatch.delenv("LEGERE_VISTAS", raising=False)
    assert V.vistas_configuradas() == ()
    monkeypatch.setenv("LEGERE_VISTAS", "1")
    assert V.vistas_configuradas() == V.RECETA_DEFECTO
    monkeypatch.setenv("LEGERE_VISTAS", "alto12,alto15")
    assert V.vistas_configuradas() == ("alto12", "alto15")
    monkeypatch.setenv("LEGERE_VISTAS", "no_existe")
    with pytest.raises(ValueError):
        V.vistas_configuradas()


class _Falso:
    def __init__(self, lecturas):
        self.lecturas, self.llamadas = lecturas, 0

    def reconocer(self, img, cajas, recortes=None, devolver_logits=False):
        self.llamadas += 1
        return [self.lecturas[k] for k in range(len(cajas))]


def test_releer_solo_dudosas_y_elige_mayor_confianza():
    img = np.full((60, 200, 3), 255, np.uint8)
    cajas = [np.float32([[10, 10], [100, 10], [100, 30], [10, 30]])] * 3
    lineas = [_linea("bien", 0.99), _linea("mal", 0.4), _linea("peor", 0.5)]
    rec = _Falso([_linea("nueva1", 0.8), _linea("nueva2", 0.3)])
    n = V.releer_con_vistas(rec, img, cajas, lineas, vistas=("alto12",), umbral=0.9, delta=0.0)
    assert rec.llamadas == 1
    assert [l.texto for l in lineas] == ["bien", "nueva1", "peor"] and n == 1


def test_releer_apagado_no_hace_nada():
    rec = _Falso([])
    assert V.releer_con_vistas(rec, np.zeros((5, 5, 3), np.uint8), [], [], vistas=()) == 0
    assert rec.llamadas == 0

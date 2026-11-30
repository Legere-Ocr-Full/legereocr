"""Descarte previo de la verificación de 180° por voto del clasificador de línea (giroverif)."""

import numpy as np

from legereocr.motores import giro

IMG = np.full((400, 600, 3), 255, np.uint8)
CAJAS = [np.array([[10, 10 + 60 * i], [500, 10 + 60 * i], [500, 40 + 60 * i], [10, 40 + 60 * i]], np.float32)
         for i in range(4)]


class _Rec:
    def __init__(self):
        self.llamadas = 0

    def reconocer(self, img, cajas, recortes=None):
        self.llamadas += 1

        class L:
            confianza = 0.9
        return [L() for _ in cajas]


class _Ori:
    def __init__(self, angulo, conf):
        self.angulo, self.conf = angulo, conf

    def linea_confianza(self, crop):
        return self.angulo, self.conf


def test_voto_derecha_segura_no_lee(monkeypatch):
    monkeypatch.setenv("LEGERE_GIRO_VOTO", "1")
    rec = _Rec()
    v = giro.verificar_giro_180(IMG, CAJAS, rec, _Ori(0, 0.999))
    assert v["girar"] is False and v.get("razon") == "voto" and rec.llamadas == 0


def test_voto_dudoso_o_de_cabeza_si_lee(monkeypatch):
    monkeypatch.setenv("LEGERE_GIRO_VOTO", "1")
    for ori in (_Ori(0, 0.80), _Ori(180, 0.95)):
        rec = _Rec()
        v = giro.verificar_giro_180(IMG, CAJAS, rec, ori)
        assert rec.llamadas > 0 and "razon" not in v


def test_voto_apagado_por_defecto_y_con_variable(monkeypatch):
    for valor in (None, "0"):
        if valor is None:
            monkeypatch.delenv("LEGERE_GIRO_VOTO", raising=False)
        else:
            monkeypatch.setenv("LEGERE_GIRO_VOTO", valor)
        rec = _Rec()
        giro.verificar_giro_180(IMG, CAJAS, rec, _Ori(0, 0.999))
        assert rec.llamadas > 0

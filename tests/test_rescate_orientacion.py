"""Rescate de líneas de lectura directa floja: candidatas y piso de confianza de la lectura volteada."""
import numpy as np

from legereocr import api


class _Ln:
    def __init__(self, confianza, texto="x"):
        self.confianza = confianza
        self.texto = texto


class _Rec:
    def __init__(self, confs):
        self.confs = confs

    def reconocer(self, img, cajas, recortes=None, **kw):
        return [_Ln(c, "volteada") for c in self.confs]


def _recorte(alto, ancho):
    return np.zeros((alto, ancho, 3), np.uint8)


def test_candidatas_son_flojas_alargadas_y_no_propuestas():
    lineas = [_Ln(0.3), _Ln(0.9), _Ln(0.3), _Ln(0.3), _Ln(0.3)]
    recortes = [_recorte(10, 60), _recorte(10, 60), _recorte(10, 60), _recorte(10, 11), _recorte(10, 15)]
    assert api._candidatas_rescate(lineas, recortes, {2}) == [0, 4]


def test_el_rescate_exige_piso_y_margen():
    cajas = [np.zeros((4, 2), np.float32)] * 3
    recortes = [_recorte(10, 60)] * 3
    lineas = [_Ln(0.30, "a"), _Ln(0.30, "b"), _Ln(0.50, "c")]
    n = api._aplicar_volteo_verificado([0, 1, 2], cajas, recortes, lineas, _Rec([0.99, 0.60, 0.52]), None,
                                       piso=api.PISO_RESCATE)
    assert n == 1
    assert [ln.texto for ln in lineas] == ["volteada", "b", "c"]


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("LEGERE_ORI_RESCATE", "0")
    assert not api._rescate_activo()
    monkeypatch.delenv("LEGERE_ORI_RESCATE")
    assert api._rescate_activo()


def test_filtro_de_rescate_descarta_largas_con_p180_baja(monkeypatch):
    lineas = [_Ln(0.3)] * 5
    recortes = [_recorte(10, 100), _recorte(10, 100), _recorte(10, 100), _recorte(10, 40), _recorte(10, 15)]
    p180 = {0: 0.05, 1: 0.60, 2: 0.25, 3: 0.01}      # el 4 (ratio 1.5) no tiene p180: se relee siempre
    assert api._candidatas_rescate(lineas, recortes, set(), p180) == [1, 2, 3, 4]
    assert api._candidatas_rescate(lineas, recortes, set()) == [0, 1, 2, 3, 4]    # sin p180, sin filtro
    monkeypatch.setenv("LEGERE_RESCATE_FILTRO", "0")
    assert api._candidatas_rescate(lineas, recortes, set(), p180) == [0, 1, 2, 3, 4]


def test_no_se_relee_lo_que_no_puede_ganar():
    cajas = [np.zeros((4, 2), np.float32)] * 3
    recortes = [_recorte(10, 60)] * 3

    class _Cuenta(_Rec):
        n = 0

        def reconocer(self, img, cajas, recortes=None, **kw):
            _Cuenta.n += len(cajas)
            return super().reconocer(img, cajas, recortes, **kw)

    lineas = [_Ln(0.96, "a"), _Ln(0.949, "b"), _Ln(0.30, "c")]
    n = api._aplicar_volteo_verificado([0, 1, 2], cajas, recortes, lineas, _Cuenta([0.9999, 0.9999]), None)
    assert _Cuenta.n == 2 and n == 2     # la de 0.96 no puede ganar por MARGEN_VOLTEO: no se leyó
    assert [ln.texto for ln in lineas] == ["a", "volteada", "volteada"]

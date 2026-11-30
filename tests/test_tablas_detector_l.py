"""Detectores de región de tablas alternativos (PP-DocLayout_plus-L, V3, unión con S): sin modelos reales."""
from __future__ import annotations

import types

import numpy as np
import pytest

from legereocr.motores.descarga import REGISTRO, ruta_modelo
from legereocr.tablas import ExtractorTablas
from legereocr.tablas.detector import (CLASES_LAYOUT, CLASES_LAYOUT_L, DetectorLayout,
                                       DetectorLayoutDETR, DetectorLayoutUnion, RegionLayout)


class _Sesion:
    """Sesión ONNX falsa: devuelve filas fijas y recuerda las entradas."""

    def __init__(self, filas):
        self.filas = np.array(filas, dtype=np.float32)
        self.entradas = None

    def get_inputs(self):
        return [types.SimpleNamespace(name=n) for n in ("im_shape", "image", "scale_factor")]

    def run(self, _salidas, entradas):
        self.entradas = entradas
        return [self.filas, np.array([len(self.filas)])]


def _detector(filas, clases=CLASES_LAYOUT_L):
    d = DetectorLayoutDETR("no_existe.onnx", None, clases)
    d._sesion = _Sesion(filas)
    return d


def test_l_registrado_con_sha_https_y_opcional():
    m = REGISTRO["layout_l"]
    assert m.opcional and m.espejos[0].url.startswith("https://")
    assert len(m.espejos[0].sha256) == 64 and m.espejos[0].sha256 in m.sha256_conocidos


def test_detr_nombra_clases_y_filtra_por_umbral():
    tabla_l = CLASES_LAYOUT_L.index("table")
    d = _detector([[tabla_l, 0.9, 10, 20, 300, 400],
                   [CLASES_LAYOUT_L.index("text"), 0.8, 0, 0, 50, 50],
                   [tabla_l, 0.3, 0, 0, 90, 90],          # bajo el umbral
                   [-1, 0.99, 0, 0, 90, 90]])             # relleno del NMS
    img = np.full((500, 400, 3), 255, np.uint8)
    regs = d.regiones(img, 0.5)
    assert [r.clase for r in regs] == ["text", "table"]
    mesa = d.regiones_tabla(img, 0.5)
    assert len(mesa) == 1 and mesa[0].clase_id == CLASES_LAYOUT.index("table")
    ent = d._sesion.entradas
    assert ent["image"].shape == (1, 3, 800, 800) and ent["image"].max() <= 1.0
    assert np.allclose(ent["scale_factor"], [[800 / 500, 800 / 400]])


def test_detr_sin_filas_no_falla():
    # página sin tinta: el layout no devuelve ninguna fila (antes: ValueError en el reshape y `tablas_error` falso)
    img = np.full((500, 400, 3), 255, np.uint8)
    for vacio in ([], np.zeros((0, 6), np.float32)):
        d = _detector(vacio)
        assert d.regiones(img, 0.5) == [] and d.regiones_tabla(img, 0.5) == []


def test_detr_recorta_a_la_imagen_y_descarta_cajas_diminutas():
    tabla_l = CLASES_LAYOUT_L.index("table")
    d = _detector([[tabla_l, 0.9, -5, -5, 999, 999], [tabla_l, 0.9, 10, 10, 11, 11]])
    regs = d.regiones_tabla(np.zeros((100, 200, 3), np.uint8), 0.5)
    assert len(regs) == 1 and regs[0].caja == (0.0, 0.0, 200.0, 100.0)


def test_union_junta_y_filtra_tablas():
    class Falso:
        def __init__(self, regs):
            self.regs = regs

        def regiones(self, img, umbral=0.5):
            return self.regs

    a = Falso([RegionLayout("table", 8, 0.7, (0, 50, 10, 60)), RegionLayout("text", 2, 0.9, (0, 0, 5, 5))])
    b = Falso([RegionLayout("table", 8, 0.6, (0, 10, 10, 20))])
    u = DetectorLayoutUnion([a, b])
    assert [r.caja[1] for r in u.regiones(None)] == [0, 10, 50]
    assert [r.caja[1] for r in u.regiones_tabla(None)] == [10, 50]


@pytest.fixture
def carpeta_modelos(tmp_path):
    for clave in ("layout_s", "tabla_slanet", "layout_l", "layout_v3"):
        ruta_modelo(clave, tmp_path).write_bytes(b"x")
    return tmp_path


def _armar(carpeta, modo, monkeypatch, perfil=None):
    if modo is None:
        monkeypatch.delenv("LEGERE_TABLAS_LAYOUT", raising=False)
    else:
        monkeypatch.setenv("LEGERE_TABLAS_LAYOUT", modo)
    s = DetectorLayout(ruta_modelo("layout_s", carpeta), perfil)
    yo = types.SimpleNamespace(_modelos_dir=carpeta, _detector=s)
    return ExtractorTablas._armar_detector(yo, ruta_modelo, perfil), s


@pytest.mark.parametrize("modo,tipo", [("s", DetectorLayout), ("l", DetectorLayoutDETR), ("v3", DetectorLayoutDETR),
                                       ("s+l", DetectorLayoutUnion), ("s+v3", DetectorLayoutUnion),
                                       ("raro", DetectorLayout)])
def test_modo_de_detector_por_variable(carpeta_modelos, monkeypatch, modo, tipo):
    assert type(_armar(carpeta_modelos, modo, monkeypatch)[0]) is tipo


def test_la_union_reusa_el_detector_s_de_las_figuras(carpeta_modelos, monkeypatch):
    union, s = _armar(carpeta_modelos, "s+l", monkeypatch)
    assert union._detectores[0] is s


@pytest.mark.parametrize("perfil,tipo", [("maximo", DetectorLayoutDETR), ("equilibrado->maximo", DetectorLayoutDETR),
                                         ("minimo", DetectorLayout), (None, DetectorLayout)])
def test_defecto_por_perfil(carpeta_modelos, monkeypatch, perfil, tipo):
    p = types.SimpleNamespace(nombre=perfil) if perfil else None
    assert type(_armar(carpeta_modelos, None, monkeypatch, p)[0]) is tipo


def test_la_variable_manda_sobre_el_perfil(carpeta_modelos, monkeypatch):
    p = types.SimpleNamespace(nombre="maximo")
    assert type(_armar(carpeta_modelos, "s", monkeypatch, p)[0]) is DetectorLayout


def test_sin_el_onnx_se_usa_s(carpeta_modelos, monkeypatch):
    ruta_modelo("layout_l", carpeta_modelos).unlink()
    ruta_modelo("layout_v3", carpeta_modelos).unlink()
    assert type(_armar(carpeta_modelos, "s+l", monkeypatch)[0]) is DetectorLayout
    p = types.SimpleNamespace(nombre="maximo")
    assert type(_armar(carpeta_modelos, None, monkeypatch, p)[0]) is DetectorLayout

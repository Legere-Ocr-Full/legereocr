"""Orden de lectura guiado por regiones de layout (post.orden_red), sin modelo."""

import numpy as np

from legereocr.post import ordenar
from legereocr.post.orden_red import Region, detectar_regiones, ordenar_por_regiones
from legereocr.tipos import Linea


def _l(texto, x0, y0, x1, y1):
    return Linea(texto=texto, caja=(x0, y0, x1, y1), confianza=0.99, palabras=[])


def test_regiones_mandan_sobre_la_heuristica():
    # una calle de 10 px (< valle X) mezclaría las columnas por filas; la red las separa
    lineas = [_l(f"{c}{i}", x0, 100 + 30 * i, x0 + 200, 125 + 30 * i)
              for i in range(4) for c, x0 in (("a", 100), ("b", 310))]
    regiones = [Region("text", 0.9, (90, 90, 305, 240), 1.0),
                Region("text", 0.9, (300, 90, 520, 240), 2.0)]
    textos = [l.texto for l in ordenar_por_regiones(lineas, regiones, 700, 400)]
    assert textos == ["a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3"]


def test_orden_asignado_y_sin_mutar_entrada():
    lineas = [_l("x", 10, 10, 90, 30), _l("y", 10, 50, 90, 70)]
    regiones = [Region("text", 0.9, (0, 0, 100, 40), 2.0), Region("text", 0.9, (0, 40, 100, 80), 1.0)]
    salida = ordenar_por_regiones(lineas, regiones, 100, 100)
    assert [l.texto for l in salida] == ["y", "x"]
    assert [l.orden for l in salida] == [0, 1]
    assert all(l.orden == -1 for l in lineas)


def test_sin_regiones_cae_a_la_heuristica():
    lineas = [_l("b", 10, 60, 90, 80), _l("a", 10, 10, 90, 30)]
    assert [l.texto for l in ordenar_por_regiones(lineas, [], 100, 100)] == \
        [l.texto for l in ordenar(lineas, 100, 100)]


def test_linea_fuera_de_toda_region_va_a_la_mas_cercana():
    lineas = [_l("lejos", 400, 10, 480, 30), _l("dentro", 10, 10, 90, 30)]
    regiones = [Region("text", 0.9, (0, 0, 100, 40), 1.0), Region("text", 0.9, (300, 0, 420, 40), 2.0)]
    assert [l.texto for l in ordenar_por_regiones(lineas, regiones, 500, 100)] == ["dentro", "lejos"]


def test_regiones_graficas_no_reciben_lineas_y_degeneradas_al_final():
    lineas = [_l("foto", 10, 10, 90, 30), _l("roto", 5, 5, 5, 5), _l("texto", 10, 50, 90, 70)]
    regiones = [Region("image", 0.9, (0, 0, 100, 40), 1.0), Region("text", 0.9, (0, 40, 100, 80), 2.0)]
    textos = [l.texto for l in ordenar_por_regiones(lineas, regiones, 100, 100)]
    assert textos[-1] == "roto" and set(textos) == {"foto", "roto", "texto"}


class _Sesion:
    def run(self, _salidas, entradas):
        assert entradas["image"].shape == (1, 3, 800, 800)
        assert np.allclose(entradas["scale_factor"], [[800 / 200, 800 / 100]])
        filas = np.array([[22, 0.95, 10, 20, 50, 60, 3], [21, 0.20, 0, 0, 5, 5, 1],
                          [0, 0.90, 60, 20, 90, 60, 2]], np.float32)
        return [filas, np.array([3], np.int32), np.zeros((3, 4, 4), np.int32)]


def test_detectar_regiones_filtra_umbral_y_ordena():
    regiones = detectar_regiones(np.zeros((200, 100, 3), np.uint8), _Sesion())
    assert [(r.clase, r.orden) for r in regiones] == [("abstract", 2.0), ("text", 3.0)]


# ----------------------------- integración (modo, respaldo, registro) -----------------------------

from types import SimpleNamespace

from legereocr.post import orden_red


def test_modo_orden_defecto_por_perfil_y_override(monkeypatch):
    monkeypatch.delenv("LEGERE_ORDEN", raising=False)
    assert orden_red.modo_orden(SimpleNamespace(nombre="maximo")) == "auto"
    assert orden_red.modo_orden(SimpleNamespace(nombre="equilibrado")) == "auto"
    monkeypatch.setenv("LEGERE_ORDEN", "red")
    assert orden_red.modo_orden(SimpleNamespace(nombre="minimo")) == "red"
    monkeypatch.setenv("LEGERE_ORDEN", "heuristica")
    assert orden_red.modo_orden(SimpleNamespace(nombre="maximo")) == "heuristica"
    monkeypatch.setenv("LEGERE_ORDEN", "otra")
    assert orden_red.modo_orden(SimpleNamespace(nombre="maximo")) == "auto"


def test_abrir_sesion_sin_modelo_devuelve_none(tmp_path):
    assert orden_red.abrir_sesion(tmp_path) is None


def test_modelo_alterado_no_se_carga_y_cae_a_none(tmp_path):
    (tmp_path / "pp_doclayoutv3.onnx").write_bytes(b"no es el modelo")
    assert orden_red.abrir_sesion(tmp_path) is None


def test_registro_fija_sha_https_y_archivo():
    from legereocr.motores.descarga import REGISTRO, sha256_conocidos_de_archivo
    m = REGISTRO[orden_red.CLAVE_MODELO]
    assert m.opcional and all(e.url.startswith("https://huggingface.co/PaddlePaddle/") for e in m.espejos)
    assert sha256_conocidos_de_archivo(m.archivo) == m.sha256_conocidos and len(m.sha256_conocidos) == 1
    assert m.espejos[0].sha256 in m.sha256_conocidos


def test_api_ordenar_usa_red_y_cae_a_heuristica_si_falla(monkeypatch, tmp_path):
    from legereocr import Legere
    monkeypatch.setenv("LEGERE_ORDEN", "red")
    lg = Legere(perfil="minimo", modelos_dir=tmp_path)
    lineas = [_l(f"{c}{i}", x0, 100 + 30 * i, x0 + 200, 125 + 30 * i)
              for i in range(4) for c, x0 in (("a", 100), ("b", 310))]
    img = np.zeros((400, 700, 3), np.uint8)
    # sin modelo: heuristica (no revienta)
    assert len(lg._ordenar_lineas(lineas, img, 700, 400)) == 8
    # con sesion falsa: manda la red
    lg._orden_red = _Sesion()
    monkeypatch.setattr(orden_red, "detectar_regiones", lambda i, s: [
        Region("text", 0.9, (90, 90, 305, 240), 1.0), Region("text", 0.9, (300, 90, 520, 240), 2.0)])
    textos = [l.texto for l in lg._ordenar_lineas(lineas, img, 700, 400)]
    assert textos == ["a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3"]
    # la red falla: respaldo heuristico
    def roto(i, s):
        raise RuntimeError("x")
    monkeypatch.setattr(orden_red, "detectar_regiones", roto)
    assert len(lg._ordenar_lineas(lineas, img, 700, 400)) == 8
    lg.cerrar()

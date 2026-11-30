"""Modo de orden ``auto`` (la red solo manda si confirma columnas) y calles angostas con sangría."""

import pytest

from legereocr.post import ordenar
from legereocr.post import orden_red
from legereocr.post.orden_red import Region, hay_columnas, ordenar_auto
from legereocr.tipos import Linea


def _l(texto, x0, y0, x1, y1):
    return Linea(texto=texto, caja=(x0, y0, x1, y1), confianza=0.99, palabras=[])


def _dos_columnas(n=4, calle=10):
    return [_l(f"{c}{i}", x0, 100 + 30 * i, x0 + 200, 125 + 30 * i)
            for i in range(n) for c, x0 in (("a", 100), ("b", 300 + calle))]


REG_COLUMNAS = [Region("text", 0.9, (90, 90, 299, 160), 1.0), Region("text", 0.9, (90, 165, 299, 240), 2.0),
                Region("text", 0.9, (300, 90, 520, 160), 3.0), Region("text", 0.9, (300, 165, 520, 240), 4.0)]


def test_modo_auto_es_valido(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv("LEGERE_ORDEN", "auto")
    assert orden_red.modo_orden(SimpleNamespace(nombre="equilibrado")) == "auto"


def test_hay_columnas_con_dos_regiones_de_texto_lado_a_lado():
    assert hay_columnas(_dos_columnas(), REG_COLUMNAS)


def test_no_hay_columnas_con_regiones_apiladas_o_tablas_o_graficas():
    lineas = [_l(f"l{i}", 100, 100 + 30 * i, 500, 125 + 30 * i) for i in range(6)]
    apiladas = [Region("text", 0.9, (90, 90, 510, 180), 1.0), Region("text", 0.9, (90, 190, 510, 280), 2.0)]
    assert not hay_columnas(lineas, apiladas)
    tablas = [Region("table", r.confianza, r.caja, r.orden) for r in REG_COLUMNAS]
    assert not hay_columnas(_dos_columnas(), tablas)
    graficas = [Region("image", r.confianza, r.caja, r.orden) for r in REG_COLUMNAS]
    # una sola pareja de regiones lado a lado no basta (formularios con dos bloques sueltos)
    assert not hay_columnas(_dos_columnas(), REG_COLUMNAS[:1] + REG_COLUMNAS[2:3])
    assert not hay_columnas(_dos_columnas(), graficas)
    assert not hay_columnas(_dos_columnas(), [])


def test_ordenar_auto_usa_la_red_solo_si_confirma_columnas():
    lineas = _dos_columnas()
    textos = [l.texto for l in ordenar_auto(lineas, REG_COLUMNAS, 700, 400)]
    assert textos == ["a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3"]
    # sin confirmación de la red: lo que dé la heurística, sin tocar nada más
    assert ([l.texto for l in ordenar_auto(lineas, [], 700, 400)]
            == [l.texto for l in ordenar(lineas, 700, 400)])


def test_ordenar_auto_no_muta_la_entrada():
    lineas = _dos_columnas()
    ordenar_auto(lineas, REG_COLUMNAS, 700, 400)
    assert all(l.orden == -1 for l in lineas)


def test_preselector_distingue_columnas_de_una_sola_columna_y_de_formularios():
    una = [_l(f"l{i}", 100, 100 + 30 * i, 700, 125 + 30 * i) for i in range(12)]
    assert orden_red.columnas_por_geometria(una) == 0          # renglones que cruzan la página
    dos = _dos_columnas(12, calle=60)
    assert orden_red.columnas_por_geometria(dos) == 2
    assert orden_red.merece_red(dos) and not orden_red.merece_red(una)
    # etiqueta / valor: rótulos angostos (< 6 alturas) no cuentan como columna de texto
    formulario = [_l(f"e{i}", 100, 100 + 30 * i, 180, 125 + 30 * i) for i in range(12)]
    formulario += [_l(f"v{i}", 400, 100 + 30 * i, 700, 125 + 30 * i) for i in range(12)]
    assert not orden_red.merece_red(formulario)
    assert orden_red.columnas_por_geometria([]) == 0


def test_columnas_con_sangria_y_calle_angosta_se_leen_por_columna():
    # tres columnas de 14 renglones, calle de 12 px (< 1 altura) y la 3.ª línea de cada párrafo con sangría:
    # el borde izquierdo alineado es ~67 %, por debajo del 70 % antiguo
    lineas = []
    for c, x0 in enumerate((100, 420, 740)):
        for i in range(14):
            sangria = 40 if i % 3 == 0 else 0
            lineas.append(_l(f"c{c}r{i:02d}", x0 + sangria, 100 + 32 * i, x0 + 308, 128 + 32 * i))
    esperado = [f"c{c}r{i:02d}" for c in range(3) for i in range(14)]
    assert [l.texto for l in ordenar(lineas, 1100, 700)] == esperado


def test_api_auto_consulta_la_red_solo_si_la_geometria_sugiere_columnas(monkeypatch, tmp_path):
    import numpy as np

    from legereocr import Legere
    monkeypatch.setenv("LEGERE_ORDEN", "auto")
    lg = Legere(perfil="minimo", modelos_dir=tmp_path)
    img = np.zeros((500, 700, 3), np.uint8)
    llamadas = []
    columnas = [Region("text", 0.9, (90, 90, 305, 460), 1.0), Region("text", 0.9, (355, 90, 565, 460), 2.0)]
    monkeypatch.setattr(orden_red, "detectar_regiones", lambda i, s: llamadas.append(1) or columnas)
    lg._orden_red = object()                                # sesión falsa: el modelo no hace falta
    una = [_l(f"u{i}", 100, 100 + 30 * i, 700, 125 + 30 * i) for i in range(12)]
    assert [l.texto for l in lg._ordenar_lineas(una, img, 700, 500)] == [f"u{i}" for i in range(12)]
    assert llamadas == []
    textos = [l.texto for l in lg._ordenar_lineas(_dos_columnas(12, calle=60), img, 700, 500)]
    assert llamadas == [1]
    assert textos == [f"a{i}" for i in range(12)] + [f"b{i}" for i in range(12)]
    lg.cerrar()


def test_api_auto_sin_modelo_cae_a_la_heuristica_sin_aviso(monkeypatch, tmp_path, caplog):
    import logging

    import numpy as np

    from legereocr import Legere
    monkeypatch.setenv("LEGERE_ORDEN", "auto")
    lg = Legere(perfil="minimo", modelos_dir=tmp_path)
    with caplog.at_level(logging.WARNING):
        assert len(lg._ordenar_lineas(_dos_columnas(12, calle=60), np.zeros((500, 700, 3), np.uint8), 700, 500)) == 24
    assert not [r for r in caplog.records if "orden de lectura" in r.getMessage()]
    lg.cerrar()

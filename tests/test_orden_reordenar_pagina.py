"""Reorden de ``pagina.lineas`` con las regiones que la red ya entregó (``orden_red.reordenar_pagina``), sin modelo."""

from legereocr.post.orden_red import Region, reordenar_pagina
from legereocr.tipos import Linea, Pagina, Transformacion


def _l(texto, x0, y0, x1, y1, orden):
    return Linea(texto=texto, caja=(x0, y0, x1, y1), confianza=0.99, palabras=[], orden=orden)


def _pagina(lineas, regiones, **extra):
    p = Pagina(indice=0, ancho=600, alto=800, lineas=lineas, transformacion=Transformacion(), **extra)
    p.regiones = regiones
    return p


def _dos_columnas_en_filas():
    # orden de entrada «por filas» (izquierda, derecha, izquierda, derecha...): lo que daría la heurística
    return [_l("izq uno", 50, 100, 250, 120, 0), _l("der uno", 350, 100, 550, 120, 1),
            _l("izq dos", 50, 130, 250, 150, 2), _l("der dos", 350, 130, 550, 150, 3)]


def _regiones_columnas():
    return [Region("text", 0.9, (40, 90, 260, 160), 1.0), Region("text", 0.9, (340, 90, 560, 160), 2.0),
            Region("text", 0.9, (40, 400, 260, 470), 3.0), Region("text", 0.9, (340, 400, 560, 470), 4.0)]


def _con_columnas_abajo():
    return _dos_columnas_en_filas() + [_l("izq tres", 50, 410, 250, 430, 4), _l("der tres", 350, 410, 550, 430, 5)]


def test_con_columnas_confirmadas_la_red_manda():
    p = _pagina(_con_columnas_abajo(), _regiones_columnas())
    assert reordenar_pagina(p) is True
    assert [l.texto for l in p.lineas] == ["izq uno", "izq dos", "der uno", "der dos", "izq tres", "der tres"]
    assert [l.orden for l in p.lineas] == list(range(6))


def test_las_dudosas_siguen_al_final():
    lineas = _con_columnas_abajo() + [_l("dudosa", 50, 700, 250, 720, 6)]
    p = _pagina(lineas, _regiones_columnas())
    p.diagnostico["n_dudosas"] = 1
    reordenar_pagina(p)
    assert p.lineas[-1].texto == "dudosa" and p.lineas[-1].orden == 6


def test_modo_heuristica_no_toca_nada():
    p = _pagina(_con_columnas_abajo(), _regiones_columnas())
    antes = [l.texto for l in p.lineas]
    assert reordenar_pagina(p, "heuristica") is False
    assert [l.texto for l in p.lineas] == antes


def test_sin_columnas_confirmadas_manda_la_heuristica():
    una_sola = [Region("text", 0.9, (40, 90, 560, 160), 1.0)]
    p = _pagina(_dos_columnas_en_filas(), una_sola)
    antes = [l.texto for l in p.lineas]
    assert reordenar_pagina(p) is False
    assert [l.texto for l in p.lineas] == antes


def test_sin_regiones_o_nativa_no_cambia():
    sin = Pagina(indice=0, ancho=600, alto=800, lineas=_con_columnas_abajo(), transformacion=Transformacion())
    assert reordenar_pagina(sin) is False
    nativa = _pagina(_con_columnas_abajo(), _regiones_columnas(), origen_texto="nativo")
    assert reordenar_pagina(nativa) is False

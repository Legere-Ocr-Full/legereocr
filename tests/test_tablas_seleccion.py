"""Elección entre la rejilla del defecto y la de TableFormer por AJUSTE a las palabras (``tablas.seleccion``).

Todo sintético: celdas y cajas de palabras a mano, y reglas dibujadas con OpenCV. Sin modelos.
"""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

from legereocr.tablas import ExtractorTablas, seleccion


def _celda(fila, col, caja, texto="x", rowspan=1):
    return SimpleNamespace(fila=fila, columna=col, rowspan=rowspan, colspan=1, caja=caja, texto=texto)


def _palabras(n_filas=4, n_cols=3):
    """Una palabra por (fila, columna) en una rejilla de 100x30 px por celda; también son las «líneas»."""
    return [(c * 100 + 10, f * 30 + 8, c * 100 + 90, f * 30 + 22) for f in range(n_filas) for c in range(n_cols)]


def _rejilla_buena(n_filas=4, n_cols=3):
    return [_celda(f, c, (c * 100, f * 30, c * 100 + 100, f * 30 + 30)) for f in range(n_filas) for c in range(n_cols)]


def _rejilla_filas_fundidas(n_cols=3, n_filas=4):
    """Todas las filas metidas en una sola celda alta por columna: «filas de menos»."""
    return [_celda(0, c, (c * 100, 0, c * 100 + 100, n_filas * 30), "x") for c in range(n_cols)]


def test_rejilla_que_explica_el_texto_puntua_mas_que_la_de_filas_fundidas():
    pal = _palabras()
    buena = seleccion.rasgos_ajuste(_rejilla_buena(), pal, pal, 4)
    fundida = seleccion.rasgos_ajuste(_rejilla_filas_fundidas(), pal, pal, 1)
    assert buena["huecos"] == 0 and buena["partidas65"] == 0 and buena["filas_menos"] == 0
    assert fundida["filas_menos"] > 0.5
    assert seleccion.puntaje(buena) > seleccion.puntaje(fundida) + 0.3


def test_palabras_en_un_hueco_o_cortadas_por_una_frontera_restan():
    pal = _palabras()
    sin_ultima_col = [c for c in _rejilla_buena() if c.columna < 2]          # las palabras de la col. 2 caen en un hueco
    r = seleccion.rasgos_ajuste(sin_ultima_col, pal, pal, 4)
    assert abs(r["huecos"] - 1 / 3) < 1e-6
    # una frontera vertical a mitad de cada palabra de la columna 0 las parte
    cortada = [_celda(f, 0, (0, f * 30, 50, f * 30 + 30)) for f in range(4)] \
        + [_celda(f, 1, (50, f * 30, 200, f * 30 + 30)) for f in range(4)] \
        + [_celda(f, 2, (200, f * 30, 300, f * 30 + 30)) for f in range(4)]
    assert seleccion.rasgos_ajuste(cortada, pal, pal, 4)["partidas65"] > 0.2


def test_filas_sin_texto_se_miden_como_filas_vacias():
    pal = _palabras(2, 3)
    celdas = _rejilla_buena(4, 3)
    for c in celdas:
        if c.fila >= 2:
            c.texto = ""
    r = seleccion.rasgos_ajuste(celdas, pal, pal, 4)
    assert abs(r["filas_vacias"] - 0.5) < 1e-6


def test_elegir_pide_ganar_por_el_margen():
    buena = seleccion.rasgos_ajuste(_rejilla_buena(), _palabras(), _palabras(), 4)
    fundida = seleccion.rasgos_ajuste(_rejilla_filas_fundidas(), _palabras(), _palabras(), 1)
    assert seleccion.elegir(fundida, buena, margen_min=0.0)           # la alterna ajusta mejor: gana
    assert not seleccion.elegir(buena, fundida, margen_min=0.0)
    assert seleccion.elegir(buena, buena, margen_min=0.0)             # empate: gana la alterna con margen 0
    assert not seleccion.elegir(buena, buena, margen_min=0.05)        # con margen positivo, el empate se queda el defecto
    assert seleccion.elegir(buena, buena, margen_min=-0.05)


def test_veto_si_la_alterna_deja_palabras_fuera_de_toda_celda():
    pal = _palabras()
    completa = seleccion.rasgos_ajuste(_rejilla_buena(), pal, pal, 4)
    # mismas filas y sin otro defecto, pero la columna 2 no existe: una de cada tres palabras cae en un hueco
    sin_col = seleccion.rasgos_ajuste([c for c in _rejilla_buena() if c.columna < 2], pal, pal, 4)
    assert sin_col["huecos"] > seleccion.TOL_HUECOS
    assert not seleccion.elegir(completa, sin_col, margen_min=-1.0)     # ni con margen muy favorable
    assert seleccion.elegir(sin_col, completa, margen_min=-1.0)


def test_sin_celdas_o_sin_palabras_la_alterna_no_gana():
    pal = _palabras()
    vacio = seleccion.rasgos_ajuste([], pal, pal, 0)
    buena = seleccion.rasgos_ajuste(_rejilla_buena(), pal, pal, 4)
    assert seleccion.puntaje(vacio) == 0.0
    assert not seleccion.elegir(buena, vacio, margen_min=0.0)
    assert seleccion.puntaje(seleccion.rasgos_ajuste(_rejilla_buena(), [], [], 4)) == 0.0


def _tabla_img(n_reglas: int, alto=300, ancho=500):
    img = np.full((alto, ancho, 3), 255, np.uint8)
    for k in range(n_reglas):
        y = int((k + 1) * alto / (n_reglas + 1))
        cv2.line(img, (10, y), (ancho - 10, y), (0, 0, 0), 2)
    for k in range(6):                                                       # texto: no son reglas
        cv2.putText(img, "alfa bravo", (20 + (k % 3) * 150, 40 + k * 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    return img


def test_reglas_horizontales_cuenta_las_reglas_largas_y_no_el_texto():
    assert seleccion.reglas_horizontales(_tabla_img(0))["total"] == 0
    assert seleccion.reglas_horizontales(_tabla_img(1))["total"] == 1
    r = seleccion.reglas_horizontales(_tabla_img(5))
    assert r["total"] == 5 and r["internas"] >= 3
    corta = _tabla_img(0)
    cv2.line(corta, (10, 150), (150, 150), (0, 0, 0), 2)                     # una raya de 30 % del ancho no es regla
    assert seleccion.reglas_horizontales(corta)["total"] == 0
    assert seleccion.reglas_horizontales(None)["total"] == 0


def test_variables_de_entorno_con_valores_invalidos_vuelven_al_defecto(monkeypatch):
    monkeypatch.setenv("LEGERE_TABLAS_TF_REGLAS", "mucho")
    monkeypatch.setenv("LEGERE_TABLAS_TF_ESCANEO", "otra")
    monkeypatch.setenv("LEGERE_TABLAS_TF_MARGEN", "x")
    assert seleccion.max_reglas() == seleccion.MAX_REGLAS
    assert seleccion.modo_escaneo() == seleccion.ESCANEO
    assert seleccion.margen() == seleccion.MARGEN
    monkeypatch.setenv("LEGERE_TABLAS_TF_REGLAS", "2")
    monkeypatch.setenv("LEGERE_TABLAS_TF_ESCANEO", "tf")
    assert seleccion.max_reglas() == 2 and seleccion.modo_escaneo() == "tf"


# ----------------------------------------------------------------- el modo tf_auto del extractor (con un doble)
def _tabla(celdas, n_filas):
    return SimpleNamespace(celdas=celdas, n_filas=n_filas, verificacion={})


def _extractor_falso(tabla_def, tabla_tf):
    llamadas = []
    falso = SimpleNamespace(_tf_aviso=False)
    falso._tabla_defecto = lambda *a, **k: (llamadas.append("def"), tabla_def)[1]
    falso._tabla_tableformer = lambda *a, **k: (llamadas.append("tf"), tabla_tf)[1]
    return falso, llamadas


def _pagina(n_reglas, fondo=255):
    img = _tabla_img(n_reglas)
    if fondo < 254:
        img = np.minimum(img, fondo).astype(np.uint8)
    palabras = [SimpleNamespace(caja=c, texto="x") for c in _palabras()]
    lineas = [SimpleNamespace(caja=c, texto="x") for c in _palabras()]
    return img, (0, 0, 500, 300), palabras, lineas


def test_tf_auto_digital_sin_reglas_corre_los_dos_y_elige_por_ajuste():
    img, caja, palabras, lineas = _pagina(0)
    buena, fundida = _tabla(_rejilla_buena(), 4), _tabla(_rejilla_filas_fundidas(), 1)
    falso, llamadas = _extractor_falso(fundida, buena)                      # TableFormer ajusta mejor
    t = ExtractorTablas._extraer_tf_auto(falso, None, lineas, img, caja, palabras)
    assert t is buena and llamadas == ["def", "tf"] and t.verificacion["tf_auto"]["elegida"] == "tableformer"
    falso, llamadas = _extractor_falso(buena, fundida)                      # el defecto ajusta mejor: se queda
    t = ExtractorTablas._extraer_tf_auto(falso, None, lineas, img, caja, palabras)
    assert t is buena and t.verificacion["tf_auto"]["elegida"] == "defecto"


def test_tf_auto_digital_con_rejilla_y_defecto_que_ajusta_bien_no_corre_tableformer():
    img, caja, palabras, lineas = _pagina(3)
    buena = _tabla(_rejilla_buena(), 4)
    falso, llamadas = _extractor_falso(buena, _tabla(_rejilla_filas_fundidas(), 1))
    t = ExtractorTablas._extraer_tf_auto(falso, None, lineas, img, caja, palabras)
    assert t is buena and llamadas == ["def"]


def test_tf_auto_digital_con_rejilla_pero_defecto_que_ajusta_mal_si_prueba_tableformer():
    img, caja, palabras, lineas = _pagina(3)
    buena, fundida = _tabla(_rejilla_buena(), 4), _tabla(_rejilla_filas_fundidas(), 1)
    falso, llamadas = _extractor_falso(fundida, buena)
    t = ExtractorTablas._extraer_tf_auto(falso, None, lineas, img, caja, palabras)
    assert t is buena and llamadas == ["def", "tf"]


def test_tf_auto_sin_modelos_de_tableformer_se_queda_con_el_defecto():
    img, caja, palabras, lineas = _pagina(0)
    buena = _tabla(_rejilla_buena(), 4)
    falso, llamadas = _extractor_falso(buena, None)                         # _tabla_tableformer devuelve None
    assert ExtractorTablas._extraer_tf_auto(falso, None, lineas, img, caja, palabras) is buena
    img, caja, palabras, lineas = _pagina(0, fondo=235)                     # y en escaneo
    falso, llamadas = _extractor_falso(buena, None)
    assert ExtractorTablas._extraer_tf_auto(falso, None, lineas, img, caja, palabras) is buena


def test_tf_auto_en_escaneo_perezoso_por_defecto(monkeypatch):
    img, caja, palabras, lineas = _pagina(0, fondo=235)
    buena, fundida = _tabla(_rejilla_buena(), 4), _tabla(_rejilla_filas_fundidas(), 1)
    falso, llamadas = _extractor_falso(fundida, buena)                      # TableFormer ajusta bien: no se corre el defecto
    t = ExtractorTablas._extraer_tf_auto(falso, None, lineas, img, caja, palabras)
    assert t is buena and llamadas == ["tf"]
    falso, llamadas = _extractor_falso(buena, fundida)                      # TableFormer ajusta mal: se corre el defecto y gana
    t = ExtractorTablas._extraer_tf_auto(falso, None, lineas, img, caja, palabras)
    assert t is buena and llamadas == ["tf", "def"] and t.verificacion["tf_auto"]["elegida"] == "defecto"


def test_tf_auto_escaneo_con_los_otros_modos(monkeypatch):
    img, caja, palabras, lineas = _pagina(0, fondo=235)
    buena, fundida = _tabla(_rejilla_buena(), 4), _tabla(_rejilla_filas_fundidas(), 1)
    monkeypatch.setenv("LEGERE_TABLAS_TF_ESCANEO", "defecto")
    falso, llamadas = _extractor_falso(fundida, buena)
    assert ExtractorTablas._extraer_tf_auto(falso, None, lineas, img, caja, palabras) is fundida and llamadas == ["def"]
    monkeypatch.setenv("LEGERE_TABLAS_TF_ESCANEO", "tf")
    falso, llamadas = _extractor_falso(fundida, buena)
    assert ExtractorTablas._extraer_tf_auto(falso, None, lineas, img, caja, palabras) is buena and llamadas == ["tf"]
    monkeypatch.setenv("LEGERE_TABLAS_TF_ESCANEO", "ajuste")
    falso, llamadas = _extractor_falso(fundida, buena)
    assert ExtractorTablas._extraer_tf_auto(falso, None, lineas, img, caja, palabras) is buena and sorted(llamadas) == ["def", "tf"]


def test_tf_auto_tabla_enorme_digital_no_prueba_tableformer():
    img, caja, palabras, lineas = _pagina(0)
    grande = _tabla(_rejilla_buena(), seleccion.MAX_FILAS + 1)
    falso, llamadas = _extractor_falso(grande, _tabla(_rejilla_buena(), 4))
    assert ExtractorTablas._extraer_tf_auto(falso, None, lineas, img, caja, palabras) is grande and llamadas == ["def"]

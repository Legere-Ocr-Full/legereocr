"""Texto que el OCR inventa sobre un dibujo (salidas.basura_figuras): Word y Markdown. Datos sintéticos."""
from __future__ import annotations

import numpy as np
import pytest

from legereocr.salidas import basura_figuras as bf
from legereocr.tipos import Linea, Pagina, Transformacion

REGION = (100.0, 100.0, 700.0, 500.0)


def _lin(texto, caja, conf=0.99):
    return Linea(texto=texto, caja=caja, confianza=conf, palabras=[])


def _pagina(lineas, n_dudosas=0):
    return Pagina(indice=0, ancho=800, alto=600, lineas=lineas, transformacion=Transformacion(),
                  diagnostico={"n_dudosas": n_dudosas})


def _papel():
    return np.full((600, 800, 3), 255, np.uint8)


def _texto_en(img, caja):
    """Tinta con varias manchas dentro de la caja: parece texto para la medida de tinta."""
    x0, y0, x1, y1 = (int(v) for v in caja)
    for k in range(x0 + 2, x1 - 6, 10):
        img[y0 + 3:y1 - 3, k:k + 4] = 0


def test_racha_improbable():
    assert bf.racha_improbable("BCDFGHJKLMN")                  # sin vocales
    assert bf.racha_improbable("ELELELIL")                     # repeticion periodica
    assert bf.racha_improbable("AEIOUAEIOU")                   # solo vocales
    assert not bf.racha_improbable("COMPRESSOR")
    assert not bf.racha_improbable("Safety and Health")
    assert not bf.racha_improbable("12345 .067")


@pytest.mark.parametrize("texto", ["Привет мир", "Ελληνικά κείμενο", "中文图表标题说明", "日本語のテキスト",
                                   "اللغة العربية", "ภาษาไทยข้อความ"])
def test_escritura_no_latina_no_es_improbable(texto):
    assert not bf.racha_improbable(texto)


def test_consonantes_se_cuentan_por_palabra():
    assert not bf.racha_improbable("Durchschnitt Werte")       # 7 consonantes seguidas en una palabra real
    assert not bf.racha_improbable("first strength")           # unidas, «rststr» sumaría 6


def test_baja_confianza_en_figura_se_aparta_y_la_buena_no():
    img = _papel()
    malo = _lin("NOTNETENNEL", (150, 120, 400, 160), 0.36)
    bueno = _lin("COMPRESSOR", (150, 200, 400, 240), 0.99)
    fuera = _lin("zzzzz", (150, 540, 400, 580), 0.2)
    _texto_en(img, malo.caja), _texto_en(img, bueno.caja), _texto_en(img, fuera.caja)
    pag = _pagina([bueno, fuera, malo], n_dudosas=0)
    out = bf.lineas_de_basura(pag, img, [REGION])
    assert out == [malo]


def test_sin_regiones_no_actua():
    img = _papel()
    malo = _lin("xx", (150, 120, 400, 160), 0.2)
    assert bf.lineas_de_basura(_pagina([malo]), img, []) == []


def test_tabla_y_figura_previa_se_respetan():
    img = _papel()
    malo = _lin("NOTNET", (150, 120, 400, 160), 0.3)
    _texto_en(img, malo.caja)

    class F:
        caja = (140, 110, 410, 170)
    assert bf.lineas_de_basura(_pagina([malo]), img, [REGION], cajas_excluir=[(140, 110, 410, 170)]) == []
    assert bf.lineas_de_basura(_pagina([malo]), img, [REGION], figuras_previas=[F()]) == []


def test_caja_en_blanco_y_mancha_unica_son_tinta_que_no_es_letra():
    img = _papel()
    vacia = _lin("TEARVTOR", (150, 120, 400, 160), 0.87)
    mancha = _lin("*", (450, 120, 466, 136), 0.97)
    img[124:134, 454:462] = 0
    real = _lin("Date and Time", (150, 200, 400, 240), 0.97)
    _texto_en(img, real.caja)
    out = bf.lineas_de_basura(_pagina([vacia, mancha, real]), img, [REGION])
    assert vacia in out and mancha in out and real not in out


def test_dudosa_del_pipeline_en_figura_se_aparta_aunque_su_confianza_alcance():
    img = _papel()
    firme = _lin("PRESSURE", (150, 200, 400, 240), 0.99)
    simbolo = _lin(":", (450, 300, 460, 320), 0.87)           # un signo suelto: dudosa del pipeline (ultima de la lista)
    _texto_en(img, firme.caja)
    img[304:316, 452:458] = 0
    out = bf.lineas_de_basura(_pagina([firme, simbolo], n_dudosas=1), img, [REGION])
    assert out == [simbolo]


def test_word_apartado_es_recorte_con_texto_alternativo(monkeypatch):
    from legereocr.salidas import word

    class R:
        clase, caja = "image", REGION
    img = _papel()
    malo = _lin("IINRELLECSETA", (150, 120, 400, 160), 0.28)
    bueno = _lin("EXHAUST", (150, 200, 400, 240), 0.99)
    _texto_en(img, malo.caja), _texto_en(img, bueno.caja)
    img[110:170, 140:410] = np.minimum(img[110:170, 140:410], 120)
    pag = _pagina([bueno, malo])
    nueva, figs = word._recortes_de_basura_en_figura(pag, img, {"todas": [R()]})
    assert [ln.texto for ln in nueva.lineas] == ["EXHAUST"]
    assert len(figs) == 1 and figs[0].alt == "IINRELLECSETA" and figs[0].transparente
    monkeypatch.setenv("LEGERE_BASURA_FIGURA", "0")
    igual, nada = word._recortes_de_basura_en_figura(pag, img, {"todas": [R()]})
    assert igual is pag and nada == []


def test_markdown_omite_basura_de_figura(monkeypatch):
    import importlib

    md = importlib.import_module("legereocr.salidas.markdown")     # el paquete exporta la funcion con el mismo nombre

    class R:
        def __init__(self, clase, caja):
            self.clase, self.caja = clase, caja
    malo = _lin("NOTNETENNEL", (150, 120, 400, 160), 0.55)
    bueno = _lin("EXHAUST", (150, 200, 400, 240), 0.99)
    pag = _pagina([bueno, malo])
    assert md._basura_de_figura(pag, [R("image", REGION)]) == set()      # opt-in en Markdown
    monkeypatch.setenv("LEGERE_BASURA_FIGURA_MD", "1")
    assert md._basura_de_figura(pag, [R("image", REGION), R("text", (0, 0, 800, 600))]) == {id(malo)}
    assert md._basura_de_figura(pag, [R("header_image", REGION)]) == set()      # solo figuras del cuerpo
    monkeypatch.setenv("LEGERE_BASURA_FIGURA", "0")
    assert md._basura_de_figura(pag, [R("image", REGION)]) == set()

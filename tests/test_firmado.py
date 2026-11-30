"""«¿Está firmado? ¿Tiene sello?» como dato: rótulos configurables, estados si/no/dudoso y entrada hostil.

Sintético: la página se arma a mano (líneas OCR inventadas + garabatos dibujados con OpenCV).
"""
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from legereocr import firmado
from legereocr.salidas.figuras_doc import FiguraDoc
from legereocr.tipos import Linea, Pagina, Palabra, Transformacion

ANCHO, ALTO = 1000, 1400


def _linea(texto, x0, y0, x1, y1):
    caja = (x0, y0, x1, y1)
    return Linea(texto=texto, caja=caja, confianza=0.95, palabras=[Palabra(texto=texto, caja=caja, confianza=0.95)])


def _pagina(lineas):
    return Pagina(indice=0, ancho=ANCHO, alto=ALTO, lineas=lineas, transformacion=Transformacion(), diagnostico={})


def _lienzo():
    return np.full((ALTO, ANCHO, 3), 255, np.uint8)


def _garabato(img, x0, y0, ancho=260, alto=90, color=(150, 40, 20)):
    pts = np.array([[x0 + int(ancho * t / 60), y0 + alto // 2 + int(alto * 0.4 * np.sin(t / 4.0) * np.cos(t / 11.0))]
                    for t in range(61)], np.int32)
    cv2.polylines(img, [pts], False, color, 4, cv2.LINE_AA)


def _fig(clase, caja):
    return FiguraDoc(caja=caja, png=b"", clase=clase)


# ------------------------------- rótulos -------------------------------

def test_el_nucleo_no_lleva_palabras_de_dominio():
    fuente = Path(firmado.__file__).read_text(encoding="utf-8")
    assert not re.search(r"CONTRATO|NIT|MUNICIPIO|CDP", fuente)
    assert "representante legal" not in firmado.rotulos_efectivos()


def test_rotulos_del_dominio_y_del_entorno(monkeypatch):
    assert "representante legal" in firmado.rotulos_efectivos(dominio="es-legal")
    monkeypatch.setenv("LEGERE_ROTULOS_FIRMA", "Visto bueno|Rubrica")
    r = firmado.rotulos_efectivos(["Aprobado por"])
    assert {"visto bueno", "rubrica", "aprobado por", "firma"} <= set(r)


def test_rotulos_hostiles_no_rompen_la_expresion():
    r = firmado.rotulos_efectivos(["(a+)+$", "[x", "\\", ".*"])
    pag = _pagina([_linea("[x", 100, 100, 200, 130)])
    estados = firmado.estado_de_rotulos(pag, _lienzo(), [], r)
    assert len(estados) == 1                              # coincide como texto literal, no como patron


# ------------------------------- estados -------------------------------

def test_estado_si_con_figura_firma_encima_o_a_la_derecha():
    r = firmado.rotulos_efectivos()
    pag = _pagina([_linea("Firma:", 100, 600, 220, 640)])
    arriba = firmado.estado_de_rotulos(pag, _lienzo(), [_fig("firma", (110, 520, 360, 600))], r)
    assert arriba[0]["estado"] == "si" and arriba[0]["figura"] == 0
    derecha = firmado.estado_de_rotulos(pag, _lienzo(), [_fig("firma", (240, 590, 480, 650))], r)
    assert derecha[0]["estado"] == "si"


def test_la_firma_del_bloque_vecino_no_firma_mi_campo():
    r = firmado.rotulos_efectivos()
    pag = _pagina([_linea("Firma:", 100, 600, 220, 640), _linea("Firma:", 700, 600, 820, 640)])
    vecina = _fig("firma", (710, 520, 960, 600))
    est = firmado.estado_de_rotulos(pag, _lienzo(), [vecina], r)
    assert est[0]["estado"] == "no" and est[0]["figura"] is None      # la firma es del campo de la derecha
    assert est[1]["estado"] == "si" and est[1]["figura"] == 0


def test_un_sello_no_es_una_firma():
    r = firmado.rotulos_efectivos()
    pag = _pagina([_linea("Firma:", 100, 600, 220, 640)])
    est = firmado.estado_de_rotulos(pag, _lienzo(), [_fig("sello", (240, 560, 420, 700))], r)
    assert est[0]["estado"] == "no" and est[0]["figura"] is None


def test_estado_no_y_dudoso_por_tinta_sin_explicar():
    r = firmado.rotulos_efectivos()
    pag = _pagina([_linea("Firma:", 100, 600, 220, 640)])
    assert firmado.estado_de_rotulos(pag, _lienzo(), [], r)[0]["estado"] == "no"
    sucia = _lienzo()
    for y in range(540, 620, 8):                           # manchas sueltas sin clasificar a la derecha
        for x in range(240, 700, 8):
            sucia[y:y + 4, x:x + 4] = 90
    assert firmado.estado_de_rotulos(pag, sucia, [], r)[0]["estado"] == "dudoso"
    assert firmado.estado_de_rotulos(pag, _lienzo(), [_fig("logo", (230, 560, 400, 640))], r)[0]["estado"] == "dudoso"
    reglada = _lienzo()
    reglada[620:623, 240:900] = 0                          # una regla de campo no es una mancha
    assert firmado.estado_de_rotulos(pag, reglada, [], r)[0]["estado"] == "no"


def test_una_frase_larga_con_la_palabra_no_es_un_rotulo():
    pag = _pagina([_linea("La firma del presente documento se realizara en la fecha acordada", 100, 600, 900, 640)])
    assert firmado.estado_de_rotulos(pag, _lienzo(), [], firmado.rotulos_efectivos()) == []


def test_tope_de_rotulos():
    lineas = [_linea("Firma", 50, 20 + 30 * i, 200, 45 + 30 * i) for i in range(100)]
    est = firmado.estado_de_rotulos(_pagina(lineas), _lienzo(), [], firmado.rotulos_efectivos())
    assert len(est) == 40


# ----------------------- extremo a extremo (figuras reales) -----------------------

def test_anotar_pagina_firma_dibujada_es_si_y_sin_firma_es_no():
    img = _lienzo()
    _garabato(img, 120, 480)
    pag = _pagina([_linea("Firma:", 100, 600, 220, 640), _linea("Nombre Inventado", 100, 650, 400, 690)])
    firmado.anotar_pagina(pag, img)
    d = pag.diagnostico["firmas_visuales"]
    assert d["firmado"] == "si" and d["rotulos"][0]["estado"] == "si"
    assert [f["clase"] for f in d["figuras"]] == ["firma"]
    json.dumps(d)                                          # viaja en el JSON

    vacia = _pagina([_linea("Firma:", 100, 600, 220, 640)])
    firmado.anotar_pagina(vacia, _lienzo())
    assert vacia.diagnostico["firmas_visuales"] == {"figuras": [], "rotulos": [
        {"texto": "Firma:", "caja": [100, 600, 220, 640], "estado": "no", "figura": None}], "firmado": "no"}


def test_pagina_sin_rotulos_ni_figuras_no_deja_nada():
    pag = _pagina([_linea("Texto corriente", 100, 100, 400, 130)])
    firmado.anotar_pagina(pag, _lienzo())
    assert "firmas_visuales" not in pag.diagnostico


def test_un_fallo_no_tumba_la_pagina():
    pag = _pagina([_linea("Firma:", 100, 600, 220, 640)])
    firmado.anotar_pagina(pag, None)                        # imagen inexistente
    assert "firmas_visuales" not in pag.diagnostico


def test_texto_de_sellos_leidos_se_adjunta_a_la_figura_sello(monkeypatch):
    pag = _pagina([_linea("Firma:", 100, 600, 220, 640)])
    pag.diagnostico["sellos"] = [{"caja": [300, 500, 480, 680], "texto": "RECIBIDO SINTETICO"}]
    monkeypatch.setattr("legereocr.salidas.figuras_doc.figuras_de_pagina",
                        lambda *a, **k: [_fig("sello", (300, 500, 480, 680))])
    firmado.anotar_pagina(pag, _lienzo())
    f = pag.diagnostico["firmas_visuales"]["figuras"][0]
    assert f["clase"] == "sello" and f["texto"] == "RECIBIDO SINTETICO"


def test_activacion_por_entorno(monkeypatch):
    assert firmado.firmas_visuales_activas(False) is False
    monkeypatch.setenv("LEGERE_FIRMAS_VISUALES", "1")
    assert firmado.firmas_visuales_activas(False) is True


def test_fachada_resuelve_rotulos_con_el_dominio():
    from legereocr import Legere
    with Legere(firmas_visuales=True, dominio="es-legal", rotulos_firma=["Aprobado por"]) as lg:
        assert lg._firmas_visuales is True
        assert {"firma", "representante legal", "aprobado por"} <= set(lg._rotulos_firma)
    with Legere() as lg:
        assert lg._firmas_visuales is False and lg._rotulos_firma is None


# --------------- firma que el OCR leyó como una letra suelta (3.ª verificación) ---------------

def test_firma_leida_como_letra_suelta_alta_es_si_sin_figura():
    r = firmado.rotulos_efectivos()
    pag = _pagina([_linea("Firma:", 100, 600, 220, 640), _linea("J", 260, 520, 340, 610)])
    est = firmado.estado_de_rotulos(pag, _lienzo(), [], r)
    assert est[0]["estado"] == "si" and est[0]["figura"] is None


def test_lectura_corta_pero_baja_o_ancha_no_es_firma():
    r = firmado.rotulos_efectivos()
    baja = _pagina([_linea("Firma:", 100, 600, 220, 640), _linea("J", 260, 590, 300, 630)])
    ancha = _pagina([_linea("Firma:", 100, 600, 220, 640), _linea("J", 260, 520, 700, 610)])
    assert firmado.estado_de_rotulos(baja, _lienzo(), [], r)[0]["estado"] != "si"
    assert firmado.estado_de_rotulos(ancha, _lienzo(), [], r)[0]["estado"] != "si"


def test_la_letra_alta_del_bloque_vecino_no_firma_mi_campo():
    r = firmado.rotulos_efectivos()
    pag = _pagina([_linea("Firma:", 100, 600, 220, 640), _linea("Firma:", 400, 600, 520, 640),
                   _linea("J", 560, 520, 640, 610)])
    est = firmado.estado_de_rotulos(pag, _lienzo(), [], r)
    assert est[0]["estado"] != "si" and est[1]["estado"] == "si"


def test_la_letra_alta_dentro_de_un_sello_no_es_firma():
    r = firmado.rotulos_efectivos()
    pag = _pagina([_linea("Firma:", 100, 600, 220, 640), _linea("R", 260, 520, 340, 610)])
    est = firmado.estado_de_rotulos(pag, _lienzo(), [_fig("sello", (240, 500, 360, 630))], r)
    assert est[0]["estado"] != "si"


def test_la_letra_alta_lejos_por_encima_no_es_mi_firma():
    r = firmado.rotulos_efectivos()
    pag = _pagina([_linea("Firma:", 100, 600, 220, 640), _linea("J", 260, 440, 340, 520)])   # termina a 2 alturas
    lejos = _pagina([_linea("Firma:", 100, 600, 220, 640), _linea("J", 260, 400, 340, 490)])  # 2.75 alturas
    assert firmado.estado_de_rotulos(pag, _lienzo(), [], r)[0]["estado"] == "si"
    assert firmado.estado_de_rotulos(lejos, _lienzo(), [], r)[0]["estado"] != "si"


# --------------- cuarta verificación: tinta impresa corta y alta no es firma ---------------

@pytest.mark.parametrize("texto", ["045", "12", "C.C.", "T.P.", "7"])
def test_folio_pagina_y_siglas_altas_no_son_firma(texto):
    r = firmado.rotulos_efectivos()
    pag = _pagina([_linea("Firma:", 100, 600, 220, 640), _linea(texto, 260, 520, 340, 610)])
    assert firmado.estado_de_rotulos(pag, _lienzo(), [], r)[0]["estado"] != "si"


@pytest.mark.parametrize("texto", ["J", "JM", "Ag", "X"])
def test_letras_manuscritas_altas_siguen_siendo_firma(texto):
    r = firmado.rotulos_efectivos()
    pag = _pagina([_linea("Firma:", 100, 600, 220, 640), _linea(texto, 260, 520, 340, 610)])
    assert firmado.estado_de_rotulos(pag, _lienzo(), [], r)[0]["estado"] == "si"

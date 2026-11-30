"""Control de calidad por página: puntaje, causas, en blanco y duplicadas (sin modelos).

Las imágenes son sintéticas (``benchmark/calidad/sinteticas.py``); las líneas OCR se fabrican con
la geometría y las confianzas que el pipeline entregaría, así la prueba no necesita ONNX.
"""

import json
from dataclasses import asdict

import pytest

from benchmark.calidad import sinteticas as S
from legereocr import calidad, pre
from legereocr.tipos import Linea, Pagina, Transformacion


def _lineas(n=25, alto=36, conf=0.97, x0=110, ancho=900, textos=None, y0=120):
    out = []
    for i in range(n):
        y = y0 + i * 52
        t = textos[i] if textos else f"linea de prueba numero {i} con palabras"
        out.append(Linea(texto=t, caja=(x0, y, x0 + ancho, y + alto), confianza=conf, palabras=[], orden=i))
    return out


def _evaluar(img, lineas, n_dudosas=0, rotacion=0, deskew=0.0, escala=1.0, **diag_extra):
    d = pre.diagnosticar(img)
    n = len(lineas)
    bajas = sum(1 for l in lineas if l.confianza < 0.85)
    d.update({"n_dudosas": n_dudosas, "prop_conf_baja": bajas / n if n else 0.0,
              "confianza_calibrada_media": 0.72 if n and not bajas else 0.5, **diag_extra})
    t = Transformacion(rotacion=rotacion, deskew_grados=deskew, escala=escala)
    return calidad.evaluar(img, d, lineas, t, img.shape[1], img.shape[0], original=img)


def test_pagina_limpia_no_dispara_avisos():
    img, _ = S.pagina(1)
    c = _evaluar(img, _lineas())
    assert c["puntaje"] == 1.0 and c["causas"] == [] and c["recomendacion"] == "ok"
    assert c["en_blanco"] is False and len(c["huella"]) == 64


@pytest.mark.parametrize("variante", ["limpia", "ruido", "sombra", "perforaciones"])
def test_hoja_en_blanco_se_omite(variante):
    c = _evaluar(S.en_blanco(3, variante=variante), [])
    assert c["en_blanco"] is True and c["recomendacion"] == "omitir" and c["puntaje"] == 0.0
    assert c["causa_principal"] == "en_blanco"


def test_reverso_con_transparencia_es_blanca_aunque_el_ocr_lea_fantasmas():
    fantasmas = _lineas(conf=0.6)
    c = _evaluar(S.en_blanco(3, variante="reverso"), fantasmas)
    assert c["en_blanco"] is True and c["subtipo_blanco"] == "reverso_translucido"


def test_firma_y_sello_tenue_no_son_hoja_blanca():
    img = S.con_sello_y_firma(1)
    c = _evaluar(img, _lineas(1, conf=0.4), n_dudosas=1)
    assert c["en_blanco"] is False and c["causas"] == [] and c["recomendacion"] == "ok"


def test_desenfoque_ilegible_pide_reescanear():
    img = S.borrosa(S.pagina(2)[0], 5.0)
    c = _evaluar(img, _lineas(1))
    assert c["causa_principal"] == "borrosa" and c["recomendacion"] == "re-escanear" and c["puntaje"] < 0.5


def test_desenfoque_que_el_ocr_compenso_se_informa_sin_alarma():
    img = S.borrosa(S.pagina(2)[0], 3.0)
    c = _evaluar(img, _lineas())
    assert "borrosa" in c["causas"] and c["recomendacion"] == "ok" and c["puntaje"] >= 0.75


def test_poca_resolucion_por_alto_de_linea_original():
    img = S.baja_resolucion(S.pagina(2)[0], 0.25)
    c = _evaluar(img, _lineas(alto=30), escala=4.0)          # 30 px / 4 = 7.5 px originales
    assert "poca_resolucion" in c["causas"] and c["recomendacion"] in ("revisar", "re-escanear")


def test_ruido_y_poco_contraste_se_atribuyen_a_su_causa():
    base = S.pagina(2)[0]
    assert "ruidosa" in _evaluar(S.ruidosa(base, 24), _lineas())["causas"]
    assert "poco_contraste" in _evaluar(S.poco_contraste(base, 40), _lineas())["causas"]


def test_texto_cortado_por_el_borde():
    img = S.pagina(2)[0]
    c = _evaluar(img, _lineas(x0=1, ancho=900))
    assert c["causas"] == ["cortada"] or "cortada" in c["causas"]


def test_giro_y_torcido_corregidos_informan_pero_no_alarman():
    img = S.pagina(2)[0]
    g = _evaluar(img, _lineas(), rotacion=180)
    t = _evaluar(img, _lineas(), deskew=3.0)
    assert g["causas"] == ["girada"] and t["causas"] == ["torcida"]
    assert g["recomendacion"] == "ok" and t["recomendacion"] == "ok"


def test_baja_confianza_del_ocr_pide_revision():
    img = S.pagina(2)[0]
    c = _evaluar(img, _lineas(conf=0.6))
    assert c["causa_principal"] == "baja_confianza_ocr" and c["recomendacion"] in ("revisar", "re-escanear")


def test_evaluar_nativa_y_pagina_ilegible():
    assert calidad.evaluar_nativa(_lineas())["puntaje"] == 1.0
    assert calidad.PAGINA_ILEGIBLE["recomendacion"] == "re-escanear"


# ---------------------------------------------------------------- duplicadas

def _pag(indice, img, textos):
    lineas = _lineas(len(textos), textos=textos)
    p = Pagina(indice=indice, ancho=img.shape[1], alto=img.shape[0], lineas=lineas,
               transformacion=Transformacion(), diagnostico={"n_dudosas": 0})
    p.calidad = _evaluar(img, lineas)
    return p


def test_huella_identica_rescaneo_y_distinta():
    a = S.pagina(5)[0]
    assert calidad.distancia_huellas(calidad.huella(a), calidad.huella(a.copy())) == 0
    d = calidad.distancia_huellas(calidad.huella(a), calidad.huella(S.reescaneo(a, 1)))
    assert 0 < d <= 40
    assert calidad.distancia_huellas(calidad.huella(a), calidad.huella(S.pagina(6)[0])) > 60
    assert calidad.distancia_huellas(None, "ab") is None


def test_duplicadas_identica_rescaneo_y_falsos_candidatos():
    base = S.texto_de_relleno(9, 30)
    cifras = [f"{l} {1000 + 7 * i}" for i, l in enumerate(base)]
    imgs = [S.pagina(0, lineas=base)[0], S.pagina(1)[0]]
    pags = [_pag(0, imgs[0], base), _pag(1, imgs[1], S.texto_de_relleno(1, 30))]
    pags.append(_pag(2, imgs[0].copy(), base))                      # idéntica a 0
    pags.append(_pag(3, S.reescaneo(imgs[0], 2), base))              # re-escaneo de 0
    pags.append(_pag(4, S.pagina(0, lineas=cifras)[0], cifras))      # mismas frases, otras cifras
    pags.append(_pag(5, S.en_blanco(1), []))
    pags.append(_pag(6, S.en_blanco(2), []))                         # blancas: no son duplicadas
    encontrados = {d["pagina"]: (d["duplicada_de"], d["tipo"]) for d in calidad.marcar_duplicadas(pags)}
    assert encontrados == {2: (0, "identica"), 3: (0, "mismo_contenido")}
    assert pags[2].calidad["duplicada_de"] == 0 and "duplicada_de" not in pags[4].calidad


def test_resumen_de_documento_y_json():
    base = S.texto_de_relleno(9, 30)
    img = S.pagina(0, lineas=base)[0]
    pags = [_pag(0, img, base), _pag(1, img.copy(), base), _pag(2, S.en_blanco(1), [])]
    from legereocr.tipos import Documento
    doc = Documento(paginas=pags, ruta="x", version_pipeline="t")
    calidad.anotar_documento(doc)
    r = doc.diagnostico["calidad"]
    assert r["en_blanco"] == [2] and r["duplicadas"][0]["pagina"] == 1 and r["paginas_evaluadas"] == 3
    assert json.loads(json.dumps(asdict(doc)))["paginas"][1]["calidad"]["duplicada_de"] == 0


def test_pagina_sin_calidad_conserva_el_contrato():
    p = Pagina(indice=0, ancho=1, alto=1, lineas=[], transformacion=Transformacion())
    assert p.calidad == {}

"""Comparación de versiones (legereocr.comparar): documentos sintéticos armados a mano, sin modelos."""
import json
import time
from dataclasses import asdict

import pytest

from legereocr import comparar
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion


def _pagina(indice, renglones, conf=1.0, bajas=None, nativo=False):
    """renglones: lista de strings. bajas: {palabra: confianza} para simular lecturas dudosas."""
    bajas = bajas or {}
    lineas = []
    y = 100.0
    for k, texto in enumerate(renglones):
        x = 100.0
        palabras = []
        for w in texto.split():
            palabras.append(Palabra(w, (x, y, x + 12.0 * len(w), y + 20), bajas.get(w, conf)))
            x += 12.0 * len(w) + 10
        lineas.append(Linea(texto, (100.0, y, max(x, 101.0), y + 20), conf, palabras, orden=k))
        y += 30
    return Pagina(indice, 1240, 1754, lineas, Transformacion(), origen_texto="nativo" if nativo else "ocr")


def _doc(paginas, **kw):
    return Documento([_pagina(i, r, **kw) for i, r in enumerate(paginas)], "x", "t")


def _doc_bajas(paginas, bajas):
    return Documento([_pagina(i, r, bajas=bajas) for i, r in enumerate(paginas)], "x", "t")


BASE = [[
    "CLAUSULA PRIMERA objeto del acuerdo entre las partes firmantes",
    "El valor total asciende a 15.000.000 pesos pagaderos en cuotas",
    "mensuales iguales durante la vigencia del presente documento",
    "CLAUSULA SEGUNDA el plazo de ejecucion sera de seis meses contados",
    "desde la firma del acta de inicio por parte del supervisor",
]]


def _cambios(c):
    return [d for d in c.diferencias if d.estado == "cambio"]


def test_documentos_iguales_no_tienen_diferencias():
    c = comparar.comparar_documentos(_doc(BASE), _doc(BASE))
    assert c.diferencias == [] and c.iguales


def test_cifra_cambiada_con_ubicacion_en_ambos_lados():
    b = [[ln.replace("15.000.000", "18.500.000") for ln in BASE[0]]]
    c = comparar.comparar_documentos(_doc(BASE), _doc(b))
    (d,) = _cambios(c)
    assert d.tipo == "cifra" and d.detalle["antes"] == "15.000.000" and d.detalle["despues"] == "18.500.000"
    assert d.a.ubicaciones[0]["pagina"] == 0 and d.b.ubicaciones[0]["caja"][1] == pytest.approx(130.0)


def test_formato_numerico_distinto_no_es_cambio():
    b = [[ln.replace("15.000.000", "15,000,000") for ln in BASE[0]]]
    assert comparar.comparar_documentos(_doc(BASE), _doc(b)).diferencias == []


def test_decimal_cambiado_si_es_cambio():
    a = [["la tasa es de 3,5 por ciento anual"]]
    b = [["la tasa es de 35 por ciento anual"]]
    assert [d.tipo for d in _cambios(comparar.comparar_documentos(_doc(a), _doc(b)))] == ["cifra"]


def test_clausula_agregada_y_quitada():
    nueva = "CLAUSULA TERCERA el contratista respondera por los perjuicios causados a terceros"
    b = [BASE[0][:3] + [nueva] + BASE[0][3:]]
    (d,) = _cambios(comparar.comparar_documentos(_doc(BASE), _doc(b)))
    assert d.tipo == "agregado" and d.a.aproximada and d.b.texto.startswith("CLAUSULA TERCERA")
    (q,) = _cambios(comparar.comparar_documentos(_doc(b), _doc(BASE)))
    assert q.tipo == "quitado" and q.a.texto.startswith("CLAUSULA TERCERA")


def test_palabra_modificada():
    b = [[ln.replace("seis meses", "ocho meses") for ln in BASE[0]]]
    (d,) = _cambios(comparar.comparar_documentos(_doc(BASE), _doc(b)))
    assert d.tipo == "modificado" and "seis" in d.a.texto and "ocho" in d.b.texto


def test_reflujo_no_es_cambio():
    palabras = " ".join(BASE[0]).split()
    una = [[" ".join(palabras[i:i + 7]) for i in range(0, len(palabras), 7)]]
    otra = [[" ".join(palabras[i:i + 5]) for i in range(0, 20, 5)], [" ".join(palabras[i:i + 9]) for i in range(20, len(palabras), 9)]]
    assert comparar.comparar_documentos(_doc(una), _doc(otra)).diferencias == []


def test_guion_de_corte_de_renglon_se_junta():
    a = [["el contratista cumplira las obliga-", "ciones pactadas en el presente documento"]]
    b = [["el contratista cumplira las obligaciones pactadas en el presente documento"]]
    assert comparar.comparar_documentos(_doc(a), _doc(b)).diferencias == []


def test_ruido_de_lectura_con_baja_confianza_se_descarta():
    b = [[ln.replace("durante", "durente").replace("supervisor", "supervlsor") for ln in BASE[0]]]
    c = comparar.comparar_documentos(_doc(BASE), _doc_bajas(b, {"durente": 0.6, "supervlsor": 0.7}))
    assert c.diferencias == [] and c.ruido_descartado == 2


def test_misma_diferencia_entre_capas_nativas_es_cambio_real():
    a = Documento([_pagina(0, BASE[0], nativo=True)], "x", "t")
    b = Documento([_pagina(0, [ln.replace("durante", "durente") for ln in BASE[0]], nativo=True)], "x", "t")
    assert [d.tipo for d in _cambios(comparar.comparar_documentos(a, b))] == ["modificado"]


def test_lectura_parecida_con_alta_confianza_en_escaneo_es_incierta():
    b = [[ln.replace("durante", "durente") for ln in BASE[0]]]
    c = comparar.comparar_documentos(_doc(BASE), _doc(b))
    assert [(d.tipo, d.estado) for d in c.diferencias] == [("modificado", "incierto")] and c.iguales


def test_palabra_mal_leida_que_existe_bien_escrita_en_otra_parte_es_ruido():
    a = [["el supervisor firma", "el supervisor revisa el acta del supervisor"]]
    b = [["el supervlsor firma", "el supervisor revisa el acta del supervisor"]]
    assert comparar.comparar_documentos(_doc(a), _doc(b)).diferencias == []


def test_confusion_ocr_en_cifra_es_ruido():
    b = [[ln.replace("15.000.000", "15.OOO.OOO") for ln in BASE[0]]]
    assert comparar.comparar_documentos(_doc(BASE), _doc_bajas(b, {"15.OOO.OOO": 0.7})).diferencias == []


def test_cifra_leida_mal_de_un_digito_con_baja_confianza_es_incierta():
    b = [[ln.replace("15.000.000", "15.000.800") for ln in BASE[0]]]
    c = comparar.comparar_documentos(_doc(BASE), _doc_bajas(b, {"15.000.800": 0.7}))
    (d,) = c.diferencias
    assert d.tipo == "cifra" and d.estado == "incierto" and c.iguales


def test_palabra_partida_por_el_ocr_es_ruido():
    b = [[ln.replace("documento", "docu mento") for ln in BASE[0]]]
    assert comparar.comparar_documentos(_doc(BASE), _doc(b)).diferencias == []


def test_parrafo_movido():
    a = [["uno dos tres cuatro cinco seis siete ocho",
          "PARRAFO MOVIDO con varias palabras distintas entre si de verdad",
          "nueve diez once doce trece catorce quince dieciseis diecisiete"]]
    b = [["uno dos tres cuatro cinco seis siete ocho",
          "nueve diez once doce trece catorce quince dieciseis diecisiete",
          "PARRAFO MOVIDO con varias palabras distintas entre si de verdad"]]
    d = _cambios(comparar.comparar_documentos(_doc(a), _doc(b)))
    assert [x.tipo for x in d] == ["movido"] and d[0].detalle["similitud"] == 1.0


def test_pagina_agregada_y_quitada():
    extra = ["ANEXO TECNICO especificaciones del equipo entregado", "lista de componentes y garantias ofrecidas"]
    a = _doc([BASE[0], extra])
    b = _doc([BASE[0]])
    (q,) = comparar.comparar_documentos(a, b).diferencias
    assert q.tipo == "pagina_quitada" and q.detalle["pagina"] == 1
    (g,) = comparar.comparar_documentos(b, a).diferencias
    assert g.tipo == "pagina_agregada" and g.b.ubicaciones[0]["pagina"] == 1


def test_el_folio_que_cambia_no_es_diferencia():
    a = _doc([BASE[0] + ["Página 1 de 2"], ["texto de la segunda hoja del acuerdo", "Página 2 de 2"]])
    b = _doc([BASE[0] + ["Página 1 de 3"], ["texto de la segunda hoja del acuerdo", "Página 2 de 3"]])
    for doc in (a, b):
        for p in doc.paginas:
            ult = p.lineas[-1]
            ult.caja = (500.0, 1650.0, 740.0, 1680.0)
            for w in ult.palabras:
                w.caja = (500.0, 1650.0, 740.0, 1680.0)
    assert comparar.comparar_documentos(a, b).diferencias == []


def test_nativo_contra_escaneo_con_ruido():
    a = Documento([_pagina(0, BASE[0], nativo=True)], "x", "t")
    b = [[ln.replace("acuerdo", "acuerd0").replace("pesos", "pesos,") for ln in BASE[0]]]
    c = comparar.comparar_documentos(a, _doc_bajas(b, {"acuerd0": 0.8}))
    assert c.diferencias == []


def test_documentos_vacios_y_asimetricos():
    vacio = Documento([], "x", "t")
    assert comparar.comparar_documentos(vacio, vacio).diferencias == []
    c = comparar.comparar_documentos(vacio, _doc(BASE))
    assert [d.tipo for d in c.diferencias] == ["pagina_agregada"]


def test_texto_degenerado_termina_rapido():
    a = _doc([["a " * 3000]])
    b = _doc([["a " * 2990 + "b " * 20]])
    t0 = time.perf_counter()
    comparar.comparar_documentos(a, b)
    assert time.perf_counter() - t0 < 20


def test_tope_de_palabras(monkeypatch):
    monkeypatch.setenv("LEGERE_COMPARAR_MAX_TOKENS", "10")
    with pytest.raises(ValueError, match="LEGERE_COMPARAR_MAX_TOKENS"):
        comparar.comparar_documentos(_doc(BASE), _doc(BASE))


def test_variables_invalidas_se_ignoran(monkeypatch):
    monkeypatch.setenv("LEGERE_COMPARAR_CONF", "abc")
    monkeypatch.setenv("LEGERE_COMPARAR_RATIO", "7")
    monkeypatch.setenv("LEGERE_COMPARAR_MAX_TOKENS", "-3")
    assert comparar.comparar_documentos(_doc(BASE), _doc(BASE)).diferencias == []


def test_html_escapa_entrada_hostil():
    malo = "<script>alert(1)</script> &quot; \"><img src=x onerror=alert(2)>"
    b = [BASE[0] + [malo]]
    c = comparar.comparar_documentos(_doc(BASE), _doc(b))
    html = c.html()
    assert "<script" not in html and "<img" not in html
    assert "&lt;script&gt;" in html and "Content-Security-Policy" in html
    assert json.loads(json.dumps(c.a_dict()))["resumen"]["cambios"] == 1


def test_html_sin_diferencias():
    assert "<tbody></tbody>" in comparar.comparar_documentos(_doc(BASE), _doc(BASE)).html()


def test_cli_con_json_canonico(tmp_path, capsys):
    from legereocr import cli
    ra, rb = tmp_path / "a.json", tmp_path / "b.json"
    ra.write_text(json.dumps(asdict(_doc(BASE))), encoding="utf-8")
    rb.write_text(json.dumps(asdict(_doc([[ln.replace("seis", "ocho") for ln in BASE[0]]]))), encoding="utf-8")
    sal, htm = tmp_path / "s.json", tmp_path / "s.html"
    assert cli.main(["comparar", str(ra), str(rb), "--json", str(sal), "--html", str(htm)]) == 0
    datos = json.loads(sal.read_text(encoding="utf-8"))
    assert datos["resumen"]["cambios"] == 1 and datos["diferencias"][0]["tipo"] == "modificado"
    assert htm.read_text(encoding="utf-8").startswith("<!doctype html>")
    assert "1 cambios" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ tablas y alineación


def _con_tabla(filas, y0=600.0):
    from legereocr.tablas import Celda, Tabla
    doc = _doc([["texto previo a la tabla de valores del acuerdo"]])
    celdas = []
    for r, fila in enumerate(filas):
        for c, txt in enumerate(fila):
            caja = (100.0 + 200 * c, y0 + 40 * r, 300.0 + 200 * c, y0 + 40 * (r + 1))
            celdas.append(Celda(r, c, 1, 1, caja, txt, 1.0, 1.0, 1.0, r == 0))
            doc.paginas[0].lineas.append(Linea(txt, caja, 1.0, [Palabra(w, caja, 1.0) for w in txt.split()],
                                               orden=len(doc.paginas[0].lineas)))
    doc.paginas[0].tablas = [Tabla((100.0, y0, 100.0 + 200 * len(filas[0]), y0 + 40 * len(filas)), 1.0, len(filas),
                                   len(filas[0]), celdas, [], [])]
    return doc


TABLA = [["Concepto", "Cantidad", "Valor"], ["cemento gris", "40", "1.200.000"], ["arena fina", "15", "300.000"],
         ["grava mixta", "22", "450.000"]]


def test_tabla_celda_fila_agregada_y_quitada():
    a = _con_tabla(TABLA)
    cel = [list(f) for f in TABLA]
    cel[2][2] = "310.000"
    (d,) = _cambios(comparar.comparar_documentos(a, _con_tabla(cel)))
    assert d.tipo == "celda" and d.detalle["fila"] == 2 and d.detalle["columna"] == 2
    assert d.a.texto == "300.000" and d.b.texto == "310.000" and d.b.ubicaciones[0]["pagina"] == 0
    mas = TABLA + [["ladrillo comun", "900", "2.700.000"]]
    (g,) = _cambios(comparar.comparar_documentos(a, _con_tabla(mas)))
    assert g.tipo == "fila_agregada" and "ladrillo" in g.b.texto
    (q,) = _cambios(comparar.comparar_documentos(_con_tabla(mas), a))
    assert q.tipo == "fila_quitada"


def test_tabla_sin_cambios_y_ruido_de_celda():
    a = _con_tabla(TABLA)
    assert comparar.comparar_documentos(a, _con_tabla(TABLA)).diferencias == []
    ruidosa = [list(f) for f in TABLA]
    ruidosa[1][0] = "cernento gris"
    b = _con_tabla(ruidosa)
    for c in b.paginas[0].tablas[0].celdas:
        if c.texto == "cernento gris":
            c.conf_ocr = 0.6
    assert comparar.comparar_documentos(a, b).diferencias == []


def test_tabla_solo_en_una_version_queda_en_el_flujo_de_texto():
    a = _doc([["texto previo a la tabla de valores del acuerdo"]])
    c = comparar.comparar_documentos(a, _con_tabla(TABLA))
    assert {d.tipo for d in c.diferencias} == {"agregado"}


def test_palabra_comun_repetida_no_ancla_parrafos_distintos():
    a = [["alfa beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma",
          "texto final identico que cierra la seccion del documento completo"]]
    b = [["uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciseis diecisiete",
          "texto final identico que cierra la seccion del documento completo"]]
    d = _cambios(comparar.comparar_documentos(_doc(a), _doc(b)))
    assert sorted(x.tipo for x in d) == ["agregado", "quitado"]


def test_parrafo_movido_pegado_a_otro_quitado():
    a = [["uno dos tres cuatro cinco seis siete ocho",
          "PARRAFO MOVIDO con varias palabras distintas entre si de verdad",
          "clausula eliminada por completo del anexo segundo vigente hoy",
          "nueve diez once doce trece catorce quince dieciseis diecisiete"]]
    b = [["uno dos tres cuatro cinco seis siete ocho",
          "nueve diez once doce trece catorce quince dieciseis diecisiete",
          "PARRAFO MOVIDO con varias palabras distintas entre si de verdad"]]
    tipos = sorted(x.tipo for x in _cambios(comparar.comparar_documentos(_doc(a), _doc(b))))
    assert "movido" in tipos and "quitado" in tipos and "agregado" not in tipos


def test_celda_con_cifra_distinta_no_se_toma_por_lectura_en_otro_orden():
    a = _con_tabla(TABLA)
    cel = [list(f) for f in TABLA]
    cel[1][1] = "41"
    (d,) = _cambios(comparar.comparar_documentos(a, _con_tabla(cel)))
    assert d.tipo == "celda"


def test_palabra_suelta_con_ocr_es_incierta_y_con_texto_nativo_es_cambio():
    a = [BASE[0][:2] + ["mensuales iguales durante la vigencia del presente documento"] + BASE[0][3:]]
    b = [BASE[0][:2] + ["mensuales iguales durante la vigencia del documento"] + BASE[0][3:]]
    ocr = comparar.comparar_documentos(_doc(a), _doc(b)).diferencias
    assert [(d.tipo, d.estado) for d in ocr] == [("quitado", "incierto")]
    nat = comparar.comparar_documentos(_doc(a, nativo=True), _doc(b, nativo=True)).diferencias
    assert [(d.tipo, d.estado) for d in nat] == [("quitado", "cambio")]


def test_texto_corrido_de_sitio_no_es_cambio():
    a = [BASE[0] + ["www.ejemplo.test"]]
    b = [["www.ejemplo.test"] + BASE[0]]
    assert _cambios(comparar.comparar_documentos(_doc(a), _doc(b))) == []


def test_palabra_distinta_leida_con_poca_confianza_es_incierta():
    a = [BASE[0]]
    b = [[ln.replace("seis", "tres") for ln in BASE[0]]]
    bajas = {"tres": 0.80}
    (d,) = comparar.comparar_documentos(_doc(a), _doc_bajas(b, bajas)).diferencias
    assert d.estado == "incierto"
    (d,) = comparar.comparar_documentos(_doc(a), _doc(b)).diferencias
    assert d.tipo == "modificado" and d.estado == "cambio"


def _toks(texto, nat=False, pag=0):
    return [comparar._Tok(w, *comparar._canonica(w), pag, (0, 0, 10, 10), 1.0, nat=nat) for w in texto.split()]


def _pend_agregado(toks):
    return [{"tipo": "agregado", "estado": "cambio", "conf": 1.0, "ta": [], "tb": toks, "pa": 0, "pb": 0}]


def test_agregado_ya_presente_en_el_otro_lado_es_incierto():
    """El OCR leyó en otro sitio un renglón que la capa nativa ya tiene: no es contenido nuevo."""
    a = _toks("uno dos tres cuatro cinco seis siete ocho nueve diez", nat=True)
    b = _toks("diez nueve ocho") + _toks("cuatro cinco seis siete ocho")
    pend = _pend_agregado(b[3:])
    sal = comparar._leidos_en_otro_sitio(pend, a, b)
    assert sal[0]["estado"] == "incierto"


def test_agregado_con_texto_nuevo_sigue_siendo_cambio():
    a = _toks("uno dos tres cuatro cinco seis", nat=True)
    b = a + _toks("nota adicional incorporada tras la revision")
    sal = comparar._leidos_en_otro_sitio(_pend_agregado(b[6:]), a, b)
    assert sal[0]["estado"] == "cambio"


def test_frase_repetida_una_vez_mas_sigue_siendo_cambio():
    a = _toks("uno dos tres cuatro cinco seis", nat=True)
    b = a + _toks("uno dos tres cuatro cinco seis")
    sal = comparar._leidos_en_otro_sitio(_pend_agregado(b[6:]), a, b)
    assert sal[0]["estado"] == "cambio"


def _toks_y(texto, y, pag=0):
    return [comparar._Tok(w, comparar._canonica(w)[0], pag, (0, y, 10, y + 10), 1.0, comparar._canonica(w)[1]) for w in texto.split()]


def test_cabecera_larga_es_incierta_solo_con_la_opcion(monkeypatch):
    """Una dirección de logo de más de 8 palabras en lo alto de la página: cambio por defecto, incierta con la opción."""
    toks = _toks_y("Calle 10 numero 20 30 Ejemplo Colombia correo info telefono 601 5550101", 100)
    altos = {0: 1000.0}
    monkeypatch.delenv("LEGERE_COMPARAR_CABECERA", raising=False)
    assert comparar._suelto_sin_respaldo(toks, altos) is False
    monkeypatch.setenv("LEGERE_COMPARAR_CABECERA", "0.15")
    assert comparar._suelto_sin_respaldo(toks, altos) is True
    assert comparar._suelto_sin_respaldo(_toks_y("Calle 10 numero 20 30 Ejemplo Colombia correo info telefono 601 5550101", 600), altos) is False


# ---- texto de imágenes del PDF nativo (ítem 14)

_DIRECCION = "Carrera 45 numero 12 oficina 301 Bogota sede principal"


def _nativo_con_imagen(caja=(0.05, 0.38, 0.60, 0.50)):
    pg = _pagina(0, BASE[0], nativo=True)
    if caja:
        pg.diagnostico["cajas_imagen"] = [list(caja)]
    return Documento([pg], "x", "t")


def _escaneo_con_renglon(extra, y=700.0):
    pg = _pagina(0, BASE[0])
    palabras, x = [], 100.0
    for w in extra.split():
        palabras.append(Palabra(w, (x, y, x + 12.0 * len(w), y + 20), 1.0))
        x += 12.0 * len(w) + 10
    pg.lineas.append(Linea(extra, (100.0, y, x, y + 20), 1.0, palabras, orden=len(pg.lineas)))
    return Documento([pg], "x", "t")


def test_texto_leido_dentro_de_una_imagen_del_nativo_es_incierto():
    c = comparar.comparar_documentos(_nativo_con_imagen(), _escaneo_con_renglon(_DIRECCION))
    assert [d.tipo for d in c.diferencias] == ["agregado"]
    assert c.diferencias[0].estado == "incierto"
    assert c.diferencias[0].detalle["motivo"] == "texto_de_imagen"


def test_mismo_texto_fuera_de_la_imagen_sigue_siendo_cambio():
    c = comparar.comparar_documentos(_nativo_con_imagen((0.05, 0.80, 0.60, 0.90)), _escaneo_con_renglon(_DIRECCION))
    assert [d.estado for d in c.diferencias] == ["cambio"]


def test_sin_cajas_de_imagen_no_cambia_nada():
    c = comparar.comparar_documentos(_nativo_con_imagen(None), _escaneo_con_renglon(_DIRECCION))
    assert [d.estado for d in c.diferencias] == ["cambio"]


def test_imagenes_se_apaga_con_la_variable(monkeypatch):
    monkeypatch.setenv("LEGERE_COMPARAR_IMAGENES", "0")
    c = comparar.comparar_documentos(_nativo_con_imagen(), _escaneo_con_renglon(_DIRECCION))
    assert [d.estado for d in c.diferencias] == ["cambio"]


def test_un_pasaje_largo_dentro_de_la_imagen_sigue_siendo_adicion():
    largo = " ".join(["clausula adicional sobre garantias y obligaciones del contratista"] * 3)
    c = comparar.comparar_documentos(_nativo_con_imagen(), _escaneo_con_renglon(largo))
    assert [d.estado for d in c.diferencias] == ["cambio"]


def test_donde_la_capa_nativa_tiene_texto_el_cambio_sigue_siendo_cambio():
    nat = _nativo_con_imagen((0.0, 0.0, 1.0, 1.0))
    b = [[ln.replace("15.000.000", "16.000.000") for ln in BASE[0]]]
    c = comparar.comparar_documentos(nat, _doc(b))
    assert [(d.tipo, d.estado) for d in c.diferencias] == [("cifra", "cambio")]


def test_escaneo_contra_escaneo_ignora_las_cajas():
    a = _nativo_con_imagen()
    a.paginas[0].origen_texto = "ocr"
    c = comparar.comparar_documentos(a, _escaneo_con_renglon(_DIRECCION))
    assert [d.estado for d in c.diferencias] == ["cambio"]


# ---- tinta del escaneo donde la capa nativa tiene texto que el OCR no leyó (ítem 14)

def _escaneo_sin_renglon(quitar):
    return Documento([_pagina(0, [ln for ln in BASE[0] if quitar not in ln])], "x", "t")


def test_texto_nativo_que_el_escaneo_no_leyo_pero_tiene_tinta_es_incierto():
    a = Documento([_pagina(0, BASE[0], nativo=True)], "x", "t")
    llamadas = []

    def tinta(lado, pagina, caja):
        llamadas.append(lado)
        return 0.20

    c = comparar.comparar_documentos(a, _escaneo_sin_renglon("plazo de ejecucion"), tinta=tinta)
    assert [d.tipo for d in c.diferencias] == ["quitado"]
    assert c.diferencias[0].estado == "incierto" and c.diferencias[0].detalle["motivo"] == "tinta_sin_leer"
    assert set(llamadas) == {"a", "b"}


def test_texto_nativo_quitado_de_verdad_con_el_sitio_en_blanco_sigue_siendo_cambio():
    a = Documento([_pagina(0, BASE[0], nativo=True)], "x", "t")
    c = comparar.comparar_documentos(a, _escaneo_sin_renglon("plazo de ejecucion"),
                                     tinta=lambda lado, pagina, caja: 0.20 if lado == "a" else 0.0)
    assert [(d.tipo, d.estado) for d in c.diferencias] == [("quitado", "cambio")]


def test_sin_medidor_de_tinta_o_apagado_no_cambia_nada(monkeypatch):
    a = Documento([_pagina(0, BASE[0], nativo=True)], "x", "t")
    b = _escaneo_sin_renglon("plazo de ejecucion")
    assert [d.estado for d in comparar.comparar_documentos(a, b).diferencias] == ["cambio"]
    monkeypatch.setenv("LEGERE_COMPARAR_TINTA", "0")
    assert [d.estado for d in comparar.comparar_documentos(a, b, tinta=lambda *x: 0.2).diferencias] == ["cambio"]


def test_un_fallo_al_medir_la_tinta_no_corta_la_comparacion():
    a = Documento([_pagina(0, BASE[0], nativo=True)], "x", "t")

    def tinta(lado, pagina, caja):
        raise RuntimeError("render roto")

    c = comparar.comparar_documentos(a, _escaneo_sin_renglon("plazo de ejecucion"), tinta=tinta)
    assert [d.estado for d in c.diferencias] == ["cambio"]


def test_tinta_archivos_mide_texto_contra_pagina_en_blanco(tmp_path):
    from tests.test_cajas_imagen_nativa import _pdf_con_imagen
    import pikepdf
    con_texto = _pdf_con_imagen(tmp_path / "t.pdf", (72, 400, 200, 100))
    with pikepdf.new() as pdf:
        pdf.add_blank_page(page_size=(612, 792))
        pdf.save(tmp_path / "v.pdf")
    t = comparar.TintaArchivos(con_texto, tmp_path / "v.pdf")
    caja_texto = (0.1, 1 - 712 / 792, 0.95, 1 - 696 / 792)
    assert t("a", 0, caja_texto) > 0.02
    assert t("b", 0, caja_texto) == 0.0


def test_cifra_distinta_sobre_texto_nativo_dentro_de_una_imagen_sigue_siendo_cambio():
    """Verificación independiente (21-oct): una cifra cambiada donde la capa nativa SÍ tiene la cifra vieja no la explica
    una imagen (fondo, banner), aunque el escaneo desplazado deje la caja del OCR fuera de la guarda del texto nativo."""
    renglon = ["Total 15.000.000 pesos colombianos en cuotas iguales"]
    pn = _pagina(0, renglon, nativo=True)
    pn.diagnostico["cajas_imagen"] = [[0.0, 0.04, 1.0, 0.20]]
    pe = _pagina(0, ["Total 16.000.000 pesos colombianos en cuotas iguales"])
    for ln in pe.lineas:                                    # el escaneo cae 600 px a la derecha de la capa nativa
        ln.caja = (ln.caja[0] + 600, ln.caja[1], ln.caja[2] + 600, ln.caja[3])
        for p in ln.palabras:
            p.caja = (p.caja[0] + 600, p.caja[1], p.caja[2] + 600, p.caja[3])
    c = comparar.comparar_documentos(Documento([pn], "x", "t"), Documento([pe], "x", "t"))
    assert [(d.tipo, d.estado) for d in c.diferencias] == [("cifra", "cambio")]


# ---- registro del escaneo antes de medir la tinta (21-oct)

def _pagina_de_renglones(seed=7, alto=1188, ancho=918):
    import numpy as np
    rng = np.random.default_rng(seed)
    img = np.full((alto, ancho), 255, np.uint8)
    for y in range(90, alto - 90, 21):
        x = 80
        while x < ancho - 120:
            w = int(rng.integers(20, 90))
            img[y:y + 9, x:x + w] = 20
            x += w + int(rng.integers(8, 16))
    return img


def _desalinear(img, grados=1.5, dx=9, dy=-8, escala=0.98):
    import cv2
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), grados, escala)
    m[:, 2] += (dx, dy)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)


def test_registrar_lleva_el_escaneo_corrido_al_marco_de_la_capa_nativa():
    import numpy as np
    nat = _pagina_de_renglones()
    esc = _desalinear(nat)
    reg = comparar._registrar(nat, esc)
    antes = np.abs(nat.astype(int) - esc).mean()
    despues = np.abs(nat.astype(int) - reg).mean()
    assert despues < 0.35 * antes


def test_registrar_deja_igual_una_pagina_en_blanco_o_una_afin_absurda():
    import numpy as np
    nat = _pagina_de_renglones()
    blanco = np.full_like(nat, 255)
    assert comparar._registrar(nat, blanco) is blanco
    assert comparar._registrar(blanco, nat) is nat


def _tinta_con_gris(nat, esc):
    t = comparar.TintaArchivos("a.pdf", "b.pdf")
    t._cache[("a", 0)] = nat
    t._cache[("b", 0)] = esc
    return t


def test_tinta_del_escaneo_corrido_se_mide_en_la_caja_registrada():
    """Un renglón quitado de verdad sigue en blanco en su caja aunque el escaneo esté corrido."""
    nat = _pagina_de_renglones()
    esc = nat.copy()
    esc[300:309, 70:900] = 255                                  # el renglón se quitó de verdad en el escaneo
    t = _tinta_con_gris(nat, _desalinear(esc))
    t.fijar_nativo("a")
    caja = (80 / 918, 300 / 1188, 400 / 918, 309 / 1188)
    assert t("b", 0, caja) / t("a", 0, caja) < 0.30


def test_tinta_del_escaneo_corrido_sigue_viendo_el_texto_que_el_ocr_no_leyo():
    nat = _pagina_de_renglones()
    t = _tinta_con_gris(nat, _desalinear(nat))
    t.fijar_nativo("a")
    caja = (80 / 918, 300 / 1188, 400 / 918, 309 / 1188)
    assert t("b", 0, caja) / t("a", 0, caja) >= 0.60
    sin = _tinta_con_gris(nat, _desalinear(nat))                # sin fijar el nativo no hay registro
    assert sin("b", 0, caja) / sin("a", 0, caja) < t("b", 0, caja) / t("a", 0, caja)


def test_tinta_con_la_capa_nativa_en_b_registra_el_lado_a():
    nat = _pagina_de_renglones()
    esc = nat.copy()
    esc[300:309, 70:900] = 255
    t = _tinta_con_gris(_desalinear(esc), nat)                  # a = escaneo, b = nativo
    t.fijar_nativo("b")
    caja = (80 / 918, 300 / 1188, 400 / 918, 309 / 1188)
    assert t("a", 0, caja) / t("b", 0, caja) < 0.30


def test_registro_no_aclara_el_trazo_fino_de_un_escaneo_de_otra_resolucion():
    """Trazo de 1 px gris (letra fina) en un escaneo a 1.85x y corrido: con remuestreo bilineal o reduciendo el escaneo
    a la resolución nativa el trazo se mezcla con el blanco y la palabra presente parecía quitada (``verif-tintareg``)."""
    import cv2
    import numpy as np
    nat = np.full((1188, 918), 255, np.uint8)
    for y in range(90, 1100, 21):
        for x in range(80, 840, 4):
            nat[y:y + 9, x] = 90
    esc = cv2.resize(nat, None, fx=1.85, fy=1.85, interpolation=cv2.INTER_NEAREST)
    esc = np.roll(esc, (-15, 17), axis=(0, 1))
    esc[-15:, :] = 255
    esc[:, :17] = 255
    t = _tinta_con_gris(nat, esc)
    t.fijar_nativo("a")
    caja = (80 / 918, 300 / 1188, 400 / 918, 309 / 1188)
    assert t("b", 0, caja) / t("a", 0, caja) >= 0.60


def test_voladita_ordinal_o_grado_no_es_cambio():
    # «N.º» y «N.°» son el mismo signo en el papel: el OCR los alterna y a veces junta o separa la palabra siguiente
    a = _doc([["FACTURA DE VENTA N.ºFE-0926 del contrato vigente entre las partes", "a 45º de inclinación"]])
    b = _doc([["FACTURA DE VENTA N.° FE-0926 del contrato vigente entre las partes", "a 45° de inclinación"]])
    assert _cambios(comparar.comparar_documentos(a, b)) == []
    c = _doc([["FACTURA DE VENTA N.° FE-0927 del contrato vigente entre las partes", "a 45° de inclinación"]])
    assert len(_cambios(comparar.comparar_documentos(a, c))) == 1        # el código sí cambió

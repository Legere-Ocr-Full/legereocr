"""Anclaje de valores (``legereocr.anclaje``): variantes de formato, errores de OCR, cajas y entrada hostil (sin modelos)."""

import json
from dataclasses import asdict

import pytest

from legereocr import anclaje
from legereocr.anclaje import ubicar, ubicar_lote
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion


def _doc(textos, conf=0.99, dudosas=0, **diag):
    lineas = []
    for i, t in enumerate(textos):
        y = 20 + 50 * i
        ancho = 16 * len(t)
        pals, x = [], 100.0
        for w in t.split():
            pals.append(Palabra(w, (x, y, x + 16 * len(w), y + 36), conf))
            x += 16 * (len(w) + 1)
        lineas.append(Linea(t, (100, y, 100 + ancho, y + 36), conf, pals, orden=i))
    d = {"dpi_efectivo": 150, "ancho_pt": 612, "alto_pt": 792, "n_dudosas": dudosas, **diag}
    return Documento([Pagina(0, 1275, 1650, lineas, Transformacion(), diagnostico=d)], "x.pdf", "0")


DOC = _doc([
    "Contrato No. 202600000926 de 2020",
    "Valor total: $1.234.567,89 pesos",
    "Fecha: 05/03/2026 y 5 de marzo de 2026",
    "Referencia AB-1O23 del con-",
    "trato firmado en Bogota",
    "Saldo 1O.OOO y 25 %",
    "Corporacion Andina de Servicios",
])


@pytest.mark.parametrize("valor", ["202600000926", "1234567.89", "1,234,567.89", "$ 1.234.567,89", "1.234.567,89"])
def test_numeros_con_formatos_es_en_son_exactos(valor):
    a = ubicar(DOC, valor)
    assert a.estado == "exacto" and a.tipo == "numero"
    assert a.coincidencias[0].linea in (0, 1)


def test_numero_distinto_no_se_ancla():
    for v in ["1.234.567,90", "1.234.568,89", "12.345.678", "1.234.5678"]:
        assert ubicar(DOC, v).estado == "ausente", v


def test_un_cero_de_mas_o_un_digito_menos_es_ausente_con_candidato_cercano():
    a = ubicar(DOC, "12345678.9")
    assert a.estado == "ausente"
    a = ubicar(DOC, "202600000926" + "0")
    assert a.estado == "ausente"


def test_fechas_en_varios_formatos():
    for v in ["2026-03-05", "5 de marzo de 2026", "March 5, 2026", "05/03/2026", "5/3/26"]:
        a = ubicar(DOC, v)
        assert a.tipo == "fecha" and a.estado == "exacto", v
    assert ubicar(DOC, "2026-03-06").estado == "ausente"
    assert ubicar(DOC, "2026-05-03").estado == "aproximado"      # mes/día intercambiados: formato ambiguo, no verificado
    assert ubicar(DOC, "2026-13-05").estado == "ausente"         # fecha imposible


def test_error_tipico_de_ocr_es_aproximado_no_exacto():
    a = ubicar(DOC, "10.000")
    assert a.estado == "aproximado" and a.coincidencias[0].motivo == "confusion_ocr"
    a = ubicar(DOC, "AB-1023")
    assert a.estado == "aproximado" and a.coincidencias[0].motivo == "confusion_ocr"


def test_texto_sin_tildes_mayusculas_y_guion_de_fin_de_linea():
    assert ubicar(DOC, "CONTRATO FIRMADO").estado == "exacto"       # des-guionado: «con-» + «trato»
    assert ubicar(DOC, "Corporación Andina").estado == "exacto"
    a = ubicar(DOC, "contrato firmado en Bogotá")
    assert a.estado == "exacto" and a.coincidencias[0].lineas == [3, 4]
    assert ubicar(DOC, "trato firmado en Bogotá").estado == "aproximado"      # empieza a mitad de palabra


def test_texto_inventado_o_alterado():
    assert ubicar(DOC, "Fundacion Oriental").estado == "ausente"
    a = ubicar(DOC, "Corporacion Andina de Servicios Tecnicos Lda")
    assert a.estado in ("ausente", "aproximado")
    # una letra distinta con el OCR SEGURO (0.99) es otro valor, no un error de lectura
    assert ubicar(DOC, "Corporacion Andina de Serbicios").estado == "ausente"


def test_letra_distinta_con_ocr_dudoso_es_aproximada():
    d = _doc(["Proveedor: Corporacion Andina de Servicios"], conf=0.80)
    a = ubicar(d, "Corporacion Andina de Serbicios")
    assert a.estado == "aproximado" and a.coincidencias[0].motivo == "difuso"


def test_subcadena_de_palabra_mayor_no_es_exacta():
    d = _doc(["Se firmo el subcontrato ayer"])
    a = ubicar(d, "contrato")
    assert a.estado == "aproximado" and a.coincidencias[0].motivo == "subcadena"


def test_numero_dentro_de_otro_numero_no_se_ancla():
    d = _doc(["Codigo 21234 y 12345678"])
    assert ubicar(d, "1234").estado == "ausente"
    assert ubicar(d, "12345678").estado == "exacto"


def test_valor_corto_o_repetido_es_ambiguo():
    d = _doc(["Cantidad 25", "Otra cantidad 25", "Total 1234"])
    a = ubicar(d, "25")
    assert a.estado == "exacto" and a.ambiguo and a.n_exactas == 2
    assert ubicar(d, "1234").ambiguo is False


def test_linea_dudosa_no_da_exacto():
    d = _doc(["Linea buena", "Total 987654"], dudosas=1)
    a = ubicar(d, "987654")
    assert a.estado == "aproximado" and a.coincidencias[0].dudosa and a.coincidencias[0].motivo == "linea_dudosa"


def test_caja_en_px_y_en_pdf():
    d = _doc(["Total 987654 pesos"])
    c = ubicar(d, "987654").coincidencias[0]
    # «Total » son 6 caracteres de 16 px: la palabra «987654» (96 px) empieza en 100 + 16*6
    assert c.caja == pytest.approx((196, 20, 292, 56), abs=1)
    assert c.palabras == [(0, 1)] and c.confianza_ocr == pytest.approx(0.99)
    # 150 dpi: 1 px = 0.48 pt; y del PDF hacia arriba
    f = 72 / 150
    assert c.caja_pdf == pytest.approx((196 * f, 792 - 56 * f, 292 * f, 792 - 20 * f), abs=0.5)


def test_pagina_no_invertible_no_da_caja_pdf():
    d = _doc(["Total 987654 pesos"])
    d.paginas[0].transformacion = Transformacion(invertible=False)
    c = ubicar(d, "987654").coincidencias[0]
    assert c.caja is not None and c.caja_pdf is None


def test_caja_sin_palabras_interpola_dentro_de_la_linea():
    # sin cajas de palabras en la página no hay con qué medir la letra: se reparte por anchos AFM (letra proporcional)
    from legereocr.salidas.pdf_transcrito import _ancho_milesimas as afm
    d = _doc(["AAAA 1234 BBBB"])
    d.paginas[0].lineas[0].palabras = []
    c = ubicar(d, "1234").coincidencias[0]
    ancho, total = 16 * 14, afm("AAAA 1234 BBBB", False)
    assert c.caja[0] == pytest.approx(100 + ancho * afm("AAAA ", False) / total, abs=1)
    assert c.caja[2] == pytest.approx(100 + ancho * afm("AAAA 1234", False) / total, abs=1)


def _linea_proporcional(texto, alto=36.0, x=100.0, y=20.0):
    """Línea con las cajas de palabra que daría Helvetica a ``alto`` px por em."""
    from legereocr.salidas.pdf_transcrito import _ancho_milesimas as afm
    pals, cur = [], 0
    for w in texto.split():
        k = texto.index(w, cur)
        x0 = x + afm(texto[:k], False) * alto / 1000
        pals.append(Palabra(w, (x0, y, x0 + afm(w, False) * alto / 1000, y + alto), 0.99))
        cur = k + len(w)
    return Linea(texto, (x, y, pals[-1].caja[2], y + alto), 0.99, pals, orden=0)


def test_caja_parcial_reparte_por_anchos_con_letra_proporcional():
    # «78.450.000).»: repartir por caracteres daba a «).» 2/12 de la caja y el borde caía dentro del último 0
    from legereocr.salidas.pdf_transcrito import _ancho_milesimas as afm
    ln = _linea_proporcional("PESOS M/CTE ($ 78.450.000).")
    d = Documento([Pagina(0, 1275, 1650, [ln], Transformacion(), diagnostico={"dpi_efectivo": 150})], "x.pdf", "0")
    c = ubicar(d, "78.450.000").coincidencias[0]
    w = ln.palabras[3]
    assert c.caja[2] == pytest.approx(w.caja[0] + afm("78.450.000", False) * 36 / 1000, abs=0.5)


def test_caja_parcial_uniforme_con_letra_de_ancho_fijo():
    # las cajas de palabra de la línea son de ancho fijo (16 px por carácter): se reparte uno por carácter
    d = _doc(["Radicado:XK4471 recibido hoy"])
    c = ubicar(d, "XK4471").coincidencias[0]
    assert c.texto_leido == "XK4471"
    assert c.caja[0] == pytest.approx(100 + 16 * 9, abs=0.5) and c.caja[2] == pytest.approx(100 + 16 * 15, abs=0.5)


def test_pagina_nativa_sin_geometria_no_rompe():
    d = _doc(["Total 987654"])
    d.paginas[0].lineas[0].caja = (0.0, 0.0, 0.0, 0.0)
    d.paginas[0].lineas[0].palabras = []
    c = ubicar(d, "987654").coincidencias[0]
    assert c.caja is None and c.caja_pdf is None


def test_locale_del_documento_desambigua_1_234():
    en = _doc(["Total 1,234.50 y 2,500.75", "Otro 1,234"])
    assert ubicar(en, "1,234").estado == "exacto"
    assert ubicar(en, "1234").estado == "exacto"
    es = _doc(["Total 1.234,50 y 2.500,75", "Otro 1.234"])
    assert ubicar(es, "1.234").estado == "exacto" and ubicar(es, "1234").estado == "exacto"
    assert ubicar(es, "1,234").estado == "aproximado"        # leído en en sería 1234; en es es 1.234


def test_ceros_a_la_izquierda_importan_en_identificadores():
    d = _doc(["Radicado 00123 y 456"])
    assert ubicar(d, "123").estado == "ausente"
    assert ubicar(d, "00123").estado == "exacto"


def test_negativos_y_parentesis():
    d = _doc(["Ajuste (1.500) y -250 y 10-20"])
    assert ubicar(d, "-1.500").estado == "exacto"
    assert ubicar(d, "1.500").estado == "ausente"
    assert ubicar(d, "-250").estado == "exacto"
    assert ubicar(d, "250").estado == "ausente"
    assert ubicar(d, "20").estado == "ausente"               # «10-20» es un rango, no -20


def test_cifra_entre_parentesis_tras_monto_en_letras_no_es_negativa():
    # «… PESOS M/CTE ($ 78.450.000)» repite en cifras el monto en letras: no es la notación contable de negativos
    d = _doc(["SETENTA Y OCHO MILLONES CUATROCIENTOS CINCUENTA MIL", "PESOS M/CTE ($ 78.450.000).",
              "la suma de five hundred dollars ($500.00) y el Ajuste (1.500)"])
    assert ubicar(d, "78.450.000").estado == "exacto"
    assert ubicar(d, "$ 78.450.000").estado == "exacto"
    assert ubicar(d, "500.00").estado == "exacto"
    assert ubicar(d, "1.500").estado == "ausente"            # sin moneda en letras sigue siendo negativo
    assert ubicar(d, "-1.500").estado == "exacto"


def test_tipo_forzado_y_validaciones():
    assert ubicar(DOC, "202600000926", "codigo").estado == "exacto"
    with pytest.raises(ValueError):
        ubicar(DOC, "x", "inventado")
    with pytest.raises(ValueError):
        ubicar(DOC, "a" * 5000)
    with pytest.raises(ValueError):
        ubicar(DOC, None)
    with pytest.raises(ValueError):
        ubicar(DOC, True)
    assert ubicar(DOC, "   ").estado == "ausente" and ubicar(DOC, "---").error
    assert ubicar(DOC, 1234567.89).estado == "exacto"       # float JSON


def test_documento_vacio_y_sin_lineas():
    assert ubicar(Documento([], "x", "0"), "123456").estado == "ausente"
    d = _doc([])
    assert ubicar(d, "texto largo cualquiera").estado == "ausente"


def test_lote_anidado_con_listas_y_valores_invalidos():
    ext = {"contrato": "202600000926", "partes": {"valor": 1234567.89, "inventado": "9999999"},
           "fechas": ["2026-03-05", "2031-01-01"], "nulo": None, "flag": True, "largo": "z" * 3000}
    r = ubicar_lote(DOC, ext)
    estados = {k: a.estado for k, a in r.resultados.items()}
    assert estados["contrato"] == "exacto" and estados["partes.valor"] == "exacto"
    assert estados["partes.inventado"] == "ausente" and estados["fechas[0]"] == "exacto" and estados["fechas[1]"] == "ausente"
    assert "nulo" not in estados and "flag" not in estados
    assert r.resultados["largo"].error and r.resultados["largo"].estado == "ausente"
    assert r.resumen()["total"] == 6
    json.dumps(r.a_dict())                                    # serializable


def test_lote_topes_de_entrada_hostil():
    with pytest.raises(ValueError):
        anclaje.aplanar_extraccion({"a": list(range(anclaje.MAX_ENTRADAS_LOTE + 5))})
    x = v = []
    for _ in range(40):
        v = [[]]
        x = {"a": x} if x else {"a": 1}
    prof = 1
    for _ in range(50):
        prof = {"a": prof}
    with pytest.raises(ValueError):
        anclaje.aplanar_extraccion(prof)


def test_rendimiento_documento_grande():
    import time
    textos = [f"Linea {i} con cantidad {i * 37 % 9973} y codigo AB-{i:04d}-77 fecha 0{i % 9 + 1}/0{i % 8 + 1}/2025" for i in range(600)]
    d = _doc(textos)
    t0 = time.perf_counter()
    idx = anclaje.indexar(d)
    for v in ["AB-0301-77", "9999999", "Fundacion inventada de prueba", "2025-03-04", "4521"]:
        ubicar(idx, v)
    assert time.perf_counter() - t0 < 5.0


def test_documento_desde_json_roundtrip_y_hostil(tmp_path):
    d = DOC
    datos = json.loads(json.dumps(asdict(d)))
    d2 = anclaje.documento_desde_dict(datos)
    assert ubicar(d2, "202600000926").coincidencias[0].caja == ubicar(d, "202600000926").coincidencias[0].caja
    ruta = tmp_path / "d.json"
    ruta.write_text(json.dumps(datos), encoding="utf-8")
    assert ubicar(anclaje.cargar_documento_json(ruta), "1234567.89").estado == "exacto"
    for malo in [{}, {"paginas": "x"}, {"paginas": [{"lineas": [{"texto": 3}]}]},
                 {"paginas": [{"lineas": [{"texto": "a", "caja": [0, 0, float("nan"), 1]}]}]},
                 {"paginas": [{"lineas": [{"texto": "a", "caja": [1, 2, 3]}]}]}]:
        with pytest.raises(ValueError):
            anclaje.documento_desde_dict(malo)


def test_legere_expone_ubicar_sin_modelos():
    from legereocr import Legere
    assert Legere.ubicar(DOC, "202600000926").estado == "exacto"
    assert Legere.ubicar_lote(DOC, {"a": "1234567.89"}).resultados["a"].estado == "exacto"


def test_cli_ubicar_sobre_json(tmp_path, capsys):
    from legereocr.cli import main
    ruta = tmp_path / "doc.json"
    ruta.write_text(json.dumps(asdict(DOC)), encoding="utf-8")
    ext = tmp_path / "ext.json"
    ext.write_text(json.dumps({"contrato": "202600000926", "falso": "777777777"}), encoding="utf-8")
    assert main(["ubicar", str(ruta), "--extraccion", str(ext), "--valor", "05/03/2026"]) == 0
    sal = json.loads(capsys.readouterr().out)
    assert sal["resumen"] == {"total": 3, "exacto": 2, "aproximado": 0, "ausente": 1}
    assert sal["resultados"]["falso"]["estado"] == "ausente"
    assert main(["ubicar", str(ruta), "--valor", "202600000926", "--resumen"]) == 0
    assert capsys.readouterr().out.startswith("exacto")
    assert main(["ubicar", str(ruta)]) == 2                                  # sin valor ni extracción
    assert main(["ubicar", str(tmp_path / "no.json"), "--valor", "x"]) == 2

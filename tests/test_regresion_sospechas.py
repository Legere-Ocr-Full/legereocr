"""Reproducciones sintéticas."""
import numpy as np
import pytest


@pytest.mark.parametrize("ancho_pt,alto_pt", [(2.0, 2.0), (20000.0, 100.0)])
def test_mejora_escribir_pdf_paginas_fuera_de_tope(tmp_path, ancho_pt, alto_pt):
    import pikepdf
    from legereocr.mejora import PaginaMejorada, _escribir_pdf
    img = np.full((10, 10, 3), 255, np.uint8)
    pm = PaginaMejorada(0, img, ancho_pt, alto_pt, {}, [])
    destino = _escribir_pdf(iter([pm]), tmp_path / "o.pdf")
    with pikepdf.open(destino) as pdf:
        assert [float(x) for x in pdf.pages[0].MediaBox][2:] == [ancho_pt, alto_pt]


@pytest.mark.parametrize("ancho_pt,alto_pt", [(2.0, 2.0), (20000.0, 100.0)])
def test_anonimizar_pagina_raster_fuera_de_tope(ancho_pt, alto_pt):
    import pikepdf
    from legereocr.anonimizar import _pagina_raster
    pdf = pikepdf.Pdf.new()
    img = np.full((10, 10, 3), 255, np.uint8)
    _pagina_raster(pdf, img, ancho_pt, alto_pt, None, None, False)
    assert [float(x) for x in pdf.pages[0].MediaBox][2:] == [ancho_pt, alto_pt]



def test_estructura_json_valido_con_confianza_nan():
    import json
    from legereocr.salidas.estructura import estructura, estructura_pagina
    from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion
    nan = float("nan")
    linea = Linea(texto="Contrato 202600000926", caja=(10, 10, 200, 30), confianza=nan,
                  palabras=[Palabra("Contrato", (10, 10, 90, 30), nan), Palabra("202600000926", (100, 10, 200, 30), 0.9)])
    pag = Pagina(indice=0, ancho=300, alto=100, lineas=[linea], transformacion=Transformacion())
    doc = Documento(paginas=[pag], ruta="x.pdf", version_pipeline="t")
    json.loads(json.dumps(estructura(doc), allow_nan=False))
    json.loads(json.dumps(estructura_pagina(pag), allow_nan=False))


def test_excel_celda_no_pasa_del_limite_de_excel(tmp_path, caplog):
    import openpyxl
    from legereocr.salidas.excel import _escribir_celda
    wb = openpyxl.Workbook()
    ws = wb.active
    with caplog.at_level("WARNING", logger="legereocr.salidas.excel"):
        _escribir_celda(ws, 1, 1, "a" * 40000)
    assert any("32767" in r.message for r in caplog.records)
    ruta = tmp_path / "x.xlsx"
    wb.save(ruta)
    leido = openpyxl.load_workbook(ruta).active.cell(row=1, column=1).value
    assert len(leido) <= 32767


def test_numero_de_cop_pegado_y_menos_unicode():
    from decimal import Decimal
    from legereocr.tablas.aritmetica import numero_de
    assert numero_de("COP1.234") == (Decimal("1234"), False)
    assert numero_de("−5") == (Decimal("-5"), False)
    assert numero_de("COP 1.234,50") == (Decimal("1234.50"), False)
    assert numero_de("COPA") is None and numero_de("COP") is None


def test_linea_ctc_de_solo_espacios_sale_vacia():
    from types import SimpleNamespace
    from legereocr.motores.reconocimiento import Reconocedor
    rec = SimpleNamespace(_tabla=["", "a", " "], _rtl=False)
    probs = np.zeros((6, 3), np.float32)
    probs[:, 2] = 0.99
    probs[:, 0] = 0.01
    caja = np.array([[0, 0], [60, 0], [60, 10], [0, 10]], np.float32)
    lin = Reconocedor._construir_linea(rec, probs, 60, 60, caja)
    assert lin.texto.strip() != " " and lin.texto == ""


def test_glosario_con_valor_lista_vacia_se_omite():
    from legereocr.traduccion.proteccion import Glosario
    g = Glosario({"bond": [], "lease": ("arriendo", "m")})
    assert len(g.entradas) == 1

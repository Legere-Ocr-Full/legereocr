"""La limpieza de la capa vieja trata el contenido como entrada hostil: ciclos, profundidad, topes."""
from __future__ import annotations

import pikepdf
from pikepdf import Dictionary

from legereocr.salidas import capa_vieja
from legereocr.salidas.capa_vieja import quitar_capa_vieja

from tests.test_capa_vieja import CASOS, pdf_base


def test_form_ciclico_no_cuelga_ni_se_quita(tmp_path):
    ruta = tmp_path / "c.pdf"
    pdf_base(ruta, b"/A Do\n", formas={"A": b"/B Do", "B": b"/A Do"})
    with pikepdf.open(ruta) as pdf:
        xo = pdf.pages[0].Resources.XObject
        xo.A.Resources.XObject = Dictionary(B=xo.B)
        xo.B.Resources.XObject = Dictionary(A=xo.A)
        assert quitar_capa_vieja(pdf, pdf.pages[0]).forms_quitados == 0


def test_forms_anidados_profundos_tienen_tope(tmp_path):
    ruta = tmp_path / "p.pdf"
    n = capa_vieja.MAX_PROFUNDIDAD_FORM + 4
    formas = {f"F{i}": (f"/F{i + 1} Do".encode() if i < n - 1
                        else b"BT 3 Tr (x) Tj ET") for i in range(n)}
    pdf_base(ruta, b"/F0 Do\n", formas=formas)
    with pikepdf.open(ruta) as pdf:
        xo = pdf.pages[0].Resources.XObject
        for i in range(n - 1):
            xo["/F%d" % i].Resources.XObject = Dictionary({"/F%d" % (i + 1): xo["/F%d" % (i + 1)]})
        assert quitar_capa_vieja(pdf, pdf.pages[0]).forms_quitados == 0


def test_forms_anidados_dentro_del_tope_se_quitan(tmp_path):
    ruta = tmp_path / "p.pdf"
    formas = {"F0": b"/F1 Do", "F1": b"BT 3 Tr (x) Tj ET"}
    pdf_base(ruta, b"/F0 Do\n", formas=formas)
    with pikepdf.open(ruta) as pdf:
        xo = pdf.pages[0].Resources.XObject
        xo.F0.Resources.XObject = Dictionary(F1=xo.F1)
        assert quitar_capa_vieja(pdf, pdf.pages[0]).forms_quitados == 1


def test_tope_de_operadores_deja_la_pagina(tmp_path, monkeypatch):
    monkeypatch.setattr(capa_vieja, "MAX_OPERADORES", 5)
    ruta = tmp_path / "t.pdf"
    pdf_base(ruta, CASOS["bt_tr3"][0])
    with pikepdf.open(ruta) as pdf:
        res = quitar_capa_vieja(pdf, pdf.pages[0])
        assert res.ilegible and not res.cambio


def test_operandos_raros_no_revientan(tmp_path):
    ruta = tmp_path / "r.pdf"
    pdf_base(ruta, b"BT (x) Tr 3 Tr [1 2] Tj ET BT BT ET q BT Q ET\n")
    with pikepdf.open(ruta) as pdf:
        assert not quitar_capa_vieja(pdf, pdf.pages[0]).cambio


# ---------------------------------------------------------------------------------------------
# Verificación independiente (23-oct): el contenido re-serializado debe dibujarse IGUAL en pdfium.
# Cada caso falló con la primera versión (render distinto o trabajo sin tope).

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from pikepdf import Array, Name, Stream  # noqa: E402

from tests.test_capa_vieja import render_de  # noqa: E402

VIS = b"BT /F1 24 Tf 0 Tr 100 500 Td (VISIBLE) Tj ET\n"
VIEJO = b"BT /F1 12 Tf 3 Tr 100 400 Td (VIEJO) Tj ET\n"


def _limpiar(tmp_path, contenido: bytes, formas=None, ajustar=None):
    """(resultado, render igual) de quitar la capa vieja de una página con ``contenido``."""
    origen, salida = tmp_path / "o.pdf", tmp_path / "s.pdf"
    pdf_base(origen, contenido, formas=formas)
    if ajustar is not None:
        with pikepdf.open(origen, allow_overwriting_input=True) as pdf:
            ajustar(pdf)
            pdf.save(origen)
    with pikepdf.open(origen) as pdf:
        res = quitar_capa_vieja(pdf, pdf.pages[0])
        pdf.save(salida)
    return res, np.array_equal(render_de(origen), render_de(salida))


@pytest.mark.parametrize("modo", [b"3 0 Tr", b"3.9999999999 Tr"])
def test_tr_se_lee_como_pdfium(tmp_path, modo):
    # pdfium toma el ÚLTIMO operando y lee los reales en float32 (3.9999999999 = 4, visible)
    visible = b"BT /F1 24 Tf " + modo + b" 100 500 Td (VISIBLE) Tj ET\n"
    res, igual = _limpiar(tmp_path, VIEJO + visible)
    assert igual and res.bloques_quitados == 1


def test_tr_de_dos_operandos_en_un_form(tmp_path):
    res, igual = _limpiar(tmp_path, b"3 Tr /Capa Do\n",
                          {"Capa": b"BT /F1 24 Tf 3 0 Tr 100 500 Td (VISIBLE) Tj ET"})
    assert igual and res.forms_quitados == 0


@pytest.mark.parametrize("suelto", [b"0 Tr (VISIBLE) Tj", b"0 Tr 10 -50 Td (VISIBLE) Tj",
                                    b"0 Tr T* (VISIBLE) Tj"])
def test_texto_fuera_de_bt_usa_la_matriz_del_bloque_quitado(tmp_path, suelto):
    res, igual = _limpiar(tmp_path, b"BT /F1 24 Tf 3 Tr 30 TL 100 500 Td (VIEJO) Tj ET " + suelto)
    assert igual and res.bloques_quitados == 0


def test_imagen_en_linea_con_ei_falso_no_se_reserializa(tmp_path):
    # QPDF corta la imagen en el primer «EI» plausible; pdfium cuenta W*H bytes
    falso = b"\nEI\n0 Tr BT /F1 12 Tf 3 Tr (Z) Tj ET\n"
    datos = b"\xff" * (64 - len(falso)) + falso
    res, igual = _limpiar(tmp_path, b"q 200 0 0 200 50 50 cm BI /W 8 /H 8 /BPC 8 /CS /G ID "
                          + datos + b"\nEI Q\n" + VIS)
    assert igual and not res.cambio


def test_hex_con_basura_no_se_reserializa(tmp_path):
    # QPDF lo convierte en «null 49 null» al re-serializar; pdfium salta el carácter inválido
    res, igual = _limpiar(tmp_path, VIEJO + b"BT /F1 24 Tf 0 Tr 100 500 Td <5649 53 4G 49> Tj ET\n")
    assert igual and not res.cambio


def test_comentario_que_cruza_de_un_flujo_al_siguiente(tmp_path):
    # pdfium une los flujos con un espacio (el comentario se come la línea siguiente); QPDF, con \n
    def ajustar(pdf):
        pagina = pdf.pages[0]
        primero = pagina.Contents.read_bytes() + VIEJO + b"% nota"
        pagina.Contents = Array([pdf.make_indirect(Stream(pdf, primero)), pdf.make_indirect(
            Stream(pdf, b"0 0 1 rg 0 0 612 792 re f\n" + VIS))])
    res, igual = _limpiar(tmp_path, b"", ajustar=ajustar)
    assert igual and not res.cambio


@pytest.mark.parametrize("bloque", [
    b"30 TL BT /F1 24 Tf 3 Tr 100 -30 -60 TD (VIEJO) Tj ET\n",
    b"30 TL BT /F1 24 Tf 3 Tr TD (VIEJO) Tj ET\n",
    b"BT /F1 24 Tf 3 Tr 100 400 Td 9 5 3 (VIEJO) \" ET\n",
    b"BT /F1 24 Tf 3 Tr 100 400 Td 5 (VIEJO) \" ET\n",
])
def test_td_y_comillas_persisten_como_en_pdfium(tmp_path, bloque):
    res, igual = _limpiar(tmp_path, bloque + b"BT 0 Tr 100 600 Td (A B) Tj T* (C D) Tj ET\n")
    assert igual and res.bloques_quitados == 1


def test_form_sin_recursos_usa_los_de_quien_lo_invoca(tmp_path):
    # F (sin /Resources) invoca /Sub: desde la página es invisible, desde G es un rectángulo visible
    def ajustar(pdf):
        xo = pdf.pages[0].Resources.XObject
        del xo.F.Resources
        visible = pdf.make_indirect(Stream(pdf, b"0 0 1 rg 100 100 400 400 re f"))
        visible.Type, visible.Subtype, visible.BBox = Name.XObject, Name.Form, [0, 0, 612, 792]
        xo.G.Resources = Dictionary(XObject=Dictionary(F=xo.F, Sub=visible))
    formas = {"F": b"/Sub Do", "Sub": b"BT /F1 12 Tf 3 Tr (VIEJO) Tj ET", "G": b"/F Do"}
    res, igual = _limpiar(tmp_path, b"/F Do /G Do\n", formas, ajustar)
    assert igual and res.forms_quitados == 1


def test_do_toma_el_ultimo_operando(tmp_path):
    def ajustar(pdf):
        visible = pdf.pages[0].Resources.XObject.Vis
        visible.write(b"0 0 1 rg 100 100 400 400 re f")
    res, igual = _limpiar(tmp_path, b"/Inv /Vis Do\n" + VIEJO,
                          {"Inv": b"BT /F1 12 Tf 3 Tr (VIEJO) Tj ET", "Vis": b""}, ajustar)
    assert igual and res.forms_quitados == 0


def test_form_no_se_reanaliza_por_cada_valor_de_tr(tmp_path, monkeypatch):
    # antes: memo por valor exacto de Tr -> un Form de 2 M de operadores se re-analizaba por cada Do
    llamadas = []
    original = pikepdf.parse_content_stream
    monkeypatch.setattr(pikepdf, "parse_content_stream",
                        lambda *a, **k: llamadas.append(1) or original(*a, **k))
    pagina = b"".join(b"%d Tr /Capa Do\n" % (10 + k) for k in range(50))
    ruta = tmp_path / "m.pdf"
    pdf_base(ruta, pagina, {"Capa": b"3 Tr BT /F1 12 Tf (VIEJO) Tj ET"})
    with pikepdf.open(ruta) as pdf:
        assert quitar_capa_vieja(pdf, pdf.pages[0]).forms_quitados == 50
    assert len(llamadas) <= 2


def test_tope_de_tokens_antes_de_armar_las_instrucciones(tmp_path, monkeypatch):
    monkeypatch.setattr(capa_vieja, "MAX_TOKENS", 50)
    llamadas = []
    monkeypatch.setattr(pikepdf, "parse_content_stream", lambda *a, **k: llamadas.append(1) or [])
    ruta = tmp_path / "t.pdf"
    pdf_base(ruta, VIEJO * 20)
    with pikepdf.open(ruta) as pdf:
        res = quitar_capa_vieja(pdf, pdf.pages[0])
    assert res.ilegible and not res.cambio and not llamadas


def test_tope_de_bytes_decodificados(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_MAX_CONTENIDO_PAGINA", "200")
    ruta = tmp_path / "b.pdf"
    pdf_base(ruta, VIEJO + b" " * 10_000)
    with pikepdf.open(ruta) as pdf:
        res = quitar_capa_vieja(pdf, pdf.pages[0])
    assert res.ilegible and not res.cambio


def test_comentario_al_final_no_se_come_el_q_de_nuestra_capa(tmp_path):
    # sin el \n inicial, «% nota» + « Q» dejaba vivo el cm del original: capa 10 veces más chica
    import pypdfium2 as pdfium

    from legereocr.salidas.pdf_buscable import pdf_buscable
    from tests.test_capa_vieja import NUESTRO, doc_ocr
    cajas = []
    for cola in (b"\n", b" % nota"):
        origen, salida = tmp_path / "o.pdf", tmp_path / "s.pdf"
        pdf_base(origen, b"0.1 0 0 0.1 0 0 cm 0 0 1 rg 0 0 10 10 re f" + cola)
        pdf_buscable(doc_ocr(), origen, salida, modo="fiel", indice=False)
        doc = pdfium.PdfDocument(str(salida))
        try:
            pagina = doc[0].get_textpage()
            k = pagina.get_text_range().find(NUESTRO[:4])
            cajas.append([round(v) for v in pagina.get_charbox(k)])
        finally:
            doc.close()
    assert cajas[0] == cajas[1]


# ---------------------------------------------------------------------------------------------
# Imágenes en línea SIN filtro (23-oct, b): se aceptan solo si pdfium (copia W·H bytes y busca
# EI) y QPDF (busca EI con su heurística) cortan en el mismo sitio, en la entrada y en la salida.
# Con filtro, clave rara o cualquier duda, la página queda intacta como antes.

import pypdfium2 as pdfium  # noqa: E402

MASCARA = b"q 146.88 0 0 78.72 246.73 684.24 cm BI\n/W 1\n/H 1\n/IM true\n/BPC 1\nID\n%s\nEI Q\n"


def _espacios_de_color(pdf):
    def icc(n):
        perfil = pdf.make_indirect(Stream(pdf, b"perfil que no es ICC"))
        perfil.N = n
        return Array([Name.ICCBased, perfil])
    pdf.pages[0].Resources.ColorSpace = Dictionary(Alias=Name.DeviceRGB, Icc1=icc(1), Icc4=icc(4))


def _largos_pdfium(ruta) -> list[int]:
    """Bytes que pdfium copió de cada imagen en línea (la primera imagen es el fondo /Im0)."""
    doc = pdfium.PdfDocument(str(ruta))
    try:
        imagenes = [o for o in doc[0].get_objects() if isinstance(o, pdfium.PdfImage)]
        return [len(o.get_data(decode_simple=False)) for o in imagenes[1:]]
    finally:
        doc.close()


@pytest.mark.parametrize("dato", [b"\x00", b"\xff", b"E", b"("])
def test_mascara_en_linea_1x1_deja_quitar_la_capa(tmp_path, dato):
    # el caso real (pdf3 p3): máscaras 1x1 sin filtro rechazaban la página entera
    res, igual = _limpiar(tmp_path, MASCARA % dato + VIEJO + VIS)
    assert igual and res.bloques_quitados == 1


@pytest.mark.parametrize("dic,largo", [
    (b"/W 2 /H 2 /CS /RGB /BPC 8", 12),
    (b"/Width 2 /Height 2 /ColorSpace /DeviceCMYK /BitsPerComponent 8", 16),
    (b"/W 3 /H 2 /CS /G /BPC 4 /I true /D [1 0]", 4),
    (b"/W 9 /H 1 /IM true /D [1 0] /DP << /K -1 /BlackIs1 true >>", 2),
    (b"/W 2 /H 1 /CS /Alias /BPC 8 /Intent /Perceptual", 6),
    (b"/W 4 /H 1 /CS /Icc1 /BPC 8", 4),
    (b"/W 2 /H 1 /CS /Icc4 /BPC 8 /DP << /Columns 2 >>", 8),
])
def test_imagen_en_linea_sin_filtro_se_acepta_con_el_largo_de_pdfium(tmp_path, dic, largo):
    datos = bytes((0x28, 0x25, 0xFF, 0x29) * largo)[:largo]      # «(%..)»: un largo distinto descuadra
    res, igual = _limpiar(tmp_path, b"q 200 0 0 200 50 50 cm BI " + dic + b" ID " + datos
                          + b" EI Q\n" + VIEJO + VIS, ajustar=_espacios_de_color)
    assert igual and res.bloques_quitados == 1
    assert _largos_pdfium(tmp_path / "o.pdf") == _largos_pdfium(tmp_path / "s.pdf") == [largo]


@pytest.mark.parametrize("imagen", [
    b"BI /W 1 /H 1 /IM true /F /AHx ID 00> EI",                 # con filtro
    b"BI /W 1 /H 1 /IM true /Filter [] ID \x00 EI",
    b"BI /W 1 /H 1 /IM true /L 1 ID \x00 EI",                   # clave rara
    b"BI /W 1 /H 1 /IM true /DP null ID \x00 EI",               # pikepdf no re-serializa null
    b"BI /W 1 /H 1 /IM true /Intent /DeviceGray ID \x00 EI",    # pikepdf lo abreviaría a /G
    b"BI /W 1 /Width 1 /H 1 /IM true ID \x00 EI",               # clave repetida
    b"BI /W 1 /H 1 /IM true /CS /G ID \x00 EI",                 # máscara con espacio de color
    b"BI /W 1 /H 1 /CS /G ID \x00 EI",                          # sin BPC: pdfium copia 0 bytes
    b"BI /W 1 /H 1 /IM false ID \x00 EI",                       # ni máscara ni espacio de color
    b"BI /W 1 /H 1 /CS /I /BPC 8 ID \x00 EI",                   # Indexed
    b"BI /W 1 /H 1 /CS /NoExiste /BPC 8 ID \x00 EI",            # recurso ausente: pdfium usa 1 bit
    b"BI /W 1.0 /H 1 /IM true ID \x00 EI",                      # real
    b"BI /W 2 /H 1 /CS /G /BPC 8 ID \x00 EI",                   # datos más cortos que W*H
    b"BI /W 1 /H 1 /IM true ID \x00X EI",                       # datos más largos
    b"BI /W 1 /H 1 /IM true ID\xff EI",                         # sin blanco tras ID
    b"BI /W 1 /H 1 /IM true ID \x00EI",                         # EI pegado a los datos
    b"BI /W 1 /H 1 /IM true ID \x00 EIQ",                       # EI sin delimitador
    b"1 BI /W 1 /H 1 /IM true ID \x00 EI",                      # operando suelto antes de BI
    b"BI /W 1 /H 1 /IM true % nota\n ID \x00 EI",               # comentario en el diccionario
    b"BI /W 4 /H 1 /CS /G /BPC 8 ID \x00 EI EI",                # EI falso dentro de los datos
    # QPDF junta las dos (tras el primer EI, el 9.º token es binario): pdfium lee dos
    b"BI /W 1 /H 1 /IM true ID\n\xff\nEI BI /W 1 /H 1 /IM true ID\n\xff\nEI",
])
def test_imagen_en_linea_dudosa_deja_la_pagina(tmp_path, imagen):
    res, igual = _limpiar(tmp_path, b"q 200 0 0 200 50 50 cm " + imagen + b" Q\n" + VIEJO + VIS,
                          ajustar=_espacios_de_color)
    assert igual and not res.cambio and res.ilegible


def test_salida_que_qpdf_leeria_distinto_deja_la_pagina(tmp_path):
    # en la entrada, tras el primer EI vienen 10 tokens buenos (el bloque viejo); al quitarlo, el
    # binario de la segunda máscara queda a 9 tokens y QPDF (y quien relea la salida) las juntaría
    m = b"BI /W 1 /H 1 /IM true ID\n\xff\nEI\n"
    res, igual = _limpiar(tmp_path, b"q 200 0 0 200 50 50 cm 3 Tr " + m
                          + b"BT 100 400 Td (VIEJO) Tj ET\n" + m + b"Q\n" + VIS)
    assert igual and not res.cambio


def test_imagen_en_linea_dentro_de_un_form_no_lo_quita(tmp_path):
    res, igual = _limpiar(tmp_path, b"/Capa Do\n" + VIEJO,
                          {"Capa": b"BI /W 1 /H 1 /IM true ID \x00 EI BT /F1 12 Tf 3 Tr (VIEJO) Tj ET"})
    assert igual and res.bloques_quitados == 1 and res.forms_quitados == 0


def test_tope_de_imagenes_en_linea_por_pagina(tmp_path, monkeypatch):
    monkeypatch.setattr(capa_vieja, "MAX_IMAGENES_EN_LINEA", 2)
    res, igual = _limpiar(tmp_path, (MASCARA % b"\xff") * 3 + VIEJO + VIS)
    assert igual and res.ilegible and not res.cambio

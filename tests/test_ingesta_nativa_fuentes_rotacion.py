"""Capa de texto nativa: fuentes sin Unicode fiable (se leen por OCR) y hojas de lado (/Rotate) con orden de lectura."""
from __future__ import annotations

import pikepdf
import pytest

from legereocr.ingesta import pdf as ingesta

LINEAS = ["alpha first line of the page text", "beta second line of the page text", "gamma third line of the page text",
          "delta fourth line of the page text", "epsilon fifth line of the page text"]


def _pdf(ruta, rotate: int = 0, usar_tounicode: bool = True):
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(612, 792))
    pagina = pdf.pages[0]
    helv = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                                                BaseFont=pikepdf.Name.Helvetica))
    pagina.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=helv))
    cuerpo = "BT /F1 12 Tf 14 TL 72 700 Td " + " T* ".join(f"({t}) Tj" for t in LINEAS) + " ET"
    pagina.Contents = pdf.make_stream(cuerpo.encode("latin-1"))
    if rotate:
        pagina.Rotate = rotate
    pdf.save(ruta)


CMAP_BUENO = b"/CIDInit begincmap 1 beginbfchar <0001> <0041> endbfchar endcmap"


def _tipo0(tounicode: bool, codificacion: str = "/Identity-H", orden: str = "Identity"):
    d = pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type0, BaseFont=pikepdf.Name("/ABCDEF+Algo"),
                           Encoding=pikepdf.Name(codificacion),
                           DescendantFonts=pikepdf.Array([pikepdf.Dictionary(
                               CIDSystemInfo=pikepdf.Dictionary(Registry=pikepdf.String("Adobe"),
                                                                Ordering=pikepdf.String(orden), Supplement=0))]))
    if tounicode:
        d.ToUnicode = pikepdf.Stream(pikepdf.new(), CMAP_BUENO)
    return d


def test_clase_fuente_distingue_las_que_llegan_a_unicode():
    assert ingesta._clase_fuente(_tipo0(True)) == (True, "Algo")                      # con ToUnicode
    assert ingesta._clase_fuente(_tipo0(False)) == (False, "Algo")                    # Identity-H sin ToUnicode
    assert ingesta._clase_fuente(_tipo0(False, "/UniJIS-UCS2-H"))[0] is True           # CMap predefinido
    assert ingesta._clase_fuente(_tipo0(False, orden="Japan1"))[0] is True             # colección Adobe conocida
    helv = pikepdf.Dictionary(Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica)
    assert ingesta._clase_fuente(helv) == (True, "Helvetica")
    tipo3 = pikepdf.Dictionary(Subtype=pikepdf.Name.Type3)
    assert ingesta._clase_fuente(tipo3)[0] is False


def test_fuentes_sin_unicode_de_una_pagina():
    pdf = pikepdf.new()
    recursos = pikepdf.Dictionary(Font=pikepdf.Dictionary(
        A=pdf.make_indirect(_tipo0(False)),
        B=pdf.make_indirect(pikepdf.Dictionary(Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica))))
    malas, buenas = ingesta._fuentes_sin_unicode(None, recursos)
    assert malas == {"Algo"} and buenas == 1


@pytest.mark.parametrize("rotate", [90, 180, 270])
def test_hoja_de_lado_conserva_el_orden_de_lectura(tmp_path, rotate):
    ruta = tmp_path / "girada.pdf"
    _pdf(ruta, rotate=rotate)
    paginas = list(ingesta.iterar_paginas_pdf(ruta))
    assert paginas[0].texto_nativo is not None
    textos = [ln.texto.strip() for ln in paginas[0].lineas_nativas]
    assert textos == LINEAS


def test_pagina_sin_giro_no_cambia(tmp_path):
    ruta = tmp_path / "recta.pdf"
    _pdf(ruta)
    textos = [ln.texto.strip() for ln in list(ingesta.iterar_paginas_pdf(ruta))[0].lineas_nativas]
    assert textos == LINEAS


def test_uso_privado_no_es_capa_util():
    assert ingesta._texto_util("hello world " * 10) is True
    assert ingesta._texto_util(" " * 40) is False


def test_capa_nativa_desguiona_como_el_ocr(tmp_path, monkeypatch):
    from legereocr import Legere
    ruta = tmp_path / "guion.pdf"
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(612, 792))
    helv = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                                                BaseFont=pikepdf.Name.Helvetica))
    pdf.pages[0].Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=helv))
    cuerpo = ("BT /F1 12 Tf 22 TL 72 700 Td (the report gives more informa-) Tj T* "
              "(tion about the project and its budget) Tj T* (second paragraph line of the page text) Tj ET")
    pdf.pages[0].Contents = pdf.make_stream(cuerpo.encode("latin-1"))
    pdf.save(ruta)
    with Legere() as lg:
        texto = lg.texto(ruta)
        assert "information" in texto.split() and "informa-" not in texto and "tion" not in texto.split()
    monkeypatch.setenv("LEGERE_NATIVO_DESGUIONAR", "0")
    with Legere() as lg:
        assert "informa-" in lg.texto(ruta)


def test_columnas_con_calle_se_leen_una_tras_otra(tmp_path):
    ruta = tmp_path / "cols.pdf"
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(612, 792))
    helv = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                                                BaseFont=pikepdf.Name.Helvetica))
    pdf.pages[0].Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=helv))
    partes = []
    for c, x in enumerate((60, 230, 400)):           # tres columnas con renglones alineados entre sí
        for i in range(12):
            partes.append(f"BT /F1 9 Tf {x} {700 - 12 * i} Td (c{c} linea {i} " + "palabra " * 4 + ") Tj ET")
    pdf.pages[0].Contents = pdf.make_stream("\n".join(partes).encode("latin-1"))
    pdf.save(ruta)
    textos = [ln.texto for ln in list(ingesta.iterar_paginas_pdf(ruta))[0].lineas_nativas]
    asignadas = [t.split()[0] for t in textos]
    assert asignadas == sorted(asignadas)             # c0 completa, luego c1, luego c2


def test_union_de_guion_por_identidad_no_por_vecindad():
    """La mitad «yyy» puede estar lejos en el orden de lectura (celda, columna): se une por su par, no por vecindad."""
    from legereocr.ingesta.pdf import LineaNativa as L, PalabraNativa as P, unir_pares_guion
    a = L("la informa-", (0, 0, 50, 10), (P("la", (0, 0, 10, 10)), P("informa-", (12, 0, 50, 10), par=1)))
    otra = L("Cuadro 2", (0, 50, 40, 60), (P("Cuadro", (0, 50, 30, 60)), P("2", (32, 50, 40, 60))))
    b = L("cion total", (0, 20, 50, 30), (P("cion", (0, 20, 20, 30), par=-1), P("total", (22, 20, 50, 30))))
    sola = L("solo-", (0, 70, 30, 80), (P("solo-", (0, 70, 30, 80)),))     # sin par: no se toca
    res = unir_pares_guion([a, otra, b, sola])
    assert [x.texto for x in res] == ["la informacion", "Cuadro 2", "total", "solo-"]
    assert res[0].palabras[1].texto == "informacion" and res[2].caja_pt == (22, 20, 50, 30)
    # la continuación es toda la línea: la línea desaparece
    c = L("cion", (0, 20, 20, 30), (P("cion", (0, 20, 20, 30), par=-1),))
    assert [x.texto for x in unir_pares_guion([a, c])] == ["la informacion"]
    # media pareja: se deja igual
    assert unir_pares_guion([a, otra]) == [a, otra]


def test_tounicode_vacio_o_basura_no_es_fiable():
    """Un /ToUnicode presente pero vacío o que no es un CMap deja a pdfium con GID como Unicode: no es fiable."""
    pdf = pikepdf.new()
    for contenido, esperado in ((CMAP_BUENO, True), (b"", False), (b"esto no es un cmap " * 20, False)):
        f = _tipo0(False)
        f.ToUnicode = pikepdf.Stream(pdf, contenido)
        assert ingesta._clase_fuente(f)[0] is esperado
    import zlib
    comprimido = pikepdf.Stream(pdf, zlib.compress(CMAP_BUENO))
    comprimido.Filter = pikepdf.Name.FlateDecode
    f = _tipo0(False)
    f.ToUnicode = comprimido
    assert ingesta._clase_fuente(f)[0] is True
    bomba = pikepdf.Stream(pdf, zlib.compress(bytes(50_000_000)))
    bomba.Filter = pikepdf.Name.FlateDecode
    f = _tipo0(False)
    f.ToUnicode = bomba
    assert ingesta._clase_fuente(f)[0] is False          # lectura acotada: sin mapeos en los primeros 64 KiB

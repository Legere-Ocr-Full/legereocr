"""La ingesta nativa deja en cada página las cajas de sus imágenes (fracciones de página) para `comparar`."""
import pikepdf
import pytest

from legereocr import Legere

_RELLENO = ("El presente documento describe las obligaciones pactadas por "
            "las partes contratantes en la clausula correspondiente.")


def _pdf_con_imagen(ruta, caja_pt=(72, 400, 200, 100)):
    x, y, w, h = caja_pt
    with pikepdf.new() as pdf:
        pdf.add_blank_page(page_size=(612, 792))
        pagina = pdf.pages[0]
        fuente = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                                                      BaseFont=pikepdf.Name.Helvetica))
        img = pdf.make_stream(bytes([128]) * 16, Type=pikepdf.Name.XObject, Subtype=pikepdf.Name.Image,
                              Width=4, Height=4, ColorSpace=pikepdf.Name.DeviceGray, BitsPerComponent=8)
        pagina.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=fuente),
                                              XObject=pikepdf.Dictionary(Im1=img))
        ops = f"BT /F1 11 Tf 72 700 Td ({_RELLENO}) Tj ET q {w} 0 0 {h} {x} {y} cm /Im1 Do Q"
        pagina.Contents = pdf.make_indirect(pikepdf.Stream(pdf, ops.encode("cp1252")))
        pdf.save(ruta)
    return ruta


def _analizar(ruta, tmp_path):
    return Legere(perfil="minimo", modelos_dir=tmp_path / "sin_modelos", workers=1).analizar(ruta)


def test_pagina_nativa_trae_la_caja_de_su_imagen(tmp_path):
    doc = _analizar(_pdf_con_imagen(tmp_path / "i.pdf"), tmp_path)
    pg = doc.paginas[0]
    assert pg.origen_texto == "nativo"
    (x0, y0, x1, y1), = pg.diagnostico["cajas_imagen"]
    assert x0 == pytest.approx(72 / 612, abs=2e-3) and x1 == pytest.approx(272 / 612, abs=2e-3)
    assert y0 == pytest.approx(1 - 500 / 792, abs=2e-3) and y1 == pytest.approx(1 - 400 / 792, abs=2e-3)


def test_pagina_nativa_sin_imagenes_no_lleva_la_clave(tmp_path):
    ruta = tmp_path / "s.pdf"
    with pikepdf.new() as pdf:
        pdf.add_blank_page(page_size=(612, 792))
        fuente = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                                                      BaseFont=pikepdf.Name.Helvetica))
        pdf.pages[0].Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=fuente))
        pdf.pages[0].Contents = pdf.make_indirect(
            pikepdf.Stream(pdf, f"BT /F1 11 Tf 72 700 Td ({_RELLENO}) Tj ET".encode("cp1252")))
        pdf.save(ruta)
    assert "cajas_imagen" not in _analizar(ruta, tmp_path).paginas[0].diagnostico

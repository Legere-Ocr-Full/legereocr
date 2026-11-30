"""PDF/A-2B sobre contenido ajeno: ``/Interpolate`` y fuentes TrueType sin incrustar (``salidas/pdfa_fuentes.py``)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pikepdf
import pytest
from pikepdf import Array, Dictionary, Name, Stream

from legereocr.salidas import pdfa_fuentes as pf


def _pdf_con_imagen(interpolar: bool) -> pikepdf.Pdf:
    pdf = pikepdf.new()
    img = Stream(pdf, b"\xff" * 4)
    img.Type, img.Subtype = Name.XObject, Name.Image
    img.Width, img.Height, img.BitsPerComponent = 2, 2, 8
    img.ColorSpace = Name.DeviceGray
    img.Interpolate = interpolar
    pagina = pdf.add_blank_page(page_size=(100, 100))
    pagina.Resources = Dictionary(XObject=Dictionary(Im0=pdf.make_indirect(img)))
    pagina.Contents = pdf.make_stream(b"q 50 0 0 50 10 10 cm /Im0 Do Q")
    return pdf


def test_interpolate_pasa_a_false():
    pdf = _pdf_con_imagen(True)
    assert pf._sin_interpolar(pdf) == 1
    assert pdf.pages[0].Resources.XObject.Im0.Interpolate is False
    assert pf._sin_interpolar(pdf) == 0


def test_imagen_sin_interpolate_queda_igual():
    pdf = _pdf_con_imagen(False)
    assert pf.preparar_pdfa(pdf)["interpolate"] == 0


@pytest.mark.parametrize("base, esperado", [
    ("TimesNewRomanPSMT", ("times", 0)), ("Times New Roman", ("times", 0)),
    ("Arial-BoldMT", ("arial", 1)), ("Arial,Bold", ("arial", 1)), ("ArialMT", ("arial", 0)),
    ("Arial,BoldItalic", ("arial", 3)), ("Arial,Italic", ("arial", 2)), ("ABCDEF+Arial-ItalicMT", ("arial", 2)),
    ("CourierNewPSMT", ("courier", 0)), ("ArialNarrow", None), ("Tahoma", None),
])
def test_clasificar_fuentes(base, esperado):
    assert pf._clasificar(base) == esperado


def _pdf_con_fuente(base: str, widths: list[int] | None = None) -> pikepdf.Pdf:
    pdf = pikepdf.new()
    fuente = Dictionary(Type=Name.Font, Subtype=Name.TrueType, BaseFont=Name("/" + base),
                        Encoding=Name.WinAnsiEncoding, FirstChar=32, LastChar=32 + len(widths or [0]) - 1,
                        Widths=Array(widths or [278]))
    pagina = pdf.add_blank_page(page_size=(200, 100))
    pagina.Resources = Dictionary(Font=Dictionary(F1=pdf.make_indirect(fuente)))
    pagina.Contents = pdf.make_stream(b"BT /F1 12 Tf 10 50 Td (a) Tj ET")
    return pdf


def test_fuente_desconocida_no_se_toca():
    pdf = _pdf_con_fuente("Tahoma")
    assert pf._incrustar_fuentes(pdf) == 0
    assert "/FontDescriptor" not in pdf.pages[0].Resources.Font.F1


def test_incrusta_arial_si_hay_archivo():
    if pf._buscar("arial", 0) is None:
        pytest.skip("no hay un archivo Arial/Liberation Sans en este equipo")
    pdf = _pdf_con_fuente("ArialMT")
    assert pf._incrustar_fuentes(pdf) == 1
    d = pdf.pages[0].Resources.Font.F1.FontDescriptor
    assert len(d.FontFile2.read_bytes()) > 1000 and d.FontFile2.Length1 == len(d.FontFile2.read_bytes())
    assert str(d.FontName) == "/ArialMT"
    assert pf._incrustar_fuentes(pdf) == 0  # ya incrustada


def test_sin_archivo_deja_la_fuente_y_avisa(monkeypatch, caplog):
    monkeypatch.setattr(pf, "_buscar", lambda fam, estilo: None)
    pdf = _pdf_con_fuente("ArialMT")
    with caplog.at_level("WARNING", logger="legereocr.salidas.pdfa_fuentes"):
        assert pf._incrustar_fuentes(pdf) == 0
    assert "ArialMT" in caplog.text


@pytest.mark.slow
def test_verapdf_conforme_con_contenido_ajeno(tmp_path):
    """veraPDF (perfil 2B) sobre un PDF ajeno con Arial sin incrustar e imagen con Interpolate: se salta sin Java."""
    java, cp = os.environ.get("VERAPDF_JAVA"), os.environ.get("VERAPDF_CP")
    if not java or not cp or not Path(java).is_file():
        pytest.skip("veraPDF no disponible (VERAPDF_JAVA y VERAPDF_CP)")
    ruta_fuente = pf._buscar("arial", 0)
    if ruta_fuente is None:
        pytest.skip("no hay un archivo Arial/Liberation Sans en este equipo")
    ttlib = pytest.importorskip("fontTools.ttLib")
    ttf = ttlib.TTFont(str(ruta_fuente))
    cmap, hmtx, upm = ttf.getBestCmap(), ttf["hmtx"], ttf["head"].unitsPerEm
    ancho = [round(hmtx[cmap.get(c, ".notdef")][0] * 1000 / upm) for c in range(32, 127)]
    pdf = _pdf_con_fuente("ArialMT", ancho)
    pagina = pdf.pages[0]
    img = Stream(pdf, b"\xff" * 4)
    img.Type, img.Subtype, img.Width, img.Height = Name.XObject, Name.Image, 2, 2
    img.BitsPerComponent, img.ColorSpace, img.Interpolate = 8, Name.DeviceGray, True
    pagina.Resources.XObject = Dictionary(Im0=pdf.make_indirect(img))
    pagina.Contents = pdf.make_stream(b"BT /F1 12 Tf 10 50 Td (a) Tj ET q 20 0 0 20 10 10 cm /Im0 Do Q")
    from legereocr.salidas.pdf_buscable import _aplicar_pdfa
    _aplicar_pdfa(pdf)
    salida = tmp_path / "a.pdf"
    pdf.save(salida)
    p = subprocess.run([java, "-cp", str(Path(cp) / "*"), "org.verapdf.apps.GreenfieldCliWrapper", "--flavour", "2b", "--format", "text",
                        str(salida)], capture_output=True, text=True, timeout=300)
    assert p.stdout.startswith("PASS"), p.stdout + p.stderr


def test_formulario_que_se_contiene_a_si_mismo_no_recursa_sin_fin():
    """PDF hostil: un Form XObject con recursos DIRECTOS que se nombra a sí mismo."""
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(200, 200))
    forma = pdf.make_stream(b"/X0 Do")
    forma.Type, forma.Subtype, forma.BBox = pikepdf.Name.XObject, pikepdf.Name.Form, [0, 0, 200, 200]
    forma.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(X0=forma))
    pdf.pages[0].Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(X0=forma))
    from legereocr.salidas import pdfa_fuentes
    assert pdfa_fuentes.preparar_pdfa(pdf) == {"interpolate": 0, "fuentes": 0}

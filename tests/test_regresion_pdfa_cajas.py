"""PDF/A con cajas de página fuera de 3..14400 (ISO 19005-2 §6.1.13)."""
import io

import pikepdf
import pytest
from PIL import Image

from legereocr.salidas.pdf_buscable import pdf_buscable
from tests.test_regresion_salidas_pdf import _doc
from tests.test_pdf_buscable import hacer_linea, hacer_pagina


def _jpeg(tmp_path, px, dpi):
    buf = io.BytesIO()
    Image.new("RGB", (px, px), "white").save(buf, format="JPEG", dpi=(dpi, dpi))
    ruta = tmp_path / "i.jpg"
    ruta.write_bytes(buf.getvalue())
    return ruta


def _cajas_ok(pdf):
    for pag in pdf.pages:
        for clave in ("/MediaBox", "/CropBox", "/TrimBox", "/BleedBox", "/ArtBox"):
            if clave in pag.obj:
                c = [float(v) for v in pag.obj[clave]]
                uu = 1.0
                for lado in (c[2] - c[0], c[3] - c[1]):
                    if not 3.0 <= lado <= 14400.0:
                        return False
    return True


@pytest.mark.parametrize("px,dpi,pt", [(8, 300, 1.92), (3000, 10, 21600.0)])
def test_pdfa_cajas_dentro_de_rango(tmp_path, px, dpi, pt):
    origen = _jpeg(tmp_path, px, dpi)
    pag = hacer_pagina([hacer_linea([("a", 0, 8)], 0, 8)], px, px, dpi=dpi, ancho_pt=pt, alto_pt=pt)
    salida = tmp_path / "s.pdf"
    pdf_buscable(_doc([pag]), origen, salida, pdfa=True, indice=False)
    with pikepdf.open(salida) as pdf:
        assert _cajas_ok(pdf)
        uu = float(pdf.pages[0].obj.get("/UserUnit", 1.0))
        c = [float(v) for v in pdf.pages[0].obj.MediaBox]
        assert (c[2] - c[0]) * uu == pytest.approx(pt, rel=1e-3)  # tamaño físico conservado


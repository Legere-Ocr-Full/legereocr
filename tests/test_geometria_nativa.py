"""Geometría MEDIDA de la capa de texto nativa (ago 2026).

Una página nativa ya no sale con cajas ``(0,0,0,0)``: la ingesta extrae las
cajas de carácter de pdfium y las agrupa en líneas/palabras (pt visuales,
``/Rotate`` aplicado), y ``api._pagina_nativa`` las escala a píxeles del
render. El TEXTO es byte-idéntico al camino clásico (misma secuencia de
caracteres de pdfium); la geometría solo AÑADE. Con cajas reales, el mapa
(``layout_texto``), la capa relacional y las vistas hOCR/ALTO funcionan
también en PDFs nativos.
"""

import pytest

pikepdf = pytest.importorskip("pikepdf")

from legereocr import Legere  # noqa: E402
from legereocr.salidas._comun import pagina_con_geometria  # noqa: E402
from legereocr.salidas.layout_texto import layout_texto_pagina  # noqa: E402

# > 50 chars: capa de texto útil (contrato CHARS_TEXTO_NATIVO).
_RELLENO = ("El presente documento describe las obligaciones pactadas por "
            "las partes contratantes en la clausula correspondiente.")


def _pdf_nativo(ruta, contenidos, rotate=0, page_size=(612, 792)):
    """PDF nativo sintético: ``contenidos`` = [(x, y, texto), ...] por página."""
    with pikepdf.new() as pdf:
        pdf.add_blank_page(page_size=page_size)
        pagina = pdf.pages[0]
        if rotate:
            pagina.Rotate = rotate
        fuente = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
            BaseFont=pikepdf.Name.Helvetica,
            Encoding=pikepdf.Name.WinAnsiEncoding))
        pagina.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=fuente))
        ops = ["BT /F1 11 Tf"]
        cursor = (0.0, 0.0)
        for x, y, texto in contenidos:
            dx, dy = x - cursor[0], y - cursor[1]
            ops.append(f"{dx:.1f} {dy:.1f} Td ({texto}) Tj")
            cursor = (x, y)
        ops.append("ET")
        pagina.Contents = pdf.make_indirect(
            pikepdf.Stream(pdf, " ".join(ops).encode("cp1252")))
        pdf.save(ruta)
    return ruta


def _analizar(ruta, tmp_path):
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "sin_modelos", workers=1)
    return ocr.analizar(ruta)


def test_nativa_trae_cajas_y_palabras_medidas(tmp_path):
    ruta = _pdf_nativo(tmp_path / "n.pdf", [(72, 700, _RELLENO)])
    doc = _analizar(ruta, tmp_path)
    pagina = doc.paginas[0]
    assert pagina.origen_texto == "nativo"
    linea = pagina.lineas[0]
    esc = pagina.diagnostico["dpi_efectivo"] / 72.0
    # la línea arranca donde el Td la puso (72 pt desde la izquierda)
    assert linea.caja[0] / esc == pytest.approx(72, abs=3)
    # baseline 700 pt desde abajo en página de 792 → ~92 pt desde arriba
    assert linea.caja[1] / esc == pytest.approx(792 - 700 - 8, abs=6)
    assert linea.palabras, "cada palabra trae su caja"
    xs = [p.caja[0] for p in linea.palabras]
    assert xs == sorted(xs), "las palabras salen en orden de lectura X"
    # el texto de la línea reproduce la capa nativa (palabras + espacios)
    assert "obligaciones" in linea.texto
    assert all(p.confianza == 1.0 for p in linea.palabras)


def test_texto_identico_a_la_capa_nativa(tmp_path):
    """La geometría NO cambia ni un carácter: texto() == splitlines de pdfium."""
    import pypdfium2 as pdfium

    ruta = _pdf_nativo(tmp_path / "n.pdf", [(72, 700, _RELLENO),
                                            (72, 650, "Segunda linea con datos.")])
    doc = _analizar(ruta, tmp_path)
    pdf = pdfium.PdfDocument(str(ruta))
    tp = pdf[0].get_textpage()
    crudo = tp.get_text_bounded()
    tp.close(); pdf.close()
    esperado = "\n".join(ln for ln in crudo.splitlines() if ln.strip())
    obtenido = "\n".join(ln.texto for ln in doc.paginas[0].lineas)
    assert obtenido == esperado


@pytest.mark.parametrize("rotate,cuadrante", [
    (0, "arriba-izquierda"),
    (90, "arriba-derecha"),
    (180, "abajo-derecha"),
    (270, "abajo-izquierda"),
])
def test_rotacion_mapea_al_cuadrante_visual(tmp_path, rotate, cuadrante):
    """``/Rotate`` aplicado: un marcador en la esquina (72, 700) de la página
    SIN rotar aterriza en el cuadrante visual que la rotación le corresponde.
    El relleno (necesario para que la capa cuente como útil) va al centro."""
    mitad = len(_RELLENO) // 2
    ruta = _pdf_nativo(tmp_path / f"r{rotate}.pdf",
                       [(72, 700, "MARCAX"),
                        (150, 420, _RELLENO[:mitad]),
                        (150, 400, _RELLENO[mitad:])],
                       rotate=rotate)
    doc = _analizar(ruta, tmp_path)
    pagina = doc.paginas[0]
    linea = next(ln for ln in pagina.lineas if "MARCAX" in ln.texto)
    cx = (linea.caja[0] + linea.caja[2]) / 2.0
    cy = (linea.caja[1] + linea.caja[3]) / 2.0
    izquierda = cx < pagina.ancho / 2.0
    arriba = cy < pagina.alto / 2.0
    esperado = {
        "arriba-izquierda": (True, True),
        "arriba-derecha": (False, True),
        "abajo-derecha": (False, False),
        "abajo-izquierda": (True, False),
    }[cuadrante]
    assert (izquierda, arriba) == esperado
    # con 90/270 la página visual permuta ancho y alto
    if rotate in (90, 270):
        assert pagina.ancho > pagina.alto  # 792x612 apaisada


def test_mapa_espacial_de_nativa_conserva_columnas(tmp_path):
    """Dos textos en la misma línea física, lejos en X → el mapa los separa."""
    ruta = _pdf_nativo(tmp_path / "cols.pdf",
                       [(72, 700, _RELLENO),
                        (72, 640, "Etiqueta:"), (400, 640, "Valor12345")])
    doc = _analizar(ruta, tmp_path)
    mapa = layout_texto_pagina(doc.paginas[0])
    fila = next(ln for ln in mapa.splitlines() if "Etiqueta:" in ln)
    assert "Valor12345" in fila
    hueco = fila.index("Valor12345") - (fila.index("Etiqueta:") + len("Etiqueta:"))
    assert hueco >= 10, f"el mapa debe reflejar la distancia real (hueco={hueco})"


def test_pagina_con_geometria_y_hocr_emiten_cajas(tmp_path):
    from legereocr.salidas.hocr import hocr

    ruta = _pdf_nativo(tmp_path / "h.pdf", [(72, 700, _RELLENO)])
    doc = _analizar(ruta, tmp_path)
    assert pagina_con_geometria(doc.paginas[0])
    salida = hocr(doc)
    assert "bbox" in salida and "ocr_line" in salida


def test_nativa_sin_geometria_conserva_camino_clasico():
    """Una ``Pagina`` nativa con cajas (0,0,0,0) (documento viejo, JSON
    recargado) sigue saliendo como texto plano en todas las vistas."""
    from legereocr.salidas.markdown import markdown_pagina
    from legereocr.tipos import Linea, Pagina, Transformacion

    pagina = Pagina(indice=0, ancho=612, alto=792,
                    lineas=[Linea("Texto plano nativo.", (0.0, 0.0, 0.0, 0.0),
                                  1.0, [], orden=0)],
                    transformacion=Transformacion(), origen_texto="nativo")
    assert not pagina_con_geometria(pagina)
    assert layout_texto_pagina(pagina) == "Texto plano nativo."
    assert "Texto plano nativo." in markdown_pagina(pagina)

"""Tipografia estimada (negrita, cursiva, serif/sans) sobre paginas sinteticas con fuentes DejaVu de matplotlib."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from legereocr.salidas import tipografia as tp


def test_ancho_times_afm():
    # H 722 + e 444 + l 278 + l 278 + o 500
    assert tp.ancho_times("Hello") == 2222
    # la negrita y la cursiva tienen su propia tabla
    assert tp.ancho_times("Hello", negrita=True) != tp.ancho_times("Hello")
    assert tp.ancho_times("WAVE", cursiva=True) != tp.ancho_times("WAVE")
    # acentos del latin frecuente y caracteres sin tabla (ancho de la 'n')
    assert tp.ancho_times("é") == tp.ancho_times("e")
    assert tp.ancho_times("中") == 500


def test_base14_nombres():
    assert tp.base14("sans", False, False) == "Helvetica"
    assert tp.base14("sans", True, True) == "Helvetica-BoldOblique"
    assert tp.base14("serif", True, False) == "Times-Bold"
    assert tp.base14("serif", False, True) == "Times-Italic"
    assert tp.base14("mono", False, True) == "Courier-Oblique"


def _fuentes_dejavu():
    matplotlib = pytest.importorskip("matplotlib")
    d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    nombres = {"sans": ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf"],
               "serif": ["DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSerif-Italic.ttf"]}
    return {k: [str(d / n) for n in v] for k, v in nombres.items()}


class _Frag:
    def __init__(self, palabras, em, base):
        self.palabras, self.em, self.base = palabras, em, base
        self.negrita, self.cursiva = [], []


def _pagina(familia: str):
    """Doce renglones con una palabra en negrita en el tercero y una en cursiva en el quinto."""
    from PIL import Image, ImageDraw, ImageFont

    rutas = _fuentes_dejavu()[familia]
    px = 30
    fuentes = [ImageFont.truetype(r, px) for r in rutas]
    img = Image.new("L", (1400, 900), 255)
    d = ImageDraw.Draw(img)
    texto = "resultado analisis proyecto sistema proceso informe cantidad contrato servicio".split()
    frags, y = [], 70
    for r in range(12):
        x, palabras = 60, []
        for k, t in enumerate(texto[:8]):
            est = 1 if (r == 2 and k == 3) else 2 if (r == 4 and k == 5) else 0
            f = fuentes[est]
            d.text((x, y), t, font=f, fill=0, anchor="ls")
            bb = d.textbbox((x, y), t, font=f, anchor="ls")
            palabras.append((t, (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))))
            x += f.getlength(t) + f.getlength(" ")
        frags.append(_Frag(palabras, em=float(px), base=float(y)))
        y += 65
    a = np.array(img)
    return np.stack([a, a, a], axis=2), frags


@pytest.mark.parametrize("familia", ["sans", "serif"])
def test_marcar_negrita_y_cursiva_por_palabra(familia):
    imagen, frags = _pagina(familia)
    from legereocr.salidas.maqueta import _tinta

    medidor = tp.Medidor(imagen, _tinta(imagen), tam_ref=30.0)
    tp.marcar(frags, medidor)
    for r, f in enumerate(frags):
        esperado_n = [r == 2 and k == 3 for k in range(8)]
        esperado_c = [r == 4 and k == 5 for k in range(8)]
        assert f.negrita == esperado_n, (r, f.negrita)
        assert f.cursiva == esperado_c, (r, f.cursiva)


def test_marcar_sin_medidor_no_marca_nada():
    f = _Frag([("hola", (0, 0, 10, 10)), ("mundo", (12, 0, 40, 10))], 10.0, 10.0)
    tp.marcar([f], None)
    assert f.negrita == [False, False] and f.cursiva == [False, False]


def test_familia_de_serif_y_sans():
    imagen, frags = _pagina("serif")
    from legereocr.salidas.maqueta import _tinta

    b = _tinta(imagen)
    medidor = tp.Medidor(imagen, b, tam_ref=30.0)
    tp.marcar(frags, medidor)
    assert tp.familia_de(frags, medidor) == "serif"
    imagen, frags = _pagina("sans")
    b = _tinta(imagen)
    medidor = tp.Medidor(imagen, b, tam_ref=30.0)
    tp.marcar(frags, medidor)
    assert tp.familia_de(frags, medidor) == "sans"
    assert tp.familia_de(frags, medidor, mono=True) == "mono"
    assert tp.familia_de(frags, None) == "sans"


def test_pdf_transcrito_usa_times_negrita_y_cursiva(tmp_path):
    """Con imagen, una pagina serif sale en Times y sus palabras en negrita/cursiva en su fuente; sin imagen, Helvetica."""
    import pikepdf

    from legereocr.salidas import pdf_transcrito
    from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

    imagen, frags = _pagina("serif")
    lineas = []
    for f in frags:
        ps = [Palabra(texto=t, caja=caja, confianza=0.99) for t, caja in f.palabras]
        x0 = min(p.caja[0] for p in ps); y0 = min(p.caja[1] for p in ps)
        x1 = max(p.caja[2] for p in ps); y1 = max(p.caja[3] for p in ps)
        lineas.append(Linea(texto=" ".join(p.texto for p in ps), caja=(x0, y0, x1, y1), confianza=0.99, palabras=ps))
    pag = Pagina(indice=0, ancho=1400, alto=900, lineas=lineas, transformacion=Transformacion(),
                 diagnostico={"dpi_efectivo": 150.0})
    doc = Documento(paginas=[pag], ruta="sintetico", version_pipeline="test")
    con, sin = tmp_path / "a_estilos.pdf", tmp_path / "b_plano.pdf"
    pdf_transcrito(doc, con, imagenes={0: imagen}, indice=False)
    pdf_transcrito(doc, sin, indice=False)
    with pikepdf.open(str(con)) as p:
        base = {str(v.BaseFont) for v in p.pages[0].Resources.Font.values()}
    assert {"/Times-Roman", "/Times-Bold", "/Times-Italic"} <= base
    with pikepdf.open(str(sin)) as p:
        base = {str(v.BaseFont) for v in p.pages[0].Resources.Font.values()}
    assert not any(b.startswith("/Times") for b in base)

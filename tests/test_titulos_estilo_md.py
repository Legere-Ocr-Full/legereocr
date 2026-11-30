"""Títulos por estilo (negrita), antetítulos y falsos conocidos del Markdown, sin modelo."""

from legereocr.post.orden_red import Region
from legereocr.salidas.markdown import OpcionesMd, markdown_pagina
from legereocr.salidas.md_regiones import ConfigRegiones
from legereocr.tipos import Linea, Pagina, Palabra, Transformacion

CUERPO = "Texto del cuerpo que llena todo el ancho de la columna {}"


def _l(texto, x0, y0, x1, y1):
    ancho = (x1 - x0) / max(1, len(texto.split()))
    palabras = [Palabra(texto=w, caja=(x0 + i * ancho, y0, x0 + (i + 1) * ancho - 2, y1), confianza=0.99)
                for i, w in enumerate(texto.split())]
    return Linea(texto=texto, caja=(x0, y0, x1, y1), confianza=0.99, palabras=palabras)


def _clave(c):
    return tuple(round(float(v), 1) for v in c)


def _negrita(*lineas):
    return {_clave(p.caja): (True, False) for l in lineas for p in l.palabras}


def _pagina(lineas, regiones):
    for i, l in enumerate(lineas):
        l.orden = i
    p = Pagina(indice=0, ancho=600, alto=800, lineas=lineas, transformacion=Transformacion())
    p.regiones = regiones
    return p


def _cuerpo(y0, n=4):
    return [_l(CUERPO.format(i), 50, y0 + 14 * i, 300, y0 + 14 * i + 12) for i in range(n)]


def _con_cabecera(texto, **kw):
    cab = _l(texto, 50, 100, 50 + 11 * len(texto), 112)         # misma altura que el cuerpo: solo el estilo la distingue
    cuerpo = _cuerpo(130)
    regiones = [Region("text", 0.9, (40, 95, 300, 118), 1.0), Region("text", 0.9, (40, 125, 310, 190), 2.0)]
    return cab, _pagina([cab] + cuerpo, regiones)


def test_renglon_corto_en_negrita_sale_titulo_y_sin_negrita_no():
    cab, pagina = _con_cabecera("Reading Check")
    sin_estilo = ConfigRegiones(sub_aisladas=False, sub_antetitulo=0)
    assert "#" not in markdown_pagina(pagina, OpcionesMd(regiones=sin_estilo, estilos=None))
    con = markdown_pagina(pagina, OpcionesMd(regiones=sin_estilo, estilos=_negrita(cab)))
    assert con.split("\n\n")[0] == "# Reading Check"
    off = ConfigRegiones(sub_aisladas=False, sub_antetitulo=0, sub_estilo="off")
    assert "#" not in markdown_pagina(pagina, OpcionesMd(regiones=off, estilos=_negrita(cab)))


def test_cursiva_sola_no_cuenta_por_defecto():
    cab, pagina = _con_cabecera("Reading Check")
    cursiva = {_clave(p.caja): (False, True) for p in cab.palabras}
    cfg = ConfigRegiones(sub_aisladas=False, sub_antetitulo=0)
    assert "#" not in markdown_pagina(pagina, OpcionesMd(regiones=cfg, estilos=cursiva))
    cfg2 = ConfigRegiones(sub_aisladas=False, sub_antetitulo=0, sub_estilo_cursiva=True)
    assert markdown_pagina(pagina, OpcionesMd(regiones=cfg2, estilos=cursiva)).startswith("# Reading Check")


def test_continued_from_page_y_creditos_de_foto_no_son_titulo():
    for texto in ("Continued from page 14", "Continued on page B1", "THOMAS BOYD/AP", "By Camilo Fonseca", "GLOBE STAFF", "NOROVIRUS, Page B3"):
        cab, pagina = _con_cabecera(texto)
        assert "#" not in markdown_pagina(pagina, OpcionesMd(estilos=_negrita(cab))), texto
        assert "#" not in markdown_pagina(pagina, OpcionesMd()), texto


def test_primera_linea_en_negrita_de_una_region_larga_se_parte_del_cuerpo():
    cab = _l("Why Europe keeps winning", 50, 100, 200, 112)
    cuerpo = _cuerpo(114, 5)
    lineas = [cab] + cuerpo
    regiones = [Region("text", 0.9, (40, 95, 310, 190), 1.0)]
    pagina = _pagina(lineas, regiones)
    md = markdown_pagina(pagina, OpcionesMd(estilos=_negrita(cab)))
    partes = md.split("\n\n")
    assert partes[0] == "# Why Europe keeps winning"
    assert all("cuerpo" in p for p in partes[1:])
    texto = md.replace("\n", " ")
    for i in range(5):
        assert CUERPO.format(i) in texto


def test_cuerpo_entero_en_negrita_no_se_vuelve_titulo():
    cuerpo = _cuerpo(100, 5)
    pagina = _pagina(cuerpo, [Region("text", 0.9, (40, 95, 310, 180), 1.0)])
    assert "#" not in markdown_pagina(pagina, OpcionesMd(estilos=_negrita(*cuerpo)))


def test_antetitulo_encima_de_un_titulo_de_la_red_sale_titulo():
    kicker = _l("History books", 50, 100, 140, 112)
    titulo = _l("A long and winding road to nowhere", 50, 120, 300, 142)
    cuerpo = _cuerpo(150)
    regiones = [Region("text", 0.9, (40, 95, 160, 116), 1.0), Region("paragraph_title", 0.9, (40, 118, 310, 145), 2.0),
                Region("text", 0.9, (40, 148, 310, 210), 3.0)]
    pagina = _pagina([kicker, titulo] + cuerpo, regiones)
    md = markdown_pagina(pagina, OpcionesMd(regiones=ConfigRegiones(sub_antetitulo=3))).split("\n\n")   # opt-in
    assert md[0].lstrip("#").strip() == "History books" and md[0].startswith("#")
    assert md[1].startswith("#")
    apagado = markdown_pagina(pagina, OpcionesMd(regiones=ConfigRegiones(sub_antetitulo=0))).split("\n\n")
    assert not apagado[0].startswith("#")


def test_estilos_de_pagina_marca_la_negrita_sin_medir_la_cursiva():
    """``md_estilos`` ve la palabra en negrita de una página sintética (DejaVu) y, sin pedirla, no mide la cursiva."""
    import numpy as np
    import pytest
    from pathlib import Path

    PIL = pytest.importorskip("PIL.Image")
    matplotlib = pytest.importorskip("matplotlib")
    from PIL import Image, ImageDraw, ImageFont

    from legereocr.salidas.md_estilos import estilos_de_pagina

    d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    fuentes = [ImageFont.truetype(str(d / n), 30) for n in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf")]
    img = Image.new("L", (1400, 900), 255)
    dib = ImageDraw.Draw(img)
    texto = "resultado analisis proyecto sistema proceso informe cantidad contrato servicio".split()
    lineas, y = [], 70
    for r in range(12):
        x, palabras = 60, []
        for k, t in enumerate(texto[:8]):
            est = 1 if (r == 2 and k == 3) else 2 if (r == 4 and k == 5) else 0
            f = fuentes[est]
            dib.text((x, y), t, font=f, fill=0, anchor="ls")
            bb = dib.textbbox((x, y), t, font=f, anchor="ls")
            palabras.append(Palabra(texto=t, caja=(float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])), confianza=0.99))
            x += f.getlength(t) + f.getlength(" ")
        lineas.append(Linea(texto=" ".join(texto[:8]), caja=(60.0, float(y - 30), float(x), float(y + 8)), confianza=0.99, palabras=palabras))
        y += 65
    a = np.array(img)
    imagen = np.stack([a, a, a], axis=2)
    pagina = Pagina(indice=0, ancho=1400, alto=900, lineas=lineas, transformacion=Transformacion())
    est = estilos_de_pagina(pagina, imagen)
    assert est == {_clave(lineas[2].palabras[3].caja): (True, False)}
    completo = estilos_de_pagina(pagina, imagen, cursiva=True)
    assert completo[_clave(lineas[4].palabras[5].caja)] == (False, True)


def test_estilos_por_pagina_solo_aplican_a_su_pagina():
    cab, pagina = _con_cabecera("Reading Check")
    est = {7: _negrita(cab)}                       # otra página: no hay estilos para esta (indice 0)
    assert "#" not in markdown_pagina(pagina, OpcionesMd(regiones=ConfigRegiones(sub_aisladas=False, sub_antetitulo=0), estilos=est))
    est = {0: _negrita(cab)}
    assert markdown_pagina(pagina, OpcionesMd(regiones=ConfigRegiones(sub_aisladas=False, sub_antetitulo=0), estilos=est)).startswith("# Reading Check")


def test_numeracion_consecutiva_y_vinetas_salen_como_listas_apretadas():
    from legereocr.salidas.markdown import _juntar_listas

    piezas = ["Intro", "1. uno", "2. dos", "3. tres", "Texto", "5. otro", "• a", "• b", "7. x", "9. y"]
    assert _juntar_listas(piezas, "todo") == ["Intro", "1. uno\n2. dos\n3. tres", "Texto", "5. otro", "- a\n- b", "7. x", "9. y"]
    assert _juntar_listas(piezas, "num") == ["Intro", "1. uno\n2. dos\n3. tres", "Texto", "5. otro", "• a", "• b", "7. x", "9. y"]
    assert _juntar_listas(piezas, "vin")[1:4] == ["1. uno", "2. dos", "3. tres"]
    assert _juntar_listas(piezas, "vin")[6] == "- a\n- b"


def test_listas_apretadas_se_renderizan_como_una_sola_lista():
    from markdown_it import MarkdownIt

    cuerpo = [_l(f"{i}. Texto del cuerpo que llena todo el ancho de la columna", 50, 100 + 14 * i, 300, 112 + 14 * i) for i in (1, 2, 3)]
    pagina = _pagina(cuerpo, [Region("text", 0.9, (40, 100 + 14 * (i - 1) - 4, 310, 116 + 14 * i), float(i)) for i in (1, 2, 3)])
    md = markdown_pagina(pagina, OpcionesMd(listas="todo"))   # opt-in
    assert md.count("\n\n") == 0 and md.count("\n") == 2
    assert MarkdownIt("commonmark").render(md).count("<ol") == 1
    assert markdown_pagina(pagina, OpcionesMd(listas="off")).count("\n\n") == 2


def test_columna_de_items_no_son_titulos():
    from legereocr.salidas.md_regiones import Bloque, _renglones_en_lista

    def blq(y, x=356):
        l = Linea(texto="Item", caja=(x, y, x + 150, y + 24), palabras=[], confianza=0.9)
        return Bloque(tipo="parrafo", caja=l.caja, lineas=[l])

    cfg = ConfigRegiones()
    seguidos = [blq(1800 + 40 * i, 356 + (i % 2)) for i in range(5)]
    assert len(_renglones_en_lista(seguidos, cfg)) == 5
    separados = [blq(1800 + 300 * i) for i in range(5)]
    assert not _renglones_en_lista(separados, cfg)

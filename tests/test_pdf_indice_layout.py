"""Índice del PDF con las regiones de layout (``indice_layout``), sin modelos: páginas sintéticas con ``regiones``."""
import logging
from types import SimpleNamespace

import pikepdf

from legereocr.api import Legere
from legereocr.post.orden_red import Region
from legereocr.salidas.indice_pdf import (aplicar_indice, layout_indice_activo, titulos_del_documento)
from legereocr.tipos import Linea, Pagina, Palabra, Transformacion

ANCHO, ALTO, H = 1240, 1754, 24


def _linea(texto, y0, x1=900):
    caja = (120, y0, x1, y0 + H)
    return Linea(texto=texto, caja=caja, confianza=0.95, palabras=[Palabra(texto=texto.split()[0], caja=caja, confianza=0.95)])


def _pagina(indice, titulo, con_regiones):
    """Título del MISMO tamaño que el cuerpo y pegado a él: la geometría lo funde con el párrafo."""
    lineas = [_linea(titulo, 200, 120 + 22 * len(titulo))]
    lineas += [_linea("texto de cuerpo sintetico de la pagina " * 2, 200 + (k + 1) * (H + 2)) for k in range(4)]
    p = Pagina(indice=indice, ancho=ANCHO, alto=ALTO, lineas=lineas, transformacion=Transformacion(),
               diagnostico={"dpi_efectivo": 150, "ancho_pt": 595.0, "alto_pt": 842.0})
    if con_regiones:
        p.regiones = [Region("paragraph_title", 0.9, (110, 195, 120 + 22 * len(titulo) + 10, 200 + H + 2), 1.0),
                      Region("text", 0.9, (110, 200 + H + 3, 910, 200 + 5 * (H + 2) + 5), 2.0)]
    return p


def test_con_regiones_el_indice_halla_el_titulo_que_la_geometria_funde():
    sin = titulos_del_documento([_pagina(0, "Capitulo primero", False), _pagina(1, "Capitulo segundo", False)])
    con = titulos_del_documento([_pagina(0, "Capitulo primero", True), _pagina(1, "Capitulo segundo", True)])
    assert [t.texto for t in sin] == []
    assert [(t.pagina, t.texto) for t in con] == [(0, "Capitulo primero"), (1, "Capitulo segundo")]


def test_pdf_valido_y_marcador_en_su_pagina(tmp_path):
    pdf = pikepdf.new()
    for _ in range(2):
        pdf.add_blank_page(page_size=(595.0, 842.0))
    paginas = [_pagina(0, "Capitulo primero", True), _pagina(1, "Capitulo segundo", True)]
    resumen = aplicar_indice(pdf, paginas)
    ruta = tmp_path / "o.pdf"
    pdf.save(ruta)
    assert resumen["marcadores"] == 2
    with pikepdf.open(ruta) as leido, leido.open_outline() as esquema:
        destinos = [(str(it.title), leido.pages.index(pikepdf.Page(it.destination[0]))) for it in esquema.root]
    assert destinos == [("Capitulo primero", 0), ("Capitulo segundo", 1)]


def test_apagado_por_defecto_y_se_enciende_por_parametro_o_entorno(monkeypatch):
    monkeypatch.delenv("LEGERE_PDF_INDICE_LAYOUT", raising=False)
    assert layout_indice_activo() is False
    assert layout_indice_activo(True) is True
    monkeypatch.setenv("LEGERE_PDF_INDICE_LAYOUT", "1")
    assert layout_indice_activo() is True
    assert layout_indice_activo(False) is False


def test_sin_modelos_de_layout_avisa_y_no_lanza(tmp_path, caplog):
    falso = SimpleNamespace(_modelos_dir=tmp_path, _perfil=None)
    with caplog.at_level(logging.WARNING, logger="legereocr.api"):
        assert Legere._layout_para_indice(falso, True, None) is False
    assert any("layout" in r.getMessage() for r in caplog.records)


def test_sin_pedirlo_no_toca_nada(tmp_path):
    falso = SimpleNamespace(_modelos_dir=tmp_path, _perfil=None)
    assert Legere._layout_para_indice(falso, None, None) is False
    assert Legere._layout_para_indice(falso, True, False) is False     # índice apagado


def test_con_layout_el_nivel_del_indice_sale_del_ancho_como_en_el_markdown():
    """Dos títulos de la misma altura de caja pero de letra de distinto tamaño (ancho por letra) son dos niveles."""
    def pag(indice):
        lineas = [_linea("Capitulo grande", 200, 120 + 15 * 36),            # 15 letras, 36 px de avance
                  _linea("Seccion menor aqui", 260, 120 + 18 * 26)]          # 18 letras, 26 px de avance
        lineas += [_linea("texto de cuerpo sintetico de la pagina " * 2, 320 + k * (H + 2)) for k in range(6)]
        p = Pagina(indice=indice, ancho=ANCHO, alto=ALTO, lineas=lineas, transformacion=Transformacion(),
                   diagnostico={"dpi_efectivo": 150, "ancho_pt": 595.0, "alto_pt": 842.0})
        p.regiones = [Region("paragraph_title", 0.9, (110, 195, 700, 200 + H + 2), 1.0),
                      Region("paragraph_title", 0.9, (110, 255, 700, 260 + H + 2), 2.0),
                      Region("text", 0.9, (110, 315, 910, 320 + 6 * (H + 2)), 3.0)]
        return p

    titulos = titulos_del_documento([pag(0), pag(1)])
    niveles = {t.texto: t.nivel for t in titulos}
    assert niveles["Capitulo grande"] < niveles["Seccion menor aqui"]

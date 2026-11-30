"""Auditoría de seguridad: salidas y confidencialidad. Cada ataque lleva su prueba de uso legítimo.

- Markdown: una barra invertida del documento anulaba el escape de ``[`` (enlace vivo, ``javascript:``).
- CSV: Excel con separador de lista «;» (es-CO) parte el campo en cada «;» y cada salto: la fórmula que sigue a
  uno de esos cortes se evaluaba (reproducido con LibreOffice, separador 59 y «evaluar fórmulas»).
- PDF cifrado: el PDF buscable reabría el origen sin la contraseña (``PasswordError``) y, al guardar, pikepdf
  quitaba el cifrado: la salida de un documento protegido salía en claro.
Todo sintético.
"""
from __future__ import annotations

import csv
import html
import io
import re

import numpy as np
import pikepdf
import pytest
from pikepdf import Encryption, Permissions

from legereocr.salidas.markdown import markdown_pagina
from legereocr.salidas.pdf_buscable import cifrado_del_origen, pdf_buscable
from legereocr.salidas.pdf_transcrito import pdf_transcrito
from legereocr.tablas import Celda, Tabla
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

md_it = pytest.importorskip("markdown_it", reason="markdown-it-py no instalado (render real)")


def _linea(texto, y=100.0):
    caja = (50.0, y, 900.0, y + 30.0)
    return Linea(texto=texto, caja=caja, confianza=0.95, palabras=[Palabra(texto=texto, caja=caja, confianza=0.95)])


def _pagina(textos, origen="ocr", ancho=1000, alto=1400):
    return Pagina(indice=0, ancho=ancho, alto=alto, lineas=[_linea(t, 100.0 + 60 * i) for i, t in enumerate(textos)],
                  transformacion=Transformacion(), origen_texto=origen)


def _render_laxo(fuente: str) -> str:
    """HTML de un renderizador que NO filtra esquemas (marked/Python-Markdown por defecto), con HTML crudo."""
    md = md_it.MarkdownIt("commonmark", {"html": True}).enable("table")
    md.validateLink = lambda url: True
    return md.render(fuente)


def _texto_visible(html_render: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", html_render)).strip()


# ----------------------------------------------------------------- Markdown

_BARRA = ["\\[pulsa](javascript:alert(1))", "\\[banco](https://evil.example/phish)",
          "\\\\[doble](javascript:alert(2))", "!\\[t](https://evil.example/track.png)",
          "\\<img src=x onerror=alert(1)>"]


@pytest.mark.parametrize("payload", _BARRA)
def test_markdown_barra_invertida_no_reactiva_enlace(payload):
    render = _render_laxo(markdown_pagina(_pagina(["Nota:", payload])))
    assert "<a " not in render and "<img" not in render, render


@pytest.mark.parametrize("texto", ["C:\\Users\\ana\\informe.pdf", "a \\ b", "\\[nota al pie]", "x\\<y", "fin\\"])
def test_markdown_barra_invertida_legitima_se_ve_igual(texto):
    assert _texto_visible(_render_laxo(markdown_pagina(_pagina([texto])))) == texto


def _tabla(registros):
    return Tabla(region=(0, 0, 100, 100), confianza_region=0.9, n_filas=len(registros) + 1, n_columnas=2,
                 celdas=[Celda(0, 0, 1, 1, (0, 0, 50, 10), "A", 0.9, 0.9, 0.9, True),
                         Celda(0, 1, 1, 1, (50, 0, 100, 10), "B", 0.9, 0.9, 0.9, True)],
                 encabezados=["A", "B"], registros=registros)


def test_tabla_markdown_barra_invertida_no_reactiva_enlace():
    render = _render_laxo(_tabla([{"A": "\\[l](javascript:alert(3))", "B": "\\\\[m](https://evil.example)"}])
                          .markdown())
    assert "<a " not in render


def test_tabla_markdown_barra_y_tubo_legitimos_en_su_celda():
    render = _render_laxo(_tabla([{"A": "x\\|y", "B": "C:\\dir"}]).markdown())
    filas = render.split("<tr>")[2:]
    assert [f.count("<td") for f in filas] == [2]
    assert _texto_visible(filas[0]).split() == ["x\\|y", "C:\\dir"]


def test_markdown_celda_generica_barra_y_tubo():
    from legereocr.salidas.markdown import _tabla_markdown
    md = _tabla_markdown({"encabezados": ["A", "B"], "registros": [{"A": "x\\|y", "B": "\\[z](javascript:1)"}]})
    render = _render_laxo(md)
    assert "<a " not in render and [f.count("<td") for f in render.split("<tr>")[2:]] == [2]


# ----------------------------------------------------------------- CSV

_DISPARADORES = ("=", "+", "-", "@")


def _campos_excel_punto_y_coma(texto_csv: str) -> list[str]:
    """Campos como los ve Excel/LibreOffice con separador «;»: corta en cada «;» y cada salto, y las comillas de
    la coma ya no agrupan (comportamiento medido con LibreOffice, separador 59)."""
    return [seg for linea in re.split(r"\r\n|\r|\n", texto_csv) for seg in linea.split(";")]


def test_csv_formula_tras_punto_y_coma_o_salto_no_inicia_celda():
    t = Tabla(region=(0, 0, 1, 1), confianza_region=1, n_filas=2, n_columnas=3, celdas=[],
              encabezados=["A", "B", "C"],
              registros=[{"A": "x;=2+2", "B": "a\n=4+4", "C": "z;@SUM(1)"},
                         {"A": "p;+1", "B": "r\r-1", "C": "s;=HYPERLINK(\"https://evil.example\")"}])
    campos = _campos_excel_punto_y_coma(t.csv())
    assert not [c for c in campos if c.startswith(_DISPARADORES)], campos


def test_csv_punto_y_coma_legitimo_intacto():
    valores = {"A": "a; b", "B": "1;2;3", "C": "precio -5 ; total 10"}
    t = Tabla(region=(0, 0, 1, 1), confianza_region=1, n_filas=2, n_columnas=3, celdas=[],
              encabezados=["A", "B", "C"], registros=[valores, {"A": "=1+1", "B": "x;=1", "C": "y"}])
    filas = list(csv.reader(io.StringIO(t.csv())))
    assert filas[1] == list(valores.values())
    assert filas[2] == ["'=1+1", "x;'=1", "y"]                    # el valor sigue legible tras el prefijo
    assert t.registros[1]["B"] == "x;=1"                           # el JSON no cambia
    assert list(csv.reader(io.StringIO(t.csv(sanear_formulas=False))))[2] == ["=1+1", "x;=1", "y"]


# ----------------------------------------------------------------- PDF cifrado

def _origen_pdf(ruta, cifrado: Encryption | None):
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(612, 792))
    pdf.pages[0].obj.Contents = pdf.make_stream(b"0 0 0 rg 100 600 200 20 re f")
    pdf.save(ruta, encryption=cifrado or False)


def _doc(origen):
    linea = Linea(texto="hola", caja=(100.0, 100.0, 400.0, 140.0), confianza=0.9,
                  palabras=[Palabra(texto="hola", caja=(100.0, 100.0, 400.0, 140.0), confianza=0.9)])
    pagina = Pagina(indice=0, ancho=612, alto=792, lineas=[linea], transformacion=Transformacion(),
                    origen_texto="ocr")
    return Documento(paginas=[pagina], ruta=str(origen), version_pipeline="0.0-test")


def _abre(ruta, clave):
    """None si la clave no abre; si abre, (cifrado, es_propietario, puede_extraer)."""
    try:
        with pikepdf.open(ruta, password=clave) as pdf:
            return pdf.is_encrypted, pdf.owner_password_matched, pdf.allow.extract
    except pikepdf.PasswordError:
        return None


@pytest.fixture
def cifrado(tmp_path):
    ruta = tmp_path / "cifrado.pdf"
    _origen_pdf(ruta, Encryption(owner="dueno-a3", user="clave-a3", R=6))
    return ruta


def test_pdf_buscable_fiel_conserva_el_cifrado_del_origen(cifrado, tmp_path):
    salida = tmp_path / "fiel.pdf"
    pdf_buscable(_doc(cifrado), cifrado, salida, password="clave-a3")
    assert _abre(salida, "") is None                               # no sale en claro
    assert _abre(salida, "clave-a3")[:2] == (True, False)
    assert _abre(salida, "dueno-a3")[:2] == (True, True)           # mismas contraseñas que el origen


def test_pdf_buscable_presentable_y_transcrito_salen_cifrados(cifrado, tmp_path):
    imagen = np.full((792, 612, 3), 255, np.uint8)
    pres, trans = tmp_path / "pres.pdf", tmp_path / "trans.pdf"
    pdf_buscable(_doc(cifrado), cifrado, pres, modo="presentable", imagenes={0: imagen}, password="clave-a3")
    pdf_transcrito(_doc(cifrado), trans, cifrado=cifrado_del_origen(cifrado, "clave-a3"))
    for salida in (pres, trans):
        assert _abre(salida, "") is None
        assert _abre(salida, "clave-a3")[0] is True
        assert _abre(salida, "dueno-a3") is None                   # propietario aleatorio: nadie levanta permisos


def test_pdf_cifrado_solo_permisos_conserva_permisos(tmp_path):
    origen = tmp_path / "permisos.pdf"
    _origen_pdf(origen, Encryption(owner="dueno-a3", user="", R=4, allow=Permissions(extract=False)))
    imagen = np.full((792, 612, 3), 255, np.uint8)
    for modo, kw in (("fiel", {}), ("presentable", {"imagenes": {0: imagen}})):
        salida = tmp_path / f"{modo}.pdf"
        pdf_buscable(_doc(origen), origen, salida, modo=modo, **kw)
        assert _abre(salida, "") == (True, False, False), modo     # abre sin clave, sigue sin permiso de extraer


def test_pdf_cifrado_descifrar_explicito_y_pdfa_rechazado(cifrado, tmp_path):
    salida = tmp_path / "claro.pdf"
    pdf_buscable(_doc(cifrado), cifrado, salida, password="clave-a3", conservar_cifrado=False)
    assert _abre(salida, "")[0] is False
    with pytest.raises(ValueError, match="PDF/A no admite cifrado"):
        pdf_buscable(_doc(cifrado), cifrado, tmp_path / "a.pdf", password="clave-a3", pdfa=True)
    pdf_buscable(_doc(cifrado), cifrado, tmp_path / "a.pdf", password="clave-a3", pdfa=True, conservar_cifrado=False)


def test_pdf_sin_cifrar_sigue_sin_cifrar(tmp_path):
    origen = tmp_path / "plano.pdf"
    _origen_pdf(origen, None)
    imagen = np.full((792, 612, 3), 255, np.uint8)
    assert cifrado_del_origen(origen, None) is None
    pdf_buscable(_doc(origen), origen, tmp_path / "f.pdf")
    pdf_buscable(_doc(origen), origen, tmp_path / "p.pdf", modo="presentable", imagenes={0: imagen}, pdfa=True)
    assert _abre(tmp_path / "f.pdf", "")[0] is False and _abre(tmp_path / "p.pdf", "")[0] is False


def test_cli_descifrar_solo_si_se_pide():
    from legereocr.cli import _kw_descifrar, construir_parser
    assert _kw_descifrar(construir_parser().parse_args(["pdf", "x.pdf", "--password", "k"])) == {}
    assert _kw_descifrar(construir_parser().parse_args(["pdf", "x.pdf", "--descifrar"])) == {"conservar_cifrado": False}


# ----------------------------------------------------------------- registros sin texto del documento

def test_pdf_buscable_no_registra_el_texto_omitido(tmp_path, caplog):
    origen = tmp_path / "plano.pdf"
    _origen_pdf(origen, None)
    doc = _doc(origen)
    linea = doc.paginas[0].lineas[0]
    linea.palabras = [Palabra(texto="DatoPersonal\U0001F600", caja=linea.caja, confianza=0.9),
                      Palabra(texto="NoFinito", caja=(float("nan"), 0.0, 1.0, 1.0), confianza=0.9)]
    with caplog.at_level("WARNING", logger="legereocr"):
        pdf_buscable(doc, origen, tmp_path / "f.pdf")
    avisos = [r.getMessage() for r in caplog.records if "omitida" in r.getMessage()]
    assert len(avisos) == 2                                        # el aviso sigue, con la longitud
    assert not any("DatoPersonal" in a or "NoFinito" in a for a in avisos), avisos

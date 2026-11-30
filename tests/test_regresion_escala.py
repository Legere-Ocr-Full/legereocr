"""Escala: documentos largos y PDF con estructuras enormes (todo sintético)."""

import itertools

import pikepdf
import pytest
from pikepdf import Array, Dictionary, Name

from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion


def _documento(n_paginas: int, n_lineas: int = 3) -> Documento:
    paginas = []
    for i in range(n_paginas):
        lineas = []
        for k in range(n_lineas):
            y = 100 + k * 30
            pal = [Palabra(f"palabra{j}", (100 + j * 90, y, 180 + j * 90, y + 20), 0.95) for j in range(4)]
            lineas.append(Linea(" ".join(p.texto for p in pal), (100, y, 460, y + 20), 0.95, pal, orden=k))
        paginas.append(Pagina(i, 1200, 1800, lineas, Transformacion()))
    return Documento(paginas, "x.png", "t")


def test_word_no_relista_el_cuerpo_por_pagina(tmp_path, monkeypatch):
    """Word recorría TODO el cuerpo (y todos los párrafos) en cada página: 2000 páginas costaban cuadrático."""
    pytest.importorskip("docx")
    from legereocr.salidas import word

    llamadas = []
    original = word._hijos_cuerpo
    monkeypatch.setattr(word, "_hijos_cuerpo", lambda d: llamadas.append(1) or original(d))
    word.documento_a_word(_documento(8), tmp_path / "o.docx")
    assert (tmp_path / "o.docx").stat().st_size > 0
    assert len(llamadas) == 0


def test_word_ayudantes_de_cuerpo_equivalen_a_los_originales():
    pytest.importorskip("docx")
    from docx import Document as D

    from legereocr.salidas import word

    d = D()
    assert word._n_hijos_cuerpo(d) == len(word._hijos_cuerpo(d))
    d.add_paragraph("a")
    d.add_table(1, 1)
    p = d.add_paragraph("ultimo")
    assert word._n_hijos_cuerpo(d) == len(word._hijos_cuerpo(d)) == 3
    assert word._ultimo_parrafo(d)._p is d.paragraphs[-1]._p is p._p


class _Lista:
    """Un /Fields enorme: cuenta cuántos elementos se piden."""

    def __init__(self, n):
        self.n, self.pedidos = n, 0

    def __iter__(self):
        for _ in range(self.n):
            self.pedidos += 1
            yield object()

    def __len__(self):
        return self.n


class _Dic(dict):
    pass


def test_firmas_no_materializa_un_fields_enorme():
    """``list(campos)[:tope]`` armaba la lista entera antes de recortar: el tope de nodos no acotaba la memoria."""
    from legereocr.ingesta import firmas

    campos = _Lista(1_000_000)
    acro = _Dic()
    acro["/Fields"] = campos
    raiz = _Dic()
    raiz["/AcroForm"] = acro
    firmas._campos_firma(raiz)
    assert campos.pedidos <= firmas.MAX_NODOS_CAMPOS + 1


def test_firmas_con_fields_grande_real(tmp_path):
    from legereocr.ingesta.firmas import detectar_firmas

    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page()
    campo = pdf.make_indirect(Dictionary(FT=Name.Sig, T="a"))
    pdf.Root.AcroForm = Dictionary(Fields=Array([campo] * 20000))
    pdf.save(tmp_path / "f.pdf")
    r = detectar_firmas(tmp_path / "f.pdf")
    assert not r.get("error")
    assert r["campos_firma_vacios"] == 1


def test_excel_texto_mas_largo_que_una_hoja_continua_en_otra(tmp_path, monkeypatch):
    """Más de 1 048 575 renglones de texto lanzaban ValueError de openpyxl y se perdía el libro entero."""
    openpyxl = pytest.importorskip("openpyxl")
    from legereocr.salidas import excel

    monkeypatch.setattr(excel, "MAX_FILAS_HOJA", 6)          # 5 filas de datos por hoja
    doc = _documento(4, n_lineas=3)                          # 12 renglones
    excel.documento_a_excel(doc, tmp_path / "o.xlsx")
    wb = openpyxl.load_workbook(tmp_path / "o.xlsx")
    assert {"Texto", "Texto 2", "Texto 3"} <= set(wb.sheetnames)
    total = sum(ws.max_row - 1 for n, ws in ((n, wb[n]) for n in wb.sheetnames) if n.startswith("Texto"))
    assert total == 12
    assert itertools.islice(wb["Texto 2"].iter_rows(values_only=True), 1).__next__()[:2] == ("Página", "Texto")

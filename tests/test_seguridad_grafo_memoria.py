"""El veredicto «grafo hostil» de un /Resources recorrido ENTERO se memoriza por documento.

Antes del arreglo cada página volvía a recorrer el mismo diccionario directo (heredado del árbol) hasta el tope de
objetos (1-2.2 s/pág con 3-5 MB). Topes bajados por monkeypatch para que el PDF sea chico.
"""
from __future__ import annotations

import pikepdf
import pytest
from pikepdf import Dictionary, Name

from legereocr import limites
from legereocr.ingesta import pdf


def _pdf_heredado(ruta, entradas: int, paginas: int, anotaciones: bool = False):
    with pikepdf.new() as doc:
        imagen = doc.make_stream(b"\x00", Type=Name.XObject, Subtype=Name.Image, Width=1, Height=1,
                                 ColorSpace=Name.DeviceGray, BitsPerComponent=8)
        for _ in range(paginas):
            doc.add_blank_page(page_size=(612, 792))
        for pagina in doc.pages:
            if "/Resources" in pagina.obj:
                del pagina.obj["/Resources"]
            pagina.obj.Contents = doc.make_stream(b"q /G1 gs /G2 gs /G3 gs Q 0.2 g 72 72 100 100 re f\n")
            if anotaciones:
                pagina.obj.Annots = pikepdf.Array([doc.make_indirect(Dictionary(Type=Name.Annot,
                                                                                Subtype=Name.Square,
                                                                                Rect=[0, 0, 10, 10]))])
        # diccionario DIRECTO en el nodo raíz del árbol: todas las páginas lo heredan
        doc.Root.Pages.Resources = Dictionary(XObject=Dictionary({f"/I{k}": imagen for k in range(entradas)}))
        doc.save(ruta)
    return ruta


@pytest.fixture
def topes(monkeypatch):
    monkeypatch.setattr(pdf, "_MAX_OBJETOS_RECURSOS", 300)
    monkeypatch.setattr(pdf, "_MAX_ENTRADAS_PODA", 50)      # no cabe en la poda de QPDF
    monkeypatch.setattr(pdf, "_MAX_NOMBRES_PODA", 2)        # ni en la poda por nombres: se recorre entero
    recorridos = []
    original = pdf._pixeles_grafo
    monkeypatch.setattr(pdf, "_pixeles_grafo", lambda *a, **k: recorridos.append(1) or original(*a, **k))
    return recorridos


@pytest.mark.parametrize("anotaciones", [False, True])
def test_veredicto_hostil_de_un_resources_heredado_se_mide_una_vez(tmp_path, topes, anotaciones):
    ruta = _pdf_heredado(tmp_path / "h.pdf", entradas=400, paginas=6, anotaciones=anotaciones)
    paginas = list(pdf.iterar_paginas_pdf(ruta, dpi=30))
    assert len(paginas) == 6
    for p in paginas:
        with pytest.raises(limites.SeguridadError, match="objetos de recursos"):
            p.imagen
    assert len(topes) == 1                               # antes: 6 recorridos de 400 entradas


def test_bajo_el_tope_no_se_memoriza_y_cuenta_igual(tmp_path, topes):
    ruta = _pdf_heredado(tmp_path / "b.pdf", entradas=200, paginas=3)
    paginas = list(pdf.iterar_paginas_pdf(ruta, dpi=30))
    assert all(p.imagen is not None for p in paginas)
    assert len(topes) == 3                               # sin veredicto hostil: cada página se mide
    for indice in range(3):
        assert pdf._pixeles_fuera_de_pdfium(ruta, indice) >= 0


def test_clave_de_categorias_indirectas_y_pagina_propia():
    with pikepdf.new() as doc:
        doc.add_blank_page()
        doc.add_blank_page()
        fuentes = doc.make_indirect(Dictionary())
        a, b = (p.obj for p in doc.pages)
        a.Resources = Dictionary(Font=fuentes)
        b.Resources = Dictionary(Font=fuentes)
        assert pdf._clave_grafo(a, a.Resources) == pdf._clave_grafo(b, b.Resources) is not None
        b.Resources = Dictionary(Font=Dictionary())          # categoría directa: propia de la página
        assert pdf._clave_grafo(b, b.Resources) is None

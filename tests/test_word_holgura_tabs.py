"""Un renglón con tabuladores en una celda no se parte en el borde: holgura a la derecha (``w:ind`` negativo)."""
from __future__ import annotations

import pytest

pytest.importorskip("docx")

from docx import Document  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402

from legereocr.salidas import word as W  # noqa: E402
from legereocr.salidas.maqueta import Parrafo, Renglon, Tramo  # noqa: E402


def _derecha_pt(p: Parrafo, ancho_celda: float, celda: bool = True) -> float:
    doc = Document()
    cont = doc.add_table(rows=1, cols=1).cell(0, 0) if celda else doc
    W._escribir_parrafo(W._Destino(cont, celda), p, False, ancho_celda if celda else 0.0)
    ind = cont.paragraphs[0]._p.pPr.find(qn("w:ind"))
    return int(ind.get(qn("w:right"))) / 20.0


def _parrafo(der=0.0):
    return Parrafo(renglones=[Renglon([Tramo("uno", 8.0), Tramo("\t", 8.0), Tramo("dos mas", 8.0)])],
                   sangria_der=der, tabuladores=[(60.0, "izq")])


def test_el_ultimo_trozo_que_se_pasa_del_ancho_abre_holgura():
    der = _derecha_pt(_parrafo(), 70.0)
    assert -W._HOLGURA_TABS_MAX_PT <= der < 0


def test_si_cabe_la_sangria_derecha_no_cambia():
    assert _derecha_pt(_parrafo(der=5.0), 200.0) == pytest.approx(5.0)


def test_fuera_de_celda_no_hay_holgura():
    assert _derecha_pt(_parrafo(), 70.0, celda=False) == pytest.approx(0.0)

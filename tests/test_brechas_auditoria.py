"""Brechas de la auditoría de promesas (P04, C05, T06). Sintético y sin modelos."""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from types import SimpleNamespace

from legereocr import cli
from legereocr.salidas import tablas_doc
from legereocr.salidas.markdown import markdown_pagina
from legereocr.tipos import Campo, Linea, Pagina, Transformacion

RAIZ = Path(__file__).resolve().parents[1]


def _ayuda(parser: argparse.ArgumentParser, nombre: str) -> str:
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return re.sub(r"\s+", " ", sub.choices[nombre].description)


# ---- P04: la librería no está atada a un idioma ----

def test_p04_descripcion_y_ayuda_no_atan_el_idioma():
    pyproject = (RAIZ / "pyproject.toml").read_text(encoding="utf-8")
    descripcion = re.search(r'^description\s*=\s*"([^"]+)"', pyproject, re.M).group(1)
    assert "español" not in descripcion.lower()
    ayuda = re.sub(r"\s+", " ", cli.construir_parser().description)
    assert "Spanish first" not in ayuda and "multilingual" in ayuda


# ---- C05: ayuda de tablas/excel al día + excel no duplica los pares etiqueta/valor ----

def _parser():
    return cli.construir_parser()


def test_c05_ayuda_de_tablas_y_excel_nombra_consenso_y_aritmetica():
    p = _parser()
    tablas, excel = _ayuda(p, "tables"), _ayuda(p, "xlsx")
    assert "consensus" in tablas and "arithmetic" in tablas and "native geometry" in tablas
    assert "consensus" in excel and "Campos" in excel


def _tabla_nivel3(region, n_filas):
    return SimpleNamespace(region=region, n_filas=n_filas, n_columnas=2)


def _pagina_con_campos(n):
    campos = [Campo(etiqueta=f"Campo{i}", valor=f"v{i}", caja_etiqueta=(100, 100 + 50 * i, 250, 140 + 50 * i),
                    caja_valor=(300, 100 + 50 * i, 500, 140 + 50 * i), confianza=0.99) for i in range(n)]
    pagina = Pagina(indice=0, ancho=1000, alto=1000, lineas=[], transformacion=Transformacion())
    pagina.campos = campos
    return pagina


def test_c05_bloque_de_pares_etiqueta_valor_no_es_tabla(monkeypatch):
    pagina = _pagina_con_campos(5)
    assert tablas_doc._es_bloque_de_campos(_tabla_nivel3((90, 90, 520, 350), 5), pagina)
    # una rejilla de dos columnas que NO cae sobre los campos sí es tabla
    assert not tablas_doc._es_bloque_de_campos(_tabla_nivel3((90, 600, 520, 900), 5), pagina)
    # sin capa relacional (sin campos) no se descarta nada
    pagina.campos = []
    assert not tablas_doc._es_bloque_de_campos(_tabla_nivel3((90, 90, 520, 350), 5), pagina)
    pagina.campos = _pagina_con_campos(5).campos
    monkeypatch.setenv("LEGERE_TABLAS_CAMPOS", "1")
    assert not tablas_doc._es_bloque_de_campos(_tabla_nivel3((90, 90, 520, 350), 5), pagina)


# ---- T06: el título de la tabla sale una vez en Markdown ----

def _linea(texto, caja):
    return Linea(texto=texto, caja=caja, confianza=0.99, palabras=[])


def _pagina_con_tabla(titulo_en_lineas_fuera: bool):
    lineas = [_linea("Resumen del pedido", (100, 50, 600, 90)), _linea("Item", (110, 215, 200, 245)),
              _linea("PRESUPUESTO", (110, 150, 400, 190))]       # dentro de la región de la tabla
    if titulo_en_lineas_fuera:
        lineas[2] = _linea("PRESUPUESTO", (110, 100, 400, 140))   # encima de la región
    pagina = Pagina(indice=0, ancho=1000, alto=600, lineas=lineas, transformacion=Transformacion())
    pagina.tablas = [{"caja": (100, 145, 800, 300), "encabezados": ["Item", "Valor"],
                      "registros": [{"Item": "uno", "Valor": "1"}],
                      "verificacion": {"titulo": "PRESUPUESTO"}}]
    return pagina


def test_t06_titulo_de_tabla_sale_una_vez_aunque_la_fila_se_suprima():
    md = markdown_pagina(_pagina_con_tabla(False))
    assert md.count("PRESUPUESTO") == 1
    assert md.index("PRESUPUESTO") < md.index("| Item | Valor |")


def test_t06_titulo_que_el_layout_ya_emite_no_se_repite():
    md = markdown_pagina(_pagina_con_tabla(True))
    assert md.count("PRESUPUESTO") == 1



def test_c05_el_word_conserva_el_bloque_de_pares(monkeypatch):
    """Solo el Excel (que tiene la hoja ``Campos``) omite el bloque; en el Word su texto se perdería."""
    monkeypatch.setattr(tablas_doc, "_columna_hueca", lambda t: False)
    monkeypatch.setattr(tablas_doc, "_desde_nivel3", lambda t, lineas, masks: SimpleNamespace(caja=tuple(t.region), origen="nivel3"))
    for nombre in ("_quitar_basura_de_trazos", "_medir_fondos", "_medir_tinta"):
        monkeypatch.setattr(tablas_doc, nombre, lambda *a, **k: None)
    pagina = _pagina_con_campos(5)
    pagina.tablas = [_tabla_nivel3((90, 90, 520, 350), 5)]
    assert len(tablas_doc.tablas_de_pagina(pagina, None)) == 1
    assert tablas_doc.tablas_de_pagina(pagina, None, sin_campos=True) == []


def test_tabla_repetida_por_el_layout_sale_una_vez(monkeypatch):
    """El layout puede dar la misma región dos veces; el Word repetía el bloque entero."""
    monkeypatch.setattr(tablas_doc, "_columna_hueca", lambda t: False)
    monkeypatch.setattr(tablas_doc, "_desde_nivel3", lambda t, lineas, masks: SimpleNamespace(caja=tuple(t.region), origen="nivel3"))
    for nombre in ("_quitar_basura_de_trazos", "_medir_fondos", "_medir_tinta"):
        monkeypatch.setattr(tablas_doc, nombre, lambda *a, **k: None)
    pagina = _pagina_con_campos(5)
    pagina.tablas = [_tabla_nivel3((100, 100, 300, 345), 5), _tabla_nivel3((90, 90, 520, 350), 5),
                     _tabla_nivel3((90, 600, 520, 900), 5)]
    assert [t.caja for t in tablas_doc.tablas_de_pagina(pagina, None)] == [(90, 90, 520, 350), (90, 600, 520, 900)]

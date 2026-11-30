"""Registro público de dominios y entry points (A08). Sin modelos."""
import types

import pytest

from legereocr import dominios


@pytest.fixture(autouse=True)
def _aislar_registro(monkeypatch):
    monkeypatch.setattr(dominios, "_REGISTRO", dict(dominios._REGISTRO))
    monkeypatch.setattr(dominios, "_EP_CARGADOS", False)


def _falso():
    m = types.ModuleType("dominio_falso")
    m.NOMBRE = "medico"
    m.VALIDADORES = {"cie10": lambda t: bool(t)}
    return m


def test_desconocido_lista_disponibles():
    with pytest.raises(ValueError, match="es-legal"):
        dominios.obtener("medico")


def test_registrar_modulo():
    m = _falso()
    assert dominios.registrar("Medico", m) == "medico"
    assert dominios.obtener("medico") is m
    assert "medico" in dominios.disponibles()
    with pytest.raises(ValueError):
        dominios.registrar("medico", m)
    dominios.registrar("medico", m, reemplazar=True)


def test_registrar_ruta_perezosa():
    dominios.registrar("legal2", "legereocr.dominios.es_legal")
    assert dominios.obtener("legal2").NOMBRE == "es-legal"


def test_entry_point_simulado(monkeypatch):
    ep = types.SimpleNamespace(name="otro_dom", value="legereocr.dominios.es_legal:algo")
    monkeypatch.setattr(dominios.metadata, "entry_points",
                        lambda group=None: [ep] if group == dominios.GRUPO_ENTRY_POINTS else [])
    assert dominios.normalizar("otro-dom") == "otro-dom"
    assert dominios.obtener("otro_dom").NOMBRE == "es-legal"
    assert "otro-dom" in dominios.DISPONIBLES


def test_legere_acepta_dominio_registrado():
    from legereocr.api import Legere
    dominios.registrar("medico", _falso())
    with Legere(dominio="medico", modelos_dir=None) as ocr:
        assert ocr.dominio == "medico"


def test_import_no_carga_es_legal():
    import subprocess, sys
    r = subprocess.run([sys.executable, "-c",
        "import sys, legereocr; print('legereocr.dominios' in sys.modules)"],
        capture_output=True, text=True)
    assert r.stdout.strip() == "False"


# ---- A07/H05: validadores y correccion sobre los campos del pipeline ----

def _doc_con_campos(*pares):
    from legereocr.tipos import Campo, Documento, Pagina, Transformacion
    caja = (0.0, 0.0, 1.0, 1.0)
    campos = [Campo(e, v, caja, caja, 0.9) for e, v in pares]
    pag = Pagina(0, 100, 100, [], Transformacion(), campos=campos)
    return Documento([pag], "x.pdf", "t"), campos


def test_dominio_corrige_nit_solo_si_valida():
    from legereocr.api import Legere
    doc, (nit, nit_mal, objeto, fecha) = _doc_con_campos(
        ("NIT", "9O1.234.567-7"), ("NIT", "9O1.234.567-9"),
        ("Objeto", "SERVICIOS DE APOYO"), ("Fecha", "12 de marzo de 2026"))
    with Legere(dominio="es-legal") as ocr:
        ocr._aplicar_dominio_campos(doc)
    assert nit.valor == "901.234.567-7" and nit.corregido and nit.valido
    assert nit.valor_original == "9O1.234.567-7"
    assert nit_mal.valor == "9O1.234.567-9" and not nit_mal.corregido
    assert nit_mal.valido is False and nit_mal.valor_original is None
    assert objeto.tipo is None and objeto.valido is None
    assert fecha.tipo == "fecha" and fecha.valido and not fecha.corregido


def test_sin_dominio_no_toca_campos():
    from legereocr.api import Legere
    doc, (nit,) = _doc_con_campos(("NIT", "9O1.234.567-7"))
    with Legere() as ocr:
        ocr._aplicar_dominio_campos(doc)
    assert nit.valor == "9O1.234.567-7" and nit.valido is None


def test_tipo_de_etiqueta_no_adivina():
    from legereocr.dominios import es_legal
    t = es_legal.tipo_de_etiqueta
    assert t("N.I.T.:") == "nit" or t("NIT:") == "nit"
    assert t("Valor del objeto") is None
    assert t("Observaciones") is None

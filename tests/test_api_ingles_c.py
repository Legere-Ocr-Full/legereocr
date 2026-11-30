"""Tercer ajuste de la API inglesa: renombres, opción repetida en dos idiomas y subclases con atributos."""
import inspect

import pytest

from legereocr import Legere
from legereocr import _ingles as T
from legereocr.cli import construir_parser
from legereocr.perfiles import Perfil
from legereocr.tablas import Celda, Figura, Tabla
from legereocr.tipos import Linea, Pagina, Transformacion


def test_metodos_docx_xlsx():
    assert T.METODOS["word"] == "docx" and T.METODOS["excel"] == "xlsx"
    assert hasattr(Legere, "docx") and hasattr(Legere, "xlsx")
    assert not hasattr(Legere, "xlsx_")
    assert T.SALIDAS["documento_a_word"] == "document_to_docx"
    assert T.HTTP_TIPOS["word"] == "docx" and T.tipo_servicio_es("xlsx") == "excel"
    assert T.CLI_SUBCOMANDOS["word"] == "docx"


def test_renombres_de_campos():
    p = Pagina(indice=0, ancho=1, alto=1, transformacion=Transformacion(), lineas=[], tiempo_ms=7.0)
    assert p.elapsed_ms == 7.0 and p.index == 0
    ln = Linea(texto="a", caja=(0, 0, 1, 1), confianza=0.9, palabras=[], orden=3)
    assert ln.reading_order == 3
    c = Celda(fila=0, columna=0, caja=(0, 0, 1, 1), texto="x", confianza=0.5, rowspan=1, colspan=1, conf_estructura=0.4, conf_ocr=0.3)
    assert (c.structure_confidence, c.ocr_confidence) == (0.4, 0.3)
    assert hasattr(Tabla, "uncertain") and hasattr(Tabla, "uncertain_reason")
    for viejo in ("time_ms", "structure_conf", "ocr_conf", "doubtful", "doubtful_reason", "order"):
        assert not any(hasattr(c_, viejo) for c_ in (Pagina, Celda, Tabla, Figura, Linea))


def test_bookmarks_en_pdfs():
    for m in (Legere.searchable_pdf, Legere.transcribed_pdf):
        params = inspect.signature(m).parameters
        assert "bookmarks" in params and "index" not in params


def test_opcion_repetida_en_dos_idiomas_es_error_de_uso(capsys):
    parser = construir_parser()
    for argv in (["pdf", "a.pdf", "--salida", "a.pdf", "--output", "b.pdf"],
                 ["pdf", "a.pdf", "--output", "b.pdf", "--salida", "a.pdf"],
                 ["pdf", "a.pdf", "--output=b.pdf", "--salida=a.pdf"],
                 ["pdf", "a.pdf", "--outp", "b.pdf", "--sal", "a.pdf"]):
        with pytest.raises(SystemExit) as e:
            parser.parse_args(argv)
        assert e.value.code == 2
        err = capsys.readouterr().err
        assert "--salida" in err and "--output" in err


def test_mismo_nombre_repetido_gana_la_ultima():
    parser = construir_parser()
    for flag in ("--output", "--salida"):
        a = parser.parse_args(["pdf", "a.pdf", flag, "x.pdf", flag, "y.pdf"])
        assert a.salida == "y.pdf"
    assert parser.parse_args(["pdf", "a.pdf", "--out=z.pdf"]).salida == "z.pdf"
    assert parser.parse_args(["pdf", "a.pdf", "--output", "z.pdf"]).salida == "z.pdf"


def test_subcomandos_docx_xlsx_en_cli():
    parser = construir_parser()
    for nombre in ("docx", "word", "xlsx", "excel"):
        a = parser.parse_args([nombre, "a.pdf", "-o", "s"])
        assert a.funcion is not None


class _Subclase(Legere):
    def __init__(self):
        super().__init__("minimo")
        self.profile = "mi-perfil"
        self.lang = "es"
        self.domain = "otro"


def test_subclase_puede_asignar_profile_lang_domain():
    o = _Subclase()
    try:
        assert (o.profile, o.lang, o.domain) == ("mi-perfil", "es", "otro")
        assert isinstance(o.perfil, Perfil)       # el español no cambió
    finally:
        o.cerrar()


def test_profile_sigue_devolviendo_el_perfil():
    o = Legere("minimo", idioma="es")
    try:
        assert isinstance(o.profile, Perfil) and o.profile is o.perfil
        assert o.lang == "es" and o.domain is None
        assert isinstance(Legere.profile.__get__(o), Perfil)
    finally:
        o.cerrar()

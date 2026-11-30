"""Ninguna salida se escribe sobre el documento de ORIGEN (hueco de oct-2026: ``pdf_transcrito``, ``word``, ``excel`` y
los formatos de ``reinsertar``/``traducir`` de la API no lo protegían; solo la CLI y la salida vectorial).

Sin modelos: el OCR se sustituye por uno que FALLA si se llega a pagar (la comprobación va antes del OCR) y los
escritores se prueban con un ``Documento`` armado a mano. Detalle en ``SEGURIDAD.md``.
"""
from __future__ import annotations

import hashlib
import os

import cv2
import numpy as np
import pytest

from legereocr import Legere
from legereocr.cli import main
from legereocr.salidas import _origen
from legereocr.salidas.excel import documento_a_excel, tablas_a_excel
from legereocr.salidas.pdf_transcrito import pdf_transcrito
from legereocr.tipos import Documento, Linea, Pagina, Transformacion


def _imagen_origen(tmp_path, nombre="scan.png"):
    img = np.full((60, 120, 3), 238, np.uint8)
    img[20:40, 10:110] = 15
    src = tmp_path / nombre
    cv2.imencode(".png", img)[1].tofile(str(src))
    return src, hashlib.sha256(src.read_bytes()).hexdigest()


def _hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _el_origen_con_otras_mayusculas(src):
    """El origen y, donde el sistema de archivos no distingue mayúsculas (Windows), su ruta en mayúsculas: el mismo
    archivo. Donde sí las distingue (Linux) esa ruta es otro archivo y no hay origen que proteger."""
    otra = str(src).upper()
    return (src, otra) if os.path.exists(otra) else (src,)


def _doc(ruta):
    lin = Linea(texto="hola", caja=(10, 20, 100, 40), confianza=0.99, palabras=[])
    pag = Pagina(0, 120, 60, [lin], Transformacion(), diagnostico={"dpi_efectivo": 100.0})
    return Documento(paginas=[pag], ruta=str(ruta), version_pipeline="t")


@pytest.fixture
def ocr_prohibido(monkeypatch):
    """Un ``Legere`` sin modelos cuyo OCR falla: si la comprobación no corre antes, la prueba lo delata."""
    def no(*_a, **_k):
        raise AssertionError("se pagó el OCR antes de rechazar la salida que es el origen")
    for nombre in ("_doc_e_imagenes", "_procesar_documento"):
        monkeypatch.setattr(Legere, nombre, no)
    return Legere.__new__(Legere)


# --------------------------------------------------------------------------- comprobación común

def test_comprobar_no_es_origen_otra_capitalizacion_y_numerados(tmp_path):
    src, _ = _imagen_origen(tmp_path, "Doc.png")
    otra = str(src).upper()
    if os.path.exists(otra):            # sin distinción de mayúsculas (Windows): es el mismo archivo
        with pytest.raises(ValueError, match="origen"):
            _origen.comprobar_no_es_origen(src, [tmp_path / "x.png", otra])
    else:                               # con distinción (Linux): es otro archivo; escribirlo no toca el origen
        _origen.comprobar_no_es_origen(src, [tmp_path / "x.png", otra])
    with pytest.raises(ValueError, match="origen"):
        _origen.comprobar_no_es_origen(src, [tmp_path / "x.png", src])
    _origen.comprobar_no_es_origen(src, [tmp_path / "otra.png"])      # lo legítimo pasa
    _origen.comprobar_no_es_origen(None, [src])                       # sin origen conocido no hay nada que proteger


def test_vectorial_sigue_reexportando_la_comprobacion():
    from legereocr.salidas import _vectorial
    assert _vectorial.comprobar_no_es_origen is _origen.comprobar_no_es_origen


# --------------------------------------------------------------------------- API: antes de pagar el OCR

@pytest.mark.parametrize("metodo,ext", [("pdf_transcrito", "png"), ("word", "png"), ("excel", "png")])
def test_api_no_sobrescribe_el_origen(tmp_path, ocr_prohibido, metodo, ext):
    src, h0 = _imagen_origen(tmp_path)
    for destino in _el_origen_con_otras_mayusculas(src):
        with pytest.raises(ValueError, match="origen"):
            getattr(Legere, metodo)(ocr_prohibido, str(src), str(destino))
    assert _hash(src) == h0


@pytest.mark.parametrize("ext", ["md", "json", "docx", "pdf"])
def test_api_reinsertar_no_sobrescribe_el_origen(tmp_path, ocr_prohibido, ext):
    src, h0 = _imagen_origen(tmp_path, f"doc.{ext}") if ext != "pdf" else _imagen_origen(tmp_path, "doc.pdf")
    with pytest.raises(ValueError, match="origen"):
        Legere.reinsertar(ocr_prohibido, str(src), {}, str(src), formato=ext)
    assert _hash(src) == h0


def test_api_traducir_no_sobrescribe_el_origen(tmp_path, ocr_prohibido):
    src, h0 = _imagen_origen(tmp_path, "doc.md")
    with pytest.raises(ValueError, match="origen"):
        Legere.traducir(ocr_prohibido, str(src), "en", salida=str(src))
    assert _hash(src) == h0


# --------------------------------------------------------------------------- escritores: defensa en profundidad

def test_escritor_pdf_transcrito_no_pisa_el_origen(tmp_path):
    src, h0 = _imagen_origen(tmp_path, "doc.pdf")
    with pytest.raises(ValueError, match="origen"):
        pdf_transcrito(_doc(src), src)
    assert _hash(src) == h0


def test_escritor_word_no_pisa_el_origen(tmp_path):
    pytest.importorskip("docx")
    from legereocr.salidas.word import documento_a_word
    src, h0 = _imagen_origen(tmp_path, "doc.docx")
    with pytest.raises(ValueError, match="origen"):
        documento_a_word(_doc(src), src)
    assert _hash(src) == h0


def test_escritores_excel_no_pisan_el_origen(tmp_path):
    pytest.importorskip("openpyxl")
    src, h0 = _imagen_origen(tmp_path, "libro.xlsx")
    with pytest.raises(ValueError, match="origen"):
        documento_a_excel(_doc(src), src)
    with pytest.raises(ValueError, match="origen"):
        tablas_a_excel(_doc(src), src)
    assert _hash(src) == h0


def test_escritores_legitimos_siguen_escribiendo(tmp_path):
    pytest.importorskip("openpyxl")
    src, _ = _imagen_origen(tmp_path)
    pdf_transcrito(_doc(src), tmp_path / "out.pdf")
    documento_a_excel(_doc(src), tmp_path / "out.xlsx")
    assert (tmp_path / "out.pdf").stat().st_size > 0 and (tmp_path / "out.xlsx").stat().st_size > 0


# --------------------------------------------------------------------------- CLI: todos los comandos con salida

def _casos_cli(src):
    s = str(src)
    return [
        ["ocr", s, "--json", s],
        ["pdf", s, "-o", s, "--transcrito"],
        ["pdf", s, "-o", s, "--presentable"],
        ["pdf", s, "-o", s],
        ["estructura", s, "--json", s],
        ["hocr", s, "-o", s],
        ["alto", s, "-o", s],
        ["excel", s, "-o", s],
        ["word", s, "-o", s],
        ["svg", s, "-o", s],
        ["svg", s, "-o", s, "--pdf"],
        ["segmentos", s, "--json", s],
        ["reinsertar", s, s, "-o", s],
        ["traducir", s, "-o", s],
        ["mejorar", s, "-o", s],
    ]


def test_cli_ningun_comando_pisa_la_entrada(tmp_path, monkeypatch, capsys):
    def no(*_a, **_k):
        raise AssertionError("se pagó el OCR antes de rechazar la salida que es el origen")
    for nombre in ("_doc_e_imagenes", "_procesar_documento"):
        monkeypatch.setattr(Legere, nombre, no)
    src, h0 = _imagen_origen(tmp_path)
    cuerpos = tmp_path / "t.json"
    cuerpos.write_text("{}", encoding="utf-8")
    for argv in _casos_cli(src):
        if argv[0] == "reinsertar":
            argv[2] = str(cuerpos)
        codigo = main(argv)
        err = capsys.readouterr().err
        assert codigo != 0, argv
        assert any(t in err for t in ("sobrescribe", "origen", "documento de entrada")), (argv, err[-200:])
        assert _hash(src) == h0, argv

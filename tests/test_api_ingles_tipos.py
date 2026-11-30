"""Tipos con alias en inglés: la MISMA clase, mismos campos, mismo comportamiento que antes (contrato congelado)."""

from __future__ import annotations

import copy
import dataclasses
import pickle

import pytest

import legereocr
import legereocr.lote as lote
import legereocr.tablas as tablas
import legereocr.tipos as tipos
from legereocr import _ingles

# Instantánea del contrato: nombres y ORDEN de los campos tal como estaban antes de la API en inglés.
CAMPOS_CONGELADOS = {
    tipos.Palabra: ["texto", "caja", "confianza"],
    tipos.Linea: ["texto", "caja", "confianza", "palabras", "orden"],
    tipos.Bloque: ["tipo", "caja", "lineas"],
    tipos.Campo: ["etiqueta", "valor", "caja_etiqueta", "caja_valor", "confianza", "tipo", "valido",
                  "corregido", "valor_original"],
    tipos.Formula: ["latex", "caja", "confianza", "origen"],
    tipos.Transformacion: ["rotacion", "deskew_grados", "escala", "invertible"],
    tipos.Pagina: ["indice", "ancho", "alto", "lineas", "transformacion", "origen_texto", "diagnostico",
                   "tiempo_ms", "bloques", "campos", "formulas", "calidad", "idioma_detectado"],
    tipos.Documento: ["paginas", "ruta", "version_pipeline", "diagnostico"],
    lote.ResultadoLote: ["ruta", "documento", "error"],
    tablas.Celda: ["fila", "columna", "rowspan", "colspan", "caja", "texto", "confianza", "conf_estructura",
                   "conf_ocr", "es_encabezado"],
    tablas.Figura: ["clase", "confianza", "caja"],
    tablas.Tabla: ["region", "confianza_region", "n_filas", "n_columnas", "celdas", "encabezados", "registros",
                   "dudosa", "motivo_dudosa", "verificacion"],
}


def _documento() -> tipos.Documento:
    p1 = tipos.Palabra("CONTRATO", (1.0, 2.0, 30.0, 12.0), 0.97)
    l1 = tipos.Linea("CONTRATO 202600000926", (1.0, 2.0, 90.0, 12.0), 0.95, [p1], orden=0)
    bloque = tipos.Bloque("titulo", l1.caja, [l1])
    campo = tipos.Campo("Contrato", "202600000926", (1.0, 2.0, 30.0, 12.0), (35.0, 2.0, 90.0, 12.0), 0.9,
                        tipo="contrato", valido=True)
    pagina = tipos.Pagina(0, 100, 50, [l1], tipos.Transformacion(rotacion=90, escala=2.0), bloques=[bloque],
                          campos=[campo], diagnostico={"clave": 1})
    return tipos.Documento([pagina], "x.pdf", "0.2.0", diagnostico={"calidad": {"ok": True}})


def _tabla() -> tablas.Tabla:
    celda = tablas.Celda(0, 1, 1, 2, (0.0, 0.0, 5.0, 5.0), "VALOR", 0.8, 0.9, 0.8, es_encabezado=True)
    return tablas.Tabla((0.0, 0.0, 9.0, 9.0), 0.7, 1, 2, [celda], ["VALOR"], [{"VALOR": "1"}])


EJEMPLARES = {
    "Documento": _documento(),
    "Pagina": _documento().paginas[0],
    "Linea": _documento().paginas[0].lineas[0],
    "Palabra": _documento().paginas[0].lineas[0].palabras[0],
    "Bloque": _documento().paginas[0].bloques[0],
    "Campo": _documento().paginas[0].campos[0],
    "Transformacion": _documento().paginas[0].transformacion,
    "Formula": tipos.Formula("x^2", (0.0, 0.0, 1.0, 1.0), 0.5),
    "ResultadoLote": lote.ResultadoLote("x.pdf", _documento()),
    "Tabla": _tabla(),
    "Celda": _tabla().celdas[0],
    "Figura": tablas.Figura("chart", 0.9, (0.0, 0.0, 4.0, 4.0)),
}


@pytest.mark.parametrize("clase,esperados", list(CAMPOS_CONGELADOS.items()), ids=lambda x: getattr(x, "__name__", ""))
def test_campos_identicos_a_antes(clase, esperados):
    assert [f.name for f in dataclasses.fields(clase)] == esperados


@pytest.mark.parametrize("nombre", sorted(EJEMPLARES))
def test_asdict_igualdad_pickle_y_copy_no_cambian(nombre):
    obj = EJEMPLARES[nombre]
    clase = type(obj)
    esperado = {c: getattr(obj, c) for c in CAMPOS_CONGELADOS[clase]}
    # asdict: exactamente las claves españolas, en el mismo orden
    assert list(dataclasses.asdict(obj)) == CAMPOS_CONGELADOS[clase]
    assert vars(obj).keys() == esperado.keys()          # el alias no añadió nada a __dict__
    assert pickle.loads(pickle.dumps(obj)) == obj
    assert copy.copy(obj) == obj and copy.deepcopy(obj) == obj
    assert dataclasses.replace(obj) == obj
    # los alias no son campos ni argumentos del constructor
    assert not (set(_ingles.CAMPOS[clase.__name__].values()) & {f.name for f in dataclasses.fields(clase)})


@pytest.mark.parametrize("nombre", sorted(EJEMPLARES))
def test_mixins_sin_anotaciones_de_clase(nombre):
    clase = type(EJEMPLARES[nombre])
    for base in clase.__mro__[1:]:
        if base.__name__.startswith("_") and base.__name__.endswith("En"):
            assert not base.__dict__.get("__annotations__"), "una anotación convertiría el alias en campo"


def test_clases_alias_son_la_misma_clase():
    pares = [(legereocr.Document, legereocr.Documento), (legereocr.Page, legereocr.Pagina),
             (legereocr.Line, legereocr.Linea), (legereocr.Word, legereocr.Palabra),
             (legereocr.Block, legereocr.Bloque), (legereocr.Field, legereocr.Campo),
             (legereocr.Transform, legereocr.Transformacion), (legereocr.BatchResult, legereocr.ResultadoLote),
             (tablas.Table, tablas.Tabla), (tablas.Cell, tablas.Celda), (tablas.Figure, tablas.Figura)]
    for en, es in pares:
        assert en is es


def test_lectura_y_escritura_por_alias():
    doc = _documento()
    assert doc.pages is doc.paginas and doc.path == "x.pdf" and doc.pipeline_version == "0.2.0"
    pagina = doc.pages[0]
    assert (pagina.index, pagina.width, pagina.height) == (0, 100, 50)
    assert pagina.lines[0].words[0].text == "CONTRATO"
    assert pagina.blocks[0].kind == "titulo" and pagina.blocks[0].text() == pagina.bloques[0].texto()
    assert pagina.fields[0].value == "202600000926" and pagina.fields[0].corrected is False
    assert pagina.transform.rotation == 90 and pagina.transform.invertible is True
    pagina.lines[0].text = "NUEVO"                      # el setter escribe el campo español
    assert pagina.lineas[0].texto == "NUEVO"
    pagina.width = 200
    assert pagina.ancho == 200
    tabla = _tabla()
    assert (tabla.n_rows, tabla.n_columns, tabla.headers, tabla.records) == (1, 2, ["VALOR"], [{"VALOR": "1"}])
    assert tabla.cells[0].is_header and tabla.cells[0].colspan == 2 and tabla.uncertain is False
    r = lote.ResultadoLote("x.pdf", doc)
    assert r.document is doc and r.ok and r.path == "x.pdf"
    assert tablas.Figura("chart", 0.9, (0.0, 0.0, 4.0, 4.0)).category == "chart"


def test_figura_inmutable_tambien_por_alias():
    figura = EJEMPLARES["Figura"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        figura.confidence = 0.1
    with pytest.raises(dataclasses.FrozenInstanceError):
        figura.confianza = 0.1


def test_construir_sigue_con_nombres_espanoles_solamente():
    with pytest.raises(TypeError):
        tipos.Palabra(text="x", box=(0, 0, 1, 1), confidence=0.5)        # el constructor no cambia


def test_excepciones_son_la_misma_clase():
    assert legereocr.MissingModelsError is legereocr.ModelosFaltantesError
    assert legereocr.IngestError is legereocr.IngestaError
    assert legereocr.EncryptedPdfError is legereocr.PdfCifradoError
    assert legereocr.SecurityError is legereocr.SeguridadError
    assert legereocr.LegereClosedError is legereocr.api.LegereCerradoError
    try:
        raise legereocr.SecurityError("x")
    except legereocr.SeguridadError as exc:
        assert isinstance(exc, legereocr.IngestError)

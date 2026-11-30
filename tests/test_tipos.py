"""Tests mínimos del contrato de tipos.py: construcción de un Documento completo y valores por defecto."""

from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion


def test_documento_completo():
    palabra = Palabra(texto="CONTRATO", caja=(10.0, 20.0, 110.0, 44.0), confianza=0.97)
    linea = Linea(
        texto="CONTRATO DE OBRA",
        caja=(10.0, 20.0, 240.0, 44.0),
        confianza=0.95,
        palabras=[palabra],
        orden=0,
    )
    pagina = Pagina(
        indice=0,
        ancho=2480,
        alto=3508,
        lineas=[linea],
        transformacion=Transformacion(rotacion=90, deskew_grados=-0.7, escala=1.5),
        origen_texto="nativo",
        diagnostico={"nitidez": 0.8},
        tiempo_ms=123.4,
    )
    doc = Documento(paginas=[pagina], ruta="contrato.pdf", version_pipeline="0.1.0.dev0")

    assert doc.ruta == "contrato.pdf"
    assert doc.version_pipeline == "0.1.0.dev0"
    assert len(doc.paginas) == 1
    pag = doc.paginas[0]
    assert (pag.indice, pag.ancho, pag.alto) == (0, 2480, 3508)
    assert pag.origen_texto == "nativo"
    assert pag.diagnostico == {"nitidez": 0.8}
    assert pag.tiempo_ms == 123.4
    assert (pag.transformacion.rotacion, pag.transformacion.deskew_grados, pag.transformacion.escala) == (90, -0.7, 1.5)
    lin = pag.lineas[0]
    assert lin.texto == "CONTRATO DE OBRA"
    assert lin.caja == (10.0, 20.0, 240.0, 44.0)
    assert lin.confianza == 0.95
    assert lin.orden == 0
    assert lin.palabras[0].texto == "CONTRATO"
    assert lin.palabras[0].caja == (10.0, 20.0, 110.0, 44.0)
    assert lin.palabras[0].confianza == 0.97


def test_valores_por_defecto():
    linea = Linea(texto="x", caja=(0.0, 0.0, 1.0, 1.0), confianza=1.0, palabras=[])
    assert linea.orden == -1

    transformacion = Transformacion()
    assert (transformacion.rotacion, transformacion.deskew_grados, transformacion.escala) == (0, 0.0, 1.0)

    pagina_a = Pagina(indice=0, ancho=1, alto=1, lineas=[], transformacion=Transformacion())
    pagina_b = Pagina(indice=1, ancho=1, alto=1, lineas=[], transformacion=Transformacion())
    assert pagina_a.origen_texto == "ocr"
    assert pagina_a.tiempo_ms == 0.0
    assert pagina_a.diagnostico == {}
    pagina_a.diagnostico["skew"] = 1.0
    assert pagina_b.diagnostico == {}  # default_factory: cada instancia con su propio dict

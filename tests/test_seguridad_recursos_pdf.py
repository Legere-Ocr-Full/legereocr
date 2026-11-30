"""Coste del grafo de recursos de un PDF hostil: fuentes, formas no usadas, anidamiento y ciclos.

La medición previa a pdfium (``ingesta/pdf.py::_medir_ventana``) poda los recursos de cada página y clasifica sus
fuentes. Antes la poda de QPDF copiaba /Font y /XObject enteros y analizaba TODAS las formas alcanzables, las usara
o no la página: 1.8 s/pág con 200 000 fuentes compartidas y 40 s/pág con una forma no usada de 200 MB en 410 KB.
Las pruebas bajan los topes con ``monkeypatch`` para usar PDF pequeños y comprueban por CONTEO de llamadas (no por
tiempo) que el trabajo ya no crece con el tamaño del diccionario ni con el número de páginas.
"""
from __future__ import annotations

import zlib

import pikepdf
import pytest
from pikepdf import Array, Dictionary, Name

from legereocr.ingesta import pdf as m

TEXTO = "Contrato 202600000926: capa nativa de prueba con texto suficiente para usarse."


def _fuente(pdf, base="Helvetica"):
    return pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name("/" + base)))


def _guardar(pdf, ruta, recursos, paginas, contenido: bytes):
    for _ in range(paginas):
        pdf.pages.append(pikepdf.Page(Dictionary(Type=Name.Page, MediaBox=Array([0, 0, 612, 792]),
                                                 Resources=recursos, Contents=pdf.make_stream(contenido))))
    pdf.save(ruta)
    return ruta


def _contenido(*fuentes: str) -> bytes:
    partes = [f"BT /{f} 10 Tf 40 {700 - 14 * i} Td ({TEXTO}) Tj ET" for i, f in enumerate(fuentes)]
    return "\n".join(partes).encode("latin-1")


@pytest.fixture
def espias(monkeypatch):
    """Cuenta las podas de QPDF y las clasificaciones de fuentes."""
    cuenta = {"poda_qpdf": 0, "clase_fuente": 0}
    poda = pikepdf.Page.remove_unreferenced_resources
    clase = m._clase_fuente

    def poda_espia(self, *a, **k):
        cuenta["poda_qpdf"] += 1
        return poda(self, *a, **k)

    def clase_espia(f):
        cuenta["clase_fuente"] += 1
        return clase(f)

    monkeypatch.setattr(pikepdf.Page, "remove_unreferenced_resources", poda_espia)
    monkeypatch.setattr(m, "_clase_fuente", clase_espia)
    m._MEDIDAS_FUERA_DE_PDFIUM.clear()
    yield cuenta
    m._MEDIDAS_FUERA_DE_PDFIUM.clear()


def _medir(ruta, paginas):
    with m._BLOQUEO_PDFIUM:
        return [m._medidas_documento(ruta, j) for j in range(paginas)][-1]


def test_pdf_normal_sigue_la_poda_de_qpdf(tmp_path, espias):
    """Lo normal no cambia de camino: la poda de QPDF, como antes (salida idéntica en PDF reales)."""
    pdf = pikepdf.new()
    rec = pdf.make_indirect(Dictionary(Font=Dictionary({"/F1": _fuente(pdf), "/F2": _fuente(pdf, "Courier")})))
    ruta = _guardar(pdf, tmp_path / "normal.pdf", rec, 3, _contenido("F1"))
    med = _medir(ruta, 3)
    assert espias["poda_qpdf"] == 3 and med.fuentes[0] == (frozenset(), 1)


def test_miles_de_fuentes_compartidas_cuestan_lo_que_usa_la_pagina(tmp_path, espias, monkeypatch):
    monkeypatch.setattr(m, "_MAX_ENTRADAS_PODA", 64)
    pdf = pikepdf.new()
    fuentes = Dictionary({"/F1": _fuente(pdf)})
    for i in range(2000):
        fuentes[f"/G{i}"] = _fuente(pdf, f"Sobrante{i}")
    rec = pdf.make_indirect(Dictionary(Font=fuentes))
    ruta = _guardar(pdf, tmp_path / "miles.pdf", rec, 12, _contenido("F1"))
    med = _medir(ruta, 12)
    # antes: 12 podas de QPDF que copiaban 2001 entradas cada una
    assert espias["poda_qpdf"] == 0
    # solo la fuente que usa la página, y una sola vez para todo el documento (memoria por objeto)
    assert espias["clase_fuente"] == 1
    assert all(med.fuentes[j] == (frozenset(), 1) for j in range(12))
    assert all(med.pixeles[j] == 0 for j in range(12))


def test_la_misma_fuente_referenciada_mil_veces(tmp_path, espias, monkeypatch):
    monkeypatch.setattr(m, "_MAX_ENTRADAS_PODA", 64)
    pdf = pikepdf.new()
    f = _fuente(pdf)
    fuentes = Dictionary({f"/G{i}": f for i in range(1000)})
    fuentes["/F1"] = f
    rec = pdf.make_indirect(Dictionary(Font=fuentes))
    ruta = _guardar(pdf, tmp_path / "misma.pdf", rec, 8, _contenido("F1", "G7", "G999"))
    _medir(ruta, 8)
    assert espias["poda_qpdf"] == 0 and espias["clase_fuente"] == 1


def test_forma_no_usada_con_bomba_no_se_descomprime_por_pagina(tmp_path, espias, monkeypatch):
    """Una forma que la página no invoca no pasa por el presupuesto de contenido, pero QPDF la analizaba entera
    en cada página. Ahora se mide una vez por documento, con tope, y la página se poda por nombres."""
    monkeypatch.setattr(m, "_MAX_BYTES_PODA", 1 << 20)
    pdf = pikepdf.new()
    forma = pdf.make_stream(b"", Type=Name.XObject, Subtype=Name.Form, BBox=Array([0, 0, 10, 10]),
                            Resources=Dictionary())
    forma.write(zlib.compress(b"0 0 m 1 1 l S\n" * ((8 << 20) // 14), 9), filter=Name.FlateDecode)
    rec = pdf.make_indirect(Dictionary(Font=Dictionary({"/F1": _fuente(pdf)}),
                                       XObject=Dictionary({"/NoUsada": forma})))
    ruta = _guardar(pdf, tmp_path / "bomba.pdf", rec, 6, _contenido("F1"))
    decodificadas = []
    from legereocr.ingesta import presupuesto
    decodificar = presupuesto.Medidor.decodificar

    def espia(self, flujo):
        if self.tope == m._MAX_BYTES_PODA:                  # solo _poda_acotada decodifica con este tope
            decodificadas.append(1)
        return decodificar(self, flujo)

    monkeypatch.setattr(presupuesto.Medidor, "decodificar", espia)
    med = _medir(ruta, 6)
    assert espias["poda_qpdf"] == 0 and len(decodificadas) == 1
    assert all(med.fuentes[j] == (frozenset(), 1) for j in range(6))


def test_poda_por_nombres_conserva_lo_que_la_pagina_usa(tmp_path, monkeypatch):
    """La poda propia no pierde lo que cuenta píxeles: la máscara de una imagen usada sigue contándose."""
    monkeypatch.setattr(m, "_MAX_ENTRADAS_PODA", 8)
    m._MEDIDAS_FUERA_DE_PDFIUM.clear()
    pdf = pikepdf.new()
    mascara = pdf.make_stream(b"\x00" * 100, Type=Name.XObject, Subtype=Name.Image, Width=10, Height=10,
                              ColorSpace=Name.DeviceGray, BitsPerComponent=8)
    imagen = pdf.make_stream(b"\x00" * 300, Type=Name.XObject, Subtype=Name.Image, Width=10, Height=10,
                             ColorSpace=Name.DeviceRGB, BitsPerComponent=8, SMask=mascara)
    xobj = Dictionary({"/Im1": imagen})
    for i in range(20):
        xobj[f"/Sobra{i}"] = pdf.make_stream(b"\x00" * 3, Type=Name.XObject, Subtype=Name.Image, Width=1000,
                                             Height=1000, ColorSpace=Name.DeviceGray, BitsPerComponent=8,
                                             SMask=mascara)
    rec = pdf.make_indirect(Dictionary(XObject=xobj))
    ruta = _guardar(pdf, tmp_path / "mascara.pdf", rec, 2, b"q 100 0 0 100 0 0 cm /Im1 Do Q")
    med = _medir(ruta, 2)
    assert med.pixeles[0] == 100 and med.pixeles[1] == 100     # la máscara de /Im1; las sobrantes no


def test_formas_anidadas_y_ciclos_de_referencias(tmp_path, espias, monkeypatch):
    monkeypatch.setattr(m, "_MAX_FORMAS_PODA", 16)
    pdf = pikepdf.new()
    previo, formas = None, []
    for i in range(60):
        rec = Dictionary(Font=Dictionary({f"/H{i}": _fuente(pdf, f"Nivel{i}")}))
        if previo is not None:
            rec["/XObject"] = Dictionary({"/Sig": previo})
        forma = pdf.make_stream(b"/Sig Do", Type=Name.XObject, Subtype=Name.Form, BBox=Array([0, 0, 10, 10]),
                                Resources=rec)
        formas.append(forma)
        previo = forma
    formas[0].Resources["/XObject"] = Dictionary({"/Ciclo": formas[-1], "/Yo": formas[0]})
    fuentes = pdf.make_indirect(Dictionary({"/F1": _fuente(pdf)}))
    fuentes["/Yo"] = fuentes                                  # diccionario que se contiene a sí mismo
    rec = pdf.make_indirect(Dictionary(Font=fuentes, XObject=Dictionary({"/Top": formas[-1]})))
    ruta = _guardar(pdf, tmp_path / "anidadas.pdf", rec, 5, _contenido("F1") + b"\n/Top Do")
    med = _medir(ruta, 5)                                    # termina: sin recursión infinita ni excepción
    assert espias["poda_qpdf"] == 0                          # 60 formas > 16: poda propia
    assert all(j in med.fuentes and j in med.pixeles for j in range(5))


def _paginas(ruta):
    m._MEDIDAS_FUERA_DE_PDFIUM.clear()
    return list(m.iterar_paginas_pdf(ruta))


def test_demasiadas_fuentes_degrada_la_pagina_a_ocr(tmp_path, monkeypatch, caplog):
    """Más fuentes de las que se revisan: la capa nativa no se certifica y la página va a OCR (con aviso);
    antes el tope de 400 solo se miraba entre diccionarios y uno grande se clasificaba entero."""
    monkeypatch.setattr(m, "_MAX_FUENTES_REVISADAS", 4)
    pdf = pikepdf.new()
    usadas = [f"F{i}" for i in range(6)]
    rec = pdf.make_indirect(Dictionary(Font=Dictionary({f"/{f}": _fuente(pdf, f"Base{f}") for f in usadas})))
    ruta = _guardar(pdf, tmp_path / "muchas.pdf", rec, 1, _contenido(*usadas))
    pdf2 = pikepdf.new()
    rec2 = pdf2.make_indirect(Dictionary(Font=Dictionary({f"/{f}": _fuente(pdf2) for f in usadas[:3]})))
    ruta2 = _guardar(pdf2, tmp_path / "pocas.pdf", rec2, 1, _contenido(*usadas[:3]))
    with caplog.at_level("WARNING", logger=m.__name__):
        [muchas] = _paginas(ruta)
    [pocas] = _paginas(ruta2)
    assert pocas.texto_nativo is not None                    # control: con pocas fuentes la capa se usa
    assert muchas.texto_nativo is None and muchas.imagen is not None
    assert any("va a OCR" in r.getMessage() for r in caplog.records)


def test_diccionario_de_fuentes_gigante_no_se_materializa(monkeypatch):
    """``len`` antes de ``items``: un diccionario de más de ``_MAX_NOMBRES_PODA`` ni se itera (desborde directo)."""
    pdf = pikepdf.new()
    fuentes = Dictionary({f"/G{i}": Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)
                          for i in range(m._MAX_NOMBRES_PODA + 1)})
    llamadas = []
    monkeypatch.setattr(m, "_clase_fuente", lambda f: llamadas.append(1) or (True, "x"))
    malas, buenas = m._fuentes_sin_unicode(None, Dictionary(Font=fuentes))
    assert m.FUENTES_DESBORDADAS in malas and buenas == 0 and not llamadas
    pdf.close()


def test_formas_bajo_el_tope_por_pagina_agotan_el_presupuesto_del_documento(tmp_path, espias, monkeypatch, caplog):
    """Re-ataque: formas no usadas JUSTO bajo el tope por página, multiplicadas por las páginas. QPDF las vuelve a
    analizar en cada página (medido: 1000 formas de 16 KB en 241 KB, 2.76 s/pág; horas con 5000 páginas). El
    acumulado del documento tiene el tope del contenido: pasado, el resto de las páginas se poda por nombres."""
    monkeypatch.setenv("LEGERE_MAX_CONTENIDO_PAGINA", str(1 << 20))
    monkeypatch.setenv("LEGERE_MAX_RAZON_CONTENIDO", "1")       # tope del documento = 1 MiB (el piso: una página)
    pdf = pikepdf.new()
    cuerpo = zlib.compress(b"0 0 m 1 1 l S\n" * 20000, 9)        # 280 KB por forma, cabe en _MAX_BYTES_PODA
    xobj = Dictionary()
    for i in range(3):
        forma = pdf.make_stream(b"", Type=Name.XObject, Subtype=Name.Form, BBox=Array([0, 0, 10, 10]),
                                Resources=Dictionary())
        forma.write(cuerpo, filter=Name.FlateDecode)
        xobj[f"/NoUsada{i}"] = forma
    rec = pdf.make_indirect(Dictionary(Font=Dictionary({"/F1": _fuente(pdf)}), XObject=xobj))
    ruta = _guardar(pdf, tmp_path / "bajo_tope.pdf", rec, 40, _contenido("F1"))
    with caplog.at_level("WARNING", logger="legereocr"):
        med = _medir(ruta, 40)
    # 840 KB por página contra 1 MiB del documento: una sola poda de QPDF (antes: 40)
    assert espias["poda_qpdf"] == 1
    assert sum("agotó el presupuesto del documento" in r.getMessage() for r in caplog.records) == 1
    assert all(med.fuentes[j] == (frozenset(), 1) for j in range(40))
    assert all(med.pixeles[j] == 0 for j in range(40))


def test_presupuesto_de_poda_desactivado_con_el_del_contenido(tmp_path, espias, monkeypatch):
    """``LEGERE_MAX_RAZON_CONTENIDO=0`` (el operador quitó el tope del documento): la poda de QPDF sigue igual."""
    monkeypatch.setenv("LEGERE_MAX_RAZON_CONTENIDO", "0")
    pdf = pikepdf.new()
    rec = pdf.make_indirect(Dictionary(Font=Dictionary({"/F1": _fuente(pdf)})))
    ruta = _guardar(pdf, tmp_path / "sin_tope.pdf", rec, 5, _contenido("F1"))
    _medir(ruta, 5)
    assert espias["poda_qpdf"] == 5


def test_pattern_gigante_se_poda_por_nombres_y_cuenta_el_usado(tmp_path, espias, monkeypatch):
    """Re-ataque: /Pattern (o /ExtGState) compartido de miles de entradas no entraba en los topes de la poda
    (99 000 entradas: 0.73 s/pág, 24 veces lo normal). Ahora cuenta y se poda por nombres; el patrón usado
    sigue contando sus píxeles y los sobrantes no."""
    monkeypatch.setattr(m, "_MAX_ENTRADAS_PODA", 64)
    pdf = pikepdf.new()

    def patron(ancho):
        img = pdf.make_stream(b"\x00" * 3, Type=Name.XObject, Subtype=Name.Image, Width=ancho, Height=10,
                              ColorSpace=Name.DeviceGray, BitsPerComponent=8)
        return pdf.make_stream(b"/Im Do", PatternType=1, PaintType=1, TilingType=1, BBox=Array([0, 0, 10, 10]),
                               XStep=10, YStep=10, Resources=Dictionary(XObject=Dictionary(Im=img)))
    patrones = Dictionary({"/P1": patron(10)})
    for i in range(300):
        patrones[f"/Q{i}"] = patron(1000)
    rec = pdf.make_indirect(Dictionary(Pattern=patrones, ColorSpace=Dictionary(CS0=Array([Name.Pattern]))))
    ruta = _guardar(pdf, tmp_path / "patrones.pdf", rec, 4, b"/CS0 cs /P1 scn 0 0 100 100 re f")
    med = _medir(ruta, 4)
    assert espias["poda_qpdf"] == 0
    assert all(med.pixeles[j] == 100 for j in range(4))       # el patrón usado (10x10); los 300 sobrantes no

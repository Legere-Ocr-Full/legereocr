"""Detección de firmas digitales en PDFs SINTÉTICOS (diccionario /Sig armado a mano con pikepdf).

No hay criptografía real: la detección es estructural (/Sig, /ByteRange, /DocMDP) y el
``/ByteRange`` se valida contra el tamaño del archivo. Se prueba también con PDFs hostiles
(rangos fuera del archivo, ciclos en /Kids, anidamiento profundo, miles de campos).
"""

import re
import warnings

import pikepdf
import pytest
from pikepdf import Array, Dictionary, Name, String

from legereocr.ingesta import firmas
from legereocr.tipos import Documento


def _guardar(pdf, ruta, ajustar_rango=True, firmas_dic=()):
    """Guarda y, si se pide, reescribe los /ByteRange con valores coherentes con el archivo."""
    pdf.save(ruta)
    if not ajustar_rango:
        return ruta
    datos = ruta.read_bytes()
    total = len(datos)
    for m in list(re.finditer(rb"/ByteRange\s*\[\s*0 1111111111 2222222222 3333333333\s*\]", datos)):
        pos = datos.index(b"/Contents", m.end() - 400 if m.end() > 400 else 0)
        ini = datos.index(b"<", pos) if datos[pos + 9:pos + 12].lstrip().startswith(b"<") else pos
        fin = datos.index(b">", ini) + 1
        nuevo = b"/ByteRange [0 %010d %010d %010d]" % (ini, fin, total - fin)
        datos = datos[:m.start()] + nuevo.ljust(len(m.group(0))) + datos[m.end():]
    ruta.write_bytes(datos)
    return ruta


def _pdf_firmado(ruta, certificacion=False, nivel=2, vacio_extra=False, n_firmas=1):
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(200, 200))
    campos = []
    for i in range(n_firmas):
        sig = pdf.make_indirect(Dictionary(
            Type=Name.Sig, Filter=Name("/Adobe.PPKLite"), SubFilter=Name("/adbe.pkcs7.detached"),
            ByteRange=Array([0, 1111111111, 2222222222, 3333333333]),
            Contents=String(bytes([1 + i]) * 64), M=String("D:20260101000000Z")))
        campos.append(pdf.make_indirect(Dictionary(
            Type=Name.Annot, Subtype=Name.Widget, FT=Name.Sig, T=String(f"Firma{i}"), V=sig,
            Rect=Array([0, 0, 0, 0]))))
        if certificacion and i == 0:
            ref = Dictionary(Type=Name.SigRef, TransformMethod=Name.DocMDP,
                             TransformParams=Dictionary(Type=Name.TransformParams, P=nivel, V=Name("/1.2")))
            sig.Reference = Array([ref])
            pdf.Root.Perms = Dictionary(DocMDP=sig)
    if vacio_extra:
        campos.append(pdf.make_indirect(Dictionary(Type=Name.Annot, Subtype=Name.Widget, FT=Name.Sig,
                                                   T=String("Pendiente"), Rect=Array([0, 0, 0, 0]))))
    pdf.Root.AcroForm = Dictionary(Fields=Array(campos), SigFlags=3)
    return _guardar(pdf, ruta)


def test_pdf_sin_firmas_no_es_firmado(tmp_path):
    pdf = pikepdf.new()
    pdf.add_blank_page()
    ruta = tmp_path / "plano.pdf"
    pdf.save(ruta)
    info = firmas.detectar_firmas(ruta)
    assert info["firmado"] is False and info["n_firmas"] == 0 and info["firmas"] == []


def test_detecta_firma_simple_y_su_rango(tmp_path):
    info = firmas.detectar_firmas(_pdf_firmado(tmp_path / "f.pdf"))
    assert info["firmado"] and info["n_firmas"] == 1 and info["deteccion"] == "estructura"
    f = info["firmas"][0]
    assert f["byte_range_valido"] is True
    assert f["cubre_hasta_el_final"] is True
    assert f["subfiltro"] == "adbe.pkcs7.detached" and f["tiene_contenido"] is True
    assert info["certificacion"] is False and info["revisiones_posteriores"] is False


@pytest.mark.parametrize("nivel", [1, 2, 3])
def test_certificacion_docmdp_con_su_nivel(tmp_path, nivel):
    info = firmas.detectar_firmas(_pdf_firmado(tmp_path / "c.pdf", certificacion=True, nivel=nivel))
    assert info["certificacion"] is True and info["nivel_docmdp"] == nivel


def test_varias_firmas_y_campo_sin_firmar(tmp_path):
    info = firmas.detectar_firmas(_pdf_firmado(tmp_path / "m.pdf", n_firmas=3, vacio_extra=True))
    assert info["n_firmas"] == 3 and info["campos_firma_vacios"] == 1 and len(info["firmas"]) == 3


def test_bytes_posteriores_a_la_firma_son_revision_posterior(tmp_path):
    ruta = _pdf_firmado(tmp_path / "inc.pdf")
    with open(ruta, "ab") as f:
        f.write(b"\n% actualizacion incremental posterior\n" * 20)
    info = firmas.detectar_firmas(ruta)
    assert info["firmas"][0]["cubre_hasta_el_final"] is False
    assert info["revisiones_posteriores"] is True


@pytest.mark.parametrize("rango", [
    [0, 5000000, 10, 10],            # más allá del final del archivo
    [0, 10, 5, 10],                  # solapados
    [5, 10, 20, 10],                 # no empieza en 0
    [0, -1, 20, 10],                 # negativo
    [0, 10, 20],                     # longitud impar
    [0, 10 ** 18, 10 ** 18, 10],     # enteros gigantes
])
def test_byte_range_hostil_se_marca_invalido_sin_lanzar(tmp_path, rango):
    pdf = pikepdf.new()
    pdf.add_blank_page()
    sig = pdf.make_indirect(Dictionary(Type=Name.Sig, ByteRange=Array(rango), Contents=String(b"\x01" * 8)))
    campo = pdf.make_indirect(Dictionary(FT=Name.Sig, V=sig))
    pdf.Root.AcroForm = Dictionary(Fields=Array([campo]))
    ruta = tmp_path / "h.pdf"
    pdf.save(ruta)
    info = firmas.detectar_firmas(ruta)
    assert info["firmado"] is True
    assert info["firmas"][0]["byte_range_valido"] is False
    assert info["firmas"][0]["cubre_hasta_el_final"] is None


def test_ciclo_en_kids_y_anidamiento_profundo_terminan(tmp_path):
    pdf = pikepdf.new()
    pdf.add_blank_page()
    a = pdf.make_indirect(Dictionary(T=String("a")))
    b = pdf.make_indirect(Dictionary(T=String("b"), Kids=Array([a])))
    a.Kids = Array([b])                                      # ciclo a -> b -> a
    # cadena profunda de 200 niveles que termina en una firma
    sig = pdf.make_indirect(Dictionary(Type=Name.Sig, ByteRange=Array([0, 1, 2, 3])))
    hoja = pdf.make_indirect(Dictionary(FT=Name.Sig, V=sig))
    nodo = hoja
    for _ in range(200):
        nodo = pdf.make_indirect(Dictionary(Kids=Array([nodo])))
    pdf.Root.AcroForm = Dictionary(Fields=Array([a, nodo]))
    ruta = tmp_path / "ciclo.pdf"
    pdf.save(ruta)
    info = firmas.detectar_firmas(ruta)                      # no cuelga ni lanza
    assert info["n_firmas"] == 0 or info["firmado"]          # la hoja a 200 niveles queda fuera del tope


def test_miles_de_campos_respeta_el_tope(tmp_path):
    pdf = pikepdf.new()
    pdf.add_blank_page()
    campos = [pdf.make_indirect(Dictionary(FT=Name.Tx, T=String(str(i)))) for i in range(12000)]
    pdf.Root.AcroForm = Dictionary(Fields=Array(campos))
    ruta = tmp_path / "muchos.pdf"
    pdf.save(ruta)
    assert firmas.detectar_firmas(ruta)["firmado"] is False


def test_archivo_corrupto_devuelve_error_sin_lanzar(tmp_path):
    ruta = tmp_path / "roto.pdf"
    ruta.write_bytes(b"%PDF-1.7\nesto no es un pdf valido \x00\xff" * 3)
    info = firmas.detectar_firmas(ruta)
    assert info["firmado"] is False and "error" in info


def test_firma_con_estructura_rota_se_detecta_por_los_bytes(tmp_path):
    ruta = tmp_path / "raro.pdf"
    ruta.write_bytes(b"%PDF-1.7\n1 0 obj\n<< /Type /Sig /ByteRange [0 1 2 3] >>\nendobj\n garbage")
    info = firmas.detectar_firmas(ruta)
    assert info["firmado"] is True and info["deteccion"] == "bytes" and info["n_firmas"] == 1


def test_pista_partida_entre_bloques_se_cuenta_una_vez(tmp_path):
    ruta = tmp_path / "bloques.pdf"
    ruta.write_bytes(b"x" * ((1 << 20) - 4) + b"/ByteRange" + b"y" * 50)
    assert firmas._contar_pista(ruta) == 1


def test_anotar_documento_avisa_cuando_la_salida_reescribe(tmp_path, caplog):
    ruta = _pdf_firmado(tmp_path / "a.pdf", certificacion=True)
    doc = Documento(paginas=[], ruta=str(ruta), version_pipeline="t")
    with pytest.warns(firmas.FirmaInvalidadaWarning, match="reescribe"):
        info = firmas.anotar_documento(doc, ruta, reescribe=True)
    assert doc.diagnostico["firmas"]["invalida_al_reescribir"] is True and info["certificacion"]


def test_anotar_documento_sin_reescribir_solo_deja_el_campo(tmp_path):
    ruta = _pdf_firmado(tmp_path / "b.pdf")
    doc = Documento(paginas=[], ruta=str(ruta), version_pipeline="t")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        firmas.anotar_documento(doc, ruta, reescribe=False)
    assert doc.diagnostico["firmas"]["invalida_al_reescribir"] is False


def test_pdf_sin_firma_o_imagen_no_deja_campo(tmp_path):
    pdf = pikepdf.new()
    pdf.add_blank_page()
    ruta = tmp_path / "n.pdf"
    pdf.save(ruta)
    doc = Documento(paginas=[], ruta=str(ruta), version_pipeline="t")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        firmas.anotar_documento(doc, ruta, reescribe=True)
        firmas.anotar_documento(doc, tmp_path / "foto.png", reescribe=True)
    assert "firmas" not in doc.diagnostico


def test_el_json_del_documento_lleva_las_firmas(tmp_path):
    import json
    from dataclasses import asdict

    ruta = _pdf_firmado(tmp_path / "j.pdf")
    doc = Documento(paginas=[], ruta=str(ruta), version_pipeline="t")
    firmas.anotar_documento(doc, ruta)
    assert json.loads(json.dumps(asdict(doc)))["diagnostico"]["firmas"]["n_firmas"] == 1


# ------------------------------------------------- de punta a punta (con modelos)

@pytest.mark.slow
def test_e2e_pdf_buscable_de_un_pdf_firmado_avisa_y_lo_deja_en_el_documento(tmp_path):
    from legereocr import Legere

    pytest.importorskip("pypdfium2")
    ruta = _pdf_firmado(tmp_path / "firmado.pdf")
    try:
        ocr = Legere(perfil="minimo")
    except Exception as exc:                      # sin modelos en este entorno
        pytest.skip(f"sin modelos: {exc}")
    with ocr:
        try:
            with pytest.warns(firmas.FirmaInvalidadaWarning):
                doc = ocr.pdf_buscable(str(ruta), str(tmp_path / "salida.pdf"))
        except Exception as exc:
            if type(exc).__name__ == "ModelosFaltantesError":
                pytest.skip("sin modelos")
            raise
        analisis = ocr.analizar(str(ruta))
    assert doc.diagnostico["firmas"]["invalida_al_reescribir"] is True
    assert analisis.diagnostico["firmas"]["invalida_al_reescribir"] is False
    assert analisis.paginas[0].calidad["en_blanco"] is True

"""Anonimización verificable: amenazas plantadas en PDFs SINTÉTICOS y PoC de recuperación sobre la salida.

Cada amenaza se planta en el origen y se intenta recuperar de la salida con herramientas independientes del
verificador (bytes crudos, todos los flujos descomprimidos con pikepdf, texto de pypdfium2, render píxel a píxel).
Además, controles negativos: el verificador DEBE detectar las redacciones fallidas clásicas.
"""

from __future__ import annotations

import io
import json
import math
import logging
import re
import time
import warnings
import zlib

import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pytest
from pikepdf import Array, Dictionary, Name, Pdf, Stream, String

from legereocr import anclaje
from legereocr import anonimizar as anon
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

DPI = 200.0
ESC = DPI / 72.0
SECRETO = "Ana Sintetica Prueba"
CEDULA = "1098765432"
CORREO = "ana.prueba@ejemplo-sintetico.co"
CONTRATO = "202600000926"            # número sintético del proyecto: NO se oculta (control de utilidad)
LINEAS = [
    (72, 700, f"Nombre: {SECRETO}"),
    (72, 670, f"Documento: {CEDULA}"),
    (72, 640, f"Correo: {CORREO}"),
    (72, 610, f"Numero {CONTRATO} vigente"),
]


def _contenido(lineas, extra: bytes = b"") -> bytes:
    partes = [b"BT /F1 14 Tf"]
    for x, y, t in lineas:
        partes.append(f"1 0 0 1 {x} {y} Tm ({t}) Tj".encode("latin-1"))
    partes.append(b"ET")
    return b"\n".join(partes) + b"\n" + extra


def _pdf_base(lineas=LINEAS, extra: bytes = b"") -> Pdf:
    pdf = Pdf.new()
    pagina = pdf.add_blank_page(page_size=(612, 792))
    fuente = pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
    pagina.obj.Resources = Dictionary(Font=Dictionary(F1=fuente))
    pagina.obj.Contents = pdf.make_indirect(Stream(pdf, _contenido(lineas, extra)))
    return pdf


def _hostil(ruta, *, incremental: bool = True):
    """Origen con el SECRETO plantado en todos los escondites conocidos."""
    oculto = b"BT /F1 10 Tf 3 Tr 1 0 0 1 72 500 Tm (" + SECRETO.encode() + b" oculto) Tj ET\n"
    pdf = _pdf_base(extra=oculto)
    pagina = pdf.pages[0]
    pdf.docinfo["/Title"] = SECRETO
    pdf.docinfo["/Author"] = CEDULA
    with pdf.open_metadata(set_pikepdf_as_editor=False) as meta:
        meta["dc:creator"] = [SECRETO]
    nota = pdf.make_indirect(Dictionary(Type=Name.Annot, Subtype=Name.Text, Rect=[300, 300, 320, 320],
                                        Contents=String(SECRETO), T=String(CORREO)))
    campo = pdf.make_indirect(Dictionary(Type=Name.Annot, Subtype=Name.Widget, FT=Name.Tx, T=String("campo"),
                                         V=String(CEDULA), Rect=[300, 200, 500, 220]))
    pagina.obj.Annots = Array([nota, campo])
    pdf.Root.AcroForm = Dictionary(Fields=Array([campo]))
    adjunto = Stream(pdf, f"{SECRETO} {CEDULA}".encode())
    adjunto.Type = Name.EmbeddedFile
    spec = Dictionary(Type=Name.Filespec, F=String(f"{SECRETO}.txt"),
                      EF=Dictionary(F=pdf.make_indirect(adjunto)))
    js = Dictionary(S=Name.JavaScript, JS=String(f"app.alert('{CEDULA}')"))
    pdf.Root.Names = Dictionary(EmbeddedFiles=Dictionary(Names=Array([String("a"), pdf.make_indirect(spec)])),
                                JavaScript=Dictionary(Names=Array([String("j"), pdf.make_indirect(js)])))
    pdf.Root.OpenAction = pdf.make_indirect(js)
    marcador = pdf.make_indirect(Dictionary(Title=String(SECRETO)))
    pdf.Root.Outlines = pdf.make_indirect(Dictionary(Type=Name.Outlines, First=marcador, Last=marcador, Count=1))
    marcador.Parent = pdf.Root.Outlines
    miniatura = Stream(pdf, (SECRETO.encode() * 40)[:48 * 16])
    miniatura.Width, miniatura.Height, miniatura.BitsPerComponent = 48, 16, 8
    miniatura.ColorSpace = Name.DeviceGray
    pagina.obj.Thumb = pdf.make_indirect(miniatura)
    # imagen en otra resolución, no usada por el contenido, con el secreto en sus bytes
    otra = Stream(pdf, (CEDULA.encode() * 200)[:64 * 30])
    otra.Type, otra.Subtype = Name.XObject, Name.Image
    otra.Width, otra.Height, otra.BitsPerComponent, otra.ColorSpace = 64, 30, 8, Name.DeviceGray
    pagina.obj.Resources.XObject = Dictionary(ImOtra=pdf.make_indirect(otra))
    pdf.save(ruta)
    if incremental:
        # revisión incremental A MANO (qpdf siempre reescribe): el contenido viejo, con el secreto oculto, queda en
        # el archivo; la revisión nueva reemplaza el flujo de contenido y añade un objeto huérfano con el secreto
        with pikepdf.open(ruta) as pdf2:
            num = pdf2.pages[0].obj.Contents.objgen[0]
            raiz = pdf2.Root.objgen[0]
            tam = int(pdf2.trailer.Size)
        crudo = ruta.read_bytes()
        previo = int(re.findall(rb"startxref\s+(\d+)", crudo)[-1])
        limpio = _contenido(LINEAS)
        obj1 = b"%d 0 obj\n<< /Length %d >>\nstream\n" % (num, len(limpio)) + limpio + b"\nendstream\nendobj\n"
        obj2 = b"%d 0 obj\n(" % tam + SECRETO.encode() + b" huerfano)\nendobj\n"
        o1 = len(crudo) + 1
        o2 = o1 + len(obj1)
        xref = b"xref\n%d 1\n%010d 00000 n \n%d 1\n%010d 00000 n \n" % (num, o1, tam, o2)
        cola = b"trailer\n<< /Size %d /Root %d 0 R /Prev %d >>\nstartxref\n%d\n%%%%EOF\n" % (
            tam + 1, raiz, previo, o2 + len(obj2))
        ruta.write_bytes(crudo + b"\n" + obj1 + obj2 + xref + cola)


def _documento(ruta, sin_ocultos: bool = True) -> Documento:
    """Documento «nativo» desde las cajas de caracteres de pdfium (lo que haría la ingesta), en px a 200 dpi."""
    doc = pdfium.PdfDocument(str(ruta))
    paginas = []
    for n in range(len(doc)):
        pg = doc[n]
        w, h = pg.get_size()
        tp = pg.get_textpage()
        lineas: list[Linea] = []
        palabras: list[Palabra] = []
        actual, cajas = "", []

        def cerrar_palabra():
            nonlocal actual, cajas
            if actual:
                x0 = min(c[0] for c in cajas); x1 = max(c[2] for c in cajas)
                y0 = min(c[1] for c in cajas); y1 = max(c[3] for c in cajas)
                palabras.append(Palabra(actual, (x0, y0, x1, y1), 0.99))
            actual, cajas = "", []

        def cerrar_linea():
            cerrar_palabra()
            if palabras:
                caja = (min(p.caja[0] for p in palabras), min(p.caja[1] for p in palabras),
                        max(p.caja[2] for p in palabras), max(p.caja[3] for p in palabras))
                lineas.append(Linea(" ".join(p.texto for p in palabras), caja, 0.99, list(palabras)))
                palabras.clear()

        for k in range(tp.count_chars()):
            c = tp.get_text_range(k, 1)
            if c in "\r\n":
                cerrar_linea()
                continue
            if not c.strip():
                cerrar_palabra()
                continue
            l, b, r, t = tp.get_charbox(k)
            actual += c
            cajas.append((l * ESC, (h - t) * ESC, r * ESC, (h - b) * ESC))
        cerrar_linea()
        tp.close()
        if sin_ocultos:
            lineas = [li for li in lineas if "oculto" not in li.texto]
        paginas.append(Pagina(indice=n, ancho=round(w * ESC), alto=round(h * ESC), lineas=lineas,
                              transformacion=Transformacion(), origen_texto="nativo",
                              diagnostico={"dpi_efectivo": DPI, "ancho_pt": w, "alto_pt": h}))
    doc.close()
    return Documento(paginas=paginas, ruta="origen.pdf", version_pipeline="test")


def _render(ruta, escala=ESC) -> np.ndarray:
    doc = pdfium.PdfDocument(str(ruta))
    try:
        return doc[0].render(scale=escala).to_numpy()[:, :, :3].astype(np.int16)
    finally:
        doc.close()


def _variantes(secreto: str) -> list[bytes]:
    v = [secreto.encode("latin-1"), secreto.encode("utf-16-be"), secreto.encode("utf-16-be").hex().encode(),
         secreto.encode("utf-16-be").hex().upper().encode(), secreto.encode().hex().encode()]
    return v


def _poc_recuperar(ruta, secretos) -> list[str]:
    """Todo intento de recuperar un secreto de la salida, independiente del verificador. Devuelve hallazgos."""
    hallazgos = []
    crudo = ruta.read_bytes()
    for s in secretos:
        if any(x in crudo for x in _variantes(s)):
            hallazgos.append("bytes crudos")
    with pikepdf.open(ruta) as pdf:
        for obj in pdf.objects:
            if isinstance(obj, pikepdf.Stream):
                try:
                    datos = obj.read_bytes()
                except Exception:
                    datos = obj.read_raw_bytes()
                for s in secretos:
                    if any(x in datos for x in _variantes(s)):
                        hallazgos.append("flujo descomprimido")
            elif isinstance(obj, pikepdf.String):
                for s in secretos:
                    if s in str(obj):
                        hallazgos.append("cadena")
        claves = set(pdf.Root.keys())
        for prohibida in ("/AcroForm", "/Names", "/OpenAction", "/Outlines", "/AA"):
            if prohibida in claves:
                hallazgos.append(f"catálogo {prohibida}")
        for pg in pdf.pages:
            for prohibida in ("/Annots", "/Thumb", "/AA", "/PieceInfo"):
                if prohibida in pg.obj:
                    hallazgos.append(f"página {prohibida}")
        if "/Info" in pdf.trailer:
            hallazgos.append("Info")
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", crudo, re.S):   # también flujos que pikepdf no listara
        try:
            datos = zlib.decompress(m.group(1))
        except zlib.error:
            continue
        for s in secretos:
            if any(x in datos for x in _variantes(s)):
                hallazgos.append("flujo crudo zlib")
    doc = pdfium.PdfDocument(str(ruta))
    texto = "".join(doc[n].get_textpage().get_text_range() for n in range(len(doc)))
    doc.close()
    plano = re.sub(r"\W", "", texto).lower()
    for s in secretos:
        if re.sub(r"\W", "", s).lower() in plano:
            hallazgos.append("texto pdfium")
    if crudo.count(b"%%EOF") != 1:
        hallazgos.append("revisiones")
    return hallazgos


@pytest.fixture()
def hostil(tmp_path):
    ruta = tmp_path / "origen.pdf"
    _hostil(ruta)
    return ruta


# ------------------------------------------------------------------ detectores


@pytest.mark.parametrize("texto,esperado", [
    ("escriba a ana.prueba@ejemplo.co hoy", ["ana.prueba@ejemplo.co"]),
    ("correo ana @ ejemplo . com", ["ana @ ejemplo . com"]),
    ("sin correo aquí", []),
])
def test_detector_correo(texto, esperado):
    assert [texto[a:b] for a, b in anon.detectar_correo(texto)] == esperado


def test_detector_telefono_y_no_montos():
    assert anon.detectar_telefono("Tel. +57 300 123 4567 fin")
    assert anon.detectar_telefono("(601) 555 1234")
    assert not anon.detectar_telefono("valor $ 3.500.000")
    assert not anon.detectar_telefono("año 2026")


def test_detector_identificacion():
    t = "CC 1.098.765.432 y monto $ 1.234.567 y 98765432-1 y 12345"
    hallados = [t[a:b] for a, b in anon.detectar_identificacion(t)]
    assert "1.098.765.432" in hallados and "98765432-1" in hallados
    assert "1.234.567" not in hallados and "12345" not in hallados


def test_detector_iban_y_tarjeta_con_checksum():
    assert anon.detectar_iban("cuenta GB82 WEST 1234 5698 7654 32 ok")
    assert not anon.detectar_iban("cuenta GB82 WEST 1234 5698 7654 33 ok")       # mod 97 falla
    assert anon.detectar_tarjeta("tarjeta 4111 1111 1111 1111 vence")
    assert not anon.detectar_tarjeta("tarjeta 4111 1111 1111 1112 vence")       # Luhn falla
    assert anon.detectar_tarjeta("4111-1111-1111-1111 2026")                    # corrida con más grupos


def test_detectores_lineales_ante_entrada_hostil():
    hostiles = ["1 " * 100_000, "a@" + "b." * 50_000, "+" + "1-" * 60_000, "GB82" + " WEST" * 40_000,
                "9" * 200_000]
    t0 = time.perf_counter()
    for h in hostiles:
        for f in anon.DETECTORES.values():
            f(h)
    assert time.perf_counter() - t0 < 20


def test_detector_desconocido_y_nucleo_sin_dominio():
    with pytest.raises(ValueError, match="detector desconocido"):
        anon.resolver_detectores(["inexistente"])
    fuente = (anon.__file__)
    contenido = open(fuente, encoding="utf-8").read()
    assert not re.search(r"CONTRATO|NIT|MUNICIPIO|CDP", contenido)


def test_detector_del_dominio():
    from legereocr.dominios import es_legal
    nit = "901.234.567-7"                       # DV válido (NIT sintético)
    assert es_legal.nit_valido(nit)
    det = es_legal.DETECTORES_ANONIMIZACION["nit"]
    texto = f"Proveedor {nit} y otro 901.234.567-5"
    assert [texto[a:b] for a, b in det(texto)] == [nit]


# ------------------------------------------------------------------ amenazas plantadas en el PDF


def test_pdf_hostil_sin_residuos(hostil, tmp_path):
    doc = _documento(hostil)
    salida = tmp_path / "anon.pdf"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = anon.anonimizar(doc, hostil, salida, valores=[SECRETO, CEDULA], detectores=["correo"])
    inf = res.informe
    # control positivo: la misma PoC SÍ recupera el secreto del origen por todas las vías plantadas
    assert {"bytes crudos", "catálogo /AcroForm", "catálogo /Names", "catálogo /OpenAction", "catálogo /Outlines",
            "página /Annots", "página /Thumb", "revisiones", "texto pdfium", "flujo descomprimido"} <= set(
        _poc_recuperar(hostil, [SECRETO, CEDULA, CORREO]))
    assert inf["verificacion"]["ok"], inf["verificacion"]["residuos"]
    assert all(e == "ok" for k, e in inf["verificacion"]["comprobaciones"].items() if k != "reocr")
    assert [v["estado"] for v in inf["valores"]] == ["ubicado", "ubicado"] and inf["detectores"]["correo"] == 1
    assert _poc_recuperar(salida, [SECRETO, CEDULA, CORREO, "oculto", "huerfano"]) == []
    # la utilidad sobrevive: lo no sensible sigue buscable
    d = pdfium.PdfDocument(str(salida))
    texto = d[0].get_textpage().get_text_range()
    d.close()
    assert CONTRATO in texto and "Nombre" in texto and "Correo" in texto
    # JSON anonimizado: marcador en su lugar, ningún secreto, ninguna ruta del origen
    js = json.dumps(anon.asdict(res.documento), ensure_ascii=False)
    assert SECRETO not in js and CEDULA not in js and CORREO not in js and "origen.pdf" not in js
    assert anon.MARCADOR in anon.texto_plano(res.documento) and CONTRATO in anon.texto_plano(res.documento)
    assert res.documento.ruta == "anon.pdf"


def _mascara_tinta(ruta_con, ruta_sin) -> np.ndarray:
    a, b = _render(ruta_con), _render(ruta_sin)
    return np.abs(a - b).max(axis=2) > 0


def test_glifos_quemados_sin_resto_de_tinta(tmp_path):
    """Toda la tinta del secreto (render con y sin él, diferencia píxel a píxel) queda bajo el relleno."""
    con, sin = tmp_path / "con_secreto.pdf", tmp_path / "sin_secreto.pdf"
    _pdf_base().save(con)
    _pdf_base([l if SECRETO not in l[2] else (l[0], l[1], "Nombre:") for l in LINEAS]).save(sin)
    mascara = _mascara_tinta(con, sin)
    assert mascara.sum() > 500                                   # el secreto deja tinta medible
    salida = tmp_path / "anon.pdf"
    res = anon.anonimizar(_documento(con), con, salida, valores=[SECRETO], dpi=DPI)
    assert res.ok
    out = _render(salida)
    resto = out[mascara]                                         # píxeles donde había tinta del secreto
    assert float(np.abs(resto).max()) <= 40                      # todos ≈ negro (relleno), con margen JPEG


def test_modos_presentable_mrc_y_pdfa(tmp_path):
    origen = tmp_path / "o.pdf"
    _pdf_base().save(origen)
    doc = _documento(origen)
    for p in doc.paginas:
        p.origen_texto = "ocr"
    imagen = _render(origen).astype(np.uint8).copy()     # «imagen corregida» = el render (BGR)
    for kw in ({"modo": "presentable"}, {"modo": "presentable", "mrc_lite": True},
               {"modo": "fiel", "pdfa": True}, {"modo": "presentable", "pdfa": True, "relleno": (255, 255, 255)}):
        salida = tmp_path / f"anon-{len(list(tmp_path.iterdir()))}.pdf"
        res = anon.anonimizar(doc, origen, salida, valores=[SECRETO, CEDULA], imagenes={0: imagen}, **kw)
        assert res.ok, (kw, res.informe["verificacion"]["residuos"])
        assert _poc_recuperar(salida, [SECRETO, CEDULA]) == [], kw
        if kw.get("pdfa"):
            with pikepdf.open(salida) as pdf:
                xmp = pdf.Root.Metadata.read_bytes()
                assert b"pdfaid" in xmp and SECRETO.encode() not in xmp


def test_cajas_explicitas_y_anclajes(tmp_path):
    origen = tmp_path / "o.pdf"
    _pdf_base().save(origen)
    doc = _documento(origen)
    a = anclaje.ubicar(doc, CEDULA).a_dict()                     # salida de 'legere ubicar'
    linea = next(l for l in doc.paginas[0].lineas if CORREO in l.texto)
    caja = linea.palabras[-1].caja
    salida = tmp_path / "anon.pdf"
    res = anon.anonimizar(doc, origen, salida, anclajes=[a], cajas=[(0, caja)])
    assert res.ok
    assert res.informe["por_origen"].get("anclaje") and res.informe["por_origen"].get("caja")
    assert _poc_recuperar(salida, [CEDULA, CORREO]) == []
    with pytest.raises(ValueError, match="caja #0") as exc:
        anon.anonimizar(doc, origen, tmp_path / "x.pdf", cajas=[(0, (float("nan"), 0, 10, 10))])
    assert "nan" not in str(exc.value).lower()


def test_secreto_en_formato_distinto_igual_se_quema(tmp_path):
    """El LLM da '1.098.765.432' y el documento dice '1098765432' (o al revés): barrido + ubicar lo cubren."""
    origen = tmp_path / "o.pdf"
    _pdf_base().save(origen)
    salida = tmp_path / "anon.pdf"
    res = anon.anonimizar(_documento(origen), origen, salida, valores=["1.098.765.432"])
    assert res.ok and res.informe["valores"][0]["estado"] == "ubicado"
    assert _poc_recuperar(salida, [CEDULA]) == []


def test_pagina_ilegible_se_quema_entera(tmp_path):
    origen = tmp_path / "o.pdf"
    _pdf_base().save(origen)
    doc = _documento(origen)
    doc.paginas[0].diagnostico["error"] = "RuntimeError: sintético"
    salida = tmp_path / "anon.pdf"
    res = anon.anonimizar(doc, origen, salida, valores=[SECRETO])
    assert res.ok and res.informe["paginas_quemadas_enteras"] == [0]
    out = _render(salida, escala=1.0)
    assert float(np.abs(out).max()) <= 30                     # página entera en negro


def test_anotacion_visible_no_pasa_a_los_pixeles(tmp_path):
    """Una nota FreeText con apariencia dibujada (texto que la capa nativa no trae) no se re-renderiza."""
    origen = tmp_path / "o.pdf"
    pdf = _pdf_base()
    ap = Stream(pdf, b"0 g 0 0 200 40 re f")
    ap.Type, ap.Subtype, ap.BBox = Name.XObject, Name.Form, [0, 0, 200, 40]
    nota = pdf.make_indirect(Dictionary(Type=Name.Annot, Subtype=Name.FreeText, Rect=[300, 100, 500, 140],
                                        Contents=String("Nota privada 5550001"), DA=String("0 g /Helv 12 Tf"),
                                        AP=Dictionary(N=pdf.make_indirect(ap))))
    pdf.pages[0].obj.Annots = Array([nota])
    pdf.save(origen)
    assert float(_render(origen)[int((792 - 120) * ESC), int(400 * ESC)].max()) < 40     # el origen la dibuja
    salida = tmp_path / "anon.pdf"
    res = anon.anonimizar(_documento(origen), origen, salida, valores=[CEDULA])
    assert res.ok
    assert float(_render(salida)[int((792 - 120) * ESC), int(400 * ESC)].min()) > 200    # la salida no
    assert _poc_recuperar(salida, ["Nota privada 5550001"]) == []


def test_firma_digital_se_avisa_y_desaparece(tmp_path):
    origen = tmp_path / "firmado.pdf"
    pdf = _pdf_base()
    firma = pdf.make_indirect(Dictionary(Type=Name.Sig, Filter=Name("/Adobe.PPKLite"),
                                         SubFilter=Name("/adbe.pkcs7.detached"),
                                         ByteRange=Array([0, 10, 20, 30]), Contents=String(b"\x00" * 16),
                                         Name=String(SECRETO)))
    campo = pdf.make_indirect(Dictionary(FT=Name.Sig, T=String("Firma1"), V=firma, Type=Name.Annot,
                                         Subtype=Name.Widget, Rect=[0, 0, 0, 0]))
    pdf.Root.AcroForm = Dictionary(Fields=Array([campo]), SigFlags=3)
    pdf.save(origen)
    salida = tmp_path / "anon.pdf"
    from legereocr.ingesta.firmas import FirmaInvalidadaWarning
    with pytest.warns(FirmaInvalidadaWarning):
        res = anon.anonimizar(_documento(origen), origen, salida, valores=[SECRETO])
    assert res.ok and res.informe["firma"] == {"firmado": True, "n_firmas": 1, "eliminada": True}
    assert _poc_recuperar(salida, [SECRETO]) == []


# ------------------------------------------------------------------ el verificador no es vacuo


def _verif(ruta, zonas=None, secretos=(SECRETO,)):
    return anon.verificar_pdf(ruta, list(secretos), zonas)


def test_verificador_detecta_rectangulo_encima(tmp_path):
    """La redacción fallida clásica: caja negra dibujada ENCIMA, texto debajo."""
    ruta = tmp_path / "mala.pdf"
    _pdf_base(extra=b"0 g 60 690 400 30 re f\n").save(ruta)
    zona = [[(60, 792 - 720, 460, 792 - 690)]]
    v = _verif(ruta, zona)
    tipos = {r["tipo"] for r in v["residuos"]}
    assert not v["ok"] and {"texto", "estructura"} <= tipos


def test_verificador_detecta_huerfano_revision_info_y_pixeles(tmp_path, hostil):
    v = _verif(hostil, [[(60, 80, 400, 110)]])
    tipos = {r["tipo"] for r in v["residuos"]}
    assert {"revision_unica", "estructura", "metadatos", "texto", "pixeles"} <= tipos
    # objeto huérfano: qpdf no los escribe, así que se cuenta sobre el PDF abierto (misma función del verificador)
    limpio = tmp_path / "limpio.pdf"
    res = anon.anonimizar(_documento(hostil), hostil, limpio, valores=[SECRETO])
    assert res.ok
    with pikepdf.open(limpio) as pdf:
        assert anon.contar_huerfanos(pdf) == 0
        pdf.make_indirect(String(SECRETO))
        pdf.make_indirect(Stream(pdf, SECRETO.encode()))
        assert anon.contar_huerfanos(pdf) >= 2
    # un objeto con el secreto añadido al final del archivo (revisión nueva) tampoco pasa
    crudo = limpio.read_bytes()
    anexo = b"\n77 0 obj\n(" + SECRETO.encode() + b")\nendobj\n%%EOF\n"
    (tmp_path / "anexo.pdf").write_bytes(crudo + anexo)
    assert not anon.verificar_pdf(tmp_path / "anexo.pdf", [SECRETO], None)["ok"]


def test_no_publica_si_la_verificacion_falla(tmp_path, monkeypatch):
    origen = tmp_path / "o.pdf"
    _pdf_base().save(origen)
    monkeypatch.setattr(anon, "quemar", lambda imagen, cajas, relleno=(0, 0, 0): np.array(imagen, copy=True))
    salida = tmp_path / "anon.pdf"
    with pytest.raises(anon.AnonimizacionError) as exc:
        anon.anonimizar(_documento(origen), origen, salida, valores=[SECRETO])
    assert not salida.exists() and list(tmp_path.glob(".anon*")) == []
    assert {r["tipo"] for r in exc.value.informe["verificacion"]["residuos"]} == {"pixeles"}
    assert SECRETO not in str(exc.value) and SECRETO not in json.dumps(exc.value.informe)


def test_logs_informe_y_errores_sin_valores(tmp_path, caplog):
    origen = tmp_path / "o.pdf"
    _pdf_base().save(origen)
    caplog.set_level(logging.DEBUG)
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        res = anon.anonimizar(_documento(origen), origen, tmp_path / "anon.pdf",
                              valores=[SECRETO, CEDULA, "valor que no existe en el doc", "x" * 5000],
                              detectores=["correo", "identificacion"])
    volcado = caplog.text + json.dumps(res.informe, ensure_ascii=False) + " ".join(str(a.message) for a in avisos)
    for s in (SECRETO, CEDULA, CORREO, "valor que no existe", "xxxxxxxx"):
        assert s not in volcado
    assert [v["estado"] for v in res.informe["valores"]][2:] == ["no_ubicado", "invalido"]
    assert "no se ubicaron" in caplog.text


# ------------------------------------------------------------------ entrada hostil


def test_entrada_hostil_limites(tmp_path, monkeypatch):
    origen = tmp_path / "o.pdf"
    _pdf_base().save(origen)
    doc = _documento(origen)
    with pytest.raises(ValueError, match="demasiados"):
        anon.planificar(doc, valores=["a"] * (anon.MAX_VALORES + 1))
    with pytest.raises(ValueError, match="origen"):
        anon.anonimizar(doc, origen, origen, valores=[SECRETO])
    monkeypatch.setenv("LEGERE_MAX_PIXELS", "1000")
    from legereocr.limites import SeguridadError
    with pytest.raises(SeguridadError):
        anon.anonimizar(doc, origen, tmp_path / "a.pdf", valores=[SECRETO])
    assert not (tmp_path / "a.pdf").exists() and list(tmp_path.glob(".a.anon*")) == []


def test_solo_texto_para_llm(tmp_path):
    origen = tmp_path / "o.pdf"
    _pdf_base().save(origen)
    res = anon.anonimizar(_documento(origen), valores=[SECRETO], detectores=["correo", "identificacion"])
    texto = anon.texto_plano(res.documento)
    assert SECRETO not in texto and CORREO not in texto and CEDULA not in texto
    assert res.ok and res.salida is None


def test_cli_anonimizar_con_documento(tmp_path, capsys):
    from legereocr import cli
    origen = tmp_path / "o.pdf"
    _pdf_base().save(origen)
    doc_json = tmp_path / "doc.json"
    doc_json.write_text(json.dumps(cli._documento_json(_documento(origen))), encoding="utf-8")
    valores = tmp_path / "valores.json"
    valores.write_text(json.dumps({"persona": {"nombre": SECRETO, "id": CEDULA}}), encoding="utf-8")
    salida, informe, texto = tmp_path / "anon.pdf", tmp_path / "inf.json", tmp_path / "t.txt"
    codigo = cli.main(["anonimizar", str(origen), "-o", str(salida), "--documento", str(doc_json),
                       "--valores", str(valores), "--detector", "correo", "--sin-reocr",
                       "--informe", str(informe), "--texto", str(texto)])
    salida_consola = capsys.readouterr()
    assert codigo == 0
    assert _poc_recuperar(salida, [SECRETO, CEDULA, CORREO]) == []
    assert json.loads(informe.read_text(encoding="utf-8"))["verificacion"]["ok"]
    for s in (SECRETO, CEDULA, CORREO):
        assert s not in salida_consola.out + salida_consola.err + informe.read_text(encoding="utf-8")
        assert s not in texto.read_text(encoding="utf-8")


# ------------------------------------------------------------------ e2e con modelos (lento)


@pytest.mark.slow
def test_e2e_escaneo_sintetico_con_reocr(tmp_path):
    from PIL import Image, ImageDraw, ImageFont
    from legereocr import Legere
    img = Image.new("RGB", (1700, 1100), "white")
    dib = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype("arial.ttf", 42)
    except OSError:
        fuente = ImageFont.load_default()
    for i, t in enumerate([f"Nombre: {SECRETO}", f"Cedula {CEDULA}", f"Correo {CORREO}",
                           f"Contrato {CONTRATO} vigente"]):
        dib.text((90, 120 + i * 120), t, fill="black", font=fuente)
    origen = tmp_path / "escaneo.png"
    img.save(origen, dpi=(200, 200))
    with Legere() as ocr:
        for modo in ("fiel", "presentable"):
            salida = tmp_path / f"anon-{modo}.pdf"
            res = ocr.anonimizar(origen, salida, valores=[SECRETO, CEDULA], detectores=["correo"], modo=modo)
            v = res.informe["verificacion"]
            assert [x["estado"] for x in res.informe["valores"]] == ["ubicado", "ubicado"]
            assert res.informe["detectores"]["correo"] == 1
            assert v["ok"] and v["comprobaciones"]["reocr"] == "ok", v["residuos"]
            assert _poc_recuperar(salida, [SECRETO, CEDULA, CORREO]) == []
            assert CONTRATO in anon.texto_plano(res.documento)


# ------------------------------------------------------------------ segunda revisión adversarial


def _doc_sintetico(textos, conf=0.5) -> Documento:
    lineas = []
    for i, t in enumerate(textos):
        y, x, palabras = 50 + i * 60, 50, []
        for w in t.split(" "):
            palabras.append(Palabra(w, (x, y, x + 20 * len(w), y + 40), conf))
            x += 20 * len(w) + 15
        lineas.append(Linea(t, (50, y, x, y + 40), conf, palabras))
    return Documento(paginas=[Pagina(0, 2000, 2000, lineas, Transformacion(), "ocr",
                                     diagnostico={"dpi_efectivo": DPI, "ancho_pt": 720.0, "alto_pt": 720.0})],
                     ruta="x", version_pipeline="test")


def test_segunda_aparicion_mal_leida_tambien_se_quema():
    """Una aparición exacta no impide hallar OTRA mal leída por el OCR (antes, ubicar se detenía en la exacta)."""
    doc = _doc_sintetico([f"Nombre: {SECRETO}", "Firma Ana Sintetica Prueha", f"Ref {CONTRATO}", "Otra 2026000O0926"])
    res = anon.anonimizar(doc, valores=[SECRETO, CONTRATO])
    texto = anon.texto_plano(res.documento)
    assert "Prueha" not in texto and "2026000O0926" not in texto and CONTRATO not in texto
    assert {round(z.caja[1]) for z in anon.planificar(doc, valores=[SECRETO]).zonas} >= {44, 104}
    assert [v["cercanas"] for v in res.informe["valores"]] == [0, 0]       # 0.94 y 0.90: sobre el umbral


@pytest.mark.parametrize("texto,hallado", [
    ("NombreAna Sintetica Prueba", True), ("Ana Sintetica PruebaGomez", True), (f"RefX{CONTRATO}Y", True),
    (f"Ref {CONTRATO[:4]} {CONTRATO[4:8]}.{CONTRATO[8:]}", True), ("ana sintetica prueba", True),
    ("Ana Sintetica Prueda", False),
])
def test_buscador_secreto_pegado_o_con_otro_formato(texto, hallado):
    assert bool(anon._Buscador([SECRETO, CONTRATO]).hallados(texto)) is hallado
    corto = anon._Buscador(["2026"])                            # 4-5 caracteres: solo en bordes de token
    assert corto.hallados("año 2026 fin") and not corto.hallados("x12026y") and not corto.hallados("ref20265")


def test_json_sin_falsos_positivos_por_numeros():
    """Las cajas y confianzas del JSON no son texto: un secreto numérico no «aparece» por concatenarlas."""
    doc = _doc_sintetico(["Texto sin datos"])
    doc.paginas[0].lineas[0].caja = (1234.0, 56.0, 1300.0, 90.0)
    assert anon.verificar_documento(doc, ["12340560"]) == []                 # «1234.0, 56.0» no es texto
    assert anon.verificar_documento(_doc_sintetico([f"Ref {CONTRATO}"]), [CONTRATO])


def _salida_limpia(tmp_path):
    origen = tmp_path / "o.pdf"
    _pdf_base().save(origen)
    salida = tmp_path / "anon.pdf"
    res = anon.anonimizar(_documento(origen), origen, salida, valores=[CONTRATO, SECRETO])
    assert res.ok
    return salida


@pytest.mark.parametrize("plantar", ["actualtext", "metadata_imagen", "imagen_en_linea", "jbig2_globals",
                                     "icc_imagen"])
def test_verificador_ve_escondites_dentro_de_la_salida(tmp_path, plantar):
    """Escondites que la reconstrucción no produce, pero que el verificador debe cazar si algún día aparecen."""
    salida = _salida_limpia(tmp_path)
    mala = tmp_path / "mala.pdf"
    with pikepdf.open(salida) as pdf:
        pg = pdf.pages[0]
        imagen = next(iter(pg.obj.Resources.XObject.values()))
        secreto_hex = ("FEFF" + CONTRATO.encode("utf-16-be").hex()).encode()
        if plantar == "actualtext":
            extra = b"/Span <</ActualText <" + secreto_hex + b">>> BDC EMC\n"
            pg.obj.Contents = pdf.make_indirect(Stream(pdf, pg.obj.Contents.read_bytes() + extra))
        elif plantar == "metadata_imagen":
            imagen.Metadata = pdf.make_indirect(Stream(pdf, f"<x>{CONTRATO}</x>".encode()))
        elif plantar == "imagen_en_linea":
            extra = b"q 8 0 0 8 0 0 cm BI /W 4 /H 1 /CS /G /BPC 8 ID " + CONTRATO[:4].encode() + b" EI Q\n"
            pg.obj.Contents = pdf.make_indirect(Stream(pdf, pg.obj.Contents.read_bytes() + extra))
        elif plantar == "jbig2_globals":
            imagen.DecodeParms = Dictionary(JBIG2Globals=pdf.make_indirect(Stream(pdf, CONTRATO.encode())))
        else:
            icc = pdf.make_indirect(Stream(pdf, b"perfil " + CONTRATO.encode()))
            icc.N = 3
            imagen.ColorSpace = Array([Name.ICCBased, icc])
        pdf.save(mala)
    v = anon.verificar_pdf(mala, [CONTRATO, SECRETO], None)
    assert not v["ok"], plantar
    assert {r["tipo"] for r in v["residuos"]} & {"estructura", "flujos", "texto"}
    assert CONTRATO not in json.dumps(v)


def _con_cropbox(ruta, caja=(100, 150, 512, 692)):
    pdf = _pdf_base([(caja[0] + x, caja[1] + y - 400, t) for x, y, t in LINEAS])
    pdf.pages[0].obj.CropBox = Array(list(caja))
    pdf.save(ruta)
    return caja


def test_cropbox_desplazado_no_publica_zona_corrida(tmp_path):
    """Página con CropBox de origen distinto de (0, 0): si las cajas del Documento no lo restan (la ingesta nativa
    hoy no lo hace), la zona se quema AL LADO del dato. Ni el texto ni los píxeles de la zona lo delatan; la
    cobertura con la geometría del ORIGEN (FPDF_PageToDevice) sí, y la salida no se publica."""
    origen = tmp_path / "recortado.pdf"
    cx0, cy0, _, _ = _con_cropbox(origen)
    doc = _documento(origen)                          # cajas en el espacio de la página, sin restar el origen
    salida = tmp_path / "anon.pdf"
    with pytest.raises(anon.AnonimizacionError) as exc:
        anon.anonimizar(doc, origen, salida, valores=[CONTRATO, CEDULA])
    tipos = {r["tipo"] for r in exc.value.informe["verificacion"]["residuos"]}
    # la tinta del dato también queda fuera de la zona corrida (medida aparte desde la auditoría A3)
    assert "cobertura" in tipos and tipos <= {"cobertura", "tinta"}
    assert not salida.exists() and list(tmp_path.glob(".anon*")) == []
    # control: con la geometría correcta (origen restado) la misma página pasa, cobertura incluida

    def mover(c):
        return c[0] - cx0 * ESC, c[1] + cy0 * ESC, c[2] - cx0 * ESC, c[3] + cy0 * ESC

    for p in doc.paginas:
        for li in p.lineas:
            li.caja = mover(li.caja)
            for w in li.palabras:
                w.caja = mover(w.caja)
    res = anon.anonimizar(doc, origen, salida, valores=[CONTRATO, CEDULA])
    assert res.ok and res.informe["verificacion"]["comprobaciones"]["cobertura"] == "ok"
    assert _poc_recuperar(salida, [CONTRATO, CEDULA]) == []


@pytest.mark.parametrize("rotar", [0, 90, 270])
def test_cropbox_desplazado_con_la_ingesta_real_pasa_la_cobertura(tmp_path, rotar):
    """Con la ingesta corregida (origen de la caja restado), una página de CropBox desplazado, incluso con
    /Rotate, se anonimiza sin que la guarda de cobertura la rechace y sin dejar el dato recuperable."""
    from legereocr import Legere
    origen = tmp_path / "recortado.pdf"
    _con_cropbox(origen)
    if rotar:
        with Pdf.open(origen, allow_overwriting_input=True) as pdf:
            pdf.pages[0].obj.Rotate = rotar
            pdf.save(origen)
    doc = Legere(perfil="minimo", modelos_dir=tmp_path / "sin_modelos", workers=1).analizar(origen)
    assert doc.paginas[0].origen_texto == "nativo"
    salida = tmp_path / "anon.pdf"
    res = anon.anonimizar(doc, origen, salida, valores=[CONTRATO, CEDULA])
    assert res.ok and res.informe["verificacion"]["comprobaciones"]["cobertura"] == "ok"
    assert _poc_recuperar(salida, [CONTRATO, CEDULA]) == []


def test_pdfium_serializado_con_la_ingesta(tmp_path):
    """pdfium no es thread-safe: la anonimización toma el MISMO candado que la ingesta (antes renderizaba y
    verificaba sin él, en paralelo con cualquier otro hilo que ingiriera un PDF)."""
    import threading

    from legereocr.ingesta.pdf import _BLOQUEO_PDFIUM
    origen = tmp_path / "o.pdf"
    _pdf_base().save(origen)
    doc = _documento(origen)
    salida = tmp_path / "anon.pdf"
    resultado: dict = {}
    hilo = threading.Thread(target=lambda: resultado.update(r=anon.anonimizar(doc, origen, salida,
                                                                                valores=[CONTRATO])))
    with _BLOQUEO_PDFIUM:
        hilo.start()
        hilo.join(1.5)
        assert hilo.is_alive() and not salida.exists()       # esperando el candado, sin tocar pdfium
    hilo.join(60)
    assert not hilo.is_alive() and resultado["r"].ok and salida.exists()


def test_texto_de_recorte_pintado_no_publica(tmp_path):
    """Modo 7 (texto como trazado de recorte) + relleno detrás: los glifos se VEN, pero la ingesta lo descarta
    como invisible y no se quema. Sin re-OCR se publicaba con el dato legible; la cobertura lo caza."""
    extra = b"q BT /F1 30 Tf 7 Tr 1 0 0 1 72 400 Tm (" + CONTRATO.encode() + b") Tj ET 0 g 0 0 612 792 re f Q\n"
    origen = tmp_path / "recorte.pdf"
    _pdf_base(LINEAS[:3], extra=extra).save(origen)
    oscuros = _render(origen)[int(377 * ESC):int(397 * ESC), int(72 * ESC):int(300 * ESC)].max(axis=2) < 80
    assert oscuros.sum() > 1000                                      # el número se dibuja
    doc = _documento(origen)
    doc.paginas[0].lineas = [li for li in doc.paginas[0].lineas if CONTRATO not in li.texto.replace(" ", "")]
    with pytest.raises(anon.AnonimizacionError) as exc:
        anon.anonimizar(doc, origen, tmp_path / "anon.pdf", valores=[CONTRATO])
    assert {r["tipo"] for r in exc.value.informe["verificacion"]["residuos"]} == {"cobertura"}
    assert not (tmp_path / "anon.pdf").exists()


# ------------------------------------------- A3: tinta fuera de la caja de carácter de pdfium

_NOMBRES_T3 = {" ": "space", ":": "colon", **{c: c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"}}


def _con_linea_secreta(fuente_extra, operadores: str, secreto: str) -> Pdf:
    pdf = _pdf_base(lineas=[l for l in LINEAS if SECRETO not in l[2]])
    pagina = pdf.pages[0]
    if fuente_extra is not None:
        pagina.obj.Resources.Font.F3 = fuente_extra(pdf)
    extra = f"BT {operadores} 1 0 0 1 72 700 Tm (Nombre: {secreto}) Tj ET\n".encode("latin-1")
    pagina.obj.Contents = pdf.make_indirect(Stream(pdf, pagina.obj.Contents.read_bytes() + extra))
    return pdf


def _fuente_type3_desbordada(pdf: Pdf):
    """Type3 cuyos glifos declaran 0..700 y dibujan una barra hasta 1700 (fuera de su caja)."""
    procs, difs = Dictionary(), [32]
    for c in range(32, 123):
        nombre = _NOMBRES_T3.get(chr(c), f"g{c}")
        difs.append(Name("/" + nombre))
        procs[Name("/" + nombre)] = pdf.make_indirect(Stream(pdf, (
            b"600 0 0 0 500 700 d1 50 0 400 700 re f 200 700 100 1000 re f" if chr(c).strip() else b"600 0 d0")))
    return pdf.make_indirect(Dictionary(
        Type=Name.Font, Subtype=Name.Type3, FontBBox=[0, 0, 600, 700], FontMatrix=[0.001, 0, 0, 0.001, 0, 0],
        CharProcs=procs, Encoding=Dictionary(Type=Name.Encoding, Differences=Array(difs)),
        FirstChar=32, LastChar=122, Widths=[600] * 91, Resources=Dictionary()))


_TINTA_DESBORDADA = {"trazo_10pt": (None, "/F1 14 Tf 2 Tr 10 w"),
                     "type3_fuera_de_bbox": (_fuente_type3_desbordada, "/F3 14 Tf")}


def _origen_desbordado(tmp_path, caso):
    fuente, operadores = _TINTA_DESBORDADA[caso]
    con, sin = tmp_path / f"{caso}_con.pdf", tmp_path / f"{caso}_sin.pdf"
    _con_linea_secreta(fuente, operadores, SECRETO).save(con)
    _con_linea_secreta(fuente, operadores, " " * len(SECRETO)).save(sin)
    return con, _mascara_tinta(con, sin)


@pytest.mark.parametrize("caso", sorted(_TINTA_DESBORDADA))
def test_tinta_fuera_de_la_caja_queda_quemada(tmp_path, caso):
    """Antes: 29 % (trazo de 10 pt) y 21 % (Type3) de la tinta del secreto fuera del relleno, y se publicaba."""
    con, mascara = _origen_desbordado(tmp_path, caso)
    assert mascara.sum() > 5000
    salida = tmp_path / "anon.pdf"
    res = anon.anonimizar(_documento(con), con, salida, valores=[SECRETO], dpi=DPI, relleno=(255, 255, 255))
    assert res.ok
    tinta_visible = _render(salida).max(axis=2) < 128
    assert int((tinta_visible & mascara).sum()) == 0


@pytest.mark.parametrize("caso", sorted(_TINTA_DESBORDADA))
def test_verificador_mide_la_tinta_residual(tmp_path, caso, monkeypatch):
    """Sin la ampliación de las zonas, el verificador ve la tinta fuera y la salida no se publica."""
    con, _ = _origen_desbordado(tmp_path, caso)
    monkeypatch.setattr(anon._Renderizador, "ampliar_por_tinta", lambda self, indice, zonas, *a: zonas)
    with pytest.raises(anon.AnonimizacionError) as exc:
        anon.anonimizar(_documento(con), con, tmp_path / "anon.pdf", valores=[SECRETO], dpi=DPI)
    assert "tinta" in {r["tipo"] for r in exc.value.informe["verificacion"]["residuos"]}
    assert not (tmp_path / "anon.pdf").exists()


def test_tinta_normal_no_quema_lo_vecino(tmp_path):
    """Uso legítimo: con letra normal la ampliación no se come la etiqueta ni la línea de control."""
    origen = tmp_path / "o.pdf"
    _pdf_base().save(origen)
    salida = tmp_path / "anon.pdf"
    assert anon.anonimizar(_documento(origen), origen, salida, valores=[SECRETO], dpi=DPI,
                           relleno=(255, 255, 255)).ok
    antes, despues = _render(origen).max(axis=2) < 128, _render(salida).max(axis=2) < 128

    def banda(y_pt, x0_pt, x1_pt):
        y0, y1 = round((792 - y_pt - 12) * ESC), round((792 - y_pt + 4) * ESC)
        return slice(y0, y1), slice(round(x0_pt * ESC), round(x1_pt * ESC))

    for y, x0, x1 in ((700, 72, 125), (610, 72, 300)):              # «Nombre» y la línea del contrato
        assert despues[banda(y, x0, x1)].sum() >= 0.9 * antes[banda(y, x0, x1)].sum() > 0


# ------------------------------------------------------------------ zona contra líneas vecinas (cajas infladas)


def _lienzo_dos_lineas(tmp_path, separacion=48, inflado=18):
    """PNG con una línea visible arriba y el dato abajo; cajas infladas como el unclip de DBNet (se solapan)."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        fuente = ImageFont.truetype("arial.ttf", 40)
    except OSError:
        fuente = ImageFont.load_default(size=40)
    textos = [("Ejemplojpq", 100), (CEDULA, 100 + separacion)]
    img = Image.new("L", (900, 400), 255)
    tintas, lineas = [], []
    for texto, y in textos:
        sola = Image.new("L", img.size, 255)
        ImageDraw.Draw(sola).text((80, y), texto, fill=0, font=fuente)
        tinta = np.array(sola) < 128
        ys, xs = np.nonzero(tinta)
        caja = (float(xs.min() - 10), float(ys.min() - inflado), float(xs.max() + 11), float(ys.max() + 1 + inflado))
        ImageDraw.Draw(img).text((80, y), texto, fill=0, font=fuente)
        tintas.append(tinta)
        lineas.append(Linea(texto, caja, 0.99, [Palabra(texto, caja, 0.99)]))
    assert lineas[0].caja[3] > lineas[1].caja[1]                    # las cajas se solapan, como en la foto
    ruta = tmp_path / "dos_lineas.png"
    img.save(ruta, dpi=(DPI, DPI))
    pagina = Pagina(0, img.width, img.height, lineas, Transformacion(), "ocr",
                    diagnostico={"dpi_efectivo": DPI, "ancho_pt": img.width * 72 / DPI,
                                 "alto_pt": img.height * 72 / DPI})
    return ruta, Documento(paginas=[pagina], ruta=str(ruta), version_pipeline="test"), tintas


@pytest.mark.parametrize("modo", ["fiel", "presentable"])
def test_zona_no_quema_la_linea_vecina_y_cubre_el_dato(tmp_path, modo):
    import cv2
    ruta, doc, (tinta_vecina, tinta_dato) = _lienzo_dos_lineas(tmp_path)
    plan = anon.planificar(doc, valores=[CEDULA])
    assert len(plan.zonas) == 1 and anon._intersecta(plan.zonas[0].caja, doc.paginas[0].lineas[0].caja)
    imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    zonas_pt = anon.escribir_pdf(doc, anon.anonimizar_documento(doc, plan, None), plan, ruta,
                                 tmp_path / "anon.pdf", modo=modo, imagenes={0: imagen})
    quemado = np.zeros(tinta_dato.shape, bool)
    for z in zonas_pt[0]:
        x0, y0, x1, y1 = (round(v * ESC, 6) for v in z)        # pt → px sin el error del redondeo
        quemado[max(0, math.floor(y0)):math.ceil(y1), max(0, math.floor(x0)):math.ceil(x1)] = True
    assert not (tinta_dato & ~quemado).any()                        # el dato, entero bajo la zona
    assert not (tinta_vecina & quemado).any()                       # la línea de arriba, intacta
    res = anon.anonimizar(doc, ruta, tmp_path / "anon2.pdf", valores=[CEDULA], modo=modo, imagenes={0: imagen})
    assert res.ok and _poc_recuperar(tmp_path / "anon2.pdf", [CEDULA]) == []


def _gris_sintetico():
    g = np.full((120, 200), 250, np.uint8)
    g[10:40, 40:160] = 20               # cuerpo de la vecina de arriba (sigue por encima de la zona)
    g[40:52, 60:64] = 20                # su descendente, que entra en la zona
    g[60:90, 40:160] = 30               # tinta del dato
    return g


ZONA_S, BASE_S = (30.0, 44.0, 170.0, 100.0), (36.0, 54.0, 164.0, 96.0)
VECINA_S = (30.0, 5.0, 170.0, 57.0)


def test_recorte_solo_quita_el_trazo_de_la_vecina():
    g = _gris_sintetico()
    z = anon._recortar_a_vecinas(g, [ZONA_S], [BASE_S], [VECINA_S, BASE_S])[0]
    assert z == (30.0, 52.0, 170.0, 100.0)                          # primera fila sin tinta bajo el descendente
    # la caja explícita (sin base) no se toca; si la vecina también trae un dato, su zona cubre su tinta
    assert anon._recortar_a_vecinas(g, [ZONA_S], [None], [VECINA_S]) == [ZONA_S]
    ambas = anon._recortar_a_vecinas(g, [ZONA_S, (30.0, 0.0, 170.0, 60.0)], [BASE_S, (40.0, 10.0, 160.0, 40.0)],
                                    [VECINA_S, BASE_S])
    assert ambas[0] == (30.0, 52.0, 170.0, 100.0) and ambas[1][1] == 0.0 and ambas[1][3] >= 52.0
    # simétrico: la vecina de ABAJO
    gv, h = g[::-1].copy(), g.shape[0]
    zb = anon._recortar_a_vecinas(gv, [(30.0, h - 100.0, 170.0, h - 44.0)], [(36.0, h - 96.0, 164.0, h - 54.0)],
                                 [(30.0, h - 57.0, 170.0, h - 5.0)])[0]
    assert zb == (30.0, h - 100.0, 170.0, h - 52.0)


@pytest.mark.parametrize("plantar", ["mancha_suelta", "trazo_continuo", "sin_trazo_arriba", "pasa_la_mitad_del_solape"])
def test_recorte_ante_la_duda_deja_la_zona(plantar):
    g = _gris_sintetico()
    vecina = VECINA_S
    if plantar == "mancha_suelta":
        g[47:50, 100:104] = 20          # tinta que no viene de la vecina en las filas a retirar: puede ser del dato
    elif plantar == "trazo_continuo":
        g[40:62, 60:64] = 20            # el trazo de arriba llega a la tinta del dato sin fila en blanco
    elif plantar == "sin_trazo_arriba":
        g[:44] = 250                    # nada que siga por encima del borde: no hay vecina que proteger
        g[44:50, 60:64] = 20
    else:
        vecina = (30.0, 5.0, 170.0, 62.0)
        g[40:59, 60:64] = 20            # el trazo pasa la mitad del solape de las cajas (58): no se recorta
    assert anon._recortar_a_vecinas(g, [ZONA_S], [BASE_S], [vecina, BASE_S]) == [ZONA_S]


# ------------------------------------------------------------------ texto retirado = lo que tapa el quemado


def test_criterio_retiro_en_zona_recortada():
    base, zona = (100.0, 100.0, 300.0, 140.0), (94.0, 80.0, 306.0, 160.0)
    plan = anon.Plan(zonas=[anon.Zona(0, zona, "valor", 0, base)], secretos=["Muestra Ltda"])
    plan.recortes = {0: (lambda c: c, {0: (zona, (94.0, 95.0, 306.0, 152.0))})}     # recortada arriba y abajo
    retira = anon._criterio_retiro(plan)
    vecina = (90.0, 40.0, 320.0, 98.0)                 # inflada: asoma bajo el quemado, con el centro fuera
    assert not retira(0, vecina, "Distribuidora")
    assert retira(0, vecina, "Muestra") and retira(0, vecina, "LTDA.")              # su texto es de un dato
    assert retira(0, (100.0, 100.0, 200.0, 140.0), "Muestr4")                       # en la franja del dato
    assert retira(0, (90.0, 60.0, 320.0, 125.0), "Otra")                            # llega a la mitad del dato
    assert retira(0, (90.0, 90.0, 320.0, 110.0), "Otra")                            # centro bajo el quemado
    assert not retira(0, (90.0, 150.0, 320.0, 200.0), "Total")                     # vecina de abajo
    assert not retira(0, (400.0, 100.0, 500.0, 140.0), "Fuera") and not retira(1, base, "Muestra")
    assert retira(0, (float("nan"), 0.0, 1.0, 1.0), "x")
    plan.recortes = {0: (lambda c: c, {0: (zona, (94.0, 95.0, 306.0, 160.0))})}     # abajo NO se recortó
    assert anon._criterio_retiro(plan)(0, (90.0, 150.0, 320.0, 200.0), "Total")
    plan.recortes = {0: (lambda c: 1 / 0, {0: (zona, (94.0, 95.0, 306.0, 152.0))})}  # mapeo que falla: sale
    assert anon._criterio_retiro(plan)(0, vecina, "Distribuidora")
    plan.recortes = {}                                                               # sin recorte: como siempre
    assert anon._criterio_retiro(plan)(0, vecina, "Distribuidora")


def _texto_pdfium(ruta) -> str:
    documento = pdfium.PdfDocument(str(ruta))
    try:
        return "".join(pg.get_textpage().get_text_range() for pg in documento)
    finally:
        documento.close()


@pytest.mark.parametrize("modo", ["fiel", "presentable"])
def test_texto_conserva_la_vecina_que_el_quemado_no_tapa(tmp_path, modo):
    import cv2
    ruta, doc, _ = _lienzo_dos_lineas(tmp_path)
    imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    res = anon.anonimizar(doc, ruta, tmp_path / "anon.pdf", valores=[CEDULA], modo=modo, imagenes={0: imagen})
    assert res.ok and res.informe["palabras_retiradas"] == 1
    assert [l.texto for l in res.documento.paginas[0].lineas] == ["Ejemplojpq", anon.MARCADOR]
    texto = _texto_pdfium(tmp_path / "anon.pdf")
    assert "Ejemplojpq" in texto and CEDULA not in texto
    assert _poc_recuperar(tmp_path / "anon.pdf", [CEDULA]) == []


_VECINAS = ["Distribuidora Ejemplo S.A.S.", "Peña Güiza y Cía.", "gráfica típica jpq", "Joyería Quijote Ñ",
            "Ejemplojpq ygq", "Árbol Índigo Útil"]
_DATOS = [CEDULA, "Muñoz Íñiguez", "Pájaro Gómez Ltda.", "Jaguar Ñandú"]


def _disposicion_al_azar(rng, carpeta, n):
    """Líneas con tildes y descendentes, interlineado justo y cajas infladas como el unclip (se solapan)."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        fuente = ImageFont.truetype("arial.ttf", 40)
    except OSError:
        fuente = ImageFont.load_default(size=40)
    nlineas = int(rng.integers(2, 4))
    pos = int(rng.integers(nlineas))
    dato = _DATOS[int(rng.integers(len(_DATOS)))]
    textos = [dato if i == pos else _VECINAS[int(rng.integers(len(_VECINAS)))] for i in range(nlineas)]
    inflado = float(rng.uniform(6, 22))
    img = Image.new("L", (1000, 140 + nlineas * 60), 255)
    lineas, tintas, y = [], [], 60.0
    for i, texto in enumerate(textos):
        x, palabras = 80.0, []
        for w in texto.split():
            sola = Image.new("L", img.size, 255)
            ImageDraw.Draw(sola).text((x, y), w, fill=0, font=fuente)
            m = np.array(sola) < 128
            ys, xs = np.nonzero(m)
            caja = (float(xs.min() - 8), float(ys.min() - inflado), float(xs.max() + 9), float(ys.max() + 1 + inflado))
            ImageDraw.Draw(img).text((x, y), w, fill=0, font=fuente)
            palabras.append(Palabra(w, caja, 0.99))
            tintas.append((caja, m, i == pos))
            x += fuente.getlength(w + " ")
        lineas.append(Linea(texto, anon._union([p.caja for p in palabras]), 0.99, palabras))
        y += float(rng.uniform(42, 58))
    ruta = carpeta / f"azar{n}.png"
    img.save(ruta, dpi=(DPI, DPI))
    pagina = Pagina(0, img.width, img.height, lineas, Transformacion(), "ocr",
                    diagnostico={"dpi_efectivo": DPI, "ancho_pt": img.width * 72 / DPI,
                                 "alto_pt": img.height * 72 / DPI})
    return ruta, Documento(paginas=[pagina], ruta=str(ruta), version_pipeline="test"), dato, tintas


def _estres_disposiciones(carpeta, n, semilla=20261130) -> dict:
    """Fugas (texto o píxeles del dato) y coherencia texto-imagen sobre ``n`` disposiciones, en los dos modos."""
    import cv2
    rng = np.random.default_rng(semilla)
    m = dict.fromkeys(("corridas", "fugas", "fugas_pixeles", "residuos", "dato_en_texto", "tapadas_en_texto",
                       "retiradas_visibles", "palabras_retiradas", "max_tapada_conservada"), 0)
    for k in range(n):
        ruta, doc, dato, tintas = _disposicion_al_azar(rng, carpeta, k)
        imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
        for modo in ("fiel", "presentable"):
            salida = carpeta / f"azar{k}-{modo}.pdf"
            m["corridas"] += 1
            try:
                res = anon.anonimizar(doc, ruta, salida, valores=[dato], modo=modo, imagenes={0: imagen},
                                      relleno=(0, 0, 255))
            except anon.AnonimizacionError:
                m["residuos"] += 1
                continue
            m["palabras_retiradas"] += res.informe["palabras_retiradas"]
            if (_poc_recuperar(salida, [dato]) or anon.verificar_documento(res.documento, [dato])
                    or anon._plegar(dato) in anon._plegar(_texto_pdfium(salida))):
                m["fugas"] += 1
            documento = pdfium.PdfDocument(str(salida))
            try:
                rgb = np.array(documento[0].render(scale=ESC).to_pil().convert("RGB")).astype(int)
            finally:
                documento.close()
            alto, ancho = min(rgb.shape[0], imagen.shape[0]), min(rgb.shape[1], imagen.shape[1])
            quemado = np.zeros(imagen.shape[:2], bool)
            quemado[:alto, :ancho] = ((rgb[:alto, :ancho, 0] > 150) & (rgb[:alto, :ancho, 1] < 110)
                                      & (rgb[:alto, :ancho, 2] < 110))
            conservadas = {tuple(p.caja) for l in res.documento.paginas[0].lineas for p in l.palabras
                           if p.texto != anon.MARCADOR}
            for caja, mascara, es_dato in tintas:
                tapada = float((mascara & quemado).sum()) / max(1, int(mascara.sum()))
                if caja in conservadas:
                    m["dato_en_texto"] += es_dato
                    m["tapadas_en_texto"] += tapada > 0.25       # una tilde suelta quemada no la vuelve ilegible
                    m["max_tapada_conservada"] = max(m["max_tapada_conservada"], round(tapada, 3))
                elif not es_dato and tapada == 0:
                    m["retiradas_visibles"] += 1
                if es_dato and (mascara & ~quemado).any():
                    m["fugas_pixeles"] += 1
    return m


def test_estres_disposiciones_al_azar_texto_coherente_con_el_quemado(tmp_path):
    m = _estres_disposiciones(tmp_path, 12)
    assert (m["fugas"], m["fugas_pixeles"], m["residuos"], m["dato_en_texto"], m["tapadas_en_texto"]) == (0,) * 5, m


@pytest.mark.slow
def test_factura_foto_retira_solo_las_palabras_de_los_datos(tmp_path):
    from pathlib import Path
    from legereocr import Legere
    origen = Path(__file__).resolve().parents[1] / "ejemplos" / "factura_foto.jpg"
    with Legere() as ocr:
        res = ocr.anonimizar(origen, tmp_path / "f.pdf", valores=["Comercializadora Muestra Ltda."],
                             detectores=["correo", "iban", "identificacion", "tarjeta", "telefono"])
    assert res.ok and res.informe["verificacion"]["comprobaciones"].get("reocr") == "ok"
    assert res.informe["palabras_retiradas"] == 6
    texto = anon.texto_plano(res.documento)
    assert "Distribuidora Ejemplo" in texto and "Comercializadora" not in texto
    assert "Distribuidora" in _texto_pdfium(tmp_path / "f.pdf")

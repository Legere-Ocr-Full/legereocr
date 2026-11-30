"""Tests del PDF buscable avanzado: modo presentable, MRC-lite y PDF/A.

Sin modelos ONNX: la geometría del espacio corregido, el enderezado, las capas
MRC y el marcado PDF/A se validan con ``Documento`` sintético + imágenes numpy
y render/extracción de pypdfium2 (la nitidez se compara por gradiente de
bordes, no a ojo). Un único e2e con modelos reales (``slow``) cubre la
orquestación de un solo pase de ``Legere.pdf_buscable``.
"""

import logging
from pathlib import Path

import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr import pre
from legereocr.salidas.pdf_buscable import (
    _bytes_icc,
    mapear_caja,
    pdf_buscable,
    pdf_buscable_presentable,
)
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion
from tests.test_pdf_buscable import (
    _bytes_contenido,
    assert_caja_cerca,
    crear_pdf_origen,
    envolvente_palabra,
    extraer_pagina,
    hacer_documento,
    hacer_linea,
    hacer_pagina,
)

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
_ARCHIVOS_MODELOS = (
    "ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx",
    "rec_latin_charset.txt", "PP-LCNet_x1_0_doc_ori.onnx",
    "ch_PP-LCNet_x0_25_textline_ori.onnx",
)
requiere_modelos = pytest.mark.skipif(
    not all((MODELOS / nombre).exists() for nombre in _ARCHIVOS_MODELOS),
    reason="modelos/ no descargados")


# ------------------------------ constructores --------------------------------


def _fuente(tamano):
    try:
        return ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", tamano)
    except OSError:
        return ImageFont.load_default(size=tamano)


def escaneo_sintetico(ancho=1275, alto=1650, semilla=42):
    """Escaneo b/n-ish determinista: papel con gradiente + ruido y texto negro.

    Gris 2D uint8 (carta a 150 dpi por defecto). El ruido y el gradiente son
    los que hacen caro el JPEG del modo presentable normal — exactamente lo
    que la capa de fondo del MRC aplasta.
    """
    y = np.linspace(0, 1, alto)[:, None]
    x = np.linspace(0, 1, ancho)[None, :]
    fondo = 242 + 8 * x - 7 * y + np.random.default_rng(semilla).normal(
        0, 2.0, (alto, ancho))
    imagen = Image.fromarray(np.clip(fondo, 0, 255).astype(np.uint8), "L")
    dibujo = ImageDraw.Draw(imagen)
    textos = ["ACTA DE INICIO DEL CONTRATO",
              "Contrato No. 202600000926 de 2020",
              "Valor total: veinticinco millones de pesos",
              "El contratista se obliga a ejecutar el objeto",
              "contractual conforme al pliego de condiciones."]
    for i, texto in enumerate(textos):
        dibujo.text((120, 200 + i * 90), texto, fill=15, font=_fuente(36))
        dibujo.text((120, 800 + i * 90), texto, fill=20, font=_fuente(28))
    return np.array(imagen)


def como_bgr(gris):
    """Gris 2D → BGR de 3 canales iguales (como viaja por el pipeline)."""
    return np.repeat(gris[:, :, None], 3, axis=2)


def render_gris(ruta, indice=0, escala=2.0):
    documento = pdfium.PdfDocument(str(ruta))
    try:
        return documento[indice].render(scale=escala).to_numpy()[:, :, 0].copy()
    finally:
        documento.close()


def _imagenes_de_pagina(ruta, indice=0):
    """XObjects imagen de una página, como dict nombre → objeto pikepdf."""
    with pikepdf.open(ruta) as pdf:
        xobjetos = pdf.pages[indice].obj.Resources.get("/XObject")
        if xobjetos is None:
            return {}
        return {str(k): {"Filter": str(v.get("/Filter")),
                         "Width": int(v.Width), "Height": int(v.Height),
                         "ImageMask": bool(v.get("/ImageMask", False)),
                         "ColorSpace": str(v.get("/ColorSpace")),
                         "DecodeParms": v.get("/DecodeParms")
                         and {str(kk): vv for kk, vv in
                              v.DecodeParms.items()}}
                for k, v in xobjetos.items()
                if v.get("/Subtype") == pikepdf.Name("/Image")}


# ------------------------------ validaciones ---------------------------------


def test_modo_invalido_y_mrc_sin_presentable(tmp_path):
    origen = tmp_path / "o.pdf"
    crear_pdf_origen(origen)
    doc = hacer_documento([])
    with pytest.raises(ValueError, match="modo"):
        pdf_buscable(doc, origen, tmp_path / "s.pdf", modo="bonito")
    with pytest.raises(ValueError, match="presentable"):
        pdf_buscable(doc, origen, tmp_path / "s.pdf", modo="fiel", mrc_lite=True)


def test_fachada_valida_opciones_antes_de_pagar_ocr(tmp_path):
    """``Legere.pdf_buscable`` rechaza opciones y rutas inválidas SIN tocar
    modelos (la validación corre antes de pagar el OCR)."""
    from legereocr.api import Legere

    origen = tmp_path / "o.pdf"
    crear_pdf_origen(origen)
    imagen = tmp_path / "o.png"
    Image.fromarray(np.full((50, 40), 240, dtype=np.uint8), "L").save(imagen)
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=1)
    with pytest.raises(ValueError, match="presentable"):
        ocr.pdf_buscable(origen, tmp_path / "s.pdf", mrc_lite=True)
    with pytest.raises(ValueError, match="jamás"):      # fiel-imagen, colisión
        ocr.pdf_buscable(imagen, imagen)
    with pytest.raises(ValueError, match="jamás"):      # presentable, colisión
        ocr.pdf_buscable(origen, origen, modo="presentable")


def test_presentable_salida_no_pisa_el_origen(tmp_path):
    origen = tmp_path / "mismo.pdf"
    crear_pdf_origen(origen)
    bytes_antes = origen.read_bytes()
    doc = hacer_documento([hacer_pagina([], 100, 100)])
    with pytest.raises(ValueError, match="jamás"):
        pdf_buscable(doc, origen, origen, modo="presentable", imagenes={})
    assert origen.read_bytes() == bytes_antes


# --------------------------- presentable: geometría --------------------------


def test_presentable_pagina_y_hittest_en_espacio_corregido(tmp_path):
    """La página mide px·72/dpi y las palabras aterrizan SIN mapeo inverso."""
    gris = np.full((800, 600), 245, dtype=np.uint8)
    origen = tmp_path / "o.png"
    Image.fromarray(gris, "L").save(origen, dpi=(150, 150))
    palabras = [("escaneo", 100, 300), ("derecho", 320, 500)]
    linea = hacer_linea(palabras, 200, 240)              # px corregidos
    pagina = hacer_pagina([linea], 600, 800, dpi=150,
                          ancho_pt=288.0, alto_pt=384.0)
    salida = tmp_path / "s.pdf"

    pdf_buscable(hacer_documento([pagina]), origen, salida,
                 modo="presentable", imagenes={0: como_bgr(gris)})

    factor = 72.0 / 150.0
    with pikepdf.open(salida) as pdf:
        caja = [float(v) for v in pdf.pages[0].mediabox]
        assert abs(caja[2] - 600 * factor) <= 0.05
        assert abs(caja[3] - 800 * factor) <= 0.05
    texto, cajas = extraer_pagina(salida)
    assert "escaneo derecho" in texto
    tolerancia = 0.15 * (40 * factor)
    for palabra, x0, x1 in palabras:
        esperada = (x0 * factor, 384.0 - 240 * factor,
                    x1 * factor, 384.0 - 200 * factor)
        assert_caja_cerca(envolvente_palabra(texto, cajas, palabra),
                          esperada, tolerancia)


def test_presentable_endereza_imagen_torcida(tmp_path):
    """Una imagen torcida 3° sale DERECHA: el ángulo del render cae a ~0.

    La verdad se mide con ``pre.estimar_skew`` sobre el render de pypdfium2:
    el modo fiel conserva los ~3° del escaneo, el presentable (reconstruido
    desde la imagen corregida del pipeline) queda por debajo de 0.3°.
    """
    derecha = Image.new("L", (1000, 1300), 245)
    dibujo = ImageDraw.Draw(derecha)
    for i in range(12):
        dibujo.text((100, 150 + i * 80),
                    "Contrato de obra pública número 202600000926",
                    fill=20, font=_fuente(30))
    torcida = pre.rotar_sin_recorte(como_bgr(np.array(derecha)), 3.0)
    origen = tmp_path / "torcida.png"
    Image.fromarray(torcida[:, :, 0], "L").save(origen, dpi=(150, 150))

    diag = pre.diagnosticar(torcida)
    corregida, transformacion = pre.corregir(torcida, diag)
    assert abs(transformacion.deskew_grados + 3.0) < 0.5   # deskew ≈ -3°

    alto_c, ancho_c = corregida.shape[:2]
    pagina = Pagina(indice=0, ancho=ancho_c, alto=alto_c, lineas=[
                        Linea("Contrato", (100.0, 150.0, 700.0, 190.0), 0.9, [])],
                    transformacion=transformacion, origen_texto="ocr",
                    diagnostico={"dpi_efectivo": 150,
                                 "ancho_pt": torcida.shape[1] * 72 / 150.0,
                                 "alto_pt": torcida.shape[0] * 72 / 150.0})
    doc = hacer_documento([pagina])
    fiel, presentable = tmp_path / "fiel.pdf", tmp_path / "pres.pdf"

    pdf_buscable(doc, origen, fiel, modo="fiel")
    pdf_buscable(doc, origen, presentable, modo="presentable",
                 imagenes={0: corregida})

    angulo_fiel = pre.estimar_skew(render_gris(fiel, escala=1.5))
    angulo_presentable = pre.estimar_skew(render_gris(presentable, escala=1.5))
    assert abs(angulo_fiel) > 2.5            # el fiel conserva el escaneo torcido
    assert abs(angulo_presentable) <= 0.3    # el presentable sale derecho
    # la página presentable mide los px corregidos a 150 dpi (lienzo expandido)
    with pikepdf.open(presentable) as pdf:
        caja = [float(v) for v in pdf.pages[0].mediabox]
        assert abs(caja[2] - ancho_c * 72.0 / 150.0) <= 0.05
        assert abs(caja[3] - alto_c * 72.0 / 150.0) <= 0.05


@pytest.mark.parametrize("color", [False, True])
def test_presentable_jpeg_q85_gris_o_color(tmp_path, color):
    """Imagen de canales iguales → DeviceGray; con color real → DeviceRGB."""
    gris = np.full((200, 150), 240, dtype=np.uint8)
    imagen = como_bgr(gris)
    if color:
        imagen = imagen.copy()
        imagen[50:100, 30:90, 0] = 180        # mancha azulada: ya no es gris
    origen = tmp_path / "o.png"
    Image.fromarray(gris, "L").save(origen, dpi=(72, 72))
    pagina = hacer_pagina([], 150, 200, dpi=72, ancho_pt=150.0, alto_pt=200.0)
    salida = tmp_path / "s.pdf"

    pdf_buscable(hacer_documento([pagina]), origen, salida,
                 modo="presentable", imagenes={0: imagen})

    imagenes = _imagenes_de_pagina(salida)
    assert len(imagenes) == 1
    (unica,) = imagenes.values()
    assert unica["Filter"] == "/DCTDecode"
    assert unica["ColorSpace"] == ("/DeviceRGB" if color else "/DeviceGray")


# ------------------------ presentable: respaldo origen -----------------------


def test_presentable_copia_nativas_y_errores_del_origen(tmp_path):
    origen = tmp_path / "tres.pdf"
    crear_pdf_origen(origen, n_paginas=3)
    with pikepdf.open(origen) as pdf:
        contenidos = [_bytes_contenido(p) for p in pdf.pages]

    nativa = Pagina(indice=0, ancho=1224, alto=1584,
                    lineas=[Linea("texto nativo", (0, 0, 0, 0), 1.0, [], 0)],
                    transformacion=Transformacion(), origen_texto="nativo",
                    diagnostico={"dpi_efectivo": 144, "ancho_pt": 612.0,
                                 "alto_pt": 792.0})
    con_error = Pagina(indice=1, ancho=0, alto=0, lineas=[],
                       transformacion=Transformacion(),
                       diagnostico={"error": "ValueError: rota"})
    ocr = hacer_pagina([hacer_linea([("hola", 100, 200)], 100, 124)],
                       1224, 1584, indice=2)
    imagen = como_bgr(np.full((1584, 1224), 250, dtype=np.uint8))
    salida = tmp_path / "s.pdf"

    pdf_buscable(hacer_documento([nativa, con_error, ocr]), origen, salida,
                 modo="presentable", imagenes={2: imagen})

    with pikepdf.open(salida) as pdf:
        assert len(pdf.pages) == 3
        assert _bytes_contenido(pdf.pages[0]) == contenidos[0]   # copiada
        assert _bytes_contenido(pdf.pages[1]) == contenidos[1]   # copiada
        assert _bytes_contenido(pdf.pages[2]) != contenidos[2]   # reconstruida
    assert _imagenes_de_pagina(salida, 2)                # página desde la imagen
    texto2, _ = extraer_pagina(salida, 2)
    assert "hola" in texto2


def test_presentable_ocr_sin_imagen_se_copia_con_warning(tmp_path, caplog):
    origen = tmp_path / "o.pdf"
    crear_pdf_origen(origen)
    ocr = hacer_pagina([hacer_linea([("perdida", 100, 300)], 100, 124)],
                       1224, 1584)
    salida = tmp_path / "s.pdf"

    with caplog.at_level(logging.WARNING,
                         logger="legereocr.salidas.pdf_buscable"):
        pdf_buscable(hacer_documento([ocr]), origen, salida,
                     modo="presentable", imagenes={})

    assert any("sin imagen corregida" in registro.message
               for registro in caplog.records)
    with pikepdf.open(salida) as pdf:
        assert len(pdf.pages) == 1
    texto, _ = extraer_pagina(salida)
    assert "perdida" not in texto                        # copiada SIN capa


# ----------------------------------- MRC-lite --------------------------------


@pytest.fixture(scope="module")
def pdfs_mrc(tmp_path_factory):
    """(ruta presentable, ruta mrc) del MISMO escaneo sintético b/n-ish."""
    tmp = tmp_path_factory.mktemp("mrc")
    gris = escaneo_sintetico()
    origen = tmp / "escaneo.png"
    Image.fromarray(gris, "L").save(origen, dpi=(150, 150))
    linea = hacer_linea([("Contrato", 120, 290), ("202600000926", 340, 580)],
                        290, 330)
    pagina = hacer_pagina([linea], 1275, 1650, dpi=150,
                          ancho_pt=612.0, alto_pt=792.0)
    doc = hacer_documento([pagina])
    normal, mrc = tmp / "normal.pdf", tmp / "mrc.pdf"
    pdf_buscable(doc, origen, normal, modo="presentable",
                 imagenes={0: como_bgr(gris)})
    pdf_buscable(doc, origen, mrc, modo="presentable",
                 imagenes={0: como_bgr(gris)}, mrc_lite=True)
    return normal, mrc


def test_mrc_reduce_el_peso_a_menos_del_40_por_ciento(pdfs_mrc):
    """META medida: en escaneos b/n-ish el MRC pesa <= 40 %
    del presentable normal (medido ~9 % en este sintético con ruido de papel)."""
    normal, mrc = pdfs_mrc
    peso_normal, peso_mrc = normal.stat().st_size, mrc.stat().st_size
    assert peso_mrc <= 0.40 * peso_normal, (
        f"MRC {peso_mrc} B no baja del 40 % de {peso_normal} B")


def test_mrc_texto_extraible_intacto(pdfs_mrc):
    _, mrc = pdfs_mrc
    texto, _ = extraer_pagina(mrc)
    assert "Contrato 202600000926" in texto


def test_mrc_texto_visible_y_bordes_nitidos(pdfs_mrc):
    """Render de verificación: la tinta de la capa G4 SE VE (proporción de
    píxeles oscuros comparable al presentable, no inversa ni vacía) y los
    bordes fuertes son al menos igual de nítidos (percentil 99 del gradiente
    horizontal en la zona de texto — bordes 1-bit vs anillado JPEG)."""
    normal, mrc = pdfs_mrc
    render_normal, render_mrc = render_gris(normal), render_gris(mrc)
    zona = slice(380, 1100)                       # filas con texto (escala 2)
    oscuro_normal = (render_normal[zona] < 100).mean()
    oscuro_mrc = (render_mrc[zona] < 100).mean()
    assert oscuro_mrc > 0.003                     # hay tinta pintada
    assert 0.5 * oscuro_normal < oscuro_mrc < 2.0 * oscuro_normal
    gradiente_normal = np.abs(np.diff(render_normal[zona].astype(np.int16),
                                      axis=1))
    gradiente_mrc = np.abs(np.diff(render_mrc[zona].astype(np.int16), axis=1))
    p99_normal = np.percentile(gradiente_normal, 99)
    p99_mrc = np.percentile(gradiente_mrc, 99)
    assert p99_mrc >= 0.9 * p99_normal, (
        f"bordes MRC ({p99_mrc:.0f}) menos nítidos que JPEG ({p99_normal:.0f})")


def test_mrc_con_imagen_a_color(tmp_path):
    """El camino color del MRC (mediana 3 canales, fondo DeviceRGB) funciona
    y la tinta negra sigue pintándose encima."""
    imagen = np.full((400, 300, 3), (210, 235, 245), dtype=np.uint8)  # BGR crema
    imagen[100:140, 40:260] = (20, 20, 25)               # banda de "texto" oscuro
    origen = tmp_path / "color.png"
    Image.fromarray(imagen[:, :, ::-1], "RGB").save(origen, dpi=(150, 150))
    linea = hacer_linea([("color", 40, 260)], 100, 140)
    pagina = hacer_pagina([linea], 300, 400, dpi=150,
                          ancho_pt=144.0, alto_pt=192.0)
    salida = tmp_path / "s.pdf"

    pdf_buscable(hacer_documento([pagina]), origen, salida,
                 modo="presentable", imagenes={0: imagen}, mrc_lite=True)

    imagenes = _imagenes_de_pagina(salida)
    assert imagenes["/ImF"]["ColorSpace"] == "/DeviceRGB"
    assert imagenes["/ImT"]["ImageMask"]
    render = render_gris(salida)
    # zona de la banda en px del render (página en pt ≠ px de imagen: factor
    # real = alto_render / alto_imagen); banda oscura entre máscara (bordes,
    # el umbral adaptativo no ve el interior de un sólido) y fondo (interior)
    f = render.shape[0] / 400.0
    zona = render[int(104 * f):int(136 * f), int(44 * f):int(256 * f)]
    assert (zona < 100).mean() > 0.5
    texto, _ = extraer_pagina(salida)
    assert "color" in texto


def test_mrc_estructura_de_capas(pdfs_mrc):
    """Máscara: ImageMask 1-bit CCITT G4 (BlackIs1) a resolución completa,
    ENCIMA (después en el content stream, con relleno negro); fondo: JPEG
    submuestreado 2x DEBAJO."""
    _, mrc = pdfs_mrc
    imagenes = _imagenes_de_pagina(mrc)
    assert set(imagenes) == {"/ImF", "/ImT"}
    fondo, tinta = imagenes["/ImF"], imagenes["/ImT"]
    assert tinta["ImageMask"] and tinta["Filter"] == "/CCITTFaxDecode"
    assert (tinta["Width"], tinta["Height"]) == (1275, 1650)
    assert tinta["DecodeParms"]["/BlackIs1"]
    assert int(tinta["DecodeParms"]["/Columns"]) == 1275
    assert fondo["Filter"] == "/DCTDecode"
    assert (fondo["Width"], fondo["Height"]) == (638, 825)   # 2x submuestreado
    with pikepdf.open(mrc) as pdf:
        contenido = _bytes_contenido(pdf.pages[0]).decode("latin-1")
    assert contenido.index("/ImF Do") < contenido.index("/ImT Do")
    assert "0 g" in contenido[:contenido.index("/ImT Do")]


def test_mrc_conserva_el_color_de_los_trazos_finos(tmp_path):
    """Un trazo azul de 2 px y uno rojo de 1 px salen en su color (no negros ni
    fantasmas); el texto negro sigue negro; sin color no hay capas de color."""
    ancho, alto = 600, 400
    imagen = np.full((alto, ancho, 3), 245, dtype=np.uint8)           # BGR
    imagen[100:140, 40:200] = (20, 20, 20)                            # negro
    imagen[200:202, 40:400] = (200, 60, 20)                           # azul 2 px
    imagen[260, 40:400] = (30, 30, 200)                               # rojo 1 px
    origen = tmp_path / "color.png"
    Image.fromarray(imagen[:, :, ::-1], "RGB").save(origen, dpi=(150, 150))
    pagina = hacer_pagina([hacer_linea([("x", 40, 200)], 100, 140)], ancho, alto,
                          dpi=150, ancho_pt=288.0, alto_pt=192.0)
    salida = tmp_path / "s.pdf"
    pdf_buscable(hacer_documento([pagina]), origen, salida,
                 modo="presentable", imagenes={0: imagen}, mrc_lite=True)

    render = pdfium.PdfDocument(str(salida))[0].render(scale=2.5).to_numpy()
    f = render.shape[0] / alto                                   # BGR(A)
    azul = render[int(200.5 * f), int(220 * f), :3].astype(int)
    rojo = render[int(260.5 * f), int(220 * f), :3].astype(int)
    negro = render[int(110 * f), int(120 * f), :3].astype(int)
    assert azul[0] > azul[2] + 80 and azul[2] < 90, azul          # B alto, R bajo
    assert rojo[2] > rojo[0] + 80 and rojo[0] < 90, rojo
    assert negro.max() < 60, negro
    assert any(k.startswith("/ImC") for k in _imagenes_de_pagina(salida))


def test_mrc_sin_color_no_agrega_capas_de_color(pdfs_mrc):
    _, mrc = pdfs_mrc
    assert set(_imagenes_de_pagina(mrc)) == {"/ImF", "/ImT"}


# ------------------------------------ PDF/A -----------------------------------


@pytest.mark.parametrize("modo", ["fiel", "presentable"])
def test_pdfa_outputintent_xmp_y_fuente_embebida(tmp_path, modo):
    gris = np.full((400, 300), 240, dtype=np.uint8)
    origen = tmp_path / "o.png"
    Image.fromarray(gris, "L").save(origen, dpi=(150, 150))
    linea = hacer_linea([("hola", 50, 150)], 50, 80)
    pagina = hacer_pagina([linea], 300, 400, dpi=150,
                          ancho_pt=144.0, alto_pt=192.0)
    extra = {"imagenes": {0: como_bgr(gris)}} if modo == "presentable" else {}
    salida = tmp_path / f"{modo}.pdf"

    pdf_buscable(hacer_documento([pagina]), origen, salida,
                 modo=modo, pdfa=True, **extra)

    with pikepdf.open(salida) as pdf:
        intento = pdf.Root.OutputIntents[0]
        assert intento.S == pikepdf.Name("/GTS_PDFA1")
        perfil = intento.DestOutputProfile
        assert int(perfil.N) == 3
        assert perfil.read_bytes() == _bytes_icc()       # sRGB2014 byte a byte
        metadatos = pdf.Root.Metadata
        assert metadatos.get("/Filter") is None          # XMP sin comprimir
        with pdf.open_metadata() as meta:
            assert meta.get("pdfaid:part") == "2"
            assert meta.get("pdfaid:conformance") == "B"
        assert "/ID" in pdf.trailer                      # identificador PDF/A
        fuentes = pdf.pages[0].obj.Resources.get("/Font")
        assert fuentes is not None
        (fuente,) = fuentes.values()
        descriptor = fuente.DescendantFonts[0].FontDescriptor
        assert descriptor.get("/FontFile2") is not None  # embebida
    texto, _ = extraer_pagina(salida)
    assert "hola" in texto


def test_sin_pdfa_no_hay_outputintent(tmp_path):
    origen = tmp_path / "o.pdf"
    crear_pdf_origen(origen)
    linea = hacer_linea([("hola", 100, 200)], 100, 124)
    doc = hacer_documento([hacer_pagina([linea], 1224, 1584)])
    salida = tmp_path / "s.pdf"
    pdf_buscable(doc, origen, salida)
    with pikepdf.open(salida) as pdf:
        assert "/OutputIntents" not in pdf.Root


# -------------------------------------- CLI ----------------------------------


def test_cli_mrc_sin_presentable_es_error_de_uso(tmp_path, capsys):
    from legereocr import cli

    origen = tmp_path / "o.pdf"
    crear_pdf_origen(origen)
    codigo = cli.main(["pdf", str(origen), "--mrc"])
    assert codigo == cli.CODIGO_USO
    assert "--presentable" in capsys.readouterr().err


def test_cli_flags_llegan_a_la_fachada(tmp_path, monkeypatch, capsys):
    from legereocr import cli

    origen = tmp_path / "o.pdf"
    crear_pdf_origen(origen)
    salida = tmp_path / "s.pdf"
    llamada = {}

    def falso(self, ruta, destino, modo="fiel", mrc_lite=False, pdfa=False,
              password=None, hotwords=None):
        llamada.update(ruta=ruta, destino=destino, modo=modo,
                       mrc_lite=mrc_lite, pdfa=pdfa, password=password)
        return Documento(paginas=[], ruta=str(ruta), version_pipeline="t")

    monkeypatch.setattr(cli.Legere, "pdf_buscable", falso)
    codigo = cli.main(["pdf", str(origen), "-o", str(salida),
                       "--presentable", "--mrc", "--pdfa"])
    assert codigo == cli.CODIGO_OK
    assert llamada["modo"] == "presentable"
    assert llamada["mrc_lite"] is True and llamada["pdfa"] is True
    assert str(salida) in capsys.readouterr().out


# ----------------------------- e2e con modelos --------------------------------


@pytest.mark.slow
@requiere_modelos
def test_e2e_presentable_mrc_pdfa_un_solo_pase(tmp_path):
    """``Legere.pdf_buscable`` orquesta análisis + imágenes corregidas en un
    pase: el escaneo torcido sintético sale derecho, con el texto OCR
    extraíble, las dos capas MRC y el marcado PDF/A."""
    from legereocr.api import Legere

    derecha = Image.new("L", (1654, 2339), 246)          # A4 a 200 dpi
    dibujo = ImageDraw.Draw(derecha)
    lineas = ["ACTA DE INICIO DEL CONTRATO",
              "Contrato No. 202600000926 de 2020",
              "Valor del contrato: $25.000.000 de pesos"]
    for i, texto in enumerate(lineas):
        dibujo.text((150, 300 + i * 160), texto, fill=15, font=_fuente(56))
    torcida = pre.rotar_sin_recorte(como_bgr(np.array(derecha)), 2.5)
    origen = tmp_path / "escaneo torcido.png"
    Image.fromarray(torcida[:, :, 0], "L").save(origen, dpi=(200, 200))
    salida = tmp_path / "salida.pdf"

    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1)
    documento = ocr.pdf_buscable(origen, salida, modo="presentable",
                                 mrc_lite=True, pdfa=True)

    assert salida.is_file()
    assert len(documento.paginas) == 1
    assert documento.paginas[0].origen_texto == "ocr"
    texto, _ = extraer_pagina(salida)
    assert "202600000926" in texto                       # capa OCR en su sitio
    assert abs(pre.estimar_skew(render_gris(salida, escala=1.0))) <= 0.5
    imagenes = _imagenes_de_pagina(salida)
    assert set(imagenes) == {"/ImF", "/ImT"}             # dos capas MRC
    with pikepdf.open(salida) as pdf:
        assert pdf.Root.OutputIntents[0].S == pikepdf.Name("/GTS_PDFA1")


# ---------------------- MRC: sin motas de grano en la máscara ----------------

def _pagina_ruidosa_sintetica(tipo: str, dpi: int = 150):
    """(limpia, con ruido) en gris; tinta conocida en la limpia."""
    esc = dpi / 150
    img = Image.new("L", (int(900 * esc), int(400 * esc)), 235)
    d = ImageDraw.Draw(img)
    for fuente_pt, y, txt in ((30, 30, "Información ñandú, 3.14 ii jj:"),
                              (22, 120, "Texto menor: í ó ü, i. j. 0.5 1,5;")):
        d.text((30 * esc, y * esc), txt, fill=40,
               font=ImageFont.truetype(_arial(), int(fuente_pt * esc)))
    d.line((30 * esc, 250 * esc, 500 * esc, 280 * esc), fill=60, width=1)
    limpia = np.array(img)
    rng = np.random.default_rng(7)
    r = limpia.astype(np.float32)
    if tipo == "gauss":
        r += rng.normal(0, 18, r.shape)
    else:
        m = rng.random(r.shape)
        r[m < 0.02] = 0
    return limpia, np.clip(r, 0, 255).astype(np.uint8)


def _arial() -> str:
    for ruta in ("C:/Windows/Fonts/arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(ruta).exists():
            return ruta
    pytest.skip("sin fuente TrueType para la prueba sintética")


@pytest.mark.parametrize("tipo", ["gauss", "sal"])
def test_mrc_mascara_sin_motas_de_grano_y_con_toda_la_tinta(tipo):
    import cv2
    import importlib

    pb = importlib.import_module("legereocr.salidas.pdf_buscable")
    limpia, ruidosa = _pagina_ruidosa_sintetica(tipo)
    capas = pb._capas_mrc(ruidosa)
    assert capas is not None
    cruda = cv2.adaptiveThreshold(ruidosa, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, pb._MRC_UMBRAL_VENTANA,
                                  pb._MRC_UMBRAL_C)
    assert cv2.connectedComponents(cruda, connectivity=8)[0] > 5000  # sin arreglo: miles
    # misma cadena que _capas_mrc, para inspeccionar la máscara resultante
    t = cv2.adaptiveThreshold(ruidosa, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV, pb._MRC_UMBRAL_VENTANA,
                              pb._MRC_UMBRAL_C)
    assert pb._pagina_ruidosa(t)
    t = cv2.adaptiveThreshold(pb._suavizar_ruido(ruidosa), 255,
                              cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV, pb._MRC_UMBRAL_VENTANA,
                              pb._MRC_UMBRAL_C)
    t = pb._limpiar_motas(t)
    tinta = (limpia < 120).astype(np.uint8)
    cerca = cv2.dilate(tinta, np.ones((5, 5), np.uint8))
    n, lab, _, _ = cv2.connectedComponentsWithStats((t > 0).astype(np.uint8), 8)
    motas = sum(1 for i in range(1, n) if not cerca[lab == i].any())
    assert motas <= 60, f"{motas} motas fuera de la tinta"
    nc, lc, _, _ = cv2.connectedComponentsWithStats(tinta, 8)
    perdidos = sum(1 for i in range(1, nc) if not (t[lc == i] > 0).any())
    assert perdidos <= 0.05 * (nc - 1), f"{perdidos} signos perdidos de {nc - 1}"


def test_limpiar_motas_conserva_puntos_y_trazos_y_quita_grano():
    import importlib
    pb = importlib.import_module("legereocr.salidas.pdf_buscable")
    m = np.zeros((200, 400), np.uint8)
    for x in range(20, 380, 30):               # «letras» de 24 px de alto
        m[40:64, x:x + 4] = 255
    m[30:34, 50:54] = 255                      # punto de i (cerca de un trazo)
    m[100, 100] = m[150, 200] = m[170, 300] = 255   # grano aislado
    m[120:122, 40:300] = 255                   # trazo fino largo
    s = pb._limpiar_motas(m)
    assert s[32, 52] == 255 and s[121, 150] == 255 and s[50, 21] == 255
    assert s[100, 100] == 0 and s[150, 200] == 0 and s[170, 300] == 0


# ------------------ fondo MRC: grano del papel ------------------------------


def _fondo_mrc(imagen):
    import importlib

    import cv2

    pb = importlib.import_module("legereocr.salidas.pdf_buscable")
    capturado = {}
    original = pb._jpeg_de_imagen

    def espia(img, calidad):
        datos, modo = original(img, calidad)
        capturado["datos"], capturado["relleno"] = datos, img
        return datos, modo

    pb._jpeg_de_imagen = espia
    try:
        pb._capas_mrc(imagen)
    finally:
        pb._jpeg_de_imagen = original
    return pb, capturado


def _papel_con_sello(grano):
    import cv2

    img = np.full((1200, 900, 3), 245, np.uint8)
    cv2.circle(img, (450, 600), 200, (160, 60, 20), 16)
    cv2.putText(img, "ACTA", (300, 200), cv2.FONT_HERSHEY_SIMPLEX, 3, (20, 20, 20), 6)
    if grano:
        base = np.random.default_rng(3).normal(0, 1, img.shape[:2]).astype(np.float32)
        ruido = cv2.GaussianBlur(base, (0, 0), 2.0)[..., None] * grano * 14
        img = np.clip(img + ruido, 0, 255).astype(np.uint8)
    return img


def test_fondo_mrc_alisa_el_grano_y_conserva_el_sello():
    pb, ruidoso = _fondo_mrc(_papel_con_sello(6))
    base = _bruto_sin_alisar(_papel_con_sello(6))
    assert pb._grano_papel(base["relleno"]) > pb._MRC_GRANO_MIN
    assert pb._grano_papel(ruidoso["relleno"]) < 0.6 * pb._grano_papel(base["relleno"])
    assert len(ruidoso["datos"]) < 0.8 * len(base["datos"])
    rel = ruidoso["relleno"]
    # el anillo azul del sello (borde fuerte) sigue siendo azul y marcado
    fila = rel[rel.shape[0] // 2]
    assert (fila[:, 0].astype(int) - fila[:, 2].astype(int)).max() > 60


def _bruto_sin_alisar(imagen):
    import importlib

    pb = importlib.import_module("legereocr.salidas.pdf_buscable")
    minimo = pb._MRC_GRANO_MIN
    pb._MRC_GRANO_MIN = 1e9
    try:
        return _fondo_mrc(imagen)[1]
    finally:
        pb._MRC_GRANO_MIN = minimo


def test_fondo_mrc_sin_grano_no_se_toca():
    _, limpio = _fondo_mrc(_papel_con_sello(0))
    assert limpio["datos"] == _bruto_sin_alisar(_papel_con_sello(0))["datos"]

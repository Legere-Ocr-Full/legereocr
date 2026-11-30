"""Tests de legereocr.ingesta: PDF sintético (pikepdf), imágenes (PIL), lazy y errores."""

import io
import logging
import sys

import cv2
import numpy as np
import pikepdf
import pytest
from PIL import Image, ImageDraw, ImageOps

from legereocr import ingesta
from legereocr.ingesta import IngestaError, imagenes, pdf

TEXTO_LARGO = ("Contrato de prestación de servicios profesionales número 0042, "
               "celebrado entre la Alcaldía Municipal y el contratista seleccionado.")
CARTA = (612, 792)


# ---------------------------------------------------------------- fixtures

def _jpeg_escaneo(ancho=600, alto=800):
    """JPEG sintético en gris con líneas de texto dibujadas (simula un escaneo)."""
    im = Image.new("L", (ancho, alto), 250)
    dibujo = ImageDraw.Draw(im)
    for k in range(12):
        dibujo.text((40, 40 + k * 60), f"Línea escaneada número {k} del contrato", fill=10)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue(), (ancho, alto)


def _agregar_pagina(doc, tamano=CARTA, texto=None, jpg=None, px=None, caja_img=None):
    """Página pikepdf con texto Helvetica (WinAnsi), imagen DCT, o ambas (híbrida)."""
    doc.add_blank_page(page_size=tamano)
    pagina = doc.pages[-1]
    recursos = pikepdf.Dictionary()
    contenido = b""
    if jpg is not None:
        ancho_px, alto_px = px
        ximg = pikepdf.Stream(doc, jpg, Type=pikepdf.Name.XObject,
                              Subtype=pikepdf.Name.Image, Width=ancho_px, Height=alto_px,
                              ColorSpace=pikepdf.Name.DeviceGray, BitsPerComponent=8,
                              Filter=pikepdf.Name.DCTDecode)
        recursos.XObject = pikepdf.Dictionary(Im0=doc.make_indirect(ximg))
        x, y, w, h = caja_img if caja_img is not None else (0, 0, tamano[0], tamano[1])
        contenido += f"q {w:g} 0 0 {h:g} {x:g} {y:g} cm /Im0 Do Q\n".encode()
    if texto is not None:
        fuente = doc.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
            BaseFont=pikepdf.Name.Helvetica, Encoding=pikepdf.Name.WinAnsiEncoding))
        recursos.Font = pikepdf.Dictionary(F1=fuente)
        escapado = texto.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        contenido += (b"BT /F1 11 Tf 72 700 Td (" + escapado.encode("cp1252") + b") Tj ET\n")
    pagina.Resources = recursos
    pagina.Contents = doc.make_indirect(pikepdf.Stream(doc, contenido))


@pytest.fixture(scope="module")
def pdf_mixto(tmp_path_factory):
    """PDF de 3 páginas: [0] texto nativo largo, [1] solo imagen, [2] texto corto."""
    ruta = tmp_path_factory.mktemp("pdfs") / "mixto.pdf"
    jpg, px = _jpeg_escaneo()
    with pikepdf.new() as doc:
        _agregar_pagina(doc, texto=TEXTO_LARGO)
        _agregar_pagina(doc, jpg=jpg, px=px)
        _agregar_pagina(doc, texto="Página corta")
        doc.save(ruta)
    return ruta


# ---------------------------------------------------------------- PDF: rutas básicas

def test_pagina_nativa_trae_texto_y_no_renderiza(pdf_mixto):
    paginas = list(ingesta.iterar_paginas(pdf_mixto))
    assert [p.indice for p in paginas] == [0, 1, 2]
    nativa = paginas[0]
    assert nativa.texto_nativo is not None
    assert "prestación" in nativa.texto_nativo
    assert len(nativa.texto_nativo.strip()) > ingesta.CHARS_TEXTO_NATIVO
    assert not nativa.imagen_cargada          # lazy: nadie pidió la imagen
    assert nativa.ancho_pt == pytest.approx(612) and nativa.alto_pt == pytest.approx(792)


def test_lazy_no_invoca_render_si_no_se_toca(pdf_mixto, monkeypatch):
    llamadas = []
    def espia(*args, **kwargs):
        llamadas.append(args)
        raise AssertionError("se invocó el render perezoso sin tocar .imagen")
    monkeypatch.setattr(pdf, "_renderizar_por_ruta", espia)
    paginas = list(ingesta.iterar_paginas(pdf_mixto))
    assert paginas[0].texto_nativo and not paginas[0].imagen_cargada
    assert llamadas == []


def test_pagina_nativa_renderiza_bajo_demanda_y_cachea(pdf_mixto):
    paginas = list(ingesta.iterar_paginas(pdf_mixto))
    nativa = paginas[0]
    img = nativa.imagen                        # el documento ya se cerró: reabre por ruta
    assert isinstance(img, np.ndarray)
    assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3
    assert nativa.imagen_cargada
    assert nativa.imagen is img                # cacheada, no re-renderiza
    assert nativa.cargar_imagen() is img


def test_pagina_escaneada_sale_renderizada(pdf_mixto):
    escaneada = list(ingesta.iterar_paginas(pdf_mixto))[1]
    assert escaneada.texto_nativo is None
    assert escaneada.imagen_cargada            # eager: el OCR siempre la necesita
    img = escaneada.imagen
    assert img.shape[2] == 3 and img.dtype == np.uint8
    assert img.min() < 100                     # el texto dibujado deja píxeles oscuros


def test_texto_corto_va_a_ocr(pdf_mixto):
    corta = list(ingesta.iterar_paginas(pdf_mixto))[2]
    assert corta.texto_nativo is None          # <=50 chars: capa no útil
    assert corta.imagen_cargada


def test_pagina_hibrida_va_a_ocr(tmp_path):
    ruta = tmp_path / "hibrido.pdf"
    jpg, px = _jpeg_escaneo(300, 400)
    with pikepdf.new() as doc:
        # imagen cubre ~67% de la página y hay texto largo: híbrida → OCR
        _agregar_pagina(doc, texto=TEXTO_LARGO, jpg=jpg, px=px, caja_img=(36, 96, 540, 600))
        doc.save(ruta)
    pagina = next(ingesta.iterar_paginas(ruta))
    assert pagina.texto_nativo is None
    assert pagina.imagen_cargada


# ---------------------------------------------------------------- PDF: DPI y metadatos

def test_dpi_adaptativo_en_carta(pdf_mixto):
    escaneada = list(ingesta.iterar_paginas(pdf_mixto))[1]
    esperado = round(min(300 / 72, 3200 / 792) * 72)   # fórmula del contrato
    assert escaneada.dpi_efectivo == esperado == 291
    lado_largo = max(escaneada.imagen.shape[:2])
    assert 3198 <= lado_largo <= 3202
    assert 2000 <= min(escaneada.imagen.shape[:2]) <= 3200


def test_dpi_explicito_se_respeta(pdf_mixto):
    escaneada = list(ingesta.iterar_paginas(pdf_mixto, dpi=200))[1]
    assert escaneada.dpi_efectivo == 200
    alto, ancho = escaneada.imagen.shape[:2]
    assert ancho == pytest.approx(612 * 200 / 72, abs=2)
    assert alto == pytest.approx(792 * 200 / 72, abs=2)


def test_calcular_zoom_limites():
    # carta: lo limita el lado objetivo de 3200 px
    zoom, dpi = pdf._calcular_zoom(0, 612, 792)
    assert zoom == pytest.approx(3200 / 792) and dpi == 291
    # página pequeña: lo limita el techo de 300 DPI
    zoom, dpi = pdf._calcular_zoom(0, 200, 300)
    assert zoom == pytest.approx(300 / 72) and dpi == 300
    # página enorme (plano): piso de 150 DPI
    zoom, dpi = pdf._calcular_zoom(0, 2160, 3024)
    assert zoom == pytest.approx(150 / 72) and dpi == 150
    # página monstruosa: tope absoluto de píxeles manda sobre el piso
    zoom, dpi = pdf._calcular_zoom(0, 7000, 10000)
    assert zoom == pytest.approx(10_000 / 10_000) and dpi == 72
    # dpi explícito: sin recortes
    zoom, dpi = pdf._calcular_zoom(450, 612, 792)
    assert zoom == pytest.approx(450 / 72) and dpi == 450


def test_texto_util_umbral_y_basura():
    assert not pdf._texto_util("x" * 50)
    assert pdf._texto_util("x" * 51)
    assert not pdf._texto_util("")
    assert not pdf._texto_util("x" * 60 + "�" * 40)   # capa rota: >5% basura


# ---------------------------------------------------------------- PDF: slices y errores

def test_paginas_slice(pdf_mixto):
    assert [p.indice for p in ingesta.iterar_paginas(pdf_mixto, paginas=slice(1, None))] == [1, 2]
    assert [p.indice for p in ingesta.iterar_paginas(pdf_mixto, paginas=slice(None, None, 2))] == [0, 2]
    assert [p.indice for p in ingesta.iterar_paginas(pdf_mixto, paginas=slice(-1, None))] == [2]
    assert list(ingesta.iterar_paginas(pdf_mixto, paginas=slice(5, 9))) == []


def test_pdf_corrupto_lanza_al_llamar(tmp_path):
    ruta = tmp_path / "corrupto.pdf"
    ruta.write_bytes(b"esto no es un pdf de verdad " * 20)
    with pytest.raises(IngestaError, match="no se pudo abrir el PDF"):
        ingesta.iterar_paginas(ruta)
    # un corrupto NO es un cifrado: la subclase dedicada no debe saltar aquí
    with pytest.raises(IngestaError) as info:
        ingesta.iterar_paginas(ruta)
    assert not isinstance(info.value, ingesta.PdfCifradoError)


def _pdf_cifrado(tmp_path, password="clave-secreta-42"):
    """PDF nativo cifrado con contraseña de usuario (pikepdf, AES)."""
    origen = tmp_path / "claro.pdf"
    with pikepdf.new() as doc:
        _agregar_pagina(doc, texto=TEXTO_LARGO)
        doc.save(origen)
    ruta = tmp_path / "cifrado.pdf"
    with pikepdf.open(origen) as doc:
        doc.save(ruta, encryption=pikepdf.Encryption(user=password, owner=password))
    return ruta, password


def test_pdf_cifrado_sin_password_lanza_error_dedicado(tmp_path):
    """Cifrado ≠ corrupto: subclase distinguible SIN parsear mensajes en inglés."""
    ruta, _ = _pdf_cifrado(tmp_path)
    with pytest.raises(ingesta.PdfCifradoError, match="cifrado.*requiere contraseña"):
        ingesta.iterar_paginas(ruta)
    # capturable también como el genérico (retrocompatibilidad)
    assert issubclass(ingesta.PdfCifradoError, IngestaError)


def test_pdf_cifrado_password_incorrecta_lanza_dedicado(tmp_path):
    ruta, _ = _pdf_cifrado(tmp_path)
    with pytest.raises(ingesta.PdfCifradoError, match="incorrecta"):
        ingesta.iterar_paginas(ruta, password="no-es-esta")


def test_pdf_cifrado_se_abre_con_password(tmp_path):
    ruta, password = _pdf_cifrado(tmp_path)
    paginas = list(ingesta.iterar_paginas(ruta, password=password))
    assert len(paginas) == 1
    assert paginas[0].texto_nativo is not None
    assert "prestación" in paginas[0].texto_nativo
    # el cargador perezoso conserva la contraseña: reabre y renderiza solo
    img = paginas[0].imagen
    assert isinstance(img, np.ndarray) and img.shape[2] == 3


def test_pagina_irrenderizable_no_corta_la_iteracion(pdf_mixto, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("fallo simulado de pdfium")
    monkeypatch.setattr(pdf, "_renderizar", boom)
    paginas = list(ingesta.iterar_paginas(pdf_mixto))   # no explota al iterar
    assert len(paginas) == 3
    with pytest.raises(IngestaError, match="irrenderizable"):
        _ = paginas[1].imagen
    with pytest.raises(IngestaError):                   # el error queda recordado
        _ = paginas[1].imagen
    assert paginas[0].texto_nativo is not None          # la nativa sigue sirviendo
    with pytest.raises(IngestaError, match="irrenderizable"):
        _ = paginas[0].imagen                           # y su render perezoso también avisa


def test_pagina_ilegible_sale_degradada(pdf_mixto, monkeypatch):
    original = pdf._construir_pagina

    def fragil(ruta, doc, indice, dpi, password=None):
        if indice == 1:
            raise RuntimeError("metadatos ilegibles simulados")
        return original(ruta, doc, indice, dpi, password)

    monkeypatch.setattr(pdf, "_construir_pagina", fragil)
    paginas = list(ingesta.iterar_paginas(pdf_mixto))
    assert [p.indice for p in paginas] == [0, 1, 2]
    assert paginas[0].texto_nativo is not None          # las sanas no se afectan
    assert paginas[2].imagen_cargada
    degradada = paginas[1]
    assert degradada.ancho_pt == 0.0 and degradada.dpi_efectivo == 0
    with pytest.raises(IngestaError, match="ilegible"):
        _ = degradada.imagen


def test_liberar_imagen_y_recargar(pdf_mixto):
    escaneada = list(ingesta.iterar_paginas(pdf_mixto))[1]
    antes = escaneada.imagen.copy()
    escaneada.liberar_imagen()
    assert not escaneada.imagen_cargada
    despues = escaneada.imagen                          # recarga reabriendo el PDF
    assert np.array_equal(antes, despues)


def test_generador_abandonado_en_ciclo_no_bloquea_pdfium(pdf_mixto):
    """Un generador abandonado dentro de un ciclo lo finaliza un gc cualquiera; si
    ese gc cae con el candado de pdfium tomado en el mismo hilo, su ``finally``
    (cierra el documento) no puede quedarse esperando el candado para siempre."""
    import gc
    import threading

    generador = ingesta.iterar_paginas(pdf_mixto)
    next(generador)
    ciclo = [generador]
    ciclo.append(ciclo)
    del generador, ciclo

    def trabajo():
        with pdf._BLOQUEO_PDFIUM:
            gc.collect()

    hilo = threading.Thread(target=trabajo, daemon=True)
    hilo.start()
    hilo.join(10)
    if hilo.is_alive():                 # un Lock lo puede soltar otro hilo: no colgar la suite
        pdf._BLOQUEO_PDFIUM.release()
    assert not hilo.is_alive(), "el finally del generador se bloqueó en el candado de pdfium"


def test_dpi_negativo_y_extension_y_inexistente(tmp_path):
    with pytest.raises(IngestaError, match="dpi inválido"):
        ingesta.iterar_paginas(tmp_path / "x.pdf", dpi=-72)
    raro = tmp_path / "documento.docx"
    raro.write_bytes(b"x")
    with pytest.raises(IngestaError, match="extensión no soportada"):
        ingesta.iterar_paginas(raro)
    with pytest.raises(IngestaError, match="no existe"):
        ingesta.iterar_paginas(tmp_path / "no_estoy.pdf")


# ---------------------------------------------------------------- imágenes sueltas

def test_jpg_con_acentos_y_espacios_sale_bgr(tmp_path):
    ruta = tmp_path / "contrato año ñandú é ü.jpg"
    Image.new("RGB", (320, 240), (10, 200, 30)).save(ruta, format="JPEG", quality=95)
    paginas = list(ingesta.iterar_paginas(ruta))
    assert len(paginas) == 1
    pagina = paginas[0]
    assert pagina.indice == 0 and pagina.texto_nativo is None
    assert pagina.imagen_cargada
    img = pagina.imagen
    assert img.shape == (240, 320, 3) and img.dtype == np.uint8
    b, g, r = img[120, 160]                    # orden BGR (tolerancia por JPEG)
    assert abs(int(b) - 30) < 12 and abs(int(g) - 200) < 12 and abs(int(r) - 10) < 12
    assert pagina.dpi_efectivo == ingesta.DPI_IMAGEN_DEFECTO
    assert pagina.ancho_pt == pytest.approx(320 * 72 / 300)
    assert pagina.alto_pt == pytest.approx(240 * 72 / 300)


def test_imagen_dpi_de_metadatos_y_explicito(tmp_path):
    ruta = tmp_path / "escaneo.jpg"
    Image.new("RGB", (300, 150), "white").save(ruta, format="JPEG", dpi=(150, 150))
    pagina = next(ingesta.iterar_paginas(ruta))
    assert pagina.dpi_efectivo == 150
    assert pagina.ancho_pt == pytest.approx(300 * 72 / 150)
    pagina = next(ingesta.iterar_paginas(ruta, dpi=96))   # el explícito manda
    assert pagina.dpi_efectivo == 96
    assert pagina.alto_pt == pytest.approx(150 * 72 / 96)


@pytest.mark.parametrize("orientacion", range(1, 9))
def test_exif_todas_las_orientaciones_como_pil(tmp_path, orientacion):
    rng = np.random.default_rng(7)
    base = rng.integers(0, 255, (40, 70, 3), dtype=np.uint8)   # asimétrica a propósito
    exif = Image.Exif()
    exif[0x0112] = orientacion
    ruta = tmp_path / f"exif_{orientacion}.png"               # PNG: comparación exacta
    Image.fromarray(base, "RGB").save(ruta, format="PNG", exif=exif)
    with Image.open(ruta) as ref:
        esperado = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(ref)), cv2.COLOR_RGB2BGR)
    assert np.array_equal(imagenes.leer_imagen(ruta), esperado)


def test_exif_jpeg_orientacion_6(tmp_path):
    grad = np.tile(np.linspace(0, 255, 60, dtype=np.uint8), (30, 1))
    im = Image.fromarray(np.stack([grad] * 3, axis=-1), "RGB")  # 60x30 (WxH)
    exif = Image.Exif()
    exif[0x0112] = 6
    ruta = tmp_path / "rotada.jpg"
    im.save(ruta, format="JPEG", exif=exif, quality=95)
    img = imagenes.leer_imagen(ruta)
    assert img.shape[:2] == (60, 30)                           # quedó vertical
    with Image.open(ruta) as ref:
        esperado = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(ref)), cv2.COLOR_RGB2BGR)
    diff = np.abs(img.astype(np.int16) - esperado.astype(np.int16))
    assert diff.mean() < 3                                     # decodificadores JPEG distintos


def test_png_grises_y_bmp_salen_tres_canales(tmp_path):
    gris = tmp_path / "gris.png"
    Image.new("L", (50, 60), 128).save(gris, format="PNG")
    assert next(ingesta.iterar_paginas(gris)).imagen.shape == (60, 50, 3)
    bmp = tmp_path / "mapa de bits ó.bmp"
    Image.new("RGB", (40, 30), "black").save(bmp, format="BMP")
    assert next(ingesta.iterar_paginas(bmp)).imagen.shape == (30, 40, 3)


def test_imagen_corrupta_lanza_por_pagina(tmp_path):
    ruta = tmp_path / "rota.jpg"
    ruta.write_bytes(b"\xff\xd8\xff" + b"basura" * 50)
    iterador = ingesta.iterar_paginas(ruta)               # la llamada no falla
    with pytest.raises(IngestaError, match="decodificar"):
        next(iterador)


def test_imagen_respeta_slice(tmp_path):
    ruta = tmp_path / "una.png"
    Image.new("RGB", (20, 20), "white").save(ruta, format="PNG")
    assert list(ingesta.iterar_paginas(ruta, paginas=slice(1, None))) == []
    assert [p.indice for p in ingesta.iterar_paginas(ruta, paginas=slice(0, 1))] == [0]


# ---------------------------------------------------------------- TIFF multipágina

def _tiff_multipagina(ruta, colores=((250, 0, 0), (0, 250, 0), (0, 0, 250))):
    """TIFF de un frame por color (RGB), con DPI declarado."""
    frames = [Image.new("RGB", (64, 48), c) for c in colores]
    frames[0].save(ruta, format="TIFF", save_all=True, append_images=frames[1:],
                   dpi=(200, 200))
    return ruta


def test_tiff_multipagina_itera_todos_los_frames(tmp_path):
    """Un TIFF de 3 frames produce 3 páginas: ningún frame se pierde en silencio."""
    ruta = _tiff_multipagina(tmp_path / "escaneo árbol.tif")
    paginas = list(ingesta.iterar_paginas(ruta))
    assert [p.indice for p in paginas] == [0, 1, 2]
    # cada página trae SU frame (colores distintos, en BGR)
    for pagina, rgb in zip(paginas, ((250, 0, 0), (0, 250, 0), (0, 0, 250))):
        img = pagina.imagen
        assert img.shape == (48, 64, 3) and img.dtype == np.uint8
        b, g, r = (int(v) for v in img[24, 32])
        assert abs(r - rgb[0]) < 8 and abs(g - rgb[1]) < 8 and abs(b - rgb[2]) < 8
        assert pagina.dpi_efectivo == 200
        assert pagina.ancho_pt == pytest.approx(64 * 72 / 200)


def test_tiff_multipagina_slice_y_recarga(tmp_path):
    ruta = _tiff_multipagina(tmp_path / "tres.tiff")
    assert [p.indice for p in ingesta.iterar_paginas(ruta, paginas=slice(1, None))] == [1, 2]
    pagina = next(ingesta.iterar_paginas(ruta, paginas=slice(2, 3)))
    antes = pagina.imagen.copy()
    pagina.liberar_imagen()
    assert not pagina.imagen_cargada
    assert np.array_equal(pagina.imagen, antes)     # el cargador recarga SU frame


def test_tiff_de_un_solo_frame_sigue_siendo_una_pagina(tmp_path):
    ruta = tmp_path / "uno.tif"
    Image.new("L", (30, 20), 128).save(ruta, format="TIFF")
    paginas = list(ingesta.iterar_paginas(ruta))
    assert len(paginas) == 1
    assert paginas[0].imagen.shape == (20, 30, 3)


def test_contar_frames_robusto(tmp_path):
    import warnings

    ruta = _tiff_multipagina(tmp_path / "tres.tif")
    assert imagenes.contar_frames(ruta) == 3
    plano = tmp_path / "plano.png"
    Image.new("RGB", (10, 10), "white").save(plano, format="PNG")
    assert imagenes.contar_frames(plano) == 1
    rota = tmp_path / "rota.tif"
    rota.write_bytes(b"II*\x00basura")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")             # PIL avisa del EXIF corrupto
        assert imagenes.contar_frames(rota) == 1    # el error legible llega al decodificar


# ------------------------------------------------- tope de MPx (imágenes sueltas)
# Caso patológico de RESULTADOS-v0.1 §3: una JPG de 38 MPx sin tope de
# resolución de trabajo disparaba ~1.9 GB de RAM y 13 s/pág. La fixture
# ``imagen_gigante`` (conftest) reproduce el caso con 31.7 MPx sintéticos:
# 6600x4800 px sin DPI declarado → 300 dpi asumidos, tope 3200 →
# dpi de trabajo floor(300·3200/6600) = 145, escala 145/300, trabajo 3190x2320.


def _memoria_privada_bytes() -> int:
    """``PrivateUsage`` (bytes comprometidos) del proceso vía ``GetProcessMemoryInfo``."""
    import ctypes
    from ctypes import wintypes

    class ContadoresMemoria(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t)]

    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(ContadoresMemoria), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # sin restype, el pseudo-handle -1 se trunca a 32 bits en x64 y la llamada falla
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    contadores = ContadoresMemoria()
    contadores.cb = ctypes.sizeof(contadores)
    ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(),
                                    ctypes.byref(contadores), contadores.cb)
    assert ok, f"GetProcessMemoryInfo falló (error {ctypes.get_last_error()})"
    return int(contadores.PrivateUsage)


def test_imagen_gigante_se_reescala_al_tope(imagen_gigante, monkeypatch):
    monkeypatch.delenv(imagenes.VAR_MAX_LADO, raising=False)
    pagina = next(ingesta.iterar_paginas(imagen_gigante))
    # el DPI de trabajo se fija ENTERO primero y la escala se deriva de él
    assert pagina.dpi_efectivo == 145
    assert pagina.escala_carga == pytest.approx(145 / 300)
    img = pagina.imagen
    assert img.shape == (2320, 3190, 3) and img.dtype == np.uint8
    assert img.min() < 100                         # el texto/bandas sobreviven
    # el tamaño físico en pt es el ORIGINAL (6600x4800 px a 300 dpi)
    assert pagina.ancho_pt == pytest.approx(1584.0)
    assert pagina.alto_pt == pytest.approx(1152.0)
    # contrato del pipeline sobre la imagen de trabajo: px ≈ pt·dpi/72
    assert img.shape[1] == pytest.approx(pagina.ancho_pt * pagina.dpi_efectivo / 72, abs=1)
    assert img.shape[0] == pytest.approx(pagina.alto_pt * pagina.dpi_efectivo / 72, abs=1)


def test_imagen_gigante_recarga_identica_tras_liberar(imagen_gigante, monkeypatch):
    monkeypatch.delenv(imagenes.VAR_MAX_LADO, raising=False)
    pagina = next(ingesta.iterar_paginas(imagen_gigante))
    antes = pagina.imagen.copy()
    pagina.liberar_imagen()
    assert not pagina.imagen_cargada
    # la recarga lleva la escala FIJADA en el cargador: ni un cambio del
    # entorno a mitad de proceso altera las dimensiones de las cajas
    monkeypatch.setenv(imagenes.VAR_MAX_LADO, "0")
    assert np.array_equal(pagina.imagen, antes)


@pytest.mark.skipif(sys.platform != "win32",
                    reason="GetProcessMemoryInfo es API de Windows")
def test_imagen_gigante_ram_acotada(imagen_gigante, monkeypatch):
    """El delta de RAM retenida con tope queda lejos de los ~95 MB del bitmap completo."""
    import gc

    monkeypatch.delenv(imagenes.VAR_MAX_LADO, raising=False)
    gc.collect()
    antes = _memoria_privada_bytes()
    con_tope = next(ingesta.iterar_paginas(imagen_gigante))
    assert con_tope.imagen is not None
    gc.collect()
    delta_con_tope = _memoria_privada_bytes() - antes
    del con_tope
    gc.collect()

    monkeypatch.setenv(imagenes.VAR_MAX_LADO, "0")     # 0 = sin tope (control)
    antes = _memoria_privada_bytes()
    sin_tope = next(ingesta.iterar_paginas(imagen_gigante))
    assert sin_tope.imagen.shape == (4800, 6600, 3)    # intacta de verdad
    assert sin_tope.escala_carga == 1.0
    gc.collect()
    delta_sin_tope = _memoria_privada_bytes() - antes

    # retenido con tope ~22 MB (3190·2320·3); sin tope ~95 MB (6600·4800·3)
    assert delta_con_tope < 60_000_000, f"delta con tope: {delta_con_tope / 1e6:.0f} MB"
    assert delta_sin_tope > 80_000_000, f"delta sin tope: {delta_sin_tope / 1e6:.0f} MB"
    assert delta_con_tope < delta_sin_tope / 2


def test_imagen_pequena_no_se_toca(tmp_path, monkeypatch):
    monkeypatch.delenv(imagenes.VAR_MAX_LADO, raising=False)
    ruta = tmp_path / "normal.jpg"
    Image.new("RGB", (320, 240), "white").save(ruta, format="JPEG", dpi=(150, 150))
    pagina = next(ingesta.iterar_paginas(ruta))
    assert pagina.escala_carga == 1.0
    assert pagina.dpi_efectivo == 150
    assert pagina.imagen.shape == (240, 320, 3)
    assert pagina.ancho_pt == pytest.approx(320 * 72 / 150)


def test_tope_configurable_por_entorno(tmp_path, monkeypatch):
    ruta = tmp_path / "media.png"
    Image.new("RGB", (400, 300), "white").save(ruta, format="PNG", dpi=(150, 150))
    monkeypatch.setenv(imagenes.VAR_MAX_LADO, "200")
    pagina = next(ingesta.iterar_paginas(ruta))
    assert pagina.dpi_efectivo == 75                   # floor(150·200/400)
    assert pagina.escala_carga == pytest.approx(0.5)
    assert pagina.imagen.shape == (150, 200, 3)
    assert pagina.ancho_pt == pytest.approx(400 * 72 / 150)   # pt ORIGINALES
    # dpi explícito: declara la densidad ORIGINAL y el tope sigue rigiendo
    pagina = next(ingesta.iterar_paginas(ruta, dpi=100))
    assert pagina.dpi_efectivo == 50
    assert pagina.escala_carga == pytest.approx(0.5)
    assert pagina.ancho_pt == pytest.approx(400 * 72 / 100)


def test_exif_y_tope_combinados(tmp_path, monkeypatch):
    """La corrección EXIF endereza primero; el tope reduce el frame ya derecho."""
    monkeypatch.setenv(imagenes.VAR_MAX_LADO, "300")
    exif = Image.Exif()
    exif[0x0112] = 6                                   # 90° horario al mostrar
    ruta = tmp_path / "vertical.png"
    Image.new("RGB", (600, 300), (200, 10, 30)).save(ruta, format="PNG", exif=exif)
    pagina = next(ingesta.iterar_paginas(ruta))
    # enderezada queda 300x600 (WxH); lado largo 600 > 300 → escala 0.5
    assert pagina.escala_carga == pytest.approx(0.5)
    assert pagina.dpi_efectivo == 150
    img = pagina.imagen
    assert img.shape == (300, 150, 3)
    b, g, r = (int(v) for v in img[150, 75])           # color en BGR intacto
    assert abs(b - 30) < 8 and abs(g - 10) < 8 and abs(r - 200) < 8
    assert pagina.ancho_pt == pytest.approx(300 * 72 / 300)
    assert pagina.alto_pt == pytest.approx(600 * 72 / 300)


def test_tiff_multipagina_frames_reescalados(tmp_path, monkeypatch):
    """El tope aplica frame a frame; la recarga reproduce el frame reducido."""
    monkeypatch.setenv(imagenes.VAR_MAX_LADO, "32")
    ruta = _tiff_multipagina(tmp_path / "tres reducido.tif")   # 64x48 a 200 dpi
    paginas = list(ingesta.iterar_paginas(ruta))
    assert [p.indice for p in paginas] == [0, 1, 2]
    for pagina, rgb in zip(paginas, ((250, 0, 0), (0, 250, 0), (0, 0, 250))):
        assert pagina.dpi_efectivo == 100                      # floor(200·32/64)
        assert pagina.escala_carga == pytest.approx(0.5)
        img = pagina.imagen
        assert img.shape == (24, 32, 3)
        b, g, r = (int(v) for v in img[12, 16])
        assert abs(r - rgb[0]) < 8 and abs(g - rgb[1]) < 8 and abs(b - rgb[2]) < 8
        assert pagina.ancho_pt == pytest.approx(64 * 72 / 200)  # pt originales
    pagina = paginas[1]                       # frame >0: recarga por el camino PIL
    antes = pagina.imagen.copy()
    pagina.liberar_imagen()
    assert np.array_equal(pagina.imagen, antes)   # INTER_AREA es determinista


def test_escala_de_carga_dpi_entero_exacto():
    # gigante 6600 px a 300 dpi, tope 3200: el DPI de trabajo entero va primero
    escala, dpi = imagenes.escala_de_carga(6600, 300, 3200)
    assert dpi == 145
    assert escala == pytest.approx(145 / 300)
    assert round(6600 * escala) == 3190
    # sin exceso o sin tope: intacta
    assert imagenes.escala_de_carga(3200, 300, 3200) == (1.0, 300)
    assert imagenes.escala_de_carga(50, 300, 3200) == (1.0, 300)
    assert imagenes.escala_de_carga(50_000, 300, 0) == (1.0, 300)
    # barrido: jamás agranda, jamás excede el tope y la escala deriva del DPI entero
    for lado in range(3201, 24001, 777):
        for dpi0 in (72, 96, 150, 300, 600, 1200):
            escala, dpi_t = imagenes.escala_de_carga(lado, dpi0, 3200)
            assert 0.0 < escala <= 1.0 and dpi_t >= 1
            assert round(lado * escala) <= 3200
            assert escala == pytest.approx(dpi_t / dpi0)


def test_max_lado_trabajo_entorno(monkeypatch, caplog):
    monkeypatch.delenv(imagenes.VAR_MAX_LADO, raising=False)
    assert imagenes.max_lado_trabajo() == 3200       # objetivo del render de PDF
    monkeypatch.setenv(imagenes.VAR_MAX_LADO, "2000")
    assert imagenes.max_lado_trabajo() == 2000
    monkeypatch.setenv(imagenes.VAR_MAX_LADO, "0")
    assert imagenes.max_lado_trabajo() == 0          # 0 = sin tope
    with caplog.at_level(logging.WARNING, logger="legereocr.ingesta.imagenes"):
        monkeypatch.setenv(imagenes.VAR_MAX_LADO, "tres mil")
        assert imagenes.max_lado_trabajo() == 3200   # errata: no cambia nada
        monkeypatch.setenv(imagenes.VAR_MAX_LADO, "-5")
        assert imagenes.max_lado_trabajo() == 3200
    assert sum("ignorada" in registro.message for registro in caplog.records) == 2

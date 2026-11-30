"""Auditoría defensiva — Vector 1: ENTRADA HOSTIL (parsers de archivos).

El OCR procesa documentos de terceros (entrada NO confiable) por parsers en C
(PDFium, Pillow, OpenCV). Cada test (a) demuestra que un ataque concreto se
BLOQUEA con la defensa vigente y (b) que el uso legítimo sigue funcionando.

Los archivos de tortura son SINTÉTICOS (sin documentos reales) y los fabrica
``benchmark/seguridad/generar_entrada.py`` — el mismo generador que la
inspección manual, para que el test y el PoC compartan exactamente los bytes.

Lo que reventaba ANTES de este hardening (medido):
  * Bomba de imagen: ``cv2.imdecode`` (camino frame 0) decodifica un PNG de
    138 B que declara 60000×60000 → intenta asignar ~10.8 GB en BGR → OOM/crash
    en una máquina de 8 GB. ``_metadatos``/``contar_frames`` se TRAGABAN el
    error de Pillow y devolvían valores benignos.
  * Multipágina abusivo: sin tope, un TIFF/PDF que declara millones de
    páginas/frames entra al bucle de iteración.
La defensa: ``legereocr.limites`` (topes de px/páginas/bytes desde env) +
guardia por cabecera en ``ingesta.imagenes`` ANTES de decodificar.
"""

import io
import struct
import time

import numpy as np
import pytest
from PIL import Image

from benchmark.seguridad import generar_entrada as gen
from legereocr import ingesta, limites
from legereocr.ingesta import IngestaError, PdfCifradoError, SeguridadError, imagenes

# Cota dura: ninguna ruta de ingesta sobre entrada hostil debe tardar más que
# esto (delata un cuelgue; los rechazos reales son de milisegundos).
TOPE_SEGUNDOS = 20.0


@pytest.fixture(scope="module")
def torturas(tmp_path_factory):
    """Batería de archivos de tortura sintéticos (módulo: se genera una vez).

    Los archivos son entradas de SOLO LECTURA (ningún test los muta), así que
    compartirlos entre tests es seguro y evita regenerar la batería una vez por
    test.
    """
    return gen.generar_todo(tmp_path_factory.mktemp("torturas"))


def _ingerir(ruta, password=None):
    """Itera el documento y materializa cada imagen, acotando el tiempo.

    Devuelve (n_paginas, n_errores_de_pagina). Una excepción al CREAR el
    iterador o al iterar se propaga (el test la espera). El tope de tiempo
    convierte un eventual cuelgue en fallo de test, no en suite colgada.
    """
    t0 = time.perf_counter()
    paginas = list(ingesta.iterar_paginas(ruta, password=password))
    n_err = 0
    for pagina in paginas:
        try:
            _ = pagina.imagen
        except IngestaError:
            n_err += 1
    assert time.perf_counter() - t0 < TOPE_SEGUNDOS, "ingesta demasiado lenta (¿cuelgue?)"
    return len(paginas), n_err


# ============================ 1. BOMBA DE DESCOMPRESIÓN ============================

def test_bomba_png_cabecera_forjada_se_rechaza(torturas):
    """PNG de 138 B que declara 60000×60000 (3.6 Gpx): rechazo por cabecera."""
    ruta = torturas["bomba_cabecera"]
    assert ruta.stat().st_size < 1000          # diminuto: el daño está en la cabecera
    t0 = time.perf_counter()
    with pytest.raises(SeguridadError):
        list(ingesta.iterar_paginas(ruta))
    # se rechaza ANTES de asignar nada: instantáneo, no hay OOM ni cuelgue
    assert time.perf_counter() - t0 < 1.0


def test_bomba_png_solida_decodificable_se_rechaza_antes_de_asignar(torturas):
    """PNG sólido 16000×16000 (256 Mpx, 768 MB en BGR): rechazo antes del alloc."""
    with pytest.raises(SeguridadError):
        _ingerir(torturas["bomba_solida"])


def test_bomba_tiff_se_rechaza(torturas):
    """TIFF 14000×14000 (196 Mpx): el camino frame 0 (cv2) también queda cubierto."""
    with pytest.raises(SeguridadError):
        _ingerir(torturas["bomba_tiff"])


def test_bomba_es_subclase_de_ingesta_error(torturas):
    """SeguridadError es un IngestaError: quien captura el genérico sigue cubierto."""
    assert issubclass(SeguridadError, IngestaError)
    with pytest.raises(IngestaError):          # capturable como genérico
        list(ingesta.iterar_paginas(torturas["bomba_cabecera"]))


def test_guardia_pixeles_actua_antes_del_tope_de_lado_de_trabajo(tmp_path, monkeypatch):
    """El tope de px (seguridad) rechaza ANTES que el tope de lado (rendimiento).

    El tope de lado de trabajo REDUCE la imagen (no rechaza) y solo actúa tras
    decodificar; por eso no puede contener una bomba. Con una imagen sobre el
    tope de píxeles, la ingesta lanza SeguridadError aunque el tope de lado esté
    activo — la RAM jamás se asigna.
    """
    monkeypatch.setenv(limites.VAR_MAX_PIXELES, "5000000")     # 5 Mpx
    monkeypatch.setenv(imagenes.VAR_MAX_LADO, "3200")          # tope de lado activo
    ruta = tmp_path / "media.png"
    Image.fromarray(np.zeros((3000, 4000), dtype=np.uint8), "L").save(ruta)  # 12 Mpx
    with pytest.raises(SeguridadError, match="bomba de descompresión"):
        next(ingesta.iterar_paginas(ruta))


def test_pixeles_configurable_rechaza_y_permite(tmp_path, monkeypatch):
    """LEGERE_MAX_PIXELS estricto rechaza; con holgura, la MISMA imagen pasa."""
    ruta = tmp_path / "doce_mpx.jpg"
    arr = (np.random.default_rng(0).random((3000, 4000, 3)) * 255).astype(np.uint8)
    Image.fromarray(arr, "RGB").save(ruta, format="JPEG", quality=80)
    monkeypatch.setenv(limites.VAR_MAX_PIXELES, "5000000")     # 5 Mpx < 12 Mpx
    with pytest.raises(SeguridadError):
        next(ingesta.iterar_paginas(ruta))
    monkeypatch.setenv(limites.VAR_MAX_PIXELES, "0")           # 0 = sin tope de px
    monkeypatch.setenv(imagenes.VAR_MAX_LADO, "0")             # 0 = sin tope de lado
    pagina = next(ingesta.iterar_paginas(ruta))
    assert pagina.imagen.shape[:2] == (3000, 4000)            # decodifica entera


def test_guardia_post_decode_si_la_cabecera_no_informa(tmp_path, monkeypatch):
    """Defensa en profundidad: cabecera ilegible (0,0) → se verifica tras decodificar.

    Si ``_dimensiones_cabecera`` no pudo informar (formato raro, cabecera
    mentida), cv2 podría decodificar igual algo grande; el guardia post-decode
    sobre ``img.shape`` lo rechaza antes de que el pipeline copie la matriz.
    """
    ruta = tmp_path / "doce.png"
    Image.fromarray(np.zeros((3000, 4000), dtype=np.uint8), "L").save(ruta)  # 12 Mpx
    monkeypatch.setattr(imagenes, "_dimensiones_cabecera", lambda datos: (0, 0))
    monkeypatch.setenv(limites.VAR_MAX_PIXELES, "5000000")     # 5 Mpx
    with pytest.raises(SeguridadError):
        next(ingesta.iterar_paginas(ruta))


def test_imagen_gigante_legitima_no_la_rechaza_el_default(imagen_gigante, monkeypatch):
    """El default (150 Mpx) NO toca el caso legítimo de 31.7 Mpx (regresión)."""
    monkeypatch.delenv(limites.VAR_MAX_PIXELES, raising=False)
    monkeypatch.delenv(imagenes.VAR_MAX_LADO, raising=False)
    pagina = next(ingesta.iterar_paginas(imagen_gigante))
    assert pagina.imagen is not None           # se procesa (con su reducción de trabajo)
    assert pagina.escala_carga < 1.0           # el tope de LADO sí actúa (rendimiento)


# ============================ 2. MULTIPÁGINA ABUSIVO ============================

def test_tiff_muchos_frames_se_rechaza_por_conteo(torturas):
    """TIFF con 8000 frames (> 5000): rechazo por el conteo de IFDs, sin iterar."""
    with pytest.raises(SeguridadError, match="páginas/frames"):
        _ingerir(torturas["muchos_frames"])


def test_paginas_configurable_y_pereza_bajo_ataque(tmp_path, monkeypatch):
    """LEGERE_MAX_PAGINAS rechaza ANTES de decodificar frame alguno (sin materializar).

    El frame 0 de este TIFF es legítimo y diminuto; aun así, con el tope a 3 y
    5 frames declarados, la ingesta NO decodifica nada: rechaza por el conteo.
    Un decode espía falla el test si llegara a ejecutarse.
    """
    ruta = tmp_path / "cinco_frames.tiff"
    uno = Image.new("L", (8, 8), 128)
    uno.save(ruta, format="TIFF", save_all=True, append_images=[uno] * 4)  # 5 frames

    espiado = {"decodes": 0}
    real = imagenes.leer_frame_y_dpi

    def espia(r, i):
        espiado["decodes"] += 1
        return real(r, i)

    monkeypatch.setattr(imagenes, "leer_frame_y_dpi", espia)
    monkeypatch.setenv(limites.VAR_MAX_PAGINAS, "3")
    with pytest.raises(SeguridadError):
        list(ingesta.iterar_paginas(ruta))
    assert espiado["decodes"] == 0             # ni un frame se materializó

    monkeypatch.setenv(limites.VAR_MAX_PAGINAS, "0")   # 0 = sin tope: vuelve a fluir
    assert [p.indice for p in ingesta.iterar_paginas(ruta)] == [0, 1, 2, 3, 4]


def test_pdf_muchas_paginas_declaradas_se_rechaza(tmp_path, monkeypatch):
    """Un PDF con más páginas que el tope se rechaza por len(doc), sin renderizar."""
    import pikepdf

    ruta = tmp_path / "muchas_paginas.pdf"
    with pikepdf.new() as doc:
        for _ in range(12):
            doc.add_blank_page(page_size=(200, 200))
        doc.save(ruta)
    monkeypatch.setenv(limites.VAR_MAX_PAGINAS, "5")
    with pytest.raises(SeguridadError, match="páginas/frames"):
        list(ingesta.iterar_paginas(ruta))
    # control: con el tope por encima, el mismo PDF se itera entero
    monkeypatch.setenv(limites.VAR_MAX_PAGINAS, "100")
    assert len(list(ingesta.iterar_paginas(ruta))) == 12


# ============== 2b. PDF: TOPE DE PÍXELES DEL RENDER (auditoría oct-2026, X02) ==============
#
# Antes: LEGERE_MAX_PIXELS solo se aplicaba a imágenes. Una página PDF se acotaba
# por LADO_ABSOLUTO_MAX_PX (10 000 px de lado largo) en modo adaptativo y por
# NADA a DPI fijo: una MediaBox de 14400x14400 pt a 300 DPI pedía a pdfium un
# bitmap de 3.6 Gpx (~14 GB en BGRA). Ahora el modo adaptativo reduce el zoom
# hasta caber en el tope y el DPI fijo que lo excede se rechaza ANTES del render.

def _pdf_mediabox(ruta, ancho_pt, alto_pt, n_paginas=1):
    """PDF en blanco cuyas páginas declaran una MediaBox arbitraria (sin capa de texto)."""
    import pikepdf

    with pikepdf.new() as doc:
        for _ in range(n_paginas):
            doc.add_blank_page(page_size=(612, 792))
        doc.pages[-1].obj.MediaBox = pikepdf.Array([0, 0, ancho_pt, alto_pt])
        doc.save(ruta)
    return ruta


@pytest.fixture
def renders_pedidos(monkeypatch):
    """Espía de ``PdfPage.render``: anota los px que se piden a pdfium.

    Si una regresión pidiera un bitmap de GB, el espía lo corta antes de asignar
    (el test falla en vez de llevarse la RAM del servidor).
    """
    import math

    import pypdfium2 as pdfium

    pedidos = []
    original = pdfium.PdfPage.render

    def espia(self, scale=1, **kwargs):
        ancho_pt, alto_pt = self.get_size()
        px = math.ceil(ancho_pt * scale) * math.ceil(alto_pt * scale)
        pedidos.append(px)
        assert px <= 200_000_000, f"render de {px} px pedido a pdfium"
        return original(self, scale=scale, **kwargs)

    monkeypatch.setattr(pdfium.PdfPage, "render", espia)
    return pedidos


def test_pdf_adaptativo_acota_el_bitmap_al_tope_de_pixeles(tmp_path, monkeypatch,
                                                            renders_pedidos):
    """MediaBox enorme a DPI adaptativo: el bitmap cabe en LEGERE_MAX_PIXELS."""
    ruta = _pdf_mediabox(tmp_path / "plano.pdf", 20000, 2000)
    monkeypatch.setenv(limites.VAR_MAX_PIXELES, "1000000")
    pagina = list(ingesta.iterar_paginas(ruta))[0]
    alto, ancho = pagina.imagen.shape[:2]
    assert ancho * alto <= 1_000_000
    assert ancho * alto > 900_000                # se acota, no se tira resolución de más
    assert max(renders_pedidos) <= 1_000_000     # nunca se pidió más a pdfium
    assert pagina.dpi_efectivo < 36              # el DPI informado refleja la reducción
    # control: sin el tope configurado rige el de lado absoluto (10 000 px)
    monkeypatch.setenv(limites.VAR_MAX_PIXELES, "0")
    assert list(ingesta.iterar_paginas(ruta))[0].imagen.shape[1] == 10_000


@pytest.mark.parametrize("ancho_pt,alto_pt,tope", [
    (20000, 2000, 1_000_000), (14400, 14400, 50_000_000), (14400, 3, 5_000),
    (3, 14400, 7), (612, 792, 1),
])
def test_acotar_zoom_es_exacto_y_maximal(monkeypatch, ancho_pt, alto_pt, tope):
    """El zoom acotado respeta el tope con el redondeo de pdfium y no deja margen de más."""
    from legereocr.ingesta import pdf

    monkeypatch.setenv(limites.VAR_MAX_PIXELES, str(tope))
    zoom, _ = pdf._calcular_zoom(0, ancho_pt, alto_pt)
    ancho, alto = pdf._pixeles_bitmap(ancho_pt, alto_pt, zoom)
    assert 0 < zoom and ancho * alto <= tope
    ancho2, alto2 = pdf._pixeles_bitmap(ancho_pt, alto_pt, zoom * 1.01)
    assert ancho2 * alto2 > tope


def test_pdf_dpi_fijo_que_excede_el_tope_se_rechaza_sin_render(tmp_path, monkeypatch,
                                                                renders_pedidos):
    """DPI fijo = contrato del llamador: no se rebaja; la página se rechaza tipada.

    El rechazo es POR PÁGINA (se difiere a ``.imagen``): la página sana del mismo
    documento se renderiza normal.
    """
    ruta = _pdf_mediabox(tmp_path / "mixto.pdf", 612 * 4, 792 * 4, n_paginas=2)
    monkeypatch.setenv(limites.VAR_MAX_PIXELES, "20000000")
    sana, enorme = list(ingesta.iterar_paginas(ruta, dpi=300))
    from legereocr.ingesta import pdf

    ancho, alto = pdf._pixeles_bitmap(612, 792, 300 / 72)
    assert sana.imagen.shape[:2] == (alto, ancho)
    with pytest.raises(SeguridadError, match="supera el tope"):
        _ = enorme.imagen
    with pytest.raises(SeguridadError):          # el rechazo queda recordado
        _ = enorme.imagen
    assert renders_pedidos == [ancho * alto]     # la enorme jamás llegó a pdfium


def test_pdf_mediabox_monstruosa_a_dpi_fijo_con_tope_por_defecto(tmp_path, monkeypatch,
                                                                  renders_pedidos):
    """14400x14400 pt a 300 DPI = 3.6 Gpx: el tope por defecto lo rechaza antes del render."""
    ruta = _pdf_mediabox(tmp_path / "monstruo.pdf", 14400, 14400)
    monkeypatch.delenv(limites.VAR_MAX_PIXELES, raising=False)
    n_paginas, n_errores = _ingerir_con_dpi(ruta, 300)
    assert (n_paginas, n_errores) == (1, 1)
    assert renders_pedidos == []


def test_pdf_cargador_perezoso_tambien_aplica_el_tope(tmp_path, monkeypatch,
                                                      renders_pedidos):
    """El render por ruta (cargador de páginas nativas) pasa por el mismo guardia."""
    from legereocr.ingesta import pdf

    ruta = _pdf_mediabox(tmp_path / "carta.pdf", 612, 792)
    monkeypatch.setenv(limites.VAR_MAX_PIXELES, "1000000")
    with pytest.raises(SeguridadError, match="página 0"):
        pdf._renderizar_por_ruta(str(ruta), 0, 300 / 72)
    assert renders_pedidos == []
    ancho, alto = pdf._pixeles_bitmap(612, 792, 100 / 72)
    assert pdf._renderizar_por_ruta(str(ruta), 0, 100 / 72).shape[:2] == (alto, ancho)


def _ingerir_con_dpi(ruta, dpi):
    paginas = list(ingesta.iterar_paginas(ruta, dpi=dpi))
    n_err = 0
    for pagina in paginas:
        try:
            _ = pagina.imagen
        except SeguridadError:
            n_err += 1
    return len(paginas), n_err


# ============== 3b. IMÁGENES EMBEBIDAS EN UN PDF (X10: memoria acotada) ==============

def _renderiza_error(ruta):
    """Itera el PDF y devuelve el error de la 1.ª página (None si renderiza)."""
    for pagina in ingesta.iterar_paginas(ruta):
        try:
            _ = pagina.imagen
        except IngestaError as exc:
            return exc
    return None


@pytest.mark.parametrize("clave", ["pdf_imagen_declarada", "pdf_imagen_flate"])
def test_pdf_imagen_embebida_gigante_se_rechaza_antes_de_renderizar(
        torturas, clave, monkeypatch, renders_pedidos):
    """60000x60000 declarada o 40000x40000 en flate: SeguridadError con el tope por defecto."""
    monkeypatch.delenv(limites.VAR_MAX_PIXELES_PAGINA, raising=False)
    exc = _renderiza_error(torturas[clave])
    assert isinstance(exc, SeguridadError), exc
    assert limites.VAR_MAX_PIXELES_PAGINA in str(exc)
    assert renders_pedidos == []


def test_pdf_muchas_imagenes_medianas_suman_contra_el_tope(tmp_path, monkeypatch,
                                                           renders_pedidos):
    """Cada imagen cabe en el tope individual, pero la suma por página no."""
    ruta = gen.crear_pdf_muchas_imagenes(tmp_path, cantidad=30, lado=1000)  # 30 Mpx
    monkeypatch.setenv(limites.VAR_MAX_PIXELES_PAGINA, "10000000")
    exc = _renderiza_error(ruta)
    assert isinstance(exc, SeguridadError), exc
    assert renders_pedidos == []
    monkeypatch.setenv(limites.VAR_MAX_PIXELES_PAGINA, "0")  # sin tope: renderiza
    assert _renderiza_error(ruta) is None
    monkeypatch.setenv(limites.VAR_MAX_PIXELES_PAGINA, "40000000")
    assert _renderiza_error(ruta) is None


def test_pdf_pocas_imagenes_legitimas_no_se_rechazan_por_defecto(tmp_path, monkeypatch):
    monkeypatch.delenv(limites.VAR_MAX_PIXELES_PAGINA, raising=False)
    ruta = gen.crear_pdf_muchas_imagenes(tmp_path, cantidad=3, lado=2000)  # 12 Mpx
    assert _renderiza_error(ruta) is None


# Vías por las que pdfium decodifica imágenes que no lista como objetos de la página
# (auditoría oct-2026): 15 imágenes de 1000x1000 = 15 Mpx contra un tope de 10 Mpx.
_LADO_OCULTA, _N_OCULTAS = 1000, 15


def _pdf_imagenes_ocultas(ruta, via, n=_N_OCULTAS, paginas=1):
    import zlib

    import pikepdf
    from pikepdf import Array, Dictionary, Name

    pdf = pikepdf.Pdf.new()

    def imagen(lado=_LADO_OCULTA, k=0):
        s = pdf.make_stream(zlib.compress(bytes([k % 250]) * lado * lado))
        s.Type, s.Subtype, s.Width, s.Height = Name.XObject, Name.Image, lado, lado
        s.ColorSpace, s.BitsPerComponent, s.Filter = Name.DeviceGray, 8, Name.FlateDecode
        return s

    def con_smask(k):
        im = imagen(8, k)
        im.SMask = imagen(k=k)
        return im

    def forma(contenido, recursos):
        f = pdf.make_stream(contenido.encode())
        f.Type, f.Subtype, f.BBox = Name.XObject, Name.Form, Array([0, 0, 612, 792])
        f.Resources = recursos
        return f

    dibujar = "\n".join(f"q 612 0 0 792 0 0 cm /Im{k} Do Q" for k in range(n))
    imagenes = Dictionary({f"/Im{k}": imagen(k=k) for k in range(n)})
    recursos, contenido = Dictionary(), ""
    if via == "smask":
        recursos.XObject = Dictionary({f"/Im{k}": con_smask(k) for k in range(n)})
        contenido = dibujar
    elif via == "patron":
        celda = pdf.make_stream(dibujar.encode())
        celda.Type, celda.PatternType, celda.PaintType, celda.TilingType = Name.Pattern, 1, 1, 1
        celda.BBox, celda.XStep, celda.YStep = Array([0, 0, 612, 792]), 612, 792
        celda.Resources = Dictionary(XObject=imagenes)
        recursos.Pattern = Dictionary(P1=celda)
        contenido = "/Pattern cs /P1 scn 0 0 612 792 re f"
    elif via in ("type3", "type3_sin_recursos"):
        glifo = pdf.make_stream(("1000 0 d0 " + dibujar).encode())
        fuente = Dictionary(Type=Name.Font, Subtype=Name.Type3, FontBBox=Array([0, 0, 1000, 1000]),
                            FontMatrix=Array([0.001, 0, 0, 0.001, 0, 0]), FirstChar=65, LastChar=65,
                            Widths=Array([1000]), CharProcs=Dictionary(A=glifo),
                            Encoding=Dictionary(Type=Name.Encoding, Differences=Array([65, Name.A])))
        if via == "type3":
            fuente.Resources = Dictionary(XObject=imagenes)
        else:  # los glifos usan los recursos de la página, que la página misma no dibuja
            recursos.XObject = imagenes
        recursos.Font = Dictionary(F1=fuente)
        contenido = "BT /F1 500 Tf 50 50 Td (A) Tj ET"
    elif via == "extgstate":
        grupo = forma(dibujar, Dictionary(XObject=imagenes))
        grupo.Group = Dictionary(S=Name.Transparency, CS=Name.DeviceGray)
        recursos.ExtGState = Dictionary(G1=Dictionary(SMask=Dictionary(S=Name.Luminosity, G=grupo)))
        contenido = "/G1 gs 0 0 612 792 re f"
    elif via == "anotacion":
        contenido = "0 0 1 1 re f"
    elif via == "ciclo":
        bucle = forma("/Im0 Do /Fm0 Do", Dictionary())
        bucle.Resources = Dictionary(XObject=Dictionary(Im0=con_smask(0), Fm0=bucle))
        recursos.XObject = Dictionary(Fm0=bucle)
        contenido = "/Fm0 Do"
    elif via == "compartido":  # cada página dibuja UNA imagen con SMask del diccionario común
        recursos = pdf.make_indirect(Dictionary(
            XObject=Dictionary({f"/Im{k}": con_smask(k) for k in range(n)})))
    for i in range(paginas):
        pdf.add_blank_page(page_size=(612, 792))
        pagina = pdf.pages[i]
        if via == "heredado":
            pdf.Root.Pages.Resources = Dictionary(
                XObject=Dictionary({f"/Im{k}": con_smask(k) for k in range(n)}))
            del pagina.obj.Resources      # la página nueva trae unos vacíos que taparían los heredados
            contenido = dibujar
        else:
            pagina.Resources = recursos
        if via == "compartido":
            contenido = f"q 612 0 0 792 0 0 cm /Im{i} Do Q"
        if via == "anotacion":
            apariencia = forma(dibujar, Dictionary(XObject=imagenes))
            pagina.Annots = pdf.make_indirect(Array([pdf.make_indirect(Dictionary(
                Type=Name.Annot, Subtype=Name.Stamp, Rect=Array([0, 0, 612, 792]),
                AP=Dictionary(N=apariencia)))]))
        pagina.Contents = pdf.make_stream(contenido.encode())
    pdf.save(ruta)
    return ruta


@pytest.mark.parametrize("via", ["smask", "patron", "type3", "type3_sin_recursos",
                                 "extgstate", "anotacion", "heredado"])
def test_pdf_imagenes_que_pdfium_no_lista_suman_contra_el_tope(tmp_path, monkeypatch,
                                                               renders_pedidos, via):
    """SMask, patrón, glifo Type3, grupo de máscara suave y anotación: antes contaban 0 px."""
    ruta = _pdf_imagenes_ocultas(tmp_path / f"{via}.pdf", via)
    monkeypatch.setenv(limites.VAR_MAX_PIXELES_PAGINA, "10000000")
    exc = _renderiza_error(ruta)
    assert isinstance(exc, SeguridadError), exc
    assert renders_pedidos == []
    monkeypatch.setenv(limites.VAR_MAX_PIXELES_PAGINA, "40000000")
    assert _renderiza_error(ruta) is None


def test_pdf_recursos_compartidos_cuentan_solo_lo_que_usa_cada_pagina(tmp_path, monkeypatch):
    """Un diccionario común con 15 imágenes (y sus SMask) no se le cobra entero a cada página."""
    ruta = _pdf_imagenes_ocultas(tmp_path / "compartido.pdf", "compartido", paginas=3)
    monkeypatch.setenv(limites.VAR_MAX_PIXELES_PAGINA, "10000000")
    assert _ingerir_con_dpi(ruta, 72) == (3, 0)


def test_conteo_fuera_de_pdfium_abre_el_archivo_una_vez_por_ventana(tmp_path, monkeypatch):
    import pikepdf

    from legereocr.ingesta import pdf as ingesta_pdf

    ruta = _pdf_imagenes_ocultas(tmp_path / "ventana.pdf", "compartido", paginas=3)
    aperturas = []
    abrir = pikepdf.open
    monkeypatch.setattr(pikepdf, "open", lambda *a, **k: aperturas.append(1) or abrir(*a, **k))
    medidas = [ingesta_pdf._pixeles_fuera_de_pdfium(str(ruta), i) for i in range(3)]
    assert medidas == [_LADO_OCULTA ** 2] * 3 and len(aperturas) == 1
    ruta.write_bytes(ruta.read_bytes() + b"%%otra version")   # archivo cambiado: se remide
    ingesta_pdf._pixeles_fuera_de_pdfium(str(ruta), 0)
    assert len(aperturas) == 2


def test_grafo_de_recursos_desmesurado_se_rechaza(tmp_path, monkeypatch, renders_pedidos):
    from legereocr.ingesta import pdf as ingesta_pdf

    monkeypatch.setattr(ingesta_pdf, "_MAX_OBJETOS_RECURSOS", 5)
    exc = _renderiza_error(_pdf_imagenes_ocultas(tmp_path / "grafo.pdf", "smask"))
    assert isinstance(exc, SeguridadError) and "objetos de recursos" in str(exc)
    assert renders_pedidos == []


def test_pdf_formulario_que_se_contiene_a_si_mismo_no_cuelga(tmp_path, monkeypatch):
    ruta = _pdf_imagenes_ocultas(tmp_path / "ciclo.pdf", "ciclo")
    monkeypatch.setenv(limites.VAR_MAX_PIXELES_PAGINA, "500000")
    exc = _renderiza_error(ruta)      # la SMask de 1 Mpx del formulario se cuenta una vez
    assert isinstance(exc, SeguridadError), exc


# ====================== 3. PDF MALFORMADO / CORRUPTO / CÍCLICO / CIFRADO ======================

@pytest.mark.parametrize("clave", ["pdf_cero", "pdf_truncado", "pdf_no_es_pdf",
                                   "pdf_xref_roto"])
def test_pdf_malformado_degrada_a_ingesta_error(torturas, clave):
    """Cada PDF roto degrada a IngestaError tipado al abrir, sin crash ni cuelgue."""
    ruta = torturas[clave]
    t0 = time.perf_counter()
    with pytest.raises(IngestaError):
        list(ingesta.iterar_paginas(ruta))
    assert time.perf_counter() - t0 < TOPE_SEGUNDOS
    # un malformado NO es un cifrado: la subclase dedicada no debe saltar aquí
    with pytest.raises(IngestaError) as info:
        list(ingesta.iterar_paginas(ruta))
    assert not isinstance(info.value, PdfCifradoError)


@pytest.mark.parametrize("clave", ["pdf_recursivo", "pdf_anidado"])
def test_pdf_ciclico_o_anidado_no_cuelga(torturas, clave):
    """Referencias cíclicas / arrays profundamente anidados: terminan, no cuelgan.

    pdfium puede abrir el documento y diferir el fallo por página (.imagen) o
    devolver una página sin geometría — lo crítico es que NO entra en bucle
    infinito ni desborda la pila: la ingesta termina dentro del tope de tiempo
    sin tumbar el proceso (si abriera y fallara al iterar, IngestaError).
    """
    ruta = torturas[clave]
    t0 = time.perf_counter()
    try:
        n_pag, n_err = _ingerir(ruta)
        assert n_pag >= 0                      # terminó sin colgar
    except IngestaError:
        pass                                   # degradación tipada también es válida
    assert time.perf_counter() - t0 < TOPE_SEGUNDOS


def test_pdf_cifrado_sin_password_lanza_subclase_dedicada(torturas):
    """Cifrado ≠ corrupto: PdfCifradoError distinguible (sin parsear inglés)."""
    with pytest.raises(PdfCifradoError, match="cifrado"):
        list(ingesta.iterar_paginas(torturas["pdf_cifrado"]))


# ============================ TOPE DE BYTES ============================

def test_tope_de_bytes_rechaza_archivo_grande(tmp_path, monkeypatch):
    """LEGERE_MAX_BYTES rechaza un archivo grande antes de tocar ningún parser."""
    ruta = tmp_path / "gordo.pdf"
    ruta.write_bytes(b"%PDF-1.7\n" + b"\x00" * 4096)
    monkeypatch.setenv(limites.VAR_MAX_BYTES, "1024")          # 1 KiB
    with pytest.raises(SeguridadError, match="supera el tope"):
        list(ingesta.iterar_paginas(ruta))
    monkeypatch.setenv(limites.VAR_MAX_BYTES, "0")             # 0 = sin tope
    with pytest.raises(IngestaError):          # vuelve a fluir: corrupto, no por tamaño
        list(ingesta.iterar_paginas(ruta))


# ============================ USO LEGÍTIMO (no regresión) ============================

def test_imagen_legitima_sigue_funcionando(torturas):
    n_pag, n_err = _ingerir(torturas["imagen_legitima"])
    assert (n_pag, n_err) == (1, 0)


def test_pdf_legitimo_sigue_funcionando(torturas):
    paginas = list(ingesta.iterar_paginas(torturas["pdf_legitimo"]))
    assert len(paginas) == 1
    assert paginas[0].texto_nativo is not None
    assert "legitimo" in paginas[0].texto_nativo


def test_defensas_no_se_activan_con_defaults_sobre_legitimo(torturas, monkeypatch):
    """Con TODOS los topes en default, ningún archivo legítimo se rechaza."""
    for var in (limites.VAR_MAX_PIXELES, limites.VAR_MAX_PAGINAS,
                limites.VAR_MAX_BYTES, imagenes.VAR_MAX_LADO):
        monkeypatch.delenv(var, raising=False)
    assert _ingerir(torturas["imagen_legitima"]) == (1, 0)
    assert len(list(ingesta.iterar_paginas(torturas["pdf_legitimo"]))) == 1


# ============================ limites.py: helpers y env ============================

def test_lectura_de_env_default_cero_y_errata(monkeypatch, caplog):
    """Ausente → default; 0 → sin tope; errata/negativo → default con warning."""
    import logging

    monkeypatch.delenv(limites.VAR_MAX_PIXELES, raising=False)
    assert limites.max_pixeles() == limites.MAX_PIXELES_DEFECTO
    monkeypatch.setenv(limites.VAR_MAX_PIXELES, "0")
    assert limites.max_pixeles() == 0
    monkeypatch.setenv(limites.VAR_MAX_PIXELES, "1234567")
    assert limites.max_pixeles() == 1234567
    with caplog.at_level(logging.WARNING, logger="legereocr.limites"):
        monkeypatch.setenv(limites.VAR_MAX_PIXELES, "muchos")
        assert limites.max_pixeles() == limites.MAX_PIXELES_DEFECTO
        monkeypatch.setenv(limites.VAR_MAX_PIXELES, "-5")
        assert limites.max_pixeles() == limites.MAX_PIXELES_DEFECTO
    assert sum("ignorada" in r.message for r in caplog.records) == 2


def test_verificadores_topes_explicitos_y_cero():
    """Los helpers aceptan tope explícito y un tope 0 nunca rechaza."""
    with pytest.raises(SeguridadError):
        limites.verificar_pixeles(10000, 10000, tope=1_000_000)
    limites.verificar_pixeles(10000, 10000, tope=0)            # 0 = sin tope
    limites.verificar_pixeles(0, 0, tope=1_000_000)            # dimensiones nulas: no-op
    with pytest.raises(SeguridadError):
        limites.verificar_paginas(10, tope=5)
    limites.verificar_paginas(10, tope=0)
    with pytest.raises(SeguridadError):
        limites.verificar_bytes(2048, tope=1024)
    limites.verificar_bytes(2048, tope=0)


def test_max_lado_y_max_pixeles_son_topes_independientes(tmp_path, monkeypatch):
    """El tope de LADO (rendimiento) y el de PÍXELES (seguridad) no se confunden.

    Una imagen bajo el tope de píxeles pero sobre el de lado se REDUCE (no se
    rechaza); el de píxeles solo entra cuando se supera. Mapa de topes coherente.
    """
    monkeypatch.delenv(limites.VAR_MAX_PIXELES, raising=False)   # default 150 Mpx
    monkeypatch.setenv(imagenes.VAR_MAX_LADO, "1000")            # lado pequeño
    ruta = tmp_path / "mediana.png"
    Image.fromarray(np.zeros((1500, 2000), dtype=np.uint8), "L").save(ruta)  # 3 Mpx
    pagina = next(ingesta.iterar_paginas(ruta))
    assert pagina.escala_carga < 1.0           # reducida por el tope de LADO
    assert pagina.imagen is not None           # NO rechazada (bajo el de píxeles)


def test_dimensiones_cabecera_no_inventa_rechazos(tmp_path):
    """Una cabecera ilegible NO rechaza: devuelve (0,0) y el decode da el error real."""
    datos = np.frombuffer(b"no soy una imagen", dtype=np.uint8)
    assert imagenes._dimensiones_cabecera(datos) == (0, 0)
    # y una imagen real reporta sus dimensiones de cabecera (sin decodificar)
    buf = io.BytesIO()
    Image.new("RGB", (321, 123), "white").save(buf, format="PNG")
    arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    assert imagenes._dimensiones_cabecera(arr) == (321, 123)

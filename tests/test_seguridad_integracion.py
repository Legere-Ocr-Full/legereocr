"""Auditoría defensiva — Vector 1, CABLEADO en la fachada pública ``Legere``.

``tests/test_seguridad_entrada.py`` prueba las defensas en la capa de ingesta
(``ingesta.iterar_paginas`` / ``ingesta.imagenes``). Este módulo cierra el
lazo en el INTEGRADOR: que los mismos límites apliquen a través de
``Legere.analizar``/``iterar``/``texto``/``pdf_buscable`` (el camino que usa de
verdad un servicio) con dos propiedades exigidas:

  (a) **rechazo de documento entero** (tamaño de archivo, nº de páginas/frames
      declaradas): la fachada propaga ``SeguridadError`` tipado y limpio, ANTES
      de pagar ningún OCR — no degrada a N páginas vacías "exitosas".
  (b) **aislamiento de página podrida** aplicado a un límite de seguridad: una
      bomba de píxeles en UN frame de un documento multipágina se contiene en
      el diagnóstico de SU página (``diagnostico["error"]`` con
      ``SeguridadError``); las demás páginas se procesan y el documento vuelve
      completo. La instancia sigue usable. Es la MISMA política de contención
      que una página de render roto (no tumbar el lote por una página hostil).

Y la jerarquía de excepciones pública: ``SeguridadError`` es importable desde
``legereocr`` (nivel superior, junto a ``IngestaError``/``PdfCifradoError``) y
es subclase de ``IngestaError`` (quien captura el genérico sigue cubierto).

Fixtures SINTÉTICOS (numpy/PIL/struct), reutilizando el mismo generador de la
batería de tortura — ningún documento real. Los casos de rechazo de documento
entero NO cargan modelos ONNX (el rechazo ocurre al crear el iterador, antes
del OCR); el de aislamiento por página sí ejerce el pipeline (marca ``slow``).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from benchmark.seguridad import generar_entrada as gen
from legereocr import IngestaError as IngestaErrorTop
from legereocr import Legere
from legereocr import PdfCifradoError as PdfCifradoErrorTop
from legereocr import SeguridadError as SeguridadErrorTop
from legereocr import ingesta, limites
from legereocr.ingesta import PaginaCruda

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
_ARCHIVOS_MODELOS = (
    "ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx",
    "rec_latin_charset.txt", "PP-LCNet_x1_0_doc_ori.onnx",
    "ch_PP-LCNet_x0_25_textline_ori.onnx",
)
_HAY_MODELOS = all((MODELOS / nombre).exists() for nombre in _ARCHIVOS_MODELOS)
requiere_modelos = pytest.mark.skipif(not _HAY_MODELOS,
                                      reason="modelos/ no descargados")

# Cota dura: ninguna ruta sobre entrada hostil debe colgar (los rechazos son
# de milisegundos). Más holgado en el camino con modelos.
TOPE_RECHAZO_S = 2.0


@pytest.fixture
def ocr_sin_modelos(tmp_path):
    """Instancia mínima apuntando a una carpeta de modelos inexistente.

    Sirve para los casos de RECHAZO DE DOCUMENTO ENTERO: el límite salta al
    crear el iterador de ingesta, antes de que la fachada toque ningún ONNX —
    así el test corre sin descargar modelos (no es ``slow``). Si un límite se
    "colara" hasta el OCR, fallaría con ``ModelosFaltantesError`` en vez de
    ``SeguridadError`` y este test lo delataría.
    """
    return Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=1)


# ===================== Jerarquía de excepciones pública =====================

def test_seguridad_error_exportada_en_nivel_superior():
    """``SeguridadError`` se importa de ``legereocr`` y es subclase de ``IngestaError``.

    La misma identidad de clase venga del nivel superior o del submódulo
    (``ingesta``/``limites``): no hay dos clases homónimas que romperían un
    ``except``.
    """
    import legereocr

    assert "SeguridadError" in legereocr.__all__
    assert SeguridadErrorTop is ingesta.SeguridadError is limites.SeguridadError
    assert issubclass(SeguridadErrorTop, IngestaErrorTop)
    # Sibling de PdfCifradoError bajo el mismo genérico (no una de la otra).
    assert issubclass(PdfCifradoErrorTop, IngestaErrorTop)
    assert not issubclass(SeguridadErrorTop, PdfCifradoErrorTop)
    assert not issubclass(PdfCifradoErrorTop, SeguridadErrorTop)


# ============== (a) Rechazo de DOCUMENTO ENTERO por la fachada ==============

def test_analizar_rechaza_pdf_con_demasiadas_paginas(tmp_path, ocr_sin_modelos,
                                                     monkeypatch):
    """``Legere.analizar`` propaga ``SeguridadError`` por nº de páginas declarado.

    El rechazo ocurre al abrir el PDF (conteo de cabecera), ANTES del OCR: por
    eso no se necesita ningún modelo. Con el tope por encima, el mismo PDF se
    analiza (controlado en el test de no-regresión).
    """
    import pikepdf

    ruta = tmp_path / "muchas.pdf"
    with pikepdf.new() as doc:
        for _ in range(8):
            doc.add_blank_page(page_size=(200, 200))
        doc.save(ruta)
    monkeypatch.setenv(limites.VAR_MAX_PAGINAS, "5")
    t0 = time.perf_counter()
    with pytest.raises(SeguridadErrorTop, match="páginas/frames"):
        ocr_sin_modelos.analizar(ruta)
    assert time.perf_counter() - t0 < TOPE_RECHAZO_S


def test_iterar_rechaza_tiff_multiframe_abusivo(tmp_path, ocr_sin_modelos,
                                                monkeypatch):
    """``Legere.iterar`` (streaming) corta por el conteo de frames sin materializar.

    El iterador de la fachada es perezoso, pero el tope de páginas se evalúa al
    construirlo: ``list(ocr.iterar(...))`` lanza ``SeguridadError`` sin haber
    decodificado un solo frame. Se usa el TIFF forjado a mano (miles de IFDs).
    """
    ruta = gen.crear_tiff_muchos_frames(tmp_path, n_frames=6000)
    monkeypatch.delenv(limites.VAR_MAX_PAGINAS, raising=False)   # default 5000 < 6000
    t0 = time.perf_counter()
    with pytest.raises(SeguridadErrorTop, match="páginas/frames"):
        list(ocr_sin_modelos.iterar(ruta))
    assert time.perf_counter() - t0 < TOPE_RECHAZO_S


def test_texto_rechaza_archivo_demasiado_grande(tmp_path, ocr_sin_modelos,
                                                monkeypatch):
    """``Legere.texto`` propaga ``SeguridadError`` por tamaño de archivo (barrera 0)."""
    ruta = tmp_path / "gordo.pdf"
    ruta.write_bytes(b"%PDF-1.7\n" + b"\x00" * 8192)
    monkeypatch.setenv(limites.VAR_MAX_BYTES, "1024")           # 1 KiB < 8 KiB
    with pytest.raises(SeguridadErrorTop, match="supera el tope"):
        ocr_sin_modelos.texto(ruta)


def test_pdf_buscable_rechaza_documento_entero_antes_del_ocr(tmp_path,
                                                             ocr_sin_modelos,
                                                             monkeypatch):
    """``pdf_buscable`` (fiel) también rechaza el documento entero por tamaño.

    Cierra el camino de salida: la barrera de bytes está en ``iterar_paginas``,
    que el modo fiel también recorre (vía ``analizar``). El destino jamás se
    crea: el rechazo es anterior a cualquier escritura.
    """
    ruta = tmp_path / "grande.pdf"
    ruta.write_bytes(b"%PDF-1.7\n" + b"\x00" * 8192)
    destino = tmp_path / "salida.pdf"
    monkeypatch.setenv(limites.VAR_MAX_BYTES, "1024")
    with pytest.raises(SeguridadErrorTop):
        ocr_sin_modelos.pdf_buscable(str(ruta), str(destino))
    assert not destino.exists()


def test_rechazo_de_documento_entero_es_capturable_como_ingesta_error(
        tmp_path, ocr_sin_modelos, monkeypatch):
    """Quien captura el genérico ``IngestaError`` sigue cubierto ante el límite."""
    ruta = tmp_path / "gordo2.pdf"
    ruta.write_bytes(b"%PDF-1.7\n" + b"\x00" * 8192)
    monkeypatch.setenv(limites.VAR_MAX_BYTES, "1024")
    with pytest.raises(IngestaErrorTop):
        list(ocr_sin_modelos.iterar(ruta))


# ============== (b) Aislamiento de PÁGINA podrida (límite de píxeles) ==========

def test_seguridad_error_de_pagina_se_clasifica_como_error_de_pagina(tmp_path,
                                                                     monkeypatch):
    """Contrato de clasificación en ``_procesar_pagina`` (sin modelos).

    Un ``SeguridadError`` surgido al procesar UNA página imagen (en el flujo
    real lo lanza el guardia de píxeles al decodificar el frame) cae en la rama
    de error-de-página: la página sale vacía con el tipo en
    ``diagnostico["error"]`` — NO se re-lanza. En contraste, un
    ``ModelosFaltantesError`` (entorno, determinista para todo el documento) SÍ
    se propaga. Aquí se fuerza cada error en la carga de motores (lo primero que
    hace ``_pagina_ocr`` sobre una página imagen) para aislar la clasificación
    sin necesitar ONNX. Una página nativa posterior se procesa normal
    (instancia usable, contención del daño).
    """
    from legereocr.api import ModelosFaltantesError

    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=1)
    imagen = PaginaCruda(indice=1, texto_nativo=None, ancho_pt=612.0,
                         alto_pt=792.0, dpi_efectivo=200,
                         _imagen=np.zeros((40, 120, 3), dtype=np.uint8))

    def lanza_seguridad():
        raise SeguridadErrorTop(
            "frame 1 de 'doc.tiff': 16000x16000 = 256000000 px supera el tope")

    monkeypatch.setattr(ocr, "_asegurar_motores", lanza_seguridad)
    pagina = ocr._procesar_pagina(imagen)
    assert pagina.lineas == []
    assert "SeguridadError" in pagina.diagnostico.get("error", "")

    # un error de ENTORNO sí se propaga (no degrada a página vacía "exitosa")
    def lanza_entorno():
        raise ModelosFaltantesError("faltan modelos ONNX (sintético)")

    monkeypatch.setattr(ocr, "_asegurar_motores", lanza_entorno)
    with pytest.raises(ModelosFaltantesError):
        ocr._procesar_pagina(PaginaCruda(
            indice=2, texto_nativo=None, ancho_pt=10.0, alto_pt=10.0,
            dpi_efectivo=72, _imagen=np.zeros((40, 120, 3), dtype=np.uint8)))

    # contención: con los motores reales restaurados (monkeypatch deshecho al
    # salir), una página nativa no toca motores y se procesa sin rastro de error
    monkeypatch.undo()
    sana = PaginaCruda(indice=3, texto_nativo="Linea de texto nativa de prueba.",
                       ancho_pt=612.0, alto_pt=792.0, dpi_efectivo=72)
    pagina3 = ocr._procesar_pagina(sana)
    assert any("nativa" in l.texto for l in pagina3.lineas)
    assert "error" not in pagina3.diagnostico
    ocr.cerrar()


def _tiff_dos_frames_uno_bomba(ruta: Path, lado_bomba: int = 16000) -> Path:
    """TIFF de 2 frames: frame 0 legítimo y pequeño, frame 1 bomba (lado enorme).

    El frame 0 es un escaneo sintético decodificable; el frame 1 declara un lado
    gigante (su cabecera basta para que el guardia de píxeles lo rechace al
    intentar materializarlo). Sirve para verificar la CONTENCIÓN del frame-bomba
    a través de ``Legere.analizar``.
    """
    legit = Image.fromarray(
        np.full((600, 800), 245, dtype=np.uint8), "L")
    bomba = Image.fromarray(
        np.zeros((lado_bomba, lado_bomba), dtype=np.uint8), "L")
    legit.save(ruta, format="TIFF", save_all=True, append_images=[bomba],
               compression="tiff_lzw")
    return ruta


@pytest.mark.slow
@requiere_modelos
def test_analizar_frame_bomba_se_contiene_tipado_sin_oom(tmp_path, monkeypatch):
    """e2e por la fachada: un frame-bomba se rechaza tipado, rápido y sin OOM.

    Un frame ilegible de un TIFF multipágina es un
    error DE ESA PÁGINA, como un render fallido de PDF: el frame-bomba sale como
    página degradada con el ``SeguridadError`` en su diagnóstico y el frame
    legítimo se conserva (antes el documento entero se rechazaba). Lo que la
    defensa garantiza sigue igual: CONTENCIÓN, la matriz de 256 Mpx jamás se
    asigna (rechazo por cabecera) y no hay OOM ni cuelgue. Un TIFF de un solo
    frame sigue lanzando ``SeguridadError`` para el documento.
    """
    ruta = _tiff_dos_frames_uno_bomba(tmp_path / "mixto.tiff")
    # 5 Mpx: el frame legítimo (0.48 Mpx) pasa; la bomba (256 Mpx) se rechaza.
    monkeypatch.setenv(limites.VAR_MAX_PIXELES, "5000000")
    monkeypatch.delenv("LEGERE_MAX_LADO_IMG", raising=False)

    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1)
    try:
        # Contención: rechazo TIPADO (la matriz de 256 Mpx nunca se asigna —
        # rechazo por cabecera; sin OOM). El tiempo no se asevera aquí porque el
        # backpressure por RAM del pool puede añadir una espera legítima en una
        # máquina con poca RAM libre; el "no cuelga" lo cubren los casos rápidos
        # de rechazo de documento entero (sin pool).
        doc = ocr.analizar(ruta)
        assert len(doc.paginas) == 2
        assert "error" not in doc.paginas[0].diagnostico
        error = doc.paginas[1].diagnostico["error"]
        assert error.startswith(SeguridadErrorTop.__name__ + ":") and "supera el tope" in error
        # la instancia sigue usable tras el rechazo (no quedó en mal estado)
        doc = ocr.analizar(gen.crear_imagen_legitima(tmp_path))
        assert "error" not in doc.paginas[0].diagnostico
    finally:
        ocr.cerrar()


# ============== Uso legítimo a través de la fachada (no regresión) ==============

@pytest.mark.slow
@requiere_modelos
def test_imagen_legitima_se_analiza_con_los_topes_por_defecto(tmp_path,
                                                              monkeypatch):
    """Con TODOS los topes en default, una imagen legítima se OCRea por la fachada.

    El cableado de los límites no debe degradar el uso normal: una página
    escaneada sintética produce texto y NO marca error de seguridad.
    """
    for var in (limites.VAR_MAX_PIXELES, limites.VAR_MAX_PAGINAS,
                limites.VAR_MAX_BYTES, "LEGERE_MAX_LADO_IMG"):
        monkeypatch.delenv(var, raising=False)
    ruta = gen.crear_imagen_legitima(tmp_path)
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1)
    try:
        doc = ocr.analizar(ruta)
        assert len(doc.paginas) == 1
        assert "error" not in doc.paginas[0].diagnostico
    finally:
        ocr.cerrar()


def test_pdf_pequeno_pasa_los_topes_por_defecto_en_la_fachada(tmp_path):
    """Un PDF nativo legítimo NO lo rechaza ningún tope por defecto (vía iterar).

    Sin modelos: el PDF es nativo (capa de texto), así que ``iterar`` lo
    resuelve sin OCR — el punto es que los límites por defecto lo dejan pasar.
    """
    ruta = gen.crear_pdf_legitimo(tmp_path)
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=1)
    try:
        paginas = list(ocr.iterar(ruta))
        assert len(paginas) == 1
        assert any("legitimo" in l.texto for l in paginas[0].lineas)
    finally:
        ocr.cerrar()


def test_seleccion_de_paginas_no_dispara_el_tope_global(tmp_path,
                                                        ocr_sin_modelos,
                                                        monkeypatch):
    """``analizar(paginas=...)`` evalúa el tope contra el TOTAL declarado, no la selección.

    Un PDF de 8 páginas con tope 5 se rechaza aunque se pida ``paginas=slice(0,2)``:
    el conteo de seguridad mira el documento entero (cabecera), no la ventana —
    pedir pocas páginas de un documento abusivo no debe esquivar la defensa.
    """
    import pikepdf

    ruta = tmp_path / "ocho.pdf"
    with pikepdf.new() as doc:
        for _ in range(8):
            doc.add_blank_page(page_size=(200, 200))
        doc.save(ruta)
    monkeypatch.setenv(limites.VAR_MAX_PAGINAS, "5")
    with pytest.raises(SeguridadErrorTop, match="páginas/frames"):
        ocr_sin_modelos.analizar(ruta, paginas=slice(0, 2))

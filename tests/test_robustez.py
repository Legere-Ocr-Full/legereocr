"""Robustez de producción: aislamiento entre documentos, cierre y longevidad.

El OCR es un servicio EXPUESTO: en producción una misma instancia ``Legere``
procesa miles de documentos de TERCEROS por proceso. Estos tests fijan tres
garantías de robustez (cada una con su ataque-bloqueado Y su uso-legítimo):

1. **Aislamiento entre documentos (anti-sesgo)**: procesar ``[A, B, C]`` da un
   resultado BYTE-IDÉNTICO a ``[C, B, A]`` y a procesar cada uno en una
   instancia fresca — texto y confianzas. Cualquier diferencia por orden sería
   estado compartido que sesga documentos posteriores. Se cubre el caso con
   beam + hotwords por llamada (las hotwords de un documento NO deben filtrarse
   al siguiente en la misma instancia).
2. **Cierre / context manager**: ``cerrar()`` (y ``with``) libera las sesiones
   ONNX (referencias a ``None`` para que corra el finalizador nativo) y deja la
   instancia inutilizable con un ``RuntimeError`` claro — nunca un crash nativo.
3. **No-fuga de hotwords**: la combinación de hotwords de instancia + de llamada
   es sin estado (no se acumula entre llamadas).

Los tests de orden e2e cargan modelos (marca ``slow`` + skip si falta
``modelos/``); los de cierre/guardas y los de hotwords puros corren sin modelos.
Fixtures SINTÉTICOS (PIL): número de contrato siempre ``202600000926``, jamás
datos reales.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr import Documento, Legere
from legereocr.ingesta.pdf import IngestaError, PaginaCruda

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

# Tres documentos sintéticos DISTINTOS (contenido y nº de líneas diferentes):
# si hubiera caché de estado entre documentos, el orden los delataría.
DOC_A = [
    "ACTA DE INICIO DEL CONTRATO",
    "Contrato No. 202600000926 de 2020",
    "Valor del contrato: $25.000.000 de pesos",
]
DOC_B = [
    "RESOLUCION NUMERO 1234 DE 2021",
    "Por la cual se adjudica el proceso de seleccion",
    "Plazo de ejecucion: noventa dias calendario",
    "Supervision a cargo de la dependencia competente",
]
DOC_C = [
    "CERTIFICADO DE DISPONIBILIDAD PRESUPUESTAL",
    "Rubro 2-0-4-1-5 vigencia fiscal actual",
]


def _render(lineas: list[str], ruta: Path, ancho: int = 1400,
            alto_por_linea: int = 110, tamano: int = 40, margen: int = 70) -> Path:
    """Página sintética PIL: una línea de texto negro sobre blanco por fila."""
    alto = margen * 2 + alto_por_linea * len(lineas)
    img = Image.new("RGB", (ancho, alto), "white")
    dibujo = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", tamano)
    except OSError:
        fuente = ImageFont.load_default(size=tamano)
    for i, texto in enumerate(lineas):
        dibujo.text((margen, margen + i * alto_por_linea), texto,
                    fill="black", font=fuente)
    img.save(ruta)
    return ruta


def _firma(doc: Documento) -> list:
    """Firma comparable byte a byte de un Documento: por página y línea.

    Por línea: ``(orden, texto, conf, caja)`` — texto, confianza CTC
    (redondeada a 9 decimales: la única fuente de ruido sería el float, el
    pipeline es determinista) y la caja (geometría: delata cualquier
    acoplamiento de orden/posición). Por página, además, la confianza
    calibrada media del diagnóstico (la calibración es por página, no por
    línea) por si guardara estado entre documentos.
    """
    filas: list = []
    for pagina in doc.paginas:
        filas.append(("__pagina__", pagina.indice,
                      round(float(pagina.diagnostico.get(
                          "confianza_calibrada_media") or 0.0), 9)))
        for linea in pagina.lineas:
            filas.append((linea.orden, linea.texto,
                          round(float(linea.confianza), 9),
                          tuple(round(float(v), 6) for v in linea.caja)))
    return filas


# =========================================================================
#  1. Aislamiento entre documentos (anti-sesgo) — el test duro
# =========================================================================

@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> dict[str, Path]:
    carpeta = tmp_path_factory.mktemp("corpus_robustez")
    return {
        "A": _render(DOC_A, carpeta / "A.png"),
        "B": _render(DOC_B, carpeta / "B.png"),
        "C": _render(DOC_C, carpeta / "C.png"),
    }


@pytest.mark.slow
@requiere_modelos
def test_orden_de_documentos_no_cambia_el_resultado(corpus):
    """[A,B,C] == [C,B,A] == instancia fresca por doc, BYTE A BYTE (texto+confianza).

    Es la prueba dura de aislamiento: si procesar el doc B después de A diera un
    resultado distinto que después de C (o que en una instancia virgen), habría
    estado compartido sesgando documentos posteriores — un bug, no una
    optimización. El motor por defecto (greedy, sin LM) debe ser una función
    PURA del documento.
    """
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS)

    # mismo motor, orden A,B,C y luego C,B,A
    abc = {k: _firma(ocr.analizar(corpus[k])) for k in ("A", "B", "C")}
    cba = {k: _firma(ocr.analizar(corpus[k])) for k in ("C", "B", "A")}

    # una instancia fresca por documento (la referencia "sin historia")
    frescas = {}
    for k in ("A", "B", "C"):
        otra = Legere(perfil="minimo", modelos_dir=MODELOS)
        frescas[k] = _firma(otra.analizar(corpus[k]))
        otra.cerrar()

    for k in ("A", "B", "C"):
        assert abc[k] == cba[k], f"doc {k}: el ORDEN cambió el resultado"
        assert abc[k] == frescas[k], f"doc {k}: difiere de la instancia fresca"

    # sanidad: los tres documentos son realmente distintos (la prueba no es vacua)
    assert abc["A"] != abc["B"] != abc["C"]
    ocr.cerrar()


@pytest.mark.slow
@requiere_modelos
def test_orden_independiente_con_beam_y_hotwords(corpus):
    """Aislamiento con beam activo y hotwords POR LLAMADA distintas por documento.

    El riesgo real de sesgo con beam: que las hotwords agresivas de un documento
    queden pegadas a la instancia y reescriban el siguiente. Aquí cada documento
    se procesa con sus propias hotwords; el resultado de cada uno debe ser el
    mismo venga en el orden que venga y coincidir con una instancia fresca que
    procese ESE documento con ESAS hotwords.
    """
    hw = {"A": ["202600000926", "ACTA"], "B": ["RESOLUCION", "1234"],
          "C": ["PRESUPUESTAL", "2-0-4-1-5"]}

    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, beam="dudosas")
    assert ocr.perfil.beam == "dudosas"

    abc = {k: _firma(ocr.analizar(corpus[k], hotwords=hw[k]))
           for k in ("A", "B", "C")}
    cba = {k: _firma(ocr.analizar(corpus[k], hotwords=hw[k]))
           for k in ("C", "B", "A")}

    frescas = {}
    for k in ("A", "B", "C"):
        otra = Legere(perfil="minimo", modelos_dir=MODELOS, beam="dudosas")
        frescas[k] = _firma(otra.analizar(corpus[k], hotwords=hw[k]))
        otra.cerrar()

    for k in ("A", "B", "C"):
        assert abc[k] == cba[k], f"doc {k}: el ORDEN cambió el resultado (beam)"
        assert abc[k] == frescas[k], (
            f"doc {k}: difiere de la instancia fresca (beam/hotwords)")
    ocr.cerrar()


@pytest.mark.slow
@requiere_modelos
def test_hotwords_de_un_documento_no_se_filtran_al_siguiente(corpus):
    """Las hotwords POR LLAMADA de A no contaminan a B en la MISMA instancia.

    Ataque: procesar A con hotwords muy agresivas (tokens que podrían reescribir
    texto) y luego B SIN hotwords; B debe salir idéntico a procesarlo en una
    instancia que nunca vio esas hotwords. Defiende contra una fuga de estado de
    hotwords entre documentos.
    """
    agresivas = ["ZZZZZ", "QQQQ", "202600000926", "XXXXX"]

    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, beam="dudosas")
    _firma(ocr.analizar(corpus["A"], hotwords=agresivas))   # A con hotwords
    b_tras_a = _firma(ocr.analizar(corpus["B"]))            # B SIN hotwords

    fresca = Legere(perfil="minimo", modelos_dir=MODELOS, beam="dudosas")
    b_fresca = _firma(fresca.analizar(corpus["B"]))
    fresca.cerrar()

    assert b_tras_a == b_fresca, "las hotwords de A se filtraron al documento B"
    ocr.cerrar()


# =========================================================================
#  2. Cierre / context manager
# =========================================================================

def _ocr_min(tmp_path) -> Legere:
    """Instancia mínima sin tocar modelos (modelos_dir falso)."""
    return Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=1)


def test_context_manager_devuelve_la_instancia_y_cierra(tmp_path):
    """``with Legere() as ocr`` entrega la instancia y la cierra al salir."""
    with _ocr_min(tmp_path) as ocr:
        assert isinstance(ocr, Legere)
        assert ocr._cerrado is False
    assert ocr._cerrado is True


def test_cerrar_es_idempotente(tmp_path):
    ocr = _ocr_min(tmp_path)
    ocr.cerrar()
    ocr.cerrar()                # segunda vez: no revienta
    assert ocr._cerrado is True


def test_uso_tras_cerrar_da_error_claro_no_crash(tmp_path):
    """Tras cerrar(), analizar/iterar/texto/pdf_buscable levantan RuntimeError claro."""
    ruta_falsa = tmp_path / "x.pdf"
    ocr = _ocr_min(tmp_path)
    ocr.cerrar()
    for accion in (
        lambda: ocr.analizar(ruta_falsa),
        lambda: list(ocr.iterar(ruta_falsa)),
        lambda: ocr.texto(ruta_falsa),
        lambda: ocr.pdf_buscable(ruta_falsa, tmp_path / "o.pdf"),
    ):
        with pytest.raises(RuntimeError, match="cerrar"):
            accion()


def test_perfil_y_dominio_siguen_legibles_tras_cerrar(tmp_path):
    """La config (datos inmutables) sobrevive al cierre; los recursos no."""
    ocr = _ocr_min(tmp_path)
    nombre = ocr.perfil.nombre
    ocr.cerrar()
    assert ocr.perfil.nombre == nombre      # el Perfil no es un recurso
    assert ocr.dominio is None


def test_cerrar_suelta_referencias_de_motores_sin_haberlos_cargado(tmp_path):
    """Cerrar antes de cualquier OCR no falla y deja la instancia inutilizable."""
    ocr = _ocr_min(tmp_path)
    assert ocr._motores is None             # nunca se cargaron (sin OCR)
    ocr.cerrar()
    assert ocr._motores is None and ocr._beam_dec is None


@pytest.mark.slow
@requiere_modelos
def test_cerrar_libera_las_sesiones_onnx_reales(tmp_path):
    """Con modelos: tras OCR, cerrar() suelta TODAS las sesiones y marca los motores.

    Verifica la liberación real (las referencias a ``InferenceSession`` quedan
    en ``None`` → corre el finalizador nativo de ORT) y que un motor cerrado,
    usado por una referencia colgante, levanta ``RuntimeError`` claro en vez de
    un crash nativo por usar una sesión liberada.
    """
    ruta = _render(DOC_A, tmp_path / "a.png")
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1)
    ocr.analizar(ruta)                      # fuerza la carga perezosa de motores
    assert ocr._motores is not None
    detector, reconocedor, orientacion = ocr._motores
    assert detector._sesion is not None     # sesiones realmente cargadas

    ocr.cerrar()

    # referencias soltadas en la fachada y en cada motor
    assert ocr._motores is None
    assert detector._sesion is None and detector._cerrado is True
    assert reconocedor._sesion is None and reconocedor._cerrado is True
    assert orientacion._sesion_pagina is None
    assert orientacion._sesion_linea is None and orientacion._cerrado is True

    # una inferencia directa por la referencia colgante NO crashea: RuntimeError
    with pytest.raises(RuntimeError, match="cerrad"):
        detector.detectar(np.zeros((50, 200, 3), dtype=np.uint8))


@pytest.mark.slow
@requiere_modelos
def test_instancia_fresca_tras_cerrar_otra_funciona(tmp_path):
    """Cerrar una instancia no rompe a otra: cada una posee sus propias sesiones."""
    ruta = _render(DOC_A, tmp_path / "a.png")
    primera = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1)
    primera.analizar(ruta)
    primera.cerrar()

    segunda = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1)
    doc = segunda.analizar(ruta)
    assert any(linea.texto for pagina in doc.paginas for linea in pagina.lineas)
    segunda.cerrar()


# =========================================================================
#  3. No-fuga de hotwords (estado de combinación sin acumulación)
# =========================================================================

def test_combinar_hotwords_no_acumula_entre_llamadas(tmp_path):
    """``_combinar_hotwords`` es sin estado: una llamada no contamina la siguiente.

    Si las hotwords por llamada se guardaran en la instancia, la segunda
    combinación traería las de la primera — el origen de un sesgo entre
    documentos. Aquí la instancia no tiene hotwords base, así que cada
    combinación debe reflejar SOLO las de su propia llamada.
    """
    ocr = _ocr_min(tmp_path)
    assert ocr._combinar_hotwords(None) == []
    assert ocr._combinar_hotwords(["ABC"]) == ["ABC"]
    assert ocr._combinar_hotwords(None) == []          # no se quedó "ABC"
    assert ocr._combinar_hotwords(["X", "Y"]) == ["X", "Y"]
    assert ocr._combinar_hotwords(None) == []


def test_combinar_hotwords_funde_instancia_y_llamada_sin_duplicar(tmp_path):
    """Uso legítimo: hotwords de instancia + de llamada, en orden y sin duplicados."""
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe",
                 hotwords=["BASE1", "BASE2"], workers=1)
    # instancia primero, llamada después; "BASE1" repetida no se duplica
    assert ocr._combinar_hotwords(["EXTRA", "BASE1"]) == [
        "BASE1", "BASE2", "EXTRA"]
    # vacíos y espacios se filtran; la combinación de instancia sola es estable
    assert ocr._combinar_hotwords(["  ", ""]) == ["BASE1", "BASE2"]
    assert ocr._combinar_hotwords(None) == ["BASE1", "BASE2"]


def test_estado_de_instancia_es_solo_config(tmp_path):
    """El estado mutable de una instancia recién creada es config, no datos de doc.

    Garantía de pureza/aislamiento: una instancia virgen no guarda caché de
    resultados ni de hotwords por llamada. Comprobamos que los contenedores de
    estado son los esperados y vacíos de "historia".
    """
    ocr = _ocr_min(tmp_path)
    assert ocr._hotwords == []          # sin hotwords base
    assert ocr._motores is None         # sesiones perezosas, aún no cargadas
    assert ocr._beam_dec is None        # decodificador perezoso
    assert ocr._cerrado is False


@requiere_modelos
def test_pagina_rota_no_deja_estado_para_la_siguiente():
    """Una página que falla no contamina el procesamiento de las siguientes.

    Aislamiento de página podrida (contención del daño): el error de render
    vive en el diagnóstico de SU página; el resto del documento no se ve
    afectado y la instancia sigue usable. (Con modelos: la página imagen rota
    recorre el pipeline OCR antes de fallar el render, así que necesita los
    motores; la verificación de aislamiento es la misma.)
    """
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1)
    rota = PaginaCruda(indice=0, texto_nativo=None, ancho_pt=612.0, alto_pt=792.0,
                       dpi_efectivo=200,
                       _error_render=IngestaError("página corrupta sintética"))
    pagina = ocr._procesar_pagina(rota)
    assert pagina.lineas == [] and "error" in pagina.diagnostico

    # la instancia sigue viva: una página nativa posterior se procesa normal
    sana = PaginaCruda(indice=1, texto_nativo="Linea de texto nativa de prueba.",
                       ancho_pt=612.0, alto_pt=792.0, dpi_efectivo=72)
    pagina2 = ocr._procesar_pagina(sana)
    assert any("nativa" in l.texto for l in pagina2.lineas)
    assert "error" not in pagina2.diagnostico
    ocr.cerrar()

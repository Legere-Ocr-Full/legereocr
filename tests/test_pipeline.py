"""Tests de integración del pipeline completo vía la fachada ``Legere``.

Tres niveles:

* sin modelos: API pública, overrides, páginas nativas (no tocan ONNX) y
  páginas rotas (jamás tumban el documento);
* con modelos (``slow`` + skip si falta ``modelos/``): end-to-end sobre
  imágenes y PDFs sintéticos (PIL/pikepdf, texto contractual en español),
  incluida una página rotada 90/180 que valida la cadena de orientación;
* e2e real (``slow``): el mismo PDF escaneado del smoke test inicial, con
  umbrales de calidad iguales o mejores que los del humo.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pikepdf
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import legereocr
from legereocr import Documento, Legere, Linea, ModelosFaltantesError, Pagina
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

LINEAS_SINTETICAS = [
    "ACTA DE INICIO DEL CONTRATO",
    "Contrato No. 202600000926 de 2020",
    "El contratista entregará los informes mensuales",
    "Valor del contrato: $25.000.000 de pesos",
    "Bogotá, treinta de diciembre de dos mil veinte",
]

TEXTO_NATIVO = ("El contratista se obliga a cumplir el objeto contractual "
                "pactado en la clausula primera del presente contrato.")


def _pdf_real() -> Path | None:
    """Ruta del PDF escaneado del humo (scripts/humo.py), si hay evidencia."""
    evidencia = RAIZ / "benchmark" / "humo" / "resultado.json"
    if not evidencia.exists():
        return None
    ruta = Path(json.loads(evidencia.read_text(encoding="utf-8"))["pdf"])
    return ruta if ruta.is_file() else None


def _render_pagina(lineas: list[str], ancho: int = 1400,
                   alto_por_linea: int = 110, tamano: int = 40,
                   margen: int = 70) -> Image.Image:
    """Página sintética PIL con una línea de texto negro sobre blanco por fila."""
    alto = margen * 2 + alto_por_linea * len(lineas)
    img = Image.new("RGB", (ancho, alto), "white")
    dibujo = ImageDraw.Draw(img)
    fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", tamano)
    for i, texto in enumerate(lineas):
        dibujo.text((margen, margen + i * alto_por_linea), texto,
                    fill="black", font=fuente)
    return img


def _pdf_nativo(ruta: Path, textos_por_pagina: list[str]) -> Path:
    """PDF con capa de texto nativa (Helvetica WinAnsi), una página por texto."""
    with pikepdf.new() as doc:
        for texto in textos_por_pagina:
            doc.add_blank_page(page_size=(612, 792))
            pagina = doc.pages[-1]
            fuente = doc.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                BaseFont=pikepdf.Name.Helvetica,
                Encoding=pikepdf.Name.WinAnsiEncoding))
            pagina.Resources = pikepdf.Dictionary(
                Font=pikepdf.Dictionary(F1=fuente))
            escapado = (texto.replace("\\", r"\\")
                        .replace("(", r"\(").replace(")", r"\)"))
            pagina.Contents = doc.make_indirect(pikepdf.Stream(
                doc, ("BT /F1 11 Tf 72 700 Td (" + escapado + ") Tj ET")
                .encode("cp1252")))
        doc.save(ruta)
    return ruta


# ------------------------------- sin modelos -------------------------------

def test_paquete_exporta_api():
    assert legereocr.Legere is Legere
    assert legereocr.Documento is Documento
    assert legereocr.Pagina is Pagina
    assert legereocr.Linea is Linea
    assert isinstance(legereocr.__version__, str) and legereocr.__version__


def test_overrides_pisar_perfil():
    ocr = Legere(perfil="minimo", workers=1, umbral_confianza=0.75, rec_batch=4)
    assert ocr.perfil.workers == 1
    assert ocr.perfil.umbral_confianza == 0.75
    assert ocr.perfil.rec_batch == 4
    assert ocr.perfil.nombre == "minimo"


def test_override_desconocido_falla_claro():
    with pytest.raises(TypeError, match="no_existe"):
        Legere(perfil="minimo", no_existe=1)


def test_pdf_nativo_no_necesita_modelos(tmp_path):
    """Un PDF 100 % nativo se analiza sin tocar ningún ONNX (modelos_dir falso)."""
    ruta = _pdf_nativo(tmp_path / "nativo.pdf", [TEXTO_NATIVO])
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=1)
    documento = ocr.analizar(ruta)

    assert isinstance(documento, Documento)
    assert documento.ruta == str(ruta)
    assert documento.version_pipeline == legereocr.__version__
    assert len(documento.paginas) == 1
    pagina = documento.paginas[0]
    assert pagina.origen_texto == "nativo"
    assert pagina.indice == 0
    assert "error" not in pagina.diagnostico
    assert pagina.diagnostico["n_dudosas"] == 0
    assert pagina.diagnostico["ancho_pt"] == pytest.approx(612)
    assert pagina.ancho > 0 and pagina.alto > 0
    assert pagina.tiempo_ms >= 0
    assert [linea.orden for linea in pagina.lineas] == list(range(len(pagina.lineas)))
    assert "objeto contractual" in pagina.lineas[0].texto
    # Geometría MEDIDA de la capa nativa (ago 2026): la línea trae caja real
    # (pdfium da las cajas de carácter) y palabras con caja — sin OCR y sin
    # modelos. La confianza sigue siendo la de la capa nativa (1.0 exacta).
    caja = pagina.lineas[0].caja
    assert caja[2] > caja[0] and caja[3] > caja[1]
    assert caja[2] <= pagina.ancho + 1 and caja[3] <= pagina.alto + 1
    assert pagina.lineas[0].palabras, "las palabras nativas traen su caja"
    assert all(p.caja[2] > p.caja[0] for p in pagina.lineas[0].palabras)
    assert pagina.lineas[0].confianza == 1.0


def test_texto_multipagina_nativo(tmp_path):
    ruta = _pdf_nativo(tmp_path / "dos.pdf",
                       ["Primera pagina del contrato con su encabezado general.",
                        "Segunda pagina con las firmas de las partes contratantes."])
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=2)
    texto = ocr.texto(ruta)
    assert "Primera pagina" in texto and "Segunda pagina" in texto
    assert texto.index("Primera") < texto.index("Segunda")
    assert "\n\n" in texto  # doble salto entre páginas


def test_iterar_es_streaming_y_en_orden(tmp_path):
    # > 50 chars por página: capa de texto útil de verdad (si no, irían a OCR)
    ruta = _pdf_nativo(tmp_path / "tres.pdf",
                       [f"Pagina numero {n} del documento sintetico de prueba de streaming."
                        for n in (1, 2, 3)])
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=2)
    iterador = ocr.iterar(ruta)
    assert isinstance(iterador, Iterator) and not isinstance(iterador, list)
    indices = [pagina.indice for pagina in iterador]
    assert indices == [0, 1, 2]


def test_iterar_lanza_ingesta_error_al_crear(tmp_path):
    # Contrato documentado de iterar(): la validación de ingesta es eager —
    # IngestaError sale al CREAR el iterador, no al consumirlo (hallazgo del
    # panel de validación: antes se difería al primer next()).
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=1)
    with pytest.raises(IngestaError):
        ocr.iterar(tmp_path / "no_existe.pdf")


def test_analizar_con_slice_de_paginas(tmp_path):
    # > 50 chars por página: capa de texto útil de verdad (si no, irían a OCR)
    ruta = _pdf_nativo(tmp_path / "cuatro.pdf",
                       [f"Contenido completo de la pagina numero {n} de este documento."
                        for n in range(4)])
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=1)
    documento = ocr.analizar(ruta, paginas=slice(1, 3))
    assert [pagina.indice for pagina in documento.paginas] == [1, 2]


@requiere_modelos  # sin modelos, ModelosFaltantesError se propaga a propósito antes del error de página
def test_pagina_rota_produce_pagina_vacia_con_error():
    """Una página irrenderizable jamás tumba el documento (clave ``error``)."""
    ocr = Legere(perfil="minimo", workers=1)
    rota = PaginaCruda(indice=4, texto_nativo=None, ancho_pt=612.0, alto_pt=792.0,
                       dpi_efectivo=200,
                       _error_render=IngestaError("página corrupta de prueba"))
    pagina = ocr._procesar_pagina(rota)
    assert isinstance(pagina, Pagina)
    assert pagina.indice == 4
    assert pagina.lineas == [] and pagina.ancho == 0 and pagina.alto == 0
    assert "página corrupta de prueba" in pagina.diagnostico["error"]
    assert pagina.diagnostico["dpi_efectivo"] == 200


def test_archivo_inexistente_lanza_ingesta_error(tmp_path):
    ocr = Legere(perfil="minimo", workers=1)
    with pytest.raises(IngestaError):
        ocr.analizar(tmp_path / "fantasma.pdf")


def test_pdf_cifrado_via_api(tmp_path):
    """La fachada acepta password y distingue cifrado de corrupto (PdfCifradoError)."""
    from legereocr import PdfCifradoError

    clave = "secreto-2026"
    claro = _pdf_nativo(tmp_path / "claro.pdf", [TEXTO_NATIVO])
    ruta = tmp_path / "cifrado.pdf"
    with pikepdf.open(claro) as doc:
        doc.save(ruta, encryption=pikepdf.Encryption(user=clave, owner=clave))

    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=1)
    with pytest.raises(PdfCifradoError, match="cifrado"):
        ocr.analizar(ruta)
    with pytest.raises(PdfCifradoError):
        ocr.texto(ruta)

    documento = ocr.analizar(ruta, password=clave)      # nativo: sin modelos ONNX
    assert documento.paginas[0].origen_texto == "nativo"
    assert "objeto contractual" in ocr.texto(ruta, password=clave)
    # exportada en el paquete y subclase del genérico (retrocompatibilidad)
    assert legereocr.PdfCifradoError is PdfCifradoError
    assert issubclass(PdfCifradoError, legereocr.IngestaError)


def test_salidas_de_texto_excluyen_dudosas_pero_el_documento_las_conserva():
    """Política única: texto() y layout_texto omiten las dudosas del final;
    ``Pagina.lineas`` las conserva íntegras (con orden continuo)."""
    from legereocr.api import _texto_pagina
    from legereocr.post import lineas_confiables
    from legereocr.salidas import layout_texto

    lineas = [
        Linea(texto="Párrafo legítimo de la página", caja=(50.0, 100.0, 600.0, 130.0),
              confianza=0.97, palabras=[], orden=0),
        Linea(texto="Segunda línea legítima", caja=(50.0, 150.0, 480.0, 180.0),
              confianza=0.93, palabras=[], orden=1),
        Linea(texto="viewara", caja=(5.0, 120.0, 25.0, 320.0),
              confianza=0.49, palabras=[], orden=2),   # garabato de margen (dudosa)
    ]
    pagina = Pagina(indice=0, ancho=800, alto=600, lineas=lineas,
                    transformacion=legereocr.Transformacion(),
                    diagnostico={"n_dudosas": 1})
    assert [l.texto for l in lineas_confiables(pagina)] == [
        "Párrafo legítimo de la página", "Segunda línea legítima"]
    assert "viewara" not in _texto_pagina(pagina)
    doc = Documento(paginas=[pagina], ruta="x", version_pipeline="t")
    proyectado = layout_texto(doc)
    assert "viewara" not in proyectado
    assert "Párrafo legítimo" in proyectado
    assert len(pagina.lineas) == 3                      # el Documento no pierde nada

    # sin la clave n_dudosas (página construida a mano) no se excluye nada
    pagina_simple = Pagina(indice=0, ancho=800, alto=600, lineas=lineas,
                           transformacion=legereocr.Transformacion())
    assert len(lineas_confiables(pagina_simple)) == 3


def test_resumen_confianza_delata_paginas_degradadas():
    """La media engaña (caso medido: 0.8566 con ambas fechas mal); prop_conf_baja no."""
    from legereocr.post import UMBRAL_CONF_BAJA, resumen_confianza

    assert UMBRAL_CONF_BAJA == 0.85
    lineas = ([Linea(texto=f"línea nítida {i}", caja=(0.0, 0.0, 1.0, 1.0),
                     confianza=0.95, palabras=[]) for i in range(8)]
              + [Linea(texto=f"fecha sospechosa {i}", caja=(0.0, 0.0, 1.0, 1.0),
                       confianza=0.80, palabras=[]) for i in range(6)])
    resumen = resumen_confianza(lineas)
    assert resumen["confianza_media"] > 0.85            # la media NO delata nada
    assert resumen["n_conf_baja"] == 6
    assert resumen["prop_conf_baja"] == pytest.approx(6 / 14, abs=1e-4)
    # sin líneas: claves presentes y serializables
    vacio = resumen_confianza([])
    assert vacio == {"confianza_media": None, "confianza_calibrada_media": None,
                     "n_conf_baja": 0, "prop_conf_baja": 0.0}
    json.dumps(vacio)


def test_volteo_180_se_verifica_contra_el_reconocedor():
    """textline_ori solo PROPONE; decide la confianza CTC de ambos sentidos.

    Caso medido en validación: 6 de 8 volteos con conf >= 0.9 eran falsos y destruían
    líneas legibles (0.99 → 0.3). El volteo verificado conserva la lectura
    directa salvo que la volteada gane con claridad.
    """
    import cv2

    from legereocr.api import _aplicar_volteo_verificado, _candidatas_volteo
    from legereocr.motores.reconocimiento import LineaRec

    class OrientacionFalsa:
        def __init__(self):
            self.vistos = []

        def lineas(self, crops, umbral=0.6):
            self.vistos.extend(c.shape for c in crops)
            return [180] * len(crops)

    caja_ancha = np.array([[0, 0], [40, 0], [40, 10], [0, 10]], dtype=np.float32)
    caja_cuadrada = np.array([[0, 20], [10, 20], [10, 30], [0, 30]], dtype=np.float32)
    recorte_ancho = np.arange(10 * 40 * 3, dtype=np.uint8).reshape(10, 40, 3)
    recorte_cuadrado = np.arange(10 * 10 * 3, dtype=np.uint8).reshape(10, 10, 3)

    ori = OrientacionFalsa()
    indices = _candidatas_volteo([recorte_ancho, recorte_cuadrado], ori)
    assert ori.vistos == [(10, 40, 3)]                 # la cuadrada no se clasifica
    assert indices == [0]
    assert _candidatas_volteo([recorte_cuadrado], ori) == []   # sin candidatos

    class ReconocedorFalso:
        """Devuelve confianza fija para la lectura volteada y registra qué vio."""

        def __init__(self, confianza):
            self.confianza = confianza
            self.cajas = self.recortes = None

        def reconocer(self, img, cajas, recortes=None):
            self.cajas, self.recortes = cajas, recortes
            return [LineaRec("volteada", self.confianza, (0.0, 0.0, 40.0, 10.0),
                             [], []) for _ in cajas]

    # volteo CORRECTO (línea de verdad boca abajo): la volteada gana → sustituye
    lineas = [LineaRec("basura ilegible", 0.30, (0.0, 0.0, 40.0, 10.0), [], [])]
    rec = ReconocedorFalso(confianza=0.98)
    n = _aplicar_volteo_verificado([0], [caja_ancha], [recorte_ancho],
                                   lineas, rec, None)
    assert n == 1 and lineas[0].texto == "volteada"
    # giró la caja (roll de vértices, misma envolvente) y el recorte (180)
    np.testing.assert_array_equal(rec.cajas[0], np.roll(caja_ancha, 2, axis=0))
    np.testing.assert_array_equal(rec.recortes[0],
                                  cv2.rotate(recorte_ancho, cv2.ROTATE_180))

    # FALSO volteo (línea legible derecha): la directa gana → NO se toca
    lineas = [LineaRec("PRESTAR LOS SERVICIOS PROFESIONALES", 0.99,
                       (0.0, 0.0, 40.0, 10.0), [], [])]
    n = _aplicar_volteo_verificado([0], [caja_ancha], [recorte_ancho],
                                   lineas, ReconocedorFalso(0.32), None)
    assert n == 0 and lineas[0].texto == "PRESTAR LOS SERVICIOS PROFESIONALES"

    # empate dentro del margen: tampoco se toca (no voltear es lo seguro)
    lineas = [LineaRec("ambigua", 0.50, (0.0, 0.0, 40.0, 10.0), [], [])]
    n = _aplicar_volteo_verificado([0], [caja_ancha], [recorte_ancho],
                                   lineas, ReconocedorFalso(0.52), None)
    assert n == 0 and lineas[0].texto == "ambigua"

    # sin candidatas: ni siquiera llama al reconocedor
    assert _aplicar_volteo_verificado([], [], [], [], None, None) == 0


def test_limite_deteccion_adaptativo():
    """El lado de detección nunca baja de det_dpi_min DPI efectivos (con techo)."""
    from legereocr.api import DET_LADO_TECHO, _dpi_deteccion, _limite_deteccion
    from legereocr.perfiles import resolver_perfil

    hw = {"hilos_logicos": 8, "nucleos_fisicos": 4,
          "ram_total_mb": 8192, "ram_disponible_mb": 8192}
    perfil = resolver_perfil("minimo", hw)
    assert perfil.det_dpi_min == 150

    # A4 a 300 DPI (2480x3508): a lado fijo 960 la detección caería a ~78 DPI
    limite = _limite_deteccion(perfil, 300, 3508, 2480)
    assert limite == 1754                       # 3508 * 150 / 300
    assert _dpi_deteccion(300, limite, 3508, 2480) == 150
    # página pequeña o de DPI bajo: manda el piso del perfil (sin upscaling)
    assert _limite_deteccion(perfil, 300, 700, 500) == perfil.det_limite_lado
    # página enorme (plano): el techo acota el coste
    assert _limite_deteccion(perfil, 96, 9000, 9000) == DET_LADO_TECHO
    # DPI desconocido: se asume A4 (11.69" * det_dpi_min)
    assert _limite_deteccion(perfil, 0, 4000, 3000) == 1754
    assert _dpi_deteccion(0, 1754, 4000, 3000) is None
    # adaptación desactivable (comportamiento previo: lado fijo del perfil)
    perfil.det_dpi_min = 0
    assert _limite_deteccion(perfil, 300, 3508, 2480) == perfil.det_limite_lado


def test_reocr_activo_entorno_manda_sobre_perfil(monkeypatch):
    """LEGERE_REOCR pisa al perfil en ambos sentidos; sin variable decide el perfil.

    ``Perfil.reocr`` es campo formal desde la validación (default True en todos los
    perfiles): ``Legere(reocr=False)`` pasa la validación de overrides y el
    ``getattr`` con default de ``_reocr_activo`` solo tolera perfiles
    parciales de tests/terceros.
    """
    from dataclasses import replace

    from legereocr.api import _reocr_activo
    from legereocr.perfiles import resolver_perfil

    hw = {"hilos_logicos": 8, "nucleos_fisicos": 4,
          "ram_total_mb": 8192, "ram_disponible_mb": 8192}
    perfil = resolver_perfil("minimo", hw)
    assert perfil.reocr is True                         # formal y encendido por defecto
    perfil_apagado = replace(perfil, reocr=False)

    monkeypatch.delenv("LEGERE_REOCR", raising=False)
    assert _reocr_activo(perfil) is True                # default del contrato
    assert _reocr_activo(perfil_apagado) is False       # el campo del perfil manda
    assert _reocr_activo(object()) is True              # perfil parcial: default True

    monkeypatch.setenv("LEGERE_REOCR", "0")
    assert _reocr_activo(perfil) is False               # apagado explícito
    monkeypatch.setenv("LEGERE_REOCR", "1")
    assert _reocr_activo(perfil_apagado) is True        # encendido explícito
    monkeypatch.setenv("LEGERE_REOCR", "")
    assert _reocr_activo(perfil_apagado) is False       # vacía: decide el perfil


def test_pre_activo_solo_se_apaga_con_cero(monkeypatch):
    """LEGERE_PRE=0 apaga la corrección del preprocesado; todo lo demás la deja.

    Palanca de medición (ablación de la fase 0), sin campo de perfil: no hay
    estado intermedio que consultar — solo el entorno.
    """
    from legereocr.api import _pre_activo

    monkeypatch.delenv("LEGERE_PRE", raising=False)
    assert _pre_activo() is True                        # default: encendido
    monkeypatch.setenv("LEGERE_PRE", "0")
    assert _pre_activo() is False                       # apagado explícito
    monkeypatch.setenv("LEGERE_PRE", "")
    assert _pre_activo() is True                        # vacía: encendido
    monkeypatch.setenv("LEGERE_PRE", "1")
    assert _pre_activo() is True


def test_caja_ampliada_margen_y_bordes():
    """Margen del 15 % del ALTO por lado (mínimo 2 px), acotado a la imagen."""
    from legereocr.api import _caja_ampliada

    # alto 40 → margen 6 px en los cuatro lados
    caja = _caja_ampliada((100.0, 50.0, 300.0, 90.0), 1000, 1000)
    np.testing.assert_allclose(caja[0], [94.0, 44.0])
    np.testing.assert_allclose(caja[2], [306.0, 96.0])

    # pegada al borde: se acota a la imagen (sin coordenadas fuera de rango)
    caja = _caja_ampliada((2.0, 1.0, 300.0, 41.0), 305, 100)
    assert caja[:, 0].min() >= 0.0 and caja[:, 1].min() >= 0.0
    assert caja[:, 0].max() <= 305.0 and caja[:, 1].max() <= 100.0

    # degeneradas: None en vez de recorte inválido (NaN incluido)
    assert _caja_ampliada((0.0, 0.0, 0.5, 0.5), 2, 2) is None
    assert _caja_ampliada((10.0, float("nan"), 50.0, 30.0), 100, 100) is None


def test_reocr_dudosas_candidatas_topes_y_aceptacion():
    """Lógica completa del re-OCR con reconocedor falso: candidatas (>= 2
    alfanuméricos), tope min(25, 30 % de las líneas), prioridad por confianza,
    aceptación (+0.08 o cruce del umbral) y contadores."""
    from legereocr.api import _reocr_dudosas
    from legereocr.motores.reconocimiento import LineaRec

    class ReconocedorFalso:
        """Responde (texto, confianza) por orden de llamada y registra lo visto."""

        def __init__(self, respuestas=None):
            self.respuestas = respuestas
            self.cajas = self.recortes = None
            self.llamadas = 0

        def reconocer(self, img, cajas, recortes=None):
            self.llamadas += 1
            self.cajas, self.recortes = cajas, recortes
            if self.respuestas is None:                 # eco neutro
                return [LineaRec("eco", 0.0, (0.0, 0.0, 1.0, 1.0), [], [])
                        for _ in cajas]
            assert len(self.respuestas) == len(cajas)
            return [LineaRec(t, c, (0.0, 0.0, 1.0, 1.0), [], [])
                    for t, c in self.respuestas]

    img = np.full((200, 400, 3), 255, dtype=np.uint8)

    def linea(texto, conf, y):
        return Linea(texto=texto, caja=(10.0, y, 160.0, y + 30.0),
                     confianza=conf, palabras=[])

    dudosas = [
        linea("fecha 09", 0.45, 10.0),     # candidata (la de mayor confianza)
        linea("·", 0.48, 50.0),            # NO: 0 alfanuméricos
        linea("12", 0.30, 90.0),           # candidata
        linea("ab", 0.40, 130.0),          # candidata
        linea("xy", 0.20, 165.0),          # candidata… pero 4ª: fuera del tope
    ]
    # página de 10 líneas → tope = min(25, ceil(0.3·10)) = 3, por confianza desc:
    # "fecha 09" (0.45) → cruza el umbral 0.5; "ab" (0.40) → +0.07: rechazada;
    # "12" (0.30) → +0.09: mejora sin cruzar el umbral.
    rec = ReconocedorFalso([("fecha 09/04/2026", 0.50),
                            ("abc", 0.47),
                            ("128", 0.39)])
    rescatadas, aun_dudosas, contadores = _reocr_dudosas(
        img, dudosas, 10, rec, 0.5)

    assert contadores == {"n_reocr_intentadas": 3, "n_reocr_mejoradas": 2,
                          "n_reocr_rescatadas": 1}
    assert [ln.texto for ln in rescatadas] == ["fecha 09/04/2026"]
    assert rescatadas[0].caja == (10.0, 10.0, 160.0, 40.0)   # la caja NO cambia
    assert rescatadas[0].confianza == pytest.approx(0.50)
    # las no rescatadas conservan su orden de entrada; "12" quedó mejorada
    assert [ln.texto for ln in aun_dudosas] == ["·", "128", "ab", "xy"]
    assert aun_dudosas[1].confianza == pytest.approx(0.39)
    # la entrada NO se muta (las dudosas originales siguen íntegras)
    assert [ln.texto for ln in dudosas] == ["fecha 09", "·", "12", "ab", "xy"]
    # un solo lote, con recortes ampliados ~2x (alto caja 30 + margen 4.5 → ~78)
    assert rec.llamadas == 1
    assert len(rec.recortes) == 3
    assert all(66 <= r.shape[0] <= 84 for r in rec.recortes)

    # tope absoluto: 30 candidatas en una página de 200 líneas → 25 relecturas
    muchas = [linea("ab", 0.40, float(i)) for i in range(30)]
    rec = ReconocedorFalso()
    _, aun, contadores = _reocr_dudosas(img, muchas, 200, rec, 0.5)
    assert contadores["n_reocr_intentadas"] == 25
    assert contadores["n_reocr_mejoradas"] == 0          # el eco no gana nada
    assert len(aun) == 30

    # relectura en blanco: jamás sustituye, aunque traiga confianza altísima
    rec = ReconocedorFalso([("   ", 0.99)])
    rescatadas, aun, contadores = _reocr_dudosas(
        img, [linea("ab", 0.10, 10.0)], 10, rec, 0.5)
    assert contadores["n_reocr_intentadas"] == 1
    assert contadores["n_reocr_mejoradas"] == 0
    assert rescatadas == [] and aun[0].texto == "ab"

    # sin candidatas (puro ruido de un carácter): ni siquiera llama al reconocedor
    rec = ReconocedorFalso()
    rescatadas, aun, contadores = _reocr_dudosas(
        img, [linea("·", 0.30, 10.0), linea("", 0.20, 50.0)], 10, rec, 0.5)
    assert rec.llamadas == 0
    assert rescatadas == [] and len(aun) == 2
    assert contadores == {"n_reocr_intentadas": 0, "n_reocr_mejoradas": 0,
                          "n_reocr_rescatadas": 0}


def test_ocr_sin_modelos_lanza_error_de_entorno(tmp_path):
    """Sin modelos ONNX no hay documento vacío 'exitoso': excepción clara y accionable.

    Es un error de entorno determinista para TODO el documento (instalación
    nueva, ``modelos_dir`` mal apuntado), no un error de página.
    """
    pagina_img = _render_pagina(["Texto que exige OCR para ser leido"])
    ruta = tmp_path / "imagen.png"
    pagina_img.save(ruta)
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=1)
    with pytest.raises(ModelosFaltantesError, match="Faltan modelos ONNX"):
        ocr.analizar(ruta)
    with pytest.raises(ModelosFaltantesError):
        ocr.texto(ruta)                       # texto() tampoco devuelve "" en silencio
    # exportada en el paquete y capturable como FileNotFoundError (retrocompat)
    assert legereocr.ModelosFaltantesError is ModelosFaltantesError
    assert issubclass(ModelosFaltantesError, FileNotFoundError)


def test_override_de_modelo_invalido_lanza_error_de_entorno(tmp_path):
    """Una clave de modelo desconocida no se degrada a N páginas de error."""
    pagina_img = _render_pagina(["Texto que exige OCR para ser leido"])
    ruta = tmp_path / "imagen.png"
    pagina_img.save(ruta)
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path, workers=1,
                 det_modelo="det_inexistente")
    with pytest.raises(ModelosFaltantesError, match="det_inexistente"):
        ocr.analizar(ruta)


# ----------------------------- con modelos (slow) -----------------------------

@pytest.fixture(scope="module")
def ocr() -> Legere:
    return Legere(perfil="minimo", modelos_dir=MODELOS)


@pytest.mark.slow
@requiere_modelos
def test_e2e_imagen_sintetica(ocr, tmp_path):
    """Pipeline completo sobre una imagen PIL multi-línea en español."""
    ruta = tmp_path / "pagina.png"
    _render_pagina(LINEAS_SINTETICAS).save(ruta)
    documento = ocr.analizar(ruta)

    assert len(documento.paginas) == 1
    pagina = documento.paginas[0]
    assert pagina.origen_texto == "ocr"
    assert "error" not in pagina.diagnostico
    assert len(pagina.lineas) >= len(LINEAS_SINTETICAS)

    # texto fiel (similitud alta línea a línea, en orden)
    esperado = " ".join(LINEAS_SINTETICAS)
    obtenido = " ".join(linea.texto for linea in pagina.lineas if linea.texto)
    similitud = SequenceMatcher(None, esperado, obtenido).ratio()
    assert similitud >= 0.9, f"similitud {similitud:.2f}: {obtenido!r}"

    con_texto = [linea for linea in pagina.lineas if linea.texto.strip()]
    assert float(np.mean([linea.confianza for linea in con_texto])) > 0.9

    # orden de lectura: únicos, no negativos, y la lista ya viene ordenada
    ordenes = [linea.orden for linea in pagina.lineas]
    assert len(set(ordenes)) == len(ordenes)
    assert all(orden >= 0 for orden in ordenes)
    assert ordenes == sorted(ordenes)

    # cajas dentro de la página y palabras coherentes con el texto
    for linea in con_texto:
        x0, y0, x1, y1 = linea.caja
        assert 0 <= x0 < x1 <= pagina.ancho
        assert 0 <= y0 < y1 <= pagina.alto
        if linea.palabras:
            assert [p.texto for p in linea.palabras] == linea.texto.split()

    # diagnóstico completo y serializable
    for clave in ("dpi_efectivo", "ancho_pt", "alto_pt", "brillo_medio",
                  "skew_estimado_grados", "n_dudosas", "tiempos_ms"):
        assert clave in pagina.diagnostico
    json.dumps(pagina.diagnostico)
    assert pagina.tiempo_ms > 0


@pytest.mark.slow
@requiere_modelos
def test_e2e_texto_es_consistente(ocr, tmp_path):
    ruta = tmp_path / "pagina.png"
    _render_pagina(LINEAS_SINTETICAS).save(ruta)
    texto = ocr.texto(ruta)
    assert "ACTA DE INICIO" in texto
    assert "202600000926" in texto
    assert texto.index("ACTA") < texto.index("Bogotá")


@pytest.mark.slow
@requiere_modelos
def test_e2e_pagina_rotada_180(ocr, tmp_path):
    """Página boca abajo: la orientación la endereza y las cajas caen derechas."""
    derecha = _render_pagina(LINEAS_SINTETICAS * 3, alto_por_linea=80, tamano=32)
    rotada = derecha.rotate(180)
    ruta = tmp_path / "rotada.png"
    rotada.save(ruta)
    pagina = ocr.analizar(ruta).paginas[0]

    assert pagina.diagnostico["orientacion_grados"] == 180
    assert pagina.transformacion.rotacion == 180
    texto = " ".join(linea.texto for linea in pagina.lineas)
    assert "ACTA DE INICIO" in texto
    # la primera línea en orden de lectura debe estar arriba de la página
    primera = min((ln for ln in pagina.lineas if ln.texto.strip()),
                  key=lambda ln: ln.orden)
    assert primera.caja[1] < pagina.alto / 3


@pytest.mark.slow
@requiere_modelos
def test_e2e_pagina_rotada_90(ocr, tmp_path):
    """Página rotada 90° horario: rotación aplicada 270 (horario) la corrige."""
    derecha = _render_pagina(LINEAS_SINTETICAS * 3, alto_por_linea=80, tamano=32)
    # PIL rota antihorario con ángulo positivo: -90 = 90 horario (expand=lienzo)
    rotada = derecha.rotate(-90, expand=True)
    ruta = tmp_path / "rotada90.png"
    rotada.save(ruta)
    pagina = ocr.analizar(ruta).paginas[0]

    assert pagina.diagnostico["orientacion_grados"] == 90
    assert pagina.transformacion.rotacion == 270
    # tras corregir, la página recupera la proporción apaisada original
    assert pagina.ancho > pagina.alto
    texto = " ".join(linea.texto for linea in pagina.lineas)
    assert "ACTA DE INICIO" in texto


@pytest.mark.slow
@requiere_modelos
def test_e2e_pdf_escaneado_sintetico(ocr, tmp_path):
    """PDF cuyo contenido es solo una imagen (escaneo sintético) → vía OCR."""
    import io

    imagen = _render_pagina(LINEAS_SINTETICAS, ancho=1700, alto_por_linea=130,
                            tamano=48, margen=90)
    buffer = io.BytesIO()
    imagen.convert("L").save(buffer, format="JPEG", quality=92)
    ruta = tmp_path / "escaneado.pdf"
    with pikepdf.new() as doc:
        doc.add_blank_page(page_size=(612, 792))
        pagina_pdf = doc.pages[-1]
        ximg = pikepdf.Stream(doc, buffer.getvalue(), Type=pikepdf.Name.XObject,
                              Subtype=pikepdf.Name.Image, Width=imagen.width,
                              Height=imagen.height,
                              ColorSpace=pikepdf.Name.DeviceGray,
                              BitsPerComponent=8, Filter=pikepdf.Name.DCTDecode)
        pagina_pdf.Resources = pikepdf.Dictionary(
            XObject=pikepdf.Dictionary(Im0=doc.make_indirect(ximg)))
        pagina_pdf.Contents = doc.make_indirect(pikepdf.Stream(
            doc, b"q 612 0 0 360 0 380 cm /Im0 Do Q\n"))
        doc.save(ruta)

    pagina = ocr.analizar(ruta).paginas[0]
    assert pagina.origen_texto == "ocr"
    texto = " ".join(linea.texto for linea in pagina.lineas)
    assert "ACTA DE INICIO" in texto and "202600000926" in texto


@pytest.mark.slow
@requiere_modelos
def test_reocr_rescata_linea_con_caja_apretada(ocr):
    """El re-OCR rescata una dudosa cuya caja corta los trazos (modo de fallo real).

    Texto borroso (PIL + GaussianBlur) y una caja que amputa el 35 % superior
    de los glifos — el equivalente sintético de una caja de detección apretada
    en una fotocopia: el reconocedor lee 'zuzb0000u9z6' con confianza < 0.9.
    El recorte con margen del 15 % + Lanczos 2x recupera los dígitos con el
    modelo REAL (mecanismo completo de ``_reocr_dudosas``).
    """
    from legereocr.api import REOCR_GANANCIA_MIN, _reocr_dudosas

    texto = "Contrato No. 202600000926"
    imagen = Image.new("RGB", (560, 90), "white")
    dibujo = ImageDraw.Draw(imagen)
    fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 22)
    dibujo.text((30, 30), texto, fill="black", font=fuente)
    x0, y0, x1, y1 = dibujo.textbbox((30, 30), texto, font=fuente)
    imagen = imagen.filter(ImageFilter.GaussianBlur(1.0))
    img = np.array(imagen)[:, :, ::-1].copy()           # BGR (convención motores)

    alto = y1 - y0
    caja = (x0 + 2.0, y0 + 0.35 * alto, x1 - 2.0, y1 - 0.15 * alto)
    quad = np.array([[caja[0], caja[1]], [caja[2], caja[1]],
                     [caja[2], caja[3]], [caja[0], caja[3]]], dtype=np.float32)
    reconocedor = ocr._asegurar_motores()[1]
    directa = reconocedor.reconocer(img, [quad])[0]
    assert directa.confianza < 0.9                       # dudosa de verdad
    assert "202600000926" not in directa.texto           # y además mal leída

    dudosa = Linea(texto=directa.texto, caja=caja,
                   confianza=float(directa.confianza),
                   palabras=list(directa.palabras))
    rescatadas, aun_dudosas, contadores = _reocr_dudosas(
        img, [dudosa], 10, reconocedor, 0.9)

    assert contadores == {"n_reocr_intentadas": 1, "n_reocr_mejoradas": 1,
                          "n_reocr_rescatadas": 1}
    assert aun_dudosas == []
    rescatada = rescatadas[0]
    assert "202600000926" in rescatada.texto             # los dígitos vuelven
    assert rescatada.confianza >= directa.confianza + REOCR_GANANCIA_MIN
    assert rescatada.caja == caja                        # la caja no cambia
    # invariante: las palabras sustituidas se re-anclan al rango Y de la caja
    # original (las Y de la relectura describían la caja AMPLIADA con margen;
    # heredarlas inflaría ~30 % el tamaño de fuente en el PDF buscable)
    assert rescatada.palabras
    for palabra in rescatada.palabras:
        assert palabra.caja[1] == caja[1]
        assert palabra.caja[3] == caja[3]


def test_reocr_no_sustituye_relectura_sin_contenido():
    """Una relectura de puros símbolos no sustituye aunque cruce el umbral.

    Gap medido en la validación interna: '$$' a 0.59 entraba a la capa confiable
    porque el mínimo de alfanuméricos solo se exigía al texto VIEJO. El
    criterio de contenido aplica a ambos lados: la dudosa queda intacta.
    """
    from legereocr.api import _reocr_dudosas
    from legereocr.motores.reconocimiento import LineaRec

    class RecSimbolos:
        def reconocer(self, img, cajas, recortes=None):
            return [LineaRec("$$", 0.95, (0.0, 0.0, 1.0, 1.0), [], [])
                    for _ in cajas]

    img = np.full((60, 200, 3), 255, dtype=np.uint8)
    dudosa = Linea(texto="t3xto", caja=(20.0, 10.0, 120.0, 40.0),
                   confianza=0.4, palabras=[])
    rescatadas, aun_dudosas, contadores = _reocr_dudosas(
        img, [dudosa], 10, RecSimbolos(), 0.9)

    assert rescatadas == []
    assert aun_dudosas == [dudosa]                       # ni texto ni confianza
    assert contadores == {"n_reocr_intentadas": 1, "n_reocr_mejoradas": 0,
                          "n_reocr_rescatadas": 0}


@pytest.mark.slow
@requiere_modelos
def test_e2e_reocr_en_pagina_borrosa_y_apagado(tmp_path, monkeypatch):
    """Página borrosa por el pipeline completo: el re-OCR se intenta acotado,
    nunca empeora la página, y con LEGERE_REOCR=0 no se intenta.

    Geometría calibrada: a tamaño 15 con blur 2.3 (re-calibrado en oct 2026: con blur 1.2 la página ya no se degrada tras dejar la gamma de solo aclarar) este render produce >= 1
    línea bajo el umbral 0.9 con >= 2 caracteres alfanuméricos (candidata).
    """
    lineas_borrosas = [
        "ACTA DE INICIO DEL CONTRATO",
        "Contrato No. 202600000926 de 2020",
        "El contratista entregara los informes mensuales",
        "Valor del contrato: $25.000.000 de pesos",
        "Supervision a cargo de la oficina juridica",
    ]
    imagen = _render_pagina(lineas_borrosas, ancho=900, alto_por_linea=33,
                            tamano=15, margen=30)
    imagen = imagen.filter(ImageFilter.GaussianBlur(2.3))
    ruta = tmp_path / "borrosa.png"
    imagen.save(ruta)
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1,
                 umbral_confianza=0.9)

    monkeypatch.setenv("LEGERE_REOCR", "0")
    pagina_off = ocr.analizar(ruta).paginas[0]
    apagado = pagina_off.diagnostico
    assert apagado["n_dudosas"] >= 1                     # el render da dudosas
    assert apagado["n_reocr_intentadas"] == 0            # pero NO se intenta
    assert apagado["n_reocr_mejoradas"] == 0
    assert apagado["n_reocr_rescatadas"] == 0
    assert "reocr" in apagado["tiempos_ms"]

    monkeypatch.delenv("LEGERE_REOCR", raising=False)    # default: encendido
    pagina = ocr.analizar(ruta).paginas[0]
    encendido = pagina.diagnostico
    assert encendido["n_reocr_intentadas"] >= 1
    # topes anti-explosión: nunca más de min(25, 30 % de las líneas)
    maximo = min(25, -(-len(pagina.lineas) * 3 // 10))   # ceil(0.3·n)
    assert encendido["n_reocr_intentadas"] <= maximo
    assert encendido["n_reocr_mejoradas"] <= encendido["n_reocr_intentadas"]
    # el re-OCR jamás empeora: misma cantidad de líneas, confianza media igual
    # o mayor (la aceptación exige confianza estrictamente mayor) y nunca
    # más dudosas que sin él
    assert len(pagina.lineas) == len(pagina_off.lineas)
    assert encendido["confianza_media"] >= apagado["confianza_media"]
    assert encendido["n_dudosas"] <= apagado["n_dudosas"]
    json.dumps(encendido)                                # serializable


@pytest.mark.slow
@requiere_modelos
def test_e2e_pre_apagado_no_corrige_pero_diagnostica(ocr, tmp_path, monkeypatch):
    """LEGERE_PRE=0 (ablación fase 0): sin deskew ni recetas, diagnóstico vivo.

    Página torcida 2°: encendido la endereza (deskew_grados != 0); apagado la
    deja intacta, marca ``pre_desactivado`` y aun así reporta el skew estimado
    (el diagnóstico no se apaga — alimenta la comparación del benchmark).
    """
    derecha = _render_pagina(LINEAS_SINTETICAS * 2, alto_por_linea=70, tamano=30)
    torcida = derecha.rotate(2.0, expand=True, fillcolor="white")
    ruta = tmp_path / "torcida.png"
    torcida.save(ruta)

    monkeypatch.delenv("LEGERE_PRE", raising=False)      # default: encendido
    con_pre = ocr.analizar(ruta).paginas[0]
    assert abs(con_pre.transformacion.deskew_grados) > 0.4
    assert "pre_desactivado" not in con_pre.diagnostico

    monkeypatch.setenv("LEGERE_PRE", "0")
    sin_pre = ocr.analizar(ruta).paginas[0]
    assert sin_pre.transformacion.deskew_grados == 0.0   # imagen intacta
    assert sin_pre.diagnostico["pre_desactivado"] is True
    assert abs(sin_pre.diagnostico["skew_estimado_grados"]) > 0.4
    json.dumps(sin_pre.diagnostico)                      # serializable
    # el rec aguanta 2° de skew: la ablación mide el delta, no rompe la página
    texto = " ".join(linea.texto for linea in sin_pre.lineas)
    assert "ACTA DE INICIO" in texto


@pytest.mark.slow
@requiere_modelos
def test_e2e_imagen_gigante_con_tope_de_carga(ocr, imagen_gigante, monkeypatch):
    """31.7 MPx (conftest): el tope reduce la imagen de trabajo y el OCR lee igual.

    Antes del tope (RESULTADOS-v0.1 §3) una foto así disparaba ~1.9 GB de RAM
    y 13 s/pág; ahora el pipeline entero trabaja a ≤ 3200 px de lado.
    """
    from legereocr.ingesta import imagenes

    monkeypatch.delenv(imagenes.VAR_MAX_LADO, raising=False)  # tope por defecto
    documento = ocr.analizar(imagen_gigante)
    assert len(documento.paginas) == 1
    pagina = documento.paginas[0]
    assert pagina.origen_texto == "ocr"
    assert "error" not in pagina.diagnostico
    # cajas sobre la imagen de TRABAJO reducida; el diagnóstico delata la escala
    assert max(pagina.ancho, pagina.alto) <= 3200
    assert pagina.diagnostico["dpi_efectivo"] == 145          # floor(300·3200/6600)
    assert pagina.diagnostico["escala_carga"] == pytest.approx(145 / 300)
    assert pagina.diagnostico["ancho_pt"] == pytest.approx(1584.0)  # tamaño original
    json.dumps(pagina.diagnostico)                            # serializable
    texto = " ".join(linea.texto for linea in pagina.lineas)
    assert "ACTA DE INICIO" in texto
    assert "202600000926" in texto


# ------------------------------- e2e real (slow) -------------------------------

@pytest.mark.slow
@requiere_modelos
@pytest.mark.skipif(_pdf_real() is None,
                    reason="falta benchmark/humo/resultado.json: corre scripts/humo.py antes")
def test_e2e_pdf_real_calidad_no_baja():
    """El PDF del humo (scripts/humo.py) con el pipeline integrado (re-OCR selectivo
    incluido, encendido por defecto): calidad igual o mejor."""
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS)
    documento = ocr.analizar(_pdf_real(), paginas=slice(0, 1))
    assert len(documento.paginas) == 1
    pagina = documento.paginas[0]
    assert pagina.origen_texto == "ocr"
    assert "error" not in pagina.diagnostico

    con_texto = [linea for linea in pagina.lineas if linea.texto.strip()]
    assert len(con_texto) >= 90, f"solo {len(con_texto)} líneas con texto"
    confianza = float(np.mean([linea.confianza for linea in con_texto]))
    assert confianza >= 0.95, f"confianza media {confianza:.4f}"

    # contenido clave SIN citar el documento real en este archivo versionable:
    # las líneas de alta confianza de la evidencia del humo (gitignorada)
    # deben reaparecer en el texto integrado (1 ausencia tolerada: la fusión
    # o la relectura integrada puede variar una línea corta)
    texto = "\n".join(linea.texto for linea in con_texto)
    evidencia = RAIZ / "benchmark" / "humo" / "resultado.json"
    esperadas = [ln["texto"] for ln in
                 json.loads(evidencia.read_text(encoding="utf-8"))
                 .get("primeras_15_lineas", []) if ln["confianza"] >= 0.99]
    assert esperadas, "evidencia del humo sin líneas de alta confianza"
    ausentes = [t for t in esperadas if t not in texto]
    assert len(ausentes) <= 1, f"faltan líneas del humo: {ausentes!r}"

    # re-OCR selectivo: contadores presentes, coherentes y acotados; el
    # número de rescatadas queda reportado en la salida de pytest (-rA)
    d = pagina.diagnostico
    assert d["n_reocr_rescatadas"] <= d["n_reocr_mejoradas"] <= d["n_reocr_intentadas"]
    assert d["n_reocr_intentadas"] <= min(25, -(-len(pagina.lineas) * 3 // 10))
    print(f"re-OCR sobre el PDF real: {d['n_reocr_intentadas']} intentadas, "
          f"{d['n_reocr_mejoradas']} mejoradas, {d['n_reocr_rescatadas']} "
          f"rescatadas; confianza media {confianza:.4f}, {len(con_texto)} líneas")

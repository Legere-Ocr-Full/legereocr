"""Extracción de entidades con hotwords de DOCUMENTO (caso de uso de tarea).

Mide en 5 páginas sintéticas el % de entidades conocidas que sobreviven una
degradación controlada, con y sin hotwords del documento — el patrón de uso
real: quien busca entidades en un expediente (número de contrato, contratista,
dependencia) las conoce de antemano (carátula, base de datos, página previa
vía ``dominios.es_legal.extraer_hotwords``) y se las pasa al OCR.

Resultado medido que este test fija (jun 2026, modelos reales + LM es-legal):

* ``beam="siempre"`` + hotwords de documento: **5/5 entidades correctas**;
  sin hotwords solo 1/5 (la rescatada es GOBERNACION — palabra frecuente que
  el LM es-legal conoce; el nombre propio QSPINA→OSPINA solo cae con hotword:
  un LM general no puede saber apellidos del expediente).
* Con el default del producto (``beam="dudosas"``) NINGUNA cae, ni con
  hotwords: la mezcla produce lecturas erradas pero CONFIADAS (≈1.0) que el
  modo selectivo jamás re-decodifica. La extracción dirigida necesita el
  opt-in ``beam="siempre"`` sobre las páginas objetivo — "siempre" quedó
  refutado como default global (RESULTADOS-FASE0 §12: empeora el CER general
  porque el LM come espacios alrededor de códigos/nombres OOV), pero con
  hotwords de tarea es exactamente la herramienta correcta.

Mecánica de degradación: superposición de dos renders (el hallazgo de
``test_decodificacion``: el desenfoque puro no confunde al rec) con UN glifo
ambiguo Q/O por entidad, mezcla 0.4 — greedy lee la variante errada con
confianza alta y p(letra correcta) queda al alcance del boost con el piso de
poda default (``TOKEN_MIN_LOGP=-5``). ``LEGERE_PRE=0`` fija la imagen que ve
el rec (la receta de contraste re-afina la mezcla y rompe el determinismo).
Todo sintético: nombres y entidades inventados.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
_ARCHIVOS_MODELOS = (
    "ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx",
    "rec_latin_charset.txt", "PP-LCNet_x1_0_doc_ori.onnx",
    "ch_PP-LCNet_x0_25_textline_ori.onnx",
)

try:
    import pyctcdecode  # noqa: F401
    _HAY_PYCTC = True
except ImportError:
    _HAY_PYCTC = False

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not all((MODELOS / n).exists() for n in _ARCHIVOS_MODELOS),
                       reason="modelos/ no descargados"),
    pytest.mark.skipif(not _HAY_PYCTC,
                       reason="pyctcdecode no instalado (dependencia opcional)"),
]

ALFA_MEZCLA = 0.38   # calibrado (oct 2026, plateau 0.37-0.39 tras el ajuste vertical del recorte): greedy lee la variante errada, el boost alcanza

# (línea degradada, línea verdadera, entidad objetivo, líneas de contexto)
PAGINAS = [
    ("INTERVENTQRIA TECNICA", "INTERVENTORIA TECNICA", "INTERVENTORIA",
     ["ACTA DE SUPERVISION DEL CONTRATO",
      "La vigilancia del contrato estara a cargo de la"]),
    ("SECRETARIA DE PLANEACIQN", "SECRETARIA DE PLANEACION", "PLANEACION",
     ["CERTIFICADO DE DISPONIBILIDAD",
      "Expedido por la dependencia competente,"]),
    ("CQNTRALORIA GENERAL", "CONTRALORIA GENERAL", "CONTRALORIA",
     ["INFORME DE AUDITORIA No. 17",
      "Remitido para control fiscal a la"]),
    ("GQBERNACION DEL DEPARTAMENTO", "GOBERNACION DEL DEPARTAMENTO", "GOBERNACION",
     ["CONVENIO INTERADMINISTRATIVO 2026",
      "Celebrado entre el municipio y la"]),
    ("LUIS QSPINA RAMIREZ", "LUIS OSPINA RAMIREZ", "OSPINA",
     ["ACTA DE LIQUIDACION FINAL",
      "En calidad de representante legal, el senor"]),
]
ENTIDADES = [objetivo for _, _, objetivo, _ in PAGINAS]


def _render_gris(texto: str, ancho: int = 1100) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    img = Image.new("L", (ancho, 130), 255)
    dibujo = ImageDraw.Draw(img)
    fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 40)
    dibujo.text((40, 40), texto, fill=0, font=fuente)
    return np.asarray(img.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32)


def _pagina_bgr(linea_mala: str, linea_buena: str, contexto: list[str]) -> np.ndarray:
    """Página sintética: contexto limpio + la línea de la entidad DEGRADADA."""
    from PIL import Image, ImageDraw, ImageFont

    franja = (ALFA_MEZCLA * _render_gris(linea_mala)
              + (1 - ALFA_MEZCLA) * _render_gris(linea_buena)).astype(np.uint8)
    alto_ctx = 130 * len(contexto)
    lienzo = Image.new("L", (1100, alto_ctx + 130 + 60), 255)
    dibujo = ImageDraw.Draw(lienzo)
    fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 38)
    for i, linea in enumerate(contexto):
        dibujo.text((40, 40 + i * 130), linea, fill=0, font=fuente)
    arr = np.asarray(lienzo).copy()
    arr[alto_ctx + 30:alto_ctx + 160, :] = franja
    return np.repeat(arr[:, :, None], 3, axis=2)


@pytest.fixture(scope="module")
def paginas_entidades(tmp_path_factory):
    import cv2

    carpeta = tmp_path_factory.mktemp("hotwords_extraccion")
    rutas = []
    for i, (malo, bueno, _, contexto) in enumerate(PAGINAS):
        ruta = carpeta / f"pagina_{i}.png"
        cv2.imwrite(str(ruta), _pagina_bgr(malo, bueno, contexto))
        rutas.append(ruta)
    return rutas


def _entidades_extraidas(ocr, rutas, hotwords=None) -> list[bool]:
    """Por página: ¿la forma VERDADERA de su entidad aparece en el texto confiable?"""
    from legereocr.post import lineas_confiables

    aciertos = []
    for ruta, objetivo in zip(rutas, ENTIDADES):
        pagina = ocr.analizar(ruta, hotwords=hotwords).paginas[0]
        texto = "\n".join(ln.texto for ln in lineas_confiables(pagina) if ln.texto)
        aciertos.append(objetivo in texto)
    return aciertos


def test_hotwords_de_documento_rescatan_entidades(paginas_entidades, monkeypatch):
    """beam="siempre" + hotwords del documento: 1/5 → 5/5 entidades correctas.

    El LM es-legal entra por la vía explícita ``lm_ruta=`` con las rutas que
    publica el paquete de dominio (``rutas_lm``) — NO por ``dominio=``: ese
    atajo sumaría los 112 hotwords base a la instancia y contaminaría el brazo
    "sin hotwords" de esta medición. Sin el LM instalado, ``rutas_lm`` da
    ``(None, None)`` y el test corre sin LM (el boost no lo necesita).
    """
    from legereocr import Legere
    from legereocr.dominios import es_legal

    monkeypatch.setenv("LEGERE_PRE", "0")
    lm, unigramas = es_legal.rutas_lm(MODELOS)
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1, beam="siempre",
                 lm_ruta=lm, lm_unigramas=unigramas)

    sin_hotwords = _entidades_extraidas(ocr, paginas_entidades)
    con_hotwords = _entidades_extraidas(ocr, paginas_entidades, hotwords=ENTIDADES)

    # Con el vocabulario del documento caen TODAS; sin él, a lo sumo las
    # palabras frecuentes que el LM es-legal conoce (medido: 1/5, GOBERNACION).
    # El margen <= 2 tolera mejoras del LM; el caso que NINGÚN LM general
    # puede resolver es el nombre propio (OSPINA): solo cae con hotword.
    assert sum(con_hotwords) == len(PAGINAS)
    assert sum(sin_hotwords) <= 2
    assert sum(con_hotwords) > sum(sin_hotwords)
    assert not sin_hotwords[ENTIDADES.index("OSPINA")]
    assert con_hotwords[ENTIDADES.index("OSPINA")]


def test_default_dudosas_no_toca_lecturas_confiadas(paginas_entidades, monkeypatch):
    """El default "dudosas" NO re-decodifica las erradas-confiadas: gotcha documentado.

    La mezcla produce lecturas erradas con confianza ≈1.0 — por encima del
    umbral, el beam selectivo jamás las ve y el hotword no actúa. Quien
    extrae entidades conocidas debe pedir ``beam="siempre"`` en las páginas
    objetivo (el test de arriba); el default protege el caso general (§12).
    Tras la auditoría de pureza el default CON LM solo existe vía opt-in:
    aquí entra por ``Legere(dominio="es-legal")`` — el camino del producto.
    """
    from legereocr import Legere

    monkeypatch.setenv("LEGERE_PRE", "0")
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1,
                 dominio="es-legal")
    if ocr.perfil.beam == "off":          # sin LM instalado no hay qué demostrar
        pytest.skip("LM es-legal no instalado: el default resuelto es off")

    ruta = paginas_entidades[ENTIDADES.index("OSPINA")]
    pagina = ocr.analizar(ruta, hotwords=["OSPINA"]).paginas[0]
    textos = " ".join(ln.texto for ln in pagina.lineas)
    assert "QSPINA" in textos and "OSPINA" not in textos

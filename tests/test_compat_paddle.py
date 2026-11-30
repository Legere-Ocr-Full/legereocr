"""Tests del adaptador ``legereocr.compat.paddle`` (drop-in de PaddleOCR).

Tres niveles:

* fidelidad de FORMA sin modelos: el ``OCRResult`` construido desde una
  ``Pagina`` canónica replica claves/tipos/shapes de la captura del PaddleOCR
  REAL 3.6.0 (``tests/datos/estructura_paddle_predict.json``, generada por
  ``scripts/capturar_estructura_paddle.py`` en ``.venv-paddle`` sobre una
  imagen sintética — solo estructura, jamás contenido);
* contrato de consumo de un consumidor típico sin modelos: ``_texto_de_resultado``
  (copiado literal de ``backend/documentos/ocr_paddle.py``) y el indexado
  clásico 2.x funcionan sobre el MISMO resultado; mapeo/ignorado de kwargs;
* e2e con modelos (``slow``): ``predict`` real sobre una imagen sintética
  reproduce la estructura capturada y lee el texto contractual.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr.compat.estructura import describir, vista_comparable
from legereocr.compat.paddle import (
    Font,
    OCRResult,
    PaddleOCR,
    _resultado_de_pagina,
)
from legereocr.api import ModelosFaltantesError
from legereocr.perfiles import Perfil
from legereocr.tipos import Linea, Pagina, Transformacion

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

ESTRUCTURA_CAPTURADA = json.loads(
    (Path(__file__).resolve().parent / "datos" /
     "estructura_paddle_predict.json").read_text(encoding="utf-8"))

LINEAS_SINTETICAS = [
    "ACTA DE INICIO DEL CONTRATO",
    "Contrato No. 202600000926 de 2020",
    "Valor del contrato: $25.000.000 de pesos",
]


def _texto_de_resultado(res) -> str:
    """Copia LITERAL del consumidor típico de PaddleOCR."""
    lineas: list[str] = []
    for page in res or []:
        if isinstance(page, dict):
            lineas += page.get("rec_texts") or []
        elif isinstance(page, list):
            for item in page:
                try:
                    lineas.append(item[1][0])
                except Exception:  # noqa: BLE001
                    pass
    return "\n".join(t for t in lineas if t)


def _perfil_prueba() -> Perfil:
    return Perfil(nombre="minimo", det_modelo="det_mobile",
                  rec_modelo="rec_latin", int8=False, workers=1, intra_op=1,
                  rec_batch=4, cv2_hilos=1, arena=False, det_limite_lado=960,
                  tiling=False)


def _pagina_canonica() -> Pagina:
    """Página OCR como las del pipeline: 3 confiables en orden + 1 dudosa al final."""
    lineas = [
        Linea(LINEAS_SINTETICAS[0], (70.0, 60.0, 690.0, 105.0), 0.98, [], orden=0),
        Linea(LINEAS_SINTETICAS[1], (70.0, 170.0, 760.0, 215.0), 0.96, [], orden=1),
        Linea(LINEAS_SINTETICAS[2], (70.0, 280.0, 860.0, 325.0), 0.93, [], orden=2),
        Linea("$$", (900.0, 380.0, 930.0, 400.0), 0.31, [], orden=3),  # dudosa
    ]
    return Pagina(indice=0, ancho=1400, alto=420, lineas=lineas,
                  transformacion=Transformacion(), origen_texto="ocr",
                  diagnostico={"n_dudosas": 1})


def _resultado_prueba() -> OCRResult:
    imagen = np.full((420, 1400, 3), 255, dtype=np.uint8)
    return _resultado_de_pagina(_pagina_canonica(), imagen,
                                "C:/tmp/sintetica.png", None, _perfil_prueba())


def _imagen_sintetica(carpeta: Path) -> Path:
    img = Image.new("RGB", (1400, 420), "white")
    dibujo = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 40)
    except OSError:
        fuente = ImageFont.load_default(size=40)
    for i, texto in enumerate(LINEAS_SINTETICAS):
        dibujo.text((70, 60 + i * 110), texto, fill="black", font=fuente)
    ruta = carpeta / "sintetica_compat.png"
    img.save(ruta, format="PNG")
    return ruta


# --------------------- fidelidad de forma (fixture capturada) ---------------------

def test_estructura_espejo_de_paddle_real():
    """Claves/tipos/shapes idénticos a la captura del PaddleOCR real (predict)."""
    esperada = vista_comparable(ESTRUCTURA_CAPTURADA["resultado"])
    obtenida = vista_comparable(describir([_resultado_prueba()]))
    assert obtenida == esperada


def test_estructura_espejo_del_alias_ocr():
    """El alias .ocr() del paddle real devuelve la misma forma; la nuestra también."""
    esperada = vista_comparable(ESTRUCTURA_CAPTURADA["resultado_ocr"])
    obtenida = vista_comparable(describir([_resultado_prueba()]))
    assert obtenida == esperada


def test_resultado_es_dict_con_claves_exactas():
    resultado = _resultado_prueba()
    assert isinstance(resultado, dict)
    claves_paddle = set(
        ESTRUCTURA_CAPTURADA["resultado"]["elem"]["claves"])
    assert set(resultado.keys()) == claves_paddle
    assert type(resultado).__name__ == ESTRUCTURA_CAPTURADA["resultado"]["elem"]["tipo"]
    assert isinstance(resultado["vis_fonts"][0], Font)


def test_tipos_numericos_exactos_del_espejo():
    resultado = _resultado_prueba()
    assert resultado["rec_boxes"].dtype == np.int16
    assert resultado["rec_boxes"].shape == (3, 4)
    assert all(p.dtype == np.int16 and p.shape == (4, 2)
               for p in resultado["rec_polys"])
    assert len(resultado["dt_polys"]) == 4          # detección cruda: CON la dudosa
    assert all(isinstance(s, float) for s in resultado["rec_scores"])
    assert resultado["page_index"] is None
    assert resultado["doc_preprocessor_res"]["output_img"].shape == (420, 1400, 3)


# ------------------------- contrato de consumo -------------------------

def test_texto_de_resultado_contratos_rama_dict():
    """El consumidor literal típico obtiene las confiables en orden, sin dudosas."""
    texto = _texto_de_resultado([_resultado_prueba()])
    assert texto == "\n".join(LINEAS_SINTETICAS)
    assert "$$" not in texto


def test_indexado_clasico_paddle_2x():
    resultado = _resultado_prueba()
    item = resultado[0]                              # [caja, (texto, conf)]
    assert item[1][0] == LINEAS_SINTETICAS[0]
    assert isinstance(item[1][1], float)
    assert item[0] == [[70.0, 60.0], [690.0, 60.0],  # 4 vértices x,y horarios
                       [690.0, 105.0], [70.0, 105.0]]
    assert [it[1][0] for it in resultado[:]] == LINEAS_SINTETICAS
    assert len(resultado[:]) == 3                    # clásico: solo confiables
    assert resultado.get("rec_texts") == LINEAS_SINTETICAS  # dict sigue intacto


def test_rec_texts_espeja_politica_de_texto_de_legere():
    """``\\n``.join(rec_texts) == política de Legere (confiables en orden de lectura)."""
    from legereocr.api import _texto_pagina

    pagina = _pagina_canonica()
    resultado = _resultado_de_pagina(pagina, None, None, None, _perfil_prueba())
    assert "\n".join(resultado["rec_texts"]) == _texto_pagina(pagina)


def test_pagina_sin_lineas_conserva_la_forma():
    pagina = Pagina(indice=0, ancho=10, alto=10, lineas=[],
                    transformacion=Transformacion(), origen_texto="ocr",
                    diagnostico={"n_dudosas": 0})
    resultado = _resultado_de_pagina(pagina, None, None, None, _perfil_prueba())
    assert resultado["rec_texts"] == []
    assert resultado["rec_boxes"].shape == (0, 4)
    assert resultado["rec_boxes"].dtype == np.int16
    assert resultado[:] == []
    assert _texto_de_resultado([resultado]) == ""


# ------------------------------- kwargs de paddle -------------------------------

def test_kwargs_exactos_de_contratos(caplog):
    """La instanciación LITERAL funciona y mapea los modelos."""
    with caplog.at_level(logging.INFO, logger="legereocr.compat.paddle"):
        ocr = PaddleOCR(
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="latin_PP-OCRv5_mobile_rec",
            enable_mkldnn=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
    assert ocr.legere.perfil.det_modelo == "det_mobile"
    assert ocr.legere.perfil.rec_modelo == "rec_latin"
    avisos = "\n".join(r.getMessage() for r in caplog.records)
    assert "enable_mkldnn" in avisos                 # ignorado con warning
    assert "use_doc_unwarping" in avisos
    assert "orientación" in avisos                   # diferencia informada


def test_kwargs_mapea_det_server_y_umbral():
    ocr = PaddleOCR(text_detection_model_name="PP-OCRv5_server_det",
                    text_rec_score_thresh=0.3, cpu_threads=2, rec_batch_num=4)
    assert ocr.legere.perfil.det_modelo == "det_server"
    assert ocr.legere.perfil.umbral_confianza == 0.3
    assert ocr.legere.perfil.intra_op == 2
    assert ocr.legere.perfil.rec_batch == 4


def test_kwarg_desconocido_no_revienta(caplog):
    with caplog.at_level(logging.WARNING, logger="legereocr.compat.paddle"):
        PaddleOCR(turbo_warp=9000)                   # jamás TypeError
    assert any("no reconocidos" in r.getMessage() for r in caplog.records)


def test_lang_latina_silenciosa_y_no_soportada_avisa(caplog):
    with caplog.at_level(logging.WARNING, logger="legereocr.compat.paddle"):
        ocr = PaddleOCR(lang="es")
    assert not caplog.records
    assert ocr._legere.perfil.rec_modelo == "rec_latin" and ocr._legere.idioma is None
    with caplog.at_level(logging.WARNING, logger="legereocr.compat.paddle"):
        PaddleOCR(lang="kn")                          # canarés: Legere no trae su reconocedor
    assert any("lang" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("lang, rec", [("ch", "rec_v6_medium_cjk"), ("chinese_cht", "rec_v6_medium_cjk"),
                                       ("japan", "rec_v6_medium_cjk"), ("korean", "rec_korean"),
                                       ("ru", "rec_eslav"), ("ar", "rec_arabic"), ("cyrillic", "rec_cyrillic"),
                                       ("devanagari", "rec_devanagari"), ("latin", "rec_latin")])
def test_lang_de_paddle_llega_al_reconocedor_de_legere(lang, rec, caplog):
    with caplog.at_level(logging.WARNING, logger="legereocr.compat.paddle"):
        ocr = PaddleOCR(lang=lang)
    assert ocr._legere.perfil.rec_modelo == rec
    assert not caplog.records


def test_override_legere_pasa_al_perfil():
    ocr = PaddleOCR(legere_perfil="minimo", legere_workers=1)
    assert ocr.legere.perfil.nombre == "minimo"
    assert ocr.legere.perfil.workers == 1


def test_sin_modelos_falla_claro(tmp_path):
    """Sin ONNX descargados predict lanza ModelosFaltantesError (no '' silencioso)."""
    ruta = _imagen_sintetica(tmp_path)
    ocr = PaddleOCR(legere_modelos_dir=tmp_path / "vacio", legere_perfil="minimo",
                    legere_workers=1)
    with pytest.raises(ModelosFaltantesError):
        ocr.predict(str(ruta))


# ------------------------------ e2e con modelos ------------------------------

@pytest.fixture(scope="module")
def adaptador_real():
    return PaddleOCR(
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="latin_PP-OCRv5_mobile_rec",
        enable_mkldnn=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        legere_modelos_dir=MODELOS, legere_perfil="minimo", legere_workers=1,
    )


@pytest.mark.slow
@requiere_modelos
def test_predict_real_estructura_y_texto(adaptador_real, tmp_path):
    """predict real sobre imagen sintética: misma forma que paddle y texto leído."""
    ruta = _imagen_sintetica(tmp_path)
    res = adaptador_real.predict(str(ruta))

    assert isinstance(res, list) and len(res) == 1
    esperada = vista_comparable(ESTRUCTURA_CAPTURADA["resultado"])
    assert vista_comparable(describir(list(res))) == esperada

    pagina = res[0]
    assert pagina["input_path"] == str(ruta)
    assert pagina["page_index"] is None
    texto = _texto_de_resultado(res)                 # consumidor literal típico
    assert "202600000926" in texto
    assert "ACTA DE INICIO" in texto.upper()
    # rec_* paralelos y clásico coherente con el dict
    assert len(pagina["rec_texts"]) == len(pagina["rec_scores"])
    assert len(pagina["rec_texts"]) == len(pagina["rec_polys"])
    assert pagina["rec_boxes"].shape == (len(pagina["rec_texts"]), 4)
    assert [it[1][0] for it in pagina[:]] == pagina["rec_texts"]


@pytest.mark.slow
@requiere_modelos
def test_ocr_alias_y_entradas_lista_y_ndarray(adaptador_real, tmp_path):
    import cv2

    ruta = _imagen_sintetica(tmp_path)
    res_ocr = adaptador_real.ocr(str(ruta))
    assert "202600000926" in _texto_de_resultado(res_ocr)

    res_lista = adaptador_real.predict([str(ruta)])
    assert len(res_lista) == 1

    imagen = cv2.imdecode(np.fromfile(str(ruta), dtype=np.uint8),
                          cv2.IMREAD_COLOR)          # BGR, vía unicode-safe
    res_array = adaptador_real.predict(imagen)
    assert len(res_array) == 1
    assert res_array[0]["input_path"] is None        # entrada en memoria
    assert "202600000926" in _texto_de_resultado(res_array)

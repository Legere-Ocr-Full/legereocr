"""Adaptador drop-in de PaddleOCR 3.x sobre el motor Legere (sin paddlepaddle).

GUÍA DE MIGRACIÓN desde PaddleOCR — 3 líneas:

1. Cambiar ``from paddleocr import PaddleOCR`` por
   ``from legereocr.compat.paddle import PaddleOCR`` — el resto del código
   (kwargs, ``predict(ruta)``, ``page.get("rec_texts")``) queda IGUAL.
2. Kwargs sin equivalente se IGNORAN con un warning consolidado
   (``enable_mkldnn``, ``use_doc_unwarping``, ``device``, umbrales DB crudos,
   rutas de modelos paddle, …); los mapeables se traducen al ``Perfil`` de
   Legere (modelos mobile/server y latin, ``text_rec_score_thresh`` →
   ``umbral_confianza``, ``cpu_threads`` → ``intra_op``, …).
3. Diferencias de comportamiento (a favor): orden de lectura MEJOR (XY-cut con
   valle X consistente, no top-to-bottom crudo), las líneas DUDOSAS (confianza
   < ``umbral_confianza``, 0.5 por defecto) se EXCLUYEN de
   ``rec_texts``/``rec_scores``/``rec_boxes`` (paddle las incluye y ensucian el
   regex aguas abajo), y la orientación de página + volteo 180° de línea se
   verifica SIEMPRE (no se desactiva con ``use_doc_orientation_classify=False``).

Formas de resultado (fidelidad verificada contra el PaddleOCR real 3.6.0 en
``tests/datos/estructura_paddle_predict.json``):

* ``predict(ruta)`` y ``ocr(ruta)`` devuelven ``list[OCRResult]`` — un
  resultado por página. ``OCRResult`` HEREDA de ``dict`` con las MISMAS claves
  del original (``rec_texts``, ``rec_scores``, ``rec_polys``, ``rec_boxes``,
  ``dt_polys``, ``doc_preprocessor_res.output_img``, ``model_settings``,
  ``text_det_params``, …) y, además, soporta el indexado CLÁSICO de
  PaddleOCR 2.x: ``resultado[0][i]`` → ``[caja_4x2, (texto, confianza)]``
  (``item[1][0]`` = texto). Ambos estilos de consumo funcionan a la vez.
* ``rec_texts`` llega en ORDEN DE LECTURA y solo con las líneas confiables
  (política única de Legere: ``"\\n".join(rec_texts)`` == ``Legere.texto`` de
  esa página). ``dt_polys`` sí trae TODAS las cajas detectadas (incl. dudosas),
  como en paddle detección-cruda vs reconocimiento-filtrado.
* Entradas: ruta ``str``/``Path`` (imagen o PDF — en PDF, ``page_index`` lleva
  el índice 0-based como en paddle), ``np.ndarray`` BGR (``input_path`` =
  ``None``) o lista de las anteriores (resultados concatenados).
* Igual que paddle, cada resultado carga ``output_img`` (la imagen corregida
  sobre la que viven las cajas): para PDFs grandes preferir ``legereocr.Legere``
  directo, que es streaming.

Sin modelos ONNX descargados, ``predict`` lanza ``ModelosFaltantesError`` con
la instrucción de descarga (paddle descarga solo; nosotros fallamos claro).
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import numpy as np

from legereocr import ingesta
from legereocr.api import DET_LADO_TECHO, Legere
from legereocr.motores.deteccion import RATIO_UNCLIP, UMBRAL_BINARIO, UMBRAL_CAJA
from legereocr.perfiles import _dir_modelos_defecto
from legereocr.post import lineas_confiables
from legereocr.tipos import Pagina

_log = logging.getLogger("legereocr.compat.paddle")

# --- Tablas de traducción de kwargs --------------------------------------------------

# Nombres de modelo paddle → clave del registro de Legere (motores.descarga).
_MODELOS_DET = {
    "PP-OCRv5_mobile_det": "det_mobile",
    "PP-OCRv5_server_det": "det_server",
}
_MODELOS_REC = {
    "latin_PP-OCRv5_mobile_rec": "rec_latin",
}

# Lenguas de escritura latina que cubre nuestro reconocedor (latin_PP-OCRv5:
# 47 lenguas; lista no exhaustiva — lo no listado solo produce un warning).
_LANGS_LATINAS = {
    "latin", "la", "es", "spanish", "en", "english", "pt", "fr", "it", "de",
    "german", "ca", "nl", "ro", "gl", "eu", "oc", "id", "ms", "sw", "tl",
    "hr", "cs", "pl", "sk", "sl", "sq", "da", "sv", "no", "fi", "et", "lt",
    "lv", "tr", "az", "vi", "mi", "qu",
}

# ``lang`` de PaddleOCR cuyo código no es el de Legere: los de escritura no latina van por ``idioma=`` (así entra
# también el camino CJK del preprocesado); las familias genéricas, por su reconocedor.
_LANG_A_IDIOMA = {"ch": "zh", "chinese_cht": "zh-tw", "japan": "ja", "korean": "ko"}
_LANG_A_REC = {"arabic": "rec_arabic", "cyrillic": "rec_cyrillic", "devanagari": "rec_devanagari",
               "eslav": "rec_eslav"}

# kwarg de paddle → (campo del Perfil de Legere, conversión).
_MAPEO_PERFIL = {
    "text_det_limit_side_len": ("det_limite_lado", int),
    "det_limit_side_len": ("det_limite_lado", int),
    "text_det_box_thresh": ("det_umbral_caja", float),
    "det_db_box_thresh": ("det_umbral_caja", float),
    "det_db_score_mode": ("det_score_modo", str),
    "text_det_score_mode": ("det_score_modo", str),
    "text_rec_score_thresh": ("umbral_confianza", float),
    "drop_score": ("umbral_confianza", float),
    "text_recognition_batch_size": ("rec_batch", int),
    "rec_batch_num": ("rec_batch", int),
    "cpu_threads": ("intra_op", int),
}

# kwargs de orientación: en Legere la orientación de página y el volteo 180°
# de línea están SIEMPRE activos y verificados contra el reconocedor (no hay
# palanca para apagarlos; nunca se voltea a ciegas). Se aceptan
# sin error; pedir False solo produce una línea informativa.
_KWARGS_ORIENTACION = ("use_doc_orientation_classify", "use_textline_orientation",
                       "use_angle_cls", "cls")

# Lista EXPLÍCITA de kwargs de paddle conocidos y SIN equivalente en Legere:
# se aceptan y se ignoran con warning consolidado (el adaptador jamás revienta
# por un kwarg de paddle). Lo que no esté ni aquí ni en los mapeos se reporta
# como "no reconocido" (también ignorado).
_KWARGS_IGNORADOS = frozenset({
    # backend/dispositivo (Legere corre sobre ONNX Runtime CPU)
    "enable_mkldnn", "mkldnn_cache_capacity", "device", "use_gpu", "gpu_mem",
    "gpu_id", "use_tensorrt", "precision", "min_subgraph_size", "enable_hpi",
    "use_onnx", "use_mp", "total_process_num", "process_id", "show_log",
    "use_xpu", "use_npu", "benchmark", "paddlex_config",
    # sub-pipelines de paddle que Legere no replica
    "use_doc_unwarping", "return_word_box",
    # rutas/nombres de modelos del ecosistema paddle (los nuestros son ONNX
    # verificados por sha256 en modelos/; ver legereocr.motores.descarga)
    "det_model_dir", "rec_model_dir", "cls_model_dir",
    "text_detection_model_dir", "text_recognition_model_dir",
    "doc_orientation_classify_model_name", "doc_orientation_classify_model_dir",
    "doc_unwarping_model_name", "doc_unwarping_model_dir",
    "textline_orientation_model_name", "textline_orientation_model_dir",
    "textline_orientation_batch_size", "text_detection_batch_size",
    "ocr_version",
    # umbrales DB crudos / formas de entrada (la detección adaptativa de
    # Legere — DPI mínimo, score "slow", tiling con fusión de junta — ya
    # cubre lo que estos perillas intentaban arreglar a mano)
    "det_db_thresh", "text_det_thresh", "det_db_unclip_ratio",
    "text_det_unclip_ratio", "det_limit_type", "text_det_limit_type",
    "text_det_max_side_limit", "text_det_input_shape", "use_dilation",
    # reconocedor
    "max_text_length", "rec_image_shape", "rec_char_dict_path",
    "use_space_char", "text_rec_input_shape", "vis_font_path",
})


class Font:
    """Espejo estructural del ``Font`` de paddlex en ``vis_fonts`` (solo visualización).

    El resultado real de PaddleOCR 3.x arrastra un objeto de fuente por línea
    para sus utilidades de dibujo; ningún consumidor de texto lo usa. Este
    marcador conserva la clave y el tipo (``type(x).__name__ == "Font"``) sin
    cargar fuentes de verdad.
    """

    __slots__ = ()


class OCRResult(dict):
    """Resultado por página: dict espejo de PaddleOCR 3.x + indexado clásico 2.x.

    * Como ``dict`` (``isinstance(page, dict)`` es ``True``): mismas claves que
      el ``OCRResult`` real — ``page.get("rec_texts")`` etc.
    * Con índice entero o slice: ``page[i]`` → ``[caja_4x2, (texto, conf)]``
      (la forma clásica ``item[1][0]`` de PaddleOCR 2.x). La lista clásica solo
      contiene las líneas CONFIABLES, igual que ``rec_texts``.
    """

    def __init__(self, datos: dict, items_clasicos: list):
        super().__init__(datos)
        self._clasico = list(items_clasicos)

    def __getitem__(self, clave):
        if isinstance(clave, (int, slice)):
            return self._clasico[clave]
        return super().__getitem__(clave)


def _poly_int16(caja: tuple[float, float, float, float]) -> np.ndarray:
    """Caja x0,y0,x1,y1 → polígono 4x2 int16 (orden horario, como paddle)."""
    x0, y0, x1, y1 = caja
    poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    return np.clip(np.round(poly), -32768, 32767).astype(np.int16)


def _resultado_de_pagina(pagina: Pagina, imagen_corregida: np.ndarray | None,
                         input_path: str | None, page_index: int | None,
                         perfil) -> OCRResult:
    """Construye el ``OCRResult`` espejo desde una ``Pagina`` canónica de Legere.

    ``rec_*`` llevan SOLO las líneas confiables en orden de lectura (política
    única de la librería: ``post.lineas_confiables``); ``dt_polys`` lleva TODAS
    las cajas detectadas (confiables + dudosas), como la detección cruda de
    paddle. ``output_img`` es la imagen corregida exacta sobre la que viven
    las cajas (para páginas de texto nativo, sin imagen, un marcador 1x1).
    """
    confiables = lineas_confiables(pagina)
    if imagen_corregida is None:
        imagen_corregida = np.full((1, 1, 3), 255, dtype=np.uint8)
    if confiables:
        rec_boxes = np.clip(np.round(np.array(
            [linea.caja for linea in confiables], dtype=np.float64)),
            -32768, 32767).astype(np.int16)
    else:
        rec_boxes = np.zeros((0, 4), dtype=np.int16)
    datos = {
        "input_path": input_path,
        "page_index": page_index,
        "doc_preprocessor_res": {"output_img": imagen_corregida},
        "dt_polys": [_poly_int16(linea.caja) for linea in pagina.lineas],
        "model_settings": {
            # Comportamiento REAL de Legere, no eco de los kwargs: el
            # preprocesado condicional y la verificación de volteo de línea
            # corren siempre.
            "use_doc_preprocessor": True,
            "use_textline_orientation": True,
        },
        "text_det_params": {
            "limit_side_len": int(perfil.det_limite_lado),
            "limit_type": "min",             # det_limite_lado es un PISO
            "thresh": float(UMBRAL_BINARIO),
            "max_side_limit": int(DET_LADO_TECHO),
            "box_thresh": float(perfil.det_umbral_caja or UMBRAL_CAJA),
            "unclip_ratio": float(RATIO_UNCLIP),
        },
        "text_type": "general",
        "text_rec_score_thresh": float(perfil.umbral_confianza),
        "return_word_box": False,
        "rec_texts": [linea.texto for linea in confiables],
        "rec_scores": [float(linea.confianza) for linea in confiables],
        "rec_polys": [_poly_int16(linea.caja) for linea in confiables],
        "vis_fonts": [Font() for _ in confiables],
        # -1 = sin ángulo reportado (el volteo verificado de Legere decide por
        # confianza del reconocedor, no expone ángulo por línea).
        "textline_orientation_angles": [-1 for _ in confiables],
        "rec_boxes": rec_boxes,
    }
    clasico = [
        [[[float(linea.caja[0]), float(linea.caja[1])],
          [float(linea.caja[2]), float(linea.caja[1])],
          [float(linea.caja[2]), float(linea.caja[3])],
          [float(linea.caja[0]), float(linea.caja[3])]],
         (linea.texto, float(linea.confianza))]
        for linea in confiables
    ]
    return OCRResult(datos, clasico)


class PaddleOCR:
    """Reemplazo de ``paddleocr.PaddleOCR`` que corre Legere por debajo.

    Acepta los kwargs de PaddleOCR 2.x/3.x sin reventar jamás por uno
    desconocido: los mapeables se traducen al ``Perfil`` de Legere, el resto
    se ignora con warning (lista explícita ``_KWARGS_IGNORADOS``). Kwargs
    propios del adaptador (no-paddle): ``legere_perfil`` ("auto" por defecto),
    ``legere_modelos_dir`` (por defecto ``$LEGERE_MODELOS``, ``./modelos`` o
    junto al paquete) y cualquier ``legere_<campo>`` que pise un campo del
    perfil (p. ej. ``legere_workers=1``).

    El motor se construye aquí pero los modelos ONNX se cargan perezosamente
    en el primer ``predict`` que necesite OCR (mismo contrato que Legere).
    """

    def __init__(self, **kwargs):
        legere_perfil = kwargs.pop("legere_perfil", "auto")
        modelos_dir = kwargs.pop("legere_modelos_dir", None)
        overrides = {clave[len("legere_"):]: kwargs.pop(clave)
                     for clave in [k for k in kwargs if k.startswith("legere_")]}
        overrides.update(self._traducir_kwargs(kwargs))
        if modelos_dir is None:
            modelos_dir = _dir_modelos_defecto()
        self._legere = Legere(perfil=legere_perfil, modelos_dir=modelos_dir,
                              **overrides)
        _log.info("compat.paddle listo: perfil=%s det=%s rec=%s umbral=%.2f",
                  self._legere.perfil.nombre, self._legere.perfil.det_modelo,
                  self._legere.perfil.rec_modelo,
                  self._legere.perfil.umbral_confianza)

    # ------------------------------ kwargs paddle ------------------------------

    def _traducir_kwargs(self, kwargs: dict) -> dict:
        """kwargs de paddle → overrides del ``Perfil``; lo demás, warning."""
        overrides: dict = {}
        ignorados: list[str] = []
        desconocidos: list[str] = []
        sin_efecto_orientacion: list[str] = []

        det = kwargs.pop("text_detection_model_name", None)
        if det is not None:
            if det in _MODELOS_DET:
                overrides["det_modelo"] = _MODELOS_DET[det]
            else:
                _log.warning("compat.paddle: detector %r sin equivalente; se usa "
                             "el del perfil (%s)", det, sorted(_MODELOS_DET))
        rec = kwargs.pop("text_recognition_model_name", None)
        if rec is not None:
            if rec in _MODELOS_REC:
                overrides["rec_modelo"] = _MODELOS_REC[rec]
            else:
                _log.warning("compat.paddle: reconocedor %r sin equivalente; se "
                             "usa rec_latin (latin_PP-OCRv5_mobile_rec)", rec)
                overrides["rec_modelo"] = "rec_latin"
        lang = kwargs.pop("lang", None)
        if lang is not None and rec is None:
            from legereocr.perfiles import IDIOMAS
            codigo = str(lang).lower()
            idioma = _LANG_A_IDIOMA.get(codigo, codigo)
            if codigo in _LANG_A_REC:
                overrides["rec_modelo"] = _LANG_A_REC[codigo]
            elif idioma in IDIOMAS and IDIOMAS[idioma] != "rec_latin":
                overrides["idioma"] = idioma
            elif codigo not in _LANGS_LATINAS and IDIOMAS.get(idioma) != "rec_latin":
                _log.warning("compat.paddle: lang=%r sin reconocedor en Legere; se usa latin_PP-OCRv5 "
                             "(cubre es/en/pt/fr/...)", lang)
            # Los latinos siguen con rec_latin, el reconocedor de todos los perfiles (sin tocar ``idioma``).

        for clave, (campo, convertir) in _MAPEO_PERFIL.items():
            if clave in kwargs:
                valor = kwargs.pop(clave)
                try:
                    convertido = convertir(valor)
                    if isinstance(convertido, float) and not np.isfinite(convertido):
                        raise ValueError("no finito")
                    overrides[campo] = convertido
                except (TypeError, ValueError):
                    _log.warning("compat.paddle: %s=%r inválido; se ignora",
                                 clave, valor)

        for clave in _KWARGS_ORIENTACION:
            if clave in kwargs:
                valor = kwargs.pop(clave)
                if not valor:
                    sin_efecto_orientacion.append(f"{clave}={valor!r}")
        for clave in list(kwargs):
            valor = kwargs.pop(clave)
            destino = ignorados if clave in _KWARGS_IGNORADOS else desconocidos
            destino.append(f"{clave}={valor!r}")

        if sin_efecto_orientacion:
            _log.info("compat.paddle: la orientación de página y el volteo 180° "
                      "de línea van SIEMPRE verificados en Legere (no se "
                      "desactivan): %s sin efecto",
                      ", ".join(sin_efecto_orientacion))
        if ignorados:
            _log.warning("compat.paddle: kwargs de paddle sin equivalente en "
                         "Legere, ignorados: %s", ", ".join(sorted(ignorados)))
        if desconocidos:
            _log.warning("compat.paddle: kwargs no reconocidos, ignorados: %s",
                         ", ".join(sorted(desconocidos)))
        return overrides

    # -------------------------------- API paddle --------------------------------

    @property
    def legere(self) -> Legere:
        """Motor Legere subyacente (para overrides o consumo del Documento canónico)."""
        return self._legere

    def predict(self, entrada, **kwargs) -> list[OCRResult]:
        """OCR de ``entrada`` → un ``OCRResult`` por página (espejo PaddleOCR 3.x).

        ``entrada``: ruta ``str``/``Path`` (imagen o PDF), ``np.ndarray`` BGR o
        lista de las anteriores. Los kwargs por llamada de paddle se ignoran
        con warning (la configuración vive en el constructor / el ``Perfil``).
        """
        if kwargs:
            _log.warning("compat.paddle: kwargs de predict() ignorados: %s",
                         ", ".join(f"{k}={v!r}" for k, v in sorted(kwargs.items())))
        return self._predecir(entrada)

    def ocr(self, entrada, *args, **kwargs) -> list[OCRResult]:
        """Alias clásico de ``predict`` (PaddleOCR 2.x ``ocr(img, cls=...)``).

        Devuelve los MISMOS resultados duales: ``resultado[0]`` funciona como
        dict 3.x (``rec_texts``) y como lista 2.x (``resultado[0][i][1][0]``).
        """
        if args:
            _log.warning("compat.paddle: argumentos posicionales de ocr() "
                         "ignorados: %r", args)
        if kwargs:
            _log.warning("compat.paddle: kwargs de ocr() ignorados: %s",
                         ", ".join(f"{k}={v!r}" for k, v in sorted(kwargs.items())))
        return self._predecir(entrada)

    # -------------------------------- interno --------------------------------

    def _predecir(self, entrada) -> list[OCRResult]:
        if isinstance(entrada, (list, tuple)):
            resultados: list[OCRResult] = []
            for elemento in entrada:
                resultados.extend(self._predecir(elemento))
            return resultados
        if isinstance(entrada, np.ndarray):
            return self._predecir_array(entrada)
        return self._predecir_ruta(Path(entrada), str(entrada))

    def _predecir_array(self, imagen: np.ndarray) -> list[OCRResult]:
        """ndarray BGR → archivo temporal PNG (cv2 unicode-safe) → pipeline.

        Como en paddle, ``input_path`` queda ``None`` para entradas en memoria.
        """
        import cv2

        if imagen.ndim not in (2, 3) or imagen.size == 0:
            raise ValueError(f"compat.paddle: el ndarray de entrada está vacío o tiene forma inválida "
                             f"{imagen.shape} (se espera alto x ancho [x canales])")
        # OpenCV 5 ya no falla con bool ni con canales raros (los convierte en silencio): se validan aquí.
        invalida = imagen.dtype == np.bool_ or (imagen.ndim == 3 and imagen.shape[2] not in (1, 3, 4))
        try:
            ok, datos = (False, None) if invalida else cv2.imencode(".png", imagen)
        except cv2.error:                      # bool, canales != 1/3/4...: el mismo ValueError documentado
            ok, datos = False, None
        if not ok:
            raise ValueError("compat.paddle: no se pudo codificar el ndarray "
                             "de entrada como PNG (¿imagen BGR uint8 válida?)")
        descriptor, tmp = tempfile.mkstemp(suffix=".png", prefix="legere_compat_")
        os.close(descriptor)
        try:
            datos.tofile(tmp)
            return self._predecir_ruta(Path(tmp), None)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass

    def _predecir_ruta(self, ruta: Path, input_path: str | None) -> list[OCRResult]:
        """Pipeline real página a página, conservando la imagen corregida.

        Usa ``Legere._procesar_pagina(..., devolver_imagen=True)`` (contrato
        interno estable, el mismo del harness de benchmark): es la ÚNICA forma
        de obtener la imagen exacta sobre la que viven las cajas sin recalcular
        geometría por fuera de la ``Transformacion``.
        """
        pares = [self._legere._procesar_pagina(cruda, devolver_imagen=True)
                 for cruda in ingesta.iterar_paginas(ruta)]
        es_pdf = ruta.suffix.lower() == ".pdf"
        multipagina = len(pares) > 1
        return [
            _resultado_de_pagina(
                pagina, imagen, input_path,
                pagina.indice if (es_pdf or multipagina) else None,
                self._legere.perfil)
            for pagina, imagen in pares
        ]

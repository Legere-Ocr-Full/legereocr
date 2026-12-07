"""Registro de modelos ONNX con mirrors de descarga, verificación de integridad y manifest.

Cada modelo tiene una lista de espejos (mirrors) que se intentan en orden; la descarga
es atómica (archivo temporal + ``os.replace``) y solo se materializa tras pasar TODA la
verificación: tamaño mínimo, SHA-256 del espejo (si lo declara), **SHA-256 a nivel de
modelo contra los hashes fijados en código** (``Modelo.sha256_conocidos`` — gate de
cadena de suministro: el binario se rechaza y se borra si no coincide, da igual el
espejo) y carga real con ``onnxruntime.InferenceSession``. Tras descargar, ``escribir_manifest`` deja en
``modelos/manifest.json`` los hashes, shapes y resultados de una inferencia de prueba,
y ``asegurar_charset_latin`` materializa el alfabeto del reconocedor en
``modelos/rec_latin_charset.txt`` (imprescindible para decodificar CTC).

Uso directo:
    .venv\\Scripts\\python.exe -m legereocr.motores.descarga [clave ...]
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

_CABECERAS = {"User-Agent": "legereocr/0.1 (descarga de modelos ONNX)"}
_CHUNK = 1 << 20                 # 1 MiB por lectura
_TIMEOUT_SOCKET = 30.0           # corta conexiones colgadas, no descargas lentas
_PROGRESO_CADA = 10 * (1 << 20)  # informar cada 10 MiB
_FACTOR_TOPE = 1.5               # una descarga se corta en bytes_esperados × 1.5
_MAX_TEXTO = 4 << 20             # tope de los diccionarios/yml de charset (los reales < 200 KiB)
_EDAD_PARCIAL_S = 24 * 3600      # un temporal de descarga más viejo es de un proceso que murió

# Caracteres que el charset del reconocedor DEBE traer para español.
# Si falta alguno de estos, el modelo no puede decodificar texto español: error grave.
_ESPANOL_OBLIGATORIO = "áéíóúñÁÉÍÓÚÑüÜ¿¡"


class ErrorDescarga(RuntimeError):
    """Fallo definitivo al descargar o verificar un modelo (todos los espejos agotados)."""


class ModeloAlteradoError(ErrorDescarga):
    """El ONNX en disco no coincide con ningún SHA-256 fijado en código: no se carga.

    Lo lanza ``motores.sesiones.verificar_modelo`` al CREAR la sesión (no solo al
    descargar): cubre un modelo sustituido en ``modelos/``, el zip del release
    descomprimido a mano y las variantes ``*_int8.onnx``.
    """


@dataclass(frozen=True)
class Espejo:
    """URL de descarga con su SHA-256 esperado (None si la fuente no publica hash)."""

    url: str
    sha256: str | None = None


@dataclass(frozen=True)
class Modelo:
    """Entrada del registro: artefacto ONNX con sus espejos y metadatos de verificación."""

    nombre: str                  # nombre canónico del artefacto
    archivo: str                 # nombre de archivo local bajo el directorio destino
    bytes_esperados: int         # tamaño del artefacto primario (la verificación exige >= 90 %)
    espejos: tuple[Espejo, ...]  # se intentan en orden
    rol: str                     # deteccion | reconocimiento | orientacion_linea | orientacion_pagina | layout | tabla_estructura
    opcional: bool = False       # si True, su fallo no es bloqueante para el pipeline
    # SHA-256 ACEPTADOS del artefacto, fijados en el CÓDIGO (no tomados del archivo
    # descargado). Es la línea de defensa de cadena de suministro: tras bajar, el
    # binario DEBE estar en este conjunto o se rechaza, da igual de qué espejo venga
    # ni qué hash declare ese espejo (un mirror comprometido podría declarar el suyo).
    # Es un CONJUNTO porque un mismo modelo lógico tiene conversiones ONNX legítimas
    # byte-distintas según la fuente (ModelScope vs oar-ocr vs HuggingFace); todas las
    # de confianza se enumeran aquí. Vacío = no hay hash conocido publicado para ningún
    # espejo (solo entonces la verificación recae en tamaño + carga real con ORT).
    sha256_conocidos: frozenset[str] = frozenset()
    # Reconocedores multilingües oficiales: el ONNX NO embebe el diccionario CTC; vive en
    # el ``inference.yml`` del mismo commit. ``charset_yml_url`` + su SHA-256 fijado en
    # código; de él se deriva ``<clave>_charset.txt`` cuyo SHA-256 también se fija
    # (``charset_sha256``) y se re-verifica al cargar.
    charset_yml_url: str | None = None
    charset_yml_sha256: str | None = None
    charset_sha256: str | None = None
    # Reconocedores multilingües que se usan SOLO para leer latín: ``"latin"`` restringe la
    # salida CTC a los caracteres de ``rec_latin_charset.txt`` (selección de columnas + renormalizado
    # en ``Reconocedor``; el ONNX no se toca). Vacío = charset completo del modelo.
    charset_filtro: str = ""


_SHA_CHARSET_LATIN = "3c0a8a79b612653c25f765271714f71281e4e955962c153e272b7b8c1d2b13ff"

# SHA-256 oficiales tomados de python/rapidocr/default_models.yaml (repo RapidAI/RapidOCR)
# y de los OIDs LFS del espejo HuggingFace monkt/paddleocr-onnx. Los espejos de oar-ocr
# (GitHub releases) son conversiones equivalentes sin hash publicado: con ellos la
# verificación se apoya en el tamaño y en la carga real con onnxruntime.
_HF_DOCLAYOUTV3 = ("https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_onnx/resolve/"
                   "46bbdf188bb0a772c08aed74882ce7e51a8f1ea6/")
_HF_DOCLAYOUT_L = ("https://huggingface.co/PaddlePaddle/PP-DocLayout_plus-L_onnx/resolve/"
                   "feb74619326f634e0e883218598096a3733ad9f7/")
_HF_UVDOC = ("https://huggingface.co/PaddlePaddle/UVDoc_onnx/resolve/"
             "3bcf535371727d11e783101f79a504c68848aae3/")
_HF_SLANEXT_WIRED = ("https://huggingface.co/PaddlePaddle/SLANeXt_wired_onnx/resolve/"
                     "04356de883011f433f83e5098793f3a501a9af6e/")
_HF_SLANEXT_WIRELESS = ("https://huggingface.co/PaddlePaddle/SLANeXt_wireless_onnx/resolve/"
                        "9207aaed01d1bbb0743af384bac5b0bd35869ba3/")
_HF_CELDAS_WIRED = ("https://huggingface.co/PaddlePaddle/RT-DETR-L_wired_table_cell_det_onnx/resolve/"
                    "b2c0720b5fe6f1c0dd40f8a7993a3f28e04252f8/")
_HF_CELDAS_WIRELESS = ("https://huggingface.co/PaddlePaddle/RT-DETR-L_wireless_table_cell_det_onnx/resolve/"
                       "94c021be206064f0136ef1383fbd4b68b168fa61/")
_HF_TABLE_CLS = ("https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_table_cls_onnx/resolve/"
                 "605f623b09f67a562bae77e781d5d5266f14905a/")
_MS_RESOLVE = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.8.0/"
_MS_API = ("https://modelscope.cn/api/v1/models/RapidAI/RapidOCR/repo"
           "?Revision=v3.8.0&FilePath=")
_OAR = "https://github.com/GreatV/oar-ocr/releases/download/v0.3.0/"
# Modelos de tablas (módulo legereocr.tablas): SLANet-plus desde el catálogo
# oficial de RapidTable (SHA-256 de rapid_table/default_models.yaml, repo
# RapidAI/RapidTable). El espejo oar-ocr publica un "slanet_plus.onnx" byte-
# idéntico en tamaño a su "slanet.onnx" (7 782 138 B ambos) — demasiado
# sospechoso de ser otra conversión u otro modelo, y SLANet vs SLANet-plus
# difieren en la convención de bboxes: NO se usa como espejo.
_MS_TABLA_RESOLVE = "https://www.modelscope.cn/models/RapidAI/RapidTable/resolve/v2.0.0/"
_MS_TABLA_API = ("https://modelscope.cn/api/v1/models/RapidAI/RapidTable/repo"
                 "?Revision=v2.0.0&FilePath=")

# PP-OCRv6 medium det: ONNX oficial en HuggingFace (repo PaddlePaddle/PP-OCRv6_medium_det_onnx),
# fijado al commit medido; SHA-256 = OID LFS publicado.
_HF_V6_DET = ("https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx/resolve/"
              "61323801669c338b7891481ec7bac61ce31b576a/")
_SHA_V6_MEDIUM_DET = "eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1"
_HF_V6 = "https://huggingface.co/PaddlePaddle/PP-OCRv6_{}_{}_onnx/resolve/{}/"
_SHA_V6_SMALL_DET = "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e"
_SHA_V6_TINY_DET = "193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8"

# Reconocedores multilingües PP-OCRv5 mobile (ONNX oficial, organización PaddlePaddle en
# HuggingFace, licencia apache-2.0 declarada en cada model card), fijados al commit medido.
# (clave, prefijo del repo, commit, bytes, sha256 del onnx (OID LFS), sha256 del yml,
#  sha256 del charset derivado). Cada charset trae N entradas y el modelo N+2 clases CTC.
_HF_REC = "https://huggingface.co/PaddlePaddle/{}_PP-OCRv5_mobile_rec_onnx/resolve/{}/"
_REC_MULTI = (
    ("rec_korean", "korean", "5c6f574b8e2230adf4287b33e736d71b9fabd28e", 13_418_787,
     "92f0b7785e64fc9090106a241cf4c1eb97472824558272751b88a2a4476d3a08",
     "f757fa1c40e99edcf27e9cce879b93eb2a51fa46f5ef39095689b8c37dd75998",
     "a88071c68c01707489baa79ebe0405b7beb5cca229f4fc94cc3ef992328802d7"),
    ("rec_eslav", "eslav", "9a32171fc5718746875e1a261818884517975013", 7_887_627,
     "b3018ef2b09a0250b6e0c8e871c927098363e5fd4df890cc68e8358eb0aaf1bd",
     "025039bac23eb4a308efcefa4d58eab3af440767815c6ba6938468bf6353ee5a",
     "3e95f1581557162870cacdba5af91a4c6be2890710d395b0c3c7578e7ee5e6eb"),
    ("rec_cyrillic", "cyrillic", "2cef88145434beb8afa9dd82d77d799eb1ad7b29", 8_048_799,
     "5371ee1ddaa7983cc62d0818d99e982b6804638c85e4f960d59a574094e172e5",
     "5c76cc91fa98410178a09f498db10050d0ec1634a660053d3005ab7be581f501",
     "db40aa52ceb112055be80c694afdf655d5d2c4f7873704524cc16a447ca913ba"),
    ("rec_arabic", "arabic", "14aaedcd75825982689ecf5cd64ab33ee083215a", 7_998_947,
     "799113ebf267fbe742deb99eb36e8d42c9ddc5291ceacf92add41b4d52a59110",
     "21368419e6c016c31db55d316d59e11c128e1913e6e6fe10287084710043d3a6",
     "7f92f7dbb9b75a4787a83bfb4f6d14a8ab515525130c9d40a9036f61cf6999e9"),
    ("rec_devanagari", "devanagari", "251aec19e36739540d35e2cc943f6aa7503b98e5", 7_912_311,
     "cb789212ce96c69d3e74728ae4309d179281d68cb3945d0616b67cafab41c986",
     "9bd172dd26440c8ce94d1cde5d5baea6aefdc7cf3c5c8492e0beedef656d4e54",
     "09c7440bfc5477e5c41052304b6b185aff8c4a5e8b2b4c23c1c706f6fe1ee9fc"),
    ("rec_th", "th", "1d4adbbafb1034a2fd6618498575b81ea7b69f69", 7_891_015,
     "27618be66018f8598ac0a526a593f9f1cebf794e7eded93428e8fb016e537f5f",
     "f6ba7fefc38ca1ff398ddafa75d67d16e0b3757c4e6c833adffee98a981766c9",
     "57f5406f94bb6688fb7077f7be65f08bbd71cecf48c01ea26c522cb5c4836b7a"),
    ("rec_el", "el", "8152b89d2ee0e1d4c92decab75fe75e5e3d836b6", 7_808_735,
     "2acf17fcaea2bc81b878e311e6263b8885f48bb03796f75f9f30ed3242bbaa6d",
     "17d85b2fe2d2f24cd4ab07bcbc33e0c126859b956ced36e281dc65e2d0c1f0bf",
     "31defc62c0c3ad3674a82da6192226a2ba98ef4ff014a7045cb88d59f9c3de31"),
    ("rec_ta", "ta", "0db89798af0d5218fad9ea7ace0557526e9077f1", 7_885_691,
     "c6d2b682d2a0ea4cb1fccdba295976f93fd439964d16cdc666cadef531accbee",
     "88a28f5a1bb30cabe38a0985cb5e6619fa4f0c7c78e57a08274674228c5219a6",
     "85b541352ae18dc6ba6d47152d8bf8adff6b0266e605d2eef2990c1bf466117b"),
    ("rec_te", "te", "f1197c83430241c58c64b0952b3a80366d04eeba", 7_898_759,
     "8238bfc46d4cffe720ed6706e3842802467343497428693ff2bfb4e6b3caa36b",
     "acebbe53f1831bf28ddfed75aedf58225d7aa5d09100c1d5a9140a2a53b137ce",
     "42f83f5d3fdb50778e4fa5b66c58d99a59ab7792151c5e74f34b8ffd7b61c9d6"),
)

REGISTRO: dict[str, Modelo] = {
    "det_mobile": Modelo(
        nombre="ch_PP-OCRv5_det_mobile",
        archivo="ch_PP-OCRv5_det_mobile.onnx",
        bytes_esperados=4_819_576,
        espejos=(
            Espejo(_MS_RESOLVE + "onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx",
                   "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae"),
            Espejo(_MS_API + "onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx",
                   "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae"),
            Espejo(_OAR + "pp-ocrv5_mobile_det.onnx"),
        ),
        rol="deteccion",
        sha256_conocidos=frozenset({
            "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
        }),
    ),
    "det_server": Modelo(
        nombre="ch_PP-OCRv5_det_server",
        archivo="ch_PP-OCRv5_det_server.onnx",
        bytes_esperados=88_118_768,
        espejos=(
            Espejo(_MS_RESOLVE + "onnx/PP-OCRv5/det/ch_PP-OCRv5_det_server.onnx",
                   "0f8846b1d4bba223a2a2f9d9b44022fbc22cc019051a602b41a7fda9667e4cad"),
            Espejo(_MS_API + "onnx/PP-OCRv5/det/ch_PP-OCRv5_det_server.onnx",
                   "0f8846b1d4bba223a2a2f9d9b44022fbc22cc019051a602b41a7fda9667e4cad"),
            Espejo("https://huggingface.co/monkt/paddleocr-onnx/resolve/main/detection/v5/det.onnx",
                   "61824840edf6e74581898930b8091b1b2318f4b2705a2e8a40ad3de7ac480133"),
            Espejo(_OAR + "pp-ocrv5_server_det.onnx"),
        ),
        rol="deteccion",
        opcional=True,  # escalada y det_modelo="det_server"; 88 MB — su fallo no bloquea el pipeline base
        sha256_conocidos=frozenset({
            "0f8846b1d4bba223a2a2f9d9b44022fbc22cc019051a602b41a7fda9667e4cad",  # ModelScope
            "61824840edf6e74581898930b8091b1b2318f4b2705a2e8a40ad3de7ac480133",  # HuggingFace (conversión equivalente)
        }),
    ),
    "det_v6_medium": Modelo(
        nombre="PP-OCRv6_medium_det",
        archivo="PP-OCRv6_medium_det.onnx",
        bytes_esperados=62_032_837,
        # ONNX oficial de PaddlePaddle (licencia apache-2.0 declarada en la model card,
        # arXiv 2606.13108), fijado al commit de la revisión medida. Umbrales DB propios
        # (0.2 / 0.45 / unclip 1.4, inference.yml oficial): ver deteccion.PARAMETROS_DET.
        espejos=(
            Espejo(_HF_V6_DET + "inference.onnx", _SHA_V6_MEDIUM_DET),
        ),
        rol="deteccion",
        opcional=True,  # opt-in (det_modelo='det_v6_medium'); no es default de ningún perfil
        sha256_conocidos=frozenset({_SHA_V6_MEDIUM_DET}),
    ),
    "det_v6_small": Modelo(
        nombre="PP-OCRv6_small_det",
        archivo="PP-OCRv6_small_det.onnx",
        bytes_esperados=9_880_512,
        espejos=(Espejo(_HF_V6.format("small", "det", "28fe5895c24fd108c19eb3e8479f4ab385fbfc62")
                        + "inference.onnx", _SHA_V6_SMALL_DET),),
        rol="deteccion",
        opcional=True,  # catálogo (det_modelo='det_v6_small'); no es default de ningún perfil
        sha256_conocidos=frozenset({_SHA_V6_SMALL_DET}),
    ),
    "det_v6_tiny": Modelo(
        nombre="PP-OCRv6_tiny_det",
        archivo="PP-OCRv6_tiny_det.onnx",
        bytes_esperados=1_780_590,
        espejos=(Espejo(_HF_V6.format("tiny", "det", "2ba1506c0380b8f0b03dd142459aac66d4421f6c")
                        + "inference.onnx", _SHA_V6_TINY_DET),),
        rol="deteccion",
        # default de todos los perfiles (oct-2026), con espejo único: si falta, el pipeline
        # usa det_mobile con aviso (api._respaldo_detector); sí entra en la descarga por defecto
        opcional=True,
        sha256_conocidos=frozenset({_SHA_V6_TINY_DET}),
    ),
    "rec_latin": Modelo(
        nombre="latin_PP-OCRv5_rec_mobile",
        archivo="latin_PP-OCRv5_rec_mobile.onnx",
        bytes_esperados=7_904_513,
        espejos=(
            Espejo(_MS_RESOLVE + "onnx/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile.onnx",
                   "b20bd37c168a570f583afbc8cd7925603890efbcdc000a59e22c269d160b5f5a"),
            Espejo(_MS_API + "onnx/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile.onnx",
                   "b20bd37c168a570f583afbc8cd7925603890efbcdc000a59e22c269d160b5f5a"),
            Espejo("https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/latin/rec.onnx",
                   "614ffc2d6d3902d360fad7f1b0dd455ee45e877069d14c4e51a99dc4ef144409"),
            Espejo(_OAR + "latin_pp-ocrv5_mobile_rec.onnx"),
        ),
        rol="reconocimiento",
        sha256_conocidos=frozenset({
            "b20bd37c168a570f583afbc8cd7925603890efbcdc000a59e22c269d160b5f5a",  # ModelScope
            "614ffc2d6d3902d360fad7f1b0dd455ee45e877069d14c4e51a99dc4ef144409",  # HuggingFace (conversión equivalente)
        }),
        # Charset derivado de los metadatos del ONNX de ModelScope (502 entradas). La
        # conversión de HF no lo embebe y usa el diccionario fijado de _ESPEJOS_DICT_LATIN,
        # byte-idéntico. Sin este hash, intercambiar dos líneas del .txt falsifica cifras.
        charset_sha256=_SHA_CHARSET_LATIN,
    ),
    "ori_linea": Modelo(
        nombre="ch_PP-LCNet_x0_25_textline_ori_cls_mobile",
        archivo="ch_PP-LCNet_x0_25_textline_ori.onnx",
        bytes_esperados=1_018_508,
        espejos=(
            Espejo(_MS_RESOLVE + "onnx/PP-OCRv5/cls/ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx",
                   "54379ae5174d026780215fc748a7f31910dee36818e63d49e17dc598ecc82df7"),
            Espejo(_MS_API + "onnx/PP-OCRv5/cls/ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx",
                   "54379ae5174d026780215fc748a7f31910dee36818e63d49e17dc598ecc82df7"),
            Espejo(_OAR + "pp-lcnet_x0_25_textline_ori.onnx"),
        ),
        rol="orientacion_linea",
        sha256_conocidos=frozenset({
            "54379ae5174d026780215fc748a7f31910dee36818e63d49e17dc598ecc82df7",
        }),
    ),
    "ori_pagina": Modelo(
        nombre="PP-LCNet_x1_0_doc_ori",
        archivo="PP-LCNet_x1_0_doc_ori.onnx",
        bytes_esperados=6_784_410,
        espejos=(
            Espejo("https://huggingface.co/monkt/paddleocr-onnx/resolve/main/"
                   "preprocessing/doc-orientation/PP-LCNet_x1_0_doc_ori.onnx",
                   "f5516822af9262711e197ff224a8a9d884f8046a6321b762e34f8cbf082c45ef"),
            Espejo(_OAR + "pp-lcnet_x1_0_doc_ori.onnx"),
        ),
        rol="orientacion_pagina",
        sha256_conocidos=frozenset({
            "f5516822af9262711e197ff224a8a9d884f8046a6321b762e34f8cbf082c45ef",
        }),
    ),
    # --- Módulo de tablas (legereocr.tablas) ---
    "layout_s": Modelo(
        nombre="PP-DocLayout-S",
        archivo="pp_doclayout_s.onnx",
        bytes_esperados=4_914_918,
        espejos=(
            # Conversión ONNX de oar-ocr (GitHub releases, sin hash publicado:
            # la verificación se apoya en tamaño + carga real). Es la única
            # fuente ONNX pública de PP-DocLayout-S a jun-2026.
            Espejo(_OAR + "pp-doclayout-s.onnx"),
        ),
        rol="layout",
        opcional=True,  # solo lo usa legereocr.tablas; su fallo no bloquea el OCR
        # oar-ocr no publica hash; este digest es el del artefacto que verificamos
        # localmente (carga ONNX OK + cell-F1 del benchmark de tablas) y fijamos en
        # código para que una conversión troyanizada del mismo release sea rechazada.
        sha256_conocidos=frozenset({
            "c2336493a0a13cd9b9b457ca68aea370b327c362a4a7da4917c2bba96029bceb",
        }),
    ),
    "layout_v3": Modelo(
        nombre="PP-DocLayoutV3",
        archivo="pp_doclayoutv3.onnx",
        bytes_esperados=130_502_049,
        espejos=(
            # ONNX oficial de PaddlePaddle (Apache-2.0), commit fijado. El sha256 es el
            # OID LFS publicado por Hugging Face y se fija además en código.
            Espejo(_HF_DOCLAYOUTV3 + "inference.onnx",
                   "45bf71750b00739a41fc209f132eb104a4d6b5bb29483c9078164d8b87cf28ba"),
        ),
        rol="layout_orden",
        opcional=True,  # orden de lectura por red: sin él se usa la heurística
        sha256_conocidos=frozenset({
            "45bf71750b00739a41fc209f132eb104a4d6b5bb29483c9078164d8b87cf28ba",
        }),
    ),
    "layout_l": Modelo(
        nombre="PP-DocLayout_plus-L",
        archivo="pp_doclayout_plus_l.onnx",
        bytes_esperados=129_736_329,
        espejos=(
            # ONNX oficial de PaddlePaddle (Apache-2.0), commit fijado; sha256 = OID LFS de Hugging Face.
            Espejo(_HF_DOCLAYOUT_L + "inference.onnx",
                   "77afb2caa74dd13240d087d2eced91d7fcd2caebd16006a0a66162fc8707ff0e"),
        ),
        rol="layout",
        opcional=True,  # detector de región de tablas alternativo (LEGERE_TABLAS_LAYOUT=l|s+l)
        sha256_conocidos=frozenset({
            "77afb2caa74dd13240d087d2eced91d7fcd2caebd16006a0a66162fc8707ff0e",
        }),
    ),
    "uvdoc": Modelo(
        nombre="UVDoc",
        archivo="uvdoc.onnx",
        bytes_esperados=31_684_150,
        espejos=(
            # ONNX oficial de PaddlePaddle (Apache-2.0), commit fijado; sha256 = OID LFS de
            # Hugging Face, fijado además en código y verificado otra vez al cargar (pre/foto.py).
            Espejo(_HF_UVDOC + "inference.onnx",
                   "54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6"),
        ),
        rol="foto_alabeo",
        opcional=True,  # preprocesado de fotos de celular; sin él la foto no se endereza
        sha256_conocidos=frozenset({
            "54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6",
        }),
    ),
    "tabla_slanet": Modelo(
        nombre="SLANet-plus",
        archivo="slanet_plus.onnx",
        bytes_esperados=7_758_305,
        espejos=(
            Espejo(_MS_TABLA_RESOLVE + "slanet-plus.onnx",
                   "d57a942af6a2f57d6a4a0372573c696a2379bf5857c45e2ac69993f3b334514b"),
            Espejo(_MS_TABLA_API + "slanet-plus.onnx",
                   "d57a942af6a2f57d6a4a0372573c696a2379bf5857c45e2ac69993f3b334514b"),
        ),
        rol="tabla_estructura",
        opcional=True,  # solo lo usa legereocr.tablas; su fallo no bloquea el OCR
        sha256_conocidos=frozenset({
            "d57a942af6a2f57d6a4a0372573c696a2379bf5857c45e2ac69993f3b334514b",
        }),
    ),
    # Estructura de tabla XL y clasificador (opt-in, medidos en benchmark/tablas/RESULTADOS-EXTERNOS.md):
    # ONNX oficiales de PaddlePaddle (apache-2.0 en cada model card), commit fijado; sha256 = OID LFS.
    "tabla_slanext_wired": Modelo(
        nombre="SLANeXt_wired",
        archivo="slanext_wired.onnx",
        bytes_esperados=367_743_373,
        espejos=(
            Espejo(_HF_SLANEXT_WIRED + "inference.onnx",
                   "0a6e063b56e35a434eb6669eb2342113c6bd76a6ce5acaa0331f370c9e00732f"),
        ),
        rol="tabla_estructura_xl",
        opcional=True,  # 368 MB: segunda opinion de la estructura en tablas dudosas (LEGERE_TABLAS_ESTRUCTURA)
        sha256_conocidos=frozenset({
            "0a6e063b56e35a434eb6669eb2342113c6bd76a6ce5acaa0331f370c9e00732f",
        }),
    ),
    "tabla_slanext_wireless": Modelo(
        nombre="SLANeXt_wireless",
        archivo="slanext_wireless.onnx",
        bytes_esperados=367_743_373,
        espejos=(
            Espejo(_HF_SLANEXT_WIRELESS + "inference.onnx",
                   "5c79ee87cce6712f8f640394decce72157bd1df13c9bccf86d071bd07a6e9f97"),
        ),
        rol="tabla_estructura_xl",
        opcional=True,
        sha256_conocidos=frozenset({
            "5c79ee87cce6712f8f640394decce72157bd1df13c9bccf86d071bd07a6e9f97",
        }),
    ),
    "tabla_celdas_wired": Modelo(
        nombre="RT-DETR-L_wired_table_cell_det",
        archivo="tabla_celdas_wired.onnx",
        bytes_esperados=129_353_461,
        espejos=(
            Espejo(_HF_CELDAS_WIRED + "inference.onnx",
                   "bf5490020512a31f43813d90feadae9526a2c3474ffe807571f2c23594f5958f"),
        ),
        rol="layout",
        opcional=True,
        sha256_conocidos=frozenset({
            "bf5490020512a31f43813d90feadae9526a2c3474ffe807571f2c23594f5958f",
        }),
    ),
    "tabla_celdas_wireless": Modelo(
        nombre="RT-DETR-L_wireless_table_cell_det",
        archivo="tabla_celdas_wireless.onnx",
        bytes_esperados=129_353_461,
        espejos=(
            Espejo(_HF_CELDAS_WIRELESS + "inference.onnx",
                   "47515940ec5c37156e09aa9acb20c4e7e22456cad6ce49473661f1762fb46a78"),
        ),
        rol="layout",
        opcional=True,
        sha256_conocidos=frozenset({
            "47515940ec5c37156e09aa9acb20c4e7e22456cad6ce49473661f1762fb46a78",
        }),
    ),
    "tabla_clasificador": Modelo(
        nombre="PP-LCNet_x1_0_table_cls",
        archivo="table_cls.onnx",
        bytes_esperados=6_777_817,
        espejos=(
            Espejo(_HF_TABLE_CLS + "inference.onnx",
                   "f8e4cb1b58a29bebd36852edcb238b53e0acefa75116a8a4db443f13dbc72b0b"),
        ),
        rol="orientacion_pagina",   # entrada 224x224, salida de 2 clases (wired / wireless)
        opcional=True,
        sha256_conocidos=frozenset({
            "f8e4cb1b58a29bebd36852edcb238b53e0acefa75116a8a4db443f13dbc72b0b",
        }),
    ),
}

for _clave, _pref, _commit, _bytes, _sha_onnx, _sha_yml, _sha_cs in _REC_MULTI:
    _base = _HF_REC.format(_pref, _commit)
    REGISTRO[_clave] = Modelo(
        nombre=f"{_pref}_PP-OCRv5_rec_mobile",
        archivo=f"{_pref}_PP-OCRv5_rec_mobile.onnx",
        bytes_esperados=_bytes,
        espejos=(Espejo(_base + "inference.onnx", _sha_onnx),),
        rol="reconocimiento",
        opcional=True,  # opt-in por idioma=; el español y los latinos no los necesitan
        sha256_conocidos=frozenset({_sha_onnx}),
        charset_yml_url=_base + "inference.yml",
        charset_yml_sha256=_sha_yml,
        charset_sha256=_sha_cs,
    )

# Reconocedor LATINO ampliado: el ONNX oficial actual del repo PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx
# (836 entradas, 8.04 MB) NO es el que lleva ``rec_latin`` (espejo ModelScope de RapidOCR, 502 entradas,
# 7.9 MB): trae ~330 letras más (vietnamita parcial, letones, lituanas, maltés, turcas...). Se mantiene
# aparte para no alterar el camino por defecto. Medición: benchmark/idiomas/RESULTADOS-idiomas-oct20.md.
_LATIN_EXT_COMMIT = "89d3a50e2c27e2e7cceeab0e944c25c807d5db4f"
_LATIN_EXT_ONNX = "7888113072263cb471b93f66dd5e2ad70548dc526fa1ace760d0d973dd121498"
_base_ext = _HF_REC.format("latin", _LATIN_EXT_COMMIT)
REGISTRO["rec_latin_ext"] = Modelo(
    nombre="latin_ext_PP-OCRv5_rec_mobile",
    archivo="latin_ext_PP-OCRv5_rec_mobile.onnx",
    bytes_esperados=8_042_023,
    espejos=(Espejo(_base_ext + "inference.onnx", _LATIN_EXT_ONNX),),
    rol="reconocimiento",
    opcional=True,
    sha256_conocidos=frozenset({_LATIN_EXT_ONNX}),
    charset_yml_url=_base_ext + "inference.yml",
    charset_yml_sha256="0bbe984570f597af3638e50bdf2e8276f3ab26a61966096538b3b0d1849f5c84",
    charset_sha256="ccbcc45730b3fbbd9050c5bc74db6a99067141ef1035e3d14889a84a6b9b1aff",
)

# Reconocedor oficial PP-OCRv5 de chino simplificado/tradicional, japonés e inglés (un solo
# diccionario de 18 383 entradas; mismo repo-commit para ``zh``, ``zh-tw`` y ``ja``). Dos
# tamaños: mobile (16.5 MB) y server (84.5 MB). Repo ``PaddlePaddle/PP-OCRv5_<tam>_rec_onnx``.
_HF_REC_ZH = "https://huggingface.co/PaddlePaddle/PP-OCRv5_{}_rec_onnx/resolve/{}/"
_SHA_CHARSET_ZH = "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b"
for _clave, _tam, _commit, _bytes, _sha_onnx, _sha_yml in (
    ("rec_zh", "mobile", "ed152b8b495f84de93cda5709d768548a9127622", 16_534_782,
     "da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092",
     "5dfeb2777f6d0db8177d8128a8acfcf6e6276dc4ac73ea3bf0dc06d6a5e85d8e"),
    ("rec_zh_server", "server", "b70df217f4fd99d14f970bad092cebe7d74cc4d1", 84_503_027,
     "d9dc333c9c7b042c6dffb8e33d72b6f65c9c1d463d0a3c2f78174fea55e94752",
     "2c719dba044c4e2228aef8ff92f5f575394d75d24c16de096a33b7cfd902f66d"),
):
    _base = _HF_REC_ZH.format(_tam, _commit)
    REGISTRO[_clave] = Modelo(
        nombre=f"ch_PP-OCRv5_rec_{_tam}",
        archivo=f"ch_PP-OCRv5_rec_{_tam}.onnx",
        bytes_esperados=_bytes,
        espejos=(Espejo(_base + "inference.onnx", _sha_onnx),),
        rol="reconocimiento",
        opcional=True,  # opt-in por idioma= (zh, zh-tw, ja)
        sha256_conocidos=frozenset({_sha_onnx}),
        charset_yml_url=_base + "inference.yml",
        charset_yml_sha256=_sha_yml,
        charset_sha256=_SHA_CHARSET_ZH,
    )

# Catálogo de reconocedores PP-OCRv6 (tiny/small/medium) leyendo SOLO latín: el diccionario
# de 6 904 / 18 708 entradas se restringe al de ``rec_latin`` (``charset_filtro="latin"``).
# ONNX oficial de PaddlePaddle en HuggingFace (apache-2.0 declarada en cada model card),
# commit fijado; sha256 del ONNX = OID LFS publicado.
# (clave, tamaño, commit, bytes, sha256 onnx, sha256 yml, sha256 del charset derivado)
for _clave, _tam, _commit, _bytes, _sha_onnx, _sha_yml, _sha_cs in (
    ("rec_v6_tiny", "tiny", "2612ab37152ae0a677521bae4e1e3d4fb4cf7c30", 4_462_639,
     "9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6",
     "66170210bad538e83fff3c4a3867e547d6bf20b50d64b20347c4b913f3034ea1",
     "c5cbe34ef40c29c4df07ed012bf96569cb69a2d2a01a07027e9f13cb832bd9cd"),
    ("rec_v6_small", "small", "b8f84f0b80c529de40b4fbb3544b84fa7233a513", 21_159_378,
     "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
     "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1",
     "b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d"),
    ("rec_v6_medium", "medium", "50c7eacafc52fa7bcf4194e8cd08e46f8558504b", 76_554_979,
     "9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba",
     "991b700facf5b50a7de193468207d5f4255b538dde0d312ae3b7c7a9b6873129",
     "b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d"),
):
    _base = _HF_V6.format(_tam, "rec", _commit)
    REGISTRO[_clave] = Modelo(
        nombre=f"PP-OCRv6_{_tam}_rec",
        archivo=f"PP-OCRv6_{_tam}_rec.onnx",
        bytes_esperados=_bytes,
        espejos=(Espejo(_base + "inference.onnx", _sha_onnx),),
        rol="reconocimiento",
        opcional=True,  # catálogo (rec_modelo=...); no es default de ningún perfil
        sha256_conocidos=frozenset({_sha_onnx}),
        charset_yml_url=_base + "inference.yml",
        charset_yml_sha256=_sha_yml,
        charset_sha256=_sha_cs,
        charset_filtro="latin",
    )

# PP-OCRv6 medium con el charset COMPLETO (chino/japonés): mismo ONNX y charset que ``rec_v6_medium``, sin el
# filtro a latín. Es el reconocedor que usa PaddleOCR 3.x por defecto (medido en benchmark/idiomas/RESULTADOS-cjkrec-oct21.md).
_m6 = REGISTRO["rec_v6_medium"]
REGISTRO["rec_v6_medium_cjk"] = Modelo(
    nombre=_m6.nombre, archivo=_m6.archivo, bytes_esperados=_m6.bytes_esperados,
    espejos=_m6.espejos, rol="reconocimiento", opcional=True,
    sha256_conocidos=_m6.sha256_conocidos, charset_yml_url=_m6.charset_yml_url,
    charset_yml_sha256=_m6.charset_yml_sha256, charset_sha256=_m6.charset_sha256,
)

# PP-OCRv5 server (chino/japonés/inglés) como lector de latín: mismo ONNX y mismo commit que
# ``rec_zh_server`` (idioma=zh), pero con el charset restringido a latín.
_zh = REGISTRO["rec_zh_server"]
REGISTRO["rec_v5_server"] = Modelo(
    nombre=_zh.nombre, archivo=_zh.archivo, bytes_esperados=_zh.bytes_esperados,
    espejos=_zh.espejos, rol="reconocimiento", opcional=True,
    sha256_conocidos=_zh.sha256_conocidos, charset_yml_url=_zh.charset_yml_url,
    charset_yml_sha256=_zh.charset_yml_sha256, charset_sha256=_zh.charset_sha256,
    charset_filtro="latin",
)

# Variantes INT8 (opt-in ``LEGERE_INT8=1``): no tienen espejo público — se generan
# con la receta de cuantización y la del reconocedor viaja en modelos-v0.2.zip. Digest
# de los artefactos validados en la máquina de pruebas, fijado aquí para que la
# verificación AL CARGAR también las cubra. Re-cuantizar exige actualizar el hash.
SHA256_VARIANTES: dict[str, frozenset[str]] = {
    "latin_PP-OCRv5_rec_mobile_int8.onnx": frozenset({
        "24b66aea81227cd1d19ee85adf0b987ce91985f4518a87f1abbf331cdc9b05c5",
    }),
    "ch_PP-OCRv5_det_mobile_int8.onnx": frozenset({
        "3724a16bf1364d648af4ff2ca31a8275681a943b5bebd4900d09c68b6e325101",
    }),
    "tableformer_fast_encoder.onnx": frozenset({
        "1a0418754e689f23168768355de019f3ebd6e1654b8124fa04bc1a9e52e359e1",
    }),
    "tableformer_fast_paso.onnx": frozenset({
        "87f7e9a94326c468958e3b7d678df1773400b73ab2820a680e05b2a65f8de678",
    }),
    "tableformer_fast_bbox.onnx": frozenset({
        "7e95c03f466c92bd1d6dbe9bf92c3abfc3077b2c7c1bbeeb542b73cdb3cbcbe5",
    }),
    "tableformer_fast_paso_int8.onnx": frozenset({
        "81be6c41b155e617be3ee72162333e609a80ea12548bfec8600ea2a32b46fbfe",
    }),
}


def sha256_conocidos_de_archivo(nombre: str) -> frozenset[str] | None:
    """SHA-256 fijados en código para un archivo de modelo, buscado por su NOMBRE.

    Cubre los artefactos del registro y sus variantes INT8 (sin distinguir
    mayúsculas: en Windows es el mismo archivo). ``None`` = archivo sin
    referencia (modelo propio del usuario): no hay contra qué verificarlo.
    """
    clave = nombre.casefold()
    for modelo in REGISTRO.values():
        if modelo.archivo.casefold() == clave and modelo.sha256_conocidos:
            return modelo.sha256_conocidos
    for archivo, hashes in SHA256_VARIANTES.items():
        if archivo.casefold() == clave:
            return hashes
    return None

# Diccionario oficial del reconocedor latin v5 (respaldo si el ONNX no embebe el charset,
# como la conversión de HF). Fijado a COMMIT y verificado contra ``_SHA_CHARSET_LATIN``:
# el de la rama ``main`` (y el de oar-ocr v0.3.0) ya tiene 836 entradas y desordenaría
# los índices CTC del modelo de 502 clases.
_ESPEJOS_DICT_LATIN = (
    "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/"
    "0a8a6354f10388ecd601f9a86639dd3c44d95057/ppocr/utils/dict/ppocrv5_latin_dict.txt",
)

# Detectores del catálogo: se bajan solo por clave explícita (no en la descarga por defecto).
_SOLO_CATALOGO = frozenset({"det_v6_medium", "det_v6_small", "tabla_slanext_wired",
                            "tabla_slanext_wireless", "tabla_clasificador", "tabla_celdas_wired",
                            "tabla_celdas_wireless", "layout_l"})

# Alto/ancho de prueba por rol cuando el grafo declara dimensiones dinámicas.
_HW_POR_ROL = {
    "deteccion": (640, 640),
    "reconocimiento": (48, 320),
    "orientacion_linea": (80, 160),
    "orientacion_pagina": (224, 224),
    "layout_orden": (800, 800),     # PP-DocLayoutV3: Resize [800,800]
    "foto_alabeo": (488, 712),      # UVDoc: entrada dinámica NCHW
    "layout": (480, 480),           # PP-DocLayout-S: Resize [480,480] (inference.yml)
    "tabla_estructura": (488, 488),  # SLANet-plus: pad cuadrado a 488 (RapidTable)
    "tabla_estructura_xl": (512, 512),  # SLANeXt: pad cuadrado a 512
}


def ruta_modelo(clave: str, destino: str | Path = "modelos") -> Path:
    """Ruta local del modelo registrado bajo ``destino`` (exista o no el archivo)."""
    return Path(destino) / REGISTRO[clave].archivo


def _sha256_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while bloque := f.read(_CHUNK):
            h.update(bloque)
    return h.hexdigest()


def _sesion_onnx(fuente: Path | bytes):
    """Crea una InferenceSession CPU silenciosa; acepta ruta o bytes del modelo."""
    import onnxruntime as ort

    from .sesiones import _opciones_ligeras

    opciones = _opciones_ligeras(ort)   # sin arena: si no, retiene las activaciones del mayor tamaño visto
    modelo = str(fuente) if isinstance(fuente, Path) else fuente
    return ort.InferenceSession(modelo, sess_options=opciones,
                                providers=["CPUExecutionProvider"])


def _sesion_verificada(ruta: Path):
    """``(sesión, sha256)`` de ORT sobre los BYTES de ``ruta``, verificados ANTES de parsearlos.

    El archivo se lee una vez; si su nombre tiene SHA-256 fijado en el código y no casa,
    ``ModeloAlteradoError`` sin que el parser de onnxruntime lo toque. Un archivo sin
    referencia (modelo propio) se abre como antes.
    """
    ruta = Path(ruta)
    datos = ruta.read_bytes()
    sha = hashlib.sha256(datos).hexdigest()
    conocidos = sha256_conocidos_de_archivo(ruta.name)
    if conocidos is not None and sha not in conocidos:
        raise ModeloAlteradoError(
            f"{ruta.name}: SHA-256 {sha[:12]}... no coincide con los fijados en el código; "
            "no se abre (borre el archivo y vuelva a descargarlo)")
    return _sesion_onnx(datos), sha


def _temporal_junto_a(destino: Path) -> Path:
    """Temporal ÚNICO en la carpeta de ``destino`` (mismo volumen: ``os.replace`` atómico).

    Con un nombre fijo, dos procesos que bajaban el mismo modelo escribían el MISMO
    ``.parcial``: uno truncaba lo del otro, en Windows el renombre fallaba (WinError 32)
    y en POSIX se podía publicar un archivo a medio escribir.
    """
    fd, nombre = tempfile.mkstemp(prefix=f".{destino.name}.", suffix=".parcial",
                                  dir=destino.parent)
    os.close(fd)
    return Path(nombre)


def _borrar_temporal(tmp: Path) -> None:
    try:
        tmp.unlink(missing_ok=True)
    except OSError as exc:   # en uso por otro proceso: lo limpia una descarga posterior
        _decir(f"  no se pudo borrar el temporal {tmp.name} ({exc})", file=sys.stderr)


def _limpiar_parciales(destino: Path) -> None:
    """Borra temporales de ``destino`` de descargas cortadas (proceso muerto) de hace > 1 día."""
    limite = time.time() - _EDAD_PARCIAL_S
    patron = glob.escape(f".{destino.name}.") + "*.parcial"
    for viejo in [destino.with_name(destino.name + ".parcial"), *destino.parent.glob(patron)]:
        try:
            if viejo.stat().st_mtime < limite:
                viejo.unlink()
        except OSError:
            pass


def _publicar(tmp: Path, final: Path, valido) -> None:
    """``os.replace(tmp, final)``; si Windows lo impide porque otro proceso publica o lee el
    mismo archivo en ese instante, vale lo publicado SOLO si ``valido(final)`` lo confirma."""
    try:
        os.replace(tmp, final)
    except PermissionError:
        if final.is_file() and valido(final):
            return
        raise


def _exigir_https(url: str) -> None:
    """Rechaza cualquier URL que no sea HTTPS antes de abrirla.

    ``urllib.request.urlopen`` honra esquemas ``file:``/``ftp:``: si una entrada del
    registro (o un manifiesto/registro manipulado) apuntara a ``file:///etc/...`` la
    "descarga" leería un archivo local arbitrario. Todas las fuentes legítimas son
    HTTPS; exigirlo cierra ese vector (defensa en profundidad, también acalla B310).
    """
    if not url.lower().startswith("https://"):
        raise ErrorDescarga(f"esquema de URL no permitido (solo HTTPS): {url!r}")


class _RedireccionSoloHttps(urllib.request.HTTPRedirectHandler):
    """Sigue redirecciones solo hacia HTTPS (el manejador por defecto baja a http/ftp)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise ErrorDescarga(f"redirección a un esquema no permitido (solo HTTPS): "
                                f"{newurl!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_ABRIDOR = urllib.request.build_opener(_RedireccionSoloHttps)


def _abrir(url: str):
    """Abre ``url`` (solo HTTPS, también tras redirecciones) y devuelve la respuesta."""
    _exigir_https(url)
    peticion = urllib.request.Request(url, headers=_CABECERAS)
    return _ABRIDOR.open(peticion, timeout=_TIMEOUT_SOCKET)  # nosec B310


def _exigir_tamano_declarado(r, maximo: int, url: str) -> None:
    declarado = (getattr(r, "headers", None) or {}).get("Content-Length")
    if declarado and declarado.strip().isdigit() and int(declarado) > maximo:
        raise ErrorDescarga(f"{url}: el servidor declara {int(declarado)} bytes, más que "
                            f"el tope de {maximo}")


def _leer_acotado(r, maximo: int, url: str) -> bytes:
    """Cuerpo completo de ``r`` o ``ErrorDescarga`` si pasa de ``maximo`` bytes."""
    _exigir_tamano_declarado(r, maximo, url)
    crudo = r.read(maximo + 1)
    if len(crudo) > maximo:
        raise ErrorDescarga(f"{url}: respuesta mayor que el tope de {maximo} bytes")
    return crudo


def _tope_de_url(url: str) -> int:
    """Bytes máximos que se aceptan de ``url``: ``bytes_esperados × 1.5`` de su modelo.

    Una URL fuera del registro recibe el tope del modelo más grande.
    """
    esperados = [m.bytes_esperados for m in REGISTRO.values()
                 if any(e.url == url for e in m.espejos)]
    if not esperados:
        esperados = [m.bytes_esperados for m in REGISTRO.values()]
    return int(max(esperados) * _FACTOR_TOPE)


def _descargar_url(url: str, tmp: Path, maximo: int | None = None) -> str:
    """Baja ``url`` a ``tmp`` por chunks con hash incremental; devuelve el SHA-256.

    Corta en ``maximo`` bytes (por defecto ``_tope_de_url``): un espejo hostil no
    puede llenar el disco antes de que falle la verificación del hash.
    """
    maximo = _tope_de_url(url) if maximo is None else maximo
    h = hashlib.sha256()
    recibido = 0
    ultimo_aviso = 0
    try:
        with _abrir(url) as r, open(tmp, "wb") as f:
            _exigir_tamano_declarado(r, maximo, url)
            while bloque := r.read(_CHUNK):
                recibido += len(bloque)
                if recibido > maximo:
                    raise ErrorDescarga(f"{url}: la descarga pasa del tope de {maximo} "
                                        f"bytes, se corta")
                f.write(bloque)
                h.update(bloque)
                if recibido - ultimo_aviso >= _PROGRESO_CADA:
                    _decir(f"    ... {recibido / (1 << 20):.0f} MiB", flush=True)
                    ultimo_aviso = recibido
    except ErrorDescarga:
        tmp.unlink(missing_ok=True)
        raise
    return h.hexdigest()


def _verificar_bytes(modelo: Modelo, ruta: Path) -> None:
    """Tamaño mínimo + carga real con onnxruntime; lanza ErrorDescarga si no pasa."""
    reales = ruta.stat().st_size
    if reales < modelo.bytes_esperados * 0.9:
        raise ErrorDescarga(
            f"{modelo.nombre}: tamaño sospechoso ({reales} bytes, "
            f"esperados ~{modelo.bytes_esperados})")
    datos = ruta.read_bytes()
    # El hash fijado se exige sobre los MISMOS bytes que parsea ORT (no solo sobre el flujo).
    _verificar_hash_conocido(modelo, hashlib.sha256(datos).hexdigest())
    try:
        # Bytes en vez de ruta: así la verificación nunca deja un handle abierto
        # sobre el archivo (Windows bloquearía el rename/borrado posterior).
        _sesion_onnx(datos)
    except Exception as exc:  # ORT lanza varias clases según el tipo de corrupción
        raise ErrorDescarga(f"{modelo.nombre}: onnxruntime no pudo cargar el archivo "
                            f"({exc})") from exc


def _verificar_hash_conocido(modelo: Modelo, sha: str) -> None:
    """Exige que ``sha`` esté entre los SHA-256 fijados en código para el modelo.

    Defensa de cadena de suministro: si el registro conoce el/los hash(es) del
    artefacto, el binario descargado DEBE coincidir con uno de ellos, sin importar
    de qué espejo vino ni qué hash declare ese espejo. Si ``sha256_conocidos`` está
    vacío (no hay hash publicado para ninguna fuente) no hay nada que exigir aquí y
    la integridad recae en ``_verificar_bytes`` (tamaño + carga real con ORT).
    """
    if modelo.sha256_conocidos and sha not in modelo.sha256_conocidos:
        esperados = ", ".join(sorted(h[:12] + "..." for h in modelo.sha256_conocidos))
        raise ErrorDescarga(
            f"{modelo.nombre}: SHA-256 {sha[:12]}... NO está entre los hashes "
            f"conocidos del artefacto ({esperados}) — posible modelo manipulado, "
            f"se rechaza")


def _descargar_clave(clave: str, destino: str | Path = "modelos", *,
                     reintentos: int = 2, forzar: bool = False) -> tuple[Path, str | None]:
    """Descarga con espejos y reintentos. Devuelve (ruta, url usada | None si ya existía)."""
    modelo = REGISTRO[clave]
    carpeta = Path(destino)
    carpeta.mkdir(parents=True, exist_ok=True)
    final = carpeta / modelo.archivo

    if final.exists() and not forzar:
        try:
            # El hash del archivo YA en disco va ANTES de la carga con ORT: un modelo
            # sustituido (mismo nombre y tamaño) no llega al parser de onnxruntime.
            if modelo.sha256_conocidos:
                _verificar_hash_conocido(modelo, _sha256_archivo(final))
            _verificar_bytes(modelo, final)
            _decir(f"  [{clave}] ya presente y válido: {final}")
            return final, None
        except ErrorDescarga as exc:
            _decir(f"  [{clave}] archivo local inválido, se re-descarga ({exc})",
                  file=sys.stderr)

    _limpiar_parciales(final)
    errores: list[str] = []
    for espejo in modelo.espejos:
        for intento in range(1, reintentos + 1):
            tmp = _temporal_junto_a(final)
            try:
                _decir(f"  [{clave}] descargando ({espejo.url.split('/')[2]}, "
                      f"intento {intento}) ...", flush=True)
                sha = _descargar_url(espejo.url, tmp)
                if espejo.sha256 and sha != espejo.sha256:
                    raise ErrorDescarga(
                        f"SHA-256 no coincide (esperado {espejo.sha256[:12]}..., "
                        f"obtenido {sha[:12]}...)")
                # Verificación a NIVEL DE MODELO contra los hashes fijados en código:
                # atrapa un espejo sin hash declarado (oar-ocr/HF) que sirva un binario
                # manipulado y un espejo comprometido que mienta en su propio sha256.
                # El ``finally`` borra ``tmp`` si esto lanza (archivo manipulado fuera).
                _verificar_hash_conocido(modelo, sha)
                _verificar_bytes(modelo, tmp)
                # atómico: el destino solo aparece ya verificado
                _publicar(tmp, final, lambda f: _sha256_archivo(f) in modelo.sha256_conocidos)
                _decir(f"  [{clave}] OK -> {final} ({final.stat().st_size} bytes, "
                      f"sha256 {sha[:12]}...)")
                return final, espejo.url
            except ErrorDescarga as exc:
                # Contenido corrupto o manipulado: inútil reintentar el mismo espejo.
                errores.append(f"{espejo.url}: {exc}")
                _decir(f"  [{clave}] espejo descartado: {exc}", file=sys.stderr)
                break
            except Exception as exc:  # red caída, timeout, HTTP 4xx/5xx
                errores.append(f"{espejo.url} (intento {intento}): {exc}")
                _decir(f"  [{clave}] fallo de red: {exc}", file=sys.stderr)
                if intento < reintentos:
                    time.sleep(2 ** intento)
            finally:
                _borrar_temporal(tmp)
    raise ErrorDescarga(f"{clave}: agotados todos los espejos:\n  " + "\n  ".join(errores))


def descargar(clave: str, destino: str | Path = "modelos", *,
              reintentos: int = 2, forzar: bool = False) -> Path:
    """Descarga (o reutiliza) el modelo ``clave`` bajo ``destino`` y devuelve su ruta."""
    if clave not in REGISTRO:
        raise KeyError(f"Modelo desconocido: {clave!r}. Claves: {sorted(REGISTRO)}")
    ruta, _ = _descargar_clave(clave, destino, reintentos=reintentos, forzar=forzar)
    return ruta


_CANDADO_AUTO = threading.Lock()   # una sola descarga automática a la vez dentro del proceso
# Flujo de los avisos de la descarga en ESTE hilo (``None`` = stdout, como el CLI de descargas). La automática lo
# pone en stderr sin tocar ``sys.stdout``: ``redirect_stdout`` es global y mandaba a stderr lo que OTROS hilos
# escribían en stdout mientras duraba la descarga (respuestas de quien usa la librería, ``--json -``).
_SALIDA = threading.local()
# (carpeta absoluta, clave) -> (instante monotónico del fallo, motivo). Sin red, cada ``Legere()``, cada página que
# escala o cada petición con tablas repetía los espejos con sus timeouts; un fallo no se reintenta antes de esto.
_FALLOS: dict[tuple[str, str], tuple[float, str]] = {}
_ESPERA_TRAS_FALLO_S = 600.0


def _decir(*partes, **kw) -> None:
    """``print`` de la descarga: a ``file`` si se da; si no, al flujo de este hilo (stderr en la automática)."""
    if kw.get("file") is None:
        kw["file"] = getattr(_SALIDA, "flujo", None) or sys.stdout
    print(*partes, **kw)


def descarga_automatica() -> bool:
    """¿Se bajan solos los modelos que faltan? Sí, salvo ``LEGERE_DESCARGA=0`` (servidores sin internet)."""
    from legereocr import _entorno

    return _entorno.booleano("LEGERE_DESCARGA", True)


def faltan_modelos(claves, destino: str | Path) -> list[str]:
    """Claves de ``claves`` cuyo ONNX (o su charset, si el modelo lo lleva aparte) no está en ``destino``."""
    carpeta = Path(destino)
    faltan = []
    for clave in dict.fromkeys(claves):
        modelo = REGISTRO[clave]
        falta = not (carpeta / modelo.archivo).is_file()
        if not falta and (modelo.charset_yml_url or clave == "rec_latin"):
            falta = not (carpeta / nombre_charset(clave)).is_file()
        if falta:
            faltan.append(clave)
    return faltan


def asegurar_modelos(claves, destino: str | Path, *, para: str = "") -> list[str]:
    """Descarga a ``destino`` los modelos de ``claves`` que falten y devuelve las claves tocadas.

    Es la descarga automática de la primera vez: misma ruta que ``python -m legereocr.motores.descarga``
    (HTTPS, SHA-256 fijado en código, temporal + publicación atómica). No hace nada con ``LEGERE_DESCARGA=0``
    (devuelve ``[]``: quien llama lanza su error de modelos faltantes). Avisa por stderr qué baja, cuántos MB y
    adónde; lo que imprime la descarga va también a stderr para no ensuciar la salida del CLI. Un fallo (sin red,
    disco lleno, carpeta sin permiso, hash que no casa) sale como ``ErrorDescarga`` con mensaje legible y sin dejar
    archivos parciales. Con varios hilos, uno baja y los demás reutilizan lo publicado.
    """
    if not descarga_automatica():
        return []
    destino = Path(destino)
    carpeta = os.path.abspath(destino)
    with _CANDADO_AUTO:
        pendientes = faltan_modelos(claves, destino)   # dentro del candado: otro hilo pudo bajarlos ya
        if not pendientes:
            return []
        ahora = time.monotonic()
        for clave in pendientes:
            fallo = _FALLOS.get((carpeta, clave))
            if fallo is not None and ahora - fallo[0] < _ESPERA_TRAS_FALLO_S:
                raise ErrorDescarga(
                    f"No se pudo descargar {clave} a {destino} hace {ahora - fallo[0]:.0f} s ({fallo[1]}); no se "
                    f"reintenta hasta pasados {_ESPERA_TRAS_FALLO_S:.0f} s. Bájelo a mano (python -m "
                    f"legereocr.motores.descarga {clave}) o fije LEGERE_MODELOS con LEGERE_DESCARGA=0")
        mb = sum(REGISTRO[c].bytes_esperados for c in pendientes
                 if not (destino / REGISTRO[c].archivo).is_file()) / (1 << 20)
        _decir(f"legereocr: faltan modelos{(' para ' + para) if para else ''}: {', '.join(pendientes)} "
               f"(~{mb:.0f} MB). Se descargan a {destino} (solo la primera vez; LEGERE_DESCARGA=0 lo apaga).",
               file=sys.stderr, flush=True)
        previo = getattr(_SALIDA, "flujo", None)
        _SALIDA.flujo = sys.stderr
        clave = pendientes[0]
        try:
            for clave in pendientes:
                modelo = REGISTRO[clave]
                if not (destino / modelo.archivo).is_file():
                    _descargar_clave(clave, destino)
                if clave == "rec_latin":
                    asegurar_charset_latin(destino)
                elif modelo.charset_yml_url:
                    asegurar_charset_rec(clave, destino)
        except Exception as exc:
            ultima = str(exc).strip().splitlines()[-1] if str(exc).strip() else type(exc).__name__
            _FALLOS[(carpeta, clave)] = (time.monotonic(), ultima[:300])    # solo la que falló: las demás no se probaron
            raise ErrorDescarga(
                f"No se pudo descargar {', '.join(pendientes)} a {destino}: {ultima[:300]}. Compruebe la conexión "
                f"y el permiso de escritura, o bájelos a mano (python -m legereocr.motores.descarga) y fije "
                f"LEGERE_MODELOS con LEGERE_DESCARGA=0") from exc
        finally:
            _SALIDA.flujo = previo
        for clave in pendientes:
            _FALLOS.pop((carpeta, clave), None)
    return pendientes


# Opcionales que el pipeline por defecto usa cuando están en disco (la foto se endereza con uvdoc, el orden de
# lectura por columnas y el Markdown usan PP-DocLayoutV3, la lectura escalonada de páginas JPEG usa rec_v6_medium
# con el rec latino). Sin ellos el resultado difiere del de la carpeta completa, así que la primera vez se bajan.
OPCIONALES_OCR_DEFECTO = ("uvdoc", "layout_v3")
OPCIONAL_ESCALONADO = "rec_v6_medium"


def claves_opcionales_ocr(rec_modelo: str) -> tuple[str, ...]:
    """Opcionales del camino por defecto del OCR; el rec medium escalonado solo acompaña al rec latino."""
    return OPCIONALES_OCR_DEFECTO + ((OPCIONAL_ESCALONADO,) if rec_modelo == "rec_latin" else ())


def asegurar_opcionales_ocr(rec_modelo: str, destino: str | Path, *, para: str = "el OCR") -> list[str]:
    """Baja los opcionales del camino por defecto que falten; un fallo se avisa y NO tumba el OCR.

    Devuelve las claves que quedaron en disco tras la llamada (para saber si el resultado es el completo).
    """
    claves = claves_opcionales_ocr(rec_modelo)
    try:
        asegurar_modelos(claves, destino, para=para)
    except ErrorDescarga as exc:
        _decir(f"legereocr: aviso: no se pudieron bajar los modelos opcionales ({exc}); el resultado puede diferir "
              f"del de la carpeta completa (fotos sin enderezar, orden de lectura por heurística).",
              file=sys.stderr, flush=True)
    return [c for c in claves if not faltan_modelos([c], destino)]


CLAVES_MEJORA = ("det_v6_tiny", "rec_latin", "uvdoc")


def asegurar_para_mejora(destino: str | Path | None = None) -> list[str]:
    """Mejora de imagen sin OCR: baja (si faltan) los modelos de sus jueces y de UVDoc para que el resultado sea el
    mismo que con la carpeta completa. Un fallo se avisa por stderr y no tumba la mejora."""
    if destino is None:
        from legereocr.perfiles import resolver_dir_modelos
        destino = resolver_dir_modelos()
    try:
        return asegurar_modelos(CLAVES_MEJORA, destino, para="la mejora de imagen")
    except ErrorDescarga as exc:
        _decir(f"legereocr: aviso: no se pudieron bajar los modelos de la mejora ({exc}); el resultado puede diferir "
              f"del de la carpeta completa.", file=sys.stderr, flush=True)
        return []


def extraer_charset(ruta_onnx: str | Path) -> list[str] | None:
    """Charset embebido en los metadatos del ONNX (clave ``character`` en RapidOCR).

    Devuelve la lista de entradas en el orden CTC original, o None si no hay metadatos.
    """
    sesion, _ = _sesion_verificada(Path(ruta_onnx))
    meta = sesion.get_modelmeta().custom_metadata_map or {}
    for clave in ("character", "dictionary", "charset", "labels"):
        crudo = meta.get(clave)
        if crudo and crudo.strip():
            entradas = crudo.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            if entradas and entradas[-1] == "":  # solo el salto de línea final
                entradas.pop()
            return entradas
    return None


def _leer_charset(ruta: Path) -> list[str]:
    """Lee un charset una-entrada-por-línea SIN strip (el espacio es una entrada legítima)."""
    entradas = ruta.read_text(encoding="utf-8").split("\n")
    if entradas and entradas[-1] == "":
        entradas.pop()
    return entradas


def validar_charset_espanol(entradas: list[str]) -> list[str]:
    """Caracteres españoles obligatorios que faltan en el charset (vacío = correcto)."""
    presentes = set(entradas)
    return [c for c in _ESPANOL_OBLIGATORIO if c not in presentes]


def _escribir_charset_verificado(clave: str, salida: Path, entradas: list[str]) -> None:
    """Escribe el charset vía temporal y lo publica solo si casa con el SHA-256 fijado."""
    salida.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temporal_junto_a(salida)
    try:
        tmp.write_text("\n".join(entradas) + "\n", encoding="utf-8", newline="\n")
        verificar_charset(clave, tmp)

        def valido(f: Path) -> bool:
            try:
                verificar_charset(clave, f)
                return True
            except ModeloAlteradoError:
                return False

        _publicar(tmp, salida, valido)
    finally:
        _borrar_temporal(tmp)


def asegurar_charset_latin(destino: str | Path = "modelos") -> tuple[Path, str]:
    """Materializa ``rec_latin_charset.txt`` y devuelve (ruta, fuente).

    Prioridad: charset embebido en los metadatos del ONNX rec_latin descargado
    (única fuente 100 % fiel a los índices CTC del artefacto); si no existe,
    diccionario oficial ``ppocrv5_latin_dict.txt`` fijado a commit. Las dos fuentes
    se verifican contra ``charset_sha256`` antes de publicar el archivo.
    """
    carpeta = Path(destino)
    salida = carpeta / nombre_charset("rec_latin")
    onnx_rec = ruta_modelo("rec_latin", destino)

    if onnx_rec.exists():
        # El hash del ONNX va antes de que ORT lo parsee para leer sus metadatos.
        _verificar_hash_conocido(REGISTRO["rec_latin"], _sha256_archivo(onnx_rec))
        entradas = extraer_charset(onnx_rec)
        if entradas:
            _escribir_charset_verificado("rec_latin", salida, entradas)
            return salida, "metadata_onnx"

    ultimo_error: Exception | None = None
    for url in _ESPEJOS_DICT_LATIN:
        try:
            with _abrir(url) as r:
                texto = _leer_acotado(r, _MAX_TEXTO, url).decode("utf-8")
            entradas = texto.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            if entradas and entradas[-1] == "":
                entradas.pop()
            _escribir_charset_verificado("rec_latin", salida, entradas)
            return salida, f"dict_oficial:{url}"
        except Exception as exc:
            ultimo_error = exc
            _decir(f"  [charset] fallo {url}: {exc}", file=sys.stderr)
    raise ErrorDescarga(f"No se pudo obtener el charset latin: {ultimo_error}")


def nombre_charset(clave: str) -> str:
    """Archivo del charset de un reconocedor: ``rec_latin_charset.txt`` o ``<clave>_charset.txt``."""
    if clave == "rec_latin":
        return "rec_latin_charset.txt"
    return f"{clave.removesuffix('_cjk')}_charset.txt"      # ``*_cjk`` comparte ONNX y charset con su hermano


def _valor_yaml(crudo: str) -> str:
    """Escalar YAML de un ítem del ``character_dict`` (plano, 'simple' o "doble")."""
    if len(crudo) >= 2 and crudo[0] == "'" and crudo[-1] == "'":
        return crudo[1:-1].replace("''", "'")
    if len(crudo) >= 2 and crudo[0] == '"' and crudo[-1] == '"':
        return json.loads(crudo)  # los escapes del YAML oficial coinciden con los de JSON
    return crudo


def entradas_de_yml(texto: str) -> list[str]:
    """Lista ``PostProcess.character_dict`` de un ``inference.yml`` oficial (sin PyYAML)."""
    entradas: list[str] = []
    dentro = False
    for linea in texto.replace("\r\n", "\n").split("\n"):
        if not dentro:
            dentro = linea.strip() == "character_dict:"
            continue
        if linea.startswith("  - "):
            entradas.append(_valor_yaml(linea[4:]))
        else:
            break
    return entradas


def verificar_charset(clave: str, ruta: str | Path) -> None:
    """Exige que el charset en disco coincida con el SHA-256 fijado en código (si hay uno)."""
    esperado = REGISTRO[clave].charset_sha256
    if esperado and _sha256_archivo(Path(ruta)) != esperado:
        raise ModeloAlteradoError(
            f"{Path(ruta).name}: el charset no coincide con el SHA-256 fijado en código "
            f"({esperado[:12]}...) — se rechaza; borre el archivo para regenerarlo")


def asegurar_charset_rec(clave: str, destino: str | Path = "modelos") -> Path:
    """Materializa ``<clave>_charset.txt`` desde el ``inference.yml`` oficial fijado por SHA-256."""
    modelo = REGISTRO[clave]
    if not modelo.charset_yml_url:
        raise KeyError(f"{clave}: no tiene yml de charset en el registro")
    salida = Path(destino) / nombre_charset(clave)
    if salida.is_file():
        try:
            verificar_charset(clave, salida)
            return salida
        except ModeloAlteradoError as exc:
            _decir(f"  [{clave}] charset local inválido, se regenera ({exc})", file=sys.stderr)
    with _abrir(modelo.charset_yml_url) as r:
        crudo = _leer_acotado(r, _MAX_TEXTO, modelo.charset_yml_url)
    if hashlib.sha256(crudo).hexdigest() != modelo.charset_yml_sha256:
        raise ErrorDescarga(f"{clave}: el inference.yml no coincide con el SHA-256 fijado")
    entradas = entradas_de_yml(crudo.decode("utf-8"))
    if len(entradas) < 100:
        raise ErrorDescarga(f"{clave}: diccionario sospechosamente corto ({len(entradas)})")
    _escribir_charset_verificado(clave, salida, entradas)
    return salida


def descargar_reconocedor(clave: str, destino: str | Path = "modelos") -> tuple[Path, Path]:
    """Descarga (si falta) el reconocedor ``clave`` y su charset; devuelve ``(onnx, charset)``."""
    ruta = descargar(clave, destino)
    if REGISTRO[clave].charset_yml_url:
        return ruta, asegurar_charset_rec(clave, destino)
    return ruta, Path(destino) / nombre_charset(clave)


def _shape_prueba(entrada, rol: str) -> list[int]:
    """Resuelve una shape concreta para la entrada: respeta dims fijas, rellena dinámicas."""
    alto, ancho = _HW_POR_ROL.get(rol, (224, 224))
    defectos = {0: 1, 1: 3, 2: alto, 3: ancho}
    shape = []
    for i, dim in enumerate(entrada.shape):
        shape.append(dim if isinstance(dim, int) and dim > 0 else defectos.get(i, 1))
    return shape


def _alimentacion_prueba(sesion, rol: str) -> tuple[dict, list[int]]:
    """Tensores dummy para TODAS las entradas del grafo (no solo la primera).

    Los detectores exportados desde PaddleDetection (PP-DocLayout) llevan el
    postproceso dentro y piden ``image`` + ``scale_factor`` (y a veces
    ``im_shape``): las entradas auxiliares de rango 2 se alimentan con unos
    (escala identidad) — ceros provocarían divisiones 0/0 dentro del grafo.
    Devuelve ``(alimentacion, shape_de_la_entrada_imagen)``.
    """
    import numpy as np

    alimentacion: dict = {}
    shape_imagen: list[int] = []
    for entrada in sesion.get_inputs():
        shape = _shape_prueba(entrada, rol)
        tipo = np.float32 if "float" in entrada.type else np.int64
        if len(shape) >= 3:                      # el tensor de imagen NCHW
            alimentacion[entrada.name] = np.zeros(shape, dtype=tipo)
            if not shape_imagen:
                shape_imagen = shape
        else:                                    # scale_factor / im_shape
            alimentacion[entrada.name] = np.ones(shape, dtype=tipo)
    return alimentacion, shape_imagen


def probar_inferencia(clave: str, destino: str | Path = "modelos") -> dict:
    """Inferencia con entrada de ceros; devuelve tiempos (1.ª y 2.ª pasada) y shapes."""
    modelo = REGISTRO[clave]
    sesion, _ = _sesion_verificada(ruta_modelo(clave, destino))
    alimentacion, shape = _alimentacion_prueba(sesion, modelo.rol)

    tiempos = []
    salidas = None
    for _ in range(2):
        t0 = time.perf_counter()
        salidas = sesion.run(None, alimentacion)
        tiempos.append(round((time.perf_counter() - t0) * 1000, 1))
    return {
        "ok": True,
        "shape_entrada": shape,
        "shapes_salida": [list(s.shape) for s in salidas],
        "ms_primera": tiempos[0],
        "ms_segunda": tiempos[1],
    }


def _describir_io(nodos) -> list[dict]:
    return [{"nombre": n.name, "shape": list(n.shape), "tipo": n.type} for n in nodos]


def escribir_manifest(destino: str | Path = "modelos",
                      procedencias: dict[str, str] | None = None,
                      pruebas: dict[str, dict] | None = None) -> Path:
    """Escribe ``manifest.json`` con la realidad del directorio: hash, shapes y charset.

    Solo incluye modelos presentes en disco; recalcula el SHA-256 de cada archivo
    (no confía en valores anteriores) para que el manifest refleje el estado real.
    """
    import onnxruntime as ort

    carpeta = Path(destino)
    procedencias = procedencias or {}
    pruebas = pruebas or {}
    ruta_manifest = carpeta / "manifest.json"

    # Manifest anterior: para no perder la procedencia de archivos que esta ejecución
    # no descargó (siguen siendo el mismo binario si el SHA-256 coincide).
    previos: dict = {}
    if ruta_manifest.exists():
        try:
            previos = json.loads(ruta_manifest.read_text(encoding="utf-8")).get("modelos", {})
        except (json.JSONDecodeError, OSError):
            previos = {}

    manifest: dict = {
        "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "onnxruntime": ort.__version__,
        "modelos": {},
    }

    for clave, modelo in REGISTRO.items():
        ruta = carpeta / modelo.archivo
        if not ruta.exists():
            continue
        try:
            # Verificado ANTES de que ORT lo parsee: aquí llegan también modelos que esta
            # ejecución no bajó (catálogo, idiomas) y que nadie había re-verificado.
            sesion, sha = _sesion_verificada(ruta)
        except ModeloAlteradoError as exc:
            print(f"  [{clave}] {exc}", file=sys.stderr)
            manifest["modelos"][clave] = {"nombre": modelo.nombre, "archivo": modelo.archivo,
                                          "bytes": ruta.stat().st_size, "alterado": True}
            continue
        meta = sesion.get_modelmeta().custom_metadata_map or {}
        procedencia = procedencias.get(clave)
        if not procedencia:
            previo = previos.get(clave, {})
            if previo.get("sha256") == sha and previo.get("procedencia", "preexistente") != "preexistente":
                procedencia = previo["procedencia"]
        entrada_manifest = {
            "nombre": modelo.nombre,
            "archivo": modelo.archivo,
            "rol": modelo.rol,
            "bytes": ruta.stat().st_size,
            "sha256": sha,
            "procedencia": procedencia or "preexistente",
            "entradas": _describir_io(sesion.get_inputs()),
            "salidas": _describir_io(sesion.get_outputs()),
            "charset_embebido": "character" in meta,
        }
        if clave in pruebas:
            entrada_manifest["prueba_inferencia"] = pruebas[clave]
        elif previos.get(clave, {}).get("sha256") == sha and "prueba_inferencia" in previos[clave]:
            entrada_manifest["prueba_inferencia"] = previos[clave]["prueba_inferencia"]
        manifest["modelos"][clave] = entrada_manifest
        del sesion

    charset = carpeta / "rec_latin_charset.txt"
    if charset.exists():
        entradas = _leer_charset(charset)
        faltantes = validar_charset_espanol(entradas)
        manifest["charset_rec_latin"] = {
            "archivo": charset.name,
            "sha256": _sha256_archivo(charset),
            "entradas": len(entradas),
            "incluye_espanol": not faltantes,
            "faltantes": faltantes,
        }
        # Relación con la cabeza CTC del reconocedor: si la última dim de salida es
        # len(charset) + 2, aplica la convención de PaddleOCR CTCLabelDecode
        # (blank en el índice 0 y espacio --use_space_char-- en el último).
        rec = manifest["modelos"].get("rec_latin")
        if rec and rec["salidas"]:
            ultima_dim = rec["salidas"][0]["shape"][-1]
            if isinstance(ultima_dim, int):
                manifest["charset_rec_latin"]["clases_salida_rec"] = ultima_dim
                if ultima_dim == len(entradas) + 2:
                    manifest["charset_rec_latin"]["convencion_ctc"] = (
                        "blank=0; charset=1..N; espacio=N+1 (use_space_char)")

    ruta_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8", newline="\n")
    return ruta_manifest


def descargar_todo(destino: str | Path = "modelos",
                   claves: list[str] | None = None) -> dict:
    """Descarga los modelos, asegura el charset, prueba inferencias y escribe el manifest.

    Devuelve un resumen ``{descargados, errores, charset, manifest}``. Los fallos de
    modelos marcados como opcionales no detienen el proceso.
    """
    # Por defecto NO baja los reconocedores por idioma ni los detectores del catálogo
    # (opt-in: ``idioma=`` o ``python -m legereocr.motores.descarga <clave>``).
    claves = list(claves) if claves else [
        c for c, m in REGISTRO.items()
        if not m.charset_yml_url and c not in _SOLO_CATALOGO]
    desconocidas = [c for c in claves if c not in REGISTRO]
    if desconocidas:
        raise KeyError(f"Claves desconocidas: {desconocidas}. Válidas: {sorted(REGISTRO)}")

    procedencias: dict[str, str] = {}
    pruebas: dict[str, dict] = {}
    errores: dict[str, str] = {}

    for clave in claves:
        try:
            _, url = _descargar_clave(clave, destino)
            if url:
                procedencias[clave] = url
        except ErrorDescarga as exc:
            errores[clave] = str(exc)
            nivel = "no bloqueante" if REGISTRO[clave].opcional else "BLOQUEANTE"
            print(f"  [{clave}] FALLO ({nivel}): {exc}", file=sys.stderr)

    charset_info: dict = {}
    if "rec_latin" in claves and "rec_latin" not in errores:
        try:
            ruta_charset, fuente = asegurar_charset_latin(destino)
            entradas = _leer_charset(ruta_charset)
            faltantes = validar_charset_espanol(entradas)
            charset_info = {"ruta": str(ruta_charset), "fuente": fuente,
                            "entradas": len(entradas), "faltantes": faltantes}
            print(f"  [charset] {len(entradas)} entradas desde {fuente}"
                  + (f" -- FALTAN caracteres del espanol: {faltantes}" if faltantes
                     else " -- espanol completo"))
        except ErrorDescarga as exc:
            # Sin charset no se puede decodificar: bloqueante, pero el manifest
            # de lo ya descargado debe escribirse igualmente.
            errores["rec_latin"] = f"charset no disponible: {exc}"
            print(f"  [charset] FALLO (BLOQUEANTE): {exc}", file=sys.stderr)

    for clave in claves:
        if clave in errores or not REGISTRO[clave].charset_yml_url:
            continue
        try:
            asegurar_charset_rec(clave, destino)
        except Exception as exc:
            errores[clave] = f"charset no disponible: {exc}"
            print(f"  [{clave}] FALLO de charset: {exc}", file=sys.stderr)

    for clave in claves:
        if clave in errores:
            continue
        try:
            pruebas[clave] = probar_inferencia(clave, destino)
            p = pruebas[clave]
            print(f"  [{clave}] inferencia dummy {p['shape_entrada']} -> "
                  f"{p['shapes_salida']} en {p['ms_primera']} ms (2a: {p['ms_segunda']} ms)")
        except Exception as exc:
            errores[clave] = f"inferencia de prueba falló: {exc}"
            print(f"  [{clave}] FALLO en inferencia de prueba: {exc}", file=sys.stderr)

    ruta_manifest = escribir_manifest(destino, procedencias, pruebas)
    print(f"  [manifest] {ruta_manifest}")

    return {"descargados": [c for c in claves if c not in errores],
            "errores": errores, "charset": charset_info, "manifest": str(ruta_manifest)}


# ---------------------------------------------------------------- TableFormer (opt-in, estructura de tablas)
# Pesos OFICIALES de IBM en ``docling-project/docling-models`` (licencia CDLA-Permissive-2.0, atribución en LICENSES.md),
# commit fijado; sha256 = OID LFS de Hugging Face, fijado en código. Son ``.safetensors`` (no pickle). NO se cargan en tiempo de
# ejecución: ``scripts/exportar_tableformer_onnx.py`` (con torch, solo en desarrollo) los convierte a tres ONNX cuyos sha256 van
# en ``SHA256_VARIANTES`` y se verifican al cargar (``motores.sesiones``).
_HF_TABLEFORMER = ("https://huggingface.co/docling-project/docling-models/resolve/"
                   "2199320848bb9a8a519d22e4b528185a4f9a6f64/model_artifacts/tableformer/")
PESOS_TABLEFORMER: dict[str, dict[str, tuple[str, int]]] = {
    "fast": {
        "tableformer_fast.safetensors": ("3119563aab5a7c96fda4d621119b63fd8806272b86c30936d15507616422f718", 145_453_276),
        "tm_config.json": ("dca6762508dddfae6d57d6cb4ef822c6000119dff0f3b6489db7413118c2622a", 7_060),
    },
}


def descargar_pesos_tableformer(destino: str | Path = "tableformer_pesos", modo: str = "fast") -> Path:
    """Baja los pesos oficiales de TableFormer ``modo`` a ``destino`` (HTTPS, sha256 fijado) y devuelve la carpeta.

    Solo hace falta para REGENERAR los ONNX con ``scripts/exportar_tableformer_onnx.py``; quien usa los ONNX del
    paquete de modelos no necesita esto. Un archivo cuyo sha256 no coincida se descarta.
    """
    if modo not in PESOS_TABLEFORMER:
        raise KeyError(f"modo de TableFormer desconocido: {modo!r} ({sorted(PESOS_TABLEFORMER)})")
    carpeta = Path(destino)
    carpeta.mkdir(parents=True, exist_ok=True)
    for nombre, (sha_esperado, tam) in PESOS_TABLEFORMER[modo].items():
        final = carpeta / nombre
        if final.is_file() and _sha256_archivo(final) == sha_esperado:
            print(f"  [tableformer] {nombre} ya presente y válido")
            continue
        url = f"{_HF_TABLEFORMER}{modo}/{nombre}"
        tmp = _temporal_junto_a(final)
        try:
            print(f"  [tableformer] descargando {nombre} ...", flush=True)
            sha = _descargar_url(url, tmp, maximo=int(tam * _FACTOR_TOPE))
            if sha != sha_esperado:
                raise ErrorDescarga(f"{nombre}: SHA-256 no coincide (esperado {sha_esperado[:12]}..., obtenido {sha[:12]}...)")
            _publicar(tmp, final, lambda f: _sha256_archivo(f) == sha_esperado)
            print(f"  [tableformer] OK -> {final}")
        finally:
            _borrar_temporal(tmp)
    return carpeta



# ------------------------------------------------------------------ fuentes libres (paquete a demanda)
# Paquete de fuentes libres con que la maqueta del Word identifica la letra de la pagina (no va en el wheel).
# El manifiesto (familia, archivo, URL de origen, sha256, licencia) esta en codigo: recursos/fuentes_manifiesto.json.

GRUPOS_FUENTES = {"fuentes_nucleo": "clones metricos (Liberation, Carlito, Caladea, Gelasio...) + DejaVu + EB Garamond, ~24 MB",
                  "fuentes": "las 152 familias, ~189 MB"}
_TOPE_ARCHIVO_FUENTES = 120 << 20      # un tar/zip de fuentes de un autor (el mayor pesa ~20 MB)


def _manifiesto_fuentes() -> dict:
    from importlib import resources
    return json.loads(resources.files("legereocr").joinpath("recursos/fuentes_manifiesto.json")
                      .read_text(encoding="utf-8"))


def _miembro_seguro(nombre: str) -> bool:
    return bool(nombre) and not nombre.startswith(("/", "\\")) and ".." not in nombre.replace("\\", "/").split("/")         and ":" not in nombre


def _extraer_miembro(archivo: Path, miembro: str) -> bytes:
    """Bytes de UN miembro de un zip/tar, comprobando que el nombre no salga de la carpeta (zip slip) y acotando su tamano."""
    import tarfile
    import zipfile
    if not _miembro_seguro(miembro):
        raise ErrorDescarga(f"nombre de miembro no permitido: {miembro!r}")
    if zipfile.is_zipfile(archivo):
        with zipfile.ZipFile(archivo) as z:
            info = z.getinfo(miembro)
            if info.file_size > (64 << 20):
                raise ErrorDescarga(f"{miembro}: pesa mas de lo razonable")
            return z.read(info)
    with tarfile.open(archivo) as t:
        info = t.getmember(miembro)
        if not info.isfile() or info.size > (64 << 20):
            raise ErrorDescarga(f"{miembro}: no es un archivo normal o pesa de mas")
        return t.extractfile(info).read()


def carpeta_fuentes(destino: str | Path | None = None) -> Path:
    """Carpeta del paquete de fuentes: ``LEGERE_FUENTES_DIR`` o ``<modelos>/fuentes``."""
    if destino is not None:
        return Path(destino)
    if os.environ.get("LEGERE_FUENTES_DIR"):
        return Path(os.environ["LEGERE_FUENTES_DIR"])
    return Path(os.environ.get("LEGERE_MODELOS") or "modelos") / "fuentes"


def descargar_fuentes(grupo: str = "fuentes_nucleo", destino: str | Path | None = None, *,
                      reintentos: int = 2) -> dict:
    """Descarga (o reutiliza) las fuentes del ``grupo`` en ``destino`` (``modelos/fuentes``).

    HTTPS con redirecciones solo a HTTPS, tope de bytes, sha256 FIJADO en el manifiesto (de cada archivo y, si viene en un
    tar/zip, tambien del archivo comprimido); el archivo solo aparece en su sitio ya verificado. Devuelve
    ``{"descargados": n, "presentes": n, "errores": {archivo: motivo}}``."""
    if grupo not in GRUPOS_FUENTES:
        raise KeyError(f"Grupo de fuentes desconocido: {grupo!r}. Grupos: {sorted(GRUPOS_FUENTES)}")
    carpeta = carpeta_fuentes(destino)
    entradas = [e for e in _manifiesto_fuentes()["entradas"] if grupo == "fuentes" or e["nucleo"]]
    res = {"descargados": 0, "presentes": 0, "errores": {}}
    # el manifiesto viene en el paquete, pero un ``archivo`` con ``..``, absoluto o con unidad escribiría fuera de la carpeta
    for e in [e for e in entradas if not _miembro_seguro(e["archivo"])]:
        res["errores"][e["archivo"]] = "nombre de archivo no permitido (saldría de la carpeta de fuentes)"
    entradas = [e for e in entradas if _miembro_seguro(e["archivo"])]
    por_url: dict[str, list] = {}
    for e in entradas:
        final = carpeta / e["archivo"]
        if final.is_file() and _sha256_archivo(final) == e["sha256"]:
            res["presentes"] += 1
        else:
            por_url.setdefault(e["url"], []).append(e)
    for url, es in por_url.items():
        archivo_comprimido = bool(es[0].get("miembro"))
        maximo = _TOPE_ARCHIVO_FUENTES if archivo_comprimido else int(max(e["bytes"] for e in es) * _FACTOR_TOPE) + (1 << 20)
        destino0 = carpeta / es[0]["archivo"]
        destino0.parent.mkdir(parents=True, exist_ok=True)
        ultimo = None
        for intento in range(1, reintentos + 1):
            tmp = _temporal_junto_a(destino0)
            try:
                print(f"  [fuentes] descargando {url.split('/')[2]}/...{url[-40:]} (intento {intento})", flush=True)
                sha = _descargar_url(url, tmp, maximo)
                if archivo_comprimido:
                    if sha != es[0]["sha256_archivo"]:
                        raise ErrorDescarga(f"SHA-256 del archivo comprimido no coincide ({sha[:12]}...)")
                    for e in es:
                        datos = _extraer_miembro(tmp, e["miembro"])
                        if hashlib.sha256(datos).hexdigest() != e["sha256"]:
                            raise ErrorDescarga(f"{e['archivo']}: SHA-256 no coincide")
                        final = carpeta / e["archivo"]
                        t2 = _temporal_junto_a(final)
                        try:
                            t2.write_bytes(datos)
                            _publicar(t2, final, lambda f, e=e: _sha256_archivo(f) == e["sha256"])
                        finally:
                            _borrar_temporal(t2)
                        res["descargados"] += 1
                else:
                    e = es[0]
                    if sha != e["sha256"]:
                        raise ErrorDescarga(f"{e['archivo']}: SHA-256 no coincide (esperado {e['sha256'][:12]}..., obtenido {sha[:12]}...)")
                    _publicar(tmp, destino0, lambda f, e=e: _sha256_archivo(f) == e["sha256"])
                    res["descargados"] += 1
                ultimo = None
                break
            except ErrorDescarga as exc:      # contenido distinto del fijado: no se reintenta
                ultimo = str(exc)
                break
            except Exception as exc:          # red caida, timeout, HTTP 4xx/5xx
                ultimo = f"{type(exc).__name__}: {exc}"
                if intento < reintentos:
                    time.sleep(2 ** intento)
            finally:
                _borrar_temporal(tmp)
        if ultimo:
            for e in es:
                res["errores"][e["archivo"]] = ultimo
            print(f"  [fuentes] fallo {url}: {ultimo}", file=sys.stderr)
    print(f"  [fuentes] {grupo}: {res['descargados']} descargados, {res['presentes']} ya presentes, "
          f"{len(res['errores'])} con error -> {carpeta}")
    return res


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada: descarga las claves pedidas (todas por defecto)."""
    # La consola de Windows puede no ser UTF-8: degradar en vez de romper la descarga.
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(errors="replace")
        except (AttributeError, OSError):
            pass
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        print("Claves disponibles:", ", ".join(REGISTRO))
        print("Grupos de fuentes (paquete a demanda):", ", ".join(GRUPOS_FUENTES))
        return 0

    if argv and argv[0] == "tableformer":
        carpeta = descargar_pesos_tableformer(*argv[1:2])
        print(f"Pesos en {carpeta}. Convertir con: python scripts/exportar_tableformer_onnx.py --pesos "
              f"{carpeta} --modo fast --salida modelos")
        return 0
    grupos = [a for a in argv if a in GRUPOS_FUENTES]
    if grupos:
        fallos = 0
        for g in grupos:
            fallos += len(descargar_fuentes(g)["errores"])
        argv = [a for a in argv if a not in GRUPOS_FUENTES]
        if not argv:
            return 1 if fallos else 0
    resumen = descargar_todo(claves=argv or None)

    bloqueantes = {c: e for c, e in resumen["errores"].items() if not REGISTRO[c].opcional}
    if resumen["charset"].get("faltantes"):
        print("ERROR GRAVE: el charset no cubre el español:",
              resumen["charset"]["faltantes"], file=sys.stderr)
        return 2
    if bloqueantes:
        print("Modelos imprescindibles con fallo:", sorted(bloqueantes), file=sys.stderr)
        return 1
    if resumen["errores"]:
        print("Aviso: fallos no bloqueantes en", sorted(resumen["errores"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

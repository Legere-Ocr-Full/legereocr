"""Tests de legereocr.motores: sesiones, detección, reconocimiento y orientación.

Los tests que cargan modelos ONNX van marcados ``slow`` y se saltan si
``modelos/`` no está poblado. Las imágenes son sintéticas (PIL + arial).
"""

from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pytest

from legereocr.motores import deteccion, orientacion, reconocimiento
from legereocr.motores.deteccion import Detector
from legereocr.motores.orientacion import Orientacion
from legereocr.motores.reconocimiento import Reconocedor
from legereocr.motores.sesiones import crear_sesion

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
RUTA_DET = MODELOS / "ch_PP-OCRv5_det_mobile.onnx"
RUTA_REC = MODELOS / "latin_PP-OCRv5_rec_mobile.onnx"
RUTA_CHARSET = MODELOS / "rec_latin_charset.txt"
RUTA_ORI_PAGINA = MODELOS / "PP-LCNet_x1_0_doc_ori.onnx"
RUTA_ORI_LINEA = MODELOS / "ch_PP-LCNet_x0_25_textline_ori.onnx"

_HAY_MODELOS = all(r.exists() for r in (RUTA_DET, RUTA_REC, RUTA_CHARSET,
                                        RUTA_ORI_PAGINA, RUTA_ORI_LINEA))
requiere_modelos = pytest.mark.skipif(not _HAY_MODELOS,
                                      reason="modelos/ no descargados")

LINEAS_ESPERADAS = [
    "El contratista entregará los informes mensuales",
    "Valor del contrato: $25.000.000 de pesos",
    "Bogotá, treinta de diciembre de dos mil veinte",
]


def _fuente(tamano: int):
    from PIL import ImageFont

    return ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", tamano)


def _render_lineas(lineas: list[str], ancho: int = 1280, alto_por_linea: int = 100,
                   tamano: int = 38, margen: int = 60) -> np.ndarray:
    """Página sintética BGR con una línea de texto negro sobre blanco por fila."""
    from PIL import Image, ImageDraw

    alto = margen * 2 + alto_por_linea * len(lineas)
    img = Image.new("RGB", (ancho, alto), "white")
    dibujo = ImageDraw.Draw(img)
    fuente = _fuente(tamano)
    for i, texto in enumerate(lineas):
        dibujo.text((margen, margen + i * alto_por_linea), texto,
                    fill="black", font=fuente)
    return np.asarray(img)[:, :, ::-1].copy()  # RGB -> BGR


@pytest.fixture(scope="module")
def imagen_lineas() -> np.ndarray:
    return _render_lineas(LINEAS_ESPERADAS)


@pytest.fixture(scope="module")
def detector() -> Detector:
    return Detector(RUTA_DET)


@pytest.fixture(scope="module")
def reconocedor() -> Reconocedor:
    return Reconocedor(RUTA_REC, RUTA_CHARSET)


@pytest.fixture(scope="module")
def cajas_detectadas(detector, imagen_lineas) -> list[np.ndarray]:
    return detector.detectar(imagen_lineas)


@pytest.fixture(scope="module")
def lineas_rec(reconocedor, imagen_lineas, cajas_detectadas):
    return reconocedor.reconocer(imagen_lineas, cajas_detectadas)


# ------------------------------ unitarios (sin modelos) ------------------------------

def test_asegurar_bgr():
    gris = np.zeros((10, 12), dtype=np.uint8)
    assert deteccion.asegurar_bgr(gris).shape == (10, 12, 3)
    bgra = np.zeros((10, 12, 4), dtype=np.uint8)
    assert deteccion.asegurar_bgr(bgra).shape == (10, 12, 3)
    bgr = np.zeros((10, 12, 3), dtype=np.uint8)
    assert deteccion.asegurar_bgr(bgr) is bgr
    with pytest.raises(ValueError):
        deteccion.asegurar_bgr(np.zeros((10, 12, 2), dtype=np.uint8))


def test_preprocesar_det_multiplo_32():
    img = np.full((2000, 1000, 3), 255, dtype=np.uint8)
    tensor, ratio_x, ratio_y = deteccion.preprocesar(img, 960)
    assert tensor.shape[0] == 1 and tensor.shape[1] == 3
    assert tensor.shape[2] % 32 == 0 and tensor.shape[3] % 32 == 0
    assert max(tensor.shape[2], tensor.shape[3]) <= 960 + 16  # redondeo al múltiplo
    assert ratio_x > 0 and ratio_y > 0
    # imagen pequeña: no se agranda
    chica = np.full((100, 64, 3), 255, dtype=np.uint8)
    tensor2, _, _ = deteccion.preprocesar(chica, 960)
    assert tensor2.shape[2] <= 128 and tensor2.shape[3] == 64


def test_ordenar_puntos_canonico():
    desordenados = np.array([[10, 9], [0, 10], [0, 0], [10, 1]], dtype=np.float32)
    orden = deteccion._ordenar_puntos(desordenados)
    np.testing.assert_allclose(orden, [[0, 0], [10, 1], [10, 9], [0, 10]])


def test_expandir_caja_crece_y_mantiene_centro():
    caja = np.array([[10, 10], [50, 10], [50, 26], [10, 26]], dtype=np.float32)
    expandida = deteccion._expandir_caja(caja, 1.5)
    assert expandida is not None
    np.testing.assert_allclose(expandida.mean(axis=0), caja.mean(axis=0), atol=0.5)
    assert (expandida[:, 0].max() - expandida[:, 0].min()) > 40
    assert (expandida[:, 1].max() - expandida[:, 1].min()) > 16


def test_fusionar_cajas_por_iou():
    a = np.array([[0, 0], [100, 0], [100, 20], [0, 20]], dtype=np.float32)
    casi_a = a + 2.0
    lejana = a + np.array([0.0, 200.0], dtype=np.float32)
    fusion = deteccion.fusionar_cajas([a, casi_a, lejana])
    assert len(fusion) == 2
    assert len(deteccion.fusionar_cajas([a])) == 1
    assert deteccion.fusionar_cajas([]) == []


def test_fusionar_cajas_parcial_contenida():
    """Detección parcial junto a la junta del mosaico: IoU bajo pero contenida."""
    completa = np.array([[0, 0], [100, 0], [100, 20], [0, 20]], dtype=np.float32)
    parcial = np.array([[0, 0], [30, 0], [30, 20], [0, 20]], dtype=np.float32)
    fusion = deteccion.fusionar_cajas([completa, parcial])
    assert len(fusion) == 1
    assert fusion[0] is completa  # sobrevive la de mayor área


def _caja_env(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def test_fusionar_cajas_une_fragmentos_partidos_por_la_junta():
    """Línea que cruza la junta vertical detectada PARCIALMENTE por ambos tiles.

    Regresión (revisión): ninguno de los dos tiles ve la línea completa,
    el IoU del par es ~0.12 y la contención ~0.21 — bajo los umbrales del
    dedupe — y AMBOS fragmentos sobrevivían: el tramo del solape se leía dos
    veces. Con ``juntas_x`` los fragmentos (misma fila, contiguos en la zona
    de junta) se unen en la envolvente de la línea física.
    """
    # página de 2000 px, junta en x=1000; el tile izquierdo ve hasta 1048 y el
    # derecho desde 952 (solape de 96): línea real x 600-1400, y 500-540
    izquierdo = _caja_env(600, 500, 1048, 540)
    derecho = _caja_env(952, 500, 1400, 540)

    fusion = deteccion.fusionar_cajas([izquierdo, derecho], juntas_x=(1000.0,))

    assert len(fusion) == 1
    np.testing.assert_allclose(fusion[0],
                               _caja_env(600, 500, 1400, 540), atol=0.01)
    # la primitiva sin juntas no cambia: el dedupe solo no captura el par
    assert len(deteccion.fusionar_cajas([izquierdo, derecho])) == 2


def test_fusionar_cajas_junta_no_une_filas_ni_columnas_distintas():
    """La unión exige misma fila, contigüidad y contacto JUNTO a la junta."""
    base = _caja_env(600, 500, 1048, 540)
    # otra fila (sin solape vertical): no se une
    otra_fila = _caja_env(952, 560, 1400, 600)
    assert len(deteccion.fusionar_cajas([base, otra_fila],
                                        juntas_x=(1000.0,))) == 2
    # misma fila pero hueco de 60 px (> 0.5 x alto 40): canal real, no junta
    separada = _caja_env(1108, 500, 1400, 540)
    assert len(deteccion.fusionar_cajas([base, separada],
                                        juntas_x=(1000.0,))) == 2
    # control: un tile SÍ vio la línea completa y el otro un parcial; el
    # contacto queda a 176 px de la junta (no son dos fragmentos de borde)
    # pero la CONTENCIÓN > 0.7 del dedupe lo resuelve igual que siempre
    completo = _caja_env(600, 500, 1400, 540)
    parcial = _caja_env(952, 500, 1400, 540)
    assert len(deteccion.fusionar_cajas([completo, parcial],
                                        juntas_x=(1000.0,))) == 1


def test_fusionar_cajas_cuatro_fragmentos_del_cruce_de_juntas():
    """Línea sobre el cruce de juntas: 4 parciales (2 por banda) -> 1 caja.

    Los pares de cada banda se unen por la junta X y el dedupe por IoU
    elimina el duplicado vertical de la banda vecina (jitter de 1 px).
    """
    tl = _caja_env(600, 980, 1048, 1020)
    tr = _caja_env(952, 980, 1400, 1020)
    bl = _caja_env(600, 981, 1048, 1021)
    br = _caja_env(952, 981, 1400, 1021)

    fusion = deteccion.fusionar_cajas([tl, tr, bl, br], juntas_x=(1000.0,))

    assert len(fusion) == 1
    env = (fusion[0][:, 0].min(), fusion[0][:, 1].min(),
           fusion[0][:, 0].max(), fusion[0][:, 1].max())
    assert env[0] == 600 and env[2] == 1400


def _mapa_con_motas_y_linea(y_linea: int) -> np.ndarray:
    """Mapa 1000x1000 con ~1400 motas 2x2 separadas y UNA línea real 600x20."""
    mapa = np.zeros((1000, 1000), dtype=np.float32)
    for y in range(5, 995, 25):                 # cuadrícula: motas nunca se tocan
        for x in range(5, 995, 25):
            if abs(y - y_linea) > 40:           # ni tocan la línea
                mapa[y:y + 2, x:x + 2] = 0.9
    mapa[y_linea:y_linea + 20, 200:800] = 0.95
    return mapa


@pytest.mark.parametrize("y_linea", [60, 920])
def test_motas_no_expulsan_lineas_reales(y_linea):
    """1500 motas + 1 línea real: la línea sobrevive esté arriba o abajo.

    Regresión del hallazgo del panel: el tope de contornos truncaba ANTES de
    filtrar motas y la línea se perdía según su posición en la página.
    """
    mapa = _mapa_con_motas_y_linea(y_linea)
    cajas = deteccion.postprocesar(mapa, 1.0, 1.0, 1000, 1000)
    assert len(cajas) == 1
    caja = cajas[0]
    assert abs(float(caja[:, 1].mean()) - (y_linea + 10)) < 15
    assert (caja[:, 0].max() - caja[:, 0].min()) > 500


def test_tope_de_contornos_avisa_y_prefiere_grandes(caplog):
    """Si tras filtrar motas aún se supera el tope: aviso y ganan las mayores."""
    import logging

    mapa = np.zeros((600, 600), dtype=np.float32)
    for fila in range(34):
        for col in range(34):
            y, x = 4 + fila * 17, 4 + col * 17
            if 280 <= y <= 330:                  # franja libre alrededor de la línea
                continue
            mapa[y:y + 8, x:x + 8] = 0.9         # ~1080 bloques legítimos (> tope)
    mapa[300:316, 30:570] = 0.95                 # una línea grande de verdad
    with caplog.at_level(logging.WARNING, logger="legereocr.motores.deteccion"):
        cajas = deteccion.postprocesar(mapa, 1.0, 1.0, 600, 600)
    assert any("candidatos" in r.message for r in caplog.records)
    assert len(cajas) <= deteccion.MAX_CONTORNOS
    anchos = [float(c[:, 0].max() - c[:, 0].min()) for c in cajas]
    assert max(anchos) > 500                     # la línea real sobrevive al tope


def _mapa_triangulo_tenue(prob: float = 0.65) -> np.ndarray:
    """Mapa con UNA región triangular de probabilidad ``prob``.

    El minAreaRect de un triángulo duplica su área: la media del modo "fast"
    queda en ~prob/2 (el rect arrastra fondo a ~0) mientras el polígono exacto
    del contorno la conserva en ~prob — la geometría típica de un trazo tenue
    o irregular en páginas degradadas.
    """
    import cv2

    mapa = np.zeros((120, 260), dtype=np.float32)
    triangulo = np.array([[10, 10], [210, 10], [10, 58]], dtype=np.int32)
    cv2.fillPoly(mapa, [triangulo], prob)
    return mapa


def test_score_slow_rescata_caja_tenue_que_fast_descarta():
    """Regresión (recall en degradadas): la línea tenue triangular pasa
    el umbral 0.6 con score "slow" (media dentro del contorno) y NO con "fast"
    (media dentro del minAreaRect, diluida por el fondo)."""
    mapa = _mapa_triangulo_tenue(0.65)
    rapidas = deteccion.postprocesar(mapa, 1.0, 1.0, 260, 120)
    lentas = deteccion.postprocesar(mapa, 1.0, 1.0, 260, 120, score_modo="slow")
    assert rapidas == []
    assert len(lentas) == 1
    caja = lentas[0]
    assert caja[:, 0].max() > 150 and caja[:, 1].max() > 40   # cubre el triángulo


def test_score_slow_y_fast_coinciden_en_region_solida():
    """En una región rectangular sólida (contorno == rect) ambos modos dan lo mismo."""
    mapa = np.zeros((100, 300), dtype=np.float32)
    mapa[20:50, 30:270] = 0.95
    rapidas = deteccion.postprocesar(mapa, 1.0, 1.0, 300, 100)
    lentas = deteccion.postprocesar(mapa, 1.0, 1.0, 300, 100, score_modo="slow")
    assert len(rapidas) == len(lentas) == 1
    np.testing.assert_allclose(rapidas[0], lentas[0])


def test_postprocesar_umbral_caja_personalizado():
    """``umbral_caja`` manda sobre el 0.6 por defecto (recalibrable por perfil)."""
    mapa = np.zeros((100, 300), dtype=np.float32)
    mapa[20:50, 30:270] = 0.55                      # sólida pero floja
    assert deteccion.postprocesar(mapa, 1.0, 1.0, 300, 100) == []
    flexibles = deteccion.postprocesar(mapa, 1.0, 1.0, 300, 100, umbral_caja=0.5)
    assert len(flexibles) == 1


def test_detector_score_modo_y_umbral_del_perfil():
    """El Detector lee det_score_modo/det_umbral_caja del perfil; sin perfil
    aplica la política del producto (slow) y el umbral canónico."""
    class PerfilScore:
        det_score_modo = "fast"
        det_umbral_caja = 0.45

    det = Detector("x.onnx", PerfilScore())
    assert det._score_modo == "fast"
    assert det._umbral_caja == pytest.approx(0.45)
    bare = Detector("x.onnx")
    assert bare._score_modo == deteccion.SCORE_MODO_DEFECTO == "slow"
    assert bare._umbral_caja == pytest.approx(deteccion.UMBRAL_CAJA)
    # el Perfil del paquete viene con la misma política por defecto
    from legereocr.perfiles import Perfil
    import dataclasses
    campos = {f.name: f.default for f in dataclasses.fields(Perfil)}
    assert campos["det_score_modo"] == "slow"
    assert campos["det_umbral_caja"] == 0.0   # 0 = UMBRAL_CAJA del detector


def test_ordenar_topdown():
    abajo = np.array([[5, 100], [50, 100], [50, 120], [5, 120]], dtype=np.float32)
    arriba_der = np.array([[60, 10], [90, 10], [90, 30], [60, 30]], dtype=np.float32)
    arriba_izq = np.array([[5, 12], [50, 12], [50, 30], [5, 30]], dtype=np.float32)
    orden = deteccion.ordenar_topdown([abajo, arriba_der, arriba_izq])
    assert orden[0] is arriba_izq and orden[1] is arriba_der and orden[2] is abajo


def test_decodificar_ctc_colapsa_repetidos_y_blanks():
    tabla = ["", "h", "o", "l", "a", " "]
    indices = [1, 1, 0, 2, 3, 3, 0, 4, 5, 4]
    probs = np.full((len(indices), len(tabla)), 0.01, dtype=np.float32)
    for t, idx in enumerate(indices):
        probs[t, idx] = 0.9
    caracteres, confianzas, ts = reconocimiento.decodificar_ctc(probs, tabla)
    assert "".join(caracteres) == "hola a"
    assert len(confianzas) == 6 and np.allclose(confianzas, 0.9)
    assert list(ts) == [0, 3, 4, 7, 8, 9]


def test_decodificar_ctc_vacio():
    tabla = ["", "x"]
    probs = np.zeros((5, 2), dtype=np.float32)
    probs[:, 0] = 1.0  # todo blank
    caracteres, confianzas, ts = reconocimiento.decodificar_ctc(probs, tabla)
    assert caracteres == [] and len(confianzas) == 0 and len(ts) == 0


def test_construir_tabla_ctc():
    charset = ["a", "b", "c"]
    assert reconocimiento.construir_tabla_ctc(charset, 5) == ["", "a", "b", "c", " "]
    assert reconocimiento.construir_tabla_ctc(charset, 4) == ["", "a", "b", "c"]
    with pytest.raises(ValueError):
        reconocimiento.construir_tabla_ctc(charset, 10)


def test_posiciones_en_imagen_dentro_de_caja():
    ts = np.array([0, 10, 20, 39])
    pos = reconocimiento.posiciones_en_imagen(ts, pasos=40, ancho_lote=320,
                                              ancho_contenido=320, x0=100.0, x1=500.0)
    assert all(pos[i] < pos[i + 1] for i in range(len(pos) - 1))
    assert pos.min() >= 100.0 and pos.max() <= 500.0
    # timesteps que caen en el padding se saturan al borde derecho del contenido
    pos2 = reconocimiento.posiciones_en_imagen(np.array([39]), 40, 320, 160, 0.0, 100.0)
    assert pos2[0] == pytest.approx(100.0)


def test_construir_palabras_corta_por_espacio():
    caracteres = list("el río")
    confianzas = np.full(len(caracteres), 0.9)
    posiciones = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    caja = (0.0, 0.0, 100.0, 20.0)
    palabras = reconocimiento.construir_palabras(caracteres, confianzas, posiciones, caja)
    assert [p.texto for p in palabras] == ["el", "río"]
    for p in palabras:
        x0, y0, x1, y1 = p.caja
        assert 0.0 <= x0 < x1 <= 100.0
        assert (y0, y1) == (0.0, 20.0)
        assert p.confianza == pytest.approx(0.9)
    assert palabras[0].caja[2] <= palabras[1].caja[0]  # sin solape


def test_construir_palabras_sin_texto():
    assert reconocimiento.construir_palabras([" "], np.array([0.5]),
                                             np.array([5.0]), (0, 0, 10, 5)) == []


def test_normalizar_recorte_padding():
    recorte = np.full((24, 100, 3), 255, dtype=np.uint8)
    tensor, ancho_contenido = reconocimiento.normalizar_recorte(recorte, 320)
    assert tensor.shape == (3, 48, 320)
    assert ancho_contenido == 200  # 48 * 100/24
    assert tensor[:, :, :ancho_contenido].max() == pytest.approx(1.0)
    assert np.all(tensor[:, :, ancho_contenido:] == 0.0)


def test_ancho_lote_bucket_rejilla_discreta():
    """Anchos de lote del rec en la rejilla [320, 384, ..., 1600]."""
    assert reconocimiento.ancho_lote_bucket(0.5) == 320          # piso = ANCHO_BASE
    assert reconocimiento.ancho_lote_bucket(320 / 48) == 320     # exacto en el piso
    assert reconocimiento.ancho_lote_bucket(724 / 48) == 768     # caso real del humo
    assert reconocimiento.ancho_lote_bucket(1e6) == 1600         # techo = ANCHO_TOPE
    for ratio in np.linspace(0.2, 40.0, 97):
        ancho = reconocimiento.ancho_lote_bucket(float(ratio))
        assert 320 <= ancho <= 1600 and ancho % 64 == 0
        # bajo el techo, el contenido nunca se recorta por el redondeo
        if ancho < 1600:
            assert ancho >= 48 * ratio


def test_preparar_entradas_orientacion():
    img = np.full((600, 400, 3), 255, dtype=np.uint8)
    tensor = orientacion.preparar_pagina(img)
    assert tensor.shape == (1, 3, 224, 224)
    crop = np.full((40, 500, 3), 255, dtype=np.uint8)
    tensor_linea = orientacion.preparar_linea(crop)
    assert tensor_linea.shape == (3, 80, 160)
    assert tensor_linea.max() == pytest.approx(1.0)


def test_preparar_pagina_identico_a_convertir_antes_del_resize():
    """El orden resize→RGB (barato) produce el MISMO tensor que RGB→resize."""
    import cv2

    rng = np.random.default_rng(11)
    img = rng.integers(0, 256, (600, 400, 3), dtype=np.uint8)
    rapido = orientacion.preparar_pagina(img)

    rgb = img[:, :, ::-1]                        # orden antiguo: invertir primero
    escala = 256 / min(rgb.shape[:2])
    redim = cv2.resize(rgb, (max(int(round(rgb.shape[1] * escala)), 224),
                             max(int(round(rgb.shape[0] * escala)), 224)))
    y0 = (redim.shape[0] - 224) // 2
    x0 = (redim.shape[1] - 224) // 2
    recorte = redim[y0:y0 + 224, x0:x0 + 224].astype(np.float32)
    media = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    desv = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    lento = ((recorte / 255.0 - media) / desv).transpose(2, 0, 1)[np.newaxis, ...]
    np.testing.assert_array_equal(rapido, lento)


def test_crear_sesion_archivo_inexistente():
    with pytest.raises(FileNotFoundError):
        crear_sesion(Path("no_existe") / "fantasma.onnx")


def test_opciones_sesion_spinning_off_por_sesion(monkeypatch):
    """spinning=False (laptop): pool por sesión con allow_spinning=0."""
    import onnxruntime as ort

    from legereocr.motores import sesiones

    opciones = sesiones._opciones(ort, 2, False, False)
    assert opciones.intra_op_num_threads == 2
    assert opciones.inter_op_num_threads == 1
    assert opciones.use_per_session_threads is True
    assert opciones.get_session_config_entry("session.intra_op.allow_spinning") == "0"


def test_opciones_sesion_spinning_on_comparte_pool_global(monkeypatch):
    """spinning=True (servidor): threadpool global compartido det/rec/cls."""
    import onnxruntime as ort

    from legereocr.motores import sesiones

    monkeypatch.setattr(sesiones, "_resolver_modo_threading", lambda *_: "global")
    opciones = sesiones._opciones(ort, 4, True, True)
    assert opciones.use_per_session_threads is False

    # si el proceso quedó en modo por-sesión, cae a pool propio sin romper nada
    monkeypatch.setattr(sesiones, "_resolver_modo_threading", lambda *_: "sesion")
    opciones = sesiones._opciones(ort, 4, True, True)
    assert opciones.use_per_session_threads is True
    assert opciones.intra_op_num_threads == 4
    assert opciones.get_session_config_entry("session.intra_op.allow_spinning") == "1"


def test_modo_threading_se_fija_una_vez_por_proceso(monkeypatch):
    """El env de ORT es singleton: la primera sesión decide global o por-sesión."""
    import onnxruntime as ort

    from legereocr.motores import sesiones

    llamadas = []
    monkeypatch.setattr(sesiones, "_modo_threading", None)
    monkeypatch.setattr(ort, "set_global_thread_pool_sizes",
                        lambda *args: llamadas.append(args), raising=False)
    assert sesiones._resolver_modo_threading(ort, True, 4) == "global"
    assert llamadas == [(4, 1)]
    # las siguientes respetan el modo fijado sin reconfigurar nada
    assert sesiones._resolver_modo_threading(ort, False, 2) == "global"
    assert sesiones._resolver_modo_threading(ort, True, 8) == "global"
    assert llamadas == [(4, 1)]

    monkeypatch.setattr(sesiones, "_modo_threading", None)
    assert sesiones._resolver_modo_threading(ort, False, 2) == "sesion"
    assert sesiones._resolver_modo_threading(ort, True, 4) == "sesion"
    assert llamadas == [(4, 1)]                 # nunca se tocó el global


def test_constructores_perezosos_y_perfil():
    """Construir con rutas inexistentes no toca disco; el perfil se respeta."""

    class PerfilFalso:
        intra_op = 2
        arena = False
        rec_batch = 4
        det_limite_lado = 640
        tiling = True

    det = Detector("no_existe.onnx", PerfilFalso())
    assert det._limite == 640 and det._tiling is True
    rec = Reconocedor("no_existe.onnx", None, PerfilFalso())
    assert rec._lote == 4
    ori = Orientacion("no_existe.onnx", "tampoco.onnx", PerfilFalso())
    assert ori._sesion_pagina is None and ori._sesion_linea is None
    # los defaults sanos cuando el perfil no aporta nada
    assert Detector("x.onnx")._limite == 960
    assert Reconocedor("x.onnx")._lote == 8


# ------------------------------- con modelos (slow) -------------------------------

@pytest.mark.slow
@requiere_modelos
def test_crear_sesion_cachea_grafo_optimizado(tmp_path):
    sesion = crear_sesion(RUTA_ORI_LINEA, dir_cache=tmp_path)
    from legereocr.motores.sesiones import EXTENSION_CACHE   # caché firmada: ya no es un .onnx suelto
    cacheados = list(tmp_path.glob(f"ch_PP-LCNet_x0_25_textline_ori_*{EXTENSION_CACHE}"))
    assert len(cacheados) == 1
    mtime = cacheados[0].stat().st_mtime_ns
    entrada = sesion.get_inputs()[0].name
    assert sesion.run(None, {entrada: np.zeros((1, 3, 80, 160),
                                               np.float32)})[0].shape == (1, 2)

    # segunda creación: carga el caché sin reescribirlo
    sesion2 = crear_sesion(RUTA_ORI_LINEA, dir_cache=tmp_path)
    assert cacheados[0].stat().st_mtime_ns == mtime
    assert sesion2.run(None, {entrada: np.zeros((1, 3, 80, 160),
                                                np.float32)})[0].shape == (1, 2)

    # caché corrupto: se descarta y se regenera sin fallar
    cacheados[0].write_bytes(b"basura")
    sesion3 = crear_sesion(RUTA_ORI_LINEA, dir_cache=tmp_path)
    assert sesion3.run(None, {entrada: np.zeros((1, 3, 80, 160),
                                                np.float32)})[0].shape == (1, 2)
    assert cacheados[0].stat().st_size > 1000


@pytest.mark.slow
@requiere_modelos
def test_detector_encuentra_las_tres_lineas(cajas_detectadas, imagen_lineas):
    assert len(cajas_detectadas) >= 3
    alto, ancho = imagen_lineas.shape[:2]
    for caja in cajas_detectadas:
        assert caja.shape == (4, 2) and caja.dtype == np.float32
        assert caja[:, 0].min() >= 0 and caja[:, 0].max() <= ancho
        assert caja[:, 1].min() >= 0 and caja[:, 1].max() <= alto
    ys = [float(c[:, 1].mean()) for c in cajas_detectadas]
    assert ys == sorted(ys), "las cajas deben salir ordenadas arriba-abajo"


@pytest.mark.slow
@requiere_modelos
def test_reconocedor_lee_espanol(lineas_rec):
    assert lineas_rec, "el reconocedor no devolvió líneas"
    esperado = " ".join(LINEAS_ESPERADAS)
    obtenido = " ".join(ln.texto for ln in lineas_rec if ln.texto)
    similitud = SequenceMatcher(None, esperado, obtenido).ratio()
    assert similitud >= 0.6, f"similitud {similitud:.2f}: {obtenido!r}"
    confiables = [ln for ln in lineas_rec if ln.texto]
    assert np.mean([ln.confianza for ln in confiables]) > 0.7


@pytest.mark.slow
@requiere_modelos
def test_posiciones_x_crecientes_y_dentro_de_caja(lineas_rec):
    con_texto = [ln for ln in lineas_rec if len(ln.posiciones_x) >= 2]
    assert con_texto
    for ln in con_texto:
        x0, _, x1, _ = ln.caja
        pos = ln.posiciones_x
        assert all(b >= a for a, b in zip(pos, pos[1:])), ln.texto
        assert pos[0] >= x0 - 1e-6 and pos[-1] <= x1 + 1e-6
        assert len(pos) == len(ln.texto)


@pytest.mark.slow
@requiere_modelos
def test_palabras_consistentes_con_el_texto(lineas_rec):
    multi = [ln for ln in lineas_rec if len(ln.palabras) >= 2]
    assert multi, "ninguna línea con varias palabras"
    for ln in lineas_rec:
        assert [p.texto for p in ln.palabras] == ln.texto.split()
        x0, y0, x1, y1 = ln.caja
        anterior = x0
        for p in ln.palabras:
            px0, py0, px1, py1 = p.caja
            assert x0 - 1e-6 <= px0 < px1 <= x1 + 1e-6
            assert (py0, py1) == (y0, y1)
            assert px0 >= anterior - 1e-6, "las palabras no deben solaparse"
            anterior = px1


@pytest.mark.slow
@requiere_modelos
def test_reconocer_sin_cajas(reconocedor, imagen_lineas):
    assert reconocedor.reconocer(imagen_lineas, []) == []


@pytest.mark.slow
@requiere_modelos
def test_reconocer_con_recortes_precalculados(reconocedor, imagen_lineas,
                                              cajas_detectadas):
    """Pasar los recortes ya warpeados da el MISMO resultado que recalcularlos."""
    from legereocr.motores.reconocimiento import recortar_caja

    recortes = [recortar_caja(imagen_lineas, caja) for caja in cajas_detectadas]
    con = reconocedor.reconocer(imagen_lineas, cajas_detectadas, recortes=recortes)
    sin = reconocedor.reconocer(imagen_lineas, cajas_detectadas)
    assert [ln.texto for ln in con] == [ln.texto for ln in sin]
    assert [ln.caja for ln in con] == [ln.caja for ln in sin]
    with pytest.raises(ValueError, match="misma longitud"):
        reconocedor.reconocer(imagen_lineas, cajas_detectadas, recortes=recortes[:-1])


@pytest.mark.slow
@requiere_modelos
def test_sesion_con_pool_global_ejecuta_en_proceso_limpio():
    """spinning=True de verdad: pool global de ORT + inferencia, en subproceso.

    Va en un proceso aparte a propósito: el modo de threading de ORT se fija
    por proceso, y activar el global aquí condenaría al resto de la suite
    (toda sesión per-session posterior fallaría).
    """
    import subprocess
    import sys

    codigo = (
        "import numpy as np\n"
        "from legereocr.motores.sesiones import crear_sesion\n"
        "class P:\n"
        "    intra_op = 2; arena = False; spinning = True\n"
        f"s = crear_sesion(r'{RUTA_ORI_LINEA}', P())\n"
        "from legereocr.motores import sesiones\n"
        "assert sesiones._modo_threading == 'global', sesiones._modo_threading\n"
        "salida = s.run(None, {s.get_inputs()[0].name:"
        " np.zeros((1, 3, 80, 160), np.float32)})[0]\n"
        "assert salida.shape == (1, 2), salida.shape\n"
        "print('POOL_GLOBAL_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", codigo], capture_output=True,
                          text=True, timeout=180, cwd=RAIZ)
    assert proc.returncode == 0, proc.stderr
    assert "POOL_GLOBAL_OK" in proc.stdout


@pytest.mark.slow
@requiere_modelos
def test_orientacion_pagina_0_y_180(imagen_lineas):
    ori = Orientacion(RUTA_ORI_PAGINA, RUTA_ORI_LINEA)
    # página más poblada: el clasificador de orientación rinde con densidad real
    pagina = _render_lineas(LINEAS_ESPERADAS * 4, alto_por_linea=70, tamano=30)
    assert ori.pagina(pagina) == 0
    assert ori.pagina(np.rot90(pagina, 2).copy()) == 180
    angulo, confianza = ori.pagina_confianza(pagina)
    assert angulo == 0 and confianza >= 0.6


@pytest.mark.slow
@requiere_modelos
def test_orientacion_linea_0_y_180():
    ori = Orientacion(RUTA_ORI_PAGINA, RUTA_ORI_LINEA)
    crop = _render_lineas(["Contrato de prestación de servicios"],
                          ancho=720, alto_por_linea=44, tamano=34, margen=8)
    assert ori.linea(crop) == 0
    assert ori.linea(np.rot90(crop, 2).copy()) == 180
    assert ori.lineas([crop, np.rot90(crop, 2).copy()]) == [0, 180]


@pytest.mark.slow
@requiere_modelos
def test_tiling_en_pagina_grande():
    class PerfilTiling:
        det_limite_lado = 960
        tiling = True

    frases = ["Cláusula primera", "Objeto del contrato",
              "Plazo de ejecución", "Forma de pago"]
    # página 2600x2600 (> 1.6 * 960 en ambos ejes) con una frase por cuadrante,
    # lejos de las juntas del mosaico para no partir líneas
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (2600, 2600), "white")
    dibujo = ImageDraw.Draw(img)
    fuente = _fuente(48)
    posiciones = [(300, 400), (1700, 600), (300, 2000), (1700, 2200)]
    for (x, y), frase in zip(posiciones, frases):
        dibujo.text((x, y), frase, fill="black", font=fuente)
    pagina = np.asarray(img)[:, :, ::-1].copy()

    detector = Detector(RUTA_DET, PerfilTiling())
    cajas = detector.detectar(pagina)
    assert 4 <= len(cajas) <= 8
    envolventes = [(float(c[:, 0].min()), float(c[:, 1].min()),
                    float(c[:, 0].max()), float(c[:, 1].max())) for c in cajas]
    for i in range(len(envolventes)):
        for j in range(i + 1, len(envolventes)):
            assert deteccion._iou_aabb(envolventes[i], envolventes[j]) <= 0.3


@pytest.mark.slow
@requiere_modelos
def test_tiling_linea_cruzando_la_junta_no_se_duplica():
    """Línea más ancha que la franja compartida, cruzando la junta vertical.

    Regresión (revisión): ningún tile la ve completa, cada uno emite un
    fragmento parcial y el dedupe por IoU/contención no los relaciona — el
    tramo de la junta entraba DOS veces al reconocimiento. La fusión por eje
    de línea debe devolver UNA caja que cubra ambos lados de la junta.
    """

    class PerfilTiling:  # tiling activo como en el perfil maximo (simulado)
        det_limite_lado = 960
        tiling = True

    from PIL import Image, ImageDraw

    img = Image.new("RGB", (2600, 2600), "white")
    dibujo = ImageDraw.Draw(img)
    # frase larga cruzando la junta vertical (x=1300) lejos de la horizontal
    dibujo.text((700, 580), "Acta de liquidación definitiva del contrato",
                fill="black", font=_fuente(48))
    pagina = np.asarray(img)[:, :, ::-1].copy()

    cajas = Detector(RUTA_DET, PerfilTiling()).detectar(pagina)

    franja = [c for c in cajas
              if 520 < float(c[:, 1].mean()) < 700
              and float(c[:, 0].min()) < 1300 + deteccion.SOLAPE_TILES
              and float(c[:, 0].max()) > 1300 - deteccion.SOLAPE_TILES]
    # exactamente UNA caja toca la zona de junta en la fila del texto, y
    # cubre de sobra ambos lados (es la línea física, no un fragmento)
    assert len(franja) == 1
    caja = franja[0]
    assert float(caja[:, 0].min()) < 1300 - 200
    assert float(caja[:, 0].max()) > 1300 + 200


def test_parametros_det_v6_solo_aplican_a_su_modelo():
    """v6 usa 0.2/0.45/1.4 (inference.yml); los v5 conservan los suyos."""
    v6 = Detector("modelos/PP-OCRv6_medium_det.onnx")
    assert (v6._umbral_binario, v6._umbral_caja, v6._ratio_unclip) == (0.2, 0.45, 1.4)
    v5 = Detector("modelos/ch_PP-OCRv5_det_server.onnx")
    assert (v5._umbral_binario, v5._umbral_caja, v5._ratio_unclip) == (
        deteccion.UMBRAL_BINARIO, deteccion.UMBRAL_CAJA, deteccion.RATIO_UNCLIP)


def test_postprocesar_umbral_binario_y_unclip_parametrizables():
    mapa = np.zeros((100, 300), np.float32)
    mapa[40:60, 50:250] = 0.25
    assert deteccion.postprocesar(mapa, 1.0, 1.0, 300, 100, umbral_caja=0.2) == []
    cajas = deteccion.postprocesar(mapa, 1.0, 1.0, 300, 100, umbral_caja=0.2,
                                   umbral_binario=0.2)
    assert len(cajas) == 1
    ancha = deteccion.postprocesar(mapa, 1.0, 1.0, 300, 100, umbral_caja=0.2,
                                   umbral_binario=0.2, ratio_unclip=3.0)
    assert np.ptp(ancha[0][:, 1]) > np.ptp(cajas[0][:, 1])

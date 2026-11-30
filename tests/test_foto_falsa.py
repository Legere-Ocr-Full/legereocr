"""Páginas digitales que el diagnóstico tomaba por foto: fondo de color plano y una tabla que llega al borde."""
import cv2
import numpy as np
from PIL import Image, ImageDraw

from legereocr.pre import corregir, diagnosticar, foto


def _digital_gris(alto=769, ancho=1025) -> np.ndarray:
    """Página digital: fondo gris plano (brillo medio, como p0005 de DocLayNet) y una tabla que llega al borde derecho."""
    im = Image.new("RGB", (ancho, alto), (128, 130, 133))
    d = ImageDraw.Draw(im)
    for i in range(14):
        y = 120 + i * 40
        d.rectangle([40, y, ancho - 1, y + 14], fill=(235, 235, 235))
        d.rectangle([60, y + 3, 380 + (i % 4) * 60, y + 10], fill=(30, 30, 30))
        d.rectangle([600, y + 3, ancho - 20, y + 10], fill=(30, 30, 30))
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def test_pagina_digital_de_fondo_plano_no_es_foto():
    img = _digital_gris()
    d = diagnosticar(img)
    assert d["foto"] is False
    assert d["foto_descartada"] == "fondo_de_pagina"
    corr, tr = corregir(img, d)
    assert tr.invertible is True
    assert corr.shape[:2] == img.shape[:2]      # nada recortado ni reescalado


def test_pagina_digital_azul_con_tabla_al_borde():
    im = Image.new("RGB", (745, 1025), (0, 140, 210))
    d = ImageDraw.Draw(im)
    for i in range(20):
        d.rectangle([30, 300 + i * 22, 744, 308 + i * 22], fill=(255, 255, 255))
    img = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    dg = diagnosticar(img)
    assert dg["foto"] is False


def test_validacion_se_apaga(monkeypatch):
    monkeypatch.setenv("LEGERE_FOTO_VALIDAR", "0")
    assert foto.cuadrilatero_dudoso(_digital_gris(), {"esquinas": np.zeros((4, 2)), "ocupacion": 0.3}, 1.0) is None


def test_recto_casi_lleno_no_recorta():
    q = np.array([[20, 20], [780, 22], [778, 900], [18, 898]], np.float32)
    assert foto._recto_casi_lleno(0.8, 1.01, q)
    # con giro o con perspectiva sí hay hoja que enderezar
    giro = np.array([[20, 20], [780, 80], [740, 900], [18, 840]], np.float32)
    assert not foto._recto_casi_lleno(0.8, 1.01, giro)
    assert not foto._recto_casi_lleno(0.8, 1.2, q)


# ---- segunda vuelta (H5): un borde de papel no corta renglones ----

class _DetFalso:
    def __init__(self, cajas):
        self.cajas = cajas

    def detectar(self, img, limite=None):
        return [np.asarray(c, np.float32) for c in self.cajas]


def _caja(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _diapositiva(alto=720, ancho=1280, ruido=False) -> np.ndarray:
    degradado = np.linspace(40, 200, ancho, dtype=np.float32)[None, :, None] * np.ones((alto, 1, 3), np.float32)
    if ruido:
        degradado = degradado + np.random.default_rng(3).normal(0, 12, degradado.shape).astype(np.float32)
    return np.clip(degradado, 0, 255).astype(np.uint8)


_Q = np.array([[300, 100], [1000, 100], [1000, 600], [300, 600]], np.float32)


def test_anillo_liso_degradado_si_textura_no():
    assert foto._anillo_liso(_diapositiva()) >= foto.ANILLO_LISO_MIN
    assert foto._anillo_liso(_diapositiva(ruido=True)) < 0.3


def _con_texto(img, cajas):
    """Dibuja trazos finos (letras) dentro de cada caja."""
    out = img.copy()
    for c in cajas:
        (x0, y0), (x1, y1) = c[0], c[2]
        for x in range(int(x0) + 3, int(x1) - 3, 9):
            cv2.line(out, (x, int(y0) + 4), (x, int(y1) - 4), (255, 255, 255), 2)
    return out


def _hoja_pegada(alto=720, ancho=1280, con_texto_dentro=True) -> np.ndarray:
    """Hoja blanca (esquinas _Q) pegada sobre un fondo gris liso: borde nítido y afuera no hay nada."""
    im = np.full((alto, ancho, 3), 90, np.uint8)
    cv2.fillPoly(im, [_Q.astype(np.int32)], (240, 240, 240))
    if con_texto_dentro:
        for i in range(8):
            cv2.line(im, (340, 150 + 50 * i), (960, 150 + 50 * i), (20, 20, 20), 3)
    return im


def test_renglones_cortados_mide_la_tinta_de_afuera(monkeypatch):
    caja_borde = _caja(100, 300, 500, 340)            # cruza el lado izquierdo (75 % fuera)
    caja_dentro = _caja(400, 200, 900, 230)
    monkeypatch.setattr(foto, "_detector_texto", lambda modelos_dir=None: _DetFalso([caja_borde, caja_dentro]))
    # afuera es relleno liso: el renglón termina en el borde (foto pegada)
    r = foto.renglones_cortados(_hoja_pegada(), _Q)
    assert r["renglones"] == 2 and r["cruzan"] == 1 and r["tinta"] < 0.05
    # el texto sigue afuera (diapositiva): tinta alta
    r = foto.renglones_cortados(_con_texto(_diapositiva(), [caja_borde]), _Q)
    assert r["cruzan"] == 1 and r["tinta"] >= foto.TINTA_MIN


def test_texto_que_sigue_afuera_descarta_el_cuadrilatero(monkeypatch):
    caja = _caja(100, 300, 500, 340)
    img = _con_texto(_hoja_pegada(), [caja])         # borde nítido, pero el texto continúa afuera
    monkeypatch.setattr(foto, "_detector_texto", lambda modelos_dir=None: _DetFalso([caja]))
    assert foto.cuadrilatero_dudoso(img, {"esquinas": _Q, "ocupacion": 0.4}, 1.2) == "renglones_cortados"


def test_foto_pegada_sobre_fondo_liso_conserva_el_cuadrilatero(monkeypatch):
    img = _hoja_pegada()
    pag = {"esquinas": _Q, "ocupacion": 0.4}
    # renglones pegados al borde (la caja del detector se asoma un poco) pero afuera no hay tinta
    cajas = [_caja(290, 150 + 50 * i - 12, 700, 150 + 50 * i + 12) for i in range(8)]
    monkeypatch.setattr(foto, "_detector_texto", lambda modelos_dir=None: _DetFalso(cajas))
    assert foto._nitidez_cuadrilatero(img, _Q) >= 0.9
    assert foto.cuadrilatero_dudoso(img, pag, 1.2) is None
    # portada de la hoja con 2 renglones (regla de portada retirada): sigue siendo foto
    monkeypatch.setattr(foto, "_detector_texto", lambda modelos_dir=None: _DetFalso(cajas[:2]))
    assert foto.cuadrilatero_dudoso(img, pag, 1.2) is None


def test_borde_sin_filo_en_diapositiva_no_es_hoja(monkeypatch):
    # el cuadrilátero corta un degradado: no hay borde de papel en ningún lado
    img = _diapositiva()
    assert foto._nitidez_cuadrilatero(img, _Q) < foto.NITIDEZ_MIN
    monkeypatch.setattr(foto, "_detector_texto", lambda modelos_dir=None: _DetFalso([]))
    assert foto.cuadrilatero_dudoso(img, {"esquinas": _Q, "ocupacion": 0.4}, 1.2) == "borde_sin_filo"


def test_fondo_con_textura_no_corre_el_detector(monkeypatch):
    def _no(modelos_dir=None):
        raise AssertionError("el detector no debe correr con anillo texturado")
    monkeypatch.setattr(foto, "_detector_texto", _no)
    assert foto.cuadrilatero_dudoso(_diapositiva(ruido=True), {"esquinas": _Q, "ocupacion": 0.4}, 1.2) is None


def test_sin_modelo_de_deteccion_una_hoja_nitida_sigue_siendo_foto(monkeypatch):
    monkeypatch.setattr(foto, "_detector_texto", lambda modelos_dir=None: None)
    assert foto.cuadrilatero_dudoso(_hoja_pegada(), {"esquinas": _Q, "ocupacion": 0.4}, 1.2) is None


# ---- cuarta vuelta (H10, H13): foto pegada con estadística de cámara adentro; interruptor LEGERE_FOTO_VALIDAR2 ----

def _foto_pegada_con_camara(ruido=True) -> np.ndarray:
    """Fondo liso afuera; adentro del cuadrilátero textura y ruido de sensor (sintéticos, semilla fija)."""
    rng = np.random.default_rng(7)
    im = np.full((720, 1280, 3), 90, np.uint8)
    m = np.zeros((720, 1280), np.uint8)
    cv2.fillPoly(m, [_Q.astype(np.int32)], 255)
    base = cv2.GaussianBlur(rng.normal(150, 40, (720, 1280)).astype(np.float32), (0, 0), 3)
    interior = base[..., None] + (rng.normal(0, 4, (720, 1280, 3)) if ruido else 0)
    im[m > 0] = np.clip(interior, 0, 255).astype(np.uint8)[m > 0]
    return im


def test_interior_de_foto_distingue_camara_de_relleno_digital():
    assert foto.interior_de_foto(_foto_pegada_con_camara(), _Q)
    assert not foto.interior_de_foto(_diapositiva(), _Q)          # degradado limpio
    assert not foto.interior_de_foto(_hoja_pegada(), _Q)          # relleno plano con renglones


def test_foto_pegada_con_borde_de_diapositiva_se_conserva_con_h10(monkeypatch):
    img = _con_texto(_foto_pegada_con_camara(), [_caja(100, 300, 500, 340)])   # el texto sigue afuera: sin H10 se descartaría
    monkeypatch.setattr(foto, "_detector_texto", lambda modelos_dir=None: _DetFalso([_caja(100, 300, 500, 340)]))
    pag = {"esquinas": _Q, "ocupacion": 0.4}
    monkeypatch.setenv("LEGERE_FOTO_VALIDAR2", "1")
    assert foto.cuadrilatero_dudoso(img, pag, 1.2) is None


def test_validar2_apagado_no_aplica_reglas_de_borde(monkeypatch):
    monkeypatch.setattr(foto, "_detector_texto", lambda modelos_dir=None: _DetFalso([]))
    pag = {"esquinas": _Q, "ocupacion": 0.4}
    monkeypatch.setenv("LEGERE_FOTO_VALIDAR2", "1")
    assert foto.cuadrilatero_dudoso(_diapositiva(), pag, 1.2) == "borde_sin_filo"
    monkeypatch.setenv("LEGERE_FOTO_VALIDAR2", "0")
    assert foto.cuadrilatero_dudoso(_diapositiva(), pag, 1.2) is None


# ---- quinta vuelta (H2): papel sobre fondo liso, segmentado por distancia al fondo ----

def _recibo_sobre_mesa(fondo=(60, 70, 55), grados=20.0, lado=0.35):
    """Recibo sintético (papel claro con renglones) girado sobre una mesa lisa con degradado y ruido leve. Devuelve (img, esquinas)."""
    H, W = 1200, 1600
    rng = np.random.default_rng(7)
    mesa = np.empty((H, W, 3), np.float32)
    mesa[:] = np.array(fondo, np.float32)
    mesa += np.linspace(-6, 6, W)[None, :, None] + rng.normal(0, 1.0, mesa.shape)
    ph, pw = int(lado * 2 * H * 0.5 * 1.2), int(lado * W * 0.5)
    papel = np.full((ph, pw, 3), 225, np.uint8)
    for y in range(20, ph - 20, 22):
        cv2.rectangle(papel, (15, y), (pw - 15 - (y % 5) * 9, y + 6), (40, 40, 40), -1)
    M = cv2.getRotationMatrix2D((pw / 2, ph / 2), grados, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(ph * sin + pw * cos), int(ph * cos + pw * sin)
    M[0, 2] += nw / 2 - pw / 2
    M[1, 2] += nh / 2 - ph / 2
    rot = cv2.warpAffine(papel, M, (nw, nh), flags=cv2.INTER_LINEAR)
    mk = cv2.warpAffine(np.full((ph, pw), 255, np.uint8), M, (nw, nh))
    x0, y0 = 900, 150          # el papel queda DESCENTRADO: la semilla central de GrabCut ya no cae sobre él
    a = (mk.astype(np.float32) / 255)[..., None]
    mesa[y0:y0 + nh, x0:x0 + nw] = mesa[y0:y0 + nh, x0:x0 + nw] * (1 - a) + rot.astype(np.float32) * a
    esq = (M @ np.array([[0, 0, 1], [pw, 0, 1], [pw, ph, 1], [0, ph, 1]], float).T).T + [x0, y0]
    return np.clip(mesa, 0, 255).astype(np.uint8), esq.astype(np.float32)


def _iou(img, q1, q2):
    m1 = np.zeros(img.shape[:2], np.uint8)
    m2 = m1.copy()
    cv2.fillPoly(m1, [np.round(q1).astype(np.int32)], 1)
    cv2.fillPoly(m2, [np.round(q2).astype(np.int32)], 1)
    return float((m1 & m2).sum() / max(1, (m1 | m2).sum()))


def test_recibo_descentrado_sobre_mesa_lisa_se_segmenta_entero(monkeypatch):
    img, esq = _recibo_sobre_mesa()
    monkeypatch.setenv("LEGERE_FOTO_FONDO_LISO", "1")
    r = foto.detectar_foto(img)
    assert r["foto"] and r.get("foto_fondo_liso")
    assert _iou(img, np.array(r["foto_esquinas"], np.float32), esq) >= 0.93


def test_fondo_liso_apagado_vuelve_a_grabcut(monkeypatch):
    img, _ = _recibo_sobre_mesa()
    monkeypatch.setenv("LEGERE_FOTO_FONDO_LISO", "0")
    assert not foto.detectar_foto(img).get("foto_fondo_liso")


def test_diapositiva_de_fondo_liso_no_entra_por_el_camino_de_papel():
    """El contenido de una diapositiva (texto y formas sobre fondo plano) no es una mancha maciza: no es un papel."""
    assert foto._papel_sobre_fondo_liso(_diapositiva()) is None


def test_corregir_foto_recorta_al_papel_antes_de_uvdoc(monkeypatch):
    img, esq = _recibo_sobre_mesa()
    monkeypatch.setenv("LEGERE_FOTO_FONDO_LISO", "1")
    monkeypatch.setenv("LEGERE_FOTO_CURVATURA", "0")        # sin modelo: solo el recorte
    d = foto.detectar_foto(img)
    salida, pasos = foto.corregir_foto(img, d)
    assert pasos == ["recorte_papel"]
    assert salida.shape[0] < img.shape[0] * 0.8 and salida.shape[1] < img.shape[1] * 0.8
    x0, y0, x1, y1 = d["foto_recorte"]
    assert x0 <= esq[:, 0].min() and y0 <= esq[:, 1].min() and x1 >= esq[:, 0].max() and y1 >= esq[:, 1].max()   # el papel entra completo


def test_figura_recta_sobre_fondo_oscuro_no_es_un_papel(monkeypatch):
    """Una figura rectangular alineada con los ejes (bandera, portada, gráfico dentro de una diapositiva oscura) no entra por el camino del
    papel sobre fondo liso: ese camino exige una inclinación de al menos FONDO_LISO_INCLINACION_MIN grados."""
    monkeypatch.setenv("LEGERE_FOTO_FONDO_LISO", "1")
    img, _ = _recibo_sobre_mesa(grados=0.0)
    assert foto._papel_sobre_fondo_liso(img) is None
    img, _ = _recibo_sobre_mesa(grados=20.0)
    assert foto._papel_sobre_fondo_liso(img) is not None

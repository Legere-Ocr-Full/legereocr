"""Orientación de página verificada con el reconocedor: el giro de 180° solo si el rec lee mejor girado."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr import Legere
from legereocr.motores import giro
from legereocr.motores.orientacion import Orientacion

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
requiere_modelos = pytest.mark.skipif(
    not all((MODELOS / n).exists() for n in (
        "ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx", "rec_latin_charset.txt",
        "PP-LCNet_x1_0_doc_ori.onnx", "ch_PP-LCNet_x0_25_textline_ori.onnx")),
    reason="modelos/ no descargados")

LINEAS = ["ACTA DE INICIO DEL SERVICIO", "Informe de actividades del periodo",
          "El responsable entregara los informes mensuales", "Plazo de ejecucion: doce meses calendario"]


def _pagina(girada=False):
    img = Image.new("RGB", (1400, 600), "white")
    d = ImageDraw.Draw(img)
    fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 44)
    for i, t in enumerate(LINEAS):
        d.text((70, 60 + 120 * i), t, fill="black", font=fuente)
    return img.rotate(180) if girada else img


def test_sin_lineas_alargadas_no_se_gira():
    class Nada:
        def reconocer(self, *a, **k):
            raise AssertionError("no debe reconocer sin evidencia")
    cuadrada = np.array([[0, 0], [40, 0], [40, 40], [0, 40]], np.float32)
    r = giro.verificar_giro_180(np.zeros((100, 100, 3), np.uint8), [cuadrada], Nada())
    assert r["girar"] is False and r["lineas"] == 0


def test_kill_switch(monkeypatch):
    assert giro.giro_verificado_activo()
    monkeypatch.setenv("LEGERE_GIRO_VERIFICADO", "0")
    assert not giro.giro_verificado_activo()


@pytest.mark.slow
@requiere_modelos
def test_pagina_boca_abajo_se_gira_y_derecha_con_falsa_alarma_no(tmp_path, monkeypatch):
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1)
    boca_abajo = tmp_path / "abajo.png"
    _pagina(girada=True).save(boca_abajo)
    d = ocr.analizar(boca_abajo).paginas[0]
    assert d.diagnostico["orientacion_grados"] == 180
    assert d.diagnostico["orientacion_verificada"] is True
    assert "ACTA" in " ".join(ln.texto for ln in d.lineas).upper()

    derecha = tmp_path / "derecha.png"
    _pagina().save(derecha)
    monkeypatch.setattr(Orientacion, "pagina", lambda self, img: 180)     # falsa alarma del clasificador
    monkeypatch.setattr(Orientacion, "pagina_probs", lambda self, img: np.array([0.1, 0.0, 0.9, 0.0]))
    p = ocr.analizar(derecha).paginas[0]
    assert p.diagnostico["orientacion_grados"] == 0
    assert p.diagnostico["orientacion_verificada"] is False               # el rec rechazó el giro
    assert "ACTA" in " ".join(ln.texto for ln in p.lineas).upper()

    monkeypatch.setenv("LEGERE_GIRO_VERIFICADO", "0")                     # kill-switch: se confía en el clasificador
    ciega = ocr.analizar(derecha).paginas[0]
    assert ciega.diagnostico["orientacion_grados"] == 180


@pytest.mark.slow
@requiere_modelos
@pytest.mark.parametrize("grados", [90, 270])
def test_pagina_de_lado_se_endereza(tmp_path, grados):
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1)
    ruta = tmp_path / f"lado{grados}.png"
    _pagina().rotate(grados, expand=True).save(ruta)
    d = ocr.analizar(ruta).paginas[0]
    assert d.diagnostico["orientacion_grados"] in (90, 270)
    assert "ACTA" in " ".join(ln.texto for ln in d.lineas).upper()


# --- decisión de orientación sin modelos (clasificador, detector y reconocedor simulados) ---

CAJA_ANCHA = np.array([[10, 10], [310, 10], [310, 40], [10, 40]], np.float32)
CAJA_ALTA = np.array([[10, 10], [40, 10], [40, 310], [10, 310]], np.float32)


class _Linea:
    def __init__(self, confianza):
        self.confianza = confianza
        self.texto = "linea de texto de prueba"


class _Rec:
    """Devuelve conf_directa en la lectura directa y conf_girada en la invertida (así las pide giro.py)."""

    def __init__(self, directa, girada):
        self.valores = [directa, girada]
        self.llamadas = 0

    def reconocer(self, img, cajas, recortes=None):
        v = self.valores[self.llamadas % 2]
        self.llamadas += 1
        return [_Linea(v) for _ in cajas]


class _Ori:
    def __init__(self, probs):
        self.probs = np.array(probs)

    def pagina_probs(self, img):
        return self.probs


IMG = np.full((400, 400, 3), 255, np.uint8)


def test_candidato_giro_segun_probabilidades():
    assert giro.candidato_giro([0.95, 0.02, 0.02, 0.01]) == 0
    assert giro.candidato_giro([0.81, 0.1, 0.05, 0.04]) == 0
    assert giro.candidato_giro([0.52, 0.03, 0.41, 0.04]) == 180      # derecha dudosa con alternativa seria
    assert giro.candidato_giro([0.54, 0.23, 0.16, 0.07]) == 90
    assert giro.candidato_giro([0.70, 0.10, 0.10, 0.10]) == 0        # dudosa pero sin alternativa seria
    assert giro.candidato_giro([0.05, 0.57, 0.03, 0.35]) == 90       # confianza baja pero no es 0: se verifica


def test_pagina_derecha_segura_no_paga_nada():
    def detectar(im):
        raise AssertionError("no debe detectar")
    angulo, diag = giro.decidir_orientacion(IMG, _Ori([0.97, 0.01, 0.01, 0.01]), detectar, _Rec(0.9, 0.1))
    assert angulo == 0 and diag == {}


def test_lateral_confirmado_y_opuesto_y_falso():
    detectar = lambda im: [CAJA_ANCHA]
    ang, diag = giro.decidir_orientacion(IMG, _Ori([0.05, 0.9, 0.03, 0.02]), detectar, _Rec(0.95, 0.30))
    assert ang == 90 and diag["orientacion_verificada"] is True and diag["orientacion_candidato"] == 90
    # el clasificador dijo 270 pero el texto quedó de cabeza al girar: el giro correcto es el opuesto
    ang, _ = giro.decidir_orientacion(IMG, _Ori([0.05, 0.02, 0.03, 0.9]), detectar, _Rec(0.30, 0.95))
    assert ang == 90
    ang, _ = giro.decidir_orientacion(IMG, _Ori([0.05, 0.02, 0.03, 0.9]), detectar, _Rec(0.95, 0.30))
    assert ang == 270
    # falsa alarma: ninguna lectura es confiable
    ang, diag = giro.decidir_orientacion(IMG, _Ori([0.3, 0.6, 0.05, 0.05]), detectar, _Rec(0.30, 0.25))
    assert ang == 0 and diag["orientacion_verificada"] is False
    # falsa alarma: girar deja las líneas verticales (no alargadas) -> sin evidencia, no se gira
    ang, diag = giro.decidir_orientacion(IMG, _Ori([0.3, 0.6, 0.05, 0.05]), lambda im: [CAJA_ALTA], _Rec(0.9, 0.1))
    assert ang == 0 and diag["orientacion_conf_directa"] is None


def test_180_derecha_dudosa_se_rescata_y_la_falsa_alarma_no():
    detectar = lambda im: [CAJA_ANCHA]
    ang, _ = giro.decidir_orientacion(IMG, _Ori([0.52, 0.03, 0.41, 0.04]), detectar, _Rec(0.2, 0.9))
    assert ang == 180
    ang, _ = giro.decidir_orientacion(IMG, _Ori([0.52, 0.03, 0.41, 0.04]), detectar, _Rec(0.95, 0.3))
    assert ang == 0


def test_la_verificacion_corta_cuando_la_diferencia_es_clara():
    rec = _Rec(0.95, 0.20)
    giro.verificar_giro_180(IMG, [CAJA_ANCHA] * 12, rec)
    assert rec.llamadas == 2                  # un solo lote de 4 (una lectura directa y una invertida)
    rec = _Rec(0.60, 0.58)                    # empate: se leen las 12 líneas (3 lotes)
    r = giro.verificar_giro_180(IMG, [CAJA_ANCHA] * 12, rec)
    assert rec.llamadas == 6 and r["lineas"] == 12 and r["girar"] is False


def test_compuerta_de_masa_lateral(monkeypatch):
    """Página derecha: mucho texto en línea tal cual y casi nada en la candidata -> no se gira, sin leer nada."""
    ancha = lambda y: np.array([[0, y], [400, y], [400, y + 20], [0, y + 20]], np.float32)  # noqa: E731
    alta = np.array([[0, 0], [20, 0], [20, 400], [0, 400]], np.float32)
    img = np.zeros((500, 500, 3), np.uint8)

    class Nada:
        def reconocer(self, *a, **k):
            raise AssertionError("la compuerta de masa debe cortar antes de leer")
    # detectar(girada) devuelve una sola línea ancha; detectar(img) devuelve diez
    llamadas = []

    def detectar(im):
        llamadas.append(1)
        return [ancha(0)] if len(llamadas) == 1 else [ancha(30 * i) for i in range(10)]
    r = giro.verificar_giro_lateral(img, 270, detectar, Nada(), prob=0.4)
    assert r["angulo"] == 0 and r.get("razon") == "masa"
    assert giro.masa_texto([alta]) == 0.0 and giro.masa_texto([ancha(0)]) == 400.0
    monkeypatch.setenv("LEGERE_GIRO_MASA", "0")
    assert not giro.masa_activa()


def _foto_de_lado():
    """Página de 300x500 cuyas líneas solo quedan en línea al girarla 90°: el detector depende de la forma."""
    ancha = np.array([[0, 0], [400, 0], [400, 20], [0, 20]], np.float32)
    alta = np.array([[0, 0], [20, 0], [20, 400], [0, 400]], np.float32)
    detectar = lambda im: [ancha] * 8 if im.shape[0] < im.shape[1] else [alta]  # noqa: E731
    return np.zeros((500, 300, 3), np.uint8), detectar


def test_foto_lateral_que_el_clasificador_toma_por_180_se_rescata(monkeypatch):
    img, detectar = _foto_de_lado()
    probs = [0.09, 0.04, 0.51, 0.36]            # el caso real: candidato 180, rechazado por leer bien tal cual
    ang, diag = giro.decidir_orientacion(img, _Ori(probs), detectar, _Rec(0.95, 0.30))
    assert ang == 90 and diag["orientacion_verificada"] is True
    ang, _ = giro.decidir_orientacion(img, _Ori(probs), detectar, _Rec(0.30, 0.95))
    assert ang == 270                           # leída de cabeza girada 90 -> el giro correcto es el opuesto
    monkeypatch.setenv("LEGERE_GIRO_MASA", "0")  # kill-switch: vuelve al comportamiento anterior
    ang, _ = giro.decidir_orientacion(img, _Ori(probs), detectar, _Rec(0.95, 0.30))
    assert ang == 0


def test_180_derecho_no_se_rescata_como_lateral():
    """Página derecha con 180 rechazado: girada 90° no gana masa, así que no hay lectura extra ni giro."""
    ancha = np.array([[0, 0], [400, 0], [400, 20], [0, 20]], np.float32)
    alta = np.array([[0, 0], [20, 0], [20, 400], [0, 400]], np.float32)
    detectar = lambda im: [ancha] * 8 if im.shape[0] > im.shape[1] else [alta]  # noqa: E731
    img = np.zeros((500, 300, 3), np.uint8)
    ang, _ = giro.decidir_orientacion(img, _Ori([0.09, 0.04, 0.51, 0.36]), detectar, _Rec(0.95, 0.30))
    assert ang == 0


def test_lateral_falso_con_texto_en_linea_cae_a_verificar_180():
    """Candidato 90 de una página en realidad de cabeza: girada 90° no hay líneas; se verifica 180 con lo ya detectado."""
    ancha = np.array([[0, 0], [400, 0], [400, 20], [0, 20]], np.float32)
    alta = np.array([[0, 0], [20, 0], [20, 400], [0, 400]], np.float32)
    detectar = lambda im: [ancha] * 8 if im.shape[0] > im.shape[1] else [alta]  # noqa: E731
    img = np.zeros((500, 300, 3), np.uint8)
    ang, _ = giro.decidir_orientacion(img, _Ori([0.03, 0.55, 0.30, 0.12]), detectar, _Rec(0.2, 0.9))
    assert ang == 180


@pytest.fixture(autouse=True)
def _sin_contra0(monkeypatch):
    """Estas pruebas aíslan la verificación clásica (stubs con estado por orden de llamada); la comparación contra
    0° tiene las suyas en ``test_giro_contra0.py``."""
    monkeypatch.setenv("LEGERE_GIRO_CONTRA0", "0")

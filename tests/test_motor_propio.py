"""``LEGERE_MOTOR=propio``: el rec corre en la extensión ``tesela`` a ancho exacto.

Sin el módulo solo se prueba el error claro y la validación del valor; con el módulo (PYTHONPATH al
.pyd), el reconocedor da el mismo texto que ONNX Runtime sobre líneas sintéticas.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from legereocr.motores import extension_nativa

from legereocr.perfiles import resolver_perfil

HAY_MODULO = extension_nativa.disponible()
from tests._modelos import dir_modelos  # noqa: E402
MODELO = dir_modelos() / "latin_PP-OCRv5_rec_mobile.onnx"
HW = {"hilos_logicos": 8, "nucleos_fisicos": 4, "ram_disponible_mb": 16000, "ram_total_mb": 32000, "vnni": False}


def test_motor_propio_es_valor_valido_y_sin_modulo_falla_claro(monkeypatch):
    monkeypatch.setenv("LEGERE_MOTOR", "propio")
    monkeypatch.setitem(sys.modules, "tesela", None)    # como si no estuviera instalado
    monkeypatch.setitem(sys.modules, "tesela", None)
    monkeypatch.setitem(sys.modules, "motor_propio", None)
    with pytest.raises(RuntimeError, match="tesela"):
        resolver_perfil("equilibrado", hw=dict(HW))


def test_motor_por_defecto_no_es_propio(monkeypatch):
    monkeypatch.delenv("LEGERE_MOTOR", raising=False)
    assert resolver_perfil("equilibrado", hw=dict(HW)).motor == "auto"


def _linea(texto: str, ancho: int) -> np.ndarray:
    img = np.full((60, ancho, 3), 255, np.uint8)
    cv2.putText(img, texto, (6, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2, cv2.LINE_AA)
    return img


@pytest.mark.skipif(not HAY_MODULO or not MODELO.is_file(), reason="sin el módulo tesela o sin el modelo")
@pytest.mark.slow
def test_propio_da_el_mismo_texto_que_ort(monkeypatch):
    from legereocr.motores.reconocimiento import Reconocedor

    monkeypatch.setenv("LEGERE_MOTOR", "ort")
    ort = resolver_perfil("equilibrado", hw=dict(HW))
    monkeypatch.setenv("LEGERE_MOTOR", "propio")
    propio = resolver_perfil("equilibrado", hw=dict(HW))
    recortes = [_linea("Contrato 202600000926", 520), _linea("NIT 900.123.456-7", 400), _linea("Hola", 130)]
    cajas = [np.array([[0, 0], [r.shape[1], 0], [r.shape[1], 60], [0, 60]], np.float32) for r in recortes]
    a = Reconocedor(MODELO, perfil=ort)
    b = Reconocedor(MODELO, perfil=propio)
    try:
        la = a.reconocer(None, cajas, recortes=recortes, devolver_logits=True)
        lb = b.reconocer(None, cajas, recortes=recortes, devolver_logits=True)
    finally:
        a._cerrar()
        b._cerrar()
    assert [l.texto for l in la] == [l.texto for l in lb]
    # Por defecto (LEGERE_PROPIO_RELLENO=lote) el propio usa el MISMO lienzo que ORT: de ahí sale el texto idéntico.
    assert [l.ctc.ancho_lote for l in lb] == [l.ctc.ancho_lote for l in la]
    assert [l.ctc.ancho_contenido for l in lb] == [l.ctc.ancho_contenido for l in la]


@pytest.mark.skipif(not HAY_MODULO or not MODELO.is_file(), reason="sin el módulo tesela o sin el modelo")
def test_propio_exacto_no_rellena(monkeypatch):
    from legereocr.motores.reconocimiento import Reconocedor

    monkeypatch.setenv("LEGERE_MOTOR", "propio")
    monkeypatch.setenv("LEGERE_PROPIO_RELLENO", "exacto")
    recortes = [_linea("Contrato 202600000926", 520), _linea("NIT 900.123.456-7", 400), _linea("Hola", 130)]
    cajas = [np.array([[0, 0], [r.shape[1], 0], [r.shape[1], 60], [0, 60]], np.float32) for r in recortes]
    b = Reconocedor(MODELO, perfil=resolver_perfil("equilibrado", hw=dict(HW)))
    try:
        lb = b.reconocer(None, cajas, recortes=recortes, devolver_logits=True)
    finally:
        b._cerrar()
    assert all(l.ctc is not None and l.ctc.ancho_lote == l.ctc.ancho_contenido for l in lb)


DET = dir_modelos() / "PP-OCRv6_tiny_det.onnx"


@pytest.mark.skipif(not HAY_MODULO or not DET.is_file(), reason="sin el módulo tesela o sin el detector")
@pytest.mark.slow
def test_det_propio_da_el_mismo_mapa_que_ort():
    import onnxruntime as ort
    from legereocr.motores.deteccion import _SesionDetPropia

    x = np.random.default_rng(0).standard_normal((1, 3, 96, 160)).astype(np.float32) * 0.5
    propio = _SesionDetPropia(DET, 2).run(None, {"x": x})[0]
    sesion = ort.InferenceSession(str(DET), providers=["CPUExecutionProvider"])
    ref = sesion.run(None, {sesion.get_inputs()[0].name: x})[0]
    assert propio.shape == ref.shape == (1, 1, 96, 160)
    assert float(np.abs(propio - ref).max()) < 1e-3


# ---- LEGERE_MOTOR=pagina: la página de texto en una sola llamada nativa ----


def test_motor_pagina_es_valor_valido_y_sin_modulo_falla_claro(monkeypatch):
    monkeypatch.setenv("LEGERE_MOTOR", "pagina")
    monkeypatch.setitem(sys.modules, "tesela", None)
    monkeypatch.setitem(sys.modules, "motor_propio", None)
    with pytest.raises(RuntimeError, match="tesela"):
        resolver_perfil("equilibrado", hw=dict(HW))


@pytest.mark.skipif(not HAY_MODULO, reason="sin el módulo tesela")
def test_motor_pagina_con_modulo_queda_en_el_perfil(monkeypatch):
    monkeypatch.setenv("LEGERE_MOTOR", "pagina")
    assert resolver_perfil("equilibrado", hw=dict(HW)).motor == "pagina"


def test_motor_valor_desconocido_sigue_rechazado(monkeypatch):
    monkeypatch.setenv("LEGERE_MOTOR", "paginas")
    assert resolver_perfil("equilibrado", hw=dict(HW)).motor == "auto"     # se ignora y queda el valor de siempre


def test_lineas_de_reconstruye_orden_y_dudosas():
    from legereocr.motores.pagina_nativa import lineas_de

    env = (0.0, 0.0, 40.0, 10.0)
    detalle = [(["h", "o", "l", "a"], [0.9, 0.9, 0.9, 0.9], np.array([1, 2, 3, 4]), 8, 8, 8, env)]
    res = {
        "cajas": np.array([[0, 0, 40, 10], [0, 20, 40, 30], [0, 40, 40, 50]], dtype=np.float64),
        "textos": ["hola", "hola", "dudosa"],
        "confianzas": [0.9, 0.9, 0.4],
        "detalles": [detalle, detalle, detalle],
        "n_dudosas": 1,
        "n_volteadas": 0,
    }
    todas, n_dud, n_vol = lineas_de(res)
    assert (n_dud, n_vol) == (1, 0)
    assert [lin.texto for lin in todas] == ["hola", "hola", "dudosa"]
    assert [lin.orden for lin in todas] == [0, 1, 2]      # las dudosas siguen a las buenas
    assert all(lin.palabras for lin in todas)


def test_gate_pagina_no_aplica_si_el_perfil_no_es_pagina(monkeypatch):
    from legereocr import Legere

    monkeypatch.delenv("LEGERE_MOTOR", raising=False)
    lg = Legere()
    try:
        assert lg._pagina_nativa_aplica(None) is False
    finally:
        lg.cerrar()


def _hay_modelos_pagina() -> bool:
    import os
    carpeta = Path(os.environ.get("LEGERE_MODELOS") or MODELO.parent)
    return all((carpeta / n).is_file() for n in ("PP-OCRv6_tiny_det.onnx", "latin_PP-OCRv5_rec_mobile.onnx",
                                                 "ch_PP-LCNet_x0_25_textline_ori.onnx"))


@pytest.mark.skipif(not HAY_MODULO or not _hay_modelos_pagina(), reason="sin el módulo tesela o sin los modelos")
@pytest.mark.slow
def test_pagina_nativa_da_el_mismo_texto_que_ort(monkeypatch, tmp_path):
    from legereocr import Legere

    img = np.full((420, 900, 3), 255, np.uint8)
    for i, t in enumerate(["CONTRATO DE PRESTACION DE SERVICIOS", "Numero 202600000926 del año 2026", "Valor total 1.250.000"]):
        cv2.putText(img, t, (30, 90 + 110 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2, cv2.LINE_AA)
    ruta = tmp_path / "hoja.png"
    cv2.imwrite(str(ruta), img)
    textos = {}
    for motor in ("ort", "pagina"):
        monkeypatch.setenv("LEGERE_MOTOR", "pagina" if motor == "pagina" else "ort")
        with Legere() as lg:
            textos[motor] = [lin.texto for lin in lg.analizar(str(ruta)).paginas[0].lineas]
    assert textos["pagina"] == textos["ort"]


def test_extension_solo_importa_tesela_con_version(monkeypatch):
    """El nombre viejo ``motor_propio`` ya no se importa y ``tesela`` debe traer ``__version__``."""
    import types
    viejo, nuevo = types.ModuleType("motor_propio"), types.ModuleType("tesela")
    nuevo.__version__ = "0.0.1"
    monkeypatch.setitem(sys.modules, "tesela", None)
    monkeypatch.setitem(sys.modules, "motor_propio", viejo)
    with pytest.raises(ImportError):
        extension_nativa.importar()
    monkeypatch.setitem(sys.modules, "tesela", nuevo)
    assert extension_nativa.importar() is nuevo

"""Tests del escalafón de página entera y de la receta sauvola.

Tres niveles:

* sin modelos: interruptor ``_nivel2_activo`` (entorno/perfil), criterio de
  selección ``_gana_nivel2`` y la receta ``sauvola`` (pura, cv2/numpy);
* con modelos (``slow``): el escalafón se dispara en una página sintética
  degradada (prop_conf_baja > 0.35), NO se dispara en una limpia, jamás
  empeora el resultado, y ``LEGERE_NIVEL2=0`` / el tope de tiempo lo apagan.

Fixture calibrada con el modelo real (jun 2026): texto Arial 15 px con
GaussianBlur 2.8 produce prop_conf_baja > 0.75 de forma estable (3/3 corridas;
re-calibrada tras la revisión — el score "slow" del detector lee mejor la página
borrosa y con blur 1.2 la proporción caía a 0.33, bajo el disparador) y
banderas lavada+bajo_contraste — la receta nivel 2 difiere de la nivel 1
(CLAHE clip 3.0 frente a 2.0), condición necesaria para que el reintento no
se omita como no-op. Re-calibrada en oct 2026 al dejar la gamma de solo
aclarar y medir el contraste sobre la tinta: con blur 1.4 el pre ya no
empeora la página (prop_conf_baja 0.0); el plateau 2.4–3.0 da > 0.75 estable
y 2.8 es el centro (lavada + bajo_contraste).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import legereocr.api as api
from legereocr import Legere
from legereocr.api import _gana_nivel2, _IntentoOcr, _nivel2_activo
from legereocr.pre import sauvola
from legereocr.tipos import Linea

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
_ARCHIVOS_MODELOS = (
    "ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx",
    "rec_latin_charset.txt", "PP-LCNet_x1_0_doc_ori.onnx",
    "ch_PP-LCNet_x0_25_textline_ori.onnx",
)
requiere_modelos = pytest.mark.skipif(
    not all((MODELOS / n).exists() for n in _ARCHIVOS_MODELOS),
    reason="modelos/ no descargados")

LINEAS_DEGRADADAS = [
    "ACTA DE INICIO DEL CONTRATO",
    "Contrato No. 202600000926 de 2020",
    "El contratista entregara los informes mensuales",
    "Valor del contrato: $25.000.000 de pesos",
    "Supervision a cargo de la oficina juridica",
    "Plazo de ejecucion: doce meses calendario",
]


def _render(lineas: list[str], tamano: int, blur: float = 0.0,
            ancho: int = 900, alto_por_linea: int = 33,
            margen: int = 30) -> Image.Image:
    alto = margen * 2 + alto_por_linea * len(lineas)
    img = Image.new("RGB", (ancho, alto), "white")
    dibujo = ImageDraw.Draw(img)
    fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", tamano)
    for i, texto in enumerate(lineas):
        dibujo.text((margen, margen + i * alto_por_linea), texto,
                    fill="black", font=fuente)
    return img.filter(ImageFilter.GaussianBlur(blur)) if blur else img


# ------------------------------- sin modelos -------------------------------

def test_nivel2_activo_entorno_manda_sobre_perfil(monkeypatch):
    """LEGERE_NIVEL2 pisa al perfil en ambos sentidos; sin variable decide el perfil."""
    from dataclasses import replace

    from legereocr.perfiles import resolver_perfil

    hw = {"hilos_logicos": 8, "nucleos_fisicos": 4,
          "ram_total_mb": 8192, "ram_disponible_mb": 8192}
    perfil = resolver_perfil("minimo", hw)
    assert perfil.nivel2 is True                    # formal y encendido por defecto
    perfil_apagado = replace(perfil, nivel2=False)

    monkeypatch.delenv("LEGERE_NIVEL2", raising=False)
    assert _nivel2_activo(perfil) is True           # default del contrato
    assert _nivel2_activo(perfil_apagado) is False  # el campo del perfil manda
    assert _nivel2_activo(object()) is True         # perfil parcial: default True

    monkeypatch.setenv("LEGERE_NIVEL2", "0")
    assert _nivel2_activo(perfil) is False          # apagado explícito
    monkeypatch.setenv("LEGERE_NIVEL2", "1")
    assert _nivel2_activo(perfil_apagado) is True   # encendido explícito
    monkeypatch.setenv("LEGERE_NIVEL2", "")
    assert _nivel2_activo(perfil_apagado) is False  # vacía: decide el perfil

    # el override formal pasa la validación de Legere
    ocr = Legere(perfil="minimo", nivel2=False)
    assert ocr.perfil.nivel2 is False


def _intento(n_lineas: int, n_dudosas: int, conf: float | None) -> _IntentoOcr:
    lineas = [Linea(texto="x", caja=(0.0, 0.0, 1.0, 1.0),
                    confianza=conf or 0.0, palabras=[])
              for _ in range(n_lineas)]
    return _IntentoOcr(todas=lineas, n_dudosas=n_dudosas, n_volteadas=0,
                       reocr={}, limite_det=960,
                       resumen={"confianza_media": conf})


def test_gana_nivel2_criterio_de_seleccion():
    """Más líneas buenas; empate → confianza media; doble empate → nivel 1."""
    assert _gana_nivel2(_intento(10, 2, 0.5), _intento(10, 5, 0.9)) is True
    assert _gana_nivel2(_intento(10, 5, 0.99), _intento(10, 2, 0.5)) is False
    assert _gana_nivel2(_intento(10, 2, 0.9), _intento(10, 2, 0.5)) is True
    # doble empate: conservar el nivel 1 es lo seguro
    assert _gana_nivel2(_intento(10, 2, 0.5), _intento(10, 2, 0.5)) is False
    # intento sin líneas (confianza_media None) cuenta como 0
    assert _gana_nivel2(_intento(0, 0, None), _intento(3, 0, 0.4)) is False
    assert _gana_nivel2(_intento(3, 0, 0.4), _intento(0, 0, None)) is True
    # n_buenas descuenta las dudosas del total
    assert _intento(10, 3, 0.5).n_buenas == 7


def test_sauvola_binariza_con_iluminacion_desigual():
    """Sauvola separa tinta de fondo aunque el fondo oscuro sea más oscuro que
    la tinta de la zona clara — el caso que rompe a Otsu global."""
    # gradiente 120→250 con una banda de "tinta" a 40
    img = np.tile(np.linspace(120, 250, 400, dtype=np.float32),
                  (200, 1)).astype(np.uint8)
    img[80:100, 30:370] = 40
    binaria = sauvola(img)
    assert binaria.shape == img.shape and binaria.dtype == np.uint8
    assert set(np.unique(binaria)) <= {0, 255}      # binaria de verdad
    assert binaria[90, 50] == 0 and binaria[90, 350] == 0   # tinta negra
    assert binaria[20, 50] == 255 and binaria[20, 380] == 255  # ambos fondos blancos

    # en color conserva el contrato imagen→imagen (BGR de 3 canales)
    color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    binaria_bgr = sauvola(color)
    assert binaria_bgr.shape == color.shape
    np.testing.assert_array_equal(binaria_bgr[:, :, 0], binaria_bgr[:, :, 2])

    # no muta la entrada
    copia = img.copy()
    sauvola(img)
    np.testing.assert_array_equal(img, copia)

    # parámetros inválidos fallan claro
    with pytest.raises(ValueError, match="ventana"):
        sauvola(img, ventana=10)
    with pytest.raises(ValueError, match="ventana"):
        sauvola(img, ventana=1)


def test_sauvola_no_esta_en_el_flujo_de_corregir():
    """La binarización NO es paso del pipeline: una página con banderas
    encendidas sale de corregir() en escala de grises continua, jamás binaria
    (decisión del experimento fase 0; ver docstring de corregir)."""
    from legereocr.pre import corregir, diagnosticar

    rng = np.random.RandomState(7)
    pagina = np.full((400, 600), 235, dtype=np.uint8)
    pagina[rng.rand(400, 600) > 0.99] = 0
    pagina = cv2.GaussianBlur(pagina, (0, 0), 2.0)
    diag = diagnosticar(pagina)
    assert any(diag[k] for k in ("oscura", "lavada", "bajo_contraste",
                                 "borrosa", "ruidosa", "iluminacion_desigual"))
    corregida, _ = corregir(pagina, diag, nivel=2)
    assert len(np.unique(corregida)) > 2            # gris continuo, no binaria


# ----------------------------- con modelos (slow) -----------------------------

@pytest.mark.slow
@requiere_modelos
def test_e2e_escalafon_nivel2_dispara_apagado_y_tope(tmp_path, monkeypatch):
    """El escalafón se dispara en la página degradada, no en la limpia, jamás
    empeora (conserva el mejor por líneas buenas/confianza) y se apaga con
    LEGERE_NIVEL2=0 o cuando la primera pasada excede el tope de tiempo."""
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS, workers=1)

    ruta_degradada = tmp_path / "degradada.png"
    # 2.6: con det_v6_tiny (oct-2026) 2.8 deja 1 renglón y el tope de trabajo de 1 no se puede probar; 2.4-2.7 dan 6-7
    # renglones con prop_conf_baja >= 0.86
    _render(LINEAS_DEGRADADAS, tamano=15, blur=2.6).save(ruta_degradada)
    ruta_limpia = tmp_path / "limpia.png"
    _render(LINEAS_DEGRADADAS, tamano=15).save(ruta_limpia)

    monkeypatch.setenv("LEGERE_NIVEL2", "0")        # base de comparación
    pagina_off = ocr.analizar(ruta_degradada).paginas[0]
    d_off = pagina_off.diagnostico
    assert d_off["prop_conf_baja"] > api.NIVEL2_PROP_CONF_BAJA  # degradada de verdad
    assert d_off["nivel2_intentado"] is False       # apagado: no se intenta
    assert d_off["nivel2_gano"] is False
    assert "nivel2" not in d_off["tiempos_ms"]

    monkeypatch.delenv("LEGERE_NIVEL2", raising=False)  # default: encendido
    pagina = ocr.analizar(ruta_degradada).paginas[0]
    d_on = pagina.diagnostico
    assert d_on["nivel2_intentado"] is True         # se disparó y se re-OCReó
    assert d_on["nivel2_gano"] in (True, False)     # gana solo con evidencia
    assert d_on["tiempos_ms"]["nivel2"] > 0         # el costo queda registrado
    json.dumps(d_on)                                # serializable
    # jamás empeora: se conserva el mejor por (líneas buenas, confianza media),
    # y si el nivel 2 no ganó el resultado es EXACTAMENTE el del nivel 1
    clave_on = (len(pagina.lineas) - d_on["n_dudosas"], d_on["confianza_media"])
    clave_off = (len(pagina_off.lineas) - d_off["n_dudosas"],
                 d_off["confianza_media"])
    assert clave_on >= clave_off
    if not d_on["nivel2_gano"]:
        assert [ln.texto for ln in pagina.lineas] == \
            [ln.texto for ln in pagina_off.lineas]

    monkeypatch.setattr(api, "NIVEL2_TIEMPO_MAX_S", 0.0)  # presupuesto agotado
    d_tope = ocr.analizar(ruta_degradada).paginas[0].diagnostico
    assert d_tope["prop_conf_baja"] > api.NIVEL2_PROP_CONF_BAJA
    assert d_tope["nivel2_intentado"] is False      # el tope lo corta
    monkeypatch.undo()

    monkeypatch.setattr(api, "NIVEL2_LINEAS_MAX", 1)      # tope de trabajo: determinista, independiente del reloj
    d_trab = ocr.analizar(ruta_degradada).paginas[0].diagnostico
    assert d_trab["nivel2_intentado"] is False
    assert d_trab["nivel2_omitido_por_trabajo"] is True
    assert "nivel2_omitido_por_tiempo" not in d_trab
    monkeypatch.undo()

    monkeypatch.delenv("LEGERE_NIVEL2", raising=False)
    d_limpia = ocr.analizar(ruta_limpia).paginas[0].diagnostico
    assert d_limpia["prop_conf_baja"] <= api.NIVEL2_PROP_CONF_BAJA
    assert d_limpia["nivel2_intentado"] is False    # limpia: ni se intenta
    assert d_limpia["nivel2_gano"] is False
    assert "nivel2" not in d_limpia["tiempos_ms"]


def test_tope_de_trabajo_no_depende_del_reloj(monkeypatch):
    f = api._sin_presupuesto_trabajo
    monkeypatch.delenv("LEGERE_X_LINEAS", raising=False)
    assert f(450, "LEGERE_X_LINEAS", 450) is False and f(451, "LEGERE_X_LINEAS", 450) is True
    assert f(10_000, "LEGERE_X_LINEAS", 0) is False                      # 0 quita el tope
    monkeypatch.setenv("LEGERE_X_LINEAS", "10")
    assert f(11, "LEGERE_X_LINEAS", 450) is True and f(10, "LEGERE_X_LINEAS", 450) is False
    monkeypatch.setenv("LEGERE_X_LINEAS", "0")
    assert f(10_000, "LEGERE_X_LINEAS", 450) is False
    monkeypatch.setenv("LEGERE_X_LINEAS", "basura")
    assert f(451, "LEGERE_X_LINEAS", 450) is True                          # valor inválido: vale el defecto
    assert api.NIVEL2_TIEMPO_MAX_S >= 100.0                                # el reloj es solo red de seguridad

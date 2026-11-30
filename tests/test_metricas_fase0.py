"""Tests de las métricas CER/WER y la alineación por línea de benchmark/fase0.

El módulo vive en ``benchmark/fase0/`` (carpeta gitignorada: ahí también caen
artefactos derivados de documentos reales), así que se carga por ruta con
``importlib`` y la suite lo salta limpiamente si no está (p. ej. un checkout
sin la carpeta) o si falta ``rapidfuzz`` (extra ``benchmark``).

Estos tests fijan el CONTRATO de la normalización: NFC, espacios colapsados,
case-sensitive y tildes conservadas — si alguien lo cambia, esto debe romper.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("rapidfuzz", reason="extra benchmark no instalado")

_RUTA = Path(__file__).resolve().parents[1] / "benchmark" / "fase0" / "metricas.py"
if not _RUTA.exists():
    pytest.skip("benchmark/fase0/metricas.py no está en este checkout",
                allow_module_level=True)

_spec = importlib.util.spec_from_file_location("metricas_fase0", _RUTA)
metricas = importlib.util.module_from_spec(_spec)
# Registrarlo ANTES de ejecutarlo: los @dataclass resuelven cls.__module__ en
# sys.modules (con `from __future__ import annotations` falla si no está).
sys.modules["metricas_fase0"] = metricas
_spec.loader.exec_module(metricas)


# --------------------------------- CER / WER ---------------------------------


def test_vacios_son_cero():
    assert metricas.cer("", "") == 0.0
    assert metricas.wer("", "") == 0.0
    # Solo blancos normaliza a vacío: tampoco es error.
    assert metricas.cer(" \n\t ", "") == 0.0


def test_gt_vacio_con_ocr_no_vacio_cuenta_inserciones():
    # Divisor 1 por convención: el valor es el nº de caracteres/palabras fantasma.
    assert metricas.cer("", "abc") == 3.0
    assert metricas.wer("", "una dos") == 2.0


def test_ocr_vacio_con_gt_no_vacio_es_1():
    assert metricas.cer("abcd", "") == 1.0
    assert metricas.wer("una dos tres", "") == 1.0


def test_identico_da_cero_incluso_con_tildes_y_simbolos():
    texto = "PRÓRROGA del contrato Nº 202600000926 — valor $1.234.567,89 (¿IVA?)"
    assert metricas.cer(texto, texto) == 0.0
    assert metricas.wer(texto, texto) == 0.0


def test_transposicion_son_dos_ediciones():
    # Levenshtein clásico (sin transposición como operación): "froma" = 2 ediciones.
    assert metricas.cer("forma", "froma") == pytest.approx(2 / 5)


def test_sustitucion_simple():
    assert metricas.cer("casa", "caza") == pytest.approx(1 / 4)


def test_cer_puede_superar_1_con_texto_fantasma():
    assert metricas.cer("ab", "abcdefgh") == pytest.approx(6 / 2)


def test_tildes_cuentan_como_error():
    # Perder la tilde ES un error de OCR en español.
    assert metricas.cer("médico", "medico") == pytest.approx(1 / 6)


def test_case_sensitive():
    assert metricas.cer("Acta", "acta") == pytest.approx(1 / 4)


def test_nfc_unifica_composicion():
    # "á" compuesta (U+00E1) vs descompuesta (a + U+0301): mismo carácter.
    assert metricas.cer("señal ágil", "señal ágil") == 0.0


def test_espacios_y_saltos_no_penalizan():
    gt = "uno  dos\r\ntres\n\n  cuatro\t cinco "
    ocr = "uno dos tres\ncuatro cinco"
    assert metricas.cer(gt, ocr) == 0.0
    assert metricas.wer(gt, ocr) == 0.0


def test_orden_de_lectura_roto_si_penaliza():
    gt = "primera línea\nsegunda línea"
    ocr = "segunda línea\nprimera línea"
    assert metricas.cer(gt, ocr) > 0.3


def test_wer_una_palabra_mal():
    assert metricas.wer("el contrato fue firmado", "el contrato fue firmados") == \
        pytest.approx(1 / 4)


# --------------------------- alineación por línea ----------------------------


def test_alineacion_basica_emparejada():
    gt = "ACTA DE INICIO\nContrato Nº 202600000926\nValor: $25.000.000"
    ocr = [("ACTA DE INICIO", 0.99),
           ("Contrato Nº 2026OOOOO926", 0.61),   # dígitos confundidos con O
           ("Valor: $25.000.000", 0.97)]
    res = metricas.alinear_lineas(gt, ocr)
    assert len(res.pares) == 3
    assert res.gt_sin_emparejar == []
    assert [p.correcta for p in res.pares] == [True, False, True]
    assert res.pares[1].indice_gt == 1            # se empareja aunque esté mal
    assert res.pares[1].cer_linea > 0
    assert res.pares_calibracion() == [(0.99, True), (0.61, False), (0.97, True)]


def test_alineacion_ocr_fantasma_queda_sin_pareja():
    res = metricas.alinear_lineas("texto real de la página",
                                  [("texto real de la página", 0.95),
                                   ("%%@@##", 0.31)])
    assert res.pares[0].correcta is True
    fantasma = res.pares[1]
    assert fantasma.indice_gt is None and fantasma.correcta is False
    assert fantasma.cer_linea is None and fantasma.similitud == 0.0


def test_alineacion_gt_omitido_se_reporta():
    gt = ["línea uno", "línea dos", "línea tres"]
    res = metricas.alinear_lineas(gt, [("línea uno", 0.9), ("línea tres", 0.8)])
    assert res.gt_sin_emparejar == [1]
    assert all(p.correcta for p in res.pares)


def test_alineacion_sin_ocr_o_sin_gt():
    res = metricas.alinear_lineas("algo en el GT", [])
    assert res.pares == [] and res.gt_sin_emparejar == [0]
    res = metricas.alinear_lineas("", [("inventado", 0.5)])
    assert res.pares[0].indice_gt is None and res.pares[0].correcta is False


def test_alineacion_es_1_a_1():
    # Dos líneas OCR casi iguales compitiendo por la misma línea GT: solo una gana.
    gt = ["RESOLUCIÓN 123 DE 2026"]
    res = metricas.alinear_lineas(gt, [("RESOLUCIÓN 123 DE 2026", 0.99),
                                       ("RESOLUCIÓN 123 DE 2O26", 0.70)])
    emparejadas = [p for p in res.pares if p.indice_gt is not None]
    assert len(emparejadas) == 1
    assert emparejadas[0].confianza == 0.99 and emparejadas[0].correcta is True


def test_alineacion_normaliza_confianza_y_espacios():
    res = metricas.alinear_lineas("hola  mundo", [("  hola mundo ", 0.8)])
    assert res.pares[0].correcta is True
    assert res.pares[0].texto_ocr == "hola mundo"

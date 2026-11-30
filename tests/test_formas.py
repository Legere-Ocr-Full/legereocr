"""Tests (sin modelos) de las restricciones de forma sobre la lectura CTC."""

import numpy as np
import pytest

from legereocr.motores import formas
from legereocr.motores.reconocimiento import decodificar_ctc

TABLA = [""] + list("0123456789/-.$ ABCDEFGHIJKLMNOPQRSTUVWXYZ")
IDX = {c: i for i, c in enumerate(TABLA) if c}


def _probs(lectura):
    """``lectura``: lista de (carácter, {alternativa: prob}); cada carácter ocupa un frame y un blank."""
    filas = []
    for c, alts in lectura:
        f = np.full(len(TABLA), 1e-4)
        for a, p in alts.items():
            f[IDX[a]] = p
        f[IDX[c]] = max(0.0, 1.0 - sum(alts.values()) - 0.001)
        filas.append(f / f.sum())
        b = np.full(len(TABLA), 1e-4)
        b[0] = 0.99
        filas.append(b / b.sum())
    return np.array(filas)


def _leer(lectura, activo=True, monkeypatch=None):
    probs = _probs(lectura)
    car, conf, ts = decodificar_ctc(probs, TABLA)
    car2, conf2, n = formas.aplicar_formas(car, conf, probs, TABLA, ts)
    return "".join(car), "".join(car2), n, conf, conf2


def _fecha(texto, alts):
    return [(c, alts.get(i, {})) for i, c in enumerate(texto)]


def test_fecha_imposible_se_corrige_con_la_alternativa_del_frame():
    antes, despues, n, _, _ = _leer(_fecha("48/09/2026", {0: {"1": 0.4}}))
    assert antes == "48/09/2026" and despues == "18/09/2026" and n == 1


def test_fecha_imposible_en_dos_digitos():
    antes, despues, n, c0, c1 = _leer(_fecha("48/29/2026", {0: {"1": 0.3}, 3: {"0": 0.25}}))
    assert despues == "18/09/2026"
    assert n == 2
    assert c1.mean() < c0.mean()           # una corrección nunca sube la confianza de la línea


def test_fecha_posible_no_se_toca():
    antes, despues, n, _, _ = _leer(_fecha("18/09/2026", {1: {"0": 0.40}}))
    assert despues == antes and n == 0


def test_fecha_en_formato_mes_dia_no_es_imposible():
    antes, despues, n, _, _ = _leer(_fecha("09/18/2026", {1: {"0": 0.40}}))
    assert despues == antes and n == 0


def test_fecha_imposible_sin_alternativa_posible_queda_igual():
    antes, despues, n, _, _ = _leer(_fecha("99/99/9999", {}))
    assert despues == antes and n == 0


def test_dolar_entre_letras_es_s():
    lect = [("P", {}), ("A", {}), ("$", {"S": 0.2}), ("A", {}), ("B", {})]
    antes, despues, n, _, _ = _leer(lect)
    assert antes == "PA$AB" and despues == "PASAB" and n == 1


def test_dolar_de_monto_no_se_toca():
    for lect in ([("$", {}), (" ", {}), ("1", {}), ("0", {})],
                 [("U", {}), ("S", {}), ("$", {}), ("1", {})],
                 [("A", {}), ("$", {}), ("1", {})]):
        antes, despues, n, _, _ = _leer(lect)
        assert despues == antes and n == 0


def test_kill_switch(monkeypatch):
    assert formas.formas_activas()
    monkeypatch.setenv("LEGERE_FORMAS", "0")
    assert not formas.formas_activas()


def test_letra_por_digito_en_fecha_se_sustituye():
    antes, despues, n, _, _ = _leer(_fecha("27/A4/2226", {3: {"0": 0.3}, 8: {"0": 0.25}}))
    assert antes == "27/A4/2226" and despues == "27/04/2026" and n == 2


def test_letra_por_digito_en_fecha_posible_solo_cambia_la_letra():
    antes, despues, n, _, _ = _leer(_fecha("27/O4/2026", {3: {"0": 0.3}}))
    assert despues == "27/04/2026" and n == 1


def test_palabra_con_forma_de_fecha_pero_muchas_letras_no_se_toca():
    antes, despues, n, _, _ = _leer(_fecha("AB/CD/2026", {0: {"1": 0.3}, 1: {"1": 0.3}, 3: {"0": 0.3}, 4: {"1": 0.3}}))
    assert despues == antes and n == 0


def test_kill_switch_letras_en_fechas(monkeypatch):
    monkeypatch.setenv("LEGERE_FORMAS_LETRAS", "0")
    antes, despues, n, _, _ = _leer(_fecha("27/A4/2226", {3: {"0": 0.3}, 8: {"0": 0.25}}))
    assert despues == antes and n == 0


def test_fecha_pegada_a_una_palabra_se_corrige_igual():
    texto = "ON27/04/2826"
    antes, despues, n, _, _ = _leer(_fecha(texto, {9: {"0": 0.3}}))
    assert despues == "ON27/04/2026" and n == 1


def test_codigo_con_letras_seguras_no_se_vuelve_fecha():
    """Letras leídas con seguridad (dígitos a milésimas en su frame) no pasan a dígito: no se inventa una fecha."""
    for texto in ("CD-09-2026", "SA/12/2026", "O1/1O/2026"):
        antes, despues, n, _, _ = _leer(_fecha(texto, {}))
        assert despues == antes and n == 0, texto

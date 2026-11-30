"""Pruebas del puntuador de gráficos (benchmark/graficos/puntuar.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark" / "graficos"))

import puntuar as P  # noqa: E402

VER = [("Enero", "Norte", 10.0), ("Enero", "Sur", 20.0), ("Febrero", "Norte", 30.0), ("Febrero", "Sur", 40.0)]


def test_parse_numero_es():
    assert P.parse_numero("1.234") == 1234.0
    assert P.parse_numero("12,5") == 12.5
    assert P.parse_numero("1.234,5") == 1234.5
    assert P.parse_numero("23,4 %") == 23.4
    assert P.parse_numero("0.5") == 0.5
    assert P.parse_numero("-3") == -3.0
    assert P.parse_numero("Enero") is None
    assert P.parse_numero("2019a") is None


def test_perfecto():
    assert P.rms_f1(VER, VER) == 1.0
    assert P.rnss(VER, VER) == 1.0
    assert P.celdas_correctas(VER, VER) == 1.0
    assert P.inventado(VER, VER) == (0, 4)


def test_vacio_y_orden_irrelevante():
    assert P.rms_f1([], VER) == 0.0
    assert P.rms_f1(list(reversed(VER)), VER) == 1.0
    assert P.celdas_correctas([], VER) == 0.0


def test_valor_malo_baja_rms_pero_no_rnss_si_el_conjunto_coincide():
    # claves permutadas: mismos números -> RNSS 1.0, RMS-F1 menor
    perm = [("Enero", "Norte", 20.0), ("Enero", "Sur", 10.0), ("Febrero", "Norte", 40.0), ("Febrero", "Sur", 30.0)]
    assert P.rnss(perm, VER) == 1.0
    assert P.rms_f1(perm, VER) < 0.5
    assert P.celdas_correctas(perm, VER) == 0.0


def test_error_relativo_gradual():
    cerca = [(c, s, v * 1.1) for c, s, v in VER]
    f = P.rms_f1(cerca, VER)
    assert 0.7 < f < 0.9
    assert P.celdas_correctas(cerca, VER) == 0.0           # 10 % > 5 %
    assert P.celdas_correctas([(c, s, v * 1.04) for c, s, v in VER], VER) == 1.0


def test_inventado():
    pred = VER[:2] + [("Marzo", "Norte", 999.0), ("Marzo", "Sur", 7.0)]
    assert P.inventado(pred, VER) == (2, 4)


def test_clave_tolerante_a_ocr():
    pred = [("Enro", "Norte", 10.0), ("Febrero", "Sur", 40.0)]
    assert P.celdas_correctas(pred, VER) == 0.5
    assert P.nl("Mayo", "mayo") == 0.0


def test_serie_vacia_es_neutra():
    ver = [("A", "", 5.0), ("B", "", 7.0)]
    assert P.rms_f1([("A", "Ventas", 5.0), ("B", "Ventas", 7.0)], ver) == 1.0


def test_ic95():
    m, lo, hi = P.ic95([1.0] * 20)
    assert m == lo == hi == 1.0
    m, lo, hi = P.ic95([0.0, 1.0] * 50, semilla=1)
    assert lo < 0.5 < hi


def test_agregar():
    r = P.agregar([P.puntuar_grafico(VER, VER), P.puntuar_grafico([], VER)])
    assert r["rms_f1"] == 0.5 and r["pct_ok90"] == 50.0 and r["pct_inventado"] == 0.0

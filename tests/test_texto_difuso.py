"""Similitud de texto: rapidfuzz como base; sin él, respaldo exacto, rápido y con aviso único."""
import logging
import random
import subprocess
import sys
import textwrap
import time

from legereocr import _texto_difuso as td


def _pagina(n, semilla):
    r = random.Random(semilla)
    pal = [f"p{i}" for i in range(300)]
    return " ".join(r.choice(pal) for _ in range(n))


def test_con_rapidfuzz_pagina_densa_es_rapida():
    a = _pagina(1500, 1)
    b = a.replace("p1 ", "p2 ", 5)
    t = time.perf_counter()
    for _ in range(20):
        s = td.similitud(a, b)
    assert time.perf_counter() - t < 5.0       # medido ~0.01 s; margen enorme
    assert 0.9 < s <= 1.0


def test_respaldo_avisa_una_sola_vez_y_acota(monkeypatch, caplog):
    monkeypatch.setattr(td, "_rapidfuzz", lambda: (td._avisar(), None)[1])
    monkeypatch.setattr(td, "_aviso_dado", False)
    a = _pagina(1500, 2)
    b = a.replace("p1 ", "p2 ", 5)
    with caplog.at_level(logging.WARNING, logger="legereocr.texto_difuso"):
        t = time.perf_counter()
        s1 = td.similitud(a, b)
        s2 = td.similitud(a, _pagina(1500, 3))
        d = td.distancia_normalizada("contrato", "contrsto")
        dt = time.perf_counter() - t
    assert len([r for r in caplog.records if "rapidfuzz" in r.getMessage()]) == 1
    assert s1 > 0.9 and s2 < 0.7 and 0.0 < d < 0.2
    assert dt < 20.0                            # sin tope eran decenas de segundos


def test_import_roto_en_proceso_aparte():
    codigo = textwrap.dedent("""
        import sys, logging, io
        sys.modules['rapidfuzz'] = None
        buf = io.StringIO(); logging.basicConfig(stream=buf, level=logging.WARNING)
        from legereocr._texto_difuso import similitud, distancia_normalizada
        a = 'hola mundo ' * 400
        r = [similitud(a, a), similitud(a, a + 'x'), distancia_normalizada('abc', 'abd')]
        print(r[0], r[1] > 0.99, round(r[2], 2), buf.getvalue().count('rapidfuzz no est'))
    """)
    out = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-500:]
    assert out.stdout.split() == ["1.0", "True", "0.33", "1"]


def _lcs_dp(a, b):
    previa = [0] * (len(b) + 1)
    for ca in a:
        actual = [0]
        for j, cb in enumerate(b, 1):
            actual.append(previa[j - 1] + 1 if ca == cb else max(previa[j], actual[j - 1]))
        previa = actual
    return previa[-1]


def _pares(n=200, semilla=7):
    r = random.Random(semilla)
    for _ in range(n):
        base = "".join(r.choice("abcde 0123ñá") for _ in range(r.randint(0, 40)))
        otra = "".join(c if r.random() < .8 else r.choice("abcxyz 9") for c in base)
        yield base, otra[: r.randint(0, len(otra) + 1)]


def test_lcs_por_bits_igual_a_programacion_dinamica():
    for a, b in _pares():
        assert td._lcs(a, b) == _lcs_dp(a, b)


def test_respaldo_da_el_mismo_numero_que_rapidfuzz(monkeypatch):
    from rapidfuzz import fuzz
    pares = list(_pares()) + [(_pagina(1500, 2), _pagina(1500, 3)), (_pagina(1500, 4), _pagina(900, 4))]
    ref = [fuzz.ratio(a, b) / 100.0 for a, b in pares]
    monkeypatch.setattr(td, "_rapidfuzz", lambda: None)
    for (a, b), s in zip(pares, ref):
        assert abs(td.similitud(a, b) - s) < 1e-12


def test_respaldo_en_los_bordes(monkeypatch):
    monkeypatch.setattr(td, "_rapidfuzz", lambda: None)
    assert td.similitud("", "") == 1.0
    assert td.similitud("", "abc") == 0.0
    assert td.similitud("abc", "abc") == 1.0
    assert td.distancia_normalizada("", "") == 0.0
    assert td.distancia_normalizada("abc", "") == 1.0

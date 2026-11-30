"""Verificación independiente (21-oct) de la memoización del HotwordScorer del beam (ítem 9, ``LEGERE_BEAM_CACHE_HW``).

Claves intercaladas, desalojo del LRU (más de 16 juegos), ``None`` frente a ``[]``, hilos, otros usuarios de pyctcdecode y
el interruptor, que debe valer también cuando el parche ya está instalado en el proceso.
"""
import random
import threading

import pytest

pyctcdecode = pytest.importorskip("pyctcdecode")

FRASES = ["el contrato del municipio", "valor del objeto contractual", "sin palabras clave", "plazo 30 dias", "con trato"]


def _decisiones(scorer):
    return ([scorer.score(f) for f in FRASES],
            [scorer.score_partial_token(t) for t in ("con", "cont", "mun", "xyz", "plaz", "")])


@pytest.fixture
def cacheada(monkeypatch):
    from pyctcdecode import decoder as dec
    from pyctcdecode.language_model import HotwordScorer as Base

    from legereocr.motores import decodificacion as dm

    monkeypatch.delenv("LEGERE_BEAM_CACHE_HW", raising=False)
    dm._cachear_scorer_hotwords()
    if dec.HotwordScorer is Base:
        pytest.skip("caché no instalada")
    return dec.HotwordScorer, Base


def test_juegos_intercalados_y_desalojo_dan_las_mismas_decisiones(cacheada):
    clase, Base = cacheada
    rnd = random.Random(40400)
    palabras = ["contrato", "municipio", "valor", "objeto", "plazo", "entidad", "dias", "con", "trato"]
    juegos = [(sorted(rnd.sample(palabras, rnd.randint(1, 5))), rnd.choice([10.0, 5.0, 12.5, 0.0])) for _ in range(40)]
    dominio = (palabras, 10.0)
    for i in range(400):
        hw, w = dominio if i % 3 == 0 else rnd.choice(juegos)       # >16 combinaciones: fuerza el desalojo
        assert _decisiones(clase.build_scorer(list(hw), weight=w)) == _decisiones(Base.build_scorer(list(hw), weight=w))


def test_none_y_lista_vacia_no_puntuan_nada(cacheada):
    clase, Base = cacheada
    for hw in (None, [], (), ["", "  "]):
        assert _decisiones(clase.build_scorer(hw)) == _decisiones(Base.build_scorer(hw))
    assert clase.build_scorer(None).score("contrato") == 0.0


def test_no_altera_a_otro_usuario_de_pyctcdecode(cacheada):
    _, Base = cacheada
    from pyctcdecode import language_model as lm

    assert lm.HotwordScorer is Base
    a, b = Base.build_scorer(["contrato"], weight=3.0), Base.build_scorer(["contrato"], weight=3.0)
    assert a is not b and type(a) is Base


def test_hilos_comparten_scorer_sin_cambiar_decisiones(cacheada):
    clase, Base = cacheada
    esperado = _decisiones(Base.build_scorer(["contrato", "municipio"], weight=7.0))
    malos = []

    def trabajo(k):
        for i in range(300):
            hw = ["contrato", "municipio"] if (i + k) % 2 else [f"palabra{(i + k) % 30}"]
            s = clase.build_scorer(hw, weight=7.0)
            if hw[0] == "contrato" and _decisiones(s) != esperado:
                malos.append((k, i))

    hilos = [threading.Thread(target=trabajo, args=(k,)) for k in range(8)]
    [h.start() for h in hilos]
    [h.join() for h in hilos]
    assert not malos


def test_interruptor_vale_con_el_parche_ya_instalado(cacheada, monkeypatch):
    clase, _ = cacheada
    assert clase.build_scorer(["contrato"], weight=2.0) is clase.build_scorer(["contrato"], weight=2.0)
    monkeypatch.setenv("LEGERE_BEAM_CACHE_HW", "0")
    assert clase.build_scorer(["contrato"], weight=2.0) is not clase.build_scorer(["contrato"], weight=2.0)

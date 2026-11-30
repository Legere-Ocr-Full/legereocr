"""Módulo de traducción local opt-in (``legereocr.traduccion``): protección de cifras, glosario, topes y registro de modelos.

Sin modelos: el traductor se prueba con un ``Marian`` falso. Las pruebas con modelos reales están en
``tests/test_traduccion_modelos.py`` (marca slow).
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from legereocr.traduccion import modelos
from legereocr.traduccion.marian import ErrorTraduccion
from legereocr.traduccion.proteccion import (ESTILOS, Glosario, alterado, fichas_num, genero_de, numeros_ok,
                                             pluralizar, proteger, restaurar, tramos)
from legereocr.traduccion.traductor import (MAX_CARACTERES_SEGMENTO, TOKENS_POR_TROZO, Traductor, _frases)

RAIZ = Path(__file__).resolve().parents[1]


# ------------------------------- falsos -------------------------------

class _SP:
    def encode(self, texto, out_type=int):
        return [1] * len(texto.split())


class _SPDestino:
    def piece_to_id(self, pieza):
        return 7                       # todo carácter se puede escribir

    def unk_id(self):
        return 0


class MTFalso:
    """Traductor de juguete: ``fn(texto) -> lista de hipótesis``. Cuenta llamadas y tokens como el real."""

    def __init__(self, fn):
        self.fn = fn
        self.llamadas: list[str] = []
        self.tokens_generados = 0
        self.truncadas = 0
        self.sp_o = _SP()
        self.sp_d = _SPDestino()
        self.unk = 1

    def ids(self, texto):
        return [5]                     # ningún carácter es desconocido para la fuente

    def traducir_varios(self, texto, beam=4, **kw):
        self.llamadas.append(texto)
        self.tokens_generados += 10
        return self.fn(texto)


def _traductor(fn, origen="es", destino="en", **kw) -> Traductor:
    t = Traductor.__new__(Traductor)
    t.par = modelos.par_de(origen, destino)
    t.origen, t.destino, t.precision, t.beam = origen, destino, "int8", 4
    t.max_caracteres = kw.get("max_caracteres", MAX_CARACTERES_SEGMENTO)
    t.max_tokens = kw.get("max_tokens", 10**9)
    t.max_segundos = None
    t.glosario = Glosario(kw.get("glosario"))
    t.mt = MTFalso(fn)
    t._cache = {}
    t._inseguros = {}
    t._t0 = 0.0
    return t


# ------------------------------- protección de cifras -------------------------------

def test_tramos_extendidos_referencia_compuesta_y_unidad():
    t = tramos("Article 4(1) and 35(1)(a) cover 25 km² of land")
    assert [x.texto for x in t] == ["4(1)", "35(1)(a)", "25", "km²"] or [x.texto for x in t] == ["4(1)", "35(1)(a)", "25 km²"] \
        or "4(1)" in [x.texto for x in t]
    textos = [x.texto for x in t]
    assert "4(1)" in textos and "35(1)(a)" in textos
    assert any("km²" in x for x in textos)


@pytest.mark.parametrize("estilo", list(ESTILOS))
def test_proteger_restaurar_ida_y_vuelta(estilo):
    texto = "Pagar $1.500.000 el 12/03/2026 al código AB-1234 (ver 4(1))."
    marcado, piezas = proteger(texto, estilo)
    assert "1.500.000" not in marcado and "12/03/2026" not in marcado
    salida, ok = restaurar(marcado, piezas, estilo)
    assert ok and salida == texto


def test_restaurar_detecta_marcador_perdido_o_repetido():
    _, piezas = proteger("A 12 y 34.", "corchete")
    assert restaurar("A [0].", piezas)[1] is False            # falta [1]
    assert restaurar("A [0] [0] [1].", piezas)[1] is False    # [0] repetido
    assert restaurar("A [1] y [0].", piezas)[1] is True       # el orden puede cambiar


def test_numeros_ok_y_alterado():
    assert numeros_ok("Pagó 1.500 el 12/03/2026", "He paid 1.500 on 12/03/2026")
    assert not numeros_ok("Pagó 1.500", "He paid 1,500")
    assert not numeros_ok("Artículo 41", "Article 4")
    assert numeros_ok("the fifteenth day", "el día 15")            # numeral con palabras -> dígitos: admitido
    assert not numeros_ok("on the fifteenth day of 2026", "el día 15 de 2025")
    assert alterado("a 12", "a 12") == (False, False)
    assert alterado("a 12", "a 21")[0] is True
    assert fichas_num("1.500,5 y 3/4") == ["1.500,5", "3/4"]


# ------------------------------- glosario -------------------------------

def test_glosario_plural_mayuscula_y_articulo():
    g = Glosario({"start record": ("acta de inicio", "f"), "performance bond": "garantía de cumplimiento",
                  "supervisor": ("supervisor", "m")})
    texto = "The start records and the performance bond. START RECORD. Start record."
    marcado, piezas = proteger(texto, "corchete", g)
    assert [p.texto for p in piezas] == ["actas de inicio", "garantía de cumplimiento", "ACTA DE INICIO", "Acta de inicio"]
    # el modelo puso «el»/«los» por defecto: el artículo se arregla al género y número del término
    salida, ok = restaurar("Los [0] y el [1]. [2]. [3].", piezas)
    assert ok
    assert salida == "Las actas de inicio y la garantía de cumplimiento. ACTA DE INICIO. Acta de inicio."


def test_glosario_articulo_con_a_tonica_y_contracciones():
    g = Glosario({"start record": ("acta de inicio", "f")})
    _, piezas = proteger("the start record", "corchete", g)
    assert restaurar("la [0]", piezas)[0] == "el acta de inicio"
    assert restaurar("Una [0]", piezas)[0] == "Un acta de inicio"
    assert restaurar("del [0]", piezas)[0] == "del acta de inicio"
    g2 = Glosario({"performance bond": ("garantía de cumplimiento", "f")})
    _, p2 = proteger("the performance bond", "corchete", g2)
    assert restaurar("del [0]", p2)[0] == "de la garantía de cumplimiento"
    assert restaurar("al [0]", p2)[0] == "a la garantía de cumplimiento"


def test_glosario_gana_a_las_cifras_solapadas_y_las_mas_largas_primero():
    g = Glosario({"contract": "contrato", "contract value": "valor del contrato"})
    _, piezas = proteger("The contract value is 5 pesos.", "corchete", g)
    assert [p.texto for p in piezas] == ["valor del contrato", "5"]


def test_glosario_no_toca_palabras_dentro_de_otras():
    g = Glosario({"bond": "fianza"})
    _, piezas = proteger("A bondage and bonds.", "corchete", g)
    assert [p.texto for p in piezas] == ["fianzas"]


def test_genero_y_plural():
    assert genero_de("garantía de cumplimiento") == "f"
    assert genero_de("supervisor") == "m"
    assert genero_de("plazo de ejecución") == "m"
    assert genero_de("sistema") == "m"
    assert pluralizar("garantía de cumplimiento") == "garantías de cumplimiento"
    assert pluralizar("pago anticipado") == "pagos anticipados"
    assert pluralizar("obligación") == "obligaciones"


def test_glosario_del_dominio_es_solo_en_a_es_y_el_nucleo_no_lo_importa():
    from legereocr.dominios import es_legal
    g = es_legal.glosario_traduccion("en", "es")
    assert len(g) > 100 and es_legal.glosario_traduccion("es", "en") == {}
    gl = Glosario(g)
    _, piezas = proteger("The start record and the performance bond were signed.", "corchete", gl)
    assert [p.texto for p in piezas] == ["acta de inicio", "garantía de cumplimiento"]


def test_nucleo_sin_palabras_de_dominio():
    # el glosario legal vive en dominios/es_legal_traduccion.py; el módulo de traducción es general
    rx = re.compile(r"\b(CONTRATO|NIT|MUNICIPIO|CDP)\b")
    for f in (RAIZ / "legereocr" / "traduccion").glob("*.py"):
        assert not rx.search(f.read_text(encoding="utf-8")), f.name


# ------------------------------- traductor (con modelo falso) -------------------------------

def test_traductor_flujo_feliz_con_marcadores():
    t = _traductor(lambda x: [x.replace("El contrato", "The contract").replace("vale", "is worth")])
    r = t.traducir("El contrato 202600000926 vale $1.500.000.")
    assert r.estado == "ok" and r.texto == "The contract 202600000926 is worth $1.500.000."
    assert "202600000926" not in t.mt.llamadas[0]          # el modelo nunca ve la cifra


def test_traductor_prueba_la_siguiente_hipotesis_si_la_cifra_cambia():
    def fn(x):
        malo = x.replace("[0]", "[1]")                      # marcador repetido/perdido
        bueno = "Pay [0] now"
        return [malo, bueno]
    t = _traductor(fn)
    r = t.traducir("Pagar 100 ya")
    assert r.estado == "ok" and r.texto == "Pay 100 now"


def test_traductor_falla_seguro_si_ninguna_hipotesis_conserva_las_cifras():
    t = _traductor(lambda x: ["no markers here", "still none"])
    r = t.traducir("Pagar 100 el 12/03/2026")
    assert r.estado == "fallo_seguro" and r.texto == "Pagar 100 el 12/03/2026"
    # se probaron los 5 estilos de marcador antes de rendirse
    assert len(t.mt.llamadas) == len(ESTILOS)


def test_traductor_sin_cifras_valida_el_texto_plano():
    t = _traductor(lambda x: ["Hello world"])
    r = t.traducir("Hola mundo")
    assert (r.estado, r.texto) == ("sin_marcas", "Hello world")


def test_traductor_no_acepta_cifra_inventada_sin_marcas():
    t = _traductor(lambda x: ["Hello 5 world"])               # el texto no tenía cifras; la salida inventa una
    r = t.traducir("Hola 3 mundo")                            # tiene cifra -> con marcadores; la hipótesis no las trae
    assert r.estado == "fallo_seguro" and r.texto == "Hola 3 mundo"


def test_traductor_titulos_en_mayusculas_se_traducen_en_minusculas():
    t = _traductor(lambda x: [x.replace("acta de liquidación", "settlement record")])
    r = t.traducir("ACTA DE LIQUIDACIÓN")
    assert t.mt.llamadas == ["acta de liquidación"]
    assert r.texto == "SETTLEMENT RECORD"


def test_traductor_glosario_entra_por_marcadores():
    g = {"start record": ("acta de inicio", "f")}
    t = _traductor(lambda x: [x.replace("Sign", "Firme").replace("the", "la")], "en", "es", glosario=g)
    r = t.traducir("Sign the start record 12.")
    assert r.estado == "ok"
    assert r.texto == "Firme el acta de inicio 12."          # «la» -> «el» (a tónica) y el término intacto
    assert "start record" not in t.mt.llamadas[0]


def test_traductor_entrada_vacia_controles_y_sin_letras_no_llaman_al_modelo():
    t = _traductor(lambda x: ["x"])
    assert t.traducir("").estado == "vacio"
    assert t.traducir("  \x00\x07\t ").estado == "vacio"
    assert t.traducir("12.345,67 / 2026").estado == "sin_letras"
    assert t.traducir("12.345,67 / 2026").texto == "12.345,67 / 2026"
    assert t.mt.llamadas == []


def test_traductor_tope_de_caracteres_por_segmento():
    t = _traductor(lambda x: ["x"], max_caracteres=100)
    r = t.traducir("a" * 101)
    assert r.estado == "demasiado_largo" and r.texto == "a" * 101 and t.mt.llamadas == []


def test_traductor_entrada_hostil_enorme_sin_puntuacion_se_trocea():
    # 2 400 palabras sin un solo punto: se parte en ventanas, ninguna llamada pasa del tope de tokens
    texto = " ".join(["palabra"] * 2400)
    t = _traductor(lambda x: [x.upper()])
    r = t.traducir(texto)
    assert r.estado in ("sin_marcas", "ok")
    assert len(t.mt.llamadas) >= 2400 // 60
    assert max(len(c.split()) for c in t.mt.llamadas) <= TOKENS_POR_TROZO


def test_traductor_presupuesto_de_tokens_agotado_deja_el_resto_igual():
    t = _traductor(lambda x: ["Hola"], max_tokens=25)
    textos = [f"Frase numero {w}." for w in "uno dos tres cuatro cinco seis siete".split()]
    res = [t.traducir(x) for x in textos]
    assert res[0].estado == "sin_marcas"
    assert res[-1].estado == "presupuesto" and res[-1].texto == textos[-1]


def test_frases_no_parte_en_abreviaturas():
    assert _frases("Ver Art. 5 del Reglamento. Luego No. 4 aplica.") == ["Ver Art. 5 del Reglamento.", "Luego No. 4 aplica."]


def test_traducir_segmentos_informe_y_ids():
    from legereocr.salidas.traduccion import Segmento
    t = _traductor(lambda x: ["no hay marcadores"] if "[" in x else ["Hello"])
    segs = [Segmento("p0.b0", 0, "parrafo", "Hola mundo", (0, 0, 1, 1)),
            Segmento("p0.b1", 0, "parrafo", "Pagar 100", (0, 0, 1, 1)),
            Segmento("p0.b2", 0, "parrafo", "2026", (0, 0, 1, 1)),
            Segmento("p0.b3", 0, "parrafo", "", (0, 0, 1, 1))]
    out, inf = t.traducir_segmentos(segs)
    assert out == {"p0.b0": "Hello"}
    assert inf.segmentos == 4 and inf.traducidos == 1 and inf.sin_traducir == {"fallo_seguro": ["p0.b1"]}


def test_traductor_cache_no_repite_el_modelo():
    t = _traductor(lambda x: ["Hello"])
    t.traducir("Hola")
    t.traducir("Hola")
    assert len(t.mt.llamadas) == 1


# ------------------------------- registro de modelos -------------------------------

def test_registro_pares_y_hashes():
    assert set(modelos.PARES) == {"es-en", "en-es"}
    for par in modelos.PARES.values():
        assert len(par.revision) == 40 and par.repo.startswith("opus-mt-tc-big")
        for nombre, (tam, sha) in par.archivos.items():
            assert re.fullmatch(r"[0-9a-f]{64}", sha) and tam > 0, nombre
        for nombre in (*modelos.ONNX_FP32, *modelos.ONNX_INT8, "source.spm", "target.spm", "vocab.json"):
            assert nombre in par.archivos
        assert set(par.bajables) <= set(par.archivos)
    with pytest.raises(ValueError):
        modelos.par_de("es", "fr")


def test_verificar_archivo_rechaza_alterado_y_acepta_con_variable(tmp_path, monkeypatch):
    par = modelos.PARES["es-en"]
    falso = tmp_path / "source.spm"
    falso.write_bytes(b"no soy el modelo")
    monkeypatch.delenv("LEGERE_VERIFICAR_MODELOS", raising=False)
    from legereocr.motores.descarga import ModeloAlteradoError
    with pytest.raises(ModeloAlteradoError):
        modelos.verificar_archivo(par, falso)
    monkeypatch.setenv("LEGERE_VERIFICAR_MODELOS", "0")
    assert modelos.verificar_archivo(par, falso)              # con la verificación apagada, solo avisa
    with pytest.raises(ErrorTraduccion):
        modelos.verificar_archivo(par, tmp_path / "no_existe.spm")


def test_traductor_sin_modelos_falla_claro_y_antes_del_ocr(tmp_path):
    with pytest.raises(ErrorTraduccion, match="falta"):
        Traductor("es", "en", carpeta=tmp_path)
    with pytest.raises(ValueError):
        Traductor("es", "es")
    with pytest.raises(ValueError):
        Traductor("es", "fr")
    with pytest.raises(ValueError):
        Traductor("es", "en", precision="fp16")


def test_legere_traducir_sin_modelos_no_paga_el_ocr(tmp_path):
    from legereocr import Legere
    ocr = Legere(modelos_dir=str(tmp_path))
    with pytest.raises(ErrorTraduccion):
        ocr.traducir(tmp_path / "no_existe.pdf", a="en")


def test_import_legereocr_no_carga_la_traduccion():
    codigo = "import sys, legereocr; print('legereocr.traduccion' in sys.modules)"
    r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, cwd=RAIZ, timeout=120)
    assert r.stdout.strip() == "False", r.stderr


# ------------------------------- CLI -------------------------------

def test_cli_traducir_valida_argumentos(tmp_path, capsys):
    from legereocr import cli
    entrada = tmp_path / "doc.pdf"
    entrada.write_bytes(b"%PDF-1.4")
    assert cli.main(["traducir", str(entrada), "-o", str(entrada)]) == cli.CODIGO_USO
    assert cli.main(["traducir", str(entrada), "-o", str(tmp_path / "x.txt")]) == cli.CODIGO_USO
    assert cli.main(["traducir", str(entrada), "-o", str(tmp_path / "x.md"), "--a", "fr"]) == cli.CODIGO_USO
    assert cli.main(["traducir", str(entrada), "-o", str(tmp_path / "x.md"), "--a", "es", "--de", "es"]) == cli.CODIGO_USO
    err = capsys.readouterr().err
    assert "es->en y en->es" in err
    malo = tmp_path / "g.json"
    malo.write_text("[1, 2]", encoding="utf-8")
    assert cli.main(["traducir", str(entrada), "-o", str(tmp_path / "x.md"), "--glosario", str(malo)]) == cli.CODIGO_USO

"""Defectos hallados por la verificacion independiente de la traduccion (oct-2026), sin modelos.

* La raya de un rango numerico («5–10») y los caracteres que el modelo no sabe escribir salian como «⁇».
* ``tramos_no_traducir`` era cuadratico en un segmento largo de digitos (20 000 caracteres: decenas de segundos).
"""
from __future__ import annotations

import time

from legereocr.salidas.traduccion import tramos_no_traducir
from legereocr.traduccion.proteccion import Glosario, proteger, restaurar, tramos
from legereocr.traduccion.traductor import Traductor, _sin_desconocido_nuevo


def test_rango_con_raya_es_un_solo_tramo():
    t = "Plazo de 5–10 días y vigencia 2020—2024 con 1.000–2.500 unidades."
    assert [x.texto for x in tramos(t)] == ["5–10", "2020—2024", "1.000–2.500"]
    marcado, piezas = proteger(t)
    assert "–" not in marcado and "—" not in marcado
    assert restaurar(marcado, piezas) == (t, True)


def test_raya_de_palabras_no_se_protege():
    t = "El contratista — según el acta — entregó."
    assert [x.texto for x in tramos(t)] == []


def test_proteger_extra_devuelve_los_tramos_tal_cual():
    t = "• Entregar el informe § 4 antes del 12/03/2026."
    extra = [(0, 1), (t.index("§"), t.index("§") + 1)]
    marcado, piezas = proteger(t, "corchete", None, extra)
    assert "•" not in marcado and "§" not in marcado
    assert restaurar(marcado, piezas) == (t, True)


def test_extra_que_solapa_un_tramo_no_se_duplica():
    t = "Pago de $1.500 hoy"
    ini = t.index("$")
    marcado, piezas = proteger(t, "corchete", None, [(ini, ini + 1)])
    assert len(piezas) == 1 and restaurar(marcado, piezas) == (t, True)


def test_sin_desconocido_nuevo():
    assert _sin_desconocido_nuevo("a b", "x y")
    assert not _sin_desconocido_nuevo("a b", "x ⁇ y")
    assert _sin_desconocido_nuevo("a ⁇ b", "x ⁇ y")


class _Sp:
    def piece_to_id(self, p):
        return 7 if p in ("a", "b", "▁a", "▁b", ".", "▁.") else 0

    def unk_id(self):
        return 0


class _Mt:
    unk = 1
    sp_d = _Sp()

    def ids(self, texto):
        return [1 if "•" in texto else 5]


def test_tramos_inseguros_agrupa_caracteres_contiguos():
    t = object.__new__(Traductor)
    t.mt = _Mt()
    t._inseguros = {}
    assert t._caracter_inseguro("a") is False                # ASCII alfanumerico: siempre seguro
    assert t._caracter_inseguro("•") is True                 # desconocido en la fuente
    assert t._caracter_inseguro("§") is True                 # el destino no puede escribirlo
    assert t._caracter_inseguro(".") is False
    assert t._tramos_inseguros("• a §§ b.") == [(0, 1), (4, 6)]


def test_tramos_no_traducir_lineal_en_un_segmento_largo():
    for texto in ("9" * 20_000, "1-" * 10_000, "1 " + "(1) " * 5_000, "12/03/2026 " * 1_800):
        t0 = time.perf_counter()
        tramos_no_traducir(texto)
        assert time.perf_counter() - t0 < 5.0, texto[:12]


def test_tramos_no_traducir_conserva_los_resultados():
    t = "El 12/03/2026 se pagaron $1.234.567,89 (15%) a 3 contratistas; ver art. 4(1), RUP123456 y a@b.co 1,5%."
    assert [(x.clase, x.texto) for x in tramos_no_traducir(t)] == [
        ("fecha", "12/03/2026"), ("importe", "$1.234.567,89"), ("importe", "15%"), ("numero", "3"),
        ("numero", "4"), ("numero", "1"), ("codigo", "RUP123456"), ("correo", "a@b.co"), ("importe", "1,5%")]


class _SpUnTokenPorCaracter:
    def encode(self, texto, out_type=int):
        return list(range(len(texto)))


class _MtSinModelo:
    sp_o = _SpUnTokenPorCaracter()
    sp_d = _Sp()
    unk = 1

    def ids(self, texto):
        return [5]


def _traductor_sin_modelo() -> Traductor:
    t = object.__new__(Traductor)
    t.mt = _MtSinModelo()
    t._inseguros = {}
    t.glosario = Glosario()
    return t


def test_ventana_que_pasa_del_tope_de_la_fuente_se_parte():
    t = _traductor_sin_modelo()
    partes = t._partir_ventana(["abcdefghi"] * 100)           # 999 tokens de «fuente»
    assert len(partes) > 1 and all(len(p) <= 380 for p in partes)
    assert " ".join(partes) == " ".join(["abcdefghi"] * 100)


def test_un_trozo_que_el_modelo_cortaria_queda_sin_traducir_en_vez_de_perder_la_cola():
    t = _traductor_sin_modelo()
    texto = "y" * 1500 + " fin del texto."
    assert t._trozo(texto) == (texto, "fallo_seguro")


def test_el_tope_cuenta_el_texto_protegido_no_el_crudo():
    t = _traductor_sin_modelo()
    texto = "Ver https://ejemplo.invalid/" + "a1/" * 300 + " ya."          # la URL va en un marcador
    t.mt.traducir_varios = lambda marcado, beam=4: [marcado]
    t.beam = 4
    assert t._trozo(texto)[1] != "fallo_seguro"


class _MtSoloMinusculas:
    """Vocabulario fuente que conoce «ó» pero no «Ó» (como el de Opus-MT)."""
    unk = 1
    sp_d = _Sp()

    def ids(self, texto):
        return [1 if "Ó" in texto else 5]


def test_letra_en_mayusculas_se_evalua_como_la_ve_el_modelo():
    t = object.__new__(Traductor)
    t.mt = _MtSoloMinusculas()
    t._inseguros = {}
    assert t._tramos_inseguros("PRESTACIÓN") == [(8, 9)]                   # sin lower: «Ó» se protegería y se pegaría al final
    assert t._tramos_inseguros("PRESTACIÓN", True) == []
    assert t._tramos_inseguros("İ", True) == []                            # lower() de «İ» cambia de largo: se deja tal cual


def test_renglones_de_una_misma_frase_se_unen():
    from legereocr.traduccion.traductor import _unir_renglones
    assert _unir_renglones("a los 15 días del mes de marzo\nde 2026, las partes\ndeclara\nconocer") == [
        "a los 15 días del mes de marzo de 2026, las partes declara conocer"]
    assert _unir_renglones("Cláusula primera.\nObjeto del contrato") == ["Cláusula primera.", "Objeto del contrato"]
    assert _unir_renglones("Contrato No.: X\nFecha: hoy\n1. Objeto\n2. Valor\na) uno\nb) dos") == [
        "Contrato No.: X", "Fecha: hoy", "1. Objeto", "2. Valor", "a) uno", "b) dos"]
    assert _unir_renglones("en el año\n2026 se firmó") == ["en el año 2026 se firmó"]
    assert _unir_renglones("Uno\n\n  \nDos") == ["Uno", "Dos"]

"""Puerta de anclaje de la lectura del modelo de gráficos (G4 puerta, 22-oct-2026).

Rápidas, sin modelos: el lector del modelo es falso y el OCR del recorte se pasa a mano.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

from legereocr.graficos.chart2table import Celda, Generacion
from legereocr.graficos.hibrido import REGLA_ANCLAJE, leer_hibrido
from legereocr.graficos.puerta import (Regla, esta_anclada, etiquetas_de, juzgar, medir_anclaje, normalizar,
                                       numeros_de)
from legereocr.tipos import Linea


def _celdas(cats, series=("",)):
    return [Celda(c, s, 1.0, 0.9, 0.9) for c in cats for s in series]


def _lineas(*textos):
    return [Linea(texto=t, caja=(0.0, 10.0 * i, 50.0, 10.0 * i + 8), confianza=0.9, palabras=[])
            for i, t in enumerate(textos)]


class _Lector:
    def __init__(self, texto):
        self.texto, self.llamadas = texto, 0

    def generar(self, img, tope_fichas=500, tope_segundos=120.0):
        self.llamadas += 1
        return Generacion(texto=self.texto, prob_caracter=[0.9] * len(self.texto), motivo="fin", fichas=7)


TABLA = "Año | Ventas\nNorte | 10\nSur | 20\nCafé | 30\n"
IMG = np.full((200, 300, 3), 255, np.uint8)


def test_normalizar_quita_acentos_signos_y_espacios():
    assert normalizar("  Café-Ñandú (%) ") == "cafenandu"
    assert normalizar("---") == ""


def test_numeros_normaliza_miles_y_decimales():
    assert numeros_de(["1.234,5 y 2,000", "año 2018", "-3"]) == {1234.5, 2.0, 2000.0, 2018.0, -3.0}


def test_etiquetas_son_categorias_y_series_unicas():
    celdas = [Celda("A", "x", 1, 1, 1), Celda("A", "y", 2, 1, 1), Celda("B", "x", 3, 1, 1), Celda(" ", "", 4, 1, 1)]
    assert etiquetas_de(celdas) == ["A", "x", "y", "B"]


@pytest.mark.parametrize("etiqueta,esperado", [
    ("Café", True), ("cafe", True), ("Arrox", True), ("Zzzzzz", False), ("Arroz con leche", True), ("Norte", True), ("Sur", True),
    ("Oriente", False), ("Pilatano", True), ("2018", True), ("2019", False), ("???", None),
])
def test_esta_anclada(etiqueta, esperado):
    lineas = [normalizar(t) for t in ["Café", "Norte Sur", "Arroz con leche", "Pilatanos", "2016 2018"]]
    assert esta_anclada(etiqueta, lineas, numeros_de(["2016 2018"])) is esperado


def test_etiqueta_corta_exige_coincidencia_exacta():
    assert esta_anclada("US", ["unitedstates"], set()) is False
    assert esta_anclada("US", ["us"], set()) is True


def test_medir_anclaje_cuenta_la_fraccion():
    a = medir_anclaje(_celdas(["Norte", "Sur", "Este", "Oeste"]), ["Norte", "Sur", "valor"])
    assert (a.n_etiquetas, a.n_ancladas, a.fraccion) == (4, 2, 0.5) and a.no_ancladas == ["Este", "Oeste"]
    assert a.n_lineas == 3 and a.palabras_mediana == 1.0


def test_medir_anclaje_sin_etiquetas_no_penaliza_pero_juzgar_lo_pide():
    a = medir_anclaje([], ["x"])
    assert a.fraccion == 1.0 and a.n_etiquetas == 0
    assert "etiqueta" in juzgar(a, Regla())


def test_juzgar_prosa_pocas_etiquetas_y_fraccion():
    r = Regla(umbral=0.5, min_etiquetas=3, max_palabras=3.0)
    prosa = medir_anclaje(_celdas(["contrato", "servicio", "plazo"]), ["el contrato de servicio tiene un plazo de diez dias"] * 3)
    assert prosa.fraccion == 1.0 and "prosa" in juzgar(prosa, r)
    assert "etiqueta" in juzgar(medir_anclaje(_celdas(["A", "B"]), ["A", "B"]), r)
    assert "impresas" in juzgar(medir_anclaje(_celdas(["Norte", "Sur", "Este"]), ["Norte"]), r)
    assert juzgar(medir_anclaje(_celdas(["Norte", "Sur", "Este"]), ["Norte", "Sur", "Este", "Total ventas", "1", "2", "3"]), r) == ""


def test_hibrido_entrega_la_lectura_si_sus_etiquetas_estan_impresas():
    lec = _Lector(TABLA)
    g = leer_hibrido(IMG, _lineas("Ventas por zona", "Norte", "Sur", "Café", "10", "20", "30"), lec)
    assert g.origen == "modelo" and g.tabla() and any(a.startswith("anclaje: 3/3") for a in g.avisos)


def test_hibrido_descarta_una_tabla_inventada_y_deja_a_f2_con_aviso():
    lec = _Lector(TABLA)
    g = leer_hibrido(IMG, _lineas("paisaje"), lec)
    assert lec.llamadas == 1 and g.origen == "clasico" and g.tabla() == []
    assert any(a.startswith("modelo: descartado") and "impresas" in a for a in g.avisos)


def test_hibrido_descarta_prosa_aunque_las_palabras_esten_impresas():
    lec = _Lector("t | v\nNorte | 1\nSur | 2\nCafé | 3\n")
    prosa = _lineas("la zona Norte y la zona Sur venden Café todos los dias del año",
                    "segun el informe anual de gestion del periodo anterior")
    g = leer_hibrido(IMG, prosa, lec)
    assert g.origen == "clasico" and any("prosa" in a for a in g.avisos)


def test_hibrido_no_llama_al_modelo_con_un_recorte_minusculo():
    lec = _Lector(TABLA)
    g = leer_hibrido(np.full((30, 40, 3), 255, np.uint8), _lineas("Norte", "Sur", "Café"), lec)
    assert lec.llamadas == 0 and g.origen == "clasico" and any("omitido" in a for a in g.avisos)


def test_hibrido_con_regla_none_conserva_el_comportamiento_anterior():
    g = leer_hibrido(np.full((30, 40, 3), 255, np.uint8), [], _Lector(TABLA), regla=None)
    assert g.origen == "modelo" and g.tabla()


def test_el_umbral_es_configurable_por_regla():
    lec = _Lector(TABLA)
    lineas = _lineas("Norte", "Sur", "otra", "cosa", "1", "2", "3")          # 2 de 3 etiquetas impresas (0.67)
    assert leer_hibrido(IMG, lineas, lec, regla=Regla(umbral=0.7)).origen == "clasico"
    assert leer_hibrido(IMG, lineas, lec, regla=Regla(umbral=0.7)).tabla() == []
    assert leer_hibrido(IMG, lineas, lec, regla=Regla(umbral=0.6)).origen == "modelo"


def test_regla_por_defecto_es_la_de_los_numeros():
    assert REGLA_ANCLAJE == Regla()


def test_variable_de_entorno_del_anclaje(monkeypatch, caplog):
    from legereocr.api import _graficos_regla

    monkeypatch.delenv("LEGERE_GRAFICOS_ANCLAJE", raising=False)
    assert _graficos_regla() == REGLA_ANCLAJE
    monkeypatch.setenv("LEGERE_GRAFICOS_ANCLAJE", "0")
    assert _graficos_regla() is None
    monkeypatch.setenv("LEGERE_GRAFICOS_ANCLAJE", "0.8")
    assert _graficos_regla().umbral == 0.8
    for malo in ("abc", "1.5", "-1", "nan"):
        monkeypatch.setenv("LEGERE_GRAFICOS_ANCLAJE", malo)
        with caplog.at_level(logging.WARNING, logger="legereocr.api"):
            caplog.clear()
            assert _graficos_regla() == REGLA_ANCLAJE
            assert any("default" in r.getMessage() for r in caplog.records)


def test_costo_acotado_con_ocr_hostil():
    import time

    lineas = ["x" * 5000] * 50 + ["abcdefgh" * 15] * 400                 # líneas enormes y miles de ventanas
    celdas = _celdas([f"etiqueta{i:03d}zz" for i in range(300)])
    t0 = time.perf_counter()
    a = medir_anclaje(celdas, lineas)
    assert time.perf_counter() - t0 < 5.0 and a.n_etiquetas == 300 and a.n_ancladas == 0


def test_fallo_de_memoria_del_modelo_deja_a_f2_y_lo_dice():
    class Falla:
        def generar(self, img, **_k):
            raise RuntimeError("Failed to allocate memory for requested buffer of size 805306368")

    g = leer_hibrido(IMG, _lineas("Norte"), Falla())
    assert g.origen == "clasico" and any("memoria insuficiente" in a for a in g.avisos)


# ---- puerta 2 (22-oct-2026): evidencia numérica, años a un dígito, OCR ampliado ----

def test_contar_numeros_cuenta_distintos_e_ignora_separadores():
    from legereocr.graficos.puerta import contar_numeros
    assert contar_numeros(["0 10 20", "20 30", "Norte"]) == 4
    assert contar_numeros(["1,000 y 1.000"]) == 1
    assert contar_numeros(["sin cifras"]) == 0


def test_anio_ancla_con_un_digito_de_diferencia_solo_si_se_pide():
    cs = _celdas(["2016", "2017", "2018"])
    ocr = ["2015", "2017", "2018"]                       # 2016 mal leído como 2015
    assert medir_anclaje(cs, ocr).n_ancladas == 2
    a = medir_anclaje(cs, ocr, tolerancia_anios=True)
    assert a.n_ancladas == 3 and a.fraccion == 1.0


def test_anio_con_dos_digitos_distintos_no_ancla():
    cs = _celdas(["2016"])
    assert medir_anclaje(cs, ["2025"], tolerancia_anios=True).n_ancladas == 0
    assert medir_anclaje(cs, ["201"], tolerancia_anios=True).n_ancladas == 0       # no es de 4 dígitos


def test_tolerancia_de_anios_no_toca_los_numeros_que_no_son_anios():
    cs = [Celda("12345", "", 1.0, 0.9, 0.9)]
    assert medir_anclaje(cs, ["12346"], tolerancia_anios=True).n_ancladas == 0
    assert medir_anclaje([Celda("45", "", 1.0, 0.9, 0.9)], ["46"], tolerancia_anios=True).n_ancladas == 0


def test_textos_extra_anclan_pero_no_cuentan_para_la_prosa():
    cs = _celdas(["Norte", "Sur", "Este"])
    a = medir_anclaje(cs, ["Norte"], textos_extra=["Sur", "Este"])
    assert a.n_ancladas == 3
    prosa = ["la zona Norte y la zona Sur venden mucho todos los dias"]
    assert medir_anclaje(cs, ["Norte"], textos_extra=prosa).palabras_mediana == 1.0


def test_juzgar_exige_numeros_y_valores_impresos_solo_si_la_regla_lo_pide():
    cs = [Celda(c, "", v, 0.9, 0.9) for c, v in (("Norte", 10.0), ("Sur", 20.0), ("Este", 30.0))]
    a = medir_anclaje(cs, ["Norte", "Sur", "Este"])
    assert a.n_numeros == 0 and a.n_valores == 3 and a.valores_ancla == 0.0
    assert juzgar(a, Regla(min_numeros=0)) == ""
    assert "número" in juzgar(a, Regla(min_numeros=2))
    assert "valores" in juzgar(a, Regla(min_numeros=0, min_valores=0.3))
    b = medir_anclaje(cs, ["Norte", "Sur", "Este", "10", "20", "30"])
    assert b.n_numeros == 3 and b.valores_ancla == 1.0
    assert juzgar(b, Regla(min_numeros=3, min_valores=0.9)) == ""


def test_regla_por_defecto_de_la_puerta_2():
    r = Regla()
    assert (r.min_numeros, r.min_valores, r.tolerancia_anios, r.ampliar_lado) == (3, 0.0, True, 0)


def test_hibrido_descarta_un_diagrama_sin_numeros_aunque_sus_rotulos_esten_impresos():
    lec = _Lector("t | v\nNorte | 1\nSur | 2\nCafé | 3\n")
    lineas = _lineas("Norte", "Sur", "Café")
    g = leer_hibrido(IMG, lineas, lec)
    assert g.origen == "clasico" and any("número" in a for a in g.avisos)
    assert leer_hibrido(IMG, lineas, lec, regla=Regla(min_numeros=0)).origen == "modelo"


def test_hibrido_entrega_un_grafico_con_marcas_de_eje():
    lec = _Lector("t | v\nNorte | 10\nSur | 20\nCafé | 30\n")
    g = leer_hibrido(IMG, _lineas("Norte", "Sur", "Café", "0", "10", "20", "30"), lec)
    assert g.origen == "modelo"

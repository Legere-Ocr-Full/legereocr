"""Mejoras de la unión de tablas entre páginas (oct-2026): cabecera plana con igual número de columnas, enteros pegados a
texto, reinicio de numeración tras una cabecera propia y retícula desplazada con evidencia fuerte. Sintético."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from legereocr.post import union_paginas as up
from legereocr.salidas.tablas_doc import CeldaDoc
from legereocr.tipos import Documento, Pagina, Transformacion

W, H = 1000, 1400


def _tabla(filas, y0, xs, consenso="solo_slanet"):
    celdas = [CeldaDoc(fila=i, columna=j, caja=(xs[j], y0 + i * 40, xs[j + 1], y0 + (i + 1) * 40), texto=t)
              for i, fila in enumerate(filas) for j, t in enumerate(fila)]
    return SimpleNamespace(region=(xs[0], y0, xs[-1], y0 + 40 * len(filas)), n_filas=len(filas), n_columnas=len(xs) - 1,
                           celdas=celdas, verificacion={"consenso": consenso})


def _doc(t1, t2):
    def pag(i, tablas):
        p = Pagina(indice=i, ancho=W, alto=H, lineas=[], transformacion=Transformacion())
        p.tablas = tablas
        return p
    return Documento(paginas=[pag(0, [t1]), pag(1, [t2])], ruta="x.pdf", version_pipeline="t")


def _filas(desde, hasta):
    return [[str(n), f"concepto basico {n}", str(n * 3), f"{n * 1000}.000"] for n in range(desde, hasta)]


XS = [100, 200, 600, 750, 900]
CAB = ["Item", "Descripcion", "Cant", "Valor"]


def _primera():
    return _tabla([CAB] + _filas(1, 26), 1400 - 40 * 26 - 40, XS)


def test_cabecera_pegada_en_una_celda_une_con_igual_numero_de_columnas():
    t2 = _tabla([["Item", "Descripcion", "Cant Valor", ""]] + _filas(26, 31), 120, XS)
    g = up.analizar(_doc(_primera(), t2))["tablas"][0]
    assert g["paginas"] == [0, 1] and g["cabecera_repetida"] is True


def test_sin_mejoras_no_reconoce_esa_cabecera(monkeypatch):
    monkeypatch.setenv("LEGERE_UNION_MEJORAS", "0")
    t2 = _tabla([["Item", "Descripcion", "Cant Valor", ""]] + _filas(26, 31), 120, XS)
    g = up.analizar(_doc(_primera(), t2))["tablas"]
    assert not g or g[0]["cabecera_repetida"] is False


def test_entero_pegado_a_texto_sigue_la_numeracion():
    filas = [["26 obra tecnico", "campo", "7", "5.083.000"]] + _filas(27, 31)
    r = up.analizar(_doc(_primera(), _tabla(filas, 120, XS)))
    assert r["tablas"] and r["tablas"][0]["paginas"] == [0, 1]


def test_cabecera_propia_con_numeracion_que_reinicia_no_une():
    t2 = _tabla([["Item", "Detalles", "Cant", "Valor neto"]] + _filas(1, 8), 120, XS)
    assert up.analizar(_doc(_primera(), t2))["tablas"] == []


def test_reticula_desplazada_con_evidencia_fuerte_une():
    xs2 = [100, 200, 640, 790, 900]
    t2 = _tabla(_filas(26, 31), 120, xs2, "ambos")
    t1 = _tabla([CAB] + _filas(1, 26), 1400 - 40 * 26 - 40, XS, "ambos")
    assert up.analizar(_doc(t1, t2))["tablas"][0]["paginas"] == [0, 1]


def test_tablas_distintas_sin_numeracion_ni_cabecera_no_unen():
    otra = [[f"x{n}", f"zona {n}", "si", "no"] for n in range(8)]
    t2 = _tabla([["Fecha", "Lugar", "Hora", "Aforo"]] + otra, 120, [100, 300, 500, 700, 900], "ambos")
    assert up.analizar(_doc(_primera(), t2))["tablas"] == []


@pytest.mark.parametrize("valor", ["0", "1"])
def test_interruptor_de_las_mejoras(monkeypatch, valor):
    monkeypatch.setenv("LEGERE_UNION_MEJORAS", valor)
    assert up._mejoras() is (valor != "0")


def test_reticula_desplazada_sin_numeracion_no_se_perdona():
    """Misma cabecera y otros anchos de columna, cuerpo sin numerar: es otra tabla (la cuenta es lo que perdona la retícula)."""
    cab = ["Proveedor", "Ciudad", "Plazo de entrega", "Valor de la oferta"]
    cuerpo = lambda p: [[f"Empresa{p}{k} SAS", f"Ciudad{p}{k}", f"{5 + k} dias", f"{k * 1000}.000"] for k in range(8)]
    t1 = _tabla([cab] + cuerpo("a") * 3, 1400 - 40 * 25 - 40, XS, "ambos")
    t2 = _tabla([cab] + cuerpo("b"), 120, [100, 260, 560, 760, 900], "ambos")
    r = up.analizar(_doc(t1, t2))
    assert r["tablas"] == []


# ---- vetos de oct-2026: cabecera con otro número, total general, retícula corrida, cabecera corta
CAB_ANIO = ["Proveedor", "Ciudad", "Plazo", "Valor ofertado vigencia {}"]
XS3 = [100, 300, 500, 700, 900]


def _prov(n0, n):
    return [[f"Empresa {k}", "Cali", f"{k % 90} dias", f"{k * 1000}.000"] for k in range(n0, n0 + n)]


def _cab_anio(anio):
    return [t.format(anio) for t in CAB_ANIO]


def _par_anio(a1, a2):
    t1 = _tabla([_cab_anio(a1)] + _prov(1, 30), 1400 - 40 * 31 - 40, XS3, "ambos")
    t2 = _tabla([_cab_anio(a2)] + _prov(40, 8), 120, XS3, "ambos")
    return _doc(t1, t2)


def test_cabecera_que_solo_cambia_el_anio_no_une():
    assert up.analizar(_par_anio(2023, 2024))["tablas"] == []


def test_misma_cabecera_y_mismo_anio_si_une():
    assert up.analizar(_par_anio(2023, 2023))["tablas"][0]["paginas"] == [0, 1]


def test_cabecera_con_numero_de_pagina_no_veta():
    t1 = _tabla([_cab_anio(2023)] + _prov(1, 30), 1400 - 40 * 31 - 40, XS3, "ambos")
    cab2 = ["Proveedor", "Ciudad", "Plazo", "Valor ofertado vigencia 2023 (continuación) pág. 2"]
    t2 = _tabla([cab2] + _prov(31, 8), 120, XS3, "ambos")
    r = up.analizar(_doc(t1, t2))["tablas"]
    assert r and r[0]["paginas"] == [0, 1]


def test_veto_digitos_se_apaga_por_variable(monkeypatch):
    monkeypatch.setenv("LEGERE_UNION_VETOS", "ninguno")
    assert up.analizar(_par_anio(2023, 2024))["tablas"][0]["paginas"] == [0, 1]


def test_veto_digitos_se_apaga_con_mejoras_cero(monkeypatch):
    monkeypatch.setenv("LEGERE_UNION_MEJORAS", "0")
    assert up.analizar(_par_anio(2023, 2024))["tablas"][0]["paginas"] == [0, 1]


def test_total_general_opt_in(monkeypatch):
    filas = [CAB] + _filas(1, 25) + [["", "Valor total", "", "9.999.000"]]
    t1 = _tabla(filas, 1400 - 40 * 27 - 40, XS)
    t2 = _tabla([CAB] + _filas(26, 31), 120, XS)
    assert up.analizar(_doc(t1, t2))["tablas"]            # por defecto no lo veta
    monkeypatch.setenv("LEGERE_UNION_VETOS", "digitos,total")
    assert up.analizar(_doc(t1, t2))["tablas"] == []


def test_reticula_corrida_sin_numeracion_opt_in(monkeypatch):
    xs2 = [100, 330, 530, 730, 930]            # 3 % del ancho de la página
    t1 = _tabla([CAB_ANIO] + _prov(1, 30), 1400 - 40 * 31 - 40, XS3, "ambos")
    t2 = _tabla([CAB_ANIO] + _prov(40, 8), 120, xs2, "ambos")
    assert up.analizar(_doc(t1, t2))["tablas"]
    monkeypatch.setenv("LEGERE_UNION_VETOS", "digitos,retcorrida")
    assert up.analizar(_doc(t1, t2))["tablas"] == []


def test_cabecera_corta_opt_in(monkeypatch):
    def cuerpo(n0, n):
        return [[f"Interventoria q{k}", "Registro de gestion tecnica del lote anual"] for k in range(n0, n0 + n)]
    xs = [100, 450, 900]
    t1 = _tabla([["Termino", "Definicion"]] + cuerpo(1, 30), 1400 - 40 * 31 - 40, xs, "ambos")
    t2 = _tabla([["Sigla", "Responsable"]] + cuerpo(40, 8), 120, xs, "ambos")
    assert up.analizar(_doc(t1, t2))["tablas"]
    monkeypatch.setenv("LEGERE_UNION_VETOS", "digitos,cabpropia")
    assert up.analizar(_doc(t1, t2))["tablas"] == []

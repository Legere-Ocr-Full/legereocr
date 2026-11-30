"""Señal ``texto_sin_cabecera``: tablas de texto de 2 columnas con rayas, sin cabecera repetida. Sintético."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from legereocr.post import union_paginas as up
from legereocr.salidas.tablas_doc import CeldaDoc
from legereocr.tipos import Documento, Pagina, Transformacion

W, H = 1000, 1400
XS = [100, 380, 900]
TERMINOS = ["Acta", "ANEXO 3", "Pliego No. 12", "Garantia de seriedad", "IVA (impuesto)", "Aval", "Cesion de contrato",
            "RUP", "Adenda 2", "Poliza"]
DEFINICIONES = ["Describe el alcance de las obras del contrato", "Fija el plazo de entrega segun el art. 14",
                "Regula la forma de pago de cada anexo", "Designa las partes del contrato dentro de 30 dias",
                "Define el valor estimado del proceso", "Establece los requisitos tecnicos de la oferta",
                "Autoriza la cesion previa de las obligaciones", "Reconoce la entidad contratante - SIC",
                "Determina el lugar de ejecucion de la obra", "Comprende el orden de prelacion (ver anexo 5)"]


def _tabla(filas, y0, xs=XS, consenso="ambos"):
    celdas = [CeldaDoc(fila=i, columna=j, caja=(xs[j], y0 + i * 40, xs[j + 1], y0 + (i + 1) * 40), texto=t)
              for i, fila in enumerate(filas) for j, t in enumerate(fila)]
    return SimpleNamespace(region=(xs[0], y0, xs[-1], y0 + 40 * len(filas)), n_filas=len(filas), n_columnas=len(xs) - 1,
                           celdas=celdas, verificacion={"consenso": consenso}, fronteras_x=list(xs))


def _doc(t1, t2):
    def pag(i, tablas):
        p = Pagina(indice=i, ancho=W, alto=H, lineas=[], transformacion=Transformacion())
        p.tablas = tablas
        return p
    return Documento(paginas=[pag(0, [t1]), pag(1, [t2])], ruta="x.pdf", version_pipeline="t")


def _glosario(desde, hasta):
    return [[TERMINOS[n % 10], DEFINICIONES[(n * 3) % 10] + (f" {n}" if n % 3 == 0 else "")] for n in range(desde, hasta)]


def _primera():
    return _tabla([["Termino", "Definicion"]] + _glosario(0, 13), 1300 - 40 * 14)


@pytest.fixture
def encendida(monkeypatch):
    monkeypatch.setitem(up._PESOS_TABLA, "texto_sin_cabecera", 1.0)


def _une(r):
    return bool(r["tablas"]) and r["tablas"][0]["paginas"] == [0, 1]


def test_continuacion_de_texto_sin_cabecera_une(encendida):
    r = up.analizar(_doc(_primera(), _tabla(_glosario(13, 22), 120)))
    assert _une(r)
    assert "texto_sin_cabecera" in r["tablas"][0]["senales"][0]


def test_cabecera_propia_corta_no_une(encendida):
    segunda = _tabla([["Sigla", "Se entiende por"]] + _glosario(13, 22), 120)
    assert not _une(up.analizar(_doc(_primera(), segunda)))


def test_directorio_de_telefonos_tras_un_glosario_no_une(encendida):
    contactos = [[f"Jefe area {n}", f"Ext. {1000 + n * 37} - 60{n % 8 + 1}{3000000 + n * 12345}"] for n in range(9)]
    assert not _une(up.analizar(_doc(_primera(), _tabla(contactos, 120))))


def test_sin_reticula_alineada_no_une(encendida):
    desplazada = _tabla(_glosario(13, 22), 120, [100, 480, 900])
    assert not _une(up.analizar(_doc(_primera(), desplazada)))


def test_tablas_numericas_no_usan_la_senal(encendida):
    num = [[f"{n}", f"Item {n}", f"{n * 1000}"] for n in range(1, 14)]
    t1 = _tabla([["No", "Item", "Valor"]] + num, 1300 - 40 * 14, [100, 300, 600, 900])
    t2 = _tabla([["Fecha", "Zona", "Monto"]] + num[:8], 120, [100, 300, 600, 900])
    r = up.analizar(_doc(t1, t2))
    assert not any("texto_sin_cabecera" in s for g in r["tablas"] for s in g["senales"])


def test_apagada_por_defecto_no_une_ni_anota():
    assert up._PESOS_TABLA["texto_sin_cabecera"] == 0.0
    r = up.analizar(_doc(_primera(), _tabla(_glosario(13, 22), 120)))
    assert not any("texto_sin_cabecera" in s for g in r["tablas"] for s in g["senales"])

"""Union: marcas de continuacion fuera de la comparacion de cabeceras y cabecera repetida fuera de la caja."""
import pytest

from legereocr.post import union_paginas as up
from tests.test_union_paginas import CAB, doc, filas, linea, pagina, tabla, par_tablas


def _cab(extra):
    return CAB[:-1] + [extra]


@pytest.mark.parametrize("marca", ["Valor (continuacion 2)", "Valor (cont.)", "Valor continued 3", "Valor (continua\u00e7\u00e3o 2)",
                                   "Valor (suite)", "Hoja 3 de 6 Valor"])
def test_marca_con_numero_no_cambia_la_cabecera(marca, monkeypatch):
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "marcas")
    f1 = [_cab("Valor")] + filas(1, 12, cab=False)
    f2 = [_cab(marca)] + filas(13, 20, cab=False)
    d, t = par_tablas(f1, f2)
    assert len(up.analizar(d, t)["tablas"]) == 1


def test_sin_la_variante_la_marca_con_numero_no_se_reconoce(monkeypatch):
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "ninguno")
    f1 = [_cab("Cuadro 3 Valor total")] + filas(1, 12, cab=False)
    f2 = [_cab("Cuadro 3 (continuacion 2) Valor total")] + filas(13, 20, cab=False)
    assert not up._fila_igual(f1[0], f2[0])
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "marcas")
    assert up._fila_igual(f1[0], f2[0])


def test_cuadro_distinto_sigue_siendo_otra_tabla(monkeypatch):
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "marcas")
    f1 = [_cab("Cuadro 3 Valor total")] + filas(1, 12, cab=False)
    f2 = [_cab("Cuadro 4 Valor total")] + filas(1, 8, cab=False)
    d, t = par_tablas(f1, f2)
    assert not up.analizar(d, t)["tablas"]


def test_fecha_en_la_cabecera_no_se_toma_por_pagina(monkeypatch):
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "marcas")
    assert up._sin_marcas("Saldo al 31/01") == "saldo al 31/01"


def test_cabecera_fuera_de_la_caja_cuenta_como_repetida(monkeypatch):
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "cabfuera")
    f1 = filas(1, 12)
    t1 = tabla(f1, 1300 - 40 * len(f1))
    t2 = tabla(filas(13, 20, cab=False), 160)    # la caja arranca en la primera fila de datos
    cab = [linea(x, 100 + 150 * k, 112) for k, x in enumerate(CAB)]
    d = doc(pagina(0), pagina(1, cab))
    r = up.analizar(d, {0: [t1], 1: [t2]})
    assert len(r["tablas"]) == 1
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "ninguno")
    assert not up.analizar(d, {0: [t1], 1: [t2]})["tablas"]


def test_titulo_nuevo_encima_no_es_cabecera_fuera(monkeypatch):
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "cabfuera")
    t1 = tabla(filas(1, 12), 800)
    t2 = tabla(filas(13, 20, cab=False), 160)
    d = doc(pagina(0), pagina(1, [linea("2. Relacion de otros equipos", 100, 120)]))
    assert not up.analizar(d, {0: [t1], 1: [t2]})["tablas"]


@pytest.mark.parametrize("a,b", [
    ("Valor total p\u00e1gina No. 2", "Valor total p\u00e1gina No. 3"),
    ("Valor total Parte 1", "Valor total Parte 2"),
    ("Saldo acumulado al 31 de enero", "Saldo acumulado al 28 de febrero"),
    ("Hoja 2 de 5 Valor total", "Hoja 3 de 5 Valor total"),
    ("Valor total pag. 9", "Valor total pag. 10"),
])
def test_numero_legitimo_que_cambia_no_veta(a, b, monkeypatch):
    from types import SimpleNamespace as NS
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "marcas,secuencia")
    cols = ["Item", "Descripcion", "Cantidad"]
    assert not up._cabecera_otro_numero(NS(filas=[cols + [a]]), NS(filas=[cols + [b]]))


@pytest.mark.parametrize("a,b", [
    ("Valor ofertado vigencia 2025", "Valor ofertado vigencia 2026"),
    ("Valor del lote 3", "Valor del lote 4"),
    ("Saldo acumulado al 31 de enero de 2025", "Saldo acumulado al 28 de febrero de 2026"),
])
def test_anio_y_lote_distintos_siguen_vetando(a, b, monkeypatch):
    from types import SimpleNamespace as NS
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "marcas,secuencia")
    cols = ["Item", "Descripcion", "Cantidad"]
    assert up._cabecera_otro_numero(NS(filas=[cols + [a]]), NS(filas=[cols + [b]]))


# --- cabfuera2: el renglon de arriba debe estar sobre las columnas de la cabecera, no ser un titulo suelto
def _escena(textos_cajas, xs_cab=(0, 200, 400, 600, 800), xs_act=None):
    from types import SimpleNamespace as NS
    n = len(xs_cab) - 1
    cabeza = NS(filas=[["Descripcion", "Cantidad", "Valor", "total"][:n]], n_c=n, xs=[x / 1000 for x in xs_cab])
    tc = NS(caja=(100.0, 300.0, 900.0, 900.0), x0=0.1, x1=0.9, n_c=n,
            xs=[x / 1000 for x in (xs_act or xs_cab)] if xs_act != "sin" else [0.1, 0.9])
    lineas = [NS(texto=t, caja=c) for t, c in textos_cajas]
    pc = NS(p=NS(ancho=1000.0), linea=lambda k: lineas[k], fuera_de_tablas=lambda: list(range(len(lineas))))
    return pc, tc, cabeza


def _lcf(pc, tc, cabeza, extra):
    return up._lineas_de_cabecera_fuera(pc, tc, cabeza)


def test_cabecera_partida_sobre_sus_columnas_se_acepta(monkeypatch):
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "cabfuera,cabcol,cabpos")
    pc, tc, cab = _escena([("Descripcion", (110, 270, 250, 290)), ("Cantidad", (310, 270, 390, 290)),
                           ("Valor", (510, 270, 590, 290)), ("total", (710, 270, 790, 290))])
    assert len(up._lineas_de_cabecera_fuera(pc, tc, cab)) == 4


def test_titulo_centrado_con_palabras_de_celdas_lejanas_se_rechaza(monkeypatch):
    pc, tc, cab = _escena([("Descripcion Cantidad Valor total", (360, 270, 640, 290))])
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "cabfuera")
    assert up._lineas_de_cabecera_fuera(pc, tc, cab)            # hoy: se acepta (el agujero)
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "cabfuera,cabcol")
    assert not up._lineas_de_cabecera_fuera(pc, tc, cab)


def test_titulo_ancho_con_palabras_mal_puestas_se_rechaza_por_posicion(monkeypatch):
    pc, tc, cab = _escena([("Valor total Descripcion Cantidad", (110, 270, 890, 290))])
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "cabfuera,cabcol")
    assert up._lineas_de_cabecera_fuera(pc, tc, cab)            # abarca todas las columnas: la extension no lo detecta
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "cabfuera,cabcol,cabpos")
    assert not up._lineas_de_cabecera_fuera(pc, tc, cab)


def test_sin_fronteras_utiles_se_conserva_el_criterio_anterior(monkeypatch):
    from types import SimpleNamespace as NS
    pc, tc, cab = _escena([("Descripcion Cantidad Valor total", (360, 270, 640, 290))])
    cab.xs = [0.1, 0.9]
    tc.xs = [0.1, 0.9]
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "cabfuera,cabcol,cabpos")
    assert up._lineas_de_cabecera_fuera(pc, tc, cab)


def test_un_solo_renglon_corto_no_es_cabecera_con_cabuno(monkeypatch):
    pc, tc, cab = _escena([("Descripcion Cantidad Valor total", (360, 270, 640, 290))])
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "cabfuera,cabuno")
    assert not up._lineas_de_cabecera_fuera(pc, tc, cab)

"""Vetos de la verificacion: numrob, colseq, sinperfil."""
from legereocr.post import union_paginas as up
from tests.test_union_colmap_sintabla import COLS, _con, _par, _renglon
from tests.test_union_paginas import CAB, doc, filas, pagina, tabla

BASE = "marcas,cabfuera,cabcol,colmap,colnum"
F1 = [["Ítem", "Descripción", "Cantidad Valor"]] + [[str(n), f"Concepto {n}", f"{n * 2}"] for n in range(1, 13)]
XS3, XS4 = [100, 300, 560, 900], [100, 300, 560, 700, 900]


def _f2(primeros):
    cab = ["Ítem", "Descripción", "Cantidad", "Valor"]
    return [cab] + [[p, f"Otro {k}", str(k * 2), "1"] for k, p in enumerate(primeros, 1)]


def test_numrob_inicio_ilegible_que_reinicia_no_une(monkeypatch):
    d, t = _par(F1, _f2(["e", "2", "3", "4"]), XS3, XS4)
    _con(monkeypatch, BASE)
    assert len(up.analizar(d, t)["tablas"]) == 1          # sin la variante la fila ilegible esconde el reinicio
    _con(monkeypatch, BASE + ",numrob")
    assert not up.analizar(d, t)["tablas"]


def test_numrob_inicio_ilegible_que_sigue_une(monkeypatch):
    d, t = _par(F1, _f2(["e", "14", "15", "16"]), XS3, XS4)
    _con(monkeypatch, BASE + ",numrob,colseq")
    assert len(up.analizar(d, t)["tablas"]) == 1


def test_colseq_columnas_perdidas_sin_numeracion_no_unen(monkeypatch):
    f1 = [["Ítem", "Descripción", "Cantidad", "Valor"]] + [[str(n), f"Concepto {n}", str(n), "1"] for n in range(1, 13)]
    f2 = [["Descripción", "Cantidad", "Valor"]] + [[f"Resumen {n}", str(n), "1"] for n in range(1, 6)]
    d, t = _par(f1, f2, XS4, [300, 560, 700, 900])
    _con(monkeypatch, BASE)
    assert len(up.analizar(d, t)["tablas"]) == 1          # el resumen con la cabecera contenida se cuela sin la variante
    _con(monkeypatch, BASE + ",colseq")
    assert not up.analizar(d, t)["tablas"]


def test_colseq_con_numeracion_que_sigue_une(monkeypatch):
    f2 = _f2(["13", "14", "15"])
    d, t = _par(F1, f2, XS3, XS4)
    _con(monkeypatch, BASE + ",numrob,colseq")
    assert len(up.analizar(d, t)["tablas"]) == 1


def _lista(textos_por_n, primer=13, n=5):
    t1 = tabla(filas(1, 12), 1300 - 40 * 13)
    ls = []
    for k in range(n):
        ls += _renglon(100 + 40 * k, textos_por_n(primer + k))
    return doc(pagina(0), pagina(1, ls)), {0: [t1], 1: []}


def test_sinperfil_lista_de_anexos_con_numerales_no_une(monkeypatch):
    d, t = _lista(lambda n: [f"{n}.", f"Anexo {n}", f"folios {n}", f"pág. {n}"])
    _con(monkeypatch, "marcas,cabfuera,cabcol,sintabla")
    assert len(up.analizar(d, t)["sin_tabla"]) == 1
    _con(monkeypatch, "marcas,cabfuera,cabcol,sintabla,sinperfil")
    assert up.analizar(d, t)["sin_tabla"] == []


def test_sinperfil_renglones_del_mismo_tipo_unen(monkeypatch):
    d, t = _lista(lambda n: [str(n), f"Concepto {n}", str(n * 2), f"{n * 1000}"])
    _con(monkeypatch, "marcas,cabfuera,cabcol,sintabla,sinperfil")
    assert len(up.analizar(d, t)["sin_tabla"]) == 1


def test_sinambas_exige_las_dos_senales(monkeypatch):
    d, t = _lista(lambda n: [str(n), f"Concepto {n}", str(n * 2), f"{n * 1000}"])
    _con(monkeypatch, "marcas,cabfuera,cabcol,sintabla,sinambas")
    assert up.analizar(d, t)["sin_tabla"] == []            # solo numeracion: sin cabecera repetida
    assert COLS and CAB

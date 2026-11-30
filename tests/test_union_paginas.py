"""Unión de tablas y párrafos entre páginas (``legereocr.post.union_paginas``): documentos 100 % sintéticos."""
from __future__ import annotations

import pytest

from legereocr.post import union_paginas as up
from legereocr.salidas.tablas_doc import CeldaDoc, TablaDoc
from legereocr.tipos import Documento, Linea, Pagina, Transformacion

W, H = 1000, 1400
COLS = [100, 300, 600, 800, 900]          # fronteras de 4 columnas


def linea(texto, x0, y0, x1=None, alto=24):
    return Linea(texto=texto, caja=(x0, y0, x1 or x0 + 12 * len(texto), y0 + alto), confianza=0.99, palabras=[])


def tabla(filas, y0, xs=COLS, alto_fila=40):
    celdas = []
    for i, fila in enumerate(filas):
        for j, t in enumerate(fila):
            celdas.append(CeldaDoc(fila=i, columna=j, caja=(xs[j], y0 + i * alto_fila, xs[j + 1], y0 + (i + 1) * alto_fila),
                                   texto=t))
    return TablaDoc(caja=(xs[0], y0, xs[-1], y0 + len(filas) * alto_fila), n_filas=len(filas),
                    n_columnas=len(xs) - 1, celdas=celdas, fronteras_x=list(xs))


def pagina(i, lineas=(), indice_extra=()):
    base = [linea("ENCABEZADO DEL INFORME", 100, 40), linea(f"Página {i + 1} de 3", 400, 1340)]
    return Pagina(indice=i, ancho=W, alto=H, lineas=base + list(lineas), transformacion=Transformacion())


CAB = ["Ítem", "Descripción", "Cantidad", "Valor"]


def filas(desde, hasta, cab=True):
    cuerpo = [[str(n), f"Concepto {n}", str(n * 2), f"{n * 1000}"] for n in range(desde, hasta + 1)]
    return ([CAB] if cab else []) + cuerpo


def doc(*paginas):
    return Documento(paginas=list(paginas), ruta="x.pdf", version_pipeline="t")


def par_tablas(f1, f2, previo=(), antes=(), y2=120, y1=None):
    """Dos páginas: tabla al pie en la 1, tabla arriba en la 2."""
    t1, t2 = tabla(f1, y1 if y1 is not None else 1300 - 40 * len(f1)), tabla(f2, y2)
    d = doc(pagina(0, previo), pagina(1, antes))
    return d, {0: [t1], 1: [t2]}


def test_partida_con_cabecera_repetida():
    d, t = par_tablas(filas(1, 12), filas(13, 20))
    r = up.anotar_documento(d, t)
    assert len(r["tablas"]) == 1 and r["tablas"][0]["cabecera_repetida"] and r["tablas"][0]["filas_cabecera"] == 1
    assert d.paginas[1].diagnostico["union"]["tablas"][0]["continua_de"] == {"pagina": 0, "tabla": 0}
    assert up.enlaces_tabla(d, 0, 0)["continua_en"] == {"pagina": 1, "tabla": 0}


def test_partida_sin_cabecera_numeracion_y_reticula():
    d, t = par_tablas(filas(1, 12), filas(13, 20, cab=False))
    r = up.analizar(d, t)
    assert len(r["tablas"]) == 1 and not r["tablas"][0]["cabecera_repetida"]
    assert "numeracion_continua" in r["tablas"][0]["senales"][0]


def test_tabla_distinta_igual_columnado_con_titulo_no_une():
    nueva = filas(1, 8)
    d, t = par_tablas(filas(1, 12), nueva, antes=[linea("Cuadro 2. Precios unitarios", 100, 80)], y2=120)
    assert up.analizar(d, t)["tablas"] == []


def test_tabla_distinta_sin_titulo_reinicia_numeracion_no_une():
    d, t = par_tablas(filas(1, 12), filas(1, 8))
    r = up.analizar(d, t)
    assert r["tablas"] == [] and "numeracion_reinicia" in r["rechazos"][0]["motivos"]


def test_tabla_cerrada_con_total_no_une():
    f1 = filas(1, 11) + [["", "Total", "", "99000"]]
    d, t = par_tablas(f1, filas(1, 5))
    assert up.analizar(d, t)["tablas"] == []


def test_tabla_seguida_de_texto_no_une():
    d, t = par_tablas(filas(1, 10), filas(11, 15), previo=[linea("Fuente: elaboración propia", 100, 1285)], y1=800)
    assert up.analizar(d, t)["tablas"] == []


def test_marca_de_continuacion_cuenta_y_no_es_texto_intermedio():
    d, t = par_tablas(filas(1, 12), filas(13, 20, cab=False), antes=[linea("(cont.)", 100, 80)])
    r = up.analizar(d, t)
    assert len(r["tablas"]) == 1 and "marca_continuacion" in r["tablas"][0]["senales"][0]


def test_una_sola_senal_no_alcanza_sin_cabecera():
    # sin cabecera repetida, texto sin números y misma retícula: solo 1 señal
    libre = ["uno", "Dos 2", "tres-3", "CUATRO", "cinco y 6"]       # texto libre: la forma no dice nada
    f1 = [["a", "b", "c", "d"]] + [[libre[i % 5], libre[(i + 1) % 5], libre[(i + 2) % 5], libre[(i + 3) % 5]]
                                    for i in range(10)]
    f2 = [[libre[i % 5], libre[(i + 2) % 5], libre[(i + 3) % 5], libre[(i + 1) % 5]] for i in range(5)]
    d, t = par_tablas(f1, f2)
    r = up.analizar(d, t)
    assert r["tablas"] == [] and r["rechazos"][0]["motivos"] == ["evidencia_insuficiente"]


def test_distinto_numero_de_columnas_no_une(monkeypatch):
    # sin `colmap` el veto de columnas es duro; con `colmap` solo cede si las fronteras mapean y la cabecera es la misma
    monkeypatch.setenv("LEGERE_UNION_EXTRA", "marcas,cabfuera,cabcol")
    d, t = par_tablas(filas(1, 12), filas(13, 20))
    t[1] = [tabla([f[:3] for f in filas(13, 20)], 120, xs=COLS[:4])]
    assert up.analizar(d, t)["tablas"] == []


def test_tres_paginas_encadenan():
    t = {0: [tabla(filas(1, 12), 800)], 1: [tabla(filas(13, 30), 100, alto_fila=60)], 2: [tabla(filas(31, 34), 100)]}
    t[1] = [tabla(filas(13, 30), 100, alto_fila=60)]
    d = doc(pagina(0), pagina(1), pagina(2))
    r = up.analizar(d, t)
    assert [g["paginas"] for g in r["tablas"]] == [[0, 1, 2]]


def test_encabezado_y_pie_no_son_texto_intermedio():
    # el encabezado repetido y el folio ya están en pagina(); la unión funciona con ellos presentes
    d, t = par_tablas(filas(1, 12), filas(13, 15))
    assert len(up.analizar(d, t)["tablas"]) == 1


def test_sin_tablas_no_hay_uniones():
    d = doc(pagina(0), pagina(1))
    assert up.anotar_documento(d)["tablas"] == []
    assert d.paginas[0].diagnostico["union"]["tablas"] == []


# ------------------------------------------------------------------ párrafos
def cuerpo(pagina_i, textos, y_ini, x0=100, ancho_completo=True):
    return [linea(t, x0, y_ini + 30 * k, x1=900 if ancho_completo else None) for k, t in enumerate(textos)]


def doc_parrafo(ultimo, primero, x0_primero=100, x1_ultimo=900, extra_c=()):
    base = cuerpo(0, [f"el texto numero {n} del cuerpo ocupa todo el ancho de la columna util" for n in range(36)], 100)
    p0 = pagina(0, base + [linea(ultimo, 100, 1200, x1=x1_ultimo)])
    base1 = [linea(primero, x0_primero, 100, x1=500)] + cuerpo(1, [f"otro renglon {n} de cuerpo de ancho completo aqui" for n in range(10)], 130)
    return doc(p0, pagina(1, base1 + list(extra_c)))


def test_parrafo_partido_une():
    d = doc_parrafo("que se firma entre las partes con ocasión de", "la ejecución del convenio marco.")
    r = up.anotar_documento(d)
    assert len(r["parrafos"]) == 1 and r["parrafos"][0]["de"]["pagina"] == 0 and r["parrafos"][0]["a"]["pagina"] == 1
    assert d.paginas[1].diagnostico["union"]["parrafo"]["continua_de"]["pagina"] == 0


def test_parrafo_que_acaba_justo_en_el_pie_no_une():
    d = doc_parrafo("y con esto se da por concluido el asunto.", "La segunda parte arranca con otro tema.")
    assert up.analizar(d)["parrafos"] == []


def test_parrafo_siguiente_con_sangria_no_une():
    d = doc_parrafo("que se firma entre las partes con ocasión de", "la ejecución del convenio marco.", x0_primero=160)
    assert up.analizar(d)["parrafos"] == []


def test_parrafo_ultima_linea_corta_y_mayuscula_no_une():
    d = doc_parrafo("que se firma entre las partes", "La ejecución del convenio marco.", x1_ultimo=500)
    assert up.analizar(d)["parrafos"] == []


def test_parrafo_minuscula_une_aunque_el_renglon_no_este_lleno():
    d = doc_parrafo("que se firma entre las partes", "la ejecución del convenio marco.", x1_ultimo=700)
    assert len(up.analizar(d)["parrafos"]) == 1


def test_parrafo_mayuscula_sin_cierre_abierto_no_une_aunque_el_renglon_este_lleno():
    d = doc_parrafo("y se pasa al siguiente punto del orden", "La segunda parte arranca con otro tema.")
    assert up.analizar(d)["parrafos"] == []


def test_parrafo_cierre_abierto_y_renglon_lleno_une():
    d = doc_parrafo("que se firma entre las partes con ocasión de", "La ejecución del convenio marco.")
    assert "cierre_abierto" in up.analizar(d)["parrafos"][0]["senales"]


def test_parrafo_vineta_no_une():
    d = doc_parrafo("que se firma entre las partes con ocasión de", "- la ejecución del convenio marco.")
    assert up.analizar(d)["parrafos"] == []


# ------------------------------------------------------------------ tablas: forma de las columnas, retícula y cabecera propia
def _filas_tipadas(desde, hasta, texto=False):
    est = ["Pendiente", "Aprobado", "En curso", "Revisado"]
    return [[f"K{n:03d}" if not texto else ["Zona norte", "Zona sur"][n % 2], f"suministro A{n:03d}",
             est[n % 4] if texto else f"{n}.{n:03d}", str(n)] for n in range(desde, hasta + 1)]


def test_columnas_de_igual_forma_y_reticula_unen_tabla_de_texto_sin_cabecera_repetida():
    d, t = par_tablas([CAB] + _filas_tipadas(1, 12, True), _filas_tipadas(13, 20, True))
    r = up.analizar(d, t)
    assert len(r["tablas"]) == 1 and {"reticula", "columnas_compatibles"} <= set(r["tablas"][0]["senales"][0])


def test_columnas_de_otro_tipo_no_unen():
    d, t = par_tablas([CAB] + _filas_tipadas(1, 12), _filas_tipadas(13, 20, True))
    r = up.analizar(d, t)
    assert r["tablas"] == [] and "columnas_incompatibles" in r["rechazos"][0]["motivos"]


def test_reticula_distinta_no_une():
    t1 = tabla([CAB] + _filas_tipadas(1, 12), 1300 - 40 * 13)
    t2 = tabla(_filas_tipadas(13, 20), 120, xs=[100, 200, 500, 700, 900])
    d = doc(pagina(0), pagina(1))
    r = up.analizar(d, {0: [t1], 1: [t2]})
    assert r["tablas"] == []


def test_primera_fila_con_cabecera_propia_distinta_no_une():
    otra = [["Zona", "Responsable", "Estado", "Notas"]] + _filas_tipadas(13, 20)
    d, t = par_tablas([CAB] + _filas_tipadas(1, 12), otra)
    r = up.analizar(d, t)
    assert r["tablas"] == [] and "cabecera_propia_distinta" in r["rechazos"][0]["motivos"]


def test_parrafo_titulo_siguiente_no_une():
    d = doc_parrafo("que se firma entre las partes con ocasión de", "Condiciones generales")
    assert up.analizar(d)["parrafos"] == []


def test_texto_union_desguiona():
    assert up.texto_union("la ejecu-", "ción del plan") == "la ejecución del plan"
    assert up.texto_union("hasta", "aquí") == "hasta aquí"


def test_cabecera_con_ocr_ruidoso_se_reconoce():
    f2 = [["Item", "Descripcion", "Cantidad", "Valor"]] + filas(13, 16, cab=False)
    d, t = par_tablas(filas(1, 12), f2)
    assert up.analizar(d, t)["tablas"][0]["cabecera_repetida"]


def test_excel_tabla_partida_es_una_hoja(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from legereocr.salidas.excel import documento_a_excel

    d, t = par_tablas(filas(1, 12), filas(13, 20))
    assert documento_a_excel(d, tmp_path / "o.xlsx", t) == 1
    wb = openpyxl.load_workbook(tmp_path / "o.xlsx")
    hojas = wb.sheetnames
    assert hojas[1] == "P1-2-T1" and not any(h.startswith("P2-") for h in hojas)
    ws = wb["P1-2-T1"]
    primera = [ws.cell(row=r, column=1).value for r in range(1, ws.max_row + 1)]
    assert primera[0] == "Ítem" and primera.count("Ítem") == 1       # cabecera repetida quitada
    assert ws.max_row == 1 + 20
    ind = wb["Índice"]
    assert ind.cell(row=2, column=9).value == "1-2" and ind.cell(row=2, column=3).value == 21


def test_excel_tablas_distintas_son_hojas_distintas(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from legereocr.salidas.excel import documento_a_excel

    d, t = par_tablas(filas(1, 12), filas(1, 8))
    assert documento_a_excel(d, tmp_path / "o.xlsx", t) == 2
    assert {"P1-T1", "P2-T1"} <= set(openpyxl.load_workbook(tmp_path / "o.xlsx").sheetnames)


def test_json_del_cli_enlaza_la_continuacion():
    from legereocr import cli
    from legereocr.tablas import Celda, Tabla

    def n3(td):
        celdas = [Celda(fila=c.fila, columna=c.columna, rowspan=1, colspan=1, caja=c.caja, texto=c.texto,
                        confianza=0.9, conf_estructura=0.9, conf_ocr=0.9) for c in td.celdas]
        return Tabla(region=td.caja, confianza_region=0.9, n_filas=td.n_filas, n_columnas=td.n_columnas,
                     celdas=celdas, encabezados=[], registros=[])

    d, t = par_tablas(filas(1, 12), filas(13, 20))
    d.paginas[0].tablas, d.paginas[1].tablas = [n3(t[0][0])], [n3(t[1][0])]
    datos = cli._documento_json(d)
    assert datos["paginas"][0]["tablas"][0]["continuacion"]["continua_en"] == {"pagina": 1, "tabla": 0}
    assert datos["paginas"][1]["tablas"][0]["continuacion"]["cabecera_repetida"] is True
    assert datos["diagnostico"]["union_paginas"]["tablas"][0]["paginas"] == [0, 1]


def test_tabla_cerrada_con_total_sin_numeracion_no_une():
    f1 = filas(1, 11, cab=True)
    f1 = [f if i == 0 else ["", f[1], f[2], f[3]] for i, f in enumerate(f1)] + [["", "Total", "", "99000"]]
    d, t = par_tablas(f1, filas(1, 5))
    r = up.analizar(d, t)
    assert r["tablas"] == [] and "la_primera_cierra_con_total" in r["rechazos"][0]["motivos"]


def test_parrafo_etiqueta_con_dos_puntos_une():
    d = doc_parrafo("que se firma entre las partes con ocasión de", "la ejecución del convenio marco.")
    assert up.analizar(d)["parrafos"]

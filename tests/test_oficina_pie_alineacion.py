"""Word/Excel de facturas: pie de totales, cifras a la derecha y bloques que no son tabla."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from legereocr.salidas import tablas_doc, word_tablas
from legereocr.salidas.tablas_doc import CeldaDoc, TablaDoc
from legereocr.tablas.pie import ampliar_con_pie, filas_de_pie
from legereocr.tipos import Campo, Linea, Pagina, Transformacion

RAIZ = Path(__file__).resolve().parent.parent


def _ln(texto, x0, y0, x1, y1):
    return Linea(texto=texto, caja=(float(x0), float(y0), float(x1), float(y1)), confianza=0.99, palabras=[])


def _cuerpo():
    """Cuerpo de factura: montos alineados a la derecha en x = 1600."""
    lineas = []
    for i, m in enumerate(["$ 860.000", "$ 1.734.000", "$ 222.000", "$ 1.860.000"]):
        y = 700 + 70 * i
        lineas.append(_ln("x", 100, y, 300, y + 40))
        lineas.append(_ln(m, 1600 - 20 * len(m), y, 1600, y + 40))
    return lineas


def _tabla_n3(n_filas, region=(90, 640, 1620, 1000),
              textos_ultima=("Total", "$ 860.000", "$ 1.734.000", "$ 222.000")):
    celdas = [SimpleNamespace(fila=i, columna=1, colspan=1, texto=t, es_encabezado=i == 0)
              for i, t in enumerate(textos_ultima)]
    return SimpleNamespace(region=region, n_filas=n_filas, n_columnas=2, celdas=celdas, dudosa=False,
                           confianza_region=0.9, verificacion={})


def _pagina(lineas):
    return SimpleNamespace(lineas=lineas)


# ---- defecto 1: pie de totales ----

def test_pie_de_totales_entra_en_la_tabla():
    pie = [_ln("Subtotal", 1200, 1020, 1340, 1060), _ln("$ 5.087.000", 1390, 1020, 1600, 1060),
           _ln("TOTAL A PAGAR", 1050, 1090, 1340, 1130), _ln("$ 6.053.530", 1390, 1090, 1600, 1130)]
    pagina = _pagina(_cuerpo() + pie)
    tabla = _tabla_n3(4)
    nueva = _tabla_n3(6, textos_ultima=("Total", "$ 860.000", "$ 1.734.000", "$ 222.000", "$ 5.087.000",
                                        "$ 6.053.530"))
    cajas = []

    def extraer(caja):
        cajas.append(caja)
        return nueva

    assert len(filas_de_pie(pagina.lineas, tabla.region)) == 2
    assert ampliar_con_pie(tabla, pagina, None, extraer) is nueva
    assert cajas[0][3] >= 1130                      # la caja nueva cubre las dos filas del pie


def test_sin_pie_la_tabla_no_cambia_ni_se_inventa_uno():
    parrafo = [_ln("Observaciones: entrega en la sede principal y garantía de doce meses", 100, 1030, 1500, 1070),
               _ln("Esta factura es un documento de ejemplo", 100, 1080, 900, 1120)]
    pagina = _pagina(_cuerpo() + parrafo)
    tabla = _tabla_n3(4)
    assert filas_de_pie(pagina.lineas, tabla.region) == []
    assert ampliar_con_pie(tabla, pagina, None, lambda caja: pytest.fail("no debe re-extraer")) is tabla


def test_monto_suelto_fuera_de_la_columna_no_es_pie():
    pagina = _pagina(_cuerpo() + [_ln("Pagado", 200, 1020, 400, 1060), _ln("$ 5.000", 700, 1020, 900, 1060)])
    assert filas_de_pie(pagina.lineas, (90, 640, 1620, 1000)) == []


# ---- defecto 2: cifras a la derecha ----

def _col_cifras(textos, derechos, anchos_px=11):
    celdas = []
    for i, (t, d) in enumerate(zip(textos, derechos)):
        w = anchos_px * len(t)
        ln = _ln(t, d - w, 100 + 60 * i, d, 140 + 60 * i)
        celdas.append(CeldaDoc(fila=i + 1, columna=2, caja=(850, 90 + 60 * i, 1105, 150 + 60 * i), texto=t,
                               lineas=[ln]))
    return TablaDoc(caja=(0, 0, 1200, 600), n_filas=len(celdas) + 1, n_columnas=3, celdas=celdas, origen="nivel3")


def test_columna_de_cifras_con_borde_derecho_comun_va_a_la_derecha():
    # la caja de celda sobra a la derecha (1105) pero las cifras comparten su borde derecho (~1030)
    t = _col_cifras(["40", "6", "120", "4", "10", "30"], [1023, 1033, 1024, 1034, 1022, 1031])
    assert word_tablas._columna_numerica_a_la_derecha(t, 2) is True
    assert {a[0] for a in word_tablas._alineaciones(t).values()} == {"right"}


def test_columna_de_cifras_con_borde_izquierdo_comun_sigue_a_la_izquierda():
    t = _col_cifras(["40", "6", "120", "4", "10", "30"], [1023, 1033, 1024, 1034, 1022, 1031])
    for c in t.celdas:                                # mismos textos, ahora pegados a la izquierda en x = 900
        ln = c.lineas[0]
        w = ln.caja[2] - ln.caja[0]
        c.lineas[0] = _ln(ln.texto, 900, ln.caja[1], 900 + w, ln.caja[3])
    assert word_tablas._columna_numerica_a_la_derecha(t, 2) is False


def test_columna_de_indices_de_igual_ancho_no_es_concluyente():
    t = _col_cifras(["1", "2", "3", "4"], [1000, 1000, 1001, 1000])
    assert word_tablas._columna_numerica_a_la_derecha(t, 2) is None


# ---- defecto 3: bloques que no son tabla ----

def _celda(fila, col, texto, colspan=1):
    return SimpleNamespace(fila=fila, columna=col, colspan=colspan, texto=texto)


def test_membrete_y_etiquetas_partidos_en_tres_columnas_son_texto_suelto():
    celdas = [_celda(0, 0, "Distribuidora Ejemplo S.A.S."), _celda(0, 1, "FACTURA DE VENTA"),
              _celda(1, 0, "NIT 900.123.456-7"), _celda(1, 2, "N.º FE-0926"),
              _celda(2, 0, "Fecha de emisión: 15/03/2026 Cliente: Comercializadora Muestra Ltda."),
              _celda(3, 0, "NIT del cliente: 800.765.432-1"), _celda(4, 0, "Contrato: 202600000926"),
              _celda(5, 0, "Forma de pago: Crédito a 60 días"), _celda(6, 0, "Ítem Descripción Cant."),
              _celda(6, 1, "V. unitario"), _celda(6, 2, "Total")]
    t = SimpleNamespace(n_filas=7, n_columnas=3, celdas=celdas)
    assert tablas_doc._es_texto_suelto(t)


def test_tabla_real_de_tres_columnas_no_es_texto_suelto():
    celdas = [_celda(f, c, f"v{f}{c}") for f in range(5) for c in range(3)]
    assert not tablas_doc._es_texto_suelto(SimpleNamespace(n_filas=5, n_columnas=3, celdas=celdas))


def _acta(consenso=None):
    campos = [Campo(etiqueta=f"E{i}", valor=f"v{i}", caja_etiqueta=(100, 200 + 60 * i, 400, 240 + 60 * i),
                    caja_valor=(500, 200 + 60 * i, 900, 240 + 60 * i), confianza=0.99) for i in range(8)]
    pagina = Pagina(indice=0, ancho=1000, alto=3000, lineas=[], transformacion=Transformacion())
    pagina.campos = campos
    celdas = [_celda(0, 0, "ACTA DE INICIO", 2)]
    celdas += [_celda(1 + i, c, f"t{i}{c}") for i in range(8) for c in (0, 1)]
    celdas += [_celda(9 + i, 0, f"renglon del párrafo {i}", 2) for i in range(5)]
    t = SimpleNamespace(region=(60, 53, 2371, 3317), n_filas=14, n_columnas=2, celdas=celdas,
                        verificacion={"consenso": consenso} if consenso else {})
    return t, pagina


def test_campos_estirados_sobre_el_parrafo_no_son_tabla():
    t, pagina = _acta()
    assert tablas_doc._es_campos_con_parrafo(t, pagina)


def test_campos_con_parrafo_con_consenso_de_ambos_motores_si_es_tabla():
    t, pagina = _acta("ambos")
    assert not tablas_doc._es_campos_con_parrafo(t, pagina)


# ---- extremo a extremo (con modelos) ----

def _hay_modelos():
    from tests._modelos import dir_modelos
    return bool(list(dir_modelos().glob("*DocLayout*.onnx")))


@pytest.mark.slow
@pytest.mark.parametrize("nombre", ["acta_inicio_escaneada_degradada.pdf", "acta_inicio_escaneada.pdf"])
def test_acta_sin_tabla_en_excel(tmp_path, nombre):
    openpyxl = pytest.importorskip("openpyxl")
    from legereocr import Legere
    if not _hay_modelos():
        pytest.skip("modelos de layout no descargados")
    salida = tmp_path / "a.xlsx"
    with Legere() as lg:
        lg.xlsx(RAIZ / "ejemplos" / nombre, salida)
    assert not [h for h in openpyxl.load_workbook(salida).sheetnames if h.startswith("P")]


@pytest.mark.slow
def test_factura_foto_excel_lleva_el_pie_como_numeros(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from legereocr import Legere
    if not _hay_modelos():
        pytest.skip("modelos de layout no descargados")
    salida = tmp_path / "f.xlsx"
    with Legere() as lg:
        lg.xlsx(RAIZ / "ejemplos" / "factura_foto.jpg", salida)
    hoja = openpyxl.load_workbook(salida)["P1-T1"]
    assert hoja.max_row == 10
    valores = {c.value for fila in hoja.iter_rows(min_row=8) for c in fila}
    assert {5087000, 966530, 6053530} <= valores
    assert all(not str(c.value).startswith("=") for fila in hoja.iter_rows() for c in fila if c.value is not None)

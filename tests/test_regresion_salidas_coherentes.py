"""Todas las salidas deben decir lo mismo que ``Pagina.lineas``."""

from legereocr.post.orden_red import Region
from legereocr.salidas.excel import tipar_valor
from legereocr.salidas.markdown import markdown
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

_LINEAS = [
    ("Informe de Gestion", (175, 184, 980, 277)),
    ("El derecho de peticion es un", (141, 456, 894, 520)),
    ("La administracion debe respon-", (1236, 456, 2069, 520)),
    ("mecanismo fundamental para la", (141, 555, 991, 623)),
    ("der dentro de los quince dias", (1238, 556, 2000, 620)),
    ("protec-", (141, 656, 336, 726)),
    ("habiles siguientes. Si el plazo", (1236, 656, 2011, 720)),
    ("cion de los ciudadanos ante", (142, 755, 879, 823)),
    ("vence sin respuesta, opera el", (1236, 758, 2015, 822)),
    ("las autoridades publicas del", (143, 858, 874, 922)),
    ("silencio administrativo con 30", (1238, 856, 2011, 920)),
    ("pais durante 2026.", (143, 955, 637, 1025)),
    ("dias y $5.000 de costas.", (1235, 955, 1878, 1023)),
]
_REGIONES = [
    ("paragraph_title", 0.84, (171.3, 186.9, 983.7, 280.4), 16.0),
    ("text", 0.46, (135.1, 456.9, 994.9, 726.3), 57.0),
    ("text", 0.53, (132.2, 457.8, 992.0, 1034.1), 63.0),
    ("text", 0.44, (136.2, 756.4, 890.5, 1032.5), 113.0),
    ("text", 0.86, (1227.3, 457.0, 2071.1, 1035.0), 125.0),
]


def _doc_dos_columnas() -> Documento:
    lineas = []
    for orden, (texto, caja) in enumerate(_LINEAS):
        x0, y0, x1, y1 = (float(v) for v in caja)
        lineas.append(Linea(texto, (x0, y0, x1, y1), 0.99, [Palabra(texto, (x0, y0, x1, y1), 0.99)], orden))
    pagina = Pagina(0, 2263, 3200, lineas, Transformacion())
    pagina.regiones = [Region(c, f, b, o) for c, f, b, o in _REGIONES]
    pagina.tablas = []
    pagina.graficos = []
    return Documento([pagina], "x.pdf", "t")


def test_markdown_dos_columnas_con_regiones_no_duplica_texto():
    """Un par etiqueta/valor emparejado fila a fila entre dos columnas de regiones distintas salía dos veces."""
    md = markdown(_doc_dos_columnas())
    for texto, _ in _LINEAS:
        assert md.count(texto) == 1, texto


def test_excel_no_convierte_digitos_de_otras_escrituras():
    """La clase de digitos aceptaba dígitos árabes/de ancho completo y los reescribía como ASCII (otro texto en la celda)."""
    for texto in ("\u0661\u0662\u0663", "\uff11\uff12\uff13", "\u0661\u066c\u0662\u0663\u0664", "\u0661\u0662/\u0660\u0663/\u0662\u0660\u0662\u0666"):
        assert tipar_valor(texto) == (texto, None), texto
    assert tipar_valor("1.234,50")[0] == 1234.5

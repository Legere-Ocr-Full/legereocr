"""Regularidad tipográfica del PDF transcrito y del traducido: anclas, negrita por grupo, Tz acotado, espacios parejos."""
from __future__ import annotations

import copy

import pikepdf

from legereocr.salidas import pdf_transcrito
from legereocr.salidas._comun import ATRIBUTO_ORIGINAL
from legereocr.salidas.tipografia import Estilos, clave_caja
from legereocr.salidas.uniformidad import anclas, holguras, negritas_de_grupo
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion


def _linea(texto: str, x0: float, y0: float, ancho: float, alto: float = 40.0) -> Linea:
    """Línea con una palabra por token, cajas contiguas de ancho parejo."""
    toks = texto.split()
    paso = ancho / len(toks)
    pals = [Palabra(texto=t, caja=(x0 + i * paso, y0, x0 + (i + 1) * paso - 8, y0 + alto), confianza=0.95)
            for i, t in enumerate(toks)]
    return Linea(texto=texto, caja=(x0, y0, x0 + ancho, y0 + alto), confianza=0.95, palabras=pals)


def _doc(lineas, ancho=1700, alto=2200) -> Documento:
    pag = Pagina(indice=0, ancho=ancho, alto=alto, lineas=lineas, transformacion=Transformacion(),
                 diagnostico={"dpi_efectivo": 200.0}, bloques=[])
    return Documento(paginas=[pag], ruta="sintetico", version_pipeline="test")


def _operadores(ruta):
    """(Tz, Td, Tf-tamaño, texto) de cada BT de la página 0."""
    bloques, actual = [], None
    with pikepdf.open(str(ruta)) as pk:
        for ops, op in pikepdf.parse_content_stream(pk.pages[0]):
            o = str(op)
            if o == "BT":
                actual = {"tz": None, "td": None, "tam": None, "txt": b""}
            elif o == "ET" and actual is not None:
                bloques.append(actual)
                actual = None
            elif actual is not None:
                if o == "Tz":
                    actual["tz"] = float(ops[0])
                elif o == "Td":
                    actual["td"] = (float(ops[0]), float(ops[1]))
                elif o == "Tf":
                    actual["tam"] = float(ops[1])
                elif o == "Tj":
                    actual["txt"] += bytes(ops[0])
    return bloques


def test_anclas_lleva_los_bordes_izquierdos_vecinos_a_la_recta_del_grupo():
    lineas = [_linea("Contrato No.:", x, 100 + 80 * i, 300) for i, x in enumerate([100, 106, 97, 103, 100])]
    a = anclas(lineas, em_px=30.0, ancho_px=1700)
    destinos = [a[id(ln)][2] for ln in lineas]
    assert max(destinos) - min(destinos) <= 2.5    # de 9 px de temblor a lo que deja la inclinación residual
    assert all(m == "izq" for m, _, _ in a.values())


def test_anclas_alinea_a_la_derecha_una_columna_de_numeros():
    xs = [1000, 1007, 996, 1004]
    lineas = [_linea("$ %d.000" % (100 + i), 1500 - x, 100 + 80 * i, x) for i, x in enumerate([200, 190, 205, 195])]
    a = anclas(lineas, em_px=30.0, ancho_px=1700)
    assert all(a[id(ln)][0] == "der" for ln in lineas)
    destinos = [a[id(ln)][2] for ln in lineas]
    assert max(destinos) - min(destinos) <= 2.5


def test_negrita_de_grupo_completa_la_columna_de_rotulos():
    rotulos = ["Fecha de emision:", "Cliente:", "NIT del cliente:", "Contrato:", "Forma de pago:"]
    lineas, estilos = [], Estilos()
    for i, t in enumerate(rotulos):
        ln = _linea(t, 100 + (i % 3) * 3, 100 + 80 * i, 300)
        lineas.append(ln)
        lineas.append(_linea("valor %d" % i, 500, 100 + 80 * i, 200))
        for k, p in enumerate(ln.palabras):
            if i != 2 and i != 3:                      # «NIT del cliente:» solo con «NIT» y «Contrato:» sin negrita dura
                estilos[clave_caja(p.caja)] = (True, False)
            estilos.puntajes[clave_caja(p.caja)] = 1.3 if (i != 2 or k == 0) else 1.05
    estilos[clave_caja(lineas[4].palabras[0].caja)] = (True, False)
    estilos.puntajes[clave_caja(lineas[6].palabras[0].caja)] = 1.24
    ids = negritas_de_grupo(lineas, estilos, clave_caja, em_px=30.0)
    for ln in lineas[::2]:
        assert id(ln) in ids, ln.texto               # la línea a medias y la de trazo grueso suben con su grupo
    assert not any(id(ln) in ids for ln in lineas[1::2])   # los valores no


def test_holguras_respetan_margenes_y_vecinas_de_la_misma_fila():
    titulo = _linea("TITULO", 600, 100, 500)
    cuerpo = [_linea("cuerpo de la pagina", 100, 300 + 80 * i, 1500) for i in range(3)]
    vecina = _linea("pegada", 1150, 100, 100)
    h = holguras([titulo, vecina] + cuerpo, ancho_px=1700, em_px=30.0)
    izq, der = h[id(titulo)]
    assert izq >= 450                                # el margen izquierdo de la página es 100
    assert der <= 1150 - 1100                        # la vecina de su fila le cierra el lado derecho


def test_un_solo_tz_por_renglon_pese_a_cajas_desiguales(tmp_path):
    ln = _linea("En la ciudad de Villa Ejemplo", 100, 300, 700)
    cajas = [(100, 140), (180, 215), (225, 400), (430, 470), (480, 600), (610, 800)]
    for p, (a, b) in zip(ln.palabras, cajas):        # cajas CTC con huecos muy desiguales
        p.caja = (a, 300, b, 340)
    resto = [_linea("texto de relleno de la pagina %d" % i, 100, 400 + 80 * i, 700) for i in range(4)]
    salida = tmp_path / "t.pdf"
    pdf_transcrito(_doc([ln] + resto), salida)
    ops = _operadores(salida)
    fila = [b for b in ops if b["td"] and abs(b["td"][1] - ops[0]["td"][1]) < 1e-6]
    assert b"En" in fila[0]["txt"]
    assert len(fila) >= 1
    assert len({b["tz"] for b in fila}) == 1         # todas las palabras del renglón con la MISMA escala horizontal
    assert len({b["tam"] for b in fila}) == 1


def test_texto_corto_no_se_estira_frente_a_su_pagina(tmp_path):
    largas = [_linea("documento de ejemplo con texto largo %d" % i, 100, 300 + 80 * i, 900) for i in range(5)]
    corto = _linea("1", 100, 900, 120)               # caja muy ancha para un solo dígito
    salida = tmp_path / "t.pdf"
    pdf_transcrito(_doc(largas + [corto]), salida)
    ops = _operadores(salida)
    tz_largas = sorted(b["tz"] for b in ops[:-1])
    tz_corto = [b["tz"] for b in ops if b["txt"].strip() == b"1"][0]
    assert tz_corto <= 1.09 * tz_largas[len(tz_largas) // 2]


def test_titulo_traducido_centrado_se_amplia_antes_de_encogerse(tmp_path):
    def pagina(traducir: bool):
        titulo = _linea("ACTA DE INICIO DEL CONTRATO", 600, 100, 500)
        cuerpo = [_linea("cuerpo de la pagina de ejemplo %d" % i, 100, 400 + 80 * i, 1400) for i in range(4)]
        if traducir:
            nuevo = copy.copy(titulo)
            nuevo.texto = "MINUTES OF COMMENCEMENT OF THE CONTRACT"
            nuevo.palabras = [Palabra(texto=t, caja=titulo.caja, confianza=0.95) for t in nuevo.texto.split()]
            setattr(nuevo, ATRIBUTO_ORIGINAL, (titulo.texto, list(titulo.palabras)))
            nuevo.traducida = True
            titulo = nuevo
        return _doc([titulo] + cuerpo)

    a, b = tmp_path / "es.pdf", tmp_path / "en.pdf"
    pdf_transcrito(pagina(False), a)
    pdf_transcrito(pagina(True), b)
    tam_es = _operadores(a)[0]["tam"]
    tam_en = _operadores(b)[0]["tam"]
    assert tam_en >= 0.95 * tam_es
    x_en = _operadores(b)[0]["td"][0]
    assert x_en < 600 * 0.36 * 0.99                  # creció hacia los dos lados (centrado), no solo a la derecha


def _huecos_pt(bloques):
    """Huecos (pt) entre palabras consecutivas de una fila de BT: x siguiente menos fin de la anterior."""
    from legereocr.salidas.pdf_transcrito import _ancho_milesimas
    salida = []
    for a, b in zip(bloques, bloques[1:]):
        txt = a["txt"].decode("cp1252", "replace")
        fin = a["td"][0] + _ancho_milesimas(txt.rstrip(), False) / 1000.0 * a["tam"] * a["tz"] / 100.0
        salida.append(b["td"][0] - fin)
    return salida


def test_titulo_con_cajas_desiguales_queda_con_huecos_parejos(tmp_path):
    titulo = _linea("FACTURA DE VENTA", 1100, 100, 300, alto=40)
    for p, (a, b) in zip(titulo.palabras, [(1100, 1236), (1251, 1290), (1300, 1400)]):   # huecos de caja 15 y 10 px
        p.caja = (a, 100, b, 140)
    cuerpo = [_linea("cuerpo de la pagina de ejemplo %d" % i, 100, 400 + 80 * i, 900) for i in range(5)]
    salida = tmp_path / "t.pdf"
    pdf_transcrito(_doc([titulo] + cuerpo), salida)
    ops = _operadores(salida)
    y0 = max(b["td"][1] for b in ops)                                    # el título es el renglón más alto de la página
    fila = sorted((b for b in ops if abs(b["td"][1] - y0) < 1e-6), key=lambda b: b["td"][0])
    assert len(fila) == 3
    h = _huecos_pt(fila)
    assert max(h) - min(h) <= 0.6, h


def test_valor_tras_rotulo_en_negrita_queda_en_la_columna_de_valores(tmp_path):
    """Un renglón «rótulo: valor» no desplaza el valor: cada tramo se ancla a su caja."""
    lineas, estilos = [], Estilos()
    for i, rot in enumerate(["Fecha de emision:", "Cliente:", "Contrato:", "Forma de pago:"]):
        y = 100 + 80 * i
        ln = _linea(rot + " valor%d" % i, 100, y, 700)
        n = len(rot.split())
        for k, p in enumerate(ln.palabras):
            if k < n:
                p.caja = (100 + k * 140, y, 100 + k * 140 + 130, y + 40)     # rótulo
                estilos[clave_caja(p.caja)] = (True, False)
                estilos.puntajes[clave_caja(p.caja)] = 1.4
            else:
                p.caja = (800, y, 1000, y + 40)                              # valor en la columna de x = 800
        ln.caja = (100, y, 1000, y + 40)
        lineas.append(ln)
    lineas += [_linea("texto de relleno de la pagina %d" % i, 100, 600 + 80 * i, 900) for i in range(4)]
    salida = tmp_path / "t.pdf"
    pdf_transcrito(_doc(lineas), salida)
    xs = [b["td"][0] for b in _operadores(salida) if b"valor" in b["txt"]]
    assert len(xs) == 4
    assert max(abs(x - 800 * 72.0 / 200.0) for x in xs) <= 1.0

"""Negrita de celda por grosor de trazo frente a la página, y subíndices/superíndices medidos de la tinta."""
from __future__ import annotations

import io
import os

import numpy as np
import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from legereocr.salidas import tablas_doc as td  # noqa: E402
from legereocr.salidas.tablas_doc import CeldaDoc, indices_de_linea  # noqa: E402
from legereocr.tipos import Linea  # noqa: E402


def _fuente(nombre: str, px: int):
    carpetas = [os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts"), "/usr/share/fonts/truetype/dejavu"]
    for c in carpetas:
        for n in (nombre, "DejaVuSans-Bold.ttf" if "bd" in nombre else "DejaVuSans.ttf"):
            ruta = os.path.join(c, n)
            if not os.path.isfile(ruta):    # sin el sustituto de conftest: estos cortes están medidos sobre estos glifos
                continue
            try:
                return ImageFont.truetype(ruta, px)
            except OSError:
                continue
    pytest.skip("sin fuente TrueType")


def _pagina_con_texto(trozos, px=34, ancho=420, alto=90):
    """Imagen gris con UN renglón: ``trozos`` = [(texto, 'n'|'sub'|'sup', negrita)]. Devuelve (gris, caja)."""
    im = Image.new("L", (ancho, alto), 255)
    d = ImageDraw.Draw(im)
    x, base = 20.0, 58
    for texto, tipo, neg in trozos:
        tam = px if tipo == "n" else int(px * 0.66)
        f = _fuente("arialbd.ttf" if neg else "arial.ttf", tam)
        dy = {"n": 0, "sub": int(px * 0.22), "sup": -int(px * 0.38)}[tipo]
        d.text((x, base + dy), texto, font=f, fill=0, anchor="ls")
        x += d.textlength(texto, font=f)
    b = io.BytesIO()
    im.filter(__import__("PIL.ImageFilter", fromlist=["x"]).GaussianBlur(0.6)).save(b, "JPEG", quality=70)
    gris = np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("L"))
    return gris, (10.0, 10.0, x + 10, float(alto - 10))


def _linea(texto, caja):
    return Linea(texto, caja, 0.95, [])


@pytest.mark.parametrize("texto,trozos,esperado", [
    ("H2O", [("H", "n", 0), ("2", "sub", 0), ("O", "n", 0)], [(1, 2, "sub")]),
    ("Na2SO4", [("Na", "n", 0), ("2", "sub", 0), ("SO", "n", 0), ("4", "sub", 0)], [(2, 3, "sub"), (5, 6, "sub")]),
    ("kg/m3", [("kg/m", "n", 0), ("3", "sup", 0)], [(4, 5, "sup")]),
    ("Y2 + Z2", [("Y", "n", 0), ("2", "sup", 0), (" + Z", "n", 0), ("2", "sup", 0)], [(1, 2, "sup"), (6, 7, "sup")]),
])
def test_indices_de_linea_encuentra_subindices_y_superindices(texto, trozos, esperado):
    gris, caja = _pagina_con_texto([(t, k, n) for t, k, n in trozos])
    assert indices_de_linea(gris, _linea(texto, caja)) == esperado


def test_renglon_sin_letra_alta_no_se_arriesga():
    """«x2 + y2»: solo minúsculas bajas, sin alto de mayúscula ni línea base de fiar -> sin índices (nunca falsos)."""
    gris, caja = _pagina_con_texto([("x", "n", 0), ("2", "sup", 0), (" + y", "n", 0), ("2", "sup", 0)])
    assert indices_de_linea(gris, _linea("x2 + y2", caja)) == []


@pytest.mark.parametrize("texto", ["Total 2019", "Cuadro 4", "H2O", "142.04 g/mol", "A1B2", "Hochschuljahr: 2018", "12/A", "4C", "10,b"])
def test_texto_plano_no_recibe_indices(texto):
    gris, caja = _pagina_con_texto([(texto, "n", 0)])
    assert indices_de_linea(gris, _linea(texto, caja)) == []


def test_glifo_partido_por_el_umbral_no_es_un_indice():
    """«A-03» con la cintura del 3 rota (un blur + Otsu lo hace): la mitad de arriba del 3 no es un superíndice."""
    gris, caja = _pagina_con_texto([("A-03", "n", 0)])
    gris = gris.copy()
    cols = np.flatnonzero((gris < 128).any(axis=0))
    x3 = int(cols[-1]) - 8
    filas = np.flatnonzero((gris[:, x3 - 8:x3 + 8] < 128).any(axis=1))
    medio = int((filas[0] + filas[-1]) / 2)
    gris[medio - 1:medio + 2, x3 - 12:x3 + 12] = 255
    assert indices_de_linea(gris, _linea("A-03", caja)) == []


def test_sin_resolucion_no_hay_indices():
    gris, caja = _pagina_con_texto([("H", "n", 0), ("2", "sub", 0), ("O", "n", 0)], px=9, ancho=120, alto=30)
    assert indices_de_linea(gris, _linea("H2O", caja)) == []


def _celdas_de_renglones(renglones, px=30):
    """Una celda por renglón apilado en una imagen; devuelve (tablas-falsas, gris) para ``_medir_tinta``."""
    alto = 70 * len(renglones) + 20
    im = Image.new("L", (520, alto), 255)
    d = ImageDraw.Draw(im)
    celdas = []
    for i, (texto, neg) in enumerate(renglones):
        f = _fuente("arialbd.ttf" if neg else "arial.ttf", px)
        y = 20 + 70 * i
        d.text((20, y + 40), texto, font=f, fill=0, anchor="ls")
        ancho = d.textlength(texto, font=f)
        caja = (15.0, float(y + 4), 20 + ancho + 5, float(y + 50))
        ln = Linea(texto, caja, 0.95, [])
        celdas.append(CeldaDoc(fila=i, columna=0, caja=(0.0, float(y), 520.0, float(y + 60)), texto=texto, lineas=[ln]))
    gris = np.asarray(im.filter(__import__("PIL.ImageFilter", fromlist=["x"]).GaussianBlur(0.5)))
    bgr = np.stack([gris] * 3, axis=-1)
    tabla = td.TablaDoc(caja=(0.0, 0.0, 520.0, float(alto)), n_filas=len(renglones), n_columnas=1, celdas=celdas)
    return [tabla], bgr


def test_negrita_por_grosor_frente_a_la_pagina_y_no_por_cifras():
    renglones = [("Tabla de resultados", True), ("Producto uno", False), ("Cantidad dos", False),
                 ("Region norte", False), ("98", False), ("1234", False), ("Serie tres", True), ("Valor medio", False)]
    tablas, bgr = _celdas_de_renglones(renglones)
    td._medir_tinta(tablas, bgr)
    obtenido = [c.negrita for c in tablas[0].celdas]
    assert obtenido == [neg for _, neg in renglones]      # las cifras sueltas ("98", "1234") NO salen en negrita


def test_negrita_por_trazo_antiguo_sigue_disponible(monkeypatch):
    monkeypatch.setenv("LEGERE_NEGRITA_CELDAS", "trazo")
    tablas, bgr = _celdas_de_renglones([("Uno dos", False), ("Tres cuatro", False), ("Cinco seis", False),
                                        ("Siete ocho", False), ("Nueve", False)])
    td._medir_tinta(tablas, bgr)
    assert all(isinstance(c.negrita, bool) for c in tablas[0].celdas)


def _celda_h2o():
    gris, caja = _pagina_con_texto([("H", "n", 0), ("2", "sub", 0), ("O", "n", 0)])
    ln = _linea("H2O", caja)
    c = CeldaDoc(fila=0, columna=0, caja=(0.0, 0.0, 400.0, 80.0), texto="H2O", lineas=[ln])
    t = td.TablaDoc(caja=c.caja, n_filas=1, n_columnas=1, celdas=[c])
    return c, t, np.stack([gris] * 3, axis=-1)


def test_indices_de_celda_apagados_por_omision(monkeypatch):
    """Los índices son opt-in (el candidato se acepta sobre OCR dudoso y da falsos): sin variable, ninguno."""
    monkeypatch.delenv("LEGERE_INDICES_CELDAS", raising=False)
    c, t, bgr = _celda_h2o()
    td._medir_tinta([t], bgr)
    assert c.indices == {}


def test_indices_de_celda_se_encienden_con_la_variable(monkeypatch):
    monkeypatch.setenv("LEGERE_INDICES_CELDAS", "1")
    c, t, bgr = _celda_h2o()
    td._medir_tinta([t], bgr)
    assert list(c.indices.values()) == [[(1, 2, "sub")]]


def test_word_escribe_subindice_como_vertalign_sin_cambiar_el_tamano():
    docx = pytest.importorskip("docx")
    from docx.oxml.ns import qn

    from legereocr.salidas.word_tablas import agregar_tabla

    ln = _linea("H2O", (10.0, 10.0, 120.0, 50.0))
    c = CeldaDoc(fila=0, columna=0, caja=(0.0, 0.0, 200.0, 60.0), texto="H2O", lineas=[ln],
                 bordes={"arriba": False, "abajo": False, "izq": False, "der": False})
    c.indices[id(ln)] = [(1, 2, "sub")]
    tabla = td.TablaDoc(caja=c.caja, n_filas=1, n_columnas=1, celdas=[c], fronteras_x=[0.0, 200.0], fronteras_y=[0.0, 60.0])
    doc = docx.Document()
    agregar_tabla(doc, tabla, esc=0.36, ancho_max_pt=400.0, sangria_pt=0.0) if "sangria_pt" in agregar_tabla.__code__.co_varnames \
        else agregar_tabla(doc, tabla, esc=0.36, ancho_max_pt=400.0)
    runs = list(doc.tables[0].rows[0].cells[0].paragraphs[0].runs)
    assert [r.text for r in runs] == ["H", "2", "O"]
    verticales = [r._r.rPr.find(qn("w:vertAlign")) for r in runs]
    assert verticales[0] is None and verticales[2] is None
    assert verticales[1].get(qn("w:val")) == "subscript"
    assert len({r.font.size for r in runs}) == 1


def test_referencia_no_baja_del_cuerpo_impreso_de_la_pagina():
    """Valores manuscritos finos bajan la mediana de las celdas: las etiquetas impresas NO pasan a negrita si el cuerpo
    impreso de la página pesa lo mismo que ellas."""
    def celda(i, razon):
        c = CeldaDoc(fila=i, columna=0, texto="x", lineas=[object()])
        c.tam_px = 30.0
        return c, (id(c), ([30.0], [1.0], [razon * 30.0]))

    pares = [celda(i, 0.10) for i in range(6)] + [celda(10 + i, 0.18) for i in range(6)]   # 6 finas y 6 «etiquetas»
    celdas = [c for c, _ in pares]
    por_celda = {k: v for _, (k, v) in pares}
    td._negrita_por_tallo(celdas, por_celda)
    assert [c.negrita for c in celdas] == [False] * 6 + [True] * 6                       # sin cuerpo: las etiquetas salen
    td._negrita_por_tallo(celdas, por_celda, [0.18] * 12)
    assert not any(c.negrita for c in celdas)                                           # con cuerpo del mismo peso: ninguna


def _celdas_con_razones(razones, fila=lambda i: i):
    pares = []
    for i, r in enumerate(razones):
        c = CeldaDoc(fila=fila(i), columna=0, texto="x", lineas=[object()])
        c.tam_px = 30.0
        pares.append((c, (id(c), ([30.0], [1.0], [r * 30.0]))))
    return [c for c, _ in pares], {k: v for _, (k, v) in pares}


def test_cabecera_de_relleno_toda_en_negrita_no_se_pierde():
    """Una fila de cabecera sombreada, TODA en negrita, es una clase propia: su mediana ya es negrita. Se compara con el resto."""
    celdas, por_celda = _celdas_con_razones([0.16] * 5 + [0.10] * 12)
    for c in celdas[:5]:
        c.fondo = "DDEBF7"
    td._negrita_por_tallo(celdas, por_celda)
    assert [c.negrita for c in celdas] == [True] * 5 + [False] * 12


def test_tabla_entera_en_trazo_grueso_se_mide_contra_el_cuerpo_impreso():
    """Si toda la tabla va en trazo grueso la mediana de las celdas no sirve de vara: manda el cuerpo impreso de la página."""
    celdas, por_celda = _celdas_con_razones([0.16] * 10)
    td._negrita_por_tallo(celdas, por_celda)
    assert not any(c.negrita for c in celdas)                      # sin cuerpo: nada destaca
    td._negrita_por_tallo(celdas, por_celda, [0.10] * 12)
    assert all(c.negrita for c in celdas)                          # con cuerpo fino: toda la tabla va en negrita


def test_cabecera_de_relleno_a_medias_se_completa_y_la_blanca_no():
    for fondo, esperado in (("DDEBF7", [True] * 4), ("", [True, True, False, False])):
        celdas, por_celda = _celdas_con_razones([0.16, 0.16, 0.10, 0.10] + [0.10] * 12, fila=lambda i: 0 if i < 4 else 1)
        for c in celdas[:4]:
            c.fondo = fondo
        td._negrita_por_tallo(celdas, por_celda)
        td._cabecera_de_relleno_entera(td.TablaDoc(caja=(0.0, 0.0, 1.0, 1.0), n_filas=2, n_columnas=4, celdas=celdas))
        assert [c.negrita for c in celdas[:4]] == esperado
        assert not any(c.negrita for c in celdas[4:])


def _tabla_de(razones, filas, columnas=2):
    celdas = []
    for i, r in enumerate(razones):
        c = CeldaDoc(fila=filas[i], columna=i % columnas, texto="x", lineas=[object()])
        c.tam_px = 30.0
        celdas.append(c)
    por_celda = {id(c): ([30.0], [1.0], [r * 30.0]) for c, r in zip(celdas, razones)}
    t = td.TablaDoc(caja=(0.0, 0.0, 1.0, 1.0), n_filas=max(filas) + 1, n_columnas=columnas, celdas=celdas)
    return t, celdas, por_celda


def _correr(razones, filas, cuerpo=(), columnas=2):
    t, celdas, por_celda = _tabla_de(razones, filas, columnas)
    td._negrita_por_tallo(celdas, por_celda, cuerpo)
    r = td._razones_tallo(celdas, por_celda)
    td._guarda_cuerpo_entero(t, r, cuerpo)
    td._cabecera_con_contraste(t, r)
    return celdas


def test_cuerpo_entero_en_negrita_sin_pesar_mas_que_la_prosa_se_rehace_contra_su_propio_cuerpo():
    """Tabla en letra más gruesa que la prosa (cabecera realmente en negrita): solo la cabecera queda en negrita."""
    razones = [0.20, 0.20] + [0.126, 0.126, 0.126, 0.126, 0.126, 0.126, 0.126, 0.126]
    filas = [0, 0] + [1, 1, 2, 2, 3, 3, 4, 4]
    celdas = _correr(razones, filas, [0.10] * 12)                # el cuerpo pesa 1.26x la prosa: pasaba la vara y es falso
    assert [c.negrita for c in celdas] == [True, True] + [False] * 8
    celdas = _correr(razones, filas)                             # sin prosa: la cabecera contrasta con el cuerpo, se rehace
    assert [c.negrita for c in celdas] == [True, True] + [False] * 8


def test_tabla_realmente_en_negrita_pesa_mas_que_la_prosa_y_se_conserva():
    razones = [0.16] * 10                                       # 1.6x el cuerpo impreso
    celdas = _correr(razones, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4], [0.10] * 12)
    assert all(c.negrita for c in celdas)


def test_cabecera_blanca_a_medias_se_completa_solo_con_contraste_contra_su_cuerpo():
    cuerpo = [0.10] * 8
    filas = [0, 0, 0, 0] + [1, 1, 2, 2, 3, 3, 4, 4]
    # dos de cuatro en negrita y las otras dos sin medida suficiente: la cabecera se completa
    celdas = _correr([0.16, 0.16, 0.115, 0.108] + cuerpo, filas, [0.10] * 12, columnas=4)
    assert [c.negrita for c in celdas[:4]] == [True, True, True, False]       # la que no pesa 1.1x su cuerpo queda como está
    assert not any(c.negrita for c in celdas[4:])
    # sin cuerpo medido en la tabla (etiqueta/valor): no se completa nada
    t, celdas, por_celda = _tabla_de([0.16, 0.16, 0.10, 0.10], [0, 0, 0, 0], columnas=4)
    td._negrita_por_tallo(celdas, por_celda, [0.10] * 12)
    td._cabecera_con_contraste(t, td._razones_tallo(celdas, por_celda))
    assert [c.negrita for c in celdas] == [True, True, False, False]


def test_columna_de_rotulos_pesada_frente_al_resto_va_en_negrita_aunque_la_prosa_sea_gruesa():
    """f0106: 16 rótulos que pesan 1.5x la columna de al lado, bajo una prosa de página gruesa (no pasan su vara)."""
    razones = [0.15, 0.10] * 8
    t, celdas, por_celda = _tabla_de(razones, [i // 2 for i in range(16)], columnas=2)
    td._negrita_por_tallo(celdas, por_celda, [0.137] * 12)
    assert not any(c.negrita for c in celdas)                          # la vara de la prosa no los alcanza
    td._columna_de_rotulos(t, td._razones_tallo(celdas, por_celda))
    assert [c.negrita for c in celdas] == [True, False] * 8


def test_columna_de_rotulos_no_actua_sin_contraste_ni_con_pocas_celdas():
    t, celdas, por_celda = _tabla_de([0.12, 0.10] * 8, [i // 2 for i in range(16)], columnas=2)      # 1.2x: sin contraste
    td._columna_de_rotulos(t, td._razones_tallo(celdas, por_celda))
    assert not any(c.negrita for c in celdas)
    t, celdas, por_celda = _tabla_de([0.15, 0.10] * 3, [0, 0, 1, 1, 2, 2], columnas=2)               # 3 rótulos: poco
    td._columna_de_rotulos(t, td._razones_tallo(celdas, por_celda))
    assert not any(c.negrita for c in celdas)
    razones = [0.15, 0.10, 0.10, 0.10] * 3 + [0.15, 0.10]            # solo 4 de 7 rótulos contrastan: no es una columna de rótulos
    razones[0::2] = [0.15, 0.15, 0.15, 0.15, 0.10, 0.10, 0.10]
    t, celdas, por_celda = _tabla_de(razones[:14], [i // 2 for i in range(14)], columnas=2)
    td._columna_de_rotulos(t, td._razones_tallo(celdas, por_celda))
    assert not any(c.negrita for c in celdas)


def _imagen_con_renglon(texto, negrita, girar):
    im = Image.new("L", (400, 120), 255)
    d = ImageDraw.Draw(im)
    f = _fuente("arialbd.ttf" if negrita else "arial.ttf", 30)
    d.text((20, 80), texto, font=f, fill=0, anchor="ls")
    ancho = d.textlength(texto, font=f)
    caja = (15.0, 40.0, 20 + ancho + 5, 90.0)
    if girar:
        im = im.transpose(Image.Transpose.ROTATE_90)
        caja = (40.0, 400.0 - (20 + ancho + 5), 90.0, 385.0)
    return np.asarray(im), Linea(texto, caja, 0.95, [])


def test_renglon_girado_mide_el_mismo_grosor_que_derecho():
    for negrita in (False, True):
        derecho = td._tinta_de_linea(*_imagen_con_renglon("Afectacion vias", negrita, False))
        girado = td._tinta_de_linea(*_imagen_con_renglon("Afectacion vias", negrita, True))
        assert derecho is not None and girado is not None
        assert girado[2] == pytest.approx(derecho[2], rel=0.25)         # tallo
        assert girado[0] == pytest.approx(derecho[0], rel=0.25)         # tamaño de letra (em)


def test_columna_de_rotulos_no_actua_en_un_formulario_de_valores_finos():
    """Etiquetas que pesan 0.6x la prosa y 1.6x unos valores finos no son negrita (XFUND it_val_0)."""
    t, celdas, por_celda = _tabla_de([0.096, 0.06] * 8, [i // 2 for i in range(16)], columnas=2)
    r = td._razones_tallo(celdas, por_celda)
    td._columna_de_rotulos(t, r, [0.16] * 12)
    assert not any(c.negrita for c in celdas)
    td._columna_de_rotulos(t, r, [0.09] * 12)                      # con prosa de su peso sí actúa
    assert [c.negrita for c in celdas] == [True, False] * 8

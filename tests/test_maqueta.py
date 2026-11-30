"""Maqueta de página (geometría pura) y su render a Word, con páginas sintéticas (PIL)."""
from __future__ import annotations

import numpy as np
import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from legereocr.salidas.figuras_doc import FiguraDoc  # noqa: E402
from legereocr.salidas.maqueta import Banda, FiguraM, Parrafo, maquetar  # noqa: E402
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion  # noqa: E402

DPI = 200
W, H = 1654, 2339
ESC = 72 / DPI


def _fuente(pt, bold=False):
    for ruta in (("arialbd.ttf" if bold else "arial.ttf"),
                 ("LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf"),
                 ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(ruta, int(round(pt * DPI / 72)))
        except OSError:
            continue
    pytest.skip("sin fuente TrueType")


class _Lienzo:
    def __init__(self):
        self.img = Image.new("L", (W, H), 255)
        self.d = ImageDraw.Draw(self.img)
        self.lineas = []

    def texto(self, x, base, palabras, pt, bold=False, hasta=None):
        f = _fuente(pt, bold)
        em = pt * DPI / 72
        esp = f.getlength(" ")
        if hasta and len(palabras) > 1:
            esp = (hasta - x - sum(f.getlength(p) for p in palabras)) / (len(palabras) - 1)
        cx, pals = x, []
        for p in palabras:
            w = f.getlength(p)
            self.d.text((cx, base), p, font=f, fill=0, anchor="ls")
            pals.append(Palabra(p, (cx - 2, base - 0.95 * em, cx + w + 2, base + 0.32 * em), 0.95))
            cx += w + esp
        return pals

    def linea(self, pals):
        caja = (min(p.caja[0] for p in pals), min(p.caja[1] for p in pals),
                max(p.caja[2] for p in pals), max(p.caja[3] for p in pals))
        self.lineas.append(Linea(" ".join(p.texto for p in pals), caja, 0.95, pals))

    def pagina(self):
        pag = Pagina(indice=0, ancho=W, alto=H, lineas=self.lineas,
                     transformacion=Transformacion(), diagnostico={"dpi_efectivo": DPI})
        gris = np.array(self.img)
        return pag, np.stack([gris] * 3, -1)[:, :, ::-1].copy()


def _logo(imagen, caja):
    import cv2

    ok, buf = cv2.imencode(".png", imagen[caja[1]:caja[3], caja[0]:caja[2]])
    return FiguraDoc(caja=tuple(float(v) for v in caja), png=buf.tobytes(), clase="logo")


CUERPO = ("El presente documento deja constancia de lo tratado en la sesion ordinaria del "
          "comite donde se aprobaron los puntos del orden del dia y se asignaron responsables "
          "para cada una de las tareas pendientes del proyecto en curso con plazo de "
          "ejecucion de treinta dias calendario contados desde hoy").split()


def _acta():
    c = _Lienzo()
    c.d.rectangle((150, 150, 330, 330), fill=0)
    c.d.rectangle((1324, 150, 1504, 330), fill=0)
    c.linea(c.texto(560, 230, "ACTA DE REUNION".split(), 18, True))
    c.linea(c.texto(640, 290, "Comite de obras".split(), 12))
    f = _fuente(10)
    lineas, actual = [], []
    for p in CUERPO:
        if f.getlength(" ".join(actual + [p])) > 1204 and actual:
            lineas.append(actual)
            actual = [p]
        else:
            actual.append(p)
    lineas.append(actual)
    for k, linea in enumerate(lineas):
        ult = k == len(lineas) - 1
        c.linea(c.texto(150, 480 + k * 40, linea, 10, hasta=None if ult else 1354))
    base = 480 + len(lineas) * 40 + 60
    c.linea(c.texto(150, base, ["Nombre:"], 10) + c.texto(800, base, ["Cedula:"], 10))
    c.linea(c.texto(150, base + 100, ["Conclusiones"], 12, True))
    pag, img = c.pagina()
    figs = [_logo(img, (150, 150, 331, 331)), _logo(img, (1324, 150, 1505, 331))]
    return pag, img, figs


def _todos(elementos):
    for e in elementos:
        yield e
        if isinstance(e, Banda):
            for col in e.columnas:
                yield from _todos(col.elementos)


@pytest.fixture(scope="module")
def acta():
    pag, img, figs = _acta()
    return maquetar(pag, [], figs, esc=ESC, imagen=img)


def _parrafos(m):
    return [e for e in _todos(m.elementos) if isinstance(e, Parrafo)]


def test_tamanos_desde_la_tinta(acta):
    tams = {p.texto().split()[0]: p.renglones[0].tramos[0].tam for p in _parrafos(acta)}
    assert abs(tams["ACTA"] - 18) <= 1.0
    assert abs(tams["El"] - 10) <= 0.5
    assert abs(tams["Conclusiones"] - 12) <= 1.0
    assert len(set(tams.values())) <= 5


def test_negrita_solo_en_titulos(acta):
    for p in _parrafos(acta):
        negra = all(t.negrita for r in p.renglones for t in r.tramos if t.texto.strip())
        titulo = p.texto().startswith(("ACTA", "Conclusiones"))
        assert negra == titulo, p.texto()[:20]


def test_logos_y_titulo_van_lado_a_lado(acta):
    bandas = [e for e in acta.elementos if isinstance(e, Banda)]
    assert len(bandas) == 1 and len(bandas[0].columnas) == 3
    assert isinstance(bandas[0].columnas[0].elementos[0], FiguraM)
    assert sum(c.ancho for c in bandas[0].columnas) == pytest.approx(
        acta.ancho - acta.margen_izq - acta.margen_der, abs=1.0)


def test_parrafo_justificado_con_interlineado_exacto(acta):
    cuerpo = [p for p in acta.elementos if isinstance(p, Parrafo) and p.texto().startswith("El ")]
    assert len(cuerpo) == 1
    p = cuerpo[0]
    assert p.alineacion == "just"
    assert len(p.renglones) >= 3
    assert p.interlineado == pytest.approx(40 * ESC, abs=0.7)
    assert not any(r.salto for r in p.renglones)          # el texto corrido fluye


def test_renglon_de_formulario_es_un_parrafo_con_tabulador(acta):
    fila = [p for p in acta.elementos if isinstance(p, Parrafo) and p.texto().startswith("Nombre")]
    assert len(fila) == 1
    assert "\t" in fila[0].texto()
    pos, _ = fila[0].tabuladores[0]
    assert pos == pytest.approx((800 - 150) * ESC, abs=2.0)


def test_margenes_son_la_caja_del_contenido(acta):
    assert acta.margen_izq == pytest.approx(150 * ESC, abs=2.0)
    assert acta.margen_sup == pytest.approx(150 * ESC, abs=2.0)
    assert acta.ancho == pytest.approx(W * ESC)


def test_sin_imagen_usa_las_cajas():
    pag, _, _ = _acta()
    m = maquetar(pag, [], [], esc=ESC)
    textos = [p for p in m.elementos if isinstance(p, Parrafo)]
    assert textos and all(t.renglones[0].tramos[0].tam >= 4 for t in textos)


def test_imagen_que_tapa_texto_flota():
    c = _Lienzo()
    c.linea(c.texto(150, 480, "Firma del representante legal".split(), 10))
    pag, img = c.pagina()
    sello = FiguraDoc(caja=(300.0, 440.0, 520.0, 520.0), png=b"x", clase="sello")
    m = maquetar(pag, [], [sello], esc=ESC, imagen=img)
    assert len(m.flotantes) == 1 and m.flotantes[0].flotante


def test_docx_tamano_real_arial_e_imagen_exacta(tmp_path, monkeypatch):
    docx = pytest.importorskip("docx")
    import legereocr.salidas.word as w

    pag, img, figs = _acta()
    monkeypatch.setattr(w, "_figuras_de_pagina", lambda *a, **k: figs)
    salida = tmp_path / "a.docx"
    w.documento_a_word(Documento([pag], "x", "t"), salida, {0: img})
    d = docx.Document(str(salida))
    assert d.sections[0].page_width.pt == pytest.approx(W * ESC, abs=0.5)
    assert d.styles["Normal"].font.name == "Arial"
    assert "<w:tab/>" in d.element.xml
    assert round(181 * ESC) in {round(i.width.pt) for i in d.inline_shapes}
    assert len(d.tables) == 1                         # la banda de maquetación


def test_docx_saltos_originales(tmp_path, monkeypatch):
    docx = pytest.importorskip("docx")
    import legereocr.salidas.word as w

    pag, img, _ = _acta()
    monkeypatch.setattr(w, "_figuras_de_pagina", lambda *a, **k: [])
    a, b = tmp_path / "a.docx", tmp_path / "b.docx"
    w.documento_a_word(Documento([pag], "x", "t"), a, {0: img})
    w.documento_a_word(Documento([pag], "x", "t"), b, {0: img}, saltos_originales=True)

    def saltos(ruta):
        return docx.Document(str(ruta)).element.xml.count("<w:br/>")

    assert saltos(b) > saltos(a)


# ----------------------------------------------------------------------------
# Piezas nuevas: ítems de lista, corte voraz, tamaños de documento, papel, cursiva
# ----------------------------------------------------------------------------

def test_empieza_item_reconoce_marcadores():
    from legereocr.salidas.maqueta import _empieza_item

    for t in ("1. Objeto del contrato", "a) Primera cláusula", "• Entregable", "2) Plazo"):
        assert _empieza_item(t), t
    for t in ("el contrato 202600000926 se firma", "Texto corrido sin marcador", "1.5 millones"):
        assert not _empieza_item(t), t


def test_corte_voraz_respeta_el_ancho_y_la_sangria():
    from legereocr.salidas.maqueta import _cortar_voraz

    palabras = [(30.0, 3.0)] * 10
    assert _cortar_voraz(palabras, 100.0, 0.0) == [3, 3, 3, 1]
    assert _cortar_voraz(palabras, 100.0, 40.0) == [1, 3, 3, 3]      # la sangría quita ancho al primero
    assert sum(_cortar_voraz(palabras, 500.0, 0.0)) == 10


def test_tamanos_de_documento_son_pocos_y_a_medio_punto():
    from legereocr.salidas.maqueta import segmentos_de_tamanos

    muestras = [(10.0 + d, 50) for d in (-0.4, 0.0, 0.3)] + [(18.0 + d, 20) for d in (-0.5, 0.2)]
    seg = segmentos_de_tamanos(muestras)
    assert 2 <= len(seg) <= 5
    assert all((rep * 2) == round(rep * 2) for _, rep in seg)
    assert seg[-1][0] == float("inf")


def test_papel_de_una_imagen_suelta_sale_de_su_proporcion():
    from types import SimpleNamespace

    from legereocr.salidas.word import _factor

    carta = SimpleNamespace(ancho=2550, alto=3300, diagnostico={"dpi_efectivo": 300.0})
    assert abs(_factor(carta, es_pdf=False) * 2550 - 612.0) < 1.0     # carta, no los 408 pt de la mentira


def _pagina_con_adornos():
    """Texto, un separador horizontal suelto, un recuadro de entrada y una casilla marcada."""
    c = _Lienzo()
    c.linea(c.texto(150, 300, "Datos del solicitante".split(), 12, True))
    c.d.line((150, 360, 1500, 360), fill=0, width=3)                      # separador suelto
    c.linea(c.texto(150, 520, ["Nombre"], 10))
    c.d.rectangle((400, 470, 1100, 540), outline=0, width=3)              # recuadro de entrada
    c.linea(c.texto(430, 520, ["Maria"], 10))
    c.d.rectangle((200, 700, 240, 740), outline=0, width=3)               # casilla marcada
    c.d.line((205, 705, 235, 735), fill=0, width=4)
    c.d.line((235, 705, 205, 735), fill=0, width=4)
    c.linea(c.texto(270, 735, ["Acepto"], 10))
    pag, img = c.pagina()
    cas = [{"caja": (200, 700, 241, 741), "forma": "cuadrada", "estado": "marcada", "marca": "x"}]
    return pag, img, cas


def _todo_tramo(m):
    return [t for p in _parrafos(m) for r in p.renglones for t in r.tramos]


def test_casilla_sale_como_glifo_en_su_lugar():
    pag, img, cas = _pagina_con_adornos()
    m = maquetar(pag, [], [], esc=ESC, imagen=img, casillas=cas)
    textos = "".join(t.texto for t in _todo_tramo(m))
    assert "☒" in textos and "Acepto" in textos


def test_separador_suelto_es_una_regla_y_no_una_linea_sobre_el_texto():
    from legereocr.salidas.maqueta import Regla

    pag, img, cas = _pagina_con_adornos()
    m = maquetar(pag, [], [], esc=ESC, imagen=img, casillas=cas)
    reglas = [e for e in m.elementos if isinstance(e, Regla)]
    assert len(reglas) == 1
    assert reglas[0].grosor > 0 and reglas[0].alto >= 1.0


def test_recuadro_de_una_linea_es_borde_del_tramo():
    pag, img, cas = _pagina_con_adornos()
    m = maquetar(pag, [], [], esc=ESC, imagen=img, casillas=cas)
    assert any(t.recuadro and "Maria" in t.texto for t in _todo_tramo(m))


def test_preparar_y_maquetar_equivalen_a_maquetar_solo():
    from legereocr.salidas.maqueta import preparar

    pag, img, cas = _pagina_con_adornos()
    a = maquetar(pag, [], [], esc=ESC, imagen=img, casillas=cas)
    prep = preparar(pag, [], [], esc=ESC, imagen=img, casillas=cas)
    b = maquetar(pag, [], [], esc=ESC, imagen=img, casillas=cas, preparada=prep)
    assert [t.texto for t in _todo_tramo(a)] == [t.texto for t in _todo_tramo(b)]
    assert len(a.elementos) == len(b.elementos)


def test_docx_con_regla_recuadro_y_casilla(tmp_path):
    import docx

    from legereocr.salidas.word import documento_a_word

    pag, img, cas = _pagina_con_adornos()
    pag.diagnostico["casillas"] = cas
    ruta = tmp_path / "a.docx"
    documento_a_word(Documento([pag], "x", "t"), ruta, {0: img})
    xml = docx.Document(str(ruta)).element.xml
    assert "<w:pBdr>" in xml and "<w:bdr " in xml and "☒" in xml


def _par(texto, tam, negrita=False, n=1):
    from legereocr.salidas.maqueta import Renglon, Tramo

    return Parrafo([Renglon([Tramo(texto, tam, negrita)]) for _ in range(n)])


def test_titulos_con_nivel_por_tamano_relativo():
    from legereocr.salidas.maqueta import Maqueta
    from legereocr.salidas.word import _niveles_de_titulos

    m = Maqueta(600, 800, 50, 50, 50, 50, elementos=[
        _par("ACTA DE REUNION", 16, True), _par("1. Orden del dia", 12, True),
        _par("texto de cuerpo", 10, n=4), _par("otro cuerpo", 10, n=3),
        _par("Se aprueba el acta.", 10, True)])      # negrita pero con punto final: no es título
    niveles = _niveles_de_titulos([m])
    assert niveles["ACTA DE REUNION"] == 1
    assert niveles["1. Orden del dia"] > niveles["ACTA DE REUNION"]
    assert "Se aprueba el acta." not in niveles


def test_docx_titulo_usa_heading_sin_cambiar_la_apariencia(tmp_path):
    docx = pytest.importorskip("docx")
    import legereocr.salidas.word as w
    from legereocr.salidas.maqueta import Maqueta

    m = Maqueta(600, 800, 50, 50, 50, 50, elementos=[_par("RESUELVE", 14, True), _par("cuerpo", 10, n=4)])
    w._NIVELES_TITULO.clear()
    w._NIVELES_TITULO.update(w._niveles_de_titulos([m]))
    d = docx.Document()
    w._configurar_normal(d)
    dest = w._Destino(d, False)
    w._escribir_elementos(dest, m.elementos, False, 1.0, 500)
    w._NIVELES_TITULO.clear()
    p = d.paragraphs[0]
    assert p.style.name == "Heading 1"
    assert p.runs[0].font.size.pt == 14 and p.runs[0].bold
    assert p.style.font.name == "Arial" and p.paragraph_format.space_after.pt == 0
    assert d.paragraphs[1].style.name == "Normal"

"""Foto de ticket: el renglon de baja confianza (letra a mano, logo) se queda como imagen en vez de teclearse."""
import numpy as np
import pikepdf

from legereocr.salidas.pdf_transcrito import (_umbral_foto_imagen, _unir_cajas_contiguas, _va_como_imagen_foto,
                                              pdf_transcrito)
from legereocr.tipos import Documento, Linea, Pagina, Transformacion


def _ln(texto, caja, conf):
    return Linea(texto=texto, caja=tuple(float(v) for v in caja), confianza=conf, palabras=[])


def test_umbral_por_variable_y_apagado_por_defecto(monkeypatch):
    monkeypatch.delenv("LEGERE_FOTO_IMAGEN_CONF", raising=False)
    defecto = _umbral_foto_imagen()
    monkeypatch.setenv("LEGERE_FOTO_IMAGEN_CONF", "0.8")
    assert _umbral_foto_imagen() == 0.8
    monkeypatch.setenv("LEGERE_FOTO_IMAGEN_CONF", "basura")
    assert _umbral_foto_imagen() == defecto


def test_regla_de_confianza_y_de_rayas_de_simbolos():
    assert _va_como_imagen_foto(_ln("THF GUOTOMER", (0, 0, 100, 20), 0.55), 0.8)
    assert not _va_como_imagen_foto(_ln("TOTAL 12.50", (0, 0, 100, 20), 0.99), 0.8)
    assert _va_como_imagen_foto(_ln("=====", (0, 0, 100, 20), 0.9), 0.8)          # raya deletreada
    assert not _va_como_imagen_foto(_ln("=====", (0, 0, 100, 20), 0.99), 0.8)
    assert not _va_como_imagen_foto(_ln("a-b", (0, 0, 100, 20), 0.9), 0.8)         # pocos simbolos


def test_renglones_seguidos_forman_un_bloque_y_no_tapan_texto_tecleado():
    a, b = (10, 100, 300, 130), (10, 135, 280, 165)
    assert _unir_cajas_contiguas([a, b], []) == [(10.0, 100.0, 300.0, 165.0)]
    lejos = (10, 400, 300, 430)
    assert len(_unir_cajas_contiguas([a, b, lejos], [])) == 2
    entre = _ln("tecleado", (10, 131, 300, 134), 0.99)
    assert len(_unir_cajas_contiguas([a, b], [entre])) == 2


def _pagina(conf_baja):
    lineas = [_ln("TOTAL %d.50" % k, (50, 10 + 40 * k, 450, 40 + 40 * k), 0.99) for k in range(4)]
    lineas.append(_ln("I APDEDCL THF", (50, 200, 450, 240), conf_baja))
    pag = Pagina(0, 500, 300, lineas, Transformacion(), diagnostico={"foto": True})
    return pag


def _n_imagenes(ruta):
    with pikepdf.open(str(ruta)) as pdf:
        xo = pdf.pages[0].get("/Resources", {}).get("/XObject", {})
        return len(xo.keys())


def test_pdf_foto_deja_como_imagen_el_renglon_dudoso(monkeypatch, tmp_path):
    img = np.full((300, 500, 3), 240, np.uint8)
    doc = Documento([_pagina(0.5)], "x.pdf", "0")
    monkeypatch.setenv("LEGERE_FOTO_IMAGEN_CONF", "0")
    pdf_transcrito(doc, tmp_path / "sind.pdf", imagenes={0: img})
    monkeypatch.setenv("LEGERE_FOTO_IMAGEN_CONF", "0.8")
    pdf_transcrito(doc, tmp_path / "cond.pdf", imagenes={0: img})
    assert _n_imagenes(tmp_path / "cond.pdf") == _n_imagenes(tmp_path / "sind.pdf") + 1


def test_pagina_que_no_es_foto_no_cambia(monkeypatch, tmp_path):
    img = np.full((300, 500, 3), 240, np.uint8)
    pag = _pagina(0.5)
    pag.diagnostico = {}
    doc = Documento([pag], "x.pdf", "0")
    monkeypatch.setenv("LEGERE_FOTO_IMAGEN_CONF", "0.8")
    pdf_transcrito(doc, tmp_path / "cond.pdf", imagenes={0: img})
    assert _n_imagenes(tmp_path / "cond.pdf") == 0


# ---------------------------------------------------------------- segunda vuelta (relectura, islitas, papel blanco)
def test_umbral_relectura(monkeypatch):
    from legereocr.salidas.pdf_transcrito import _umbral_relectura
    monkeypatch.delenv("LEGERE_FOTO_RELECTURA", raising=False)
    assert _umbral_relectura() == 0.0
    monkeypatch.setenv("LEGERE_FOTO_RELECTURA", "0.3")
    assert _umbral_relectura() == 0.3
    monkeypatch.setenv("LEGERE_FOTO_RELECTURA", "1")
    assert _umbral_relectura() == 0.88
    monkeypatch.setenv("LEGERE_FOTO_RELECTURA", "x")
    assert _umbral_relectura() == 0.0


def test_inestabilidad_se_empareja_por_caja():
    from legereocr.salidas.pdf_transcrito import _inestabilidad_de_lineas
    a, b = _ln("uno", (0, 0, 100, 20), 0.9), _ln("dos", (0, 30, 100, 50), 0.9)
    d = _inestabilidad_de_lineas([a, b], [[0, 30.5, 100, 50, 0.6, 0.9, 0.4, 0.5]])
    assert d == {id(b): 0.6}


def test_islita_se_teclea_si_la_fila_es_estable_y_la_fila_entera_va_a_imagen_si_no():
    from legereocr.salidas.pdf_transcrito import _resolver_islitas
    larga = _ln("Yu k", (0, 0, 80, 20), 0.97)
    islita = _ln("on,", (84, 0, 100, 20), 0.83)
    ids = {id(islita)}
    assert id(islita) not in _resolver_islitas([larga, islita], ids, {}, 0.88)
    assert id(islita) not in _resolver_islitas([larga, islita], ids, {id(larga): 0.95}, 0.88)
    out = _resolver_islitas([larga, islita], ids, {id(larga): 0.5}, 0.88)
    assert id(larga) in out and id(islita) in out
    # sin vecinos tecleados en su renglon no es islita
    sola = _ln("ab", (0, 100, 12, 120), 0.5)
    assert id(sola) in _resolver_islitas([larga, sola], {id(sola)}, {}, 0.88)


def test_relectura_puntaje_es_la_media_de_confianzas():
    from legereocr.post.relectura_foto import inestabilidad_lineas

    class _Rec:
        def __init__(self, lecturas):
            self.lecturas = list(lecturas)

        def reconocer(self, img, cajas, recortes=None):
            return [type("R", (), {"texto": t, "confianza": c})() for t, c in (self.lecturas.pop(0) for _ in cajas)]

    img = np.full((60, 200, 3), 255, np.uint8)
    lin = [_ln("HELLO", (10, 10, 150, 40), 0.9), _ln("alto", (10, 40, 150, 58), 0.99)]
    # solo la primera (conf < 0.95) se relee: variantes O y E
    sal = inestabilidad_lineas(_Rec([("HELLO", 0.8), ("HEXXO", 0.7)]), img, lin)
    assert len(sal) == 1
    assert abs(sal[0][4] - (0.9 + 0.8 + 0.7) / 3) < 1e-3 and sal[0][5] == 0.9 and sal[0][7] == 0.4


def test_recorte_con_papel_tintado_sale_blanco():
    from legereocr.salidas.pdf_transcrito import _incrustar_cajas
    import cv2
    img = np.full((120, 300, 3), (235, 215, 190), np.uint8)       # papel azulado (BGR)
    cv2.putText(img, "ab", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (60, 40, 30), 3)
    xobj = pikepdf.Dictionary()
    pdf = pikepdf.new()
    _incrustar_cajas(pdf, [(30, 30, 200, 90)], img, 1.0, 120.0, xobj, "Dud", multiplicar=True, blanquear=True)
    assert xobj["/Dud0"].Width == 170
    im = cv2.imdecode(np.frombuffer(xobj["/Dud0"].read_raw_bytes(), np.uint8), cv2.IMREAD_COLOR)
    papel = np.median(im.reshape(-1, 3), axis=0)
    assert papel.min() >= 250

"""Auditoría de seguridad de la salida vectorial (oct-2026): cada hallazgo con su ataque y el uso legítimo.

Sin modelos ONNX: el ``Documento`` se arma a mano y ``Legere._doc_e_imagenes`` se sustituye por un falso.
Detalle en ``SEGURIDAD.md``.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pikepdf
import pytest

from legereocr import Legere
from legereocr.almacen_imagenes import AlmacenImagenes
from legereocr.salidas import _calco, pdf_vectorial, svg
from legereocr.salidas import _vectorial as V
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion


def _imagen(alto=60, ancho=120):
    img = np.full((alto, ancho, 3), 238, np.uint8)
    img[20:40, 10:ancho - 10] = 15
    return img


def _doc(n=1, ruta="sintetico", lineas=None):
    img = _imagen()
    pags = [Pagina(i, img.shape[1], img.shape[0], list(lineas or []), Transformacion(),
                   diagnostico={"dpi_efectivo": 100.0}) for i in range(n)]
    return Documento(paginas=pags, ruta=str(ruta), version_pipeline="t"), {i: img for i in range(n)}


def _legere_falso(monkeypatch, doc, imagenes, cerrados=None):
    def falso(self, ruta, pw, hw, con_figuras, imagen_nativas=False, siempre_imagen=False):
        alm = AlmacenImagenes()
        for k, v in imagenes.items():
            alm[k] = v
        if cerrados is not None:
            original = alm.cerrar
            alm.cerrar = lambda: (cerrados.append(True), original())[1]
        return doc, alm
    monkeypatch.setattr(Legere, "_doc_e_imagenes", falso)
    return Legere.__new__(Legere)


# ------------------------------------------------- SV-1: la API pisaba el documento de origen

def _origen(tmp_path, nombre="scan.png"):
    src = tmp_path / nombre
    cv2.imencode(".png", _imagen())[1].tofile(str(src))
    return src, hashlib.sha256(src.read_bytes()).hexdigest()


@pytest.mark.parametrize("pdf", [False, True])
def test_api_vectorial_no_sobrescribe_el_origen(tmp_path, monkeypatch, pdf):
    src, h0 = _origen(tmp_path)
    doc, imgs = _doc(ruta=src)
    ocr = _legere_falso(monkeypatch, doc, imgs)
    otra = str(src).upper()                              # Windows: misma ruta con otras mayúsculas (Linux: otro archivo)
    for destino in ((src, otra) if os.path.exists(otra) else (src,)):
        with pytest.raises(ValueError, match="origen"):
            Legere.svg(ocr, str(src), str(destino), modo="calco", pdf=pdf, ibp=1)
    assert hashlib.sha256(src.read_bytes()).hexdigest() == h0


def test_escritor_svg_no_pisa_el_origen_con_un_nombre_numerado(tmp_path):
    # TIFF de 3 páginas llamado «r_p002.tif» y salida «r.tif»: la segunda hoja numerada sería el origen
    src, h0 = _origen(tmp_path, "r_p002.tif")
    doc, imgs = _doc(n=3, ruta=src)
    with pytest.raises(ValueError, match="origen"):
        svg(doc, tmp_path / "r.tif", imgs, modo="calco", ibp=1)
    assert hashlib.sha256(src.read_bytes()).hexdigest() == h0
    assert not (tmp_path / "r_p001.tif").exists()        # se rechaza ANTES de escribir nada


def test_escritor_pdf_vectorial_no_pisa_el_origen(tmp_path):
    src, h0 = _origen(tmp_path, "doc.pdf")
    doc, imgs = _doc(ruta=src)
    with pytest.raises(ValueError, match="origen"):
        pdf_vectorial(doc, src, imgs, modo="calco", ibp=1)
    assert hashlib.sha256(src.read_bytes()).hexdigest() == h0


def test_api_vectorial_legitima_sigue_escribiendo(tmp_path, monkeypatch):
    src, _ = _origen(tmp_path)
    doc, imgs = _doc(ruta=src)
    ocr = _legere_falso(monkeypatch, doc, imgs)
    Legere.svg(ocr, str(src), str(tmp_path / "scan.svg"), modo="calco", ibp=1)
    ET.parse(tmp_path / "scan.svg")
    Legere.pdf_vectorial(ocr, str(src), str(tmp_path / "scan_v.pdf"), modo="calco", ibp=1)
    with pikepdf.open(tmp_path / "scan_v.pdf") as pdf:
        assert len(pdf.pages) == 1


# ------------------------------------------------- SV-2: pre= callable con otra forma o tipo

@pytest.mark.parametrize("nombre,f", [
    ("lista", lambda im: im.tolist()),
    ("None", lambda im: None),
    ("rgba", lambda im: np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])),
    ("un_canal_3d", lambda im: im[..., :1]),
    ("float_0_1", lambda im: im.astype(np.float32) / 255),      # calco vacío en silencio antes del arreglo
    ("nan", lambda im: np.full(im.shape, np.nan, np.float32)),  # ídem
    ("bool", lambda im: im > 128),
    ("transpuesta", lambda im: im.transpose(1, 0, 2)),
])
def test_pre_callable_de_otra_forma_o_tipo_falla_con_error_claro(nombre, f):
    with pytest.raises(ValueError, match="pre="):
        V.construir(_imagen(), None, modo="calco", pre=f, ibp=1)


@pytest.mark.parametrize("f", [lambda im: im, lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
                               lambda im: np.ascontiguousarray(im[:, :, ::-1])])
def test_pre_callable_legitimo_uint8_gris_o_bgr(f):
    pv = V.construir(_imagen(), None, modo="calco", pre=f, ibp=1)
    assert pv.calco.contornos


# ------------------------------------------------- SV-3: almacén de imágenes abierto si el posproceso falla

def test_almacen_de_imagenes_se_cierra_si_falla_el_posproceso(monkeypatch):
    import legereocr.api as api_mod

    cerrados = []
    original = AlmacenImagenes.cerrar
    monkeypatch.setattr(AlmacenImagenes, "cerrar", lambda self: (cerrados.append(True), original(self))[1])

    def consumir(self, crudas, procesar, paginas, imagenes, *a, **k):
        imagenes[0] = _imagen()
        paginas.append(Pagina(0, 120, 60, [], Transformacion(), diagnostico={}))

    def roto(doc):
        raise RuntimeError("fallo del posproceso")

    ocr = Legere.__new__(Legere)
    monkeypatch.setattr(Legere, "_verificar_abierto", lambda self: None)
    monkeypatch.setattr(Legere, "_combinar_hotwords", lambda self, h: [])
    monkeypatch.setattr(Legere, "_consumir_con_imagenes", consumir)
    monkeypatch.setattr(api_mod.ingesta, "iterar_paginas", lambda ruta, password=None: iter(()))
    monkeypatch.setattr(api_mod, "_relaciones_activas", lambda x: True)
    monkeypatch.setattr(api_mod.capa_relacional, "extraer", roto)
    import legereocr.tablas as mod_tablas
    monkeypatch.setattr(mod_tablas, "modelos_disponibles", lambda d: False)
    ocr._modelos_dir = None
    ocr._procesar_pagina = lambda *a, **k: None
    with pytest.raises(RuntimeError, match="posproceso"):
        Legere._doc_e_imagenes(ocr, "x.png", None, None, con_figuras=False, siempre_imagen=True)
    assert cerrados, "el almacén (imágenes de páginas en TMPDIR) quedó abierto hasta el recolector"


# ------------------------------------------------- SV-4: el presupuesto del documento (LEGERE_MAX_SEGUNDOS)

def test_plazo_vencido_no_traza_mas_paginas_y_avisa(tmp_path):
    doc, imgs = _doc(n=3)
    rutas = svg(doc, tmp_path / "p.svg", imgs, modo="calco", ibp=1, plazo=time.monotonic() - 1.0)
    assert len(rutas) == 3
    for p, r in zip(doc.paginas, rutas):
        ET.parse(r)
        assert "<path" not in r.read_text(encoding="utf-8")
        assert any("LEGERE_MAX_SEGUNDOS" in a for a in p.diagnostico["vectorial"]["avisos"])


def test_plazo_vencido_tambien_en_pdf_vectorial(tmp_path):
    doc, imgs = _doc(n=2)
    pdf_vectorial(doc, tmp_path / "p.pdf", imgs, modo="calco", ibp=1, plazo=time.monotonic() - 1.0)
    with pikepdf.open(tmp_path / "p.pdf") as pdf:
        assert len(pdf.pages) == 2
    assert all(any("LEGERE_MAX_SEGUNDOS" in a for a in p.diagnostico["vectorial"]["avisos"]) for p in doc.paginas)


def test_plazo_recorta_el_tope_de_tiempo_de_la_pagina(monkeypatch):
    vistos = []
    real = V.construir

    def espia(imagen, pagina, **kw):
        vistos.append(kw.get("tope"))
        return real(imagen, pagina, **kw)
    monkeypatch.setattr(V, "construir", espia)
    doc, imgs = _doc(n=1)
    list(V.paginas_vectoriales(doc, imgs, modo="calco", ibp=1, plazo=time.monotonic() + 5.0))
    assert vistos[0] is not None and 0 < vistos[0].max_segundos <= 5.0


def test_api_vectorial_respeta_legere_max_segundos(tmp_path, monkeypatch):
    mod_svg = importlib.import_module("legereocr.salidas.svg")   # el atributo de salidas es la FUNCIÓN
    capturado = {}
    monkeypatch.setattr(mod_svg, "svg", lambda doc, salida, imgs, **op: capturado.update(op) or [])
    monkeypatch.setenv("LEGERE_MAX_SEGUNDOS", "30")
    doc, imgs = _doc()
    ocr = _legere_falso(monkeypatch, doc, imgs)
    t0 = time.monotonic()
    Legere.svg(ocr, "x.png", str(tmp_path / "x.svg"), modo="calco")
    assert t0 + 25 < capturado["plazo"] <= time.monotonic() + 30


def test_sin_presupuesto_no_hay_plazo(tmp_path, monkeypatch):
    mod_svg = importlib.import_module("legereocr.salidas.svg")   # el atributo de salidas es la FUNCIÓN
    capturado = {}
    monkeypatch.setattr(mod_svg, "svg", lambda doc, salida, imgs, **op: capturado.update(op) or [])
    monkeypatch.delenv("LEGERE_MAX_SEGUNDOS", raising=False)
    doc, imgs = _doc()
    ocr = _legere_falso(monkeypatch, doc, imgs)
    Legere.svg(ocr, "x.png", str(tmp_path / "x.svg"), modo="calco")
    assert capturado.get("plazo") is None


# ------------------------------------------------- revisado sin hallazgo: texto hostil (regresión)

HOSTIL = ["<script>alert(1)</script>", "]]>&amp;&lt;&#0;", 'a"b\'c', "\ud800solo\udfff", "￾￿\x00\x0b",
          "‮fdp.exe⁦x⁩", "<!DOCTYPE x [<!ENTITY e SYSTEM 'file:///x'>]>&e;", "(par) \\barra\\ ) (",
          "\xe9\xf1 € 中 \U0001F600", "xlink:href=javascript:alert(1) <foreignObject>"]


def _doc_hostil():
    alto = 60 * len(HOSTIL) + 40
    img = np.full((alto, 900, 3), 235, np.uint8)
    lineas = []
    for i, t in enumerate(HOSTIL):
        y0 = 20.0 + 60 * i
        cv2.putText(img, "ABC xyz", (20, int(y0) + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 2)
        pals = [Palabra(p, (20.0 + 70 * j, y0, 85.0 + 70 * j, y0 + 50), 0.97) for j, p in enumerate(t.split(" "))]
        lineas.append(Linea(t, (20.0, y0, 880.0, y0 + 50), 0.97, pals))
    pag = Pagina(0, 900, alto, lineas, Transformacion(), diagnostico={"dpi_efectivo": 150.0})
    return Documento(paginas=[pag], ruta="x", version_pipeline="t"), {0: img}


@pytest.mark.parametrize("modo", ["calco_buscable", "mixto"])
def test_texto_hostil_ampliado_svg_bien_formado_y_solo_texto(tmp_path, modo):
    doc, imgs = _doc_hostil()
    crudo = svg(doc, tmp_path / "h.svg", imgs, modo=modo, ibp=1)[0].read_bytes()
    raiz = ET.fromstring(crudo)                                       # expat: XML 1.0 bien formado
    assert {e.tag.split("}")[1] for e in raiz.iter()} <= {"svg", "rect", "path", "g", "text", "tspan"}
    assert {a for e in raiz.iter() for a in e.attrib} <= {
        "width", "height", "viewBox", "fill", "fill-rule", "d", "font-family", "font-size", "font-weight",
        "fill-opacity", "x", "y", "textLength", "lengthAdjust", "font-style"}
    texto = "".join(raiz.itertext())
    assert "<script>alert(1)</script>" in texto                       # llega como TEXTO, no como marcado
    assert not any(c in texto for c in "￾￿\x00\x0b‮⁦⁩")


@pytest.mark.parametrize("modo,tr", [("calco_buscable", "3"), ("mixto", "0")])
def test_texto_hostil_ampliado_pdf_cada_tj_es_una_palabra(tmp_path, modo, tr):
    doc, imgs = _doc_hostil()
    pdf_vectorial(doc, tmp_path / "h.pdf", imgs, modo=modo, ibp=1)
    with pikepdf.open(tmp_path / "h.pdf") as pdf:
        ops = list(pikepdf.parse_content_stream(pdf.pages[0]))
    tjs = [bytes(o.operands[0]).rstrip(b" ") for o in ops if str(o.operator) == "Tj"]
    esperadas = [p.encode("cp1252", errors="replace") for t in HOSTIL for p in t.split(" ") if p.strip()]
    assert tjs == esperadas                                            # ningún «)» o «\» abrió operadores
    assert {str(o.operands[0]) for o in ops if str(o.operator) == "Tr"} == {tr}
    assert sum(str(o.operator) == "BT" for o in ops) == sum(str(o.operator) == "ET" for o in ops) == len(tjs)


# ------------------------------------------------- SV-5: empates de área se saltaban el tope de contornos

def test_tope_de_contornos_con_manchas_iguales_se_cumple():
    img = np.full((400, 400), 255, np.uint8)
    for y in range(2, 398, 6):
        for x in range(2, 398, 6):
            img[y:y + 3, x:x + 3] = 0                    # 4356 manchas idénticas: el umbral por área no corta nada
    cov = _calco.campo_cobertura(img, "rejilla")[0]
    avisos = []
    recortado = _calco._recortar_ruido(cov, 0.5, 50, avisos)
    n = cv2.connectedComponentsWithStats((recortado > 0.5).astype(np.uint8), connectivity=8)[0] - 1
    assert n == 50 and avisos


def test_tope_de_contornos_conserva_las_manchas_mas_grandes():
    img = np.full((200, 200), 255, np.uint8)
    img[10:60, 10:60] = 0                                # una grande
    for x in range(80, 190, 6):
        img[100:102, x:x + 2] = 0                        # muchas chicas
    cov = _calco.campo_cobertura(img, "rejilla")[0]
    recortado = _calco._recortar_ruido(cov, 0.5, 1, [])
    assert recortado[30, 30] > 0.5 and recortado[100:102, 80:190].max() == 0


# ------------------------------------------- SV-8: la topología de la REJILLA, no la de la captura

def test_rejilla_del_calco_acota_tinta_y_huecos_antes_de_findcontours(monkeypatch):
    """Un tablero de píxel es UNA mancha 8-conexa en la captura (el recorte de ruido no corta nada) y decenas de miles
    de cuadros y huecos en la rejilla ampliada; ``RETR_CCOMP`` es cuadrático en los huecos de una componente (718 mil:
    101 s; un tablero de 3200 px, un PNG de pocos KB: más de una hora, fuera de todo reloj)."""
    vistos = []
    original = cv2.findContours

    def espia(bw, *a, **k):
        vistos.append((cv2.connectedComponents(bw, connectivity=8)[0] - 1,
                       cv2.connectedComponents((bw == 0).astype(np.uint8), connectivity=4)[0] - 1))
        return original(bw, *a, **k)

    monkeypatch.setattr(_calco.cv2, "findContours", espia)
    y, x = np.indices((240, 240))
    img = cv2.cvtColor((((x + y) % 2) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    calco = _calco.trazar(img, tope=_calco.Limites(max_contornos=500, max_curvas=1_500_000, max_segundos=0))
    tinta, papel = vistos[-1]
    assert tinta <= 500 and papel <= 500, vistos
    assert any("rejilla" in a for a in calco.avisos)


def test_acotar_rejilla_conserva_las_componentes_mas_grandes():
    bw = np.zeros((300, 300), np.uint8)
    bw[20:120, 20:120] = 1
    bw[50:90, 50:90] = 0                                 # un hueco grande
    for x in range(25, 115, 4):
        bw[25, x] = 0                                    # muchos huecos de un píxel
    for x in range(150, 290, 4):
        bw[200:202, x:x + 2] = 1                         # muchas motas
    avisos = []
    out = _calco._acotar_rejilla(bw.copy(), 2, avisos)
    assert cv2.connectedComponents(out, connectivity=8)[0] - 1 == 2           # el cuadro y la mota mayor (empate)
    assert out[70, 70] == 0 and out[25, 25:115].min() == 1                   # el hueco grande queda; los chicos no
    assert len(avisos) == 2
    sin_tope = _calco._acotar_rejilla(bw.copy(), 0, [])
    assert np.array_equal(sin_tope, bw)


def test_calco_cuenta_componentes_sin_estadisticas_paralelas(monkeypatch):
    """``connectedComponentsWithStats`` guarda una copia por hilo y componente: con 1.28 M manchas (tablero de 1600 px en
    la rejilla) costaba +4.3 GB, y un tablero de 3200 px llegaba al tope de 8 GB. Las áreas salen de ``bincount``."""
    rng = np.random.default_rng(0)
    ruido = (rng.random((300, 300)) > 0.5).astype(np.uint8)
    for conexion in (4, 8):
        n, _lab, areas = _calco._componentes(ruido, conexion)
        n2, _lab2, st, _c = cv2.connectedComponentsWithStats(ruido, connectivity=conexion)
        assert n == n2 and np.array_equal(areas, st[:, cv2.CC_STAT_AREA])

    def prohibida(*a, **k):
        raise AssertionError("connectedComponentsWithStats en el calco")

    monkeypatch.setattr(_calco.cv2, "connectedComponentsWithStats", prohibida)
    y, x = np.indices((200, 200))
    img = cv2.cvtColor((((x + y) % 2) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    calco = _calco.trazar(img, tope=_calco.Limites(max_contornos=300, max_curvas=1_500_000, max_segundos=0))
    assert calco.avisos


# ------------------------------------------------- SV-6: bytes de salida sin tope por DOCUMENTO

def _doc_ruido(n):
    rng = np.random.default_rng(3)
    img = cv2.cvtColor((rng.random((120, 160)) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    pags = [Pagina(i, 160, 120, [], Transformacion(), diagnostico={"dpi_efectivo": 100.0}) for i in range(n)]
    return Documento(paginas=pags, ruta="x", version_pipeline="t"), {i: img for i in range(n)}


def test_tope_de_bytes_por_documento_en_svg(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_SVG_MAX_BYTES_DOC", "20000")
    doc, imgs = _doc_ruido(3)
    rutas = svg(doc, tmp_path / "r.svg", imgs, modo="calco", ibp=0)
    # una página cortada + dos en blanco; la página corta en el contorno que pasa el tope, así que se pasa a lo sumo por
    # UN contorno (el mayor de la página: 12 KB en el ruido de esta prueba; antes de alisar las formas grandes, 3 KB)
    assert sum(r.stat().st_size for r in rutas) < 20000 + 3 * 1000
    for p, r in zip(doc.paginas[1:], rutas[1:]):
        ET.parse(r)
        assert any("LEGERE_SVG_MAX_BYTES_DOC" in a for a in p.diagnostico["vectorial"]["avisos"])


def test_tope_de_bytes_por_documento_en_pdf(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_SVG_MAX_BYTES_DOC", "20000")
    doc, imgs = _doc_ruido(3)
    pdf_vectorial(doc, tmp_path / "r.pdf", imgs, modo="calco", ibp=0)
    with pikepdf.open(tmp_path / "r.pdf") as pdf:
        assert len(pdf.pages) == 3
        # la página 1 se corta al cruzar el tope (como el tope por página: a lo sumo un contorno de más)
        assert len(pdf.pages[0].Contents.read_bytes()) < 2 * 20000
        assert all("/Contents" not in p or not p.Contents.read_bytes().strip() for p in pdf.pages[1:])  # sin dibujo
    assert any("LEGERE_SVG_MAX_BYTES_DOC" in a for a in doc.paginas[2].diagnostico["vectorial"]["avisos"])


def test_tope_de_bytes_por_documento_no_toca_lo_legitimo(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_SVG_MAX_BYTES_DOC", "no-es-numero")       # valor inválido: el defecto (1 GiB)
    doc, imgs = _doc_ruido(3)
    rutas = svg(doc, tmp_path / "r.svg", imgs, modo="calco", ibp=0)
    assert all("<path" in r.read_text(encoding="utf-8") for r in rutas)
    assert not any("LEGERE_SVG_MAX_BYTES" in a for p in doc.paginas for a in p.diagnostico["vectorial"]["avisos"])


# ------------------------------------------------- SV-7: el tope de tiempo del calco se pasaba (ruido 3200 px: 369 s / 180)

def _segmentos_de_ruido(lado=160, S=4):
    rng = np.random.default_rng(1)
    cov = _calco.campo_cobertura((rng.random((lado, lado)) * 255).astype(np.uint8), "global")[0]
    up = cv2.resize(cov, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    cs, _ = cv2.findContours((up > 0.5).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    segs, t1s, t2s = [], [], []
    for c in cs:
        c = cv2.approxPolyDP(c, 0.35, True)
        if len(c) >= 3:
            s, a, b, _ = _calco._segmentos_contorno(c[:, 0, :].astype(np.float64), S, 60.0, 0.25 * S)
            segs += s
            t1s += a
            t2s += b
    return segs, t1s, t2s


def test_ajuste_mira_el_reloj_en_cada_lote(monkeypatch):
    segs, t1s, t2s = _segmentos_de_ruido()
    monkeypatch.setattr(_calco, "_ELEMENTOS_LOTE", 2000)                 # muchos lotes por ronda
    lecturas = iter([0.0])                                                # 1.ª lectura en plazo; luego, vencido
    monkeypatch.setattr(_calco.time, "perf_counter", lambda: next(lecturas, 100.0))
    llamadas = []
    real = _calco._generar_lote
    monkeypatch.setattr(_calco, "_generar_lote", lambda *a: (llamadas.append(1), real(*a))[1])
    res, degradados = _calco._ajustar_lote(segs, t1s, t2s, 0.16, tiempo_limite=50.0)
    assert not llamadas, "una ronda entera se ajustó después de vencer el plazo"
    assert degradados == len(segs) and all(len(r) for r in res)            # nada se pierde: todo en poligonales


def test_poligonales_vectorizadas_igual_que_una_a_una():
    rng = np.random.default_rng(5)
    ps = [rng.random((k, 2)) * 50 for k in (2, 3, 7, 1, 40)]
    for p, b in zip(ps, _calco._polilineas_a_curvas(ps)):
        assert np.array_equal(b, _calco._polilinea_a_curvas(p))

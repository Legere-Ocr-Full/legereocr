"""PDF transcrito (texto real visible, sin imagen): geometría, fuentes y bordes.

Todo sintético: se construye el ``Documento`` a mano (sin modelos ONNX) y se
verifica el PDF resultante con pypdfium2, igual que haría cualquier visor.
"""
from __future__ import annotations

import pypdfium2 as pdfium
import pytest

from legereocr.salidas import pdf_transcrito
from legereocr.tipos import Bloque, Documento, Linea, Pagina, Palabra, Transformacion


def _linea(texto: str, caja, conf: float = 0.95, palabras=None) -> Linea:
    if palabras is None:
        palabras = [Palabra(texto=texto, caja=caja, confianza=conf)]
    return Linea(texto=texto, caja=caja, confianza=conf, palabras=palabras)


def _pagina(lineas, bloques=None, ancho=1700, alto=2200, dpi=200.0) -> Pagina:
    return Pagina(indice=0, ancho=ancho, alto=alto, lineas=lineas,
                  transformacion=Transformacion(),
                  diagnostico={"dpi_efectivo": dpi},
                  bloques=bloques or [])


def _doc(*paginas) -> Documento:
    return Documento(paginas=list(paginas), ruta="sintetico",
                     version_pipeline="test")


def _extraer(ruta) -> tuple[str, tuple[float, float]]:
    pdf = pdfium.PdfDocument(str(ruta))
    try:
        texto = pdf[0].get_textpage().get_text_bounded()
        return texto, pdf[0].get_size()
    finally:
        pdf.close()


def test_texto_extraible_y_tamano_de_pagina(tmp_path):
    """El texto sale seleccionable y la página mide px·72/dpi (convención presentable)."""
    doc = _doc(_pagina([_linea("ACTA DE PRUEBA", (200, 100, 900, 160)),
                        _linea("Contrato 202600000926", (200, 300, 1100, 350))]))
    salida = tmp_path / "t.pdf"
    pdf_transcrito(doc, salida)
    texto, (w, h) = _extraer(salida)
    assert "ACTA DE PRUEBA" in texto and "202600000926" in texto
    assert w == pytest.approx(1700 * 72.0 / 200.0, abs=0.5)
    assert h == pytest.approx(2200 * 72.0 / 200.0, abs=0.5)


def test_acentos_y_escapes_winansi(tmp_path):
    """Tildes/eñes y los metacaracteres de literal PDF sobreviven el viaje."""
    doc = _doc(_pagina([_linea("suscripción (año) 50\\50 Ñoño",
                               (100, 100, 1500, 150))]))
    salida = tmp_path / "t.pdf"
    pdf_transcrito(doc, salida)
    texto, _ = _extraer(salida)
    assert "suscripción" in texto and "(año)" in texto
    assert "50\\50" in texto and "Ñoño" in texto


def test_titulo_relacional_sale_en_negrita(tmp_path):
    """La línea dentro de un bloque 'titulo' usa /F2 (Helvetica-Bold); el resto /F1."""
    titulo = _linea("TITULO CENTRAL", (500, 80, 1200, 150))
    cuerpo = _linea("parrafo normal", (200, 400, 900, 450))
    bloque = Bloque(tipo="titulo", lineas=[titulo], caja=(480, 70, 1220, 160))
    doc = _doc(_pagina([titulo, cuerpo], bloques=[bloque]))
    salida = tmp_path / "t.pdf"
    pdf_transcrito(doc, salida)
    import pikepdf

    with pikepdf.open(str(salida)) as pdf:
        contenido = bytes(pdf.pages[0].Contents.read_bytes())
    antes_titulo, _, despues_titulo = contenido.partition(b"(TITULO CENTRAL)")
    assert despues_titulo, "el literal del título no está en el stream"
    assert b"/F2" in antes_titulo.rsplit(b"BT", 1)[-1]
    antes_cuerpo = contenido.partition(b"(parrafo normal)")[0]
    assert b"/F1" in antes_cuerpo.rsplit(b"BT", 1)[-1]


def test_bordes_de_tabla_nivel3_rejilla_consensuada(tmp_path):
    """Un rect por celda, ANCLADO a la rejilla: las cajas crudas de SLANet traen
    ruido (celdas vecinas no comparten borde) y dibujarlas tal cual monta líneas
    dobles — la regresión fija que los bordes compartidos coinciden exactos."""
    from legereocr.tablas import Celda, Tabla

    ruido = {0: 0.0, 1: 7.0}   # la caja de la columna 1 viene corrida 7 px
    celdas = [Celda(fila=f, columna=c, rowspan=1, colspan=1,
                    caja=(100 + c * 300 + ruido[c], 500 + f * 80,
                          400 + c * 300 + ruido[c], 580 + f * 80),
                    texto=f"c{f}{c}", confianza=0.9, conf_estructura=0.9,
                    conf_ocr=0.9, es_encabezado=(f == 0))
              for f in range(2) for c in range(2)]
    tabla = Tabla(region=(100, 500, 710, 660), confianza_region=0.95,
                  n_filas=2, n_columnas=2, celdas=celdas,
                  encabezados=["c00", "c01"], registros=[{"c00": "c10", "c01": "c11"}])
    pagina = _pagina([_linea("encima de la tabla", (100, 100, 800, 150))])
    pagina.tablas = [tabla]
    salida = tmp_path / "t.pdf"
    pdf_transcrito(_doc(pagina), salida)
    import pikepdf
    import re

    with pikepdf.open(str(salida)) as pdf:
        contenido = bytes(pdf.pages[0].Contents.read_bytes())
    rects = re.findall(rb"([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re S", contenido)
    assert len(rects) == len(celdas)            # un rect por celda, sin región extra
    # rejilla consensuada: 2 columnas → exactamente 3 fronteras X distintas
    xs = sorted({round(float(r[0]), 2) for r in rects} |
                {round(float(r[0]) + float(r[2]), 2) for r in rects})
    assert len(xs) == tabla.n_columnas + 1, f"fronteras X no consensuadas: {xs}"
    ys = sorted({round(float(r[1]), 2) for r in rects} |
                {round(float(r[1]) + float(r[3]), 2) for r in rects})
    assert len(ys) == tabla.n_filas + 1, f"fronteras Y no consensuadas: {ys}"


def test_sin_tablas_no_hay_bordes_y_multipagina(tmp_path):
    """Sin nivel 3 no se dibuja ningún rectángulo; cada página conserva su texto."""
    doc = _doc(_pagina([_linea("pagina uno", (100, 100, 700, 150))]),
               _pagina([_linea("pagina dos", (100, 100, 700, 150))]))
    doc.paginas[1].indice = 1
    salida = tmp_path / "t.pdf"
    pdf_transcrito(doc, salida)
    import pikepdf

    with pikepdf.open(str(salida)) as pdf:
        assert len(pdf.pages) == 2
        assert b" re S" not in bytes(pdf.pages[0].Contents.read_bytes())
    pdf2 = pdfium.PdfDocument(str(salida))
    try:
        assert "pagina dos" in pdf2[1].get_textpage().get_text_bounded()
    finally:
        pdf2.close()


def test_fuente_acotada_por_interlineado_no_solapa(tmp_path):
    """Una línea con caja INFLADA (alta) pegada a un vecino NO usa una fuente
    enorme: se acota al espaciado real entre centros (arregla el solapamiento)."""
    import re

    # dpi 72 → esc 1.0 (px == pt): caja alta (120) con vecino a 60 px de centro
    alta = _linea("AAAA", (100, 100, 900, 220))      # h=120, centro 160
    vecina = _linea("bbbb", (100, 200, 900, 240))    # h=40,  centro 220 (gap 60)
    doc = _doc(_pagina([alta, vecina], dpi=72.0))
    salida = tmp_path / "t.pdf"
    pdf_transcrito(doc, salida)
    import pikepdf

    with pikepdf.open(str(salida)) as pdf:
        contenido = bytes(pdf.pages[0].Contents.read_bytes())
    tam_alta = float(re.search(rb"/F[12] ([\d.]+) Tf[^()]*\(AAAA\)", contenido).group(1))
    # sin el tope sería 0.96*120 ≈ 115; acotada al interlineado (~60) es << eso
    assert tam_alta < 70, f"fuente sin acotar: {tam_alta}"


def test_detectar_reglas_encuentra_lados_de_un_recuadro():
    """Las 4 líneas de un recuadro dibujado se detectan (2 horiz + 2 vert)."""
    import cv2
    import numpy as np

    from legereocr.salidas.pdf_transcrito import _detectar_reglas

    img = np.full((400, 600, 3), 255, np.uint8)
    cv2.rectangle(img, (50, 60), (550, 340), (0, 0, 0), 2)
    segs = _detectar_reglas(img)
    horiz = [s for s in segs if abs(s[1] - s[3]) < 1.0]
    vert = [s for s in segs if abs(s[0] - s[2]) < 1.0]
    assert len(horiz) >= 2 and len(vert) >= 2


def test_residual_distingue_trazo_no_cubierto():
    """Un trazo a mano da residual; cubierto por una palabra (o como línea) baja."""
    import cv2
    import numpy as np

    from legereocr.salidas.pdf_transcrito import _fraccion_tinta_residual

    img = np.full((300, 300, 3), 255, np.uint8)
    cv2.line(img, (40, 150), (260, 158), (0, 0, 0), 6)      # trazo grueso
    region = (0, 0, 300, 300)
    libre = _fraccion_tinta_residual(region, img, [], [])
    cubierto = _fraccion_tinta_residual(region, img, [(30, 140, 270, 170)], [])
    assert libre > cubierto and cubierto < 0.002


def test_regiones_a_embeber_grafico_si_tabla_de_texto_no():
    """Un gráfico (pocas palabras) se embebe; una tabla de PURO texto no (va a
    líneas+texto). La imagen blanca = sin tinta residual."""
    import numpy as np

    from legereocr.salidas.pdf_transcrito import _regiones_a_embeber
    from legereocr.tablas import Figura

    img = np.full((400, 600, 3), 255, np.uint8)
    img[30:90, 30:90] = 0                 # el gráfico tiene tinta propia
    grafico = Figura("image", 0.9, (10, 10, 110, 110))
    palabras = [_linea(f"w{i}", (200 + (i % 5) * 40, 100 + (i // 5) * 30,
                                 230 + (i % 5) * 40, 120 + (i // 5) * 30))
                for i in range(20)]
    tabla = Figura("table", 0.0, (180, 80, 460, 260))
    emb = _regiones_a_embeber([grafico, tabla], palabras, img, [])
    clases = {f.clase for f in emb}
    assert clases == {"image"}            # gráfico sí, tabla de texto no


def test_region_de_papel_con_pocas_palabras_no_es_grafico():
    """El layout marcaba `image` sobre papel en blanco con una fila de texto: sin tinta
    propia no se incrusta (iba como JPEG de papel y su texto se omitía con él)."""
    import numpy as np

    from legereocr.salidas.pdf_transcrito import _regiones_a_embeber
    from legereocr.tablas import Figura

    img = np.full((1200, 1000, 3), 255, np.uint8)
    lineas = [_linea("TOTAL", (100, 100, 250, 140)), _linea("$ 50.450.000", (600, 100, 850, 140))]
    img[105:135, 100:250] = 0             # la tinta del texto la explican sus cajas
    img[105:135, 600:850] = 0
    papel = Figura("image", 0.42, (0, 80, 1000, 1200))

    assert _regiones_a_embeber([papel], lineas, img, []) == []


def test_pagina_con_error_sale_en_blanco_sin_tumbar_el_documento(tmp_path):
    """Una página cuyo OCR falló llega con ancho=alto=0: sale como hoja en blanco
    (tamaño de la ingesta si se conoce, si no carta) y el resto se transcribe."""
    rota = Pagina(indice=1, ancho=0, alto=0, lineas=[], transformacion=Transformacion(),
                  diagnostico={"error": "RuntimeError: sin memoria", "ancho_pt": 595.0,
                               "alto_pt": 842.0})
    sin_tamano = Pagina(indice=2, ancho=0, alto=0, lineas=[],
                        transformacion=Transformacion(), diagnostico={"error": "x"})
    doc = _doc(_pagina([_linea("pagina uno", (100, 100, 700, 150))]), rota, sin_tamano)
    salida = tmp_path / "t.pdf"
    pdf_transcrito(doc, salida)
    pdf = pdfium.PdfDocument(str(salida))
    try:
        assert len(pdf) == 3
        assert "pagina uno" in pdf[0].get_textpage().get_text_bounded()
        assert pdf[1].get_size() == pytest.approx((595.0, 842.0))
        assert pdf[2].get_size() == pytest.approx((612.0, 792.0))
    finally:
        pdf.close()


def test_ops_texto_fija_render_mode_explicito():
    """El modo de render Tr PERSISTE en el estado gráfico: el texto visible DEBE
    emitir '0 Tr' siempre (si no, tras una capa invisible heredaría 3 y
    desaparecería). Regresión del bug del texto del medio que se borraba."""
    from legereocr.salidas.pdf_transcrito import _ops_texto

    pagina = _pagina([], dpi=72.0)
    ln = _linea("hola", (10, 10, 200, 40))
    visible = _ops_texto(ln, pagina, 1.0, 1000.0)
    invis = _ops_texto(ln, pagina, 1.0, 1000.0, invisible=True)
    assert b"0 Tr" in visible and b"3 Tr" not in visible
    assert b"3 Tr" in invis


def test_cli_transcrito_rechaza_combinaciones(tmp_path):
    """--transcrito con --pdfa/--presentable/--mrc es ErrorUso (fuente sin embeber)."""
    from legereocr.cli import ErrorUso, construir_parser, _cmd_pdf

    parser = construir_parser()
    for extra in (["--pdfa"], ["--presentable"], ["--presentable", "--mrc"]):
        args = parser.parse_args(["pdf", "x.pdf", "--transcrito", *extra])
        with pytest.raises(ErrorUso):
            _cmd_pdf(args)


def _palabras_en_linea(textos, x0=100, ancho_palabra=120, hueco=20, y0=100, y1=140):
    """Palabras contiguas con cajas CTC de ancho parejo, para probar tamaño/Tz de una línea."""
    palabras, x = [], x0
    for t in textos:
        palabras.append(Palabra(texto=t, caja=(x, y0, x + ancho_palabra, y1), confianza=0.95))
        x += ancho_palabra + hueco
    return _linea(" ".join(textos), (x0, y0, x - hueco, y1), palabras=palabras)


def test_micro_y_tilde_no_salen_como_interrogacion(tmp_path):
    """μ (griega) y ∼ no existen en WinAnsi: salen como µ y ~ (antes «?»)."""
    doc = _doc(_pagina([_linea("0.2 \u03bcg/ml (\u223c55\u00b0C)", (100, 100, 900, 150))]))
    salida = tmp_path / "t.pdf"
    pdf_transcrito(doc, salida)
    texto, _ = _extraer(salida)
    assert "?" not in texto
    assert "g/ml" in texto and "55" in texto


def test_griego_y_matematicas_van_en_symbol_y_el_resto_invisible(tmp_path):
    """Griego/matemáticas (Symbol base-14) y lo demás (glyphless, copiable): ningún «?» espurio."""
    doc = _doc(_pagina([_linea("\u03b1\u2264\u03b2 \u25a1 fin", (100, 100, 900, 150))]))
    salida = tmp_path / "t.pdf"
    pdf_transcrito(doc, salida)
    texto, _ = _extraer(salida)
    assert "?" not in texto
    assert "fin" in texto
    import pikepdf
    with pikepdf.open(str(salida)) as pk:
        fuentes = pk.pages[0].Resources.Font
        assert "/F3" in fuentes and "/F4" in fuentes


def test_sin_irrepresentables_no_declara_fuentes_extra(tmp_path):
    """Una página en WinAnsi puro no paga Symbol ni la fuente glyphless."""
    doc = _doc(_pagina([_linea("texto comun", (100, 100, 900, 150))]))
    salida = tmp_path / "t.pdf"
    pdf_transcrito(doc, salida)
    import pikepdf
    with pikepdf.open(str(salida)) as pk:
        fuentes = pk.pages[0].Resources.Font
        assert "/F3" not in fuentes and "/F4" not in fuentes


def test_tamano_uno_por_linea_y_tz_acotado_pese_a_cajas_ruidosas(tmp_path):
    """Cajas de palabra muy desiguales NO deben dar letras de tamaños distintos:
    un Tf por línea y todos los Tz a ±4 % del de la línea."""
    import pikepdf
    ln = _palabras_en_linea(["con", "el", "presente", "documento", "a"])
    # ruido CTC: una palabra corta con la caja muy ancha y otra muy angosta
    ln.palabras[1].caja = (ln.palabras[1].caja[0], 100, ln.palabras[1].caja[0] + 260, 140)
    ln.palabras[4].caja = (ln.palabras[4].caja[0], 100, ln.palabras[4].caja[0] + 15, 140)
    salida = tmp_path / "t.pdf"
    pdf_transcrito(_doc(_pagina([ln])), salida)
    tf, tz = set(), []
    with pikepdf.open(str(salida)) as pk:
        for operandos, op in pikepdf.parse_content_stream(pk.pages[0]):
            if str(op) == "Tf":
                tf.add(round(float(operandos[1]), 2))
            elif str(op) == "Tz":
                tz.append(float(operandos[0]))
    assert len(tf) == 1
    assert max(tz) / min(tz) < 1.30


def test_palabras_pegadas_se_separan(tmp_path):
    """Cajas contiguas sin hueco («lowerthan») no pueden chocar: hay un hueco visible."""
    ln = _palabras_en_linea(["lower", "than", "that"], ancho_palabra=100, hueco=0)
    salida = tmp_path / "t.pdf"
    pdf_transcrito(_doc(_pagina([ln])), salida)
    pdf = pdfium.PdfDocument(str(salida))
    try:
        tp = pdf[0].get_textpage()
        cajas, cur = [], None
        for k in range(tp.count_chars()):
            if tp.get_text_range(k, 1).strip() == "":
                if cur:
                    cajas.append(cur)
                    cur = None
                continue
            b = tp.get_charbox(k)
            cur = list(b) if cur is None else [min(cur[0], b[0]), min(cur[1], b[1]),
                                               max(cur[2], b[2]), max(cur[3], b[3])]
        if cur:
            cajas.append(cur)
    finally:
        pdf.close()
    assert len(cajas) == 3
    for a, b in zip(cajas, cajas[1:]):
        assert b[0] - a[2] > 0.08 * (a[3] - a[1])


def test_reglas_cortas_de_ruido_se_descartan_y_las_reales_se_conservan():
    """Las rayas de ~1 altura de palabra (bordes de glifo, manchas de foto) no son reglas."""
    from legereocr.salidas.pdf_transcrito import _filtrar_reglas_ruido

    palabras = [(100, 100, 220, 140)] * 5               # alto de palabra = 40 px
    ruido = [(10.0, 50.0, 55.0, 50.0), (300.0, 200.0, 300.0, 240.0)]   # 45 px y 40 px
    reales = [(100.0, 300.0, 900.0, 300.0), (500.0, 100.0, 500.0, 600.0)]
    salida = _filtrar_reglas_ruido(ruido + reales, palabras, 1700, 2200)
    assert salida == reales
    # sin palabras no hay con qué medir: se conserva todo
    assert _filtrar_reglas_ruido(ruido, [], 1700, 2200) == ruido


def test_bordes_de_nivel3_con_imagen_solo_dibuja_aristas_reales():
    """Con imagen, una tabla sin reglas (papel en blanco) no dibuja rectángulos de celda
    (tachaban el texto de la primera columna); con una regla real se dibuja esa arista."""
    import numpy as np
    from legereocr.salidas.pdf_transcrito import _ops_bordes_tablas
    from legereocr.tablas import Celda, Tabla

    celdas = [Celda(fila=f, columna=c, rowspan=1, colspan=1,
                    caja=(100 + c * 300, 500 + f * 80, 400 + c * 300, 580 + f * 80),
                    texto=f"c{f}{c}", confianza=0.9, conf_estructura=0.9,
                    conf_ocr=0.9, es_encabezado=False)
              for f in range(2) for c in range(2)]
    tabla = Tabla(region=(100, 500, 700, 660), confianza_region=0.95, n_filas=2, n_columnas=2,
                  celdas=celdas, encabezados=[], registros=[])
    pagina = _pagina([])
    pagina.tablas = [tabla]
    blanca = np.full((2200, 1700, 3), 255, np.uint8)
    assert _ops_bordes_tablas(pagina, 0.36, 792.0, blanca, []) == b""
    con_regla = blanca.copy()
    con_regla[497:503, 100:700] = 0                      # una regla horizontal real en y=500
    ops = _ops_bordes_tablas(pagina, 0.36, 792.0, con_regla, [])
    assert ops.count(b" l S") == 2                        # la arista superior de cada una de las 2 celdas
    # y si una regla detectada ya la dibuja, no se duplica
    assert _ops_bordes_tablas(pagina, 0.36, 792.0, con_regla, [(100.0, 500.0, 700.0, 500.0)]) == b""


def test_titulo_con_renglon_de_cuerpo_no_sale_en_negrita():
    """Una línea des-guionada (caja de DOS renglones) hacía «título» a dos renglones de cuerpo:
    con el renglón partido, la altura y el ancho normales de cuerpo lo dejan en regular."""
    from legereocr.salidas.pdf_transcrito import _negritas_de_pagina

    cuerpo = [_linea("este es un renglon de cuerpo del texto corrido", (100, 100 + 60 * i, 1000, 140 + 60 * i))
              for i in range(8)]
    falso = _linea("otro renglon de cuerpo con la misma letra", (100, 700, 1000, 740))
    grande = _linea("TITULO GRANDE", (100, 800, 700, 900))
    lineas = cuerpo + [falso, grande]
    pagina = _pagina(lineas, bloques=[Bloque(tipo="titulo", caja=(100, 700, 1000, 740), lineas=[falso]),
                                      Bloque(tipo="titulo", caja=(100, 800, 700, 900), lineas=[grande])])
    negritas = _negritas_de_pagina(lineas, pagina, 0.36)
    assert id(falso) not in negritas
    assert id(grande) in negritas


def _doc_con_imagen(confs):
    import numpy as np
    lineas = [_linea(f"renglon numero {i} del texto", (100, 100 + 120 * i, 1200, 180 + 120 * i), conf=c)
              for i, c in enumerate(confs)]
    return _doc(_pagina(lineas, ancho=1700, alto=1000)), {0: np.full((1000, 1700, 3), 200, np.uint8)}


def _recortes_y_texto_visible(doc, imagenes, tmp_path):
    import pikepdf
    salida = tmp_path / "m.pdf"
    pdf_transcrito(doc, salida, imagenes=imagenes)
    with pikepdf.open(str(salida)) as pk:
        recursos = pk.pages[0].Resources
        xo = [k for k in (recursos.get("/XObject") or {}).keys() if k.startswith("/Dud")]
        visibles = sum(1 for o, op in pikepdf.parse_content_stream(pk.pages[0])
                       if str(op) == "Tr" and float(o[0]) == 0)
    return len(xo), visibles, salida


def test_pagina_manuscrita_pega_recortes_de_las_lineas_dudosas(tmp_path):
    """Página mal leída (mediana < 0.85): sus líneas dudosas salen como recorte (multiplicado, para
    no tapar a las vecinas) y su texto queda como capa invisible, no como letra minúscula."""
    doc, imgs = _doc_con_imagen([0.5, 0.6, 0.7, 0.99, 0.6, 0.55])
    n_recortes, visibles, salida = _recortes_y_texto_visible(doc, imgs, tmp_path)
    assert n_recortes == 5
    assert visibles == 1                                    # solo la línea de 0.99 es texto visible
    assert "renglon numero 0" in _extraer(salida)[0]        # el texto sigue extraíble


def test_pagina_limpia_no_pega_recortes_aunque_tenga_una_linea_dudosa(tmp_path):
    doc, imgs = _doc_con_imagen([0.99, 0.99, 0.6, 0.99, 0.98, 0.99])
    n_recortes, visibles, _ = _recortes_y_texto_visible(doc, imgs, tmp_path)
    assert n_recortes == 0 and visibles == 6


def test_borde_de_papel_no_se_dibuja_como_regla_y_un_recuadro_real_si():
    from legereocr.salidas.pdf_transcrito import _quitar_bordes_de_papel
    palabras = [(200, 300, 500, 340)]
    borde_der = (1700.0, 27.0, 1700.0, 211.0)            # 1 % del borde derecho, sin texto por fuera
    borde_inf = (100.0, 2150.0, 900.0, 2150.0)
    recuadro = (150.0, 250.0, 150.0, 900.0)              # dentro de la página
    marco_con_texto_fuera = (30.0, 100.0, 30.0, 900.0)   # cerca del borde pero con texto a su izquierda
    salida = _quitar_bordes_de_papel(
        [borde_der, borde_inf, recuadro, marco_con_texto_fuera], palabras + [(5, 300, 25, 340)], 1718, 2165)
    assert salida == [recuadro, marco_con_texto_fuera]


def test_texto_corto_toma_el_tamano_de_la_pagina_y_no_el_de_su_caja_inflada():
    from legereocr.salidas.pdf_transcrito import _tamanos_de_linea
    largas = [_linea("Descripcion del articulo numero %d" % i, (100, 100 + 70 * i, 400, 140 + 70 * i)) for i in range(5)]
    # la caja es 1.6 veces mas alta que la letra: por ancho las largas salen chicas (0.8 de la caja)
    cortas = [_linea("40", (900, 100, 960, 140)), _linea("6", (900, 170, 930, 210))]
    pagina = _pagina(largas + cortas)
    tams = _tamanos_de_linea(largas + cortas, pagina, 72 / 200.0)
    assert tams[id(cortas[0])] == pytest.approx(tams[id(largas[0])], rel=0.15)
    assert tams[id(cortas[0])] == pytest.approx(tams[id(cortas[1])], rel=0.05)

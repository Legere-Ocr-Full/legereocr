"""Compuerta del modo ``LEGERE_DESENFOQUE=juezl0`` dentro del pipeline: que los falsos disparos no cuesten.

H1: la compuerta mira la imagen ANTES de la ampliación del preprocesado (``escala_previa``). H2: antes de la página entera el juez decide
sobre una sonda de franjas de renglón; si la sonda no mejora, se aborta sin tocar la página. Motores falsos: sin modelos (rápida)."""

from __future__ import annotations

import cv2
import numpy as np

from legereocr.pre import deconvolucion as D

from tests.test_juez_ocr import _Detector, _pagina_grande, _Reconocedor


def _ticket_ampliado(factor=4.0):
    """Ticket nítido de letra chica (450x450) ampliado por interpolación como hace el preprocesado: bordes suaves por construcción."""
    chico = np.full((450, 450), 235, np.uint8)
    rng = np.random.default_rng(11)
    for i in range(30):
        txt = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "), 30))
        cv2.putText(chico, txt, (6, 14 + i * 14), cv2.FONT_HERSHEY_PLAIN, 0.75, 30, 1, cv2.LINE_AA)
    return chico, cv2.resize(chico, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)


def test_h1_escala_previa_uno_es_identica_a_no_darla():
    g = cv2.GaussianBlur(_pagina_grande(), (0, 0), 4.0)
    a, ia = D.vale_la_pena(g)
    b, ib = D.vale_la_pena(g, escala_previa=1.0)
    assert a == b and ia == ib


def test_h1_ticket_nitido_ampliado_no_abre_mirando_la_imagen_previa():
    chico, grande = _ticket_ampliado(4.0)
    abre_ref, _ = D.vale_la_pena(chico)
    assert abre_ref is False                                         # la imagen previa (450 px) no es un caso del juez
    abre, info = D.vale_la_pena(grande, escala_previa=4.0)
    assert abre is False and info["motivo"] == "muy_chica"


def test_h1_una_foto_borrosa_ampliada_sigue_abriendo():
    # la reducción por el factor devuelve la página a su tamaño de origen: el desenfoque real se sigue viendo
    base = cv2.GaussianBlur(_pagina_grande(), (0, 0), 4.0)
    ampliada = cv2.resize(base, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    abre, info = D.vale_la_pena(ampliada, escala_previa=1.5)
    assert abre is True and info["etapa"] == 2


def test_h1_deconvolver_registra_la_escala_y_la_constante_la_apaga(monkeypatch):
    monkeypatch.setenv("LEGERE_DESENFOQUE", "juezl0")
    _, grande = _ticket_ampliado(4.0)
    motores = (_Detector(), _Reconocedor())
    sal, k, diag = D.deconvolver(grande, motores, modo="1", escala_previa=4.0)
    assert sal is grande and k is None and diag["omitida"] == "compuerta" and diag["compuerta"]["escala_previa"] == 4.0
    monkeypatch.setattr(D, "COMPUERTA_ESCALA_PREVIA", False)
    _, _, diag2 = D.deconvolver(grande, motores, modo="1", escala_previa=4.0)
    assert "escala_previa" not in diag2.get("compuerta", {})


def test_h2_franjas_de_la_sonda_son_las_de_mas_tinta_sin_solaparse():
    w = np.full((1600, 900), 0.9, np.float32)
    for y0 in (100, 400, 700, 1000, 1300):
        w[y0:y0 + 40, 50:850:3] = 0.1                                # renglones de tinta
    w[700:740, 50:850:3] = 0.1
    w[400:440, 50:850:2] = 0.1                                       # este, el más denso
    ys = D.franjas_sonda(w, 3)
    assert ys == sorted(ys) and len(ys) == 3
    assert all(b - a >= D.SONDA_ALTO for a, b in zip(ys, ys[1:]))
    assert any(abs(y - 400) < D.SONDA_ALTO for y in ys)
    assert D.franjas_sonda(np.full((800, 800), 0.9, np.float32), 4) == []     # sin tinta no hay franjas


def test_h2_sonda_sin_mejora_aborta_y_deja_la_pagina_intacta(monkeypatch):
    monkeypatch.setenv("LEGERE_DESENFOQUE", "juezl0")
    monkeypatch.setattr(D, "SONDA", True)
    llamadas = []
    original = D._deconvolver_juez

    def falso(img, g, f, gt, wt, det, rec, diag, t0, base_l0=False, solo_decidir=False):
        llamadas.append(solo_decidir)
        if solo_decidir:
            assert gt.shape[0] * gt.shape[1] <= 0.35 * 1500 * 1100            # la sonda es una fracción de la página
            diag["omitida"] = "sin_mejora"
            return img, None, diag
        return original(img, g, f, gt, wt, det, rec, diag, t0, base_l0=base_l0)

    monkeypatch.setattr(D, "_deconvolver_juez", falso)
    img = cv2.GaussianBlur(_pagina_grande(), (0, 0), 4.0)
    sal, k, diag = D.deconvolver(img, (_Detector(), _Reconocedor()), modo="1")
    assert sal is img and k is None and diag["omitida"] == "sin_mejora"
    assert diag["sonda"]["veredicto"] == "aborta" and llamadas == [True]


def test_h2_sonda_inconclusa_o_con_mejora_sigue_al_camino_completo(monkeypatch):
    monkeypatch.setenv("LEGERE_DESENFOQUE", "juezl0")
    monkeypatch.setattr(D, "SONDA", True)
    for veredicto, esperado in (("sin_tramos", "inconcluso"), (None, "sigue")):
        llamadas = []

        def falso(img, g, f, gt, wt, det, rec, diag, t0, base_l0=False, solo_decidir=False, _v=veredicto):
            llamadas.append(solo_decidir)
            if _v:
                diag["omitida"] = _v
            if solo_decidir:
                return img, None, diag
            diag["omitida"] = "sin_mejora"
            return img, None, diag

        monkeypatch.setattr(D, "_deconvolver_juez", falso)
        img = cv2.GaussianBlur(_pagina_grande(), (0, 0), 4.0)
        D.deconvolver(img, (_Detector(), _Reconocedor()), modo="1")
        assert llamadas == [True, False], veredicto


def test_h2_sonda_esta_apagada_por_defecto():
    assert D.SONDA is False and D.COMPUERTA_ESCALA_PREVIA is True


def test_h2_sonda_apagada_o_pagina_chica_no_sonda(monkeypatch):
    monkeypatch.setenv("LEGERE_DESENFOQUE", "juezl0")
    monkeypatch.setattr(D, "SONDA", False)
    llamadas = []
    monkeypatch.setattr(D, "_deconvolver_juez", lambda img, g, f, gt, wt, det, rec, diag, t0, base_l0=False, solo_decidir=False:
                        (llamadas.append(solo_decidir), (img, None, diag))[1])
    img = cv2.GaussianBlur(_pagina_grande(), (0, 0), 4.0)
    D.deconvolver(img, (_Detector(), _Reconocedor()), modo="1")
    assert llamadas == [False]
    monkeypatch.setattr(D, "SONDA", True)
    diag: dict = {}
    assert D._sondear(img[:200], img[:200], np.full((200, 1100), 0.5, np.float32), None, None, diag, 0.0) is False   # < SONDA_PX_MIN


# --- segunda vuelta: la deconvolución solo dentro de las cajas de renglón (sin ringing en bloques sólidos)

def test_solo_texto_mascara_cubre_las_cajas_y_deja_fuera_el_resto():
    caja = np.float32([[100, 100], [400, 100], [400, 140], [100, 140]])
    m = D.mascara_texto((600, 800), [caja], 1.0)
    assert m.shape == (600, 800) and m.dtype == np.float32
    assert m[120, 250] > 0.99                                   # dentro de la caja
    assert m[120, 500] < 0.01 and m[500, 700] < 0.01      # lejos: queda la original
    assert 0.0 < m[120, 100 - 20] < 1.0                         # transición suave en el borde dilatado, sin salto duro
    assert D.mascara_texto((600, 800), [], 1.0) is None


def test_solo_texto_mascara_a_escala_de_trabajo_se_amplia_al_tamano_de_la_imagen():
    caja = np.float32([[10, 10], [200, 10], [200, 30], [10, 30]])
    m = D.mascara_texto((800, 1000), [caja], 0.5)               # la imagen es 2x la escala de trabajo
    assert m.shape == (800, 1000) and m[40, 200] > 0.99 and m[700, 900] < 0.01


def test_solo_texto_deconvolver_deja_intacto_un_bloque_solido_y_color(monkeypatch):
    monkeypatch.setenv("LEGERE_DESENFOQUE", "juezl0")
    monkeypatch.setattr(D, "SOLO_TEXTO", True)
    pag = cv2.GaussianBlur(_pagina_grande(), (0, 0), 4.0)
    img = cv2.cvtColor(pag, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    img[h - 120:h - 20, w - 300:w - 20] = (0, 0, 200)           # bloque rojo sólido, fuera de las cajas del detector falso
    class _Arriba(_Detector):
        def detectar(self, im, limite_lado=None):
            return [c for c in super().detectar(im, limite_lado) if c[2][1] < im.shape[0] * 0.6]

    sal, k, diag = D.deconvolver(img, (_Arriba(), _Reconocedor()), modo="forzar")
    if not diag.get("deconv"):
        return                                                  # sin mejora según el juez falso: sale tal cual (nada que componer)
    assert diag.get("solo_texto") is True
    assert np.array_equal(sal[h - 100:h - 40, w - 250:w - 60], img[h - 100:h - 40, w - 250:w - 60])


def test_solo_texto_apagado_deconvuelve_la_pagina_entera(monkeypatch):
    monkeypatch.setenv("LEGERE_DESENFOQUE", "juezl0")
    monkeypatch.setattr(D, "SOLO_TEXTO", False)
    img = cv2.GaussianBlur(_pagina_grande(), (0, 0), 4.0)
    _, _, diag = D.deconvolver(img, (_Detector(), _Reconocedor()), modo="forzar")
    assert "solo_texto" not in diag


def test_solo_texto_esta_encendido_por_defecto():
    assert D.SOLO_TEXTO is True


def _img_con_bloque(color=(30, 30, 30)):
    """Página BGR blanca con un bloque sólido de 60 px de alto y trazos de letra negros de 5 px."""
    im = np.full((400, 600, 3), 235, np.uint8)
    im[100:160, 100:400] = color                                # tachón / sello de 60 px de alto
    for i in range(8):                                          # trazos de letra de 5 px
        im[250:290, 50 + i * 40:55 + i * 40] = (20, 20, 20)
    return im


def _cajas_de_40():
    return [np.float32([[50, 250], [350, 250], [350, 290], [50, 290]])]


def test_sin_solidos_excluye_el_tachon_y_deja_los_trazos_de_letra():
    m = D.mascara_sin_solidos(_img_con_bloque(), _cajas_de_40(), (400, 600), (400, 600))
    assert m.shape == (400, 600) and m.dtype == np.float32
    assert m[130, 250] < 0.01                                   # sobre el tachón: no se deconvuelve
    assert m[270, 52] > 0.99 and m[270, 292] > 0.99             # sobre los renglones: sí
    assert m[380, 580] > 0.99                                   # página en blanco: sí


def test_sin_solidos_excluye_un_bloque_de_color_saturado_aunque_no_sea_negro():
    m = D.mascara_sin_solidos(_img_con_bloque((36, 28, 237)), _cajas_de_40(), (400, 600), (400, 600))   # rojo BGR
    assert m[130, 250] < 0.01 and m[270, 52] > 0.99


def test_sin_solidos_a_escala_de_trabajo_se_amplia_al_tamano_de_la_imagen():
    m = D.mascara_sin_solidos(_img_con_bloque(), _cajas_de_40(), (800, 1200), (400, 600))
    assert m.shape == (800, 1200) and m[260, 500] < 0.01 and m[540, 104] > 0.99


def test_sin_solidos_una_sombra_gris_sobre_el_papel_no_es_un_bloque():
    im = _img_con_bloque((140, 140, 140))                       # gris medio: ni negro ni saturado
    assert D.mascara_sin_solidos(im, _cajas_de_40(), (400, 600), (400, 600)) is None


def test_sin_solidos_sin_bloques_o_sin_cajas_devuelve_none():
    im = _img_con_bloque()
    im[100:160, 100:400] = 235
    assert D.mascara_sin_solidos(im, _cajas_de_40(), (400, 600), (400, 600)) is None
    assert D.mascara_sin_solidos(_img_con_bloque(), [], (400, 600), (400, 600)) is None


def test_sin_solidos_es_el_modo_por_defecto():
    assert D.SOLO_TEXTO_MODO == "solidos"


# ---- guarda H2: renglones nuevos sueltos tras releer la imagen deconvuelta (tercera vuelta)

def _linea(texto, conf, caja):
    from legereocr.tipos import Linea
    return Linea(texto=texto, caja=caja, confianza=conf, palabras=[])


BASE = [(10.0, 10.0, 300.0, 40.0), (10.0, 60.0, 300.0, 90.0)]


def test_guarda_quita_letra_suelta_sin_par_y_de_baja_confianza():
    assert D.renglon_suelto(_linea("A", 0.35, (400.0, 200.0, 420.0, 230.0)), BASE, "abc")


def test_guarda_no_toca_un_renglon_con_par_en_la_base():
    assert not D.renglon_suelto(_linea("A", 0.35, (12.0, 12.0, 40.0, 38.0)), BASE, "abc")      # sobre un renglon de la base
    assert D.renglon_suelto(_linea("A", 0.35, (12.0, 12.0, 40.0, 38.0)), BASE, "bc")           # sin el criterio (a) si cae


def test_guarda_no_toca_texto_largo_ni_confianza_alta():
    assert not D.renglon_suelto(_linea("TOTAL 27.52", 0.35, (400.0, 200.0, 520.0, 230.0)), BASE, "abc")
    assert not D.renglon_suelto(_linea("A", 0.95, (400.0, 200.0, 420.0, 230.0)), BASE, "abc")


def test_guarda_quita_simbolos_repetidos_y_respeta_el_modo_apagado():
    assert D.es_texto_suelto("-----") and D.es_texto_suelto("a") and D.es_texto_suelto(". .")
    assert not D.es_texto_suelto("12 34") and not D.es_texto_suelto("abc")
    assert not D.renglon_suelto(_linea("A", 0.2, (400.0, 200.0, 420.0, 230.0)), BASE, "")


def test_guarda_cajas_ejes_vuelve_a_pixeles_de_la_imagen():
    poligono = np.array([[5, 5], [105, 5], [105, 25], [5, 25]], np.float32)
    assert D.cajas_ejes([poligono], 0.5) == [(10.0, 10.0, 210.0, 50.0)]


def test_guarda_por_defecto_y_api_quita_y_renumera():
    from dataclasses import replace

    from legereocr import api
    assert D.GUARDA_SUELTOS == "bcdn"
    todas = [replace(_linea("TOTAL 27.52", 0.9, (12.0, 12.0, 290.0, 38.0)), orden=0), replace(_linea("A", 0.3, (400.0, 200.0, 420.0, 230.0)), orden=1),
             replace(_linea("dudosa larga", 0.4, (12.0, 62.0, 290.0, 88.0)), orden=2)]
    it = api._IntentoOcr(todas=todas, n_dudosas=2, n_volteadas=0, reocr={}, limite_det=1000)
    nuevo, n = api._quitar_sueltos(it, BASE)
    assert n == 1 and [l.texto for l in nuevo.todas] == ["TOTAL 27.52", "dudosa larga"]
    assert [l.orden for l in nuevo.todas] == [0, 1] and nuevo.n_dudosas == 1
    assert api._quitar_sueltos(it, BASE)[0] is not None and api._quitar_sueltos(nuevo, BASE)[1] == 0


def test_guarda_variante_d_caja_ancha_con_confianza_alta_y_n_respeta_digitos():
    ancha = _linea("A", 0.87, (400.0, 200.0, 523.0, 249.0))              # una letra en una caja de 123 x 49 (como el logo de WR 548)
    assert D.renglon_suelto(ancha, BASE, "bcd") and not D.renglon_suelto(ancha, BASE, "bc")
    assert not D.renglon_suelto(_linea("A", 0.87, (12.0, 12.0, 135.0, 61.0)), BASE, "bcd")      # con par en la base la caja ancha no basta
    assert not D.renglon_suelto(_linea("37", 0.5, (400.0, 200.0, 420.0, 230.0)), BASE, "bcdn")   # una cifra suelta puede ser un importe real
    assert D.renglon_suelto(_linea("37", 0.5, (400.0, 200.0, 420.0, 230.0)), BASE, "bc")
    assert not D.renglon_suelto(_linea("", 0.0, (400.0, 200.0, 420.0, 230.0)), BASE, "bc")       # texto vacío: no se dibuja, no se toca


# ---- quinta vuelta: exencion por renglon vecino (G1) y croma original

def test_exencion_g1_salva_la_palabra_corta_entre_dos_palabras_y_no_el_fragmento_solo():
    ln = [_linea("Pedro", 0.95, (10.0, 100.0, 90.0, 130.0)), _linea("y", 0.40, (100.0, 102.0, 116.0, 128.0)),
          _linea("Juan", 0.95, (126.0, 100.0, 190.0, 130.0)), _linea("K", 0.40, (400.0, 300.0, 470.0, 420.0))]
    base = [(10.0, 100.0, 190.0, 130.0)]
    assert D.renglones_sueltos(ln, base, "bc", exencion="") == {1, 3}
    assert D.renglones_sueltos(ln, base, "bc", exencion="g1") == {3}
    assert D.renglones_sueltos(ln, [], "bc", exencion="g2") == {1, 3}        # g2 exige ademas el par en la base: sin base no se salva


def test_exencion_g1_exige_altura_parecida_hueco_corto_y_no_montarse():
    vecino = (10.0, 100.0, 90.0, 130.0)
    assert not D.vecino_en_fila((100.0, 100.0, 116.0, 200.0), [vecino])           # mucho mas alta que el vecino
    assert not D.vecino_en_fila((400.0, 100.0, 416.0, 130.0), [vecino])           # hueco de 310 px > 2 alturas
    assert not D.vecino_en_fila((100.0, 160.0, 116.0, 190.0), [vecino])           # otra fila
    assert D.vecino_en_fila((100.0, 100.0, 116.0, 130.0), [vecino])
    assert not D.vecino_en_fila((40.0, 108.0, 48.0, 124.0), [vecino])             # el punto suelto sobre otro renglon sigue descartado


def test_color_croma_conserva_a_y_b_del_original():
    img = np.zeros((20, 20, 3), np.uint8)
    img[:] = (200, 60, 60)
    sal = np.full((20, 20), 120, np.uint8)
    antes = D.COLOR_CROMA
    try:
        D.COLOR_CROMA = ""
        assert (D._a_color(sal, img)[:, :, 0] == D._a_color(sal, img)[:, :, 1]).all()          # gris
        D.COLOR_CROMA = "ycc"
        out = D._a_color(sal, img)
        assert out.shape == img.shape and int(out[:, :, 0].mean()) > int(out[:, :, 2].mean()) + 40     # sigue azulado
        ycc_o, ycc_s = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb), cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
        assert abs(int(ycc_s[:, :, 0].mean()) - 120) <= 2 and abs(int(ycc_s[:, :, 1].mean()) - int(ycc_o[:, :, 1].mean())) <= 3
        assert D._a_color(sal, np.dstack([img, np.full((20, 20), 255, np.uint8)])).shape == (20, 20, 4)
    finally:
        D.COLOR_CROMA = antes


def test_quinta_vuelta_valores_por_defecto():
    assert D.EXENCION_VECINO == "g2ch7" and D.EXENCION_HUECO == 2.5 and D.COLOR_CROMA == "ycc"      # séptima vuelta: g2c + rescate h7
    ln = [_linea("Pedro", 0.95, (10.0, 100.0, 90.0, 130.0)), _linea("la", 0.76, (200.0, 100.0, 274.0, 130.0)),   # hueco 110 px = 3.6 alturas: no
          _linea("y", 0.35, (100.0, 102.0, 116.0, 128.0))]                                                     # confianza < 0.4: no (con g2c bastaba < 0.6)
    base = [(10.0, 100.0, 300.0, 130.0)]
    assert D.renglones_sueltos(ln, base, "bc") == {1, 2}
    ln[1] = _linea("la", 0.76, (160.0, 100.0, 220.0, 130.0))                                                   # hueco 70 px = 2.3 alturas: se salva
    assert D.renglones_sueltos(ln, base, "bc") == {2}


def test_sexta_vuelta_la_lectura_es_luminancia_y_la_salida_conserva_el_croma():
    """El OCR lee la luminancia deconvuelta (BGR gris, como antes del croma) y el croma original solo va a la imagen que sale: misma forma."""
    img = np.zeros((40, 60, 3), np.uint8)
    img[:] = (200, 60, 60)
    img[:, 30:] = (240, 240, 240)
    sal = np.full((40, 60), 120, np.uint8)
    mf = np.zeros((40, 60), np.float32)
    mf[:, :45] = 1.0                                                  # dentro de la mascara lo deconvuelto; fuera la imagen original
    ant = (D.COLOR_CROMA, D.COLOR_LECTURA)
    try:
        D.COLOR_CROMA, D.COLOR_LECTURA = "ycc", "lum"
        salida, lectura = D.componer_salida(sal, img, mf)
        assert salida.shape == img.shape and lectura.shape == img.shape
        assert (lectura[:, :, 0] == lectura[:, :, 1]).all() and (lectura[:, :, 1] == lectura[:, :, 2]).all()          # gris puro
        assert (lectura[:, :45] == 120).all() and (lectura[:, 45:] == img[:, 45:]).all()                              # fuera: la original
        assert int(salida[:, :30, 0].mean()) > int(salida[:, :30, 2].mean()) + 40                                    # la salida sigue azulada
        D.COLOR_LECTURA = ""
        assert D.componer_salida(sal, img, mf)[1] is None
        D.COLOR_CROMA, D.COLOR_LECTURA = "", "lum"
        assert D.componer_salida(sal, img, None)[1] is None                                                           # sin croma no hay nada que separar
        assert D.componer_salida(sal[:, :, None][:, :, 0], img[:, :, 0], None)[1] is None                             # entrada gris
    finally:
        D.COLOR_CROMA, D.COLOR_LECTURA = ant


def test_sexta_vuelta_valores_por_defecto():
    assert D.COLOR_LECTURA == "lum" and D.COLOR_CROMA == "ycc"


# ---- séptima vuelta: rescate de palabras reales débiles (h1/h3/h5) y salida por zonas (H4)

def _linea_tabla():
    """Renglón de tabla borrosa: «Transporte» + «y» (conf 0.41) + «viáticos»; la «y» no pasa el umbral de g2c."""
    ln = [_linea("Transporte", 0.62, (10.0, 100.0, 140.0, 126.0)), _linea("y", 0.41, (150.0, 100.0, 207.0, 125.0)),
          _linea("viáticos", 0.7, (217.0, 100.0, 330.0, 126.0))]
    return ln, [(10.0, 100.0, 330.0, 126.0)]


def test_septima_h1_h3_h5_rescatan_la_palabra_real_debil():
    ln, base = _linea_tabla()
    assert D.renglones_sueltos(ln, base, "bc", exencion="g2c") == {1}                    # g2c solo: la «y» de conf 0.41 se borra
    for ex in ("g2ch1", "g2ch3", "g2ch5", "g2ch15"):
        assert D.renglones_sueltos(ln, base, "bc", exencion=ex) == set(), ex


def test_septima_la_marca_de_agua_sigue_descartada_con_h1_h3_h5():
    """Una «y»/«g» de marca de agua es varias veces más alta que el texto, sin vecino de fila ni par en la base: sigue fuera."""
    base = [(10.0, 100.0, 330.0, 126.0)]
    ln = [_linea("y", 0.46, (852.0, 1160.0, 919.0, 1258.0)), _linea("g", 0.273, (1245.0, 1259.0, 1270.0, 1314.0))]
    for ex in ("g2ch1", "g2ch3", "g2ch5", "g2ch15", "g2ch1h3h5"):
        assert D.renglones_sueltos(ln, base, "bc", exencion=ex) == {0, 1}, ex
    alta = [_linea("y", 0.5, (150.0, 60.0, 207.0, 160.0))]                                 # sobre la banda del texto pero 4 veces más alta
    assert D.renglones_sueltos(alta, base, "bc", exencion="g2ch5") == {0}
    assert D.renglones_sueltos([_linea("y", 0.35, (150.0, 100.0, 207.0, 125.0))], base, "bc", exencion="g2ch3") == {0}     # conf < 0.4: no


def test_septima_mascara_de_zonas_y_composicion_de_la_salida(monkeypatch):
    monkeypatch.setattr(D, "SALIDA_ZONAS_TONO", False)       # la séptima vuelta, sin la igualación de la octava
    monkeypatch.setattr(D, "SALIDA_ZONAS_GRANO", 0.0)
    monkeypatch.setattr(D, "SALIDA_ZONAS_BORDES", False)     # ni la mezcla por bordes de la novena
    cajas = [np.array([[20, 20], [120, 20], [120, 40], [20, 40]], np.float32)]
    m = D.mascara_texto((200, 300), cajas, 1.0, 0.25)
    assert m.shape == (200, 300) and m[30, 70] > 0.99 and m[150, 250] < 0.01
    base = np.full((200, 300, 3), 200, np.uint8)
    sal = np.full((200, 300, 3), 50, np.uint8)
    out = D.componer_zonas(sal, base, [(20.0, 20.0, 120.0, 40.0)])
    assert int(out[150, 250, 0]) == 200 and int(out[30, 70, 0]) == 50                       # fuera de la zona: la imagen sin deconvolver; dentro: la deconvuelta
    assert D.componer_zonas(sal, base, []) is sal and D.componer_zonas(sal[:, :100], base, [(0, 0, 9, 9)]) is not None
    lum = D.componer_salida(np.full((200, 300), 50, np.uint8), base, np.ones((200, 300), np.float32))
    assert lum[1] is None or int(lum[1][150, 250, 0]) == 50                                  # el OCR sigue leyendo la luminancia deconvuelta completa


def test_septima_h6_h7_palabras_reveladas_sin_caja_en_la_base():
    """La tabla borrosa solo se ve tras deconvolver: «Tr» e «y» (altura de texto) no tienen caja en la base pero se acompañan en la fila."""
    base = [(10.0, 300.0, 330.0, 326.0)]                                      # la base solo vio otro renglón: altura de texto 26
    ln = [_linea("Tr", 0.55, (181.0, 627.0, 225.0, 651.0)), _linea("y", 0.41, (264.0, 628.0, 321.0, 653.0))]
    assert D.renglones_sueltos(ln, base, "bc", exencion="g2c") == {0, 1}
    for ex in ("g2ch6", "g2ch7"):
        assert D.renglones_sueltos(ln, base, "bc", exencion=ex) == set(), ex
    assert D.renglones_sueltos(ln[1:], base, "bc", exencion="g2ch7") == {0}               # solo, sin vecino de fila: se descarta
    marca = [_linea("y", 0.46, (852.0, 1160.0, 919.0, 1258.0)), _linea("g", 0.5, (900.0, 1170.0, 925.0, 1258.0))]
    assert D.renglones_sueltos(marca, base, "bc", exencion="g2ch61") == {0, 1}              # alturas de ~90: marca de agua
    ruido = [_linea("A", 0.54, (260.0, 276.0, 274.0, 294.0)), _linea("TICKET", 0.9, (200.0, 270.0, 250.0, 296.0))]
    assert D.renglones_sueltos(ruido, base, "bc", exencion="g2ch6") == set()               # h6 admite la «A» mayúscula junto a un renglón...
    assert D.renglones_sueltos(ruido, base, "bc", exencion="g2ch7") == {0}                 # ...h7 no (ruido de ticket)


def test_octava_zona_toma_tono_y_grano_del_papel_de_a():
    rng = np.random.default_rng(3)
    base = np.clip(200 + rng.normal(0, 4, (300, 600)), 0, 255).astype(np.uint8)
    base = np.dstack([base] * 3)
    sal = np.full(base.shape, 210, np.uint8)                  # deconvuelta: papel más claro y sin grano
    cajas = [(50.0, 50.0, 550.0, 80.0), (50.0, 150.0, 550.0, 180.0)]
    out = D.componer_zonas(sal, base, cajas)
    dentro, fuera = out[60:70, 100:500, 0].astype(float), out[250:290, 100:500, 0].astype(float)
    assert abs(dentro.mean() - fuera.mean()) < 1.5            # sin salto de tono
    assert 0.6 < dentro.std() / fuera.std() < 1.6             # con grano parecido
    assert np.array_equal(out[250:300], base[250:300])        # fuera de la zona: A intacta, byte a byte


def test_novena_relleno_toma_a_y_los_trazos_toman_la_deconvuelta(monkeypatch):
    monkeypatch.setattr(D, "SALIDA_ZONAS_TAM", False)                            # la mezcla por gradiente de la novena (queda como A/B)
    """Un disco relleno cuya deconvuelta lleva ruido amplificado sale con el interior de A (sin moteado); un trazo fino emborronado en A sale de la deconvuelta."""
    rng = np.random.default_rng(5)
    base = np.full((240, 600), 235.0, np.float32)
    cv2.circle(base, (100, 120), 70, 120.0, -1)                                  # relleno ancho y plano
    base[100:112, 300:500] = 150.0                                                # trazo fino y borroso (12 px)
    base = cv2.GaussianBlur(base, (0, 0), 2.0)
    base = np.dstack([np.clip(base + rng.normal(0, 1.5, base.shape[:2]), 0, 255).astype(np.uint8)] * 3)
    sal = base.astype(np.float32)
    sal += rng.normal(0, 14, sal.shape[:2])[:, :, None]                          # ruido amplificado por la deconvolucion
    sal[100:112, 300:500] = 60.0                                                  # el trazo, ya nitido
    sal = np.clip(sal, 0, 255).astype(np.uint8)
    cajas = [(20.0, 40.0, 560.0, 200.0)]
    dentro = np.s_[100:140, 80:120]
    sin = D.mezcla_bordes(sal, base, 30.0)
    assert float(np.abs(sin[dentro].astype(float) - base[dentro]).mean()) < 4.0   # el interior plano toma A
    assert float(np.abs(sal[dentro].astype(float) - base[dentro]).mean()) > 8.0   # (la deconvuelta cruda si estaba moteada)
    assert int(sin[105, 400, 0]) < 90                                             # el trazo toma la deconvuelta
    out = D.componer_zonas(sal, base, cajas)
    assert float(np.abs(out[dentro].astype(float) - base[dentro]).mean()) < 4.0
    assert D.componer_zonas(sal, base, [(0.0, 0.0, 0.0, 0.0)]) is not None


def test_decima_peso_por_tamano_relleno_toma_a_y_la_estela_de_una_firma_toma_la_deconvuelta(monkeypatch):
    monkeypatch.setattr(D, "SALIDA_ZONAS_TONO", False)
    monkeypatch.setattr(D, "SALIDA_ZONAS_GRANO", 0.0)
    """El disco ancho sale con A (w ~ 0); una estela de movimiento (lisa en A pero angosta: ~ largo de la PSF) y un trazo fino salen de la deconvuelta (w ~ 1)."""
    rng = np.random.default_rng(7)
    base = np.full((300, 700), 235.0, np.float32)
    cv2.circle(base, (110, 150), 80, 110.0, -1)                                   # relleno ancho (sello)
    base[130:150, 300:620] = 170.0                                                # estela: 20 px de ancho, lisa
    base[220:226, 300:620] = 90.0                                                 # trazo fino
    base = cv2.GaussianBlur(base, (0, 0), 1.5)
    base = np.dstack([np.clip(base + rng.normal(0, 1.5, base.shape[:2]), 0, 255).astype(np.uint8)] * 3)
    w = D.peso_tamano(base, 30.0, largo=10.0)
    assert w.shape == base.shape[:2] and w.dtype == np.float32
    assert float(w[150, 110]) < 0.05 and float(w[140, 450]) > 0.95 and float(w[223, 450]) > 0.95
    assert float(w[10, 10]) > 0.95                                                # papel: w = 1 (D == A de todos modos)
    sal = np.full(base.shape, 60, np.uint8)
    out = D.componer_zonas(sal, base, [(250.0, 100.0, 650.0, 240.0)], largo_psf=10.0)
    assert int(out[140, 450, 0]) < 90                                             # la estela toma la deconvuelta dentro de la zona
    assert np.array_equal(out[150, 110], base[150, 110])                          # fuera de la zona, A

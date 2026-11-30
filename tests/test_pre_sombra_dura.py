"""Sombras de borde duro: compuerta (``hay_borde_duro``) y aplanado morfológico. Sintético, sin modelos."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr import pre
from legereocr.pre import sombra_dura


def _pagina(ancho=1100, alto=800, tam=26, tinta=30, fondo=240):
    img = Image.new("L", (ancho, alto), fondo)
    d = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype("arialbd.ttf", tam)
    except OSError:
        fuente = ImageFont.load_default(tam)
    for i, y in enumerate(range(50, alto - 60, 40)):
        d.text((60, y), f"Linea de prueba numero {i} con texto sintetico de relleno", fill=tinta, font=fuente)
    return np.asarray(img).astype(np.float32)


def _foto(g, campo, ruido=1.5, semilla=0):
    rng = np.random.default_rng(semilla)
    u8 = np.clip(g * campo + rng.normal(0, ruido, g.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def _campo_rotado(g, prof, ang=12.0, caja=(650, 200, 1050, 600)):
    """Sombra de un rectángulo GIRADO ``ang`` grados (un objeto sobre la hoja nunca queda exactamente alineado con los ejes)."""
    x0, y0, x1, y1 = caja
    cuadro = cv2.boxPoints((((x0 + x1) / 2.0, (y0 + y1) / 2.0), ((x1 - x0) * 1.1, (y1 - y0) * 1.1), ang))
    campo = np.ones_like(g)
    cv2.fillPoly(campo, [np.round(cuadro).astype(np.int32)], 1.0 - prof)
    return cv2.GaussianBlur(campo, (0, 0), 1.5)


def _semiplano(g, prof=0.6, pen=0.0):
    x = np.arange(g.shape[1], dtype=np.float32)[None, :]
    m = (x > g.shape[1] * 0.45).astype(np.float32) * np.ones_like(g)
    if pen > 0:
        m = cv2.GaussianBlur(m, (0, 0), pen)
    return 1.0 - prof * m


def test_compuerta_enciende_con_sombra_dura_y_apaga_sin_ella():
    g = _pagina()
    assert sombra_dura.hay_borde_duro(_foto(g, _semiplano(g, 0.6, 2.0)))
    assert not sombra_dura.hay_borde_duro(_foto(g, np.ones_like(g)))
    y, x = np.mgrid[0:g.shape[0], 0:g.shape[1]].astype(np.float32)
    vineta = 1.0 - 0.5 * np.clip(np.sqrt(((x / g.shape[1] - .5) ** 2 + (y / g.shape[0] - .5) ** 2) / .5), 0, 1) ** 2
    assert not sombra_dura.hay_borde_duro(_foto(g, vineta))


def test_aplanado_morfologico_respeta_el_borde_y_deja_el_papel_plano():
    g = _pagina()
    img = _foto(g, _semiplano(g, 0.7, 0.0))
    plano = sombra_dura.aplanar_morfologico(img)
    papel = (g > 200)
    media_izq = float(plano[:, :, 0][:, 100:400][papel[:, 100:400]].mean())
    media_der = float(plano[:, :, 0][:, 700:1000][papel[:, 700:1000]].mean())
    assert abs(media_izq - media_der) < 12.0                     # la sombra desaparece (antes: ~170 niveles de diferencia)
    # no se borra la tinta: el contraste papel-tinta del lado oscuro sigue alto
    tinta_der = float(plano[:, :, 0][:, 700:1000][g[:, 700:1000] < 60].mean())
    assert media_der - tinta_der > 100.0


def test_corregir_aplana_sombra_dura_con_modo_1_y_el_cero_la_apaga(monkeypatch):
    monkeypatch.setenv("LEGERE_REESCALAR", "0")
    g = _pagina()
    img = _foto(g, _campo_rotado(g, 0.7))                          # sombra local: el gaussiano de la bandera no la ve (antes un rectángulo alineado; sombras4 lo rechaza como bloque)
    monkeypatch.setenv("LEGERE_SOMBRA_DURA", "1")
    con = pre.corregir(img, pre.diagnosticar(img))[0]
    monkeypatch.setenv("LEGERE_SOMBRA_DURA", "0")
    sin = pre.corregir(img, pre.diagnosticar(img))[0]
    brillo = lambda a: float(a[250:550, 700:1000].mean())          # noqa: E731
    assert brillo(con) > brillo(sin) + 20.0


def test_pagina_sin_sombra_sale_intacta(monkeypatch):
    monkeypatch.setenv("LEGERE_REESCALAR", "0")
    monkeypatch.setenv("LEGERE_SOMBRA_DURA", "1")
    img = _foto(_pagina(), 1.0, ruido=0.0)
    assert np.array_equal(pre.corregir(img, pre.diagnosticar(img))[0], img)


@pytest.mark.parametrize("n", [1])
def test_altura_x_razonable(n):
    g = _pagina(tam=26).astype(np.uint8)
    assert 8.0 <= sombra_dura.altura_x(g) <= 40.0


def test_compuerta_v2_no_enciende_con_margen_oscuro_de_escaner():
    g = _pagina()
    campo = np.ones_like(g)
    campo[:, :40] = 0.18                    # franja oscura pegada al borde, sin letras
    campo[:, -40:] = 0.18
    assert not sombra_dura.hay_borde_duro(_foto(g, campo))


def test_compuerta_v2_no_enciende_con_bloque_sin_tinta_ni_con_escalon_suave():
    g = _pagina()
    campo = np.ones_like(g)
    campo[330:520, 560:1000] = 0.20         # bloque oscuro sin letras (logo, franja de color), lejos del borde
    g2 = g.copy()
    g2[330:520, 560:1000] = 240.0           # sin texto dentro del bloque
    assert not sombra_dura.hay_borde_duro(_foto(g2, campo))
    assert not sombra_dura.hay_borde_duro(_foto(g, _semiplano(g, 0.45, 2.0)))     # escalon del 45 %: suave, no se toca


def test_compuerta_v2_enciende_con_sombra_profunda_sobre_texto():
    g = _pagina()
    assert sombra_dura.hay_borde_duro(_foto(g, _semiplano(g, 0.85, 2.0)))


def test_defecto_sin_variable_aplana_y_el_cero_lo_apaga(monkeypatch):
    monkeypatch.setenv("LEGERE_REESCALAR", "0")
    monkeypatch.delenv("LEGERE_SOMBRA_DURA", raising=False)
    g = _pagina()
    img = _foto(g, _campo_rotado(g, 0.8))
    brillo = lambda a: float(a[250:550, 700:1000].mean())          # noqa: E731
    por_defecto = pre.corregir(img, pre.diagnosticar(img))[0]
    monkeypatch.setenv("LEGERE_SOMBRA_DURA", "0")
    apagado = pre.corregir(img, pre.diagnosticar(img))[0]
    assert brillo(por_defecto) > brillo(apagado) + 20.0


# ---- sombras3 (oct-2026): aplanado solo dentro de la sombra, firma de sombra, registro en el diagnóstico ----

def _campo_mano(g, prof=0.7):
    campo = np.ones_like(g)
    cv2.fillPoly(campo, [np.array([[700, 150], [1000, 120], [1050, 420], [900, 640], [720, 520]], np.int32)], 1.0 - prof)
    return cv2.GaussianBlur(campo, (0, 0), 2.0)


def test_fuera_de_la_sombra_la_salida_es_identica_incluso_en_papel_de_color():
    g = _pagina()
    img = _foto(g, _semiplano(g, 0.7, 2.0))
    cremoso = np.clip(img.astype(np.float32) * np.array([0.78, 0.93, 1.0], np.float32), 0, 255).astype(np.uint8)
    for entrada in (img, cremoso):
        salida = sombra_dura.aplanar_morfologico(entrada)
        izquierda = slice(0, int(0.35 * entrada.shape[1]))
        assert np.array_equal(salida[:, izquierda], entrada[:, izquierda])      # zona iluminada: ni un píxel cambia
        assert not np.array_equal(salida[:, -200:], entrada[:, -200:])           # la sombra sí se aplana


def test_aplanado_global_heredado_sigue_disponible_y_cambia_todo():
    g = _pagina()
    img = _foto(g, _semiplano(g, 0.7, 2.0))
    salida = sombra_dura.aplanar_morfologico(img, modo="global")
    assert not np.array_equal(salida[:, :300], img[:, :300])


def test_letra_chica_conserva_la_tinta_en_la_sombra():
    g = _pagina(ancho=1100, alto=800, tam=13)
    campo = np.ones_like(g)
    campo[:, 275:] = 0.3
    img = _foto(g, cv2.GaussianBlur(campo, (0, 0), 2.0), ruido=2.0)
    salida = sombra_dura.aplanar_morfologico(img)
    zona = (slice(None), slice(320, 480))                                      # dentro de la sombra (empieza en x = 275), donde hay texto
    tinta = g[zona] < 60
    assert tinta.sum() > 300
    assert float((salida[:, :, 0][zona][tinta] < 140).mean()) > 0.85          # con la mediana 3x3 de antes la tinta de 1-2 px se borraba


def test_compuerta_enciende_con_sombra_de_mano_y_registra_el_diagnostico(monkeypatch):
    monkeypatch.setenv("LEGERE_REESCALAR", "0")
    monkeypatch.setenv("LEGERE_SOMBRA_DURA", "1")
    g = _pagina()
    img = _foto(g, _campo_mano(g))
    r = sombra_dura.analizar_borde(img)
    assert r["dispara"] and r["motivo"] == "firma" and 0.02 < r["area"] < 0.5 and r["profundidad"] > 0.5
    diag = pre.diagnosticar(img)
    pre.corregir(img, diag)
    assert diag["sombra_dura"]["decision"] == "aplanada"
    assert 0.02 < diag["sombra_dura"]["area"] < 0.5 and diag["sombra_dura"]["profundidad"] > 0.5
    limpia = _foto(g, np.ones_like(g))
    diag2 = pre.diagnosticar(limpia)
    salida = pre.corregir(limpia, diag2)[0]
    assert "sombra_dura" not in diag2 and np.array_equal(salida, limpia)      # sin sombra el diagnóstico del llamador no se toca
    monkeypatch.setenv("LEGERE_SOMBRA_DURA", "0")
    diag3 = pre.diagnosticar(img)
    pre.corregir(img, diag3)
    assert "sombra_dura" not in diag3


def test_compuerta_no_enciende_con_una_foto_oscura_de_colores():
    g = _pagina()
    rng = np.random.default_rng(3)
    base = _foto(g, np.ones_like(g))
    foto = base.copy()
    y, x = np.mgrid[0:260, 0:340]
    bloque = np.stack([40 + 60 * np.sin(x / 17.0), 50 + 70 * np.cos(y / 23.0), 90 + 80 * np.sin((x + y) / 31.0)], 2)
    foto[300:560, 650:990] = np.clip(bloque + rng.normal(0, 12, bloque.shape), 0, 255).astype(np.uint8)
    assert not sombra_dura.hay_borde_duro(foto)


def test_firma_apagada_vuelve_a_la_compuerta_v2(monkeypatch):
    g = _pagina()
    foto = _foto(g, _semiplano(g, 0.7, 2.0))
    monkeypatch.setattr(sombra_dura, "FIRMA", False)
    assert sombra_dura.analizar_borde(foto)["motivo"] == "v2"


# ---- sombras4 (oct-2026): rechazos de campos oscuros que no son sombra ----

def _con_campo_oscuro(letra_clara: bool, borde_suave: float = 0.0):
    """Página con un panel oscuro a la derecha (campo plano) y, si ``letra_clara``, texto CLARO dentro del panel."""
    g = _pagina()
    if letra_clara:
        g[100:700, 600:1050] = 240.0          # un menú oscuro no trae renglones oscuros debajo
    campo = np.ones_like(g)
    campo[100:700, 600:1050] = 0.25
    if borde_suave:
        campo = cv2.GaussianBlur(campo, (0, 0), borde_suave)
    img = _foto(g, campo)
    if letra_clara:
        for y in range(130, 690, 40):
            cv2.putText(img, "opcion de menu con texto claro", (620, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 1)
    return img


def test_rechaza_campo_oscuro_con_letra_clara(monkeypatch):
    img = _con_campo_oscuro(True, 1.0)
    monkeypatch.setattr(sombra_dura, "TINTA_OSC_MAX", 0.9)       # aísla el rasgo nuevo de las guardas anteriores (papel, contenido)
    monkeypatch.setattr(sombra_dura, "PAPEL_MIN", 0.5)
    r = sombra_dura.analizar_borde(img, detalle=True)
    assert not r["dispara"] and r["motivo"] == "sin_firma:campo_con_letra_clara"
    assert r["rasgos"]["pol_cla"] > sombra_dura.POL_CLA_MAX
    monkeypatch.setattr(sombra_dura, "RECHAZO_LETRA_CLARA", False)
    monkeypatch.setattr(sombra_dura, "RECHAZO_GEOMETRICO", False)
    assert sombra_dura.analizar_borde(img)["dispara"]          # sin los rechazos dispararía: el rechazo es lo que lo apaga


def test_rechaza_bloque_geometrico_de_borde_nitido(monkeypatch):
    img = _con_campo_oscuro(False)
    r = sombra_dura.analizar_borde(img, detalle=True)
    assert not r["dispara"] and r["motivo"] == "sin_firma:campo_geometrico"
    monkeypatch.setattr(sombra_dura, "RECHAZO_GEOMETRICO", False)
    assert sombra_dura.analizar_borde(img)["dispara"]


def test_sombra_de_mano_sigue_disparando_con_los_rechazos():
    g = _pagina()
    r = sombra_dura.analizar_borde(_foto(g, _campo_mano(g)), detalle=True)
    assert r["dispara"] and r["rasgos"]["pol_cla"] <= sombra_dura.POL_CLA_MAX and r["rasgos"]["tinta_cla"] >= sombra_dura.TINTA_CLA_MIN


def test_rechaza_cuando_el_lado_claro_no_tiene_tinta():
    g = _pagina()
    g[:, :560] = 240.0            # todo el texto queda en la parte que se oscurece; el lado claro es margen vacío
    campo = np.ones_like(g)
    campo[:, 560:] = 0.3
    campo = cv2.GaussianBlur(campo, (0, 0), 6.0)
    g2 = _pagina()
    g2[:, :560] = 240.0
    r = sombra_dura.analizar_borde(_foto(g2, campo), detalle=True)
    assert not r["dispara"]


def test_sombra_de_borde_recto_que_cruza_la_pagina_no_se_rechaza_como_geometrica():
    g = _pagina()
    r = sombra_dura.analizar_borde(_foto(g, _semiplano(g, 0.85, 2.0)), detalle=True)
    assert r["dispara"] and r["rasgos"]["lados"] >= 2 and r["rasgos"]["rect"] >= sombra_dura.RECT_MIN


def test_croma_del_papel_iluminado_en_la_sombra_con_velo_de_color():
    """Un velo de cámara distinto por canal en la sombra no debe quedar como tinte tras aplanar (el croma sale del papel iluminado)."""
    g = _pagina()
    campo = _semiplano(g, 0.7, 0.0)
    sombra = (campo < 0.9).astype(np.float32)
    rng = np.random.default_rng(3)
    bgr = np.stack([g * campo + sombra * v for v in (12.0, 0.0, 6.0)], 2) + rng.normal(0, 1.5, g.shape + (3,))
    img = np.clip(bgr, 0, 255).astype(np.uint8)
    papel = g > 200
    crudo_tinte = np.abs(img[:, 700:1000][papel[:, 700:1000]].astype(np.float32).mean(0) - img[:, 700:1000][papel[:, 700:1000]].astype(np.float32).mean())
    plano = sombra_dura.aplanar_morfologico(img)
    izq = plano[:, 100:400][papel[:, 100:400]].astype(np.float32).mean(0)
    der = plano[:, 700:1000][papel[:, 700:1000]].astype(np.float32).mean(0)
    assert np.abs(der - izq).max() < 6.0          # el papel de la sombra tiene el mismo color que el iluminado
    assert crudo_tinte.max() > 0.0
    bgr_modo = sombra_dura.CROMA
    try:
        sombra_dura.CROMA = "bgr"
        viejo = sombra_dura.aplanar_morfologico(img)[:, 700:1000][papel[:, 700:1000]].astype(np.float32).mean(0)
    finally:
        sombra_dura.CROMA = bgr_modo
    assert np.abs(der - izq).max() <= np.abs(viejo - izq).max() + 1e-6


def test_mascara_de_papel_deja_fuera_la_mesa_de_color():
    g = _pagina()
    img = cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    img[:, 1000:] = (40, 110, 200)                # tira de madera naranja (BGR) a la derecha
    gg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    papel = np.full(gg.shape, 235.0, np.float32)
    w = np.zeros(gg.shape, np.float32)
    m = sombra_dura.mascara_papel(img, papel, w, gg, sombra_dura.altura_x(gg))
    assert float(m[:, 100:900].mean()) > 0.9
    assert float(m[:, 1040:].mean()) < 0.1


def test_cruce_de_renglones_separa_sombra_de_recuadro():
    ink = np.zeros((300, 400), np.uint8)
    oscuro = np.zeros((300, 400), bool)
    claro = np.zeros((300, 400), bool)
    oscuro[:, :200], claro[:, 200:] = True, True
    for y in range(10, 290, 30):
        ink[y:y + 8, 20:380] = 1                                   # renglones que cruzan el borde
    assert sombra_dura._cruce_renglones(ink, oscuro, claro, 8.0) > 0.9
    ink[:, 200:] = 0                                               # el lado claro no tiene el mismo renglón
    assert sombra_dura._cruce_renglones(ink, oscuro, claro, 8.0) == 0.0


def test_sombra_lejos_del_texto_tambien_es_papel():
    g = _pagina(alto=1600)
    g[800:, :] = 240.0                                             # mitad inferior sin texto
    campo = np.ones_like(g)
    campo[700:, :] = 0.45                                          # sombra que empieza lejos del texto
    campo = cv2.GaussianBlur(campo, (0, 0), 3.0)
    img = _foto(g, campo)
    gg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    papel = np.maximum(sombra_dura.mapa_papel(gg), 1.0)
    w, _ = sombra_dura.peso_sombra(papel)
    m = sombra_dura.mascara_papel(img, papel, w, gg, sombra_dura.altura_x(gg))
    assert float(m[1100:1500].mean()) > 0.9
    sombra_dura.PAPEL_LEJOS_RATIO, previo = 0.0, sombra_dura.PAPEL_LEJOS_RATIO
    try:
        m0 = sombra_dura.mascara_papel(img, papel, w, gg, sombra_dura.altura_x(gg))
    finally:
        sombra_dura.PAPEL_LEJOS_RATIO = previo
    assert float(m0[1100:1500].mean()) <= float(m[1100:1500].mean())


def test_mascara_de_papel_se_calcula_en_miniatura_y_es_barata():
    import time
    g = _pagina(ancho=2200, alto=1600)
    img = cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    gg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    papel = np.full(gg.shape, 235.0, np.float32)
    w = np.zeros(gg.shape, np.float32)
    xh = sombra_dura.altura_x(gg)
    t = time.perf_counter()
    m = sombra_dura.mascara_papel(img, papel, w, gg, xh)
    assert time.perf_counter() - t < 1.0 and m.shape == gg.shape
    sombra_dura.PAPEL_LADO, previo = 1e9, sombra_dura.PAPEL_LADO
    try:
        completa = sombra_dura.mascara_papel(img, papel, w, gg, xh)
    finally:
        sombra_dura.PAPEL_LADO = previo
    a, b = m >= 0.5, completa >= 0.5
    assert (a & b).sum() / max((a | b).sum(), 1) > 0.97

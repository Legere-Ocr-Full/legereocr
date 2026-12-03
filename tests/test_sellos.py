"""Sellos: localización (sin modelos), tinta aislada, fecha, texto alternativo, integración y lectura (slow).

Todo sintético (PIL, ``benchmark/sellos/sintetico_sellos.py``); contrato 202600000926.
"""
from __future__ import annotations

import random
import sys
from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark" / "sellos"))

import sintetico_sellos as sintetico  # noqa: E402
from legereocr import sellos  # noqa: E402


def _pagina(forma, tinta="azul", dpi=150, semilla=3, giro=0.0):
    rng = random.Random(semilla)
    img, verdad = sintetico.pagina(rng, dpi, "limpio", semilla, forzar={"n": 1, "forma": forma, "tinta": tinta,
                                                                          "p_giro": 0.0 if not giro else 1.0})
    return img, verdad[0]


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


@pytest.mark.parametrize("forma,tinta", [("circular", "azul"), ("circular", "roja"), ("ovalado", "violeta"),
                                         ("rectangular", "azul"), ("circular", "negra")])
def test_localiza_cada_forma(forma, tinta):
    img, v = _pagina(forma, tinta)
    cands = sellos.localizar_sellos(img)
    assert len(cands) == 1
    c = cands[0]
    assert _iou(c.caja, v["caja"]) > 0.7
    esperado = {"circular": {"circular", "ovalado"}, "ovalado": {"ovalado", "circular"}, "rectangular": {"rectangular"}}
    assert c.forma in esperado[forma]
    assert c.color == (tinta != "negra")


def test_pagina_sin_sello_no_da_falsos_positivos():
    rng = random.Random(5)
    # mismo papel y texto, sin sello (n=0)
    for dpi in (150, 300):
        img, v = sintetico.pagina(rng, dpi, "limpio", 11, forzar={"n": 0})
        assert v == []
        assert sellos.localizar_sellos(img) == []


def test_tinta_aislada_quita_texto_negro_y_conserva_el_sello():
    img, v = _pagina("rectangular", "azul")
    x0, y0, x1, y1 = v["caja"]
    roi = img[y0:y1, x0:x1]
    iso = sellos.tinta_aislada(roi, True)
    assert iso.shape == roi.shape
    # el papel queda blanco y la tinta sigue oscura
    assert np.percentile(iso, 50) > 240 and np.percentile(iso, 1) < 140
    # los píxeles negros sin croma (texto de la página) se vuelven papel
    gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    croma = roi.max(axis=2).astype(int) - roi.min(axis=2).astype(int)
    negros = (gris < 90) & (croma < 12)
    if negros.sum() > 20:
        assert np.median(iso[..., 0][negros]) > 200


@pytest.mark.parametrize("texto,iso", [("RECIBIDO 18/10/2026", "2026-10-18"), ("FECHA 05-09-2026", "2026-09-05"),
                                       ("sin fecha 202600000926", None)])
def test_fecha_de(texto, iso):
    assert sellos.fecha_de(texto) == iso


def test_texto_alternativo_toma_el_sello_que_solapa():
    lista = [{"caja": [0, 0, 100, 100], "texto": "NOTARIA UNICA"}, {"caja": [200, 0, 300, 100], "texto": "OTRO"}]
    assert sellos.texto_alternativo(lista, (5, 5, 95, 95)) == "Sello: NOTARIA UNICA"
    assert sellos.texto_alternativo(lista, (500, 500, 600, 600)) == ""


class _Det:
    def __init__(self):
        self.llamadas = 0

    def detectar(self, img, limite_lado=None):
        self.llamadas += 1
        return []


class _Rec:
    def reconocer(self, img, cajas, recortes=None, devolver_logits=False):
        return []


class _DetCaja:
    def detectar(self, img, limite_lado=None):
        return [np.array([[0, 0], [60, 0], [60, 20], [0, 20]], np.float32)]


class _RecTexto:
    def reconocer(self, img, cajas, recortes=None, devolver_logits=False):
        return [SimpleNamespace(texto="NOTARIA UNICA", confianza=0.95, caja=(0, 0, 60, 20)) for _ in cajas]


def test_anotar_pagina_aro_oscuro_sin_texto_legible_se_descarta():
    img, v = _pagina("circular", "negra")          # el aro negro también lo dan fotos, barras y tablas: debe traer texto
    pag = SimpleNamespace(indice=0, lineas=[], diagnostico={})
    sellos.anotar_pagina(pag, img, (_Det(), _Rec(), None))
    assert "sellos" not in pag.diagnostico


def test_anotar_pagina_sello_de_color_con_letras_claras_se_acepta_aunque_no_se_lea():
    img, v = _pagina("circular", "roja")
    pag = SimpleNamespace(indice=0, lineas=[], diagnostico={})
    sellos.anotar_pagina(pag, img, (_Det(), _Rec(), None))
    assert len(pag.diagnostico["sellos"]) == 1


def test_anotar_pagina_deja_diagnostico_sin_tocar_las_lineas():
    img, v = _pagina("circular", "roja")
    pag = SimpleNamespace(indice=0, lineas=[], diagnostico={})
    sellos.anotar_pagina(pag, img, (_DetCaja(), _RecTexto(), None))
    assert pag.lineas == []
    assert len(pag.diagnostico["sellos"]) == 1
    s = pag.diagnostico["sellos"][0]
    assert set(s) >= {"caja", "forma", "texto", "confianza", "fecha", "lineas"}
    assert _iou(s["caja"], v["caja"]) > 0.7


def test_anotar_pagina_un_fallo_no_tumba_la_pagina():
    img, _ = _pagina("circular")
    pag = SimpleNamespace(indice=0, lineas=[], diagnostico={})
    sellos.anotar_pagina(pag, img, None)           # motores None: leer_sello falla y se traga
    assert "sellos" not in pag.diagnostico


def test_activacion_por_entorno(monkeypatch):
    monkeypatch.delenv("LEGERE_SELLOS", raising=False)
    assert not sellos.sellos_activos()
    assert sellos.sellos_activos(True)
    monkeypatch.setenv("LEGERE_SELLOS", "1")
    assert sellos.sellos_activos()


def test_cli_declara_la_opcion_sellos():
    from legereocr import cli
    ns = cli.construir_parser().parse_args(["ocr", "x.png", "--sellos"])
    assert ns.sellos is True
    assert cli.construir_parser().parse_args(["ocr", "x.png"]).sellos is False


@pytest.mark.slow
@pytest.mark.parametrize("forma,tinta", [("rectangular", "azul"), ("circular", "roja")])
def test_lectura_con_modelos(forma, tinta):
    from legereocr.api import Legere
    img, v = _pagina(forma, tinta, dpi=300)
    lg = Legere(sellos=True)
    try:
        mot = lg._asegurar_motores()
        res = sellos.leer_sello(img, sellos.localizar_sellos(img)[0], mot)
    finally:
        lg.cerrar()
    palabras = {w for w in v["texto"].upper().split() if len(w) > 4}
    leidas = {w for w in res["texto"].upper().split()}
    assert len(palabras & leidas) >= max(1, len(palabras) // 2)
    assert res["confianza"] > 0.6


# ---------------------------------------------------------------- lectura del arco (oct-2026)

def _sello_circular(giro=0.0, desvaido=False, semilla=4):
    """Disco de un sello circular de verdad sintética de dos anillos (generar_sellos_arco), sin pagina."""
    import generar_sellos_arco as ga
    rng = random.Random(semilla)
    m, seg = ga._sello(rng, 260, "dos_anillos")
    return m, seg


def test_anillos_radiales_halla_los_anillos_del_sello():
    m, seg = _sello_circular()
    disco = cv2.cvtColor(255 - m, cv2.COLOR_GRAY2BGR)
    radios = sellos._anillos_radiales(disco[..., 0], 130)
    assert len(radios) >= 3                       # exterior, medio e interior (el doble borde exterior cuenta uno)
    assert radios[0] > 0.9 and radios == sorted(radios, reverse=True)
    assert abs(radios[-1] - seg["r_int_rel"]) < 0.05


def test_giro_centro_estima_el_giro_de_las_lineas():
    from PIL import Image, ImageDraw, ImageFont
    base = Image.new("L", (400, 400), 255)
    d = ImageDraw.Draw(base)
    f = ImageFont.truetype(str(Path("C:/Windows/Fonts/arialbd.ttf")), 34)
    for i, t in enumerate(["RECIBIDO", "05.03.2026", "RADICADO"]):
        d.text((200, 110 + i * 70), t, font=f, fill=0, anchor="mm")
    for giro in (0, 25, -40, 70):
        g = np.asarray(base.rotate(giro, resample=Image.BICUBIC, fillcolor=255))
        disco = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        est = sellos._giro_centro(disco, 200, 0.95)
        # estimado = giro que las endereza: -giro módulo 180
        assert abs(((est + giro + 90) % 180) - 90) < 4, (giro, est)


def test_tinta_proyectada_quita_negro_y_rescata_tinta_desvaida():
    rng = np.random.default_rng(1)
    img = np.full((200, 200, 3), (232, 245, 250), np.uint8)               # papel crema (BGR)
    for y in range(20, 200, 28):                                             # texto negro de la página
        cv2.putText(img, "contratista plazo clausula", (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 22), 2)
    base = img.astype(np.float32)
    anillo = np.zeros((200, 200), np.float32)
    cv2.circle(anillo, (100, 100), 80, 1.0, 3)
    texto = np.zeros((200, 200), np.uint8)                       # OpenCV 5 solo dibuja texto sobre uint8
    cv2.putText(texto, "ARCHIVO", (55, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
    anillo = np.maximum(anillo, texto.astype(np.float32) / 255.0)
    tinta = np.array((160, 90, 120), np.float32) / 255.0                      # violeta
    a = anillo[..., None] * 0.45                                              # muy desvaído
    img2 = np.clip(base * (1 - a) + base * tinta * a + rng.normal(0, 2, base.shape), 0, 255).astype(np.uint8)
    iso = sellos.tinta_proyectada(img2)
    g = iso[..., 0]
    assert iso.shape == img2.shape
    sobre_anillo = g[anillo > 0.5]
    fuera = g[(anillo < 0.01)]
    assert np.median(sobre_anillo) < 120            # la tinta desvaída sale oscura
    assert np.percentile(fuera, 90) > 235           # el texto negro de la página y el papel quedan blancos


def test_leer_piezas_separa_trozos_y_devuelve_lineas_de_arco():
    tira = np.full((40, 400, 3), 255, np.uint8)
    tira[8:32, 20:150] = 0
    tira[8:32, 250:380] = 0

    class _R:
        def __init__(self, t, c):
            self.texto, self.confianza = t, c

    class _Rec:
        def reconocer(self, img, cajas, recortes=None):
            return [_R("ABCDEF", 0.97) for _ in recortes]
    out = sellos._leer_piezas(tira, (None, _Rec()))
    assert [l.texto for l in out] == ["ABCDEF", "ABCDEF"] and all(l.zona == "arco" for l in out)


def test_anillos_radiales_en_un_sello_cortado_usa_solo_lo_visible():
    m, seg = _sello_circular()
    disco = cv2.cvtColor(255 - m, cv2.COLOR_GRAY2BGR)
    corte = disco.copy()
    corte[:, :130] = 255                                         # la mitad izquierda cae fuera de la página
    valida = np.ones(disco.shape[:2], np.float32)
    valida[:, :130] = 0
    sin = sellos._anillos_radiales(corte[..., 0], 130)
    con = sellos._anillos_radiales(corte[..., 0], 130, valida)
    assert len(con) >= 3 and abs(con[-1] - seg["r_int_rel"]) < 0.05
    assert len(con) >= len(sin)


def test_desenrollar_conserva_el_texto_de_un_anillo():
    m, seg = _sello_circular()
    disco = cv2.cvtColor(255 - m, cv2.COLOR_GRAY2BGR)
    tira = sellos._desenrollar(disco, 130, 0.93, seg["r_int_rel"], 64)
    assert tira.shape[0] == 64 and tira.shape[1] > 300
    assert (tira[..., 0] < 128).mean() > 0.02       # hay tinta en la banda


@pytest.mark.slow
def test_lectura_del_arco_con_modelos_dos_anillos():
    import generar_sellos_arco as ga
    from legereocr.api import Legere
    rng = random.Random(9)
    m, seg = ga._sello(rng, 300, "dos_anillos")
    papel = np.full((420, 420, 3), 248, np.uint8)
    a = (m.astype(np.float32) / 255.0)[..., None]
    papel[60:360, 60:360] = np.clip(papel[60:360, 60:360] * (1 - a) + np.array((165, 52, 28), np.float32) * a, 0, 255).astype(np.uint8)
    lg = Legere(sellos=True)
    try:
        mot = lg._asegurar_motores()
        cands = sellos.localizar_sellos(papel)
        assert cands
        res = sellos.leer_sello(papel, cands[0], mot)
    finally:
        lg.cerrar()
    esperadas = {w for k in ("arco_sup", "arco_inf", "arco_2") for w in seg.get(k, "").split() if len(w) > 4}
    leidas = set(res["texto"].upper().split())
    assert len(esperadas & leidas) >= max(1, len(esperadas) // 2)


def test_tinta_tenue_solo_con_la_tercera_pasada():
    """Un sello de tinta desvaída (croma ~20, bajo el umbral de 28) solo se halla con ``tenue=True``."""
    import cv2
    import numpy as np
    from legereocr import sellos as S
    img = np.full((1400, 1100, 3), 255, np.uint8)
    tinta = (200, 226, 200)                       # verde pálido: croma 26
    cv2.circle(img, (550, 700), 140, tinta, 6)
    cv2.circle(img, (550, 700), 100, tinta, 4)
    for k in range(14):
        a = k * 2 * np.pi / 14
        cv2.putText(img, "SA"[k % 2], (int(550 + 120 * np.cos(a)) - 6, int(700 + 120 * np.sin(a)) + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, tinta, 2)
    for i, t in enumerate(("OFICINA", "ARCHIVO")):
        cv2.putText(img, t, (505, 685 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, tinta, 2)
    assert S.localizar_sellos(img, tenue=False) == []
    assert len(S.localizar_sellos(img, tenue=True)) == 1

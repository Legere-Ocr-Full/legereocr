"""Líneas quebradas: rectitud del polígono del mapa, recorte rectificado y relectura (sin modelos, sintético)."""
from __future__ import annotations

import cv2
import numpy as np

from legereocr.motores import lineas_curvas as LC
from legereocr.tipos import Linea, Palabra


def _mapa_banda(centro_y, ancho=600, alto=320, grosor=14):
    """Mapa de probabilidad sintético: una banda de ``grosor`` px con la línea central ``centro_y(x)``."""
    m = np.zeros((alto, ancho), np.float32)
    for x in range(20, ancho - 20):
        y = int(round(centro_y(x)))
        m[y - grosor // 2: y + grosor // 2, x] = 0.9
    return m


def test_linea_recta_no_pasa_el_umbral_ni_inclinada():
    for pend in (0.0, 0.05):
        m = _mapa_banda(lambda x: 100 + pend * (x - 300))
        ps = LC.analizar_poligonos(m, 1.0, 1.0)
        assert len(ps) == 1
        assert ps[0].desvio < 0.15 < LC.UMBRAL_DESVIO


def test_linea_con_pliegue_se_marca_no_recta():
    m = _mapa_banda(lambda x: 100 + (0 if x < 300 else 0.45 * (x - 300)))
    ps = LC.analizar_poligonos(m, 1.0, 1.0)
    assert len(ps) == 1 and ps[0].desvio > LC.UMBRAL_DESVIO


def test_recorte_rectificado_deja_la_linea_horizontal():
    centro = lambda x: 100 + (0 if x < 300 else 0.45 * (x - 300))  # noqa: E731
    m = _mapa_banda(centro)
    img = (255 * (1 - (cv2.resize(m, (m.shape[1], m.shape[0])) > 0.5))).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    p = LC.analizar_poligonos(m, 1.0, 1.0)[0]
    rc = LC.recortar_rectificado(img, p)
    assert rc is not None and rc.shape[1] > 400
    tinta = (rc[:, :, 0] < 128)
    filas = np.where(tinta.any(axis=1))[0]
    # tras rectificar, la banda de tinta ocupa pocas filas (recta), no el abanico del pliegue
    assert filas.max() - filas.min() <= 0.6 * rc.shape[0]
    cols = [np.where(tinta[:, c])[0].mean() for c in range(40, rc.shape[1] - 40, 20) if tinta[:, c].any()]
    assert max(cols) - min(cols) < 0.2 * rc.shape[0]


def test_emparejar_elige_el_poligono_dentro_de_la_caja():
    m = _mapa_banda(lambda x: 100)
    p = LC.analizar_poligonos(m, 1.0, 1.0)[0]
    assert LC.emparejar((0, 80, 600, 120), [p]) is p
    assert LC.emparejar((0, 250, 600, 300), [p]) is None


class _Rec:
    def __init__(self, texto, conf):
        self.texto, self.confianza, self.palabras, self.ctc = texto, conf, [Palabra(texto, (0, 0, 1, 1), conf)], None


class _Reconocedor:
    def __init__(self, texto, conf):
        self.llamadas = 0
        self._r = (texto, conf)

    def reconocer(self, img, cajas, recortes=None, **kw):
        self.llamadas += 1
        return [_Rec(*self._r) for _ in cajas]


def _preparar(monkeypatch, centro):
    m = _mapa_banda(centro)
    monkeypatch.setattr(LC, "mapa_probabilidad", lambda det, img, lim: (m, 1.0, 1.0))
    img = np.full((320, 600, 3), 255, np.uint8)
    linea = Linea(texto="basura", caja=(20, 85, 580, 230), confianza=0.8, palabras=[], orden=0)
    return img, linea


def test_releer_curvas_sustituye_solo_si_gana(monkeypatch):
    img, linea = _preparar(monkeypatch, lambda x: 100 + (0 if x < 300 else 0.45 * (x - 300)))
    rec = _Reconocedor("texto bueno", 0.97)
    nuevas, c = LC.releer_curvas(img, [linea], rec, None, 960, ganancia_min=0.08, min_alfanum=2)
    assert nuevas[0].texto == "texto bueno" and c["n_curvas_mejoradas"] == 1
    rec = _Reconocedor("peor", 0.5)
    nuevas, c = LC.releer_curvas(img, [linea], rec, None, 960, ganancia_min=0.08, min_alfanum=2)
    assert nuevas[0].texto == "basura" and c["n_curvas_mejoradas"] == 0


def test_linea_recta_sale_intacta_y_sin_reconocer(monkeypatch):
    img, linea = _preparar(monkeypatch, lambda x: 100)
    rec = _Reconocedor("no debe leerse", 0.99)
    lineas = [linea]
    nuevas, c = LC.releer_curvas(img, lineas, rec, None, 960, ganancia_min=0.08, min_alfanum=2)
    assert nuevas is lineas and rec.llamadas == 0 and c["n_curvas_intentadas"] == 0


def test_gana_despliegue_exige_confianza_y_no_perder_texto():
    assert LC.gana_despliegue(19, 0.86, 18, 0.99)            # se funden líneas, el texto mejora
    assert not LC.gana_despliegue(19, 0.86, 10, 0.99)        # pierde texto
    assert not LC.gana_despliegue(19, 0.90, 19, 0.905)       # ganancia insignificante
    assert not LC.gana_despliegue(0, None, 0, None)


def test_pliegues_apagado_por_defecto(monkeypatch):
    from legereocr import api
    monkeypatch.delenv("LEGERE_PLIEGUES", raising=False)
    assert not api._pliegues_activo()
    monkeypatch.setenv("LEGERE_PLIEGUES", "1")
    assert api._pliegues_activo()


def test_pliegues_modos(monkeypatch):
    from legereocr import api
    for valor, esperado in (("", ""), ("0", ""), ("1", "columnas"), ("columnas", "columnas"), ("UVDoc", "uvdoc")):
        monkeypatch.setenv("LEGERE_PLIEGUES", valor)
        assert api._pliegues_modo() == esperado


def test_rectificar_columnas_endereza_lineas_con_quiebre():
    import cv2
    import numpy as np
    from legereocr.pre.columnas import rectificar_columnas

    img = np.full((600, 900, 3), 255, np.uint8)
    for y in range(60, 560, 40):
        cv2.putText(img, "Texto de prueba con contrato 202600000926 y mas", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    xs = np.arange(900, dtype=np.float32)
    desp = np.interp(xs, [0, 300, 450, 600, 900], [0, 0, 14, 0, 0]).astype(np.float32)   # bulto vertical
    mapa_y = (np.arange(600, dtype=np.float32)[:, None] - desp[None, :]).astype(np.float32)
    torcida = cv2.remap(img, np.tile(xs, (600, 1)), mapa_y, cv2.INTER_LINEAR, borderValue=(255, 255, 255))

    def nitidez(a):
        perfil = (255 - cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)).astype(np.float64).sum(1)
        return float((perfil ** 2).sum())

    assert nitidez(rectificar_columnas(torcida)) > nitidez(torcida)
    assert rectificar_columnas(torcida).shape == torcida.shape

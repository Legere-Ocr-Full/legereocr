"""Calco de formas grandes (alisado por escala) y color neutro del SVG (H1 y H2 de ``mejora-svglogos``)."""
import cv2
import numpy as np
import pytest

from legereocr.salidas import _calco, _vectorial


def _texto(img, *args, **kw):
    """``cv2.putText`` sobre un arreglo flotante (OpenCV 5 solo dibuja sobre uint8): dibuja en uint8 y devuelve a ``img``."""
    u = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    cv2.putText(u, *args, **kw)
    img[...] = u


def _rugoso(r=60, alto=200, ancho=260, semilla=1):
    """Anillo grueso (con contraforma) de borde rugoso, sobre papel claro."""
    rng = np.random.RandomState(semilla)
    cov = np.zeros((alto, ancho), np.float32)
    cv2.circle(cov, (ancho // 2, alto // 2), r, 1.0, -1, cv2.LINE_AA)
    cv2.circle(cov, (ancho // 2, alto // 2), r // 2, 0.0, -1, cv2.LINE_AA)
    ruido = cv2.GaussianBlur(rng.normal(0, 1, cov.shape).astype(np.float32), (0, 0), 0.9)
    cov = np.clip(cov + 0.25 * ruido / ruido.std() * 4 * cov * (1 - cov), 0, 1)
    g = 238 - 196 * cov
    return np.clip(np.stack([g] * 3, -1), 0, 255).astype(np.uint8)


def test_forma_grande_menos_nodos_y_conserva_contraforma():
    img = _rugoso()
    a = _calco.trazar(img, grandes=False)
    b = _calco.trazar(img, grandes={})
    assert b.n_grandes >= 2                              # el exterior y el hueco
    assert b.n_curvas < 0.7 * a.n_curvas
    assert sum(1 for p in b.padres if p >= 0) == sum(1 for p in a.padres if p >= 0) >= 1   # la contraforma sigue


def test_letra_chica_sale_identica():
    img = np.full((120, 400, 3), 238, np.uint8)
    cv2.putText(img, "Contrato 202600000926", (8, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 1, cv2.LINE_AA)
    a = _calco.trazar(img, grandes=False)
    b = _calco.trazar(img, grandes={})
    assert b.n_grandes == 0 and a.n_curvas == b.n_curvas
    assert all(np.array_equal(x, y) for x, y in zip(a.contornos, b.contornos))


def test_apagado_es_el_de_siempre():
    img = _rugoso()
    a = _calco.trazar(img, grandes=False)
    c = _calco.trazar(img, grandes=None)                  # defecto
    assert (c.n_grandes > 0) == bool(_calco.GRANDES_DEFECTO)
    assert a.n_grandes == 0


def _pagina_color(bgr, luz=(1.0, 1.0, 1.0)):
    img = np.full((140, 420, 3), 238, np.float32)
    _texto(img, "CAROTS", (10, 100), cv2.FONT_HERSHEY_DUPLEX, 2.6, bgr, 9, cv2.LINE_AA)
    img = np.clip(img * np.array(luz, np.float32), 0, 255).astype(np.uint8)
    return img


def _color_mayor(pv):
    i = max(range(len(pv.grupos)), key=lambda k: len(pv.grupos[k][1]))
    return pv.grupos[i][0]


@pytest.mark.parametrize("luz", [(1.0, 1.0, 1.0), (0.78, 0.9, 1.0), (1.0, 0.95, 0.85)])
def test_tinta_negra_sale_gris_neutro(luz):
    pv = _vectorial.construir(_pagina_color((34, 30, 44), luz), None, modo="calco", neutro=True)
    b, g, r = _color_mayor(pv)
    assert max(b, g, r) - min(b, g, r) <= 2          # gris (cubo de 24: los tres canales iguales)
    pv0 = _vectorial.construir(_pagina_color((34, 30, 44), luz), None, modo="calco", neutro=False)
    assert pv0 is not None


@pytest.mark.parametrize("bgr", [(150, 70, 20), (40, 40, 190), (60, 130, 30), (30, 30, 110)])
def test_color_real_se_conserva(bgr):
    pv = _vectorial.construir(_pagina_color(bgr), None, modo="calco", neutro=True)
    b, g, r = _color_mayor(pv)
    assert max(b, g, r) - min(b, g, r) >= 40


def test_neutro_apagado_no_toca_colores():
    img = _pagina_color((34, 30, 44), (0.78, 0.9, 1.0))
    a = _vectorial.construir(img, None, modo="calco", neutro=False)
    assert _vectorial._resolver_neutro(False) is None
    assert a.grupos


def test_neutro_activo_por_defecto_y_se_apaga_por_entorno(monkeypatch):
    monkeypatch.delenv("LEGERE_SVG_NEUTRO", raising=False)
    assert _vectorial._resolver_neutro(None) == _vectorial.UMBRAL
    monkeypatch.setenv("LEGERE_SVG_NEUTRO", "1")
    assert _vectorial._resolver_neutro(None) == _vectorial.UMBRAL
    monkeypatch.setenv("LEGERE_SVG_NEUTRO", "20")
    assert _vectorial._resolver_neutro(None) == 20.0
    monkeypatch.setenv("LEGERE_SVG_NEUTRO", "0")
    assert _vectorial._resolver_neutro(None) is None


def test_sello_rojo_con_firma_azul_y_texto_no_se_vuelve_gris():
    img = np.full((260, 420, 3), 238, np.uint8)
    cv2.circle(img, (210, 130), 110, (60, 60, 200), 7, cv2.LINE_AA)
    cv2.putText(img, "RECIBIDO", (80, 140), cv2.FONT_HERSHEY_DUPLEX, 1.5, (60, 60, 200), 4, cv2.LINE_AA)
    cv2.polylines(img, [np.array([[20, 220], [120, 120], [210, 170], [330, 100]], np.int32)], False, (170, 40, 20), 6,
                  cv2.LINE_AA)
    cv2.putText(img, "Nombre Inventado", (30, 240), cv2.FONT_HERSHEY_DUPLEX, 1.1, (30, 30, 30), 3, cv2.LINE_AA)
    pv = _vectorial.construir(img, None, modo="calco", neutro=True)
    b, g, r = _color_mayor(pv)
    assert max(b, g, r) - min(b, g, r) >= 40               # componente de varios colores: no se toca


def _croma_lab(bgr) -> float:
    lab = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    return float(np.hypot(lab[1] - 128, lab[2] - 128))


def test_tinta_gris_con_ruido_de_color_no_sale_tenida_y_los_sellos_conservan_su_tono(monkeypatch):
    monkeypatch.delenv("LEGERE_SVG_NEUTRO", raising=False)
    rng = np.random.default_rng(3)
    img = np.full((600, 900, 3), (242, 245, 248), np.uint8)
    for k in range(10):
        for j in range(3):
            t = tuple(int(v) for v in 100 + rng.integers(-9, 10, 3))   # gris con desvío de canal por palabra
            cv2.putText(img, "Texto%d" % (k * 3 + j), (30 + 200 * j, 50 + 45 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.1, t, 3,
                        cv2.LINE_AA)
    cv2.circle(img, (700, 150), 80, (200, 80, 30), 8, cv2.LINE_AA)       # sello azul
    cv2.rectangle(img, (620, 330), (850, 420), (40, 40, 200), 8)         # sello rojo
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    pv = _vectorial.construir(img, None, modo="calco")
    colores = [c for c, _ in pv.grupos]
    tenidos = [c for c in colores if _croma_lab(c) >= 6 and max(c) - min(c) <= 30 and max(c) > 60 and max(c) < 160]
    assert not tenidos, f"colores grises con tinte inventado: {tenidos}"
    assert any(c[0] > 150 and c[2] < 100 for c in colores), "el sello azul perdió su tono"
    assert any(c[2] > 150 and c[0] < 100 for c in colores), "el sello rojo perdió su tono"

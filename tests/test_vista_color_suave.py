"""Vista suave (``recetas.vista_suave``): luminancia del original con niveles globales y color intacto; solo en papel uniforme, nunca en fotos."""
import cv2
import numpy as np

from legereocr.pre import recetas

import pytest


@pytest.fixture(autouse=True)
def _opt_in(monkeypatch):
    """LEGERE_VISTA_SUAVE es opt-in por omisión (verificación 3): estas pruebas miden su efecto, así que la encienden."""
    monkeypatch.setenv("LEGERE_VISTA_SUAVE", "1")


def _pagina(papel=(150, -40, 30), tinta=(140, 30, 40), ruido=0.0):
    """Papel verde con renglones de tinta casi isoluminante (L 150 contra 140)."""
    x = np.zeros((300, 400, 3), np.uint8)
    x[:] = (papel[0], papel[1] + 128, papel[2] + 128)
    for y in range(40, 260, 24):
        x[y:y + 8, 40:360] = (tinta[0], tinta[1] + 128, tinta[2] + 128)
    img = cv2.cvtColor(x, cv2.COLOR_LAB2BGR)
    if ruido:
        rng = np.random.default_rng(0)
        img = np.clip(img.astype(np.float32) + rng.normal(0, ruido, img.shape), 0, 255).astype(np.uint8)
    return img


def _lab(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


def test_conserva_color_y_sube_contraste():
    ref = _pagina()
    v = recetas.vista_suave(ref)
    lr, lv = _lab(ref), _lab(v)
    papel, tinta = (slice(5, 20), slice(5, 20)), (slice(42, 46), slice(60, 340))
    assert np.abs(lv[..., 1:] - lr[..., 1:]).max() < 6                       # a*, b* del original
    assert (lv[papel][..., 0].mean() - lv[tinta][..., 0].mean()) > (lr[papel][..., 0].mean() - lr[tinta][..., 0].mean()) * 1.5


def test_papel_plano_sin_ruido():
    v = recetas.vista_suave(_pagina(ruido=2.0))
    assert _lab(v)[5:20, 5:20, 0].std() < 1.0


def test_letra_clara_sobre_fondo_oscuro():
    ref = _pagina(papel=(60, 0, -40), tinta=(75, 0, -30))
    v = recetas.vista_suave(ref)
    assert _lab(v)[42:46, 60:340, 0].mean() > _lab(ref)[42:46, 60:340, 0].mean()


def test_aplica_en_documento_con_croma_falsa_y_no_en_foto(monkeypatch):
    ref = _pagina()
    salida = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB)
    salida[..., 1:] = np.clip((salida[..., 1:].astype(np.float32) - 128) * 3 + 128, 0, 255).astype(np.uint8)
    salida = cv2.cvtColor(salida, cv2.COLOR_LAB2BGR)
    assert recetas.vista_suave_aplica(ref, salida, None)
    diag = {}
    assert recetas.guarda_vista_color(ref, salida, None, diag) is not None and diag.get("vista_color_suave")
    diag = {}
    recetas.guarda_vista_color(ref, salida, None, diag, foto=True)
    assert "vista_color_suave" not in diag                                   # la foto usa su camino
    monkeypatch.setenv("LEGERE_VISTA_SUAVE", "0")
    assert not recetas.vista_suave_aplica(ref, salida, None)


def test_croma_elegida_por_el_juez_usa_vista_suave():
    ref = _pagina()
    gris = cv2.cvtColor(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    v = recetas.guarda_vista_color(ref, gris, recetas.vista_color(ref, gris[..., 0]))
    assert v is not None and np.abs(_lab(v)[..., 1:] - _lab(ref)[..., 1:]).max() < 6


def test_documento_normal_no_cambia():
    ref = np.full((300, 400, 3), 235, np.uint8)
    ref[40:48, 40:360] = 40
    salida = ref.copy(); salida[0, 0] = 200
    assert not recetas.vista_suave_aplica(ref, salida, None)
    assert recetas.guarda_vista_color(ref, salida, None) is None


def test_foto_sin_papel_uniforme_no_aplica():
    rng = np.random.default_rng(1)
    ref = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    assert not recetas.vista_suave_aplica(ref, 255 - ref, ref[..., 0:3] * 0 + 128)


def test_banda_oscura_no_se_oscurece_mas_del_tope():
    ref = _pagina(papel=(180, -30, 20), tinta=(170, 20, 30))
    ref[:60] = cv2.cvtColor(np.full((60, 400, 3), (60, 100, 150), np.uint8), cv2.COLOR_LAB2BGR)
    v = recetas.vista_suave(ref)
    bajada = _lab(ref)[10:50, 10:390, 0].mean() - _lab(v)[10:50, 10:390, 0].mean()
    assert bajada <= recetas.VISTA_SUAVE_TOPE + 2

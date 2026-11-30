"""El borde de la letra de texto sale liso (sin el temblor de ~1 px del grano y del JPEG) y las esquinas siguen en su sitio."""
import cv2
import numpy as np

from legereocr.salidas import _calco

DEFECTO = _calco.SIGMA_FINO_PX


def _escaneo_ruidoso(semilla=3):
    """Una L de trazo de 4 px y un anillo fino (letra ~24 px), con desenfoque, grano y papel claro."""
    rng = np.random.RandomState(semilla)
    cov = np.zeros((90, 160), np.float32)
    cov[20:70, 20:24] = 1.0                                   # asta de la L
    cov[66:70, 20:60] = 1.0                                   # pie de la L (esquina exterior en (20, 70))
    cv2.circle(cov, (100, 45), 16, 1.0, 3, cv2.LINE_AA)
    cov = cv2.GaussianBlur(cov, (0, 0), 0.7)
    g = 238 - 200 * cov + rng.normal(0, 14, cov.shape)
    return np.clip(np.stack([g] * 3, -1), 0, 255).astype(np.uint8)


def _muestrear(calco, por_curva=12):
    t = np.linspace(0, 1, por_curva, endpoint=False)[:, None]
    b = np.hstack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3])
    return [np.einsum("tk,ckd->ctd", b, c).reshape(-1, 2) for c in calco.contornos]


def _temblor(calco):
    """Cambios de signo de la curvatura por cada 100 px de borde (más es más ondulado)."""
    cambios, largo = 0, 0.0
    for p in _muestrear(calco):
        d = np.diff(np.vstack([p, p[:1]]), axis=0)
        ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        da = np.diff(ang)
        da = da[np.abs(da) > 1e-3]
        cambios += int((np.diff(np.sign(da)) != 0).sum())
        largo += float(np.hypot(d[:, 0], d[:, 1]).sum())
    return 100 * cambios / largo


def _calcar(sigma, monkeypatch):
    monkeypatch.setattr(_calco, "SIGMA_FINO_PX", sigma)
    return _calco.trazar(_escaneo_ruidoso(), tol=0.1, ibp=6, niveles="rejilla")


def test_el_borde_sale_mas_liso(monkeypatch):
    a = _calcar(0.0, monkeypatch)
    b = _calcar(DEFECTO, monkeypatch)
    assert DEFECTO > 0
    print(_temblor(a), _temblor(b), a.n_curvas, b.n_curvas)
    assert _temblor(b) < 0.8 * _temblor(a)
    assert b.n_curvas < a.n_curvas


def test_la_esquina_no_se_redondea(monkeypatch):
    a = _calcar(0.0, monkeypatch)
    b = _calcar(DEFECTO, monkeypatch)
    esquina = np.array([19.5, 69.5])                           # borde exterior inferior izquierdo de la L

    def dist(c):
        return min(float(np.hypot(*(p - esquina).T).min()) for p in _muestrear(c))

    assert dist(b) <= dist(a) + 0.2
    assert dist(b) < 1.0

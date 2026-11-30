"""Identidad del L0 de FFT fusionada (``desenfoque.l0_iterar``) contra el algoritmo de referencia de 3 FFT directas por iteración."""
import cv2
import numpy as np
import pytest

from legereocr.pre import desenfoque as DS
from legereocr.pre import juez_ocr as J


def _referencia(x, kernel, iteraciones, mu=0.002, lam=0.01):
    """L0 con las FFT de ``Dx``, ``Dy``, ``u``, ``gx`` y ``gy`` por separado (el código de antes de fusionar), en float64."""
    h, w = x.shape
    hk = np.zeros((h, w))
    hk[:kernel.shape[0], :kernel.shape[1]] = kernel
    H = np.fft.rfft2(np.roll(hk, (-(kernel.shape[0] // 2), -(kernel.shape[1] // 2)), axis=(0, 1)))
    dx = np.zeros((h, w))
    dx[0, 0], dx[0, 1] = -1, 1
    dy = np.zeros((h, w))
    dy[0, 0], dy[1, 0] = -1, 1
    Dx, Dy = np.fft.rfft2(dx), np.fft.rfft2(dy)
    Dd = np.abs(Dx) ** 2 + np.abs(Dy) ** 2
    HcX = np.conj(H) * np.fft.rfft2(x)
    HH = np.abs(H) ** 2
    l = x.astype(np.float64)
    alpha, beta = 2 * mu, 2 * lam
    for _ in range(iteraciones):
        u = np.where(l * l >= lam / beta, l, 0.0)
        gx, gy = np.roll(l, -1, 1) - l, np.roll(l, -1, 0) - l
        mk = (gx * gx + gy * gy) >= mu / alpha
        num = HcX + beta * np.fft.rfft2(u) + alpha * (np.conj(Dx) * np.fft.rfft2(gx * mk) + np.conj(Dy) * np.fft.rfft2(gy * mk))
        l = np.fft.irfft2(num / (HH + beta + alpha * Dd), s=x.shape)
        alpha, beta = min(alpha * 2, 4096), min(beta * 2, 4096)
    return l


def _texto_sintetico(h, w, semilla=3):
    rng = np.random.default_rng(semilla)
    x = np.zeros((h, w), np.float32)
    for _ in range(40):
        y0, x0 = rng.integers(2, h - 8), rng.integers(2, w - 14)
        x[y0:y0 + 2, x0:x0 + int(rng.integers(3, 12))] = 1.0
    return x


def _borroso(x, k):
    return cv2.filter2D(x, -1, k, borderType=cv2.BORDER_WRAP)


@pytest.mark.parametrize("motor", ["numpy", "cv2"])
@pytest.mark.parametrize("forma", [(48, 64), (45, 50), (50, 45), (27, 30)])
def test_l0_iterar_coincide_con_la_referencia_de_tres_fft(motor, forma):
    from legereocr.pre.deconvolucion import k_gauss
    kern = k_gauss(1.5)
    h, w = forma
    x = _borroso(_texto_sintetico(h, w), kern)
    H = J.espectro_k(kern, h, w)
    got = DS.l0_iterar(x, H, 5, motor=motor)
    assert got.dtype == np.float32                      # sin promociones a float64
    ref = _referencia(x, kern, 5)
    assert float(np.abs(got - ref).max()) < 1e-3


@pytest.mark.parametrize("motor", ["numpy", "cv2"])
def test_l0_iterar_lote_con_espectro_en_cache(motor):
    from legereocr.pre.deconvolucion import k_gauss
    kern = k_gauss(1.2)
    x = np.stack([_borroso(_texto_sintetico(40, 60, s), kern) for s in (1, 2, 3)])
    H = J.espectro_k(kern, 40, 60)
    a = DS.l0_iterar(x, H, 4, motor=motor)
    b = DS.l0_iterar(x, H, 4, motor=motor, Fx=DS.espectro_x(x, motor))
    assert np.array_equal(a, b)
    assert a.dtype == np.float32 and a.shape == x.shape
    for i in range(3):                                   # cada ventana del lote = la ventana sola
        assert float(np.abs(a[i] - DS.l0_iterar(x[i], H, 4, motor=motor)).max()) < 1e-5


def test_motores_dan_lo_mismo_con_capturas():
    from legereocr.pre.deconvolucion import k_gauss
    kern = k_gauss(1.5)
    x = _borroso(_texto_sintetico(64, 96), kern)[None]
    H = J.espectro_k(kern, 64, 96)
    _, sn = DS.l0_iterar(x, H, 0, capturas=(2, 4), motor="numpy")
    _, sc = DS.l0_iterar(x, H, 0, capturas=(2, 4), motor="cv2")
    assert len(sn) == len(sc) == 2
    for a, b in zip(sn, sc):
        assert float(np.abs(a - b).max()) < 1e-3


@pytest.mark.parametrize("forma", [(32, 48), (45, 50), (50, 45), (27, 27)])
def test_empaquetado_ccs_y_denominador_cerrado(forma):
    h, w = forma
    rng = np.random.default_rng(0)
    x = rng.random((h, w)).astype(np.float32)
    assert float(np.abs(DS._empaquetar(np.fft.rfft2(x), h, w) - cv2.dft(x)).max()) < 1e-3
    dx = np.zeros((h, w))
    dx[0, 0], dx[0, 1] = -1, 1
    dy = np.zeros((h, w))
    dy[0, 0], dy[1, 0] = -1, 1
    Dd = np.abs(np.fft.rfft2(dx)) ** 2 + np.abs(np.fft.rfft2(dy)) ** 2
    assert float(np.abs(DS._den_cerrado(h, w) - Dd).max()) < 1e-5
    v = rng.random((h, w)).astype(np.float32)             # conj(Dx) F(v) = F(dif(v)): la identidad que fusiona las FFT
    assert float(np.abs(np.conj(np.fft.rfft2(dx)) * np.fft.rfft2(v) - np.fft.rfft2(DS._dif(v, -1, np.empty_like(v)))).max()) < 1e-3

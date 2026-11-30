"""La blocosidad calculada en uint8 da lo mismo, al bit, que la definición original en float32."""
import numpy as np
import pytest

from legereocr.pre import jpeg


def _casos():
    rng = np.random.default_rng(7)
    yield rng.integers(0, 256, (700, 900), dtype=np.uint8)
    yield (rng.integers(0, 2, (500, 640)) * 255).astype(np.uint8)
    yield np.tile((np.arange(2000) // 8 % 2 * 60).astype(np.uint8), (1500, 1))
    yield np.full((300, 300), 200, np.uint8)
    base = rng.normal(180, 6, (1200, 900)).clip(0, 255).astype(np.uint8)
    base[:, 7::8] = np.clip(base[:, 7::8].astype(int) + 9, 0, 255)
    yield base
    yield rng.integers(0, 256, (70, 5000), dtype=np.uint8)
    yield rng.integers(0, 256, (9, 5000), dtype=np.uint8)


@pytest.mark.parametrize("columnas", [False, True])
def test_eje_igual_a_la_referencia(columnas):
    for g in _casos():
        ref = jpeg._eje_referencia(np.ascontiguousarray(g.T) if columnas else g)
        assert jpeg._eje(g, columnas=columnas) == ref

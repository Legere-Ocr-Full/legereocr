"""Percentiles uint8 por histograma: exactamente lo mismo que ``np.percentile``."""
import numpy as np
import pytest

from legereocr.percentil import percentil, percentiles_uint8


@pytest.mark.parametrize("semilla", range(6))
def test_percentil_uint8_igual_a_numpy(semilla):
    rng = np.random.default_rng(semilla)
    for n in (1, 2, 7, 100, 2501):
        for a in (rng.integers(0, 256, n).astype(np.uint8),
                  rng.choice([0, 17, 200, 255], n).astype(np.uint8),
                  np.full(n, 90, np.uint8)):
            for q in (0, 0.5, 2, 5, 12.3, 50, 80, 90, 95, 100):
                assert percentil(a, q) == float(np.percentile(a, q))


def test_percentil_no_contiguo_y_otros_tipos():
    a = np.random.default_rng(3).integers(0, 256, (40, 60)).astype(np.uint8)
    corte = a[3:30, 5:50]
    assert percentil(corte, 90) == float(np.percentile(corte, 90))
    f = corte.astype(np.float32)
    assert percentiles_uint8(f, (90,)) is None
    assert percentil(f, 90) == float(np.percentile(f, 90))

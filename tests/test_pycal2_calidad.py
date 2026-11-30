"""Gris compartido entre cobertura_tinta y huella (pycal2): mismos valores que convirtiendo cada uno por su lado."""
from __future__ import annotations

import numpy as np
import pytest

from legereocr import calidad


@pytest.mark.parametrize("forma", [(1500, 1100, 3), (700, 500, 3), (1200, 900), (900, 700, 4)])
def test_gris_compartido_igual(forma):
    rng = np.random.default_rng(3)
    img = (rng.random(forma) * 255).astype(np.uint8)
    img[200:260, 100:400] = 20
    g = calidad._gris(img)
    assert calidad.cobertura_tinta(img, g) == calidad.cobertura_tinta(img)
    assert calidad.huella(img, g) == calidad.huella(img)

"""El asta recta de la letra sale recta (sin el rizo de ~0.4 px de la captura), la curva sigue curva y la esquina no se mueve."""
import numpy as np

from legereocr.salidas import _calco

PX = 4.0                                   # rejilla por px de captura


def _asta_rizada(amp=0.3, periodo=7.0, ancho=5.0, alto=16.0, paso=0.25):
    """Rectángulo ancho x alto (px de captura) con rizo senoidal en los dos lados largos, ya remuestreado."""
    pts = []
    y = np.arange(0, alto, paso)
    pts += [(amp * np.sin(2 * np.pi * v / periodo), v) for v in y]                      # izquierdo, bajando
    x = np.arange(0, ancho, paso)
    pts += [(v, alto) for v in x]
    pts += [(ancho + amp * np.sin(2 * np.pi * v / periodo + 1.0), v) for v in y[::-1]]  # derecho, subiendo
    pts += [(v, 0.0) for v in x[::-1]]
    return np.array(pts) * PX


def _desvio_lado(p, lado):
    """Desviación máxima (px de captura) del lado respecto de su recta de mínimos cuadrados."""
    sel = p[:, 0] < 2.0 * PX if lado == "izq" else p[:, 0] > 3.0 * PX
    sel &= (p[:, 1] > 2.0 * PX) & (p[:, 1] < 14.0 * PX)
    q = p[sel]
    a, b = np.polyfit(q[:, 1], q[:, 0], 1)
    return float(np.abs(q[:, 0] - (a * q[:, 1] + b)).max()) / PX


def test_el_asta_con_rizo_queda_recta():
    p = _asta_rizada()
    assert _desvio_lado(p, "izq") > 0.25
    q = _calco._enderezar(p, PX, _calco.RECTA_LARGO_PX)
    assert _desvio_lado(q, "izq") < 0.05
    assert _desvio_lado(q, "der") < 0.05


def test_la_esquina_no_se_mueve():
    p = _asta_rizada()
    q = _calco._enderezar(p, PX, _calco.RECTA_LARGO_PX)
    assert float(np.abs(q - p).max()) / PX < 0.6          # ningún punto se corre más que el rizo
    i = int(np.argmin(np.hypot(p[:, 0], p[:, 1] - 16.0 * PX)))          # esquina inferior izquierda
    assert float(np.hypot(*(q[i] - p[i]))) / PX < 0.05


def test_la_curva_suave_no_se_aplana():
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    p = np.stack([12 * np.cos(t), 12 * np.sin(t)], 1) * PX              # círculo de radio 12 px: 7.5 px de flecha cada 6 px
    q = _calco._enderezar(p, PX, _calco.RECTA_LARGO_PX)
    assert float(np.abs(q - p).max()) / PX < 0.05


def test_se_apaga_con_largo_cero():
    p = _asta_rizada()
    assert np.array_equal(_calco._enderezar(p, PX, 0.0), p)

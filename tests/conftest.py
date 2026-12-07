"""Configuración compartida de la suite: registro de marcas y fixtures comunes."""

import ntpath
import os

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

# Las páginas sintéticas se dibujan con fuentes de Windows (por nombre o por su ruta). Fuera de Windows se usa la
# equivalente libre con las mismas métricas (Liberation, Carlito, Caladea; en Debian/Ubuntu, fonts-liberation,
# fonts-crosextra-carlito y fonts-crosextra-caladea):
# misma maqueta y mismos umbrales en los dos sistemas.
if os.name != "nt":
    _EQUIVALENTES = {
        "arial.ttf": "LiberationSans-Regular.ttf", "arialbd.ttf": "LiberationSans-Bold.ttf",
        "ariali.ttf": "LiberationSans-Italic.ttf", "arialbi.ttf": "LiberationSans-BoldItalic.ttf",
        "times.ttf": "LiberationSerif-Regular.ttf", "timesbd.ttf": "LiberationSerif-Bold.ttf",
        "cour.ttf": "LiberationMono-Regular.ttf", "courbd.ttf": "LiberationMono-Bold.ttf",
        "calibri.ttf": "Carlito-Regular.ttf", "calibrib.ttf": "Carlito-Bold.ttf",
        "cambria.ttc": "Caladea-Regular.ttf", "cambriab.ttf": "Caladea-Bold.ttf",
        # sin equivalente métrico libre: la más parecida
        "verdana.ttf": "DejaVuSans.ttf", "verdanab.ttf": "DejaVuSans-Bold.ttf", "tahoma.ttf": "DejaVuSans.ttf",
        "segoeui.ttf": "DejaVuSans.ttf", "segoeuib.ttf": "DejaVuSans-Bold.ttf", "trebuc.ttf": "DejaVuSans.ttf",
        "georgia.ttf": "DejaVuSerif.ttf", "georgiab.ttf": "DejaVuSerif-Bold.ttf", "consola.ttf": "DejaVuSansMono.ttf",
    }
    _truetype_original = ImageFont.truetype

    def _truetype_portable(font=None, size=10, *args, **kwargs):
        try:
            return _truetype_original(font, size, *args, **kwargs)
        except OSError:
            nombre = ntpath.basename(os.fspath(font)).lower() if isinstance(font, (str, os.PathLike)) else ""
            if nombre not in _EQUIVALENTES:
                raise
            return _truetype_original(_EQUIVALENTES[nombre], size, *args, **kwargs)

    ImageFont.truetype = _truetype_portable

# Dimensiones del caso patológico de RESULTADOS-v0.1 §3 (JPG de ~38 MPx):
# 6600 x 4800 = 31.7 MPx > 30 MPx, suficiente para disparar el tope de carga.
GIGANTE_ANCHO_PX = 6600
GIGANTE_ALTO_PX = 4800
GIGANTE_LINEAS = [
    "ACTA DE INICIO DEL CONTRATO",
    "Contrato No. 202600000926 de 2020",
    "Valor total: $25.000.000 de pesos",
]


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: tests lentos (cargan modelos ONNX o documentos reales)")


@pytest.fixture(scope="session")
def imagen_gigante(tmp_path_factory):
    """JPEG sintético de 31.7 MPx (6600x4800, gris), generado desde numpy.

    Reproduce el caso patológico medido en RESULTADOS-v0.1 §3 (foto de 38 MPx
    que disparaba la RAM a 1.9 GB) SIN documentos reales: lienzo numpy casi
    blanco con bandas oscuras y líneas de texto contractual grandes (legibles
    incluso tras la reducción ~0.48 del tope de carga). Sin metadatos de DPI:
    la ingesta asume 300 (página de 1584 x 1152 pt).
    """
    base = np.full((GIGANTE_ALTO_PX, GIGANTE_ANCHO_PX), 247, dtype=np.uint8)
    base[3600:3680, 400:6200] = 30           # banda oscura (estructura no trivial)
    base[4000:4080, 400:3300] = 30
    imagen = Image.fromarray(base, "L")
    dibujo = ImageDraw.Draw(imagen)
    try:
        fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 150)
    except OSError:
        fuente = ImageFont.load_default(size=150)
    for i, texto in enumerate(GIGANTE_LINEAS):
        dibujo.text((400, 500 + i * 700), texto, fill=10, font=fuente)
    ruta = tmp_path_factory.mktemp("gigante") / "foto contrato 31mpx.jpg"
    imagen.save(ruta, format="JPEG", quality=85)
    return ruta


@pytest.fixture(autouse=True)
def _sin_descarga_automatica(monkeypatch):
    """La suite nunca baja modelos sola: una carpeta vacía debe dar ``ModelosFaltantesError``.
    Las pruebas de la descarga automática fijan ``LEGERE_DESCARGA`` ellas mismas."""
    monkeypatch.setenv("LEGERE_DESCARGA", "0")

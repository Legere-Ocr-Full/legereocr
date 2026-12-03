"""Importar legereocr no debe tocar los filtros de avisos del proceso de quien lo integra."""
import subprocess
import sys


def test_importar_legereocr_no_cambia_los_filtros_de_avisos():
    codigo = (
        "import warnings\n"
        "import numpy, cv2, PIL.Image\n"  # sus filtros propios no cuentan
        "antes = list(warnings.filters)\n"
        "import legereocr, legereocr.limites, legereocr.ingesta.imagenes\n"
        "assert list(warnings.filters) == antes, 'los filtros globales cambiaron'\n"
    )
    r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]

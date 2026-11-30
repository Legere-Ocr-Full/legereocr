"""Huecos que dejaron arreglos anteriores (patrón hermano sin cubrir)."""
import numpy as np
import pikepdf
import pytest

from legereocr import Legere
from legereocr.ingesta.pdf import abrir_pikepdf


@pytest.mark.parametrize("tipo", [np.float32, np.float64, float])
def test_umbral_confianza_nan_de_numpy_se_rechaza(tipo):
    with pytest.raises(ValueError, match="NaN"):
        Legere(umbral_confianza=tipo("nan"))


def test_cli_svg_tol_nan_se_rechaza(tmp_path, capsys):
    from PIL import Image
    from legereocr import cli
    ruta = tmp_path / "a.png"
    Image.new("RGB", (20, 20), "white").save(ruta)
    codigo = cli.main(["svg", str(ruta), "-o", str(tmp_path / "a.svg"), "--tol", "nan"])
    assert codigo != 0
    assert not (tmp_path / "a.svg").exists()


def test_abrir_pikepdf_clave_bytes_no_ascii_mala_da_password_error(tmp_path):
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(100, 100))
    ruta = tmp_path / "c.pdf"
    pdf.save(ruta, encryption=pikepdf.Encryption(user="clave", owner="x", R=4))
    with pytest.raises(pikepdf.PasswordError):
        abrir_pikepdf(ruta, b"mala\xf1")



@pytest.mark.parametrize("tol", [float("nan"), float("inf"), 0, -1])
def test_construir_vectorial_rechaza_tol_no_finita_o_no_positiva(tol):
    import numpy as _np
    from legereocr.salidas._vectorial import construir
    from legereocr.tipos import Pagina, Transformacion
    pagina = Pagina(indice=0, ancho=20, alto=20, lineas=[], transformacion=Transformacion())
    with pytest.raises(ValueError, match="tol"):
        construir(_np.full((20, 20, 3), 255, _np.uint8), pagina, tol=tol)

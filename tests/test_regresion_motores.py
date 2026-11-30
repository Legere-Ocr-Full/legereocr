"""Regresiones de motores e ingesta."""
import struct

import numpy as np
import pytest
from PIL import Image

from legereocr.ingesta.imagenes import leer_frame, leer_imagen


def _ifd(o, w, h, sig, datos_off):
    ents = [(256, 3, 1, w), (257, 3, 1, h), (258, 3, 1, 8), (259, 3, 1, 1), (262, 3, 1, 1),
            (273, 4, 1, datos_off), (274, 3, 1, o), (277, 3, 1, 1), (278, 3, 1, h), (279, 4, 1, w * h)]
    b = struct.pack("<H", len(ents))
    for t, ty, c, v in ents:
        b += struct.pack("<HHII", t, ty, c, v)
    return b + struct.pack("<I", sig)


def _tiff(o, paginas, w=40, h=20):
    """TIFF sin compresión de ``paginas`` marcos; negro SOLO en el píxel almacenado (0, 0)."""
    pix = np.full((h, w), 255, np.uint8)
    pix[0, 0] = 0
    datos = pix.tobytes()
    tam = 2 + 12 * 10 + 4
    base = 8 + tam * paginas
    b = b"II*\x00" + struct.pack("<I", 8)
    for i in range(paginas):
        b += _ifd(o, w, h, 8 + tam * (i + 1) if i < paginas - 1 else 0, base + i * len(datos))
    return b + datos * paginas


# orientación EXIF -> (forma, posición del negro) tras corregir a vertical
_ESPERADO = {1: ((20, 40), (0, 0)), 2: ((20, 40), (0, 39)), 3: ((20, 40), (19, 39)),
             4: ((20, 40), (19, 0)), 5: ((40, 20), (0, 0)), 6: ((40, 20), (0, 19)),
             7: ((40, 20), (39, 19)), 8: ((40, 20), (39, 0))}


@pytest.mark.parametrize("orientacion", range(1, 9))
@pytest.mark.parametrize("marco", [0, 1])
def test_tiff_orientacion_se_aplica_una_sola_vez(tmp_path, orientacion, marco):
    ruta = tmp_path / "o.tif"
    ruta.write_bytes(_tiff(orientacion, 2))
    img = leer_imagen(ruta) if marco == 0 else leer_frame(ruta, marco)
    forma, pos = _ESPERADO[orientacion]
    assert img.shape[:2] == forma
    assert tuple(np.argwhere(img[:, :, 0] == 0)[0]) == pos


def test_tiff_16_bits_multipagina_no_satura_a_blanco(tmp_path):
    g = np.tile(np.linspace(0, 65535, 64, dtype=np.uint16), (64, 1))
    ruta = tmp_path / "m16.tif"
    Image.fromarray(g).save(ruta, save_all=True, append_images=[Image.fromarray(g // 2)])
    assert leer_frame(ruta, 1).mean() == pytest.approx(leer_frame(ruta, 0).mean() / 2, abs=2)


def test_pdf_cifrado_con_contrasena_con_acentos_se_lee(tmp_path):
    import pikepdf
    from legereocr.ingesta.pdf import abrir_pikepdf, _abrir_qpdf
    origen = tmp_path / "a.pdf"
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(200, 200))
    ruta = tmp_path / "cifrado.pdf"
    pdf.save(ruta, encryption=pikepdf.Encryption(user="contraseña", owner="o", R=4))
    with pytest.raises(pikepdf.PasswordError):
        pikepdf.open(ruta, password="contraseña")      # el comportamiento de pikepdf que motiva el arreglo
    with abrir_pikepdf(ruta, "contraseña") as p:
        assert len(p.pages) == 1
    with _abrir_qpdf(ruta, "contraseña", None) as p:
        assert len(p.pages) == 1
    with pytest.raises(pikepdf.PasswordError):
        abrir_pikepdf(ruta, "otra")


def test_pdf_buscable_abre_cifrado_con_acentos_y_error_tipado(tmp_path):
    """Las aperturas de salidas/pdf_buscable pasan por abrir_pikepdf; una clave no Latin-1 da PasswordError."""
    import pikepdf
    from legereocr.ingesta.pdf import abrir_pikepdf
    from legereocr.salidas.pdf_buscable import cifrado_del_origen
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(200, 200))
    ruta = tmp_path / "cifrado.pdf"
    pdf.save(ruta, encryption=pikepdf.Encryption(user="contraseña", owner="o", R=4))
    assert cifrado_del_origen(ruta, "contraseña") is not None
    with pytest.raises(pikepdf.PasswordError):
        abrir_pikepdf(ruta, "clave\U0001F600")

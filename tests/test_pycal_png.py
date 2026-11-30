"""Metadatos de PNG sin decodificar píxeles: iguales a los que daría Pillow."""
import io

import numpy as np
import pytest
from PIL import Image

from legereocr.ingesta import imagenes


def _png(exif=None, texto=False, dpi=None):
    im = Image.new("RGB", (64, 48), (255, 255, 255))
    kw = {}
    if dpi:
        kw["dpi"] = dpi
    if exif is not None:
        kw["exif"] = exif
    if texto:
        from PIL.PngImagePlugin import PngInfo
        info = PngInfo()
        info.add_text("k", "v")
        kw["pnginfo"] = info
    b = io.BytesIO()
    im.save(b, "PNG", **kw)
    return b.getvalue()


def _ref(datos):
    with Image.open(io.BytesIO(datos)) as im:
        o = im.getexif().get(imagenes._TAG_ORIENTACION, 1)
        d = im.info.get("dpi")
    return (o if isinstance(o, int) and 1 <= o <= 8 else 1), imagenes._dpi_valido(d)


def _exif_orientacion(valor):
    e = Image.Exif()
    e[0x0112] = valor
    return e.tobytes()


@pytest.mark.parametrize("datos", [
    _png(), _png(dpi=(300, 300)), _png(dpi=(150, 200)), _png(texto=True, dpi=(72, 72)),
    _png(exif=_exif_orientacion(6)), _png(exif=_exif_orientacion(3), dpi=(200, 200)),
])
def test_metadatos_png_igual_a_pillow(datos):
    arr = np.frombuffer(datos, dtype=np.uint8)
    assert imagenes._metadatos(arr) == _ref(datos)


def test_png_con_exif_o_texto_cae_a_pillow():
    assert imagenes._metadatos_png(lambda p, n: _png(exif=_exif_orientacion(6))[p:p + n], 10**6) is None
    d = _png(texto=True)
    assert imagenes._metadatos_png(lambda p, n: d[p:p + n], len(d)) is None
    d = _png(dpi=(300, 300))
    assert imagenes._metadatos_png(lambda p, n: d[p:p + n], len(d)) is not None


def test_png_truncado_cae_a_pillow():
    d = _png()
    assert imagenes._metadatos_png(lambda p, n: d[p:p + n], len(d) - 20) is None


def test_png_con_demasiados_chunks_cae_a_pillow(monkeypatch):
    """Entrada hostil: más chunks que ``MAX_CHUNKS_PNG`` no se recorren en Python; manda Pillow."""
    import struct
    import zlib
    monkeypatch.setattr(imagenes, "MAX_CHUNKS_PNG", 50)

    def chunk(tipo, datos=b""):
        return struct.pack(">I", len(datos)) + tipo + datos + struct.pack(">I", zlib.crc32(tipo + datos))
    ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
    cuerpo = b"".join(chunk(b"abCd") for _ in range(60))
    d = imagenes._FIRMA_PNG + ihdr + cuerpo + chunk(b"IEND")
    assert imagenes._metadatos_png(lambda p, n: d[p:p + n], len(d)) is None
    pocos = imagenes._FIRMA_PNG + ihdr + b"".join(chunk(b"abCd") for _ in range(10)) + chunk(b"IEND")
    assert imagenes._metadatos_png(lambda p, n: pocos[p:p + n], len(pocos)) is not None


def _chunk_crc(tipo, datos, crc=None):
    import struct
    import zlib
    c = zlib.crc32(tipo + datos) & 0xffffffff if crc is None else crc
    return struct.pack(">I", len(datos)) + tipo + datos + struct.pack(">I", c)


def _png_con(extra_antes_idat):
    import io
    from PIL import Image
    b = io.BytesIO()
    Image.new("L", (4, 4), 128).save(b, "PNG")
    base = b.getvalue()
    return base[:33] + extra_antes_idat + base[33:]


def test_verificacion_pHYs_con_crc_malo_no_da_dpi():
    """Pillow descarta el DPI si el CRC del pHYs falla; el atajo debe ceder a Pillow (None) y no inventar 72 dpi."""
    import struct
    from legereocr.ingesta import imagenes
    ph = struct.pack(">IIB", 2835, 2835, 1)
    malo = np.frombuffer(_png_con(_chunk_crc(b"pHYs", ph, crc=12345)), np.uint8)
    assert imagenes._metadatos_png(lambda p, n: malo[p:p + n].tobytes(), malo.size) is None
    assert imagenes._metadatos(malo) == (1, None)
    bueno = np.frombuffer(_png_con(_chunk_crc(b"pHYs", ph)), np.uint8)
    assert imagenes._metadatos(bueno) == (1, 72.009)


def test_verificacion_gAMA_truncado_cede_a_pillow():
    from legereocr.ingesta import imagenes
    d = np.frombuffer(_png_con(_chunk_crc(b"gAMA", b"\0\0")), np.uint8)
    assert imagenes._metadatos_png(lambda p, n: d[p:p + n].tobytes(), d.size) is None

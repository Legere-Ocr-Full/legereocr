"""El almacén de imágenes por página acota la RAM sin cambiar lo que leen los escritores."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from legereocr.almacen_imagenes import AlmacenImagenes
from legereocr.ingesta.pdf import ImagenNativa


def _imagen(semilla: int, forma=(120, 90, 3)) -> np.ndarray:
    return np.random.default_rng(semilla).integers(0, 256, forma, dtype=np.uint8)


def test_bajo_el_presupuesto_quedan_en_ram_tal_cual():
    almacen = AlmacenImagenes(presupuesto_bytes=10 ** 9)
    imagen = _imagen(1)
    almacen[0] = imagen
    assert almacen.get(0) is imagen
    assert almacen.en_disco() == 0 and len(almacen) == 1 and 0 in almacen


def test_sobre_el_presupuesto_desborda_a_disco_sin_perdida():
    imagenes = {i: _imagen(i) for i in range(5)}
    gris = _imagen(9, (50, 40))
    with AlmacenImagenes(presupuesto_bytes=2 * imagenes[0].nbytes) as almacen:
        for i, imagen in imagenes.items():
            almacen[i] = imagen
        almacen[7] = gris
        assert almacen.en_disco() == 4 and len(almacen) == 6
        for i, imagen in imagenes.items():
            assert np.array_equal(almacen[i], imagen)
        assert np.array_equal(almacen.get(7), gris) and almacen.get(7).ndim == 2
        assert almacen.get(99) is None and 99 not in almacen
        directorio = Path(almacen._dir.name)
        assert directorio.exists()
    assert not directorio.exists()        # cerrar() borra el desborde


def test_desborde_conserva_las_reglas_de_una_imagen_nativa():
    nativa = _imagen(3).view(ImagenNativa)
    nativa.reglas_px = ((1.0, 2.0, 50.0, 2.0),)
    with AlmacenImagenes(presupuesto_bytes=0) as almacen:
        almacen[0] = nativa
        leida = almacen[0]
        assert isinstance(leida, ImagenNativa)
        assert leida.reglas_px == ((1.0, 2.0, 50.0, 2.0),)
        assert np.array_equal(np.asarray(leida), np.asarray(nativa))


def test_reasignar_una_pagina_no_deja_rastro():
    with AlmacenImagenes(presupuesto_bytes=0) as almacen:
        almacen[0] = _imagen(1)
        almacen[0] = _imagen(2)
        assert len(almacen) == 1
        assert len(list(Path(almacen._dir.name).iterdir())) == 1
        assert np.array_equal(almacen[0], _imagen(2))


def test_sin_disco_sigue_en_ram_y_avisa_una_vez(monkeypatch, caplog):
    def lleno(ruta, *a, **k):
        Path(ruta).write_bytes(b"parcial")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(np, "save", lleno)
    with AlmacenImagenes(presupuesto_bytes=0) as almacen:
        for i in range(3):
            almacen[i] = _imagen(i)
        assert almacen.en_disco() == 0 and len(almacen) == 3
        assert all(np.array_equal(almacen[i], _imagen(i)) for i in range(3))
        assert not list(Path(almacen._dir.name).iterdir())    # sin restos del intento
    assert sum("sin espacio" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.slow
def test_transcrito_y_word_iguales_con_todo_desbordado(tmp_path, monkeypatch):
    """Con presupuesto 0 todas las páginas pasan por disco y la salida no cambia."""
    import pikepdf
    import pypdfium2 as pdfium

    from legereocr import Legere, almacen_imagenes

    origen = Path(__file__).resolve().parent.parent / "ejemplos" / "registro_tabla_escaneado.pdf"

    def resumen(pdf_ruta, docx_ruta):
        documento = pdfium.PdfDocument(str(pdf_ruta))
        try:
            texto = [documento[i].get_textpage().get_text_range() for i in range(len(documento))]
        finally:
            documento.close()
        with pikepdf.open(pdf_ruta) as k:
            imagenes = [sorted(p.Resources.get("/XObject", {}).keys()) for p in k.pages]
        import docx
        w = docx.Document(str(docx_ruta))
        return (texto, imagenes, [p.text for p in w.paragraphs], len(w.tables),
                len(w.inline_shapes))

    with Legere() as ocr:
        ocr.pdf_transcrito(origen, tmp_path / "ram.pdf")
        ocr.word(origen, tmp_path / "ram.docx")
        monkeypatch.setattr(almacen_imagenes, "PRESUPUESTO_RAM_BYTES", 0)
        ocr.pdf_transcrito(origen, tmp_path / "disco.pdf")
        ocr.word(origen, tmp_path / "disco.docx")
    assert (resumen(tmp_path / "ram.pdf", tmp_path / "ram.docx")
            == resumen(tmp_path / "disco.pdf", tmp_path / "disco.docx"))

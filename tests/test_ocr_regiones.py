"""Tres salidas por página con imágenes: nativa pura, nativa + OCR de regiones, OCR completo."""

import io

import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr import ingesta
from tests.test_ingesta_hibrida import _jpg, _pdf, _primera


def _diagrama(textos=("Oficina de planeacion", "Proceso de atencion al usuario"), ancho=1200, alto=900):
    """JPEG de 400x300 pt con texto de verdad dentro (un diagrama)."""
    im = Image.new("L", (ancho, alto), 255)
    dib = ImageDraw.Draw(im)
    fuente = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 64)
    dib.rectangle((10, 10, ancho - 10, alto - 10), outline=0, width=4)
    for k, t in enumerate(textos):
        dib.text((60, 150 + 250 * k), t, font=fuente, fill=0)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=95)
    return buf.getvalue(), (ancho, alto)


def test_diagrama_con_texto_es_nativa_con_una_region(tmp_path):
    ruta = _pdf(tmp_path / "diagrama.pdf", [(100, 250, 400, 300)], jpg=_diagrama())
    pagina = _primera(ruta)
    assert pagina.texto_nativo is not None and pagina.lineas_nativas
    assert len(pagina.regiones_ocr) == 1
    x0, y0, x1, y1 = pagina.regiones_ocr[0]
    assert 100 / 612 - 0.03 <= x0 and x1 <= 500 / 612 + 0.03 and y0 < y1
    assert not pagina.imagen_cargada


def test_sin_la_variable_rige_la_regla_binaria(tmp_path, monkeypatch):
    ruta = _pdf(tmp_path / "diagrama.pdf", [(100, 250, 400, 300)], jpg=_diagrama())
    monkeypatch.setenv("LEGERE_OCR_REGIONES", "0")
    pagina = _primera(ruta)
    assert pagina.texto_nativo is not None and pagina.regiones_ocr is None


def test_sellos_oscuros_grandes_no_mandan_la_pagina_a_ocr(tmp_path):
    sello, _ = _jpg(banda=(10, 10, 110, 150))
    cajas = [(30, 60, 180, 200), (250, 60, 180, 200), (30, 300, 180, 200), (250, 300, 180, 200)]
    pagina = _primera(_pdf(tmp_path / "sellos.pdf", cajas, jpg=_jpg(banda=(10, 10, 110, 150))))
    assert pagina.texto_nativo is not None
    assert pagina.regiones_ocr is None or all(
        (x1 - x0) * (y1 - y0) < 0.25 for x0, y0, x1, y1 in pagina.regiones_ocr)


def test_escaneo_con_un_renglon_tecleado_sigue_en_ocr_completo(tmp_path):
    pagina = _primera(_pdf(tmp_path / "escaneo.pdf", [(0, 0, 612, 792)], texto_xy=(72, 40)))
    assert pagina.texto_nativo is None and pagina.regiones_ocr is None
    assert pagina.imagen_cargada


def test_marca_de_agua_clara_no_pide_regiones(tmp_path):
    fondo = _jpg(nivel=240, barras=False)
    pagina = _primera(_pdf(tmp_path / "agua.pdf", [(0, 0, 612, 792)], jpg=fondo, texto_antes=True))
    assert pagina.texto_nativo is not None and pagina.regiones_ocr is None


def test_sin_geometria_nativa_se_conserva_la_regla_de_antes(tmp_path, monkeypatch):
    from legereocr.ingesta import pdf
    monkeypatch.setattr(pdf, "_extraer_lineas_nativas", lambda *a, **k: None)
    ruta = _pdf(tmp_path / "d.pdf", [(100, 250, 400, 300)], jpg=_diagrama())
    pagina = _primera(ruta)
    assert pagina.texto_nativo is not None and pagina.regiones_ocr is None      # < 30 %: como antes


def test_diagrama_grande_que_la_regla_binaria_mandaba_a_ocr_sigue_en_ocr_completo(tmp_path, monkeypatch):
    # 500x400 pt = 41 % de la página: antes iba entera a OCR y su capa nativa suele salir mal ordenada
    ruta = _pdf(tmp_path / "grande.pdf", [(50, 200, 500, 400)], jpg=_diagrama(ancho=1250, alto=1000))
    pagina = _primera(ruta)
    assert pagina.texto_nativo is None and pagina.regiones_ocr is None and pagina.imagen_cargada
    monkeypatch.setenv("LEGERE_OCR_REGIONES_DESDE_OCR", "1")
    pagina = _primera(ruta)
    assert pagina.texto_nativo is not None and len(pagina.regiones_ocr) == 1


def test_pie_con_logo_y_tira_lateral_no_son_regiones(tmp_path):
    pie = _pdf(tmp_path / "pie.pdf", [(100, 30, 300, 60)], jpg=_diagrama(ancho=1200, alto=180))
    assert _primera(pie).regiones_ocr is None
    tira = _pdf(tmp_path / "tira.pdf", [(30, 100, 40, 600)], jpg=_diagrama(ancho=100, alto=1500))
    assert _primera(tira).regiones_ocr is None


def test_mobiliario_de_pagina():
    from legereocr.ingesta.pdf import _es_mobiliario
    assert _es_mobiliario((0.1, 0.86, 0.5, 0.91), 612, 792)           # pie pequeño
    assert _es_mobiliario((0.05, 0.1, 0.12, 0.9), 612, 792)           # tira alta y estrecha
    assert not _es_mobiliario((0.1, 0.55, 0.9, 0.95), 612, 792)       # diagrama grande que llega al pie
    assert not _es_mobiliario((0.1, 0.3, 0.6, 0.6), 612, 792)


@pytest.mark.slow
def test_e2e_texto_de_la_imagen_aparece_y_el_nativo_queda_intacto(tmp_path, monkeypatch):
    from legereocr import Legere

    ruta = _pdf(tmp_path / "diagrama.pdf", [(100, 250, 400, 300)], jpg=_diagrama())
    try:
        ocr = Legere(perfil="minimo")
    except Exception as exc:
        pytest.skip(f"sin modelos: {exc}")
    with ocr:
        monkeypatch.setenv("LEGERE_OCR_REGIONES", "0")
        base = ocr._procesar_pagina(_primera(ruta))
        monkeypatch.delenv("LEGERE_OCR_REGIONES")
        try:
            pagina = ocr._procesar_pagina(_primera(ruta))
        except Exception as exc:
            if type(exc).__name__ == "ModelosFaltantesError":
                pytest.skip("sin modelos")
            raise
    assert pagina.origen_texto == "nativo"
    nativas = [l.texto for l in pagina.lineas if l.confianza == 1.0]
    assert nativas == [l.texto for l in base.lineas]                           # el nativo, idéntico y en orden
    texto = " ".join(l.texto.lower() for l in pagina.lineas if l.confianza < 1.0)
    assert "planeacion" in texto and "atencion" in texto
    assert pagina.diagnostico["regiones_ocr"]["n_lineas"] >= 2


@pytest.mark.slow
def test_e2e_sellos_oscuros_dejan_el_nativo_identico_y_sin_lineas_basura(tmp_path, monkeypatch):
    from legereocr import Legere

    cajas = [(30, 60, 180, 200), (250, 60, 180, 200), (30, 300, 180, 200), (250, 300, 180, 200)]
    ruta = _pdf(tmp_path / "sellos.pdf", cajas, jpg=_jpg(banda=(10, 10, 110, 150)))
    try:
        ocr = Legere(perfil="minimo")
    except Exception as exc:
        pytest.skip(f"sin modelos: {exc}")
    with ocr:
        monkeypatch.setenv("LEGERE_OCR_REGIONES", "0")
        base = ocr._procesar_pagina(_primera(ruta))
        monkeypatch.delenv("LEGERE_OCR_REGIONES")
        pagina = ocr._procesar_pagina(_primera(ruta))
    assert pagina.origen_texto == "nativo"
    assert [l.texto for l in pagina.lineas if l.confianza == 1.0] == [l.texto for l in base.lineas]
    assert [l for l in pagina.lineas if l.confianza < 1.0] == []


@pytest.mark.slow
def test_e2e_texto_nativo_dibujado_sobre_la_imagen_no_se_mezcla_con_el_de_la_region(tmp_path, monkeypatch):
    """La imagen trae texto propio y la capa nativa dibuja otro renglón ENCIMA de ella (el render de la región lo
    contiene también): el nativo queda idéntico y ninguna línea ni palabra de OCR se mezcla con él."""
    from legereocr import Legere

    ruta = _pdf(tmp_path / "encima.pdf", [(100, 250, 400, 300)], jpg=_diagrama(), texto_xy=(110, 445), tam=10,
                texto="Cuadro de referencia numero 202600000926 anexo al esquema general")
    try:
        ocr = Legere(perfil="minimo")
    except Exception as exc:
        pytest.skip(f"sin modelos: {exc}")
    with ocr:
        monkeypatch.setenv("LEGERE_OCR_REGIONES", "0")
        base = ocr._procesar_pagina(_primera(ruta))
        monkeypatch.delenv("LEGERE_OCR_REGIONES")
        try:
            pagina = ocr._procesar_pagina(_primera(ruta))
        except Exception as exc:
            if type(exc).__name__ == "ModelosFaltantesError":
                pytest.skip("sin modelos")
            raise
    assert pagina.origen_texto == "nativo"
    nativas = [l for l in pagina.lineas if l.confianza == 1.0]
    assert [l.texto for l in nativas] == [l.texto for l in base.lineas]
    palabras_nativas = {w.lower() for l in nativas for w in l.texto.split() if len(w) >= 5}
    for l in pagina.lineas:
        if l.confianza < 1.0:
            assert not (set(l.texto.lower().split()) & palabras_nativas), l.texto
            for n in nativas:
                ancho = min(l.caja[2], n.caja[2]) - max(l.caja[0], n.caja[0])
                alto = min(l.caja[3], n.caja[3]) - max(l.caja[1], n.caja[1])
                assert not (ancho > 0 and alto > 0), (l.texto, n.texto)
    texto = " ".join(l.texto.lower() for l in pagina.lineas if l.confianza < 1.0)
    assert "planeacion" in texto and "atencion" in texto

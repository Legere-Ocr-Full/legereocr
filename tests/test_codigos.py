"""Códigos QR y de barras: lectura, saneado del contenido hostil y degradación sin zxing-cpp."""
from __future__ import annotations

import sys

import cv2
import numpy as np
import pytest

from legereocr import codigos
from legereocr.tipos import Pagina, Transformacion

zx = pytest.importorskip("zxingcpp")


def _pagina_con(codigo: np.ndarray, x=300, y=900, ancho=1240, alto=1754) -> np.ndarray:
    pag = np.full((alto, ancho), 255, np.uint8)
    h, w = codigo.shape[:2]
    pag[y:y + h, x:x + w] = codigo
    return pag


def _gen(fmt, texto, scale=4):
    b = zx.create_barcode(texto, getattr(zx.BarcodeFormat, fmt))
    img = np.asarray(zx.write_barcode_to_image(b, scale=scale))
    img = img[:, :, 0] if img.ndim == 3 else img
    return cv2.copyMakeBorder(img, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)


@pytest.mark.parametrize("fmt,texto", [
    ("QRCode", "202600000926"), ("EAN13", "590123412345"), ("Code128", "ABC-202600000926"),
    ("DataMatrix", "202600000926"), ("PDF417", "202600000926 prueba"),
])
def test_lee_cada_simbologia_con_tipo_texto_y_caja(fmt, texto):
    pag = _pagina_con(_gen(fmt, texto))
    cods = codigos.leer_codigos(pag)
    assert len(cods) == 1
    c = cods[0]
    assert c.tipo == fmt
    assert c.texto.replace(" ", "").startswith(texto.replace(" ", "")[:12])
    x0, y0, x1, y1 = c.caja
    assert 300 <= x0 < x1 <= 300 + pag.shape[1] and 900 <= y0 < y1 < pag.shape[0]


def test_qr_girado_y_reducido():
    qr = _gen("QRCode", "202600000926")
    m = cv2.getRotationMatrix2D((qr.shape[1] / 2, qr.shape[0] / 2), 12, 0.5)
    g = cv2.warpAffine(qr, m, (qr.shape[1], qr.shape[0]), borderValue=255)
    assert [c.texto for c in codigos.leer_codigos(_pagina_con(g))] == ["202600000926"]


def test_pagina_sin_codigos_no_inventa():
    pag = np.full((600, 800), 255, np.uint8)
    for k in range(10):
        cv2.putText(pag, "texto de prueba 12345", (20, 40 + 40 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    assert codigos.leer_codigos(pag) == []


def test_imagen_vacia_o_degenerada_no_lanza():
    assert codigos.leer_codigos(np.zeros((0, 0), np.uint8)) == []
    assert codigos.leer_codigos(np.zeros((3, 3, 3), np.uint8)) == []


def test_sanear_quita_controles_bidi_y_acota():
    t, trunc = codigos.sanear("a\x00b\x1b[31mc\u202ed\r\nfin")
    assert "\x00" not in t and "\x1b" not in t and "\u202e" not in t and not trunc
    assert t.startswith("ab[31mcd")
    largo, trunc = codigos.sanear("x" * (codigos.MAX_TEXTO + 50))
    assert trunc and len(largo) == codigos.MAX_TEXTO


def test_contenido_hostil_se_sanea_en_la_lectura():
    hostil = "https://ejemplo.invalid/\u202etxt.exe " + "A" * 10
    pag = _pagina_con(_gen("QRCode", hostil))
    c = codigos.leer_codigos(pag)[0]
    assert "\u202e" not in c.texto and c.texto.startswith("https://ejemplo.invalid/")


def test_anotar_pagina_deja_dicts_serializables():
    import json
    p = Pagina(0, 1240, 1754, [], Transformacion())
    codigos.anotar_pagina(p, _pagina_con(_gen("QRCode", "202600000926")))
    d = p.diagnostico["codigos"]
    assert d[0]["tipo"] == "QRCode" and d[0]["motor"] == "zxing" and len(d[0]["caja"]) == 4
    json.dumps(d)
    p2 = Pagina(1, 100, 100, [], Transformacion())
    codigos.anotar_pagina(p2, np.full((100, 100), 255, np.uint8))
    assert "codigos" not in p2.diagnostico


def test_sin_zxing_cae_a_cv2_solo_qr(monkeypatch):
    monkeypatch.setitem(sys.modules, "zxingcpp", None)             # import falla -> ImportError
    assert not codigos.disponible()
    pag = _pagina_con(_gen("QRCode", "202600000926", scale=6))
    cods = codigos.leer_codigos(pag)
    assert [(c.motor, c.texto) for c in cods] == [("cv2", "202600000926")]
    assert codigos.leer_codigos(_pagina_con(_gen("Code128", "ABC123"))) == []


def test_limite_de_codigos_por_pagina(monkeypatch):
    monkeypatch.setattr(codigos, "MAX_CODIGOS", 2)
    pag = np.full((900, 1240), 255, np.uint8)
    for k in range(4):
        q = _gen("QRCode", f"2026000009{k}6")
        pag[20:20 + q.shape[0], 20 + k * 300:20 + k * 300 + q.shape[1]] = q
    assert len(codigos.leer_codigos(pag)) <= 2


def test_activacion_por_entorno(monkeypatch):
    monkeypatch.delenv("LEGERE_CODIGOS", raising=False)
    assert not codigos.codigos_activos(False) and codigos.codigos_activos(True)
    monkeypatch.setenv("LEGERE_CODIGOS", "1")
    assert codigos.codigos_activos(False)
    monkeypatch.setenv("LEGERE_CODIGOS", "0")
    assert not codigos.codigos_activos(True)


@pytest.mark.slow
def test_e2e_pipeline_lee_el_qr_y_el_folio(tmp_path):
    """Un PDF de 4 páginas con folio y un QR en la 2.ª: `Legere(codigos=True)` los deja en el diagnóstico."""
    from PIL import Image, ImageDraw, ImageFont

    from legereocr import Legere

    fuente = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 30)
    cuerpo = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 26)
    paginas = []
    for i in range(4):
        im = Image.new("RGB", (1240, 1754), "white")
        d = ImageDraw.Draw(im)
        for k in range(8):
            d.text((120, 150 + 42 * k), "Contrato de servicio objeto valor plazo", font=cuerpo, fill=(20, 20, 20))
        d.text((600, 1680), f"Página {i + 1} de 4", font=fuente, fill=(20, 20, 20))
        if i == 1:
            qr = Image.fromarray(_gen("QRCode", "202600000926", scale=5)).convert("RGB")
            im.paste(qr, (500, 700))
        paginas.append(im)
    ruta = tmp_path / "doc.pdf"
    paginas[0].save(ruta, "PDF", save_all=True, append_images=paginas[1:], resolution=150)
    try:
        ocr = Legere(perfil="minimo", codigos=True)
    except Exception as exc:
        pytest.skip(f"sin modelos: {exc}")
    with ocr:
        try:
            doc = ocr.analizar(str(ruta), relaciones=False)
        except Exception as exc:
            if type(exc).__name__ == "ModelosFaltantesError":
                pytest.skip("sin modelos")
            raise
    assert [c["texto"] for c in doc.paginas[1].diagnostico["codigos"]] == ["202600000926"]
    assert "codigos" not in doc.paginas[0].diagnostico
    assert [p.diagnostico["folio"]["valor"] for p in doc.paginas] == [1, 2, 3, 4]
    assert doc.diagnostico["foliacion"]["estado"] == "ok"
    assert doc.diagnostico["foliacion"]["series"][0]["total_declarado"] == 4

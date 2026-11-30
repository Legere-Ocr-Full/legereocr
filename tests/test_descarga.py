"""Tests de legereocr.motores.descarga: registro, charset y verificación (sin red)."""

from pathlib import Path

import pytest

from legereocr.motores import descarga

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()


def test_registro_bien_formado():
    """Cada entrada del registro tiene espejos, tamaño y rol coherentes."""
    assert set(descarga.REGISTRO) == {"det_mobile", "det_server", "det_v6_medium", "rec_latin",
                                      "ori_linea", "ori_pagina",
                                      "layout_s", "layout_v3", "uvdoc", "tabla_slanet",
                                      "rec_korean", "rec_eslav", "rec_cyrillic", "rec_arabic",
                                      "rec_devanagari", "rec_th", "rec_el", "rec_ta", "rec_te", "rec_latin_ext",
                                      "rec_zh", "rec_zh_server",
                                      # catálogo (benchmark/catalogo)
                                      "det_v6_small", "det_v6_tiny", "rec_v6_tiny",
                                      "rec_v6_small", "rec_v6_medium", "rec_v5_server", "rec_v6_medium_cjk",
                                      # tablas opcionales (estructura XL de Paddle)
                                      "tabla_slanext_wired", "tabla_slanext_wireless", "tabla_clasificador",
                                      "tabla_celdas_wired", "tabla_celdas_wireless",
                                      # detector de región de tablas alternativo (PP-DocLayout_plus-L)
                                      "layout_l"}
    for clave, modelo in descarga.REGISTRO.items():
        assert modelo.espejos, clave
        assert modelo.bytes_esperados > 100_000, clave
        assert modelo.archivo.endswith(".onnx"), clave
        for espejo in modelo.espejos:
            assert espejo.url.startswith("https://"), clave
            if espejo.sha256 is not None:
                assert len(espejo.sha256) == 64, clave
    # Los modelos de tablas son opcionales: su fallo jamás bloquea el OCR base.
    assert descarga.REGISTRO["layout_s"].opcional
    assert descarga.REGISTRO["tabla_slanet"].opcional


def test_validar_charset_espanol():
    completo = list("abcáéíóúñÑÁÉÍÓÚüÜ¿¡") + ["A", "1"]
    assert descarga.validar_charset_espanol(completo) == []
    sin_acentos = list("abcdefn")
    faltan = descarga.validar_charset_espanol(sin_acentos)
    assert "á" in faltan and "ñ" in faltan and "¿" in faltan


def test_charset_roundtrip_con_espacio(tmp_path):
    """El espacio como entrada final sobrevive a escritura y lectura."""
    entradas = ["a", "b", " "]
    ruta = tmp_path / "charset.txt"
    ruta.write_text("\n".join(entradas) + "\n", encoding="utf-8", newline="\n")
    assert descarga._leer_charset(ruta) == entradas


def test_shape_prueba_respeta_dims_fijas():
    class _Entrada:
        shape = ["batch", 3, 80, 160]
    assert descarga._shape_prueba(_Entrada(), "orientacion_linea") == [1, 3, 80, 160]

    class _Dinamica:
        shape = ["n", 3, "h", "w"]
    assert descarga._shape_prueba(_Dinamica(), "reconocimiento") == [1, 3, 48, 320]


def test_ruta_modelo():
    ruta = descarga.ruta_modelo("det_mobile", "modelos")
    assert ruta == Path("modelos") / "ch_PP-OCRv5_det_mobile.onnx"
    with pytest.raises(KeyError):
        descarga.descargar("clave_inexistente")


@pytest.mark.skipif(not (MODELOS / "latin_PP-OCRv5_rec_mobile.onnx").exists(),
                    reason="modelo rec_latin no descargado")
def test_charset_embebido_del_modelo_real():
    """El ONNX rec_latin descargado embebe un charset apto para español."""
    entradas = descarga.extraer_charset(MODELOS / "latin_PP-OCRv5_rec_mobile.onnx")
    assert entradas is not None
    assert len(entradas) == 502
    assert descarga.validar_charset_espanol(entradas) == []


@pytest.mark.skipif(not (MODELOS / "manifest.json").exists(),
                    reason="manifest no generado")
def test_manifest_refleja_archivos_reales():
    import hashlib
    import json

    manifest = json.loads((MODELOS / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["modelos"], "manifest sin modelos"
    for clave, datos in manifest["modelos"].items():
        ruta = MODELOS / datos["archivo"]
        assert ruta.exists(), clave
        assert ruta.stat().st_size == datos["bytes"], clave
        sha = hashlib.sha256(ruta.read_bytes()).hexdigest()
        assert sha == datos["sha256"], clave
    charset = manifest.get("charset_rec_latin")
    assert charset and charset["incluye_espanol"] and not charset["faltantes"]


def test_det_v6_medium_hash_fijado_en_codigo():
    """El ONNX de v6 viaja con sha256 fijado, HTTPS y opcional (opt-in)."""
    m = descarga.REGISTRO["det_v6_medium"]
    assert m.opcional and m.rol == "deteccion"
    assert len(m.sha256_conocidos) == 1
    assert all(e.url.startswith("https://huggingface.co/PaddlePaddle/") for e in m.espejos)
    assert descarga.sha256_conocidos_de_archivo(m.archivo) == m.sha256_conocidos


def test_uvdoc_registrado_con_el_mismo_sha_que_la_carga():
    """El hash del registro y el que pre/foto.py exige al cargar son el mismo."""
    from legereocr.pre import foto

    modelo = descarga.REGISTRO["uvdoc"]
    assert modelo.archivo == foto.UVDOC_ARCHIVO and modelo.opcional
    assert modelo.sha256_conocidos == {foto.UVDOC_SHA256}
    assert all(e.sha256 == foto.UVDOC_SHA256 for e in modelo.espejos)
    assert "/3bcf535371727d11e783101f79a504c68848aae3/" in modelo.espejos[0].url

"""idioma=: mapa idioma → reconocedor, registro de modelos por idioma y charset verificado (sin red)."""

import dataclasses
import hashlib
from pathlib import Path

import pytest

from legereocr import Legere
from legereocr.motores import descarga
from legereocr.perfiles import IDIOMAS, rec_para_idioma

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
# reconocedores por idioma; los del catálogo (charset_filtro="latin") se prueban en test_catalogo.py
MULTI = [c for c, m in descarga.REGISTRO.items() if m.charset_yml_url and not m.charset_filtro]


def test_registro_de_idiomas_bien_formado():
    assert len(MULTI) == 13
    for clave in MULTI:
        m = descarga.REGISTRO[clave]
        assert m.rol == "reconocimiento" and m.opcional
        assert m.charset_yml_url.startswith("https://huggingface.co/PaddlePaddle/")
        assert m.espejos[0].sha256 in m.sha256_conocidos           # onnx fijado en código
        assert len(m.charset_yml_sha256) == 64 and len(m.charset_sha256) == 64
        # fijado a un commit (no a "main"): el binario medido es el que se descarga
        assert "/resolve/main/" not in m.espejos[0].url
        assert descarga.nombre_charset(clave) == f"{clave.removesuffix('_cjk')}_charset.txt"
    assert descarga.nombre_charset("rec_latin") == "rec_latin_charset.txt"


def test_todo_idioma_apunta_a_un_reconocedor_del_registro():
    for cod, clave in IDIOMAS.items():
        assert clave in descarga.REGISTRO, cod
        assert descarga.REGISTRO[clave].rol == "reconocimiento"
    assert set(IDIOMAS.values()) == {"rec_latin", *(set(MULTI) - {"rec_zh", "rec_zh_server"})}   # rec_zh y rec_zh_server solo por rec_modelo=


def test_espanol_y_latinos_siguen_con_rec_latin():
    for cod in ("es", "en", "fr", "de", "pt", "it", "ca", "pl"):
        assert rec_para_idioma(cod) == "rec_latin", cod


def test_latinos_con_letras_fuera_del_diccionario_usan_rec_latin_ext():
    """rec_latin (502 entradas) no trae letras de vi, lv, mt, ro...; el ONNX oficial vigente (836) sí."""
    for cod in ("vi", "az", "is", "lt", "lv", "mt", "ro", "tr"):
        assert rec_para_idioma(cod) == "rec_latin_ext", cod


def test_codigos_de_paddle_que_antes_faltaban():
    esperado = {"ku": "rec_latin", "pi": "rec_latin", "rs_latin": "rec_latin", "kaa": "rec_cyrillic",
                "sah": "rec_cyrillic", "lez": "rec_cyrillic", "mai": "rec_devanagari",
                "bho": "rec_devanagari", "bal": "rec_arabic", "rs_cyrillic": "rec_cyrillic"}
    for cod, clave in esperado.items():
        assert rec_para_idioma(cod) == clave, cod


def test_sustituciones_de_letras_parecidas():
    from legereocr.perfiles import sustituciones_idioma
    assert sustituciones_idioma("az") == sustituciones_idioma("AZ") and sustituciones_idioma("az")["ǝ"] == "ə"
    assert sustituciones_idioma("os")["æ"] == "ӕ"
    assert sustituciones_idioma("es") is None and sustituciones_idioma(None) is None


def test_idiomas_no_latinos_usan_su_modelo():
    esperado = {"ko": "rec_korean", "ru": "rec_eslav", "uk": "rec_eslav", "bg": "rec_cyrillic",
                "ar": "rec_arabic", "fa": "rec_arabic", "hi": "rec_devanagari", "th": "rec_th",
                "el": "rec_el", "ta": "rec_ta", "te": "rec_te"}
    for cod, clave in esperado.items():
        assert rec_para_idioma(cod) == clave, cod


def test_chino_y_japones_usan_el_rec_v6_medium_con_charset_completo():
    for cod in ("zh", "ja", "zh-tw", "zh-TW", "zh_hant", "ZH-hk"):
        assert rec_para_idioma(cod) == "rec_v6_medium_cjk", cod
    assert rec_para_idioma("zh-CN") == "rec_v6_medium_cjk"      # región no listada: cae a «zh»
    m = descarga.REGISTRO["rec_v6_medium_cjk"]
    assert m.archivo == descarga.REGISTRO["rec_v6_medium"].archivo == "PP-OCRv6_medium_rec.onnx"
    assert m.charset_filtro == ""                                # sin filtro a latín: lee ideogramas
    assert descarga.nombre_charset("rec_v6_medium_cjk") == descarga.nombre_charset("rec_v6_medium")
    assert descarga.REGISTRO["rec_zh_server"].archivo == "ch_PP-OCRv5_rec_server.onnx"   # sigue disponible


def test_normaliza_mayusculas_y_region():
    assert rec_para_idioma("KO") == "rec_korean"
    assert rec_para_idioma(" pt-BR ") == "rec_latin"
    assert rec_para_idioma("es_CO") == "rec_latin"


def test_idioma_no_soportado_da_error_con_la_lista():
    with pytest.raises(ValueError) as exc:
        rec_para_idioma("xx")
    msg = str(exc.value)
    assert "'xx'" in msg and "es" in msg and "ko" in msg and "ISO 639-1" in msg
    with pytest.raises(ValueError):
        Legere(idioma="zz")


def test_legere_idioma_elige_reconocedor_sin_tocar_el_defecto():
    base = Legere()
    es = Legere(idioma="es")
    assert es.perfil.rec_modelo == base.perfil.rec_modelo == "rec_latin"
    assert es.perfil.rec_int8 == base.perfil.rec_int8          # camino por defecto intacto
    ko = Legere(idioma="ko")
    assert ko.perfil.rec_modelo == "rec_korean"
    assert ko.perfil.rec_int8 is None                          # el INT8 latino no aplica
    assert ko.idioma == "ko" and base.idioma is None


def test_dominio_es_legal_no_se_combina_con_idioma_no_latino():
    with pytest.raises(ValueError, match="no se combina"):
        Legere(idioma="ko", dominio="es-legal")
    Legere(idioma="es", dominio="es-legal")                    # español sí


YML = """Global:
  model_name: x
PostProcess:
  name: CTCLabelDecode
  character_dict:
  - a
  - 'b'
  - ''''
  - '"'
  - "\\u00e9"
  - 한
  - '#'
Other:
  - z
"""


def test_entradas_de_yml_plano_simple_y_doble():
    assert descarga.entradas_de_yml(YML) == ["a", "b", "'", '"', "é", "한", "#"]


def _registro_falso(monkeypatch, tmp_path, texto_yml):
    crudo = texto_yml.encode("utf-8")
    entradas = descarga.entradas_de_yml(texto_yml) * 30          # > 100 entradas
    texto = ("\n".join(entradas) + "\n").encode("utf-8")
    crudo = ("\n".join(["PostProcess:", "  character_dict:"]
                       + [f"  - '{e}'" if e != "'" else "  - ''''" for e in entradas]) + "\n"
             ).encode("utf-8")
    modelo = dataclasses.replace(
        descarga.REGISTRO["rec_korean"],
        charset_yml_url="https://ejemplo.invalid/inference.yml",
        charset_yml_sha256=hashlib.sha256(crudo).hexdigest(),
        charset_sha256=hashlib.sha256(texto).hexdigest())
    monkeypatch.setitem(descarga.REGISTRO, "rec_korean", modelo)

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, *_):
            return crudo
    monkeypatch.setattr(descarga, "_abrir", lambda *a, **k: _Resp())
    return texto


def test_charset_se_deriva_del_yml_con_sha_verificado(monkeypatch, tmp_path):
    texto = _registro_falso(monkeypatch, tmp_path, YML)
    ruta = descarga.asegurar_charset_rec("rec_korean", tmp_path)
    assert ruta.name == "rec_korean_charset.txt" and ruta.read_bytes() == texto
    descarga.verificar_charset("rec_korean", ruta)
    # ya presente y válido: no vuelve a la red
    monkeypatch.setattr(descarga, "_abrir",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("sin red")))
    assert descarga.asegurar_charset_rec("rec_korean", tmp_path) == ruta


def test_charset_adulterado_se_rechaza_y_se_regenera(monkeypatch, tmp_path):
    texto = _registro_falso(monkeypatch, tmp_path, YML)
    ruta = descarga.asegurar_charset_rec("rec_korean", tmp_path)
    ruta.write_bytes(texto + b"x\n")
    with pytest.raises(descarga.ModeloAlteradoError):
        descarga.verificar_charset("rec_korean", ruta)
    assert descarga.asegurar_charset_rec("rec_korean", tmp_path).read_bytes() == texto


def test_yml_con_sha_distinto_se_rechaza(monkeypatch, tmp_path):
    _registro_falso(monkeypatch, tmp_path, YML)
    modelo = dataclasses.replace(descarga.REGISTRO["rec_korean"], charset_yml_sha256="0" * 64)
    monkeypatch.setitem(descarga.REGISTRO, "rec_korean", modelo)
    with pytest.raises(descarga.ErrorDescarga, match="SHA-256"):
        descarga.asegurar_charset_rec("rec_korean", tmp_path)
    assert not (tmp_path / "rec_korean_charset.txt").exists()


def test_descarga_por_defecto_no_baja_los_idiomas(monkeypatch, tmp_path):
    pedidas = []

    def falsa(clave, destino="modelos", **kw):
        pedidas.append(clave)
        raise descarga.ErrorDescarga("sin red")
    monkeypatch.setattr(descarga, "_descargar_clave", falsa)
    monkeypatch.setattr(descarga, "escribir_manifest", lambda *a, **k: tmp_path / "m.json")
    descarga.descargar_todo(tmp_path)
    assert pedidas and not set(pedidas) & set(MULTI)


@pytest.mark.skipif(not all((MODELOS / n).exists() for n in (
    "korean_PP-OCRv5_rec_mobile.onnx", "rec_korean_charset.txt",
    "ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx",
    "PP-LCNet_x1_0_doc_ori.onnx", "ch_PP-LCNet_x0_25_textline_ori.onnx")),
    reason="modelos de idioma no descargados")
@pytest.mark.slow
def test_e2e_coreano_con_idioma(tmp_path):
    from PIL import Image, ImageDraw, ImageFont
    fuente = Path(r"C:\Windows\Fonts\malgun.ttf")
    if not fuente.exists():
        pytest.skip("fuente Malgun Gothic ausente")
    texto = "모든 인간은 태어날 때부터 자유로우며 그 존엄과 권리에 있어 평등하다"
    img = Image.new("RGB", (1500, 160), "white")
    ImageDraw.Draw(img).text((30, 40), texto, font=ImageFont.truetype(str(fuente), 46), fill="black")
    ruta = tmp_path / "ko.png"
    img.save(ruta)
    with Legere(perfil="equilibrado", modelos_dir=MODELOS, idioma="ko") as ocr:
        leido = "".join(ocr.texto(ruta).split())
    esperado = "".join(texto.split())
    comunes = sum(1 for a, b in zip(leido, esperado) if a == b)
    assert comunes / len(esperado) > 0.8, leido


def test_orden_logico_rtl_invierte_y_conserva_rachas_ltr():
    from legereocr.motores.reconocimiento import orden_logico, palabras_a_orden_logico
    from legereocr.tipos import Palabra
    visual = ["ج", "1", "2", "ب", "ا"]
    assert [visual[i] for i in orden_logico(visual)] == ["ا", "ب", "1", "2", "ج"]
    assert orden_logico([]) == []
    # dígitos arábigo-índicos y latín también son LTR dentro del texto RTL
    visual = list("ab") + ["٣", "٤"] + ["ا"]
    assert [visual[i] for i in orden_logico(visual)] == ["ا", "a", "b", "٣", "٤"]
    pal = [Palabra("ba", (0, 0, 10, 5), 0.9), Palabra("دج", (12, 0, 20, 5), 0.8)]
    logicas = palabras_a_orden_logico(pal)
    assert [p.texto for p in logicas] == ["جد", "ba"]      # el latín conserva su sentido
    assert [p.caja for p in logicas] == [(12, 0, 20, 5), (0, 0, 10, 5)]   # cajas intactas


@pytest.mark.skipif(not (MODELOS / "korean_PP-OCRv5_rec_mobile.onnx").exists(),
                    reason="modelo coreano no descargado")
def test_cache_de_grafo_incoherente_no_se_publica(tmp_path):
    """Los ONNX multilingües pierden initializers al serializar: el caché recargado fallaba."""
    import numpy as np
    from legereocr.motores.sesiones import crear_sesion
    ruta = MODELOS / "korean_PP-OCRv5_rec_mobile.onnx"
    for _ in range(2):            # 1.ª: optimiza en memoria; 2.ª: NO debe leer un caché roto
        sesion = crear_sesion(ruta, None, dir_cache=tmp_path)
        assert [i.name for i in sesion.get_inputs()] == ["x"]
        salida = sesion.run(None, {"x": np.zeros((1, 3, 48, 320), np.float32)})[0]
        assert salida.shape[-1] == 11947

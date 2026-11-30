"""PP-FormulaNet_plus en ONNX: preproceso, posproceso y decodificación (sin modelos; sintético)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from legereocr.formulas import formulanet as fn


def _imagen_formula(alto=60, ancho=200):
    import cv2
    img = np.full((alto + 40, ancho + 60, 3), 255, np.uint8)
    cv2.putText(img, "x^2+1", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    return img


@pytest.mark.parametrize("lado", [384, 768])
def test_preparar_forma_y_rango(lado):
    x = fn.preparar(_imagen_formula(), lado)
    assert x.shape == (1, 1, lado, lado) and x.dtype == np.float32
    # el relleno es negro (0) -> (0 - media) / desv
    assert x.min() == pytest.approx(-0.7931 / 0.1738, abs=1e-3)
    assert x.max() > x.min()


def test_preparar_ancha_deja_bandas_arriba_y_abajo():
    x = fn.preparar(_imagen_formula(), 384)[0, 0]
    relleno = x.min()
    assert (x[0] == relleno).all() and (x[-1] == relleno).all()      # fórmula ancha: sobra alto
    assert (x[:, 192] != relleno).any()


def test_preparar_blanco_total_no_falla():
    assert fn.preparar(np.full((30, 30, 3), 255, np.uint8), 384).shape == (1, 1, 384, 384)


def test_preparar_gris_equivale_a_bgr():
    g = _imagen_formula()[:, :, 0]
    a = fn.preparar(g, 384)
    import cv2
    b = fn.preparar(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), 384)
    assert np.allclose(a, b)


def test_posprocesar_quita_espacios_de_latex():
    assert fn.posprocesar(r"\frac { a } { b } + x ^ { 2 }") == r"\frac{a}{b}+x^{2}"
    assert fn.posprocesar(r"\alpha + \beta") == r"\alpha+\beta"


def test_posprocesar_texto_chino_sin_envoltorio():
    assert "text" not in fn.posprocesar(r"	ext{" + chr(0x9762) + chr(0x79ef) + "}")


def test_decodificacion_bytes(tmp_path):
    esp = fn._bytes_a_unicode()
    tokens = ["<s>", "<pad>", "</s>", "".join(esp[b] for b in bytes([92]) + b"frac"), esp[ord("{")], "a", esp[ord("}")], "x"]
    tokens[7] = esp[ord(" ")]
    (tmp_path / "vocab.json").write_text(json.dumps({"tokens": tokens, "especiales": [0, 1, 2]}), "utf-8")
    r = fn.ReconocedorFormulaNet(tmp_path)
    voc = json.loads((tmp_path / "vocab.json").read_text("utf-8"))
    r._tokens, r._especiales = voc["tokens"], set(voc["especiales"])
    assert r._texto([0, 3, 4, 5, 6, 2, 1]) == r"\frac{a}"


def test_recorte_vacio_devuelve_vacio(tmp_path):
    r = fn.ReconocedorFormulaNet(tmp_path)
    assert r.reconocer(np.zeros((0, 0, 3), np.uint8)) == ("", 0.0)


def test_sha_distinto_no_carga(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"no soy un modelo")
    (tmp_path / "vocab.json").write_text('{"tokens": [], "especiales": []}', "utf-8")
    r = fn.ReconocedorFormulaNet(tmp_path, sha256_onnx="0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        r.reconocer(_imagen_formula())


def test_modelo_elegido(monkeypatch):
    from legereocr.formulas import modelo_elegido
    monkeypatch.delenv("LEGERE_FORMULAS_MODELO", raising=False)
    assert modelo_elegido() == "pix2text"
    monkeypatch.setenv("LEGERE_FORMULAS_MODELO", "FormulaNet_M")
    assert modelo_elegido() == "formulanet_m"
    assert modelo_elegido("formulanet_s") == "formulanet_s"      # el argumento manda
    for malo in ("formulanet_x", "paddle", "formulanet_"):
        with pytest.raises(ValueError):
            modelo_elegido(malo)


def test_extractor_formulanet_disponible_solo_si_esta_exportado(tmp_path, monkeypatch):
    from legereocr.formulas import ExtractorFormulas, formulanet_disponible
    from legereocr.formulas.modelo import FORMULANET
    monkeypatch.delenv("LEGERE_FORMULAS_MODELO", raising=False)
    ext = ExtractorFormulas(tmp_path, modelo="formulanet_m")
    assert not ext.disponible()
    carpeta = tmp_path / FORMULANET["m"]["carpeta"]
    carpeta.mkdir()
    (carpeta / "model.onnx").write_bytes(b"x")
    (carpeta / "vocab.json").write_bytes(b"{}")
    assert not ext.disponible()                                  # falta el layout S
    (tmp_path / "pp_doclayout_s.onnx").write_bytes(b"x")
    assert ext.disponible() and formulanet_disponible("m", tmp_path) and not formulanet_disponible("s", tmp_path)
    assert not formulanet_disponible("z", tmp_path)


def test_catalogo_formulanet_licencia_y_hashes():
    from legereocr.formulas import modelo as m
    assert m.LICENCIA_FORMULANET == "Apache-2.0"
    for v, info in m.FORMULANET.items():
        assert len(info["sha256_onnx"]) == 64 and len(info["commit"]) == 40
        assert info["lado"] == (768 if v == "l" else 384)
    assert len(m.SHA256_VOCAB_FORMULANET) == 64


def test_vocab_con_sha_distinto_no_carga(tmp_path):
    import hashlib
    (tmp_path / "model.onnx").write_bytes(b"modelo")
    (tmp_path / "vocab.json").write_text('{"tokens": [], "especiales": []}', "utf-8")
    r = fn.ReconocedorFormulaNet(tmp_path, sha256_onnx=hashlib.sha256(b"modelo").hexdigest(), sha256_vocab="0" * 64)
    with pytest.raises(ValueError, match="vocab"):
        r.reconocer(_imagen_formula())


@pytest.mark.slow
def test_reconoce_con_modelo_exportado():
    """Con el modelo exportado (``LEGERE_TEST_FORMULANET`` = carpeta con model.onnx + vocab.json, variante S)."""
    import os
    import cv2
    carpeta = os.environ.get("LEGERE_TEST_FORMULANET")
    if not carpeta:
        pytest.skip("sin LEGERE_TEST_FORMULANET")
    img = np.full((120, 360, 3), 255, np.uint8)
    cv2.putText(img, "x^2 + 1 = 5", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3)
    latex, conf = fn.ReconocedorFormulaNet(carpeta, hilos=2).reconocer(img)
    assert "x" in latex and "5" in latex and conf == 1.0


class _SesionFalsa:
    """Devuelve por fila ids [0, k, 2(EOS), 7...] con k = marca de la fila (la media de su tensor redondeada)."""

    def __init__(self):
        self.llamadas = []

    def run(self, _s, ent):
        x = next(iter(ent.values()))
        self.llamadas.append(x.shape[0])
        filas = [[0, 100 + int(round(float(f.max()))) % 50, 2, 9, 9] for f in x]
        return [np.array(filas, np.int64)]


def test_reconocer_lote_orden_lotes_y_vacios(tmp_path):
    import cv2
    r = fn.ReconocedorFormulaNet(tmp_path)
    r._sesion, r._entrada, r._lado = _SesionFalsa(), "x", 64
    r._tokens = [chr(65 + i % 26) for i in range(400)]
    r._especiales = {0, 1, 2}
    imgs = [_imagen_formula(30 + 10 * k, 100 + 40 * k) for k in range(5)]
    imgs.insert(2, np.zeros((0, 0, 3), np.uint8))
    lote = r.reconocer_lote(imgs, lote=2)
    assert [r._sesion.llamadas.count(n) for n in (1, 2)] == [1, 2]   # 5 válidas -> 2+2+1
    assert lote[2] == ("", 0.0) and all(l[1] == 1.0 for i, l in enumerate(lote) if i != 2)
    # misma lectura que una a una (la sesión falsa es independiente de la fila vecina)
    assert lote == [r.reconocer(im) for im in imgs]
    assert r.reconocer_lote([]) == []


# ------------------------------------------------------------------ caché firmada de los derivados (H3)

@pytest.fixture
def clave_aislada(tmp_path, monkeypatch):
    from legereocr.motores import clave_cache
    ruta = tmp_path / "privado" / "clave"
    monkeypatch.setattr(clave_cache, "ruta_clave", lambda: ruta)
    clave_cache._olvidar()
    yield ruta
    clave_cache._olvidar()


@pytest.fixture
def cortes(monkeypatch):
    """``dividir`` falso que cuenta los cortes; ``onnx.load_from_string`` deja pasar los bytes."""
    onnx = pytest.importorskip("onnx")
    from legereocr.formulas import grafo_fnet
    n = {"cortes": 0}

    def dividir(modelo):
        n["cortes"] += 1
        return b"ENC" + modelo, b"PASO" + modelo, {"capas": 2}

    monkeypatch.setattr(grafo_fnet, "dividir", dividir)
    monkeypatch.setattr(onnx, "load_from_string", lambda b: b)
    return n


def _rec(carpeta):
    return fn.ReconocedorFormulaNet(carpeta)


def test_derivados_firmados_se_reusan(tmp_path, clave_aislada, cortes):
    esperado = (b"ENCmodelo", b"PASOmodelo", {"capas": 2})
    assert _rec(tmp_path)._derivados(b"modelo") == esperado
    assert (tmp_path / "derivados" / fn.NOMBRE_DERIVADOS).exists()
    assert _rec(tmp_path)._derivados(b"modelo") == esperado
    assert cortes["cortes"] == 1                          # la segunda carga salió de la caché


def test_derivados_alterados_u_otra_fuente_se_recortan(tmp_path, clave_aislada, cortes):
    _rec(tmp_path)._derivados(b"modelo")
    ruta = tmp_path / "derivados" / fn.NOMBRE_DERIVADOS
    crudo = bytearray(ruta.read_bytes())
    crudo[-5] ^= 0xFF                                     # un byte del grafo cambiado: la firma ya no casa
    ruta.write_bytes(bytes(crudo))
    assert _rec(tmp_path)._derivados(b"modelo") == (b"ENCmodelo", b"PASOmodelo", {"capas": 2})
    assert cortes["cortes"] == 2
    assert _rec(tmp_path)._derivados(b"otro") == (b"ENCotro", b"PASOotro", {"capas": 2})
    assert cortes["cortes"] == 3                          # otra fuente: no se reusa lo cortado de la primera


def test_derivados_sin_firma_no_se_cargan(tmp_path, clave_aislada, cortes):
    # la caché sin firmar de la versión anterior (o una plantada) no se lee: se corta de nuevo
    (tmp_path / "derivados").mkdir()
    (tmp_path / "derivados" / fn.NOMBRE_DERIVADOS).write_bytes(fn._empacar(b"MALO", b"MALO", {}))
    assert _rec(tmp_path)._derivados(b"modelo")[0] == b"ENCmodelo"
    assert cortes["cortes"] == 1


def test_derivados_sin_clave_no_escriben(tmp_path, monkeypatch, cortes):
    from legereocr.motores import clave_cache
    monkeypatch.setattr(clave_cache, "obtener", lambda: None)
    assert _rec(tmp_path)._derivados(b"modelo")[1] == b"PASOmodelo"
    assert not (tmp_path / "derivados" / fn.NOMBRE_DERIVADOS).exists()


@pytest.mark.parametrize("blob", [b"", b"\x00" * 8, fn._empacar(b"a", b"b", {})[:-1],
                                  fn._empacar(b"a", b"b", {}) + b"x"])
def test_desempacar_rechaza_blobs_mal_formados(blob):
    assert fn._desempacar(blob) is None

"""CJK con bandera ``bajo_contraste``: el CLAHE realza el grano y parte las líneas (benchmark/idiomas/RESULTADOS-cjkruido-oct21.md).

Con escritura CJK (``cjk=True`` en el diagnóstico) no se aplica; con alfabeto latino nada cambia. Sin modelos.
"""
import cv2
import numpy as np

from legereocr.pre import diagnostico, recetas


def _texto(img, *args, **kw):
    """``cv2.putText`` sobre un arreglo flotante (OpenCV 5 solo dibuja sobre uint8): dibuja en uint8 y devuelve a ``img``."""
    u = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    cv2.putText(u, *args, **kw)
    img[...] = u


def _pagina_grisacea() -> np.ndarray:
    rng = np.random.default_rng(9)
    img = np.full((200, 300, 3), 215, np.uint8)
    cv2.putText(img, "abc", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (130, 130, 130), 3)
    return np.clip(img.astype(np.int16) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)


def _diag(**extra) -> dict:
    return {"bajo_contraste": True, "contraste_tinta": 80.0, "skew_estimado_grados": 0.0, **extra}


def test_cjk_no_aplica_clahe_con_bajo_contraste():
    img = _pagina_grisacea()
    salida, _ = recetas.corregir(img, _diag(cjk=True))
    assert np.array_equal(salida, img)


def test_latino_sigue_aplicando_clahe():
    img = _pagina_grisacea()
    salida, _ = recetas.corregir(img, _diag())
    assert not np.array_equal(salida, img)


def test_variable_restaura_el_clahe_en_cjk(monkeypatch):
    img = _pagina_grisacea()
    monkeypatch.setenv("LEGERE_CJK_CLAHE_CT", "100")
    salida, _ = recetas.corregir(img, _diag(cjk=True))
    assert not np.array_equal(salida, img)


def test_cjk_con_tinta_muy_tenue_conserva_el_clahe(monkeypatch):
    img = _pagina_grisacea()
    monkeypatch.setenv("LEGERE_CJK_CLAHE_CT", "45")
    salida, _ = recetas.corregir(img, _diag(cjk=True, contraste_tinta=30.0))
    assert not np.array_equal(salida, img)


def test_diagnostico_solo_marca_cjk_cuando_corresponde():
    img = _pagina_grisacea()
    assert diagnostico.diagnosticar(img, cjk=True)["cjk"] is True
    assert "cjk" not in diagnostico.diagnosticar(img)


def _pagina_con_grano_de_fondo(sigma: float) -> np.ndarray:
    rng = np.random.default_rng(4)
    img = np.full((240, 400), 235.0)
    _texto(img, "abc", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 3.0, 40, 6)
    img = cv2.GaussianBlur(img, (0, 0), 1.8) + rng.normal(0, sigma, img.shape)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def test_cjk_con_grano_de_fondo_fuerte_es_ruidosa_aunque_la_metrica_global_sea_baja(monkeypatch):
    img = _pagina_con_grano_de_fondo(14.0)
    d = diagnostico.diagnosticar(img, cjk=True)
    assert d["ruidosa"] is True
    assert diagnostico.diagnosticar(img)["ruidosa"] == (d["ruido"] > diagnostico.UMBRAL_RUIDOSA)   # latino: criterio de siempre
    monkeypatch.setenv("LEGERE_CJK_RUIDO_FONDO", "0")
    assert diagnostico.diagnosticar(img, cjk=True)["ruidosa"] == (d["ruido"] > diagnostico.UMBRAL_RUIDOSA and
                                                                  diagnostico._ruido_fondo(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) >= diagnostico.UMBRAL_RUIDO_FONDO_CJK)


def test_cjk_limpia_no_es_ruidosa():
    assert diagnostico.diagnosticar(_pagina_con_grano_de_fondo(0.0), cjk=True)["ruidosa"] is False


def test_la_foto_cjk_se_rediagnostica_por_el_camino_general(monkeypatch):
    """Tras corregir una foto se re-diagnostica sin ``cjk=``: en fotos el camino CJK no ganó (verif-cjkruido)."""
    img = _pagina_grisacea()
    visto = []
    original = diagnostico.diagnosticar

    def espia(im, *a, **k):
        visto.append(k.get("cjk", False))
        return original(im, *a, **k)

    monkeypatch.setattr(recetas.foto, "corregir_foto", lambda im, d, m: (im, ["x"]))
    monkeypatch.setattr(diagnostico, "diagnosticar", espia)
    recetas.corregir(img, _diag(cjk=True, foto=True))
    recetas.corregir(img, _diag(foto=True))
    assert visto == [False, False]

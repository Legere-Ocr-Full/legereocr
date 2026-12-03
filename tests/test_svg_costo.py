"""Costo de la salida vectorial en fotos con textura (oct-2026): filtro de ruido, reducción por tamaño de letra,
campo de umbral por teselas, preparación de contornos y peso del archivo. Sin modelos.

Cada optimización se prueba contra la referencia (el cálculo de antes) o contra su propia garantía de fidelidad.
Resultados medidos en ``benchmark/calco/RESULTADOS-svg-costo-oct23.md``.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from legereocr.salidas import _calco
from legereocr.salidas._calco import FiltroRuido, Limites, back_projection, factor_reduccion, trazar
from legereocr.salidas.svg import _cent, _d_contorno, _dec


def _letras(alto=240, ancho=480, grosor=7, tam=3.0):
    """Imagen BGR de texto sintético grande (trazos gruesos de letra x ~ 40 px) sobre papel claro."""
    img = np.full((alto, ancho, 3), 235, np.uint8)
    cv2.putText(img, "Hola", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, tam, (20, 20, 20), grosor, cv2.LINE_AA)
    return img


def _grano(img, n=6000, semilla=3):
    """Textura de papel: miles de motas de 1-2 px, contraste medio."""
    rng = np.random.default_rng(semilla)
    out = img.copy()
    ys, xs = rng.integers(0, img.shape[0], n), rng.integers(0, img.shape[1], n)
    out[ys, xs] = rng.integers(40, 110, (n, 1))
    return out


# ------------------------------------------------------------------ preparación de contornos (equivalencia)

def _esquinas_ref(p, brazo, ang_min):
    n = len(p)
    if n < 4 * brazo:
        return []
    v1 = p - np.roll(p, brazo, axis=0)
    v2 = np.roll(p, -brazo, axis=0) - p
    cosv = (v1 * v2).sum(1) / np.maximum(np.hypot(*v1.T) * np.hypot(*v2.T), 1e-9)
    ang = np.degrees(np.arccos(np.clip(cosv, -1, 1)))
    ventana = np.stack([np.roll(ang, k) for k in range(-brazo, brazo + 1)])
    cand = np.where((ang > ang_min) & (ang >= ventana.max(0)))[0]
    idx: list[int] = []
    for i in cand:
        if not idx or (i - idx[-1]) > brazo:
            idx.append(int(i))
    return idx


def _suavizar_ref(p, sigma_pts):
    if sigma_pts <= 0 or len(p) < 8:
        return p
    r = int(np.ceil(3 * sigma_pts))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_pts) ** 2)
    k /= k.sum()
    pp = np.pad(p, ((r, r), (0, 0)), mode="wrap")
    return np.stack([np.convolve(pp[:, 0], k, "valid"), np.convolve(pp[:, 1], k, "valid")], 1)


def test_preparacion_de_contornos_igual_a_la_referencia():
    rng = np.random.default_rng(1)
    for _ in range(120):
        n = int(rng.integers(8, 300))
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        p = np.stack([np.cos(th) * rng.uniform(3, 40) + rng.normal(0, .3, n),
                      np.sin(th) * rng.uniform(3, 40) + rng.normal(0, .3, n)], 1)
        assert np.allclose(_calco._suavizar_circ(p, 1.0), _suavizar_ref(p, 1.0))
        for brazo, ang in ((3, 60.0), (2, 45.0)):
            assert _calco._esquinas(p, brazo, ang) == _esquinas_ref(p, brazo, ang)


def test_suavizar_contorno_mas_corto_que_el_radio_sigue_funcionando():
    p = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 2], [1, 2], [1, 3], [0, 3]], float)
    assert np.allclose(_calco._suavizar_circ(p, 4.0), _suavizar_ref(p, 4.0))


def test_norm_vec_igual_a_norm_filas():
    for v in (np.array([3.0, 4.0]), np.array([0.0, 0.0]), np.array([-1e-12, 0.0])):
        assert np.allclose(_calco._norm_vec(v), _calco._norm_filas(v))


# ------------------------------------------------------------------ filtro de ruido

def test_filtro_de_ruido_quita_motas_y_conserva_el_punto_de_la_zona_de_texto():
    cov = np.zeros((120, 200), np.float32)
    cov[40:80, 20:60] = 1.0                      # letra
    cov[58:60, 100:102] = 0.9                    # un punto (4 px) dentro de la zona de texto
    cov[5, 150] = 0.6                            # mota de textura fuera
    cov[100:102, 150:152] = 0.9                  # mancha de 4 px fuera de la zona: bajo el mínimo estricto
    zona = np.zeros(cov.shape, bool)
    zona[30:90, 10:120] = True
    salida, quitadas = _calco._filtrar_ruido(cov, 0.5, FiltroRuido(zona=zona), [])
    assert quitadas == 2
    assert salida[50, 30] == 1.0 and salida[58, 100] == pytest.approx(0.9)      # letra y punto intactos
    assert salida[5, 150] == 0 and salida[100, 150] == 0
    assert (cov[5, 150], cov[100, 150]) == (pytest.approx(0.6), pytest.approx(0.9))   # no toca la entrada


def test_filtro_de_ruido_rellena_huecos_diminutos_solo_fuera_de_la_zona():
    cov = np.ones((60, 120), np.float32)
    cov[10, 10] = 0.0                            # hueco de 1 px fuera de la zona de texto
    cov[30, 100] = 0.0                           # hueco de 1 px dentro (el contrafuerte de una 'e' chica)
    zona = np.zeros(cov.shape, bool)
    zona[20:40, 80:120] = True
    salida, _ = _calco._filtrar_ruido(cov, 0.5, FiltroRuido(zona=zona), [])
    assert salida[10, 10] == pytest.approx(1.0, abs=0.02) and salida[30, 100] < 0.2


def test_filtro_de_ruido_sin_zona_no_hace_nada():
    cov = np.zeros((40, 40), np.float32)
    cov[10:12, 10:12] = 0.9
    salida, quitadas = _calco._filtrar_ruido(cov, 0.5, FiltroRuido(zona=None, hueco_max_fuera=0), [])
    assert quitadas == 0 and salida is cov


def test_el_ruido_calcado_baja_mucho_y_la_letra_queda_igual():
    img = _grano(_letras())
    zona = np.zeros(img.shape[:2], bool)
    zona[85:175, 10:240] = True                     # la caja de la palabra (lo que daría el OCR)
    sin = trazar(img, ibp=1)
    con = trazar(img, ibp=1, ruido=FiltroRuido(zona=zona))
    assert len(sin.contornos) > 3 * len(con.contornos)
    assert con.n_ruido > 0
    # la letra: el mayor contorno ocupa la misma caja
    def caja_mayor(c):
        pts = max(c.contornos, key=len).reshape(-1, 2)
        return pts.min(0), pts.max(0)
    a, b = caja_mayor(sin), caja_mayor(con)
    assert np.allclose(a[0], b[0], atol=0.6) and np.allclose(a[1], b[1], atol=0.6)


# ------------------------------------------------------------------ reducción por tamaño de letra

def test_factor_de_reduccion_solo_baja_con_letra_grande():
    assert factor_reduccion(0) == 1.0
    assert factor_reduccion(20) == 1.0               # x ~ 8 px: el calco ya está en su límite
    assert factor_reduccion(30) == 1.0               # x = 12
    assert factor_reduccion(60) == pytest.approx(0.5)
    assert factor_reduccion(600) == pytest.approx(0.3)   # piso


def test_reducir_devuelve_contornos_en_los_px_de_la_imagen_y_baja_el_costo():
    img = _letras(alto=480, ancho=960, grosor=14, tam=6.0)
    pleno = trazar(img, ibp=1)
    red = trazar(img, ibp=1, reducir=0.5)
    assert red.reduccion == 0.5
    assert red.n_curvas < pleno.n_curvas
    a = np.concatenate([c.reshape(-1, 2) for c in pleno.contornos])
    b = np.concatenate([c.reshape(-1, 2) for c in red.contornos])
    assert np.allclose(a.min(0), b.min(0), atol=2.5) and np.allclose(a.max(0), b.max(0), atol=2.5)   # OpenCV 5 dibuja otra "Hola"
    # el borde reducido cae sobre el borde pleno (no se desplazó medio píxel por el remuestreo)
    mapa = np.zeros(img.shape[:2], np.uint8)
    for c in pleno.contornos:
        cv2.polylines(mapa, [np.rint(c[:, 0, :]).astype(np.int32)], True, 255, 1)
    dist = cv2.distanceTransform(255 - mapa, cv2.DIST_L2, 3)
    d = dist[np.clip(np.rint(b[:, 1]).astype(int), 0, img.shape[0] - 1), np.clip(np.rint(b[:, 0]).astype(int), 0, img.shape[1] - 1)]
    assert float(np.mean(d)) < 1.2


def test_reducir_no_toca_la_imagen_de_entrada_ni_el_campo_para_colorear():
    img = _letras()
    cop = img.copy()
    c = trazar(img, ibp=1, reducir=0.5)
    assert np.array_equal(img, cop)
    assert c.cov.shape == img.shape[:2]


# ------------------------------------------------------------------ campo de umbral por teselas

def _campo_directo(cov, nivel, sg, s_f, S, ibp):
    F = back_projection(cov, sg, s_f, ibp) if ibp else cov
    up = cv2.resize(F, None, fx=S / s_f if ibp else S, fy=S / s_f if ibp else S, interpolation=cv2.INTER_CUBIC)
    return (up > nivel).astype(np.uint8)


@pytest.mark.parametrize("ibp", [0, 3])
def test_campo_por_teselas_igual_al_de_toda_la_imagen(ibp, monkeypatch):
    monkeypatch.setattr(_calco, "_TESELA", 96)       # muchas teselas en una imagen chica
    cov = np.clip(cv2.GaussianBlur(_grano(_letras(), 800)[..., 0].astype(np.float32) * -1 / 255 + 1, (0, 0), 1.2) * 1.4 - 0.3, 0, 1)
    cov = cov.astype(np.float32)
    S = 3
    ref = _campo_directo(cov, 0.5, 0.7, 4, S, ibp)
    got = _calco._campo_binario(cov, 0.5, 0.7, 4, S, ibp, None, [])
    assert got.shape == ref.shape
    assert float(np.mean(got != ref)) < 2e-4         # solo costuras de media celda


def test_campo_salta_las_teselas_vacias(monkeypatch):
    monkeypatch.setattr(_calco, "_TESELA", 64)
    llamadas = []
    original = _calco.back_projection
    monkeypatch.setattr(_calco, "back_projection", lambda *a, **k: (llamadas.append(1), original(*a, **k))[1])
    cov = np.zeros((256, 256), np.float32)
    cov[10:20, 10:20] = 1.0
    bw = _calco._campo_binario(cov, 0.5, 0.7, 4, 3, 3, None, [])
    assert 0 < len(llamadas) <= 4 and bw.sum() > 0 and bw[200:, 200:].sum() == 0


def test_campo_con_el_plazo_vencido_avisa_y_amplia_sin_retroproyeccion():
    cov = np.zeros((128, 128), np.float32)
    cov[30:90, 30:90] = 1.0
    avisos: list = []
    bw = _calco._campo_binario(cov, 0.5, 0.7, 4, 3, 3, time.perf_counter() - 1.0, avisos)
    assert any("tiempo agotado" in a for a in avisos)
    assert bw[40 * 3:80 * 3, 40 * 3:80 * 3].all()     # el cuadro sigue ahí


def test_trazar_con_plazo_vencido_no_falla_con_el_campo_en_teselas():
    c = trazar(_letras(), ibp=3, tope=Limites(max_segundos=1e-6))
    assert any("tiempo agotado" in a for a in c.avisos) and c.n_curvas > 0


def test_sigma_de_muestra_es_una_de_las_candidatas():
    cov = np.clip(cv2.GaussianBlur((_letras()[..., 0] < 100).astype(np.float32), (0, 0), 1.0), 0, 1)
    cand = (0.0, 0.3, 0.5, 0.7, 1.0, 1.3)
    assert _calco._sigma_de_muestra(cov, 0.5, cand, 4) in cand
    assert _calco._sigma_de_muestra(np.zeros((50, 50), np.float32), 0.5, cand, 4) == 0.0


# ------------------------------------------------------------------ peso del archivo

def test_numeros_de_la_tabla_igual_a_los_de_la_funcion():
    c = np.random.default_rng(0).normal(0, 12, (30, 4, 2)).astype(np.float32)
    d2, d1 = _d_contorno(c, 2), _d_contorno(c, 1)
    assert d2.startswith("M") and d2.endswith("z") and d1.endswith("z")
    q = np.rint((c.astype(np.float64) + 0.5) * 100).astype(np.int64)
    rel = (q[:, 1:, :] - q[:, 0:1, :]).reshape(-1)
    assert d2.split("c", 1)[1][:-1] == " ".join(_cent(int(v)) for v in rel)
    assert len(d1) < len(d2)


def test_numero_fuera_de_la_tabla_cae_a_la_funcion():
    c = np.zeros((1, 4, 2), np.float32)
    c[0, 3, 0] = 500.0                               # 500 px relativos: fuera de la tabla
    assert "500" in _d_contorno(c, 2)


def test_decimas():
    assert [_dec(v) for v in (0, 5, -5, 10, 15, 123, -25)] == ["0", "0.5", "-0.5", "1", "1.5", "12.3", "-2.5"]


# ------------------------------------------------------------------ opciones de costo (CLI y API)

def _cli_falso(monkeypatch):
    from legereocr import cli
    from tests.test_seguridad_svg import _LegereFalso
    falso = _LegereFalso()
    monkeypatch.setattr(cli, "_crear_legere", lambda args: falso)
    return cli, falso


def test_cli_svg_pasa_ruido_reducir_precision(tmp_path, monkeypatch):
    cli, falso = _cli_falso(monkeypatch)
    ent = tmp_path / "f.png"
    cv2.imwrite(str(ent), np.full((20, 20, 3), 255, np.uint8))
    assert cli.main(["svg", str(ent), "-o", str(tmp_path / "s.svg"), "--ruido", "auto", "--reducir", "auto10",
                     "--precision", "1"]) == 0
    kw = falso.llamadas[-1][2]
    assert (kw["ruido"], kw["reducir"], kw["precision"]) == ("auto", "auto10", 1)
    assert cli.main(["svg", str(ent), "-o", str(tmp_path / "t.svg"), "--reducir", "0.5"]) == 0
    assert falso.llamadas[-1][2]["reducir"] == 0.5
    assert cli.main(["svg", str(ent), "-o", str(tmp_path / "u.svg")]) == 0
    kw = falso.llamadas[-1][2]
    assert kw["ruido"] == "off" and kw["reducir"] == "off" and kw["precision"] == 2


def test_cli_svg_reducir_invalido(tmp_path, monkeypatch, capsys):
    cli, _ = _cli_falso(monkeypatch)
    ent = tmp_path / "f.png"
    cv2.imwrite(str(ent), np.full((20, 20, 3), 255, np.uint8))
    assert cli.main(["svg", str(ent), "-o", str(tmp_path / "s.svg"), "--reducir", "mucho"]) != 0
    assert "reducir" in capsys.readouterr().err


def test_resolver_ruido_y_reducir_invalidos():
    from legereocr.salidas import _vectorial
    with pytest.raises(ValueError):
        _vectorial._resolver_ruido("mucho", [], (10, 10))
    assert _vectorial._resolver_reducir("off", []) == 1.0
    assert _vectorial._resolver_reducir(5.0, []) == 1.0 and _vectorial._resolver_reducir(0.01, []) == 0.1

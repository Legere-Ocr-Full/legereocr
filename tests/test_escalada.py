"""Escalada selectiva (opt-in): la página con mucha baja confianza se repite entera con det_server.

Sin modelos: la lógica de decisión, el cableado perfil/entorno y el flujo de ``_pagina_ocr`` con
motores falsos (qué detector se usa, qué se registra, que el opt-in apagado no toca nada).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import legereocr.api as api
from legereocr import Legere
from legereocr.api import ESCALADA_DET_MODELO, _escalada_config, _IntentoOcr
from legereocr.perfiles import resolver_perfil
from legereocr.tipos import Linea

HW = {"hilos_logicos": 8, "nucleos_fisicos": 4, "ram_total_mb": 8192, "ram_disponible_mb": 8192}


@pytest.fixture(autouse=True)
def _sin_entorno(monkeypatch):
    for v in ("LEGERE_ESCALAR", "LEGERE_ESCALAR_UMBRAL", "LEGERE_NIVEL2", "LEGERE_DET_MODELO"):
        monkeypatch.delenv(v, raising=False)


def test_config_apagada_por_defecto():
    perfil = resolver_perfil("equilibrado", HW)
    assert perfil.escalar is False
    assert _escalada_config(perfil) == (False, 0.0)


@pytest.mark.parametrize("nombre", ["minimo", "equilibrado"])
def test_minimo_y_equilibrado_no_escalan_por_defecto(nombre):
    """Decision oct-2026 (RESULTADOS-escalada-maximo-oct20.md): opt-in en minimo y equilibrado."""
    perfil = resolver_perfil(nombre, HW)
    assert perfil.escalar is False
    assert _escalada_config(perfil) == (False, 0.0)


def test_maximo_escala_por_regiones_con_solape_por_defecto():
    """Decision 21-oct-2026 (benchmark/fase0/RESULTADOS-maxesc-oct21.md): defecto de maximo."""
    perfil = resolver_perfil("maximo", HW)
    assert perfil.escalar is True
    assert (perfil.escalar_modo, perfil.escalar_compuerta, perfil.escalar_solape) == ("regiones", "solape", 0.3)
    assert _escalada_config(perfil) == (True, 0.07)


def test_maximo_se_apaga_con_el_entorno(monkeypatch):
    monkeypatch.setenv("LEGERE_ESCALAR", "0")
    assert resolver_perfil("maximo", HW).escalar is False


def test_config_override_y_entorno(monkeypatch):
    assert Legere(perfil="equilibrado", escalar=True).perfil.escalar is True
    monkeypatch.setenv("LEGERE_ESCALAR", "1")
    perfil = resolver_perfil("equilibrado", HW)
    assert perfil.escalar is True
    assert _escalada_config(perfil) == (True, 0.07)
    monkeypatch.setenv("LEGERE_ESCALAR_UMBRAL", "0.12")
    assert _escalada_config(perfil) == (True, 0.12)
    monkeypatch.setenv("LEGERE_ESCALAR_UMBRAL", "basura")      # inválida: se conserva el del perfil
    assert _escalada_config(perfil) == (True, 0.07)
    monkeypatch.setenv("LEGERE_ESCALAR_UMBRAL", "7")           # fuera de [0, 1]
    assert _escalada_config(perfil) == (True, 0.07)
    monkeypatch.setenv("LEGERE_ESCALAR", "0")                  # el entorno apaga
    assert resolver_perfil("equilibrado", HW).escalar is False


def test_config_no_aplica_si_ya_usa_det_server():
    perfil = resolver_perfil("maximo", HW)
    perfil.escalar = True
    assert _escalada_config(perfil) == (True, 0.07)      # maximo usa det_v6_tiny: sí escala
    perfil.det_modelo = ESCALADA_DET_MODELO               # det_modelo="det_server" pedido
    assert _escalada_config(perfil) == (False, 0.0)


# ---------------------------- flujo con motores falsos ----------------------------

class _Cruda:
    indice = 0
    exif_camara = False

    def cargar_imagen(self):
        return np.full((200, 300, 3), 255, np.uint8)

    def liberar_imagen(self):
        pass


def _intento(pcb: float, texto: str = "x") -> _IntentoOcr:
    return _IntentoOcr(todas=[Linea(texto=texto, caja=(0.0, 0.0, 1.0, 1.0), confianza=0.9, palabras=[])],
                       n_dudosas=0, n_volteadas=0, reocr={"n_reocr_rescatadas": 0}, limite_det=960,
                       resumen={"prop_conf_baja": pcb, "confianza_media": 0.9})


def _legere_falso(monkeypatch, pcb_base: float, pcb_escalada: float, texto_base: str = "x",
                  texto_escalada: str = "x y z", **overrides):
    lg = Legere(perfil="equilibrado", nivel2=False, **overrides)
    monkeypatch.setenv("LEGERE_FOTOMETRIA_RESCATE", "0")            # estas pruebas miden la escalada: el rescate fotométrico re-leería aparte
    monkeypatch.setattr(api, "giro_verificado_activo", lambda: False)
    monkeypatch.setattr(lg, "_asegurar_motores",
                        lambda: (SimpleNamespace(), SimpleNamespace(),
                                 SimpleNamespace(pagina=lambda img: 0)))
    llamadas = []
    detector_grande = (SimpleNamespace(nombre="grande"), SimpleNamespace(nombre="perfil"))
    cargas = []

    def nucleo(img, dpi, hotwords=None, *, detector_perfil=None):
        llamadas.append(detector_perfil)
        return (_intento(pcb_base, texto_base) if detector_perfil is None
                else _intento(pcb_escalada, texto_escalada))

    def asegurar():
        cargas.append(1)
        return detector_grande

    monkeypatch.setattr(lg, "_ocr_nucleo", nucleo)
    monkeypatch.setattr(lg, "_asegurar_detector_escalada", asegurar)
    return lg, llamadas, cargas, detector_grande


def test_apagada_no_toca_nada(monkeypatch):
    lg, llamadas, cargas, _ = _legere_falso(monkeypatch, 0.9, 0.0)
    pagina, _ = lg._pagina_ocr(_Cruda(), {})
    assert llamadas == [None] and cargas == []
    assert not any(k.startswith("escalada") for k in pagina.diagnostico)


def test_sobre_umbral_escala_y_registra(monkeypatch):
    lg, llamadas, cargas, grande = _legere_falso(monkeypatch, 0.20, 0.03, escalar=True)
    pagina, _ = lg._pagina_ocr(_Cruda(), {})
    # se pide el detector grande (antes, para ver si está; la carga real es perezosa y única)
    assert llamadas == [None, grande] and cargas and set(cargas) == {1}
    d = pagina.diagnostico
    assert d["escalada_intentada"] is True and d["escalada_detector"] == "det_server"
    assert "0.2000 > 0.07" in d["escalada_motivo"] and d["escalada_prop_conf_baja_previa"] == 0.20
    assert d["prop_conf_baja"] == 0.03                    # el resultado es el de la pasada escalada
    assert "escalada" in d["tiempos_ms"]


def test_bajo_umbral_no_carga_el_detector_grande(monkeypatch):
    lg, llamadas, cargas, _ = _legere_falso(monkeypatch, 0.05, 0.0, escalar=True)
    pagina, _ = lg._pagina_ocr(_Cruda(), {})
    assert llamadas == [None] and cargas == []            # carga perezosa: nunca se pidió
    assert pagina.diagnostico["escalada_intentada"] is False


def test_umbral_por_entorno(monkeypatch):
    monkeypatch.setenv("LEGERE_ESCALAR_UMBRAL", "0.3")
    lg, llamadas, _, _ = _legere_falso(monkeypatch, 0.20, 0.0, escalar=True)
    lg._pagina_ocr(_Cruda(), {})
    assert llamadas == [None]                              # 0.20 <= 0.3: no escala


def test_perfil_con_det_server_ignora_el_opt_in(monkeypatch):
    lg, llamadas, cargas, _ = _legere_falso(monkeypatch, 0.9, 0.0, escalar=True, det_modelo="det_server")
    pagina, _ = lg._pagina_ocr(_Cruda(), {})
    assert llamadas == [None] and cargas == []
    assert not any(k.startswith("escalada") for k in pagina.diagnostico)


# ---------------------------- regla de eleccion (benchmark/selector) ----------------------------

def test_eleccion_texto_conserva_la_base_si_la_grande_lee_menos(monkeypatch):
    lg, llamadas, _, _ = _legere_falso(monkeypatch, 0.20, 0.03, texto_base="uno dos tres", texto_escalada="uno", escalar=True)
    pagina, _ = lg._pagina_ocr(_Cruda(), {})
    d = pagina.diagnostico
    assert llamadas[0] is None and len(llamadas) == 2          # la pasada grande SE hizo (y se paga)
    assert d["escalada_eleccion"] == "texto" and d["escalada_gano"] is False
    assert d["prop_conf_baja"] == 0.20 and "escalada" in d["tiempos_ms"]


def test_eleccion_texto_empate_conserva_la_base(monkeypatch):
    lg, _, _, _ = _legere_falso(monkeypatch, 0.20, 0.03, texto_base="abc", texto_escalada="abc", escalar=True)
    pagina, _ = lg._pagina_ocr(_Cruda(), {})
    assert pagina.diagnostico["escalada_gano"] is False and pagina.diagnostico["prop_conf_baja"] == 0.20


def test_eleccion_reemplazar_sustituye_siempre(monkeypatch):
    monkeypatch.setenv("LEGERE_ESCALAR_ELECCION", "reemplazar")
    lg, _, _, _ = _legere_falso(monkeypatch, 0.20, 0.03, texto_base="uno dos tres", texto_escalada="uno", escalar=True)
    pagina, _ = lg._pagina_ocr(_Cruda(), {})
    assert pagina.diagnostico["escalada_gano"] is True and pagina.diagnostico["prop_conf_baja"] == 0.03


def test_eleccion_invalida_se_ignora(monkeypatch):
    from legereocr.api import _escalada_eleccion
    monkeypatch.setenv("LEGERE_ESCALAR_ELECCION", "azar")
    assert _escalada_eleccion(SimpleNamespace(escalar_eleccion="reemplazar")) == "reemplazar"
    monkeypatch.setenv("LEGERE_ESCALAR_ELECCION", "TEXTO")
    assert _escalada_eleccion(SimpleNamespace(escalar_eleccion="reemplazar")) == "texto"


def test_sin_det_server_ni_red_la_escalada_se_salta_con_un_aviso(tmp_path, monkeypatch, caplog):
    # maximo escala por defecto (oct-2026) y det_server es opcional: su falta no puede tumbar páginas
    import logging

    import legereocr.api as api

    from legereocr.motores import descarga

    llamadas = []

    def falla(clave, destino, **_):
        llamadas.append(clave)
        raise OSError("sin red")

    monkeypatch.setenv("LEGERE_DESCARGA", "1")
    monkeypatch.setattr(descarga, "_descargar_clave", falla)
    ocr = api.Legere(perfil="maximo", modelos_dir=tmp_path / "m", workers=1)
    with caplog.at_level(logging.WARNING, logger="legereocr.api"):
        assert ocr._escalada_disponible() is False
        assert ocr._escalada_disponible() is False
    assert llamadas == [api.ESCALADA_DET_MODELO]
    assert sum("Escalada desactivada" in r.getMessage() for r in caplog.records) == 1


def test_escalada_respeta_legere_descarga_0(tmp_path, monkeypatch, capsys):
    # LEGERE_DESCARGA=0 apaga TODAS las descargas solas, también la del detector de la escalada (antes la ignoraba
    # y escribía su progreso en stdout)
    import legereocr.api as api
    from legereocr.motores import descarga

    monkeypatch.setenv("LEGERE_DESCARGA", "0")
    monkeypatch.setattr(descarga, "_descargar_clave", lambda *a, **k: pytest.fail("no debía descargar"))
    ocr = api.Legere(perfil="maximo", modelos_dir=tmp_path / "m", workers=1)
    assert ocr._escalada_disponible() is False
    assert capsys.readouterr().out == ""


def test_maximo_recorre_las_regiones_por_franjas_y_el_entorno_manda(monkeypatch):
    from legereocr.api import _escalada_banda
    perfil = resolver_perfil("maximo", HW)
    assert perfil.escalar_banda == 640
    assert _escalada_banda(perfil) == (640, 192)
    monkeypatch.setenv("LEGERE_ESCALAR_BANDA", "0")
    monkeypatch.setenv("LEGERE_ESCALAR_BANDA_SOLAPE", "256")
    assert _escalada_banda(perfil) == (0, 256)
    assert resolver_perfil("equilibrado", HW).escalar_banda == 0


class _SesionFalsa:
    """Sesión ORT falsa: mapa de probabilidad con una barra de texto por cada 100 px de alto (a ancho completo)."""

    def __init__(self):
        self.altos = []

    def get_inputs(self):
        return [SimpleNamespace(name="x")]

    def run(self, _salidas, entrada, *_a):
        tensor = entrada["x"]
        alto, ancho = tensor.shape[2:]
        self.altos.append(alto)
        mapa = np.zeros((1, 1, alto, ancho), np.float32)
        return [mapa]


def test_franjas_no_pasan_del_alto_y_cubren_la_region(monkeypatch):
    from legereocr.motores import deteccion

    det = deteccion.Detector("det_falso.onnx", None, banda_alto=640, banda_solape=192)
    sesion = _SesionFalsa()
    monkeypatch.setattr(det, "_asegurar_sesion", lambda: sesion)
    det._nombre_entrada = "x"
    cajas = det.detectar(np.full((1800, 1200, 3), 255, np.uint8), limite_lado=1800)
    assert cajas == []
    assert len(sesion.altos) >= 3 and max(sesion.altos) <= 640


def test_franjas_asignan_cada_caja_a_una_sola_franja(monkeypatch):
    """Una caja en la zona de solape sale UNA vez y en su sitio (sin dedupe: no se pierden cajas solapadas)."""
    from legereocr.motores import deteccion

    def falso_post(mapa, rx, ry, ancho, alto, **_kw):
        # una caja centrada a 1/2 del alto de la franja ancha y otra pegada al borde inferior
        return [np.array([[10, 100], [300, 100], [300, 140], [10, 140]], np.float32),
                np.array([[10, 600], [300, 600], [300, 636], [10, 636]], np.float32)]

    monkeypatch.setattr(deteccion, "postprocesar", falso_post)
    det = deteccion.Detector("det_falso.onnx", None, banda_alto=640, banda_solape=192)
    sesion = _SesionFalsa()
    monkeypatch.setattr(det, "_asegurar_sesion", lambda: sesion)
    det._nombre_entrada = "x"
    cajas = det.detectar(np.full((1280, 640, 3), 255, np.uint8), limite_lado=1280)
    ys = sorted(round(float(c[:, 1].mean())) for c in cajas)
    # franjas en y0 = 0, 448, 640 (la ultima alineada al final): zonas propias [0,544), [544,640), [640,1280)
    assert len(ys) == len(set(ys)), ys


def _detectar_costura(monkeypatch, por_franja):
    """Detector de franjas con cajas falsas por franja (y0 = 0, 448, 640 sobre una región de 1280 x 640)."""
    from legereocr.motores import deteccion

    llamadas = []

    def falso_post(mapa, rx, ry, ancho, alto, **_kw):
        k = len(llamadas)
        llamadas.append(k)
        return [np.array([[10, ya], [300, ya], [300, yb], [10, yb]], np.float32) for ya, yb in por_franja.get(k, [])]

    monkeypatch.setattr(deteccion, "postprocesar", falso_post)
    det = deteccion.Detector("det_falso.onnx", None, banda_alto=640, banda_solape=192)
    monkeypatch.setattr(det, "_asegurar_sesion", lambda: _SesionFalsa())
    det._nombre_entrada = "x"
    return det.detectar(np.full((1280, 640, 3), 255, np.uint8), limite_lado=1280)


def test_franjas_no_pierden_la_linea_en_la_costura(monkeypatch):
    """Costura en y = 544: la franja 0 ve el centro en 545 (fuera de su zona) y la 1 no ve la línea: se conserva."""
    cajas = _detectar_costura(monkeypatch, {0: [(525, 565)]})
    assert [round(float(c[:, 1].mean())) for c in cajas] == [545]


def test_franjas_no_duplican_la_linea_en_la_costura(monkeypatch):
    """Las dos franjas ven la misma línea con 1 px de diferencia en el centro (543.5 y 544.5): sale UNA vez."""
    cajas = _detectar_costura(monkeypatch, {0: [(523.5, 563.5)], 1: [(76.5, 116.5)]})
    assert len(cajas) == 1


def test_franjas_conservan_lineas_solapadas_distintas_en_la_costura(monkeypatch):
    """Dos líneas que se pisan (IoU < 0.5) a ambos lados de la costura no se confunden con un duplicado."""
    cajas = _detectar_costura(monkeypatch, {0: [(525, 565)], 1: [(112, 152)]})
    assert len(cajas) == 2


def test_det_server_truncado_salta_la_escalada_sin_tumbar_la_pagina(tmp_path, monkeypatch, caplog):
    """Un det_server de 0 bytes (descarga cortada) falla la verificación de SHA-256 al abrir la sesión: la escalada
    se salta con UN aviso, igual que si faltara el archivo."""
    import logging

    import legereocr.api as api
    from legereocr.motores.descarga import ruta_modelo

    carpeta = tmp_path / "m"
    carpeta.mkdir()
    ruta_modelo(api.ESCALADA_DET_MODELO, carpeta).write_bytes(b"")
    ocr = api.Legere(perfil="maximo", modelos_dir=carpeta, workers=1)
    with caplog.at_level(logging.WARNING, logger="legereocr.api"):
        assert ocr._escalada_disponible() is False
        assert ocr._escalada_disponible() is False
    assert sum("Escalada desactivada" in r.getMessage() for r in caplog.records) == 1


def _dedupe_referencia(todas):
    """El recorrido par a par original (O(n²)): la versión vectorizada debe decidir exactamente lo mismo."""
    from legereocr.motores.deteccion import _envolvente, _iou_aabb
    sobrevive = [True] * len(todas)
    for i, (ci, ki, di) in enumerate(todas):
        if not sobrevive[i]:
            continue
        for j in range(i + 1, len(todas)):
            cj, kj, dj = todas[j]
            if kj != ki and sobrevive[j] and _iou_aabb(_envolvente(ci), _envolvente(cj)) > 0.5:
                sobrevive[j if di >= dj else i] = False
                if not sobrevive[i]:
                    break
    return sobrevive


def _cajas_costura(rng, n):
    """Líneas al azar en 4 franjas, con copias corridas 0-3 px en la franja vecina (los duplicados de costura)."""
    todas = []
    for _ in range(n):
        x0, y0 = rng.uniform(0, 1500), rng.uniform(0, 1800)
        w, h = rng.uniform(20, 600), rng.uniform(8, 60)
        k = int(y0 // 448)
        for franja, dy in ((k, 0.0), (k + 1, rng.uniform(-3, 3))) if rng.random() < 0.3 else ((k, 0.0),):
            c = np.array([[x0, y0 + dy], [x0 + w, y0 + dy], [x0 + w, y0 + h + dy], [x0, y0 + h + dy]], np.float32)
            todas.append((c, franja, float(rng.integers(0, 40))))
    return todas


def test_dedupe_de_costura_vectorizado_decide_igual_que_el_par_a_par():
    from legereocr.motores.deteccion import _dedupe_costura
    rng = np.random.default_rng(81)
    for n in (0, 1, 2, 7, 60, 300):
        todas = _cajas_costura(rng, n)
        assert _dedupe_costura(todas) == _dedupe_referencia(todas)


def test_dedupe_de_costura_no_es_cuadratico_en_python():
    """Con 3000 cajas el recorrido par a par tardaba ~40 s; por bloques, una fracción de segundo."""
    import time
    from legereocr.motores.deteccion import _dedupe_costura
    todas = _cajas_costura(np.random.default_rng(82), 3000)
    t = time.perf_counter()
    _dedupe_costura(todas)
    assert time.perf_counter() - t < 5.0


def _detectar_costura_x(monkeypatch, por_franja):
    """Como ``_detectar_costura`` pero cada caja falsa lleva su propio x: (x0, x1, y0, y1) por franja."""
    from legereocr.motores import deteccion

    llamadas = []

    def falso_post(mapa, rx, ry, ancho, alto, **_kw):
        k = len(llamadas)
        llamadas.append(k)
        return [np.array([[xa, ya], [xb, ya], [xb, yb], [xa, yb]], np.float32) for xa, xb, ya, yb in por_franja.get(k, [])]

    monkeypatch.setattr(deteccion, "postprocesar", falso_post)
    det = deteccion.Detector("det_falso.onnx", None, banda_alto=640, banda_solape=192)
    monkeypatch.setattr(det, "_asegurar_sesion", lambda: _SesionFalsa())
    det._nombre_entrada = "x"
    return det.detectar(np.full((1280, 640, 3), 255, np.uint8), limite_lado=1280)


def test_franjas_unen_la_caja_alta_partida_por_la_costura(monkeypatch):
    """Un título de 390 px (330 a 720) no cabe en el solape de 192: la franja 0 ve hasta su borde y la 1 desde el suyo."""
    cajas = _detectar_costura_x(monkeypatch, {0: [(10, 300, 330, 632)], 1: [(14, 296, 0, 272)]})
    assert len(cajas) == 1
    ys = cajas[0][:, 1]
    assert ys.min() == pytest.approx(330) and ys.max() == pytest.approx(720)


def test_franjas_no_unen_fragmentos_en_columnas_distintas(monkeypatch):
    """Dos cajas altas pegadas a la costura pero sin solape en x son dos objetos."""
    cajas = _detectar_costura_x(monkeypatch, {0: [(10, 100, 330, 632)], 1: [(200, 300, 0, 272)]})
    assert len(cajas) == 2


def test_franjas_no_unen_una_caja_que_no_llega_al_solape(monkeypatch):
    """Una línea normal pegada al borde de una franja no se une con la que la franja vecina ve entera."""
    cajas = _detectar_costura_x(monkeypatch, {0: [(10, 300, 600, 636)], 1: [(10, 300, 152, 192)]})
    assert len(cajas) == 1     # la del dedupe de siempre (misma línea vista por dos franjas), sin unión de alturas
    assert cajas[0][:, 1].max() - cajas[0][:, 1].min() < 60


def _fragmento(k, x0, x1, y0, y1, arriba, abajo):
    return {"caja": np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32), "k": k, "ctx": 10.0,
            "unida": False, "arriba": arriba, "abajo": abajo}


def test_union_de_costura_encadena_tres_franjas():
    from legereocr.motores.deteccion import _unir_fragmentos_de_costura
    items = [_fragmento(0, 10, 60, 100, 640, False, True),
             _fragmento(1, 10, 60, 448, 1088, True, True),
             _fragmento(2, 10, 60, 896, 1300, True, False)]
    sal = _unir_fragmentos_de_costura(items, {0: 192.0, 1: 192.0})
    assert len(sal) == 1
    c = sal[0]["caja"]
    assert c[:, 1].min() == 100 and c[:, 1].max() == 1300 and sal[0]["unida"]


def test_union_de_costura_no_es_cuadratica_en_python():
    """3000 fragmentos que tocan el borde y casi todos emparejables: la unión sale de numpy, no de un doble bucle."""
    import time
    from legereocr.motores.deteccion import _unir_fragmentos_de_costura
    rng = np.random.default_rng(83)
    items = []
    for i in range(3000):
        x0 = float(rng.uniform(0, 40))
        x1 = x0 + 400.0 + float(rng.uniform(0, 40))
        items.append(_fragmento(0, x0, x1, 100.0, 640.0, False, True) if i % 2 == 0
                     else _fragmento(1, x0, x1, 448.0, 1000.0, True, False))
    t = time.perf_counter()
    sal = _unir_fragmentos_de_costura(items, {0: 192.0})
    assert time.perf_counter() - t < 5.0
    assert len(sal) == 1500 and all(it["unida"] for it in sal)

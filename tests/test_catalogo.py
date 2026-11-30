"""Catálogo de modelos (det/rec elegibles) y dispositivo GPU opcional: sin modelos reales ni GPU."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from legereocr.motores import catalogo, descarga, dispositivo, reconocimiento, sesiones
from legereocr.motores.deteccion import PARAMETROS_DET
from legereocr.perfiles import resolver_perfil

HW = {"nombre_cpu": "x", "nucleos_fisicos": 12, "hilos_logicos": 24, "ram_total_mb": 65536,
      "ram_disponible_mb": 50000, "avx2": True, "avx512": True, "vnni": True,
      "metodo_nucleos": "t", "limite_contenedor": None}


# ------------------------------ registro ------------------------------

def test_catalogo_apunta_al_registro_con_hash_y_commit_fijados():
    for v in catalogo.CATALOGO:
        m = descarga.REGISTRO[v.clave]
        assert m.rol == v.rol
        assert m.sha256_conocidos, v.clave
    for clave in ("det_v6_tiny", "det_v6_small", "det_v6_medium", "rec_v6_tiny",
                  "rec_v6_small", "rec_v6_medium", "rec_v5_server"):
        m = descarga.REGISTRO[clave]
        assert m.opcional                                    # nunca bloquea el OCR base
        assert m.espejos[0].url.startswith("https://huggingface.co/PaddlePaddle/")
        assert "/resolve/main/" not in m.espejos[0].url      # commit fijado
        assert m.espejos[0].sha256 in m.sha256_conocidos


def test_recs_de_catalogo_leen_latin_y_traen_yml_con_sha():
    for clave in ("rec_v6_tiny", "rec_v6_small", "rec_v6_medium", "rec_v5_server"):
        m = descarga.REGISTRO[clave]
        assert m.charset_filtro == "latin"
        assert m.charset_yml_url.startswith("https://") and len(m.charset_yml_sha256) == 64
        assert len(m.charset_sha256) == 64
    assert descarga.REGISTRO["rec_latin"].charset_filtro == ""     # el default no se filtra


def test_descarga_por_defecto_no_incluye_variantes_de_catalogo():
    for clave in ("det_v6_small", "det_v6_medium"):
        assert clave in descarga._SOLO_CATALOGO
    # det_v6_tiny es el detector de equilibrado y maximo: sí entra en la descarga por defecto
    assert "det_v6_tiny" not in descarga._SOLO_CATALOGO


def test_umbrales_det_v6_salen_del_yml_oficial():
    assert PARAMETROS_DET["PP-OCRv6_tiny_det"]["umbral_caja"] == 0.4
    for nombre in ("PP-OCRv6_small_det", "PP-OCRv6_medium_det"):
        assert PARAMETROS_DET[nombre] == {"umbral_binario": 0.2, "umbral_caja": 0.45,
                                          "ratio_unclip": 1.4}
    # el archivo de cada clave coincide con la clave de umbrales
    for clave in ("det_v6_tiny", "det_v6_small", "det_v6_medium"):
        assert descarga.REGISTRO[clave].archivo.removesuffix(".onnx") in PARAMETROS_DET


# ------------------------------ entorno y overrides ------------------------------

def test_env_rec_y_det_modelo_aceptan_claves_del_catalogo(monkeypatch):
    monkeypatch.setenv("LEGERE_REC_MODELO", "rec_v6_small")
    monkeypatch.setenv("LEGERE_DET_MODELO", "det_v6_tiny")
    p = resolver_perfil("maximo", HW)
    assert (p.rec_modelo, p.det_modelo) == ("rec_v6_small", "det_v6_tiny")


def test_env_rec_modelo_invalido_se_ignora(monkeypatch, caplog):
    monkeypatch.setenv("LEGERE_REC_MODELO", "det_v6_tiny")     # es un detector
    with caplog.at_level(logging.WARNING):
        p = resolver_perfil("maximo", HW)
    assert p.rec_modelo == "rec_latin"
    assert any("LEGERE_REC_MODELO" in r.message and "ignorada" in r.message for r in caplog.records)


def test_override_validado_por_rol_al_cargar_motores(tmp_path):
    from legereocr import Legere
    from legereocr.api import ModelosFaltantesError

    lg = Legere(modelos_dir=tmp_path, rec_modelo="det_mobile")
    try:
        with pytest.raises(ModelosFaltantesError, match="rec_modelo"):
            lg._asegurar_motores()
    finally:
        lg.cerrar()
    lg = Legere(modelos_dir=tmp_path, rec_modelo="rec_v6_tiny", det_modelo="det_v6_small")
    try:
        assert (lg.perfil.rec_modelo, lg.perfil.det_modelo) == ("rec_v6_tiny", "det_v6_small")
        assert lg.perfil.rec_int8 is None and lg.perfil.det_int8 is None
    finally:
        lg.cerrar()


def test_detector_por_defecto_ausente_cae_a_det_mobile_con_aviso(tmp_path, monkeypatch, caplog):
    from legereocr import Legere

    monkeypatch.delenv("LEGERE_DET_MODELO", raising=False)
    (tmp_path / descarga.REGISTRO["det_mobile"].archivo).write_bytes(b"x")
    lg = Legere("equilibrado", modelos_dir=tmp_path)
    try:
        with caplog.at_level(logging.WARNING, logger="legereocr.api"):
            lg._respaldo_detector()
        assert lg.perfil.det_modelo == "det_mobile"
        assert any("det_v6_tiny" in r.getMessage() for r in caplog.records)
    finally:
        lg.cerrar()


def test_detector_pedido_o_sin_respaldo_no_se_sustituye(tmp_path, monkeypatch):
    from legereocr import Legere

    monkeypatch.delenv("LEGERE_DET_MODELO", raising=False)
    respaldo = tmp_path / descarga.REGISTRO["det_mobile"].archivo
    respaldo.write_bytes(b"x")

    def detector(**kw):
        lg = Legere("equilibrado", modelos_dir=tmp_path, **kw)
        try:
            lg._respaldo_detector()
            return lg.perfil.det_modelo
        finally:
            lg.cerrar()

    assert detector(det_modelo="det_v6_tiny") == "det_v6_tiny"     # pedido por argumento
    monkeypatch.setenv("LEGERE_DET_MODELO", "det_v6_tiny")
    assert detector() == "det_v6_tiny"                              # pedido por entorno
    monkeypatch.delenv("LEGERE_DET_MODELO")
    respaldo.unlink()
    assert detector() == "det_v6_tiny"     # sin det_mobile no hay respaldo: falla al cargar


# ------------------------------ restricción de charset en el Reconocedor ------------------------------

class _Ent:
    name = "x"


class _Sal:
    shape = [1, None, 6]


class _SesionFalsa:
    """6 clases CTC: blank, a, b, c, ñ, espacio (charset de 4)."""

    def __init__(self, probs):
        self._probs = probs

    def get_inputs(self):
        return [_Ent()]

    def get_outputs(self):
        return [_Sal()]

    def run(self, _salidas, alimentacion):
        n = next(iter(alimentacion.values())).shape[0]
        return [np.repeat(self._probs[None], n, axis=0)]


def _reconocer(monkeypatch, tmp_path, permitidos):
    charset = tmp_path / "cs.txt"
    charset.write_text("a\nb\nc\nñ\n", encoding="utf-8", newline="\n")
    # T=8 pasos: 'b' domina el paso 0 (con 'a' segunda), luego 'ñ'; los demás, blank
    p = np.full((8, 6), 0.001, dtype=np.float32)
    p[:, 0] = 0.9
    p[0] = [0.05, 0.3, 0.6, 0.02, 0.02, 0.01]
    p[3] = [0.05, 0.02, 0.02, 0.01, 0.9, 0.0]
    p /= p.sum(axis=1, keepdims=True)
    monkeypatch.setattr(reconocimiento, "crear_sesion", lambda *a, **k: _SesionFalsa(p))
    rec = reconocimiento.Reconocedor(tmp_path / "m.onnx", charset, permitidos=permitidos)
    img = np.full((48, 200, 3), 255, dtype=np.uint8)
    caja = np.array([[0, 0], [199, 0], [199, 47], [0, 47]], dtype=np.float32)
    return rec, rec.reconocer(img, [caja])[0]


def test_reconocedor_sin_filtro_lee_charset_completo(monkeypatch, tmp_path):
    rec, linea = _reconocer(monkeypatch, tmp_path, None)
    assert rec.tabla_ctc == ["", "a", "b", "c", "ñ", " "]
    assert linea.texto == "bñ"


def test_reconocedor_con_filtro_descarta_columnas_y_renormaliza(monkeypatch, tmp_path):
    rec, linea = _reconocer(monkeypatch, tmp_path, {"a", "ñ", "c"})
    assert rec.tabla_ctc == ["", "a", "c", "ñ", " "]        # 'b' fuera; blank y espacio se conservan
    assert linea.texto == "añ"                                # el paso de 'b' pasa a su segunda opción


# ------------------------------ dispositivo ------------------------------

def _con_proveedores(monkeypatch, lista):
    monkeypatch.setattr(dispositivo, "proveedores_ort", lambda: list(lista))
    monkeypatch.setattr(dispositivo, "_avisados", set())
    monkeypatch.setattr(dispositivo, "_inutilizables", set())


def test_dispositivo_auto_sin_gpu_es_cpu(monkeypatch):
    _con_proveedores(monkeypatch, ["CPUExecutionProvider"])
    assert dispositivo.resolver_dispositivo("auto") == ("cpu", ["CPUExecutionProvider"])
    assert dispositivo.resolver_dispositivo(None)[0] == "cpu"


def test_dispositivo_auto_prefiere_cuda_y_luego_directml(monkeypatch):
    _con_proveedores(monkeypatch, ["DmlExecutionProvider", "CUDAExecutionProvider",
                                   "CPUExecutionProvider"])
    assert dispositivo.resolver_dispositivo("auto")[0] == "cuda"
    _con_proveedores(monkeypatch, ["DmlExecutionProvider", "CPUExecutionProvider"])
    disp, provs = dispositivo.resolver_dispositivo("auto")
    assert (disp, provs) == ("directml", ["DmlExecutionProvider", "CPUExecutionProvider"])


def test_dispositivo_cpu_explicito_ignora_la_gpu(monkeypatch):
    _con_proveedores(monkeypatch, ["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert dispositivo.resolver_dispositivo("cpu")[0] == "cpu"


def test_gpu_pedida_y_ausente_cae_a_cpu_con_aviso_una_vez(monkeypatch, caplog):
    _con_proveedores(monkeypatch, ["CPUExecutionProvider"])
    with caplog.at_level(logging.WARNING):
        assert dispositivo.resolver_dispositivo("directml")[0] == "cpu"
        assert dispositivo.resolver_dispositivo("directml")[0] == "cpu"
    avisos = [r.message for r in caplog.records if "DmlExecutionProvider" in r.message]
    assert len(avisos) == 1 and "extra gpu" in avisos[0]


def test_valor_de_dispositivo_desconocido_se_trata_como_auto(monkeypatch, caplog):
    _con_proveedores(monkeypatch, ["CPUExecutionProvider"])
    with caplog.at_level(logging.WARNING):
        assert dispositivo.resolver_dispositivo("tpu")[0] == "cpu"
    assert any("desconocido" in r.message for r in caplog.records)


def test_env_dispositivo_pisa_el_perfil(monkeypatch):
    monkeypatch.setenv("LEGERE_DISPOSITIVO", "cpu")
    assert resolver_perfil("maximo", HW).dispositivo == "cpu"
    monkeypatch.setenv("LEGERE_DISPOSITIVO", "tpu")
    assert resolver_perfil("maximo", HW).dispositivo == "auto"      # inválido: se ignora


class _SesionGpu:
    def __init__(self, activos):
        self._activos = activos

    def get_providers(self):
        return self._activos


def _modelo_falso(tmp_path):
    ruta = tmp_path / "modelo_de_prueba.onnx"
    ruta.write_bytes(b"onnx falso")
    return ruta


def test_crear_sesion_usa_proveedores_gpu_con_bytes_verificados(monkeypatch, tmp_path):
    _con_proveedores(monkeypatch, ["DmlExecutionProvider", "CPUExecutionProvider"])
    llamadas = []

    def abrir(datos, opciones=None, proveedores=("CPUExecutionProvider",)):
        llamadas.append((datos, list(proveedores), opciones.enable_mem_pattern))
        return _SesionGpu(list(proveedores))

    monkeypatch.setattr(sesiones, "abrir_sesion_bytes", abrir)
    perfil = SimpleNamespace(dispositivo="auto", motor="ort", intra_op=2, arena=False, spinning=False)
    s = sesiones.crear_sesion(_modelo_falso(tmp_path), perfil, dir_cache=tmp_path / "c")
    assert s.get_providers()[0] == "DmlExecutionProvider"
    datos, provs, mem_pattern = llamadas[0]
    assert datos == b"onnx falso" and provs == ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert mem_pattern is False                       # requisito de DirectML
    assert not (tmp_path / "c").exists() or not list((tmp_path / "c").iterdir())   # sin caché de grafo


def test_crear_sesion_gpu_que_falla_cae_a_cpu_con_aviso(monkeypatch, tmp_path, caplog):
    _con_proveedores(monkeypatch, ["CUDAExecutionProvider", "CPUExecutionProvider"])
    vistos = []

    def abrir(datos, opciones=None, proveedores=("CPUExecutionProvider",)):
        vistos.append(list(proveedores))
        if proveedores[0] == "CUDAExecutionProvider":
            raise RuntimeError("falta cudnn")
        return _SesionGpu(["CPUExecutionProvider"])

    monkeypatch.setattr(sesiones, "abrir_sesion_bytes", abrir)
    perfil = SimpleNamespace(dispositivo="cuda", motor="ort", intra_op=2, arena=False, spinning=False)
    with caplog.at_level(logging.WARNING):
        s = sesiones.crear_sesion(_modelo_falso(tmp_path), perfil, dir_cache=tmp_path / "c")
    assert s.get_providers() == ["CPUExecutionProvider"]
    assert vistos[0][0] == "CUDAExecutionProvider" and vistos[-1] == ["CPUExecutionProvider"]
    assert any("GPU" in r.message and "CPU" in r.message for r in caplog.records)
    # no se reintenta la GPU en las sesiones siguientes de este proceso
    assert dispositivo.resolver_dispositivo("cuda")[0] == "cpu"
    assert dispositivo.resolver_dispositivo("auto")[0] == "cpu"


def test_crear_sesion_gpu_que_ort_deja_en_cpu_se_trata_como_respaldo(monkeypatch, tmp_path, caplog):
    _con_proveedores(monkeypatch, ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(sesiones, "abrir_sesion_bytes",
                        lambda datos, opciones=None, proveedores=("CPUExecutionProvider",):
                        _SesionGpu(["CPUExecutionProvider"]))
    perfil = SimpleNamespace(dispositivo="directml", motor="ort", intra_op=2, arena=False,
                             spinning=False)
    with caplog.at_level(logging.WARNING):
        sesiones.crear_sesion(_modelo_falso(tmp_path), perfil, dir_cache=tmp_path / "c")
    assert any("al frente" in r.message for r in caplog.records)


def test_crear_sesion_arena_solo_para_el_rol_rec(monkeypatch, tmp_path):
    _con_proveedores(monkeypatch, ["CPUExecutionProvider"])
    vistos = []

    def abrir(datos, opciones=None, proveedores=("CPUExecutionProvider",)):
        vistos.append(opciones.enable_cpu_mem_arena)
        return _SesionGpu(list(proveedores))

    monkeypatch.setattr(sesiones, "abrir_sesion_bytes", abrir)
    perfil = SimpleNamespace(dispositivo="cpu", motor="ort", intra_op=2, arena=False,
                             arena_rec=True, spinning=False)
    modelo = _modelo_falso(tmp_path)
    for rol in (None, "rec", "rec"):
        sesiones.crear_sesion(modelo, perfil, dir_cache=tmp_path / "c", rol=rol)
    perfil.arena_rec = False
    sesiones.crear_sesion(modelo, perfil, dir_cache=tmp_path / "c", rol="rec")
    assert vistos[0] is False and vistos[1] is True and vistos[-1] is False

"""Caché de modelos compilados de OpenVINO: el blob es código nativo, se FIRMA y se verifica ANTES de cargarlo.

Amenaza cubierta: quien puede escribir en la carpeta de caché pero no es esta cuenta no debe poder hacer que
Legere cargue un blob suyo (antes bastaba reescribir blob + manifiesto). Lo que se verifica es lo que se carga
(un solo descriptor, sin releer por ruta). Un compilado de otra OpenVINO, otra CPU u otra configuración nunca
carga.
"""
import os
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from legereocr.motores import clave_cache
from legereocr.motores import openvino_motor as ovm
from legereocr.motores.sesiones import directorio_cache, verificar_modelo

MODELOS = Path(os.environ.get("LEGERE_MODELOS") or Path(__file__).resolve().parent.parent / "modelos")
ORI = MODELOS / "ch_PP-LCNet_x0_25_textline_ori.onnx"
CLAVE = b"k" * 32


@pytest.fixture
def clave_aislada(tmp_path, monkeypatch):
    """La clave de la cuenta vive en una carpeta de la prueba, no en el perfil real."""
    ruta = tmp_path / "privado" / "clave"
    monkeypatch.setattr(clave_cache, "ruta_clave", lambda: ruta)
    clave_cache._olvidar()
    yield ruta
    clave_cache._olvidar()


def _comp(sha="a" * 64, ver="2026.4", plugin="b1", cpu=None, cfg=None):
    return ovm.componentes_cache(sha, ver, plugin, cpu or {"isa": ["AVX2"], "nucleos": 8},
                                 cfg or {"INFERENCE_NUM_THREADS": 2, "INFERENCE_PRECISION_HINT": "f32"})


def _publicar(carpeta, datos=b"blob-legitimo", comp=None, clave=CLAVE):
    comp = comp or _comp()
    ruta = carpeta / ovm.nombre_entrada("m", comp)
    ovm.escribir_entrada(ruta, datos, comp, clave)
    return ruta, comp


# --- lógica pura (sin openvino) ---------------------------------------------------------------------
def test_entrada_firmada_se_lee_y_un_solo_archivo_sin_temporales(tmp_path):
    ruta, comp = _publicar(tmp_path)
    assert ovm.leer_entrada(ruta, comp, CLAVE) == b"blob-legitimo"
    assert [p.name for p in tmp_path.iterdir()] == [ruta.name]


@pytest.mark.parametrize("desde_el_final", [1, 20])
def test_un_byte_alterado_en_blob_o_cabecera_se_rechaza(tmp_path, desde_el_final):
    ruta, comp = _publicar(tmp_path)
    for pos in (len(ruta.read_bytes()) - desde_el_final, 20):
        _publicar(tmp_path)
        b = bytearray(ruta.read_bytes())
        b[pos] ^= 0x01
        ruta.write_bytes(bytes(b))
        assert ovm.leer_entrada(ruta, comp, CLAVE) is None


def test_falsificacion_con_otra_clave_no_carga(tmp_path):
    """Escribir la carpeta no basta: blob + cabecera + sha256 coherentes, pero firmados sin NUESTRA clave."""
    ruta, comp = _publicar(tmp_path, datos=b"blob-del-atacante", clave=b"x" * 32)
    assert ovm.leer_entrada(ruta, comp, CLAVE) is None


@pytest.mark.parametrize("cambio", [
    dict(sha="c" * 64), dict(ver="2026.5"), dict(plugin="b2"),
    dict(cpu={"isa": ["AVX2", "AVX512F"], "nucleos": 8}), dict(cpu={"isa": ["AVX2"], "nucleos": 16}),
    dict(cfg={"INFERENCE_NUM_THREADS": 4, "INFERENCE_PRECISION_HINT": "f32"}),
    dict(cfg={"INFERENCE_NUM_THREADS": 2, "INFERENCE_PRECISION_HINT": "f32", "NUM_STREAMS": 2}),
    dict(cfg={"INFERENCE_NUM_THREADS": 2, "INFERENCE_PRECISION_HINT": "f32",
              "CPU_RUNTIME_CACHE_CAPACITY": 8}),
])
def test_otra_version_cpu_o_configuracion_nunca_carga(tmp_path, cambio):
    ruta, _ = _publicar(tmp_path)
    otro = _comp(**cambio)
    assert ovm.nombre_entrada("m", otro) != ruta.name
    # aun si el archivo viejo se renombra al nombre esperado, los componentes firmados no casan
    destino = tmp_path / ovm.nombre_entrada("m", otro)
    ruta.rename(destino)
    assert ovm.leer_entrada(destino, otro, CLAVE) is None


def test_cabecera_gigante_o_truncada_se_rechaza(tmp_path):
    ruta, comp = _publicar(tmp_path)
    datos = ruta.read_bytes()
    ruta.write_bytes(datos[:len(ovm._MAGIA)] + (1 << 30).to_bytes(4, "big") + datos[len(ovm._MAGIA) + 4:])
    assert ovm.leer_entrada(ruta, comp, CLAVE) is None
    ruta.write_bytes(datos[:-3])
    assert ovm.leer_entrada(ruta, comp, CLAVE) is None
    ruta.write_bytes(datos + b"extra")
    assert ovm.leer_entrada(ruta, comp, CLAVE) is None


def test_huella_cpu_sin_subprocesos(monkeypatch):
    import subprocess

    def prohibido(*a, **k):
        raise AssertionError("la huella de CPU no debe lanzar procesos (py-cpuinfo cuesta ~2 s)")
    monkeypatch.setattr(subprocess, "Popen", prohibido)

    class Core:
        def get_property(self, dev, prop):
            return {"FULL_DEVICE_NAME": "CPU X ", "OPTIMIZATION_CAPABILITIES": ["FP32", "BF16"]}[prop]
    h = ovm.huella_cpu(Core())
    assert h["FULL_DEVICE_NAME"] == "CPU X" and h["OPTIMIZATION_CAPABILITIES"] == ["BF16", "FP32"]
    assert h["DEVICE_ARCHITECTURE"] is None and h["nucleos"] == os.cpu_count()
    assert isinstance(h["isa"], list) and h["isa"]          # numpy ve la ISA real de esta máquina


def test_cache_se_apaga_por_entorno(monkeypatch):
    assert ovm.cache_activa()
    monkeypatch.setenv("LEGERE_OV_CACHE", "0")
    assert not ovm.cache_activa()


def test_clave_vive_fuera_de_la_carpeta_de_cache():
    cache = directorio_cache().resolve()
    assert cache not in clave_cache.ruta_clave().resolve().parents


# --- _compilar_con_cache con un OpenVINO simulado ------------------------------------------------------
class _Version:
    build_number = "b1"


class _CoreFalso:
    def __init__(self):
        self.importados: list[bytes] = []
        self.compilados = 0

    def get_versions(self, dev):
        return {"CPU": _Version()}

    def get_property(self, dev, prop):
        return "CPU falsa"

    def import_model(self, datos, dev, config):
        self.importados.append(bytes(datos))
        return ("importado", bytes(datos))

    def read_model(self, model):
        return model

    def compile_model(self, modelo, dev, config):
        self.compilados += 1

        class _Compilado:
            def export_model(self_inner):
                return b"blob-legitimo"
        return _Compilado()


def _sesion_falsa(monkeypatch, tmp_path):
    core = _CoreFalso()
    monkeypatch.setattr(ovm, "_obtener_core", lambda: core)
    s = object.__new__(ovm.SesionOpenVINO)
    s._ov = type("ov", (), {"__version__": "2026.4"})
    s._ruta = Path("m.onnx")
    s._config = {"INFERENCE_NUM_THREADS": 2, "INFERENCE_PRECISION_HINT": "f32"}
    s._modelo = None
    return s, core


def test_ciclo_compila_publica_y_luego_importa_lo_verificado(tmp_path, monkeypatch, clave_aislada):
    s, core = _sesion_falsa(monkeypatch, tmp_path)
    s._compilar_con_cache(b"onnx", "a" * 64, tmp_path / "cache")
    assert core.compilados == 1 and core.importados == []
    assert s._compilar_con_cache(b"onnx", "a" * 64, tmp_path / "cache") == ("importado", b"blob-legitimo")
    assert core.compilados == 1


def test_carpeta_escribible_por_otro_no_da_ejecucion(tmp_path, monkeypatch, clave_aislada):
    """El atacante pisa la entrada con un blob suyo, cabecera coherente y sha256 correcto (sin la clave)."""
    s, core = _sesion_falsa(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    s._compilar_con_cache(b"onnx", "a" * 64, cache)
    entrada = next(cache.glob("*.ovc"))
    falsos = ovm.componentes_cache("a" * 64, "2026.4", "b1", ovm.huella_cpu(core), s._config)
    ovm.escribir_entrada(entrada, b"blob-del-atacante", falsos, b"x" * 32)
    s._compilar_con_cache(b"onnx", "a" * 64, cache)
    assert b"blob-del-atacante" not in core.importados
    assert core.compilados == 2                                 # recompiló desde el ONNX verificado
    s._compilar_con_cache(b"onnx", "a" * 64, cache)             # y republicó con NUESTRA firma
    assert core.importados == [b"blob-legitimo"]


def test_toctou_se_carga_el_buffer_verificado_no_un_releer(tmp_path, monkeypatch, clave_aislada):
    """Cambiar el archivo justo DESPUÉS de verificar no cambia lo que recibe import_model."""
    s, core = _sesion_falsa(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    s._compilar_con_cache(b"onnx", "a" * 64, cache)
    real = ovm.leer_entrada

    def leer_y_cambiar(ruta, comp, clave):
        datos = real(ruta, comp, clave)
        ruta.write_bytes(b"MALICIOSO" * 100)                     # carrera ganada por el atacante
        return datos
    monkeypatch.setattr(ovm, "leer_entrada", leer_y_cambiar)
    s._compilar_con_cache(b"onnx", "a" * 64, cache)
    assert core.importados == [b"blob-legitimo"]


def test_sin_clave_privada_compila_sin_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(clave_cache, "obtener", lambda: None)
    s, core = _sesion_falsa(monkeypatch, tmp_path)
    cache = tmp_path / "cache"
    for _ in range(2):
        s._compilar_con_cache(b"onnx", "a" * 64, cache)
    assert core.compilados == 2 and core.importados == []
    assert not cache.exists() or not list(cache.iterdir())


def test_entradas_obsoletas_del_mismo_modelo_se_borran(tmp_path):
    vieja, _ = _publicar(tmp_path, comp=_comp(ver="2025.1"))
    otra_modelo = tmp_path / "otro_ov_0000000000000000.ovc"
    otra_modelo.write_bytes(b"x")
    hace_mucho = vieja.stat().st_mtime - 8 * 86400
    os.utime(vieja, (hace_mucho, hace_mucho))
    os.utime(otra_modelo, (hace_mucho, hace_mucho))
    nueva, _ = _publicar(tmp_path)
    assert nueva.exists() and not vieja.exists() and otra_modelo.exists()


# --- clave de la cuenta ----------------------------------------------------------------------------------
def test_clave_persistente_y_no_en_claro(clave_aislada):
    k1 = clave_cache.obtener()
    assert k1 is not None and len(k1) == 32
    clave_cache._olvidar()
    assert clave_cache.obtener() == k1
    if sys.platform == "win32":
        assert k1 not in clave_aislada.read_bytes()            # cifrada con DPAPI (POSIX: 0600, abajo)


def test_creacion_concurrente_converge_a_una_clave(clave_aislada):
    claves, barrera = [], threading.Barrier(8)

    def crear():
        barrera.wait()
        claves.append(clave_cache._cargar_o_crear(clave_aislada))
    hilos = [threading.Thread(target=crear) for _ in range(8)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    assert len(set(claves)) == 1 and len(claves) == 8
    assert [p.name for p in clave_aislada.parent.iterdir()] == [clave_aislada.name]


@pytest.mark.skipif(sys.platform != "win32", reason="DPAPI")
def test_windows_clave_plantada_se_reemplaza(clave_aislada):
    """Quien pisa el archivo no fija la clave: lo que no descifra con ESTA cuenta se descarta."""
    clave_aislada.parent.mkdir(parents=True)
    clave_aislada.write_bytes(b"A" * 32)                         # «clave» en claro que el atacante conoce
    k = clave_cache.obtener()
    assert k is not None and k != b"A" * 32
    assert clave_cache._dpapi(clave_aislada.read_bytes(), cifrar=False) == k


@pytest.mark.skipif(sys.platform == "win32", reason="permisos POSIX")
def test_posix_clave_con_permisos_abiertos_apaga_la_cache(clave_aislada):
    k = clave_cache.obtener()
    assert k is not None
    assert (os.stat(clave_aislada).st_mode & 0o777) == 0o600
    assert (os.stat(clave_aislada.parent).st_mode & 0o777) == 0o700
    os.chmod(clave_aislada, 0o644)
    clave_cache._olvidar()
    assert clave_cache.obtener() is None


# --- con openvino real -------------------------------------------------------------------------------
requiere_ov = pytest.mark.skipif(not ovm.disponible() or not ORI.exists(),
                                 reason="requiere openvino y modelos/")


def _correr(sesion):
    x = np.random.default_rng(0).random((2, 3, 80, 160), dtype=np.float32)
    return sesion.run(None, {sesion.get_inputs()[0].name: x})


@requiere_ov
def test_segundo_arranque_usa_entrada_con_salida_identica(tmp_path, clave_aislada):
    sha = verificar_modelo(ORI)
    s1 = ovm.SesionOpenVINO(ORI, sha, 2, tmp_path)
    assert [p.suffix for p in tmp_path.iterdir() if p.is_file()] == [".ovc"]
    s2 = ovm.SesionOpenVINO(ORI, sha, 2, tmp_path)
    assert s2._modelo is None                                   # vino de la caché, no recompiló
    for a, b in zip(_correr(s1), _correr(s2)):
        assert np.array_equal(a, b)
    assert s1.get_inputs()[0].shape == s2.get_inputs()[0].shape
    s1.cerrar()
    s2.cerrar()


@requiere_ov
def test_real_entrada_falsificada_o_de_otra_cpu_no_carga(tmp_path, clave_aislada, monkeypatch):
    sha = verificar_modelo(ORI)
    ovm.SesionOpenVINO(ORI, sha, 2, tmp_path).cerrar()
    entrada = next(tmp_path.glob("*.ovc"))
    original = entrada.read_bytes()
    b = bytearray(original)
    b[-100] ^= 0xFF
    entrada.write_bytes(bytes(b))                               # blob alterado, firma vieja
    s = ovm.SesionOpenVINO(ORI, sha, 2, tmp_path)
    assert s._modelo is not None and len(_correr(s)) >= 1       # recompiló
    s.cerrar()
    assert entrada.read_bytes() != bytes(b)                     # republicada con firma válida
    real = ovm.huella_cpu
    monkeypatch.setattr(ovm, "huella_cpu", lambda core: {**real(core), "isa": ["OTRA"]})
    s = ovm.SesionOpenVINO(ORI, sha, 2, tmp_path)
    assert s._modelo is not None                                # otra CPU: no se cargó el compilado
    s.cerrar()
    assert len(list(tmp_path.glob("*.ovc"))) == 2

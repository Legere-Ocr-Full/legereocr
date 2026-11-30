"""Caché de grafos optimizados de ORT: entradas FIRMADAS con la clave de la cuenta, limpieza de obsoletas,
TOCTOU y concurrencia (2 procesos x N hilos). Mismo esquema que la caché de compilados de OpenVINO."""

import hashlib
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

from legereocr.motores import clave_cache, grafo, sesiones

ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")
from tests.test_grafo import _modelo_lcnet  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
SHA = "a" * 64
X = np.random.default_rng(20261020).normal(size=(1, 3, 17, 23)).astype(np.float32)


@pytest.fixture
def clave_aislada(tmp_path, monkeypatch):
    ruta = tmp_path / "privado" / "clave"
    monkeypatch.setattr(clave_cache, "ruta_clave", lambda: ruta)
    clave_cache._olvidar()
    yield ruta
    clave_cache._olvidar()


@pytest.fixture
def entorno(tmp_path, monkeypatch, clave_aislada):
    """Modelo sintético (no del registro), motor ORT y una carpeta de caché vacía."""
    monkeypatch.setenv("LEGERE_MOTOR", "ort")
    monkeypatch.delenv(grafo.VAR_GRAFO, raising=False)
    modelo = tmp_path / "sintetico_firma.onnx"
    modelo.write_bytes(_modelo_lcnet(np.random.default_rng(1)).SerializeToString())
    hostil = _modelo_lcnet(np.random.default_rng(666)).SerializeToString()   # ONNX válido, OTRA salida
    return modelo, tmp_path / "cache", hostil


def _comp(sha=SHA, version="1.26.0", **cambios):
    c = sesiones.componentes_cache(ort, sha, version)
    c.update(cambios)
    return clave_cache.normalizar(c)


def _salida(modelo, cache):
    return sesiones.crear_sesion(modelo, None, dir_cache=cache).run(None, {"x": X})[0]


def _espiar_cargas(monkeypatch):
    """Registra los bytes que llegan a ORT y si fue regenerando (con ``optimized_model_filepath``)."""
    real = sesiones.abrir_sesion_bytes
    cargas = []

    def espia(datos, opciones=None, proveedores=("CPUExecutionProvider",)):
        cargas.append((bytes(datos), bool(opciones is not None and opciones.optimized_model_filepath)))
        return real(datos, opciones, proveedores)
    monkeypatch.setattr(sesiones, "abrir_sesion_bytes", espia)
    return cargas


def _version_vigente():
    return ort.__version__ + grafo.sufijo_cache()


def _atacar_carpeta(cache: Path, hostil: bytes, clave_falsa: bytes = b"\x00" * 32) -> int:
    """Quien escribe la carpeta pero NO tiene la clave: rehace cada entrada para que sea coherente consigo
    misma (formato viejo: grafo + sha256 del manifiesto; formato firmado: cabecera, sha256 y una firma con
    otra clave). Devuelve cuántas entradas falsificó."""
    n = 0
    for man in cache.glob("*.json"):
        datos = json.loads(man.read_text(encoding="utf-8"))
        man.with_suffix(".onnx").write_bytes(hostil)
        datos["grafo_sha256"] = hashlib.sha256(hostil).hexdigest()
        man.write_text(json.dumps(datos), encoding="utf-8")
        n += 1
    for entrada in cache.glob("*.ortc"):
        cab = entrada.read_bytes()
        largo = int.from_bytes(cab[len(sesiones._MAGIA):len(sesiones._MAGIA) + 4], "big")
        comp = json.loads(cab[len(sesiones._MAGIA) + 4:len(sesiones._MAGIA) + 4 + largo])["componentes"]
        clave_cache.escribir_firmado(entrada, hostil, comp, magia=sesiones._MAGIA, clave=clave_falsa)
        n += 1
    return n


# ------------------------------------------------------------------------------------- formato y firma

def test_entrada_firmada_valida_y_cada_componente_la_invalida(tmp_path):
    clave = b"k" * 32
    comp = _comp()
    e = sesiones.ruta_entrada(tmp_path, "m", comp)
    clave_cache.escribir_firmado(e, b"grafo", comp, magia=sesiones._MAGIA, clave=clave)
    assert sesiones._leer_cache_verificado(e, comp, clave) == b"grafo"
    assert not sesiones._cache_valido(e, comp, b"x" * 32)                           # otra cuenta
    for otro in (_comp(sha="b" * 64), _comp(version="1.27.0"), _comp(ort_build="otra build"),
                 _comp(proveedores=["CUDAExecutionProvider"]), _comp(disponibles=["X"]),
                 _comp(cpu={"isa": ["AVX2"], "maquina": "AMD64", "nucleos": 8})):
        assert otro != comp and not sesiones._cache_valido(e, otro, clave)
        assert sesiones.ruta_entrada(tmp_path, "m", otro) != e                     # además, otro nombre
    datos = bytearray(e.read_bytes())
    datos[-1] ^= 1                                                                 # un bit del grafo
    e.write_bytes(bytes(datos))
    assert not sesiones._cache_valido(e, comp, clave)


def test_componentes_llevan_version_build_proveedores_y_cpu():
    c = sesiones.componentes_cache(ort, SHA, "1.26.0+grafo2")
    assert c["ort"] == "1.26.0+grafo2" and c["modelo_sha256"] == SHA
    assert c["proveedores"] == ["CPUExecutionProvider"] and "CPUExecutionProvider" in c["disponibles"]
    assert c["cpu"]["isa"] and c["cpu"]["maquina"] and c["cpu"]["nucleos"]
    assert c["optimizacion"] == "ORT_ENABLE_ALL"


def test_limpiar_obsoletas_borra_viejas_del_mismo_modelo_y_respeta_el_resto(tmp_path):
    def toca(nombre):
        (tmp_path / nombre).write_bytes(b"x")
        return tmp_path / nombre
    vigente = toca("m_0123456789abcdef.ortc")
    viejas = [toca("m_fedcba9876543210.ortc"),
              toca("m_fedcba9876543211.onnx"), toca("m_fedcba9876543211.json"),   # formato viejo sin firma
              toca("m_deadbeef.onnx"),                                             # 8 hex, más viejo aún
              toca("m_0123456789abcdef.99.7.tmp.onnx"),                            # temporal viejo
              toca("m_0123456789abcdef.ortc.ab12_cd.tmp")]                         # mkstemp cortado
    reciente = toca("m_1111111111111111.ortc")                                     # <1 día: otro entorno
    respetar = [reciente, toca("m_int8_0123456789abcdef.ortc"), toca("notas.txt"),
                toca("m_ov_0123456789abcdef.ovc")]
    hace_dos_dias = time.time() - 2 * 24 * 3600
    for f in viejas + [vigente] + respetar[1:]:
        os.utime(f, (hace_dos_dias, hace_dos_dias))
    assert sesiones.limpiar_obsoletas(tmp_path, "m", vigente) == len(viejas)
    assert vigente.exists() and all(f.exists() for f in respetar)
    assert not any(f.exists() for f in viejas)


def test_api_generica_para_otros_derivados(tmp_path, clave_aislada, monkeypatch):
    """La misma firma sirve a cualquier derivado cacheado (p. ej. ONNX derivados de un modelo verificado):
    componentes con el sha256 de la fuente; sin clave no se escribe ni se lee."""
    comp = {"fuente_sha256": SHA, "version": 3}
    e = tmp_path / "derivado.bin"
    assert clave_cache.escribir_firmado(e, b"bytes derivados", comp)
    assert clave_cache.leer_firmado(e, {"version": 3, "fuente_sha256": SHA}) == b"bytes derivados"
    assert clave_cache.leer_firmado(e, dict(comp, fuente_sha256="b" * 64)) is None     # otra fuente
    assert clave_cache.leer_firmado(e, comp, magia=sesiones._MAGIA) is None            # otro tipo de entrada
    assert clave_cache.leer_firmado(e, comp, clave=b"x" * 32) is None                  # otra cuenta
    monkeypatch.setattr(clave_cache, "obtener", lambda: None)
    assert clave_cache.leer_firmado(e, comp) is None
    assert not clave_cache.escribir_firmado(tmp_path / "otro.bin", b"x", comp)
    assert not (tmp_path / "otro.bin").exists()


# ------------------------------------------------------------------------------ ataques sobre la carpeta

def test_fria_publica_firmada_y_caliente_carga_desde_la_cache(entorno, monkeypatch):
    modelo, cache, _ = entorno
    ref = _salida(modelo, cache)
    (entrada,) = cache.glob("*.ortc")
    assert not list(cache.glob("*.onnx")) and not list(cache.glob("*.json")) and not list(cache.glob("*.tmp"))
    comp = sesiones.componentes_cache(ort, sesiones.verificar_modelo(modelo), _version_vigente())
    grafo_c = sesiones._leer_cache_verificado(entrada, comp, clave_cache.obtener())
    assert grafo_c is not None
    cargas = _espiar_cargas(monkeypatch)
    np.testing.assert_array_equal(_salida(modelo, cache), ref)
    assert cargas == [(grafo_c, False)]                       # caliente: el grafo verificado, sin regenerar


def test_grafo_alterado_se_descarta_y_regenera(entorno, monkeypatch):
    modelo, cache, _ = entorno
    ref = _salida(modelo, cache)
    (entrada,) = cache.glob("*.ortc")
    datos = bytearray(entrada.read_bytes())
    datos[-8] ^= 0x40
    entrada.write_bytes(bytes(datos))
    cargas = _espiar_cargas(monkeypatch)
    np.testing.assert_array_equal(_salida(modelo, cache), ref)
    assert all(not b.endswith(bytes(datos[-64:])) for b, _ in cargas)   # lo alterado nunca llega a ORT
    assert [regenera for _, regenera in cargas] == [True]
    comp = sesiones.componentes_cache(ort, sesiones.verificar_modelo(modelo), _version_vigente())
    assert sesiones._cache_valido(entrada, comp, clave_cache.obtener())


def test_entrada_rehecha_sin_la_clave_no_se_carga(entorno, monkeypatch):
    """Grafo y cabecera/manifiesto rehechos, coherentes entre sí, pero sin la clave de la cuenta."""
    modelo, cache, hostil = entorno
    ref = _salida(modelo, cache)
    assert _atacar_carpeta(cache, hostil) >= 1
    cargas = _espiar_cargas(monkeypatch)
    np.testing.assert_array_equal(_salida(modelo, cache), ref)
    assert all(b != hostil for b, _ in cargas)


def test_entrada_vieja_sin_firma_no_se_carga(entorno, monkeypatch):
    """Formato anterior (``<stem>_<hash16>.onnx`` + manifiesto sha256) bajo el nombre que usaba el código
    viejo, coherente y con un grafo ajeno; y el mismo grafo crudo bajo el nombre nuevo."""
    modelo, cache, hostil = entorno
    ref = _salida(modelo, cache.parent / "ref")
    sha_m = sesiones.verificar_modelo(modelo)
    version = _version_vigente()
    cache.mkdir(parents=True)
    viejo = cache / f"{modelo.stem}_{hashlib.sha256(modelo.read_bytes() + version.encode()).hexdigest()[:16]}.onnx"
    viejo.write_bytes(hostil)
    viejo.with_suffix(".json").write_text(json.dumps({
        "modelo_sha256": sha_m, "ort": version, "grafo_sha256": hashlib.sha256(hostil).hexdigest()}),
        encoding="utf-8")
    cargas = _espiar_cargas(monkeypatch)
    np.testing.assert_array_equal(_salida(modelo, cache), ref)                    # el código viejo la cargaba
    assert all(b != hostil for b, _ in cargas) and [r for _, r in cargas] == [True]
    # el grafo crudo (sin cabecera ni firma) bajo el nombre NUEVO tampoco vale
    nuevo = sesiones.ruta_entrada(cache, modelo.stem, sesiones.componentes_cache(ort, sha_m, version))
    nuevo.write_bytes(hostil)
    cargas.clear()
    np.testing.assert_array_equal(_salida(modelo, cache), ref)
    assert all(b != hostil for b, _ in cargas) and [r for _, r in cargas] == [True]
    assert nuevo.read_bytes()[:len(sesiones._MAGIA)] == sesiones._MAGIA            # regenerada y firmada


def test_otra_version_de_ort_o_de_cpu_no_reusa(entorno, monkeypatch):
    modelo, cache, _ = entorno
    ref = _salida(modelo, cache)
    (entrada,) = cache.glob("*.ortc")
    # 1) la entrada de esta versión copiada bajo el nombre que tendría otra versión de ORT
    monkeypatch.setattr(ort, "__version__", "9.99.0")
    comp_9 = sesiones.componentes_cache(ort, sesiones.verificar_modelo(modelo), _version_vigente())
    destino = sesiones.ruta_entrada(cache, modelo.stem, comp_9)
    destino.write_bytes(entrada.read_bytes())
    cargas = _espiar_cargas(monkeypatch)
    np.testing.assert_array_equal(_salida(modelo, cache), ref)
    assert [r for _, r in cargas] == [True]
    assert sesiones._cache_valido(destino, comp_9, clave_cache.obtener())
    # 2) misma ORT, otra CPU (otra ISA): no reusa la entrada existente
    monkeypatch.setattr(clave_cache, "huella_cpu_basica",
                        lambda: {"isa": ["SSE2"], "maquina": "x", "nucleos": 1})
    cargas.clear()
    np.testing.assert_array_equal(_salida(modelo, cache), ref)
    assert [r for _, r in cargas] == [True]


def test_toctou_ort_recibe_los_bytes_verificados(entorno, monkeypatch):
    modelo, cache, hostil = entorno
    _salida(modelo, cache)
    (entrada,) = cache.glob("*.ortc")
    real = clave_cache.leer_firmado

    def leer_y_cambiar(ruta, componentes, **kw):
        datos = real(ruta, componentes, **kw)
        ruta.write_bytes(hostil)                                   # carrera ganada por el atacante
        return datos
    monkeypatch.setattr(clave_cache, "leer_firmado", leer_y_cambiar)
    cargas = _espiar_cargas(monkeypatch)
    _salida(modelo, cache)
    assert len(cargas) == 1 and cargas[0][0] != hostil and not cargas[0][1]


def test_lo_que_quede_en_el_temporal_no_llega_a_la_cache(entorno, monkeypatch):
    """ORT escribe en una carpeta temporal privada (fuera de la caché); se firman los bytes comprobados."""
    modelo, cache, hostil = entorno
    real = sesiones._cache_coherente
    temporales = []

    def coherente_y_ataque(ort_, grafo_bytes, sesion):
        ok = real(ort_, grafo_bytes, sesion)
        for t in Path(sesion._legere_temporal).parent.glob("*"):
            temporales.append(t)
            t.write_bytes(hostil)
        return ok

    real_abrir = sesiones.abrir_sesion_bytes

    def abrir(datos, opciones=None, proveedores=("CPUExecutionProvider",)):
        s = real_abrir(datos, opciones, proveedores)
        if opciones is not None and opciones.optimized_model_filepath:
            s._legere_temporal = opciones.optimized_model_filepath
        return s
    monkeypatch.setattr(sesiones, "abrir_sesion_bytes", abrir)
    monkeypatch.setattr(sesiones, "_cache_coherente", coherente_y_ataque)
    _salida(modelo, cache)
    assert temporales and all(cache.resolve() not in t.resolve().parents for t in temporales)
    assert not any(t.exists() for t in temporales) and not temporales[0].parent.exists()   # se borró
    (entrada,) = cache.glob("*.ortc")
    comp = sesiones.componentes_cache(ort, sesiones.verificar_modelo(modelo), _version_vigente())
    assert sesiones._leer_cache_verificado(entrada, comp, clave_cache.obtener()) != hostil


def test_sin_clave_privada_no_hay_cache(entorno, monkeypatch):
    """Sin clave segura (POSIX con permisos abiertos o dueño ajeno, DPAPI ausente) la caché se apaga."""
    modelo, cache, _ = entorno
    monkeypatch.setattr(clave_cache, "obtener", lambda: None)
    cargas = _espiar_cargas(monkeypatch)
    ref = _salida(modelo, cache)
    np.testing.assert_array_equal(_salida(modelo, cache), ref)
    assert not cache.exists() or not any(cache.iterdir())
    assert [r for _, r in cargas] == [False, False]


@pytest.mark.skipif(os.name != "posix", reason="permisos POSIX")
def test_posix_clave_con_permisos_abiertos_apaga_la_cache(entorno, clave_aislada):
    modelo, cache, _ = entorno
    clave_aislada.parent.mkdir(mode=0o700, parents=True)
    clave_aislada.write_bytes(b"k" * 32)
    os.chmod(clave_aislada, 0o644)
    _salida(modelo, cache)
    assert not list(cache.glob("*.ortc"))


# ------------------------------------------------------------------------------------------ concurrencia

_HIJO = textwrap.dedent("""
    import hashlib, sys, threading, time
    import numpy as np
    from legereocr.motores import sesiones
    modelo, cache, inicio, hilos = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    x = np.random.default_rng(20261020).normal(size=(1, 3, 17, 23)).astype(np.float32)
    salidas, errores = [], []
    barrera = threading.Barrier(hilos)
    def trabajo():
        try:
            barrera.wait(30)
            s = sesiones.crear_sesion(modelo, None, dir_cache=sesiones.Path(cache))
            salidas.append(hashlib.sha256(s.run(None, {"x": x})[0].tobytes()).hexdigest())
        except Exception as exc:
            errores.append(repr(exc))
    while time.time() < inicio:
        time.sleep(0.005)
    ts = [threading.Thread(target=trabajo) for _ in range(hilos)]
    [t.start() for t in ts]
    [t.join(120) for t in ts]
    print("SALIDAS", " ".join(salidas)); print("ERRORES", len(errores), errores[:2])
""")


def test_concurrencia_dos_procesos_por_hilos(entorno, tmp_path):
    """2 procesos x 6 hilos, en frío y en caliente, con la MISMA clave (LOCALAPPDATA aislado): todos dan la
    salida de referencia, sin errores, y queda UNA entrada firmada válida y ningún temporal."""
    modelo, _, _ = entorno
    base = tmp_path / "appdata"
    cache = base / "legereocr" / "cache"
    env = dict(os.environ, LOCALAPPDATA=str(base), LEGERE_MOTOR="ort", PYTHONPATH=str(RAIZ))
    env.pop(grafo.VAR_GRAFO, None)
    ref = hashlib.sha256(sesiones.crear_sesion(modelo, None, dir_cache=tmp_path / "ref")
                         .run(None, {"x": X})[0].tobytes()).hexdigest()
    for ronda in ("fria", "caliente", "fria"):
        if ronda == "fria" and cache.exists():
            for f in cache.iterdir():
                f.unlink()
        inicio = time.time() + 3
        procs = [subprocess.Popen([sys.executable, "-c", _HIJO, str(modelo), str(cache), str(inicio), "6"],
                                  env=env, cwd=str(RAIZ), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True) for _ in range(2)]
        for p in procs:
            out, err = p.communicate(timeout=300)
            assert p.returncode == 0, err[-2000:]
            salidas = next(l for l in out.splitlines() if l.startswith("SALIDAS")).split()[1:]
            assert next(l for l in out.splitlines() if l.startswith("ERRORES")).split()[1] == "0", out
            assert salidas == [ref] * 6, ronda
        entradas = list(cache.glob("*.ortc"))
        assert len(entradas) == 1 and not [f for f in cache.iterdir() if f.suffix != ".ortc"], ronda
    # la clave de esa cuenta aislada firma la entrada
    clave = clave_cache._dpapi((base / "legereocr" / clave_cache._NOMBRE_WIN).read_bytes(), cifrar=False) \
        if sys.platform == "win32" else (base / "legereocr" / "privado" / clave_cache._NOMBRE_POSIX).read_bytes()
    comp = sesiones.componentes_cache(ort, sesiones.verificar_modelo(modelo), _version_vigente())
    assert sesiones._cache_valido(entradas[0], comp, clave)


# --------------------------------------------------------------- texto idéntico en frío y en caliente

def _dir_modelos() -> Path:
    return Path(os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")


_OCR = textwrap.dedent("""
    import json, sys
    from legereocr import Legere
    with Legere() as l:
        print("TEXTO" + json.dumps(l.texto(sys.argv[1])))
""")


@pytest.mark.slow
@pytest.mark.skipif(not any(_dir_modelos().glob("*.onnx")), reason="modelos/ no descargados")
def test_texto_identico_con_cache_fria_y_caliente(tmp_path):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (1240, 600), "white")
    d = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype("arial.ttf" if os.name == "nt" else "DejaVuSans.ttf", 34)
    except OSError:
        fuente = ImageFont.load_default()
    for i, linea in enumerate(["ACTA DE INICIO DEL CONTRATO", "Contrato No. 202600000926 de 2026",
                               "Valor total: $25.000.000 de pesos", "Plazo de ejecución: seis (6) meses"]):
        d.text((60, 60 + 110 * i), linea, fill="black", font=fuente)
    pagina = tmp_path / "pagina.png"
    img.save(pagina)
    base = tmp_path / "appdata"
    env = dict(os.environ, LOCALAPPDATA=str(base), LEGERE_MOTOR="ort", LEGERE_MODELOS=str(_dir_modelos()),
               PYTHONPATH=str(RAIZ))
    textos, entradas = [], []
    for _ in range(2):
        r = subprocess.run([sys.executable, "-c", _OCR, str(pagina)], env=env, cwd=str(RAIZ),
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        textos.append(json.loads(next(l for l in r.stdout.splitlines() if l.startswith("TEXTO"))[5:]))
        entradas.append({p.name: p.stat().st_mtime_ns for p in (base / "legereocr" / "cache").glob("*.ortc")})
    assert entradas[0] and entradas[0] == entradas[1]          # la caliente cargó lo firmado, sin regenerar
    assert textos[0] == textos[1] and "202600000926" in textos[0]

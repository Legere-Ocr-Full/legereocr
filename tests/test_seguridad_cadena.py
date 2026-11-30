"""Auditoría A5 (cadena de suministro): correcciones con su ataque y su uso legítimo.

- A5-1: dos procesos que bajan el mismo modelo a la vez compartían el temporal ``.parcial``
  (nombre fijo): uno truncaba lo del otro y en Windows la descarga ya verificada moría con
  ``PermissionError`` (WinError 32). Ahora cada descarga usa su propio temporal.
- A5-2: ``escribir_manifest`` (y ``extraer_charset``/``probar_inferencia``) entregaban a
  onnxruntime, por ruta, archivos de ``modelos/`` sin verificar antes su SHA-256 fijado.
- A5-3: los mínimos de versión de ``pyproject.toml`` admitían dependencias con CVEs
  conocidos (opencv con la libwebp de CVE-2023-4863, starlette 0.49.1, pikepdf con XXE...).

Sin red: el espejo se simula. Ver ``benchmark/seguridad/auditoria/A5.md``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import time
from importlib import metadata
from pathlib import Path

import pytest

from legereocr.motores import descarga
from legereocr.motores.descarga import Espejo, Modelo, ModeloAlteradoError

RAIZ = Path(__file__).resolve().parent.parent
DATOS = b"ONNX-de-prueba" * 4000          # 56 KB: varios bloques de descarga
SHA = hashlib.sha256(DATOS).hexdigest()
URL = "https://espejo.invalid/prueba.onnx"


@pytest.fixture
def modelo_falso(monkeypatch):
    """Modelo del registro con hash fijado; el parser de ORT se sustituye (no hace falta aquí)."""
    monkeypatch.setitem(descarga.REGISTRO, "prueba_a5", Modelo(
        "prueba", "prueba.onnx", len(DATOS), (Espejo(URL),), "deteccion",
        sha256_conocidos=frozenset({SHA})))
    monkeypatch.setattr(descarga, "_CHUNK", 4096)
    monkeypatch.setattr(descarga, "_sesion_onnx", lambda fuente: None)
    monkeypatch.setattr(descarga.time, "sleep", lambda s: None)
    return "prueba_a5"


class _Respuesta(io.BytesIO):
    def __init__(self, datos, al_leer=None):
        super().__init__(datos)
        self.headers = {}
        self._al_leer = al_leer

    def read(self, n=-1):
        bloque = super().read(n)
        if self._al_leer:
            self._al_leer(self)
        return bloque


# --------------------------------------------------------------------------- #
# A5-1: descargas simultáneas del mismo modelo                                 #
# --------------------------------------------------------------------------- #

def test_dos_descargas_simultaneas_del_mismo_modelo_no_se_pisan(tmp_path, monkeypatch, modelo_falso):
    """A termina y publica mientras B tiene su temporal abierto a mitad: ambas deben cumplir."""
    b_a_mitad, a_publico = threading.Event(), threading.Event()

    def pausar_b(r):
        if threading.current_thread().name == "B" and r.tell() > 4096 and not a_publico.is_set():
            b_a_mitad.set()
            a_publico.wait(10)

    monkeypatch.setattr(descarga, "_abrir", lambda url: _Respuesta(DATOS, pausar_b))
    original = descarga._verificar_bytes
    hilos, resultados = [], {}

    def verificar_y_ceder(modelo, ruta):
        original(modelo, ruta)
        if threading.current_thread().name == "A":   # ensancha la ventana verificar -> publicar
            hilo_b = threading.Thread(target=correr, name="B")
            hilos.append(hilo_b)
            hilo_b.start()
            assert b_a_mitad.wait(10)

    monkeypatch.setattr(descarga, "_verificar_bytes", verificar_y_ceder)

    def correr():
        nombre = threading.current_thread().name
        try:
            resultados[nombre] = descarga._descargar_clave(modelo_falso, tmp_path)[0]
        except BaseException as exc:  # noqa: BLE001 - la prueba reporta cualquier fallo
            resultados[nombre] = exc
        finally:
            if nombre == "A":
                a_publico.set()

    hilo_a = threading.Thread(target=correr, name="A")
    hilo_a.start()
    hilo_a.join(30)
    for hilo in hilos:
        hilo.join(30)
    final = tmp_path / "prueba.onnx"
    assert resultados.get("A") == final, resultados.get("A")
    assert resultados.get("B") == final, resultados.get("B")
    assert hashlib.sha256(final.read_bytes()).hexdigest() == SHA
    assert sorted(p.name for p in tmp_path.iterdir()) == ["prueba.onnx"]   # sin temporales


def test_descarga_legitima_publica_el_modelo_sin_dejar_temporales(tmp_path, monkeypatch, modelo_falso):
    monkeypatch.setattr(descarga, "_abrir", lambda url: _Respuesta(DATOS))
    ruta, url = descarga._descargar_clave(modelo_falso, tmp_path)
    assert (ruta, url) == (tmp_path / "prueba.onnx", URL)
    assert ruta.read_bytes() == DATOS
    assert not list(tmp_path.glob("*.parcial"))


def test_descarga_manipulada_no_publica_ni_deja_temporal(tmp_path, monkeypatch, modelo_falso):
    monkeypatch.setattr(descarga, "_abrir", lambda url: _Respuesta(DATOS[:-1] + b"X"))
    with pytest.raises(descarga.ErrorDescarga):
        descarga._descargar_clave(modelo_falso, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_temporal_de_descarga_cortada_se_limpia_y_el_reciente_no(tmp_path, monkeypatch, modelo_falso):
    """Un proceso muerto a mitad deja su temporal: se borra pasado un día, no antes (otro en curso)."""
    viejo = tmp_path / ".prueba.onnx.abc123.parcial"
    legado = tmp_path / "prueba.onnx.parcial"          # nombre fijo de versiones anteriores
    reciente = tmp_path / ".prueba.onnx.def456.parcial"
    for archivo in (viejo, legado, reciente):
        archivo.write_bytes(b"a medias")
    hace_dos_dias = time.time() - 2 * 24 * 3600
    os.utime(viejo, (hace_dos_dias, hace_dos_dias))
    os.utime(legado, (hace_dos_dias, hace_dos_dias))
    monkeypatch.setattr(descarga, "_abrir", lambda url: _Respuesta(DATOS))
    descarga._descargar_clave(modelo_falso, tmp_path)
    assert not viejo.exists() and not legado.exists()
    assert reciente.exists()


def test_charset_se_publica_aunque_otro_proceso_tenga_abierto_el_temporal_viejo(tmp_path, monkeypatch):
    """El charset también usaba un ``.parcial`` fijo: con otro escritor a mitad, fallaba el renombre."""
    entradas = [chr(c) for c in range(0x41, 0x41 + 200)]
    sha = hashlib.sha256(("\n".join(entradas) + "\n").encode("utf-8")).hexdigest()
    monkeypatch.setitem(descarga.REGISTRO, "rec_a5", Modelo(
        "rec", "rec.onnx", 1, (), "reconocimiento", sha256_conocidos=frozenset({"0" * 64}),
        charset_sha256=sha))
    salida = tmp_path / "rec_a5_charset.txt"
    with open(salida.with_name(salida.name + ".parcial"), "wb") as otro:   # escritor concurrente
        otro.write(b"a medias")
        descarga._escribir_charset_verificado("rec_a5", salida, entradas)
    assert hashlib.sha256(salida.read_bytes()).hexdigest() == sha


def test_charset_alterado_no_se_publica_ni_deja_temporal(tmp_path, monkeypatch):
    monkeypatch.setitem(descarga.REGISTRO, "rec_a5", Modelo(
        "rec", "rec.onnx", 1, (), "reconocimiento", charset_sha256="0" * 64))
    salida = tmp_path / "rec_a5_charset.txt"
    with pytest.raises(ModeloAlteradoError):
        descarga._escribir_charset_verificado("rec_a5", salida, ["a", "b"])
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------- #
# A5-2: nada de modelos/ llega al parser de ORT sin su hash                    #
# --------------------------------------------------------------------------- #

def _espiar_ort(monkeypatch) -> list:
    parseados: list = []
    monkeypatch.setattr(descarga, "_sesion_onnx", lambda fuente: parseados.append(fuente))
    return parseados


def test_manifest_no_parsea_un_onnx_plantado_con_nombre_del_registro(tmp_path, monkeypatch):
    parseados = _espiar_ort(monkeypatch)
    archivo = descarga.REGISTRO["rec_korean"].archivo   # fuera de la descarga por defecto
    (tmp_path / archivo).write_bytes(b"onnx plantado por un tercero")
    ruta = descarga.escribir_manifest(tmp_path)
    assert parseados == []
    entrada = json.loads(ruta.read_text(encoding="utf-8"))["modelos"]["rec_korean"]
    assert entrada["alterado"] is True and "entradas" not in entrada


@pytest.mark.parametrize("funcion", ["extraer_charset", "probar_inferencia"])
def test_carga_por_ruta_del_descargador_verifica_antes_de_parsear(tmp_path, monkeypatch, funcion):
    parseados = _espiar_ort(monkeypatch)
    (tmp_path / descarga.REGISTRO["rec_latin"].archivo).write_bytes(b"rec_latin alterado")
    with pytest.raises(ModeloAlteradoError):
        if funcion == "extraer_charset":
            descarga.extraer_charset(tmp_path / descarga.REGISTRO["rec_latin"].archivo)
        else:
            descarga.probar_inferencia("rec_latin", tmp_path)
    assert parseados == []


def test_manifest_describe_el_modelo_legitimo(tmp_path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
    grafo = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "g", [x], [y])
    modelo = helper.make_model(grafo, opset_imports=[helper.make_opsetid("", 17)])
    modelo.ir_version = 9
    datos = modelo.SerializeToString()
    assert onnx.load_from_string(datos)
    monkeypatch.setitem(descarga.REGISTRO, "prueba_a5", Modelo(
        "prueba", "prueba_a5.onnx", len(datos), (Espejo(URL),), "deteccion",
        sha256_conocidos=frozenset({hashlib.sha256(datos).hexdigest()})))
    (tmp_path / "prueba_a5.onnx").write_bytes(datos)
    entrada = json.loads(descarga.escribir_manifest(tmp_path).read_text(encoding="utf-8"))["modelos"]["prueba_a5"]
    assert entrada["entradas"][0]["nombre"] == "x"
    assert entrada["sha256"] == hashlib.sha256(datos).hexdigest()
    assert "alterado" not in entrada


def test_modelo_sin_referencia_sigue_abriendose(tmp_path, monkeypatch):
    """Un ONNX propio (sin hash en el registro) se abre como antes: el cambio no lo bloquea."""
    parseados = _espiar_ort(monkeypatch)
    propio = tmp_path / "mi_modelo_propio.onnx"
    propio.write_bytes(b"modelo propio")
    descarga._sesion_verificada(propio)
    assert parseados == [b"modelo propio"]


# --------------------------------------------------------------------------- #
# A5-3: mínimos de versión frente a CVEs conocidos                             #
# --------------------------------------------------------------------------- #

# Versión que corrige un CVE conocido alcanzable (pip-audit oct-2026; detalle en A5.md).
_MINIMOS_SEGUROS = {
    "numpy": "1.22",                     # PYSEC-2021-855
    "opencv-python-headless": "4.8.1.78",  # libwebp CVE-2023-4863 (cv2.imdecode de la entrada)
    "pikepdf": "2.10.0",                 # CVE-2021-29421 (XXE en XMP)
    "pillow": "12.3.0",                  # 25 CVEs en 12.2.0
    "pillow-heif": "1.3.0",              # CVE-2026-28231
    "starlette": "1.3.1",                # CVE-2026-54283/54282/48817/48818, GHSA-86qp-5c8j-p5mr
}


def _requisitos() -> list:
    try:
        import tomllib
    except ModuleNotFoundError:   # Python 3.10: el mismo analizador, paquete aparte (lo trae pytest)
        import tomli as tomllib

    from packaging.requirements import Requirement

    proyecto = tomllib.loads((RAIZ / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    crudos = list(proyecto["dependencies"])
    for extra in proyecto["optional-dependencies"].values():
        crudos.extend(extra)
    return [Requirement(r) for r in crudos]


def test_minimos_de_pyproject_excluyen_versiones_con_cve_conocido():
    from packaging.version import Version

    vistos = set()
    for req in _requisitos():
        piso = _MINIMOS_SEGUROS.get(req.name.lower())
        if piso is None:
            continue
        vistos.add(req.name.lower())
        # la última versión ANTERIOR al arreglo no puede cumplir el requisito
        assert not req.specifier.contains(_justo_antes(Version(piso)), prereleases=True), (
            f"{req}: admite versiones anteriores a {piso}")
    assert vistos == set(_MINIMOS_SEGUROS), f"faltan en pyproject: {set(_MINIMOS_SEGUROS) - vistos}"


def _justo_antes(version):
    from packaging.version import Version

    partes = list(version.release)
    i = len(partes) - 1
    while i >= 0 and partes[i] == 0:
        partes[i] = 999
        i -= 1
    partes[i] -= 1
    return Version(".".join(map(str, partes)))


# --------------------------------------------------------------------------- #
# A5-4: una variable LEGERE_* no apaga una defensa en silencio                 #
# --------------------------------------------------------------------------- #

_VARIABLES_TOPE = ("LEGERE_MAX_PIXELS", "LEGERE_MAX_PAGINAS", "LEGERE_MAX_BYTES",
                   "LEGERE_MAX_PIXELS_PAGINA", "LEGERE_MAX_CHARS_PAGINA")


def _leer_topes():
    from legereocr import limites

    return [limites.max_pixeles(), limites.max_paginas(), limites.max_bytes(),
            limites.max_pixeles_pagina(), limites.max_chars_pagina()]


def test_tope_en_cero_avisa_una_vez_por_variable(monkeypatch, caplog):
    import logging

    from legereocr import limites

    monkeypatch.setattr(limites, "_AVISADOS_SIN_TOPE", set())
    for var in _VARIABLES_TOPE:
        monkeypatch.setenv(var, "0")
    with caplog.at_level(logging.WARNING, logger="legereocr.limites"):
        assert _leer_topes() == [0] * 5
        assert _leer_topes() == [0] * 5            # la segunda lectura no repite el aviso
    avisos = [r.getMessage() for r in caplog.records if "DESACTIVADO" in r.getMessage()]
    assert sorted(a.split("=")[0] for a in avisos) == sorted(_VARIABLES_TOPE)


def test_topes_por_defecto_o_explicitos_no_avisan(monkeypatch, caplog):
    import logging

    from legereocr import limites

    monkeypatch.setattr(limites, "_AVISADOS_SIN_TOPE", set())
    for var in _VARIABLES_TOPE:
        monkeypatch.delenv(var, raising=False)
    with caplog.at_level(logging.WARNING, logger="legereocr.limites"):
        por_defecto = _leer_topes()
        monkeypatch.setenv("LEGERE_MAX_PAGINAS", "10")
        assert _leer_topes()[1] == 10
    assert all(v > 0 for v in por_defecto)
    assert not [r for r in caplog.records if "DESACTIVADO" in r.getMessage()]


def test_paquete_no_deserializa_con_pickle_ni_evalua_codigo():
    """Guarda estática: ningún camino de carga ejecuta código (pickle, yaml.load, eval...)."""
    import re

    prohibido = re.compile(r"\bimport pickle\b|\bpickle\.loads?\(|\bmarshal\.|\byaml\.(unsafe_)?load\(|"
                           r"\btorch\.load\(|\bjoblib\.|\bdill\.|(?<![\w.])eval\(|(?<![\w.])exec\(")
    np_load = re.compile(r"np\.load\(([^)]*)\)")
    hallados = []
    for archivo in (RAIZ / "legereocr").rglob("*.py"):
        texto = archivo.read_text(encoding="utf-8")
        # única excepción: el Unpickler SIN clases de la cola (``find_class`` lanza), que reemplaza al ``conn.recv()``
        # de multiprocessing (pickle sin restricciones) para los mensajes del proceso trabajador
        hallados += [f"{archivo.name}: {m.group(0)}" for m in prohibido.finditer(texto)
                     if not (m.group(0) == "import pickle" and archivo.name == "cola.py"
                             and "class _SoloBasicos(pickle.Unpickler)" in texto
                             and 'raise pickle.UnpicklingError("el trabajador mandó un objeto no permitido")' in texto)]
        hallados += [f"{archivo.name}: {m.group(0)}" for m in np_load.finditer(texto)
                     if "allow_pickle=False" not in m.group(1)]
    assert hallados == []


def test_red_de_casillas_se_sigue_cargando():
    from legereocr import casillas

    previa = casillas._RED
    casillas._RED = None
    try:
        red = casillas._red()
    finally:
        casillas._RED = previa
    assert red and all(hasattr(v, "shape") for v in red.values())


def test_versiones_instaladas_cumplen_los_minimos():
    """Uso legítimo: el entorno de desarrollo (y la suite) satisface los nuevos requisitos."""
    from packaging.version import Version

    for req in _requisitos():
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            continue
        try:
            instalada = metadata.version(req.name)
        except metadata.PackageNotFoundError:
            continue
        assert req.specifier.contains(Version(instalada), prereleases=True), f"{req.name} {instalada}"

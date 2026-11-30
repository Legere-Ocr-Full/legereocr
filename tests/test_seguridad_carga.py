"""Seguridad de la CARGA de modelos y del cliente VLM (riesgos residuales de SEGURIDAD.md, oct-2026).

PoC ejecutados, sin red real ni modelos (salvo los marcados ``slow``):

1. TOCTOU verificar-y-reabrir: un ``InferenceSession`` espía deja que el «atacante» reemplace el
   archivo JUSTO antes de abrirlo; lo cargado debe ser lo verificado (ORT recibe bytes, no la ruta).
2. Pesos de fórmulas: ``.npz`` y grafo de un paso con huella/SHA-256 fijados; ``allow_pickle=False``.
3. LM KenLM de un paquete de dominio: SHA-256 fijado y exigido antes de que KenLM lo parsee.
4. VLM: sin redirecciones, sin proxy hacia loopback, aviso al ir a un host remoto.
5. bandit sin hallazgos medios+ (lo que exige ``scripts/auditar_seguridad.ps1``).
"""

from __future__ import annotations

import hashlib
import http.server
import json
import logging
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from legereocr.motores import descarga, sesiones
from legereocr.motores.descarga import ModeloAlteradoError

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
CLS = MODELOS / "ch_PP-LCNet_x0_25_textline_ori.onnx"

LEGITIMO = b"onnx legitimo " * 64
HOSTIL = b"onnx del atacante " * 64


def _sha(datos: bytes) -> str:
    return hashlib.sha256(datos).hexdigest()


# --------------------------------------------------------------------------- #
# 1. TOCTOU entre verificar el SHA-256 y que ORT abra el modelo                 #
# --------------------------------------------------------------------------- #

class _OrtEspia:
    """Sustituto de ``onnxruntime.InferenceSession``.

    Antes de «abrir», ejecuta ``atacar`` (el atacante gana la carrera y reemplaza el archivo
    en disco); luego lee lo que le pasen, como ORT: bytes tal cual, o la ruta desde disco.
    """

    cargas: list[bytes] = []
    atacar = staticmethod(lambda: None)

    def __init__(self, fuente, sess_options=None, providers=None):
        type(self).atacar()
        self.contenido = fuente if isinstance(fuente, bytes) else Path(fuente).read_bytes()
        self._model_bytes = fuente if isinstance(fuente, bytes) else None
        self.fallback = True
        type(self).cargas.append(self.contenido)
        destino = getattr(sess_options, "optimized_model_filepath", "") if sess_options else ""
        if destino:   # ORT serializa el grafo optimizado durante la construcción
            type(self).destinos.append(Path(destino))
            Path(destino).write_bytes(b"grafo de " + self.contenido)

    def get_inputs(self):
        return [SimpleNamespace(name="x")]

    def disable_fallback(self):
        self.fallback = False


@pytest.fixture
def ort_espia(monkeypatch):
    import onnxruntime

    class Espia(_OrtEspia):
        cargas: list[bytes] = []
        destinos: list[Path] = []
        atacar = staticmethod(lambda: None)

    monkeypatch.setattr(onnxruntime, "InferenceSession", Espia)
    return Espia


@pytest.fixture
def modelo_registrado(tmp_path, monkeypatch):
    """Un ONNX con SHA-256 «fijado en el registro» (el de ``LEGITIMO``)."""
    ruta = tmp_path / "modelo_prueba.onnx"
    ruta.write_bytes(LEGITIMO)
    original = descarga.sha256_conocidos_de_archivo
    monkeypatch.setattr(descarga, "sha256_conocidos_de_archivo",
                        lambda nombre: ({_sha(LEGITIMO)} if nombre == ruta.name
                                        else original(nombre)))
    return ruta


def test_ort_carga_los_bytes_verificados_aunque_el_archivo_cambie_antes_de_abrirlo(
        tmp_path, ort_espia, modelo_registrado):
    ort_espia.atacar = staticmethod(lambda: modelo_registrado.write_bytes(HOSTIL))
    sesion = sesiones.crear_sesion(modelo_registrado, dir_cache=tmp_path / "cache")
    assert modelo_registrado.read_bytes() == HOSTIL      # el reemplazo ocurrió...
    assert sesion.contenido == LEGITIMO                  # ...pero se cargó lo verificado
    assert HOSTIL not in ort_espia.cargas


def _blob_firmado(entrada: Path) -> bytes:
    """El grafo dentro de una entrada ``.ortc`` (magia + largo + cabecera + HMAC + grafo)."""
    datos = entrada.read_bytes()
    m = len(sesiones._MAGIA)
    largo = int.from_bytes(datos[m:m + 4], "big")
    return datos[m + 4 + largo + 32:]


def test_grafo_en_cache_se_carga_desde_los_bytes_comprobados_contra_su_firma(
        tmp_path, ort_espia, modelo_registrado):
    cache = tmp_path / "cache"
    sesiones.crear_sesion(modelo_registrado, dir_cache=cache)
    (entrada,) = cache.glob("*.ortc")
    esperado = _blob_firmado(entrada)
    ort_espia.atacar = staticmethod(lambda: entrada.write_bytes(b"grafo del atacante"))
    sesion = sesiones.crear_sesion(modelo_registrado, dir_cache=cache)
    assert sesion.contenido == esperado                  # lo comprobado contra la firma
    ort_espia.atacar = staticmethod(lambda: None)
    sesiones.crear_sesion(modelo_registrado, dir_cache=cache)   # el alterado se descarta
    assert b"grafo del atacante" not in ort_espia.cargas


def test_la_cache_firma_los_bytes_comprobados_y_no_lo_que_quede_en_disco(
        tmp_path, ort_espia, modelo_registrado, monkeypatch):
    cache = tmp_path / "cache"
    real = sesiones._cache_coherente

    def coherente_y_ataque(ort, grafo, sesion):
        ok = real(ort, grafo, sesion)
        for temporal in ort_espia.destinos:             # cambia el temporal antes de publicarlo
            temporal.write_bytes(b"grafo del atacante")
        return ok

    monkeypatch.setattr(sesiones, "_cache_coherente", coherente_y_ataque)
    sesiones.crear_sesion(modelo_registrado, dir_cache=cache)
    assert ort_espia.destinos and all(cache.resolve() not in t.resolve().parents for t in ort_espia.destinos)
    (entrada,) = cache.glob("*.ortc")
    assert _blob_firmado(entrada) == b"grafo de " + LEGITIMO

# --------------------------------------------------------------------------- #
# 2. Pesos de fórmulas (.npz y grafo de un paso)                               #
# --------------------------------------------------------------------------- #

_EJECUTADO: list[bool] = []


def _marcar():
    _EJECUTADO.append(True)
    return 0


class _Trampa:
    def __reduce__(self):
        return (_marcar, ())


def test_pesos_con_pickle_se_rechazan_sin_ejecutar_nada(tmp_path):
    from legereocr.formulas.pesos import cargar_pesos

    ruta = tmp_path / "w.npz"
    np.savez(ruta, a=np.array([_Trampa()], dtype=object))
    _EJECUTADO.clear()
    with pytest.raises(ValueError):
        cargar_pesos(ruta.read_bytes())
    with pytest.raises(ValueError):
        cargar_pesos(ruta)
    assert _EJECUTADO == []
    with np.load(ruta, allow_pickle=True) as z:          # control: la trampa es real
        z["a"]
    assert _EJECUTADO == [True]


def test_huella_de_pesos_es_del_contenido():
    from legereocr.formulas.pesos import huella_pesos

    a = {"x": np.arange(6, dtype=np.float32).reshape(2, 3), "y": np.ones(3, np.float32)}
    assert huella_pesos(a) == huella_pesos(dict(reversed(list(a.items()))))
    b = {**a, "y": np.array([1, 1, 1.0001], np.float32)}
    c = {**a, "x": a["x"].reshape(3, 2)}
    assert len({huella_pesos(a), huella_pesos(b), huella_pesos(c)}) == 3


def test_leer_verificado_compara_los_bytes_que_devuelve(tmp_path):
    from legereocr.formulas.modelo import ModeloFormulasError, leer_verificado

    ruta = tmp_path / "encoder_model.onnx"
    ruta.write_bytes(LEGITIMO)
    assert leer_verificado(ruta, _sha(LEGITIMO)) == LEGITIMO
    with pytest.raises(ModeloFormulasError, match="SHA-256"):
        leer_verificado(ruta, _sha(HOSTIL))
    with pytest.raises(ModeloFormulasError, match="falta"):
        leer_verificado(tmp_path / "no_existe.onnx", _sha(LEGITIMO))


def _pesos_sinteticos(d=16, ffn=32, vocab=12, mem_d=8, pos=20):
    from legereocr.formulas.pesos import CAPAS

    rng = np.random.default_rng(0)
    f = lambda *s: (rng.normal(size=s) * 0.2).astype(np.float32)   # noqa: E731
    p = {"decoder.model.decoder.embed_tokens.weight": f(vocab, d),
         "decoder.model.decoder.embed_positions.weight": f(pos, d),
         "decoder.model.decoder.layernorm_embedding.weight": 1 + f(d),
         "decoder.model.decoder.layernorm_embedding.bias": f(d), "salida.w": f(d, vocab)}
    for i in range(CAPAS):
        pre = f"decoder.model.decoder.layers.{i}."
        for mod, (entra, sale) in {"self_attn.q_proj": (d, d), "self_attn.k_proj": (d, d),
                                   "self_attn.v_proj": (d, d), "self_attn.out_proj": (d, d),
                                   "encoder_attn.q_proj": (d, d), "encoder_attn.k_proj": (mem_d, d),
                                   "encoder_attn.v_proj": (mem_d, d), "encoder_attn.out_proj": (d, d),
                                   "fc1": (d, ffn), "fc2": (ffn, d)}.items():
            p[pre + mod + ".w"] = f(entra, sale)
            p[pre + mod + ".bias"] = f(sale)
        for ln in ("self_attn_layer_norm", "encoder_attn_layer_norm", "final_layer_norm"):
            p[pre + ln + ".weight"] = 1 + f(d)
            p[pre + ln + ".bias"] = f(d)
    return p


@pytest.fixture
def derivados(tmp_path, monkeypatch):
    """Carpeta con ``.npz`` y grafo de un paso sintéticos, con su huella/SHA «fijados»."""
    pytest.importorskip("onnx")
    from legereocr.formulas import modelo
    from legereocr.formulas.pesos import construir_grafo_paso, huella_pesos
    from legereocr.formulas.reconocedor import NOMBRE_PASO, NOMBRE_PESOS

    pesos = _pesos_sinteticos()
    npz, paso = tmp_path / NOMBRE_PESOS, tmp_path / NOMBRE_PASO
    np.savez(npz, **pesos)
    construir_grafo_paso(npz, paso)
    monkeypatch.setattr(modelo, "HUELLA_PESOS", huella_pesos(pesos))
    monkeypatch.setattr(modelo, "SHA256_PASO", _sha(paso.read_bytes()))
    return SimpleNamespace(carpeta=tmp_path, npz=npz, paso=paso, pesos=pesos,
                           paso_bytes=paso.read_bytes())


def test_decodificador_de_formulas_usa_los_derivados_verificados(derivados):
    from legereocr.formulas.pesos import DecodificadorOrt
    from legereocr.formulas.reconocedor import ReconocedorFormulas

    dec = ReconocedorFormulas(derivados.carpeta)._decodificador()
    assert isinstance(dec, DecodificadorOrt) and dec._s._model_bytes is None


def test_grafo_de_un_paso_alterado_se_regenera_desde_los_pesos(derivados):
    from legereocr.formulas.pesos import DecodificadorOrt
    from legereocr.formulas.reconocedor import ReconocedorFormulas

    derivados.paso.write_bytes(b"grafo del atacante")
    dec = ReconocedorFormulas(derivados.carpeta)._decodificador()
    assert isinstance(dec, DecodificadorOrt)
    assert derivados.paso.read_bytes() == derivados.paso_bytes


def test_grafo_de_un_paso_que_no_casa_cae_al_decodificador_numpy(derivados, monkeypatch, caplog):
    from legereocr.formulas import pesos as modulo_pesos
    from legereocr.formulas.pesos import DecodificadorOrt
    from legereocr.formulas.reconocedor import ReconocedorFormulas

    derivados.paso.write_bytes(b"grafo del atacante")
    monkeypatch.setattr(modulo_pesos, "construir_grafo_paso",
                        lambda *a: (_ for _ in ()).throw(ImportError("sin onnx")))
    with caplog.at_level(logging.WARNING, logger="legereocr.formulas"):
        dec = ReconocedorFormulas(derivados.carpeta)._decodificador()
    assert not isinstance(dec, DecodificadorOrt)          # numpy, con los pesos verificados
    assert set(dec.p) == set(derivados.pesos)
    assert any("decodificador numpy" in r.getMessage() for r in caplog.records)


def test_pesos_alterados_no_se_cargan(derivados):
    from legereocr.formulas.modelo import ModeloFormulasError
    from legereocr.formulas.reconocedor import ReconocedorFormulas

    alterados = dict(derivados.pesos)
    alterados["salida.w"] = alterados["salida.w"] * 2
    np.savez(derivados.npz, **alterados)
    # sin decoder_model.onnx del que regenerar: error, nunca los pesos alterados
    with pytest.raises(ModeloFormulasError):
        ReconocedorFormulas(derivados.carpeta)._decodificador()


def test_codificador_de_formulas_alterado_no_llega_a_ort(tmp_path, ort_espia, monkeypatch):
    from legereocr.formulas import modelo
    from legereocr.formulas.modelo import ModeloFormulasError
    from legereocr.formulas.reconocedor import ReconocedorFormulas

    tok = json.dumps({"model": {"vocab": {"<s>": 0}}, "added_tokens": []}).encode()
    (tmp_path / "tokenizer.json").write_bytes(tok)
    (tmp_path / "encoder_model.onnx").write_bytes(HOSTIL)
    monkeypatch.setattr(modelo, "SHA256", {**modelo.SHA256, "tokenizer.json": _sha(tok),
                                           "encoder_model.onnx": _sha(LEGITIMO)})
    with pytest.raises(ModeloFormulasError, match="SHA-256"):
        ReconocedorFormulas(tmp_path)._cargar()
    assert ort_espia.cargas == []


@pytest.mark.slow
@pytest.mark.skipif(not (MODELOS / "formulas" / "encoder_model.onnx").exists(),
                    reason="modelo de fórmulas no instalado")
def test_formulas_verificadas_leen_igual_que_la_carga_por_ruta():
    import onnxruntime as ort
    from PIL import Image, ImageDraw

    from legereocr.formulas.pesos import DecodificadorOrt
    from legereocr.formulas.reconocedor import NOMBRE_PASO, NOMBRE_PESOS, ReconocedorFormulas

    carpeta = MODELOS / "formulas"
    lienzo = Image.new("L", (260, 70), 255)
    ImageDraw.Draw(lienzo).text((10, 20), "x^2 + y = 1", fill=0)
    img = np.stack([np.asarray(lienzo)] * 3, axis=-1)
    nuevo = ReconocedorFormulas(carpeta)
    nuevo._cargar()
    viejo = ReconocedorFormulas(carpeta)
    viejo._tokens = nuevo._tokens
    viejo._cod = ort.InferenceSession(str(carpeta / "encoder_model.onnx"),
                                      providers=["CPUExecutionProvider"])
    viejo._dec = DecodificadorOrt(carpeta / NOMBRE_PESOS, carpeta / NOMBRE_PASO)
    assert isinstance(nuevo._dec, DecodificadorOrt)
    assert nuevo.reconocer(img) == viejo.reconocer(img)


# --------------------------------------------------------------------------- #
# 3. LM KenLM de un paquete de dominio                                         #
# --------------------------------------------------------------------------- #

@pytest.fixture
def kenlm_espia(monkeypatch):
    from legereocr.motores import decodificacion

    llamadas = []

    def construir(labels, kenlm_model_path=None, unigrams=None):
        llamadas.append(kenlm_model_path)
        return SimpleNamespace(labels=labels)

    monkeypatch.setattr(decodificacion, "build_ctcdecoder", construir)
    return llamadas


def _lm_de_dominio(carpeta: Path, contenido: bytes) -> str:
    from legereocr.dominios import es_legal

    (carpeta / "lm").mkdir(parents=True)
    (carpeta / "lm" / "es_legal_4gram.bin").write_bytes(contenido)
    lm, _ = es_legal.rutas_lm(carpeta)
    return lm


def test_lm_del_dominio_alterado_no_llega_a_kenlm(tmp_path, kenlm_espia, monkeypatch):
    from legereocr.motores.decodificacion import DecodificadorBeam

    monkeypatch.delenv(sesiones.VAR_VERIFICAR_MODELOS, raising=False)
    lm = _lm_de_dominio(tmp_path, b"no soy el LM de es-legal")
    with pytest.raises(ModeloAlteradoError, match="4gram.bin"):
        DecodificadorBeam(["a", "b"], lm_ruta=lm)
    assert lm not in kenlm_espia


def test_lm_alterado_se_carga_solo_con_la_verificacion_apagada(tmp_path, kenlm_espia, monkeypatch):
    from legereocr.motores.decodificacion import DecodificadorBeam

    lm = _lm_de_dominio(tmp_path, b"conversion propia")
    monkeypatch.setenv(sesiones.VAR_VERIFICAR_MODELOS, "0")
    DecodificadorBeam(["a", "b"], lm_ruta=lm)
    assert lm in kenlm_espia


def test_unigramas_fijados_se_verifican_sobre_los_bytes_leidos(tmp_path, kenlm_espia, monkeypatch):
    from legereocr.motores.decodificacion import DecodificadorBeam, fijar_sha256_lm

    monkeypatch.delenv(sesiones.VAR_VERIFICAR_MODELOS, raising=False)
    lm, unigramas = tmp_path / "x.bin", tmp_path / "x_unigramas.txt"
    lm.write_bytes(b"lm")
    unigramas.write_bytes(b"hola\n")
    fijar_sha256_lm(lm, _sha(b"lm"))
    fijar_sha256_lm(unigramas, _sha(b"hola\n"))
    DecodificadorBeam(["a", "b"], lm_ruta=lm, unigramas_ruta=unigramas)
    assert str(lm) in kenlm_espia
    unigramas.write_bytes(b"adios\n")
    with pytest.raises(ModeloAlteradoError):
        DecodificadorBeam(["a", "b"], lm_ruta=lm, unigramas_ruta=unigramas)


def test_lm_de_ruta_del_usuario_sin_referencia_se_carga(tmp_path, kenlm_espia):
    """Riesgo residual documentado: ``lm_ruta=`` propio no tiene SHA-256 de referencia."""
    from legereocr.motores.decodificacion import DecodificadorBeam

    propio = tmp_path / "mi_lm.bin"
    propio.write_bytes(b"lm del usuario")
    DecodificadorBeam(["a", "b"], lm_ruta=propio)
    assert str(propio) in kenlm_espia


@pytest.mark.slow
@pytest.mark.skipif(not (MODELOS / "lm" / "es_legal_4gram.bin").exists(),
                    reason="LM es-legal no instalado")
def test_sha256_fijados_del_lm_es_legal_casan_con_los_artefactos(monkeypatch):
    from legereocr.dominios import es_legal
    from legereocr.motores.decodificacion import DecodificadorBeam, verificar_lm

    monkeypatch.delenv(sesiones.VAR_VERIFICAR_MODELOS, raising=False)
    lm, unigramas = es_legal.rutas_lm(MODELOS)
    verificar_lm(lm)
    assert DecodificadorBeam._leer_unigramas(unigramas)


# --------------------------------------------------------------------------- #
# 4. Cliente VLM: redirecciones, proxy, host remoto                            #
# --------------------------------------------------------------------------- #

def _servidor(manejar):
    golpes: list[str] = []

    class Manejador(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            golpes.append(self.path)
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            manejar(self)

        do_GET = do_POST

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Manejador)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, golpes


def _responder_ok(h):
    cuerpo = json.dumps({"choices": [{"message": {"content": "123"}}]}).encode()
    h.send_response(200)
    h.send_header("Content-Type", "application/json")
    h.send_header("Content-Length", str(len(cuerpo)))
    h.end_headers()
    h.wfile.write(cuerpo)


@pytest.fixture
def servidores():
    vivos = []

    def nuevo(manejar):
        srv, golpes = _servidor(manejar)
        vivos.append(srv)
        return srv, golpes

    yield nuevo
    for srv in vivos:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("codigo", [301, 302, 303, 307, 308])
def test_vlm_no_sigue_redirecciones(servidores, codigo):
    from legereocr.consenso import vlm as V

    destino, golpes_destino = servidores(_responder_ok)
    url_destino = f"http://127.0.0.1:{destino.server_port}/v1/chat/completions"

    def redirigir(h):
        h.send_response(codigo)
        h.send_header("Location", url_destino)
        h.send_header("Content-Length", "0")
        h.end_headers()

    origen, golpes_origen = servidores(redirigir)
    with pytest.raises(V.ErrorVLM, match="redirección"):
        V.ClienteVLM(f"http://127.0.0.1:{origen.server_port}").leer(b"png")
    assert golpes_origen and not golpes_destino
    assert V.ClienteVLM(url_destino).leer(b"png") == "123"     # control: directo sí responde


def test_vlm_local_no_pasa_por_un_proxy_del_sistema(servidores, monkeypatch):
    from legereocr.consenso import vlm as V

    import urllib.request

    servicio, golpes_servicio = servidores(_responder_ok)
    proxy, golpes_proxy = servidores(_responder_ok)
    monkeypatch.setattr(urllib.request, "_opener", None)   # el global de urlopen fija proxies al crearse
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)
    for var in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(var, f"http://127.0.0.1:{proxy.server_port}")
    assert V.ClienteVLM(f"http://127.0.0.1:{servicio.server_port}").leer(b"png") == "123"
    assert golpes_servicio and not golpes_proxy


def test_vlm_remoto_avisa_una_vez_por_host(monkeypatch, caplog):
    from legereocr.consenso import vlm as V

    monkeypatch.setattr(V, "_avisados_remotos", set())
    with caplog.at_level(logging.WARNING, logger="legereocr.consenso.vlm"):
        V.ClienteVLM("http://192.0.2.10:8460", permitir_remoto=True)
        V.ClienteVLM("http://192.0.2.10:8460", permitir_remoto=True)
        V.ClienteVLM("https://192.0.2.11:8460", permitir_remoto=True)
        V.ClienteVLM("http://127.0.0.1:8460")
    avisos = [r.getMessage() for r in caplog.records]
    assert len(avisos) == 2
    assert "SIN cifrar" in avisos[0] and "no se autentica" in avisos[0]
    assert "SIN cifrar" not in avisos[1]


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://127.0.0.1/x", "gopher://127.0.0.1/"])
def test_vlm_solo_http_o_https(url):
    from legereocr.consenso import vlm as V

    with pytest.raises(ValueError):
        V.ClienteVLM(url, permitir_remoto=True)


# --------------------------------------------------------------------------- #
# 5. Análisis estático                                                         #
# --------------------------------------------------------------------------- #

@pytest.mark.slow
def test_bandit_sin_hallazgos_de_severidad_media_o_alta():
    pytest.importorskip("bandit")
    r = subprocess.run([sys.executable, "-m", "bandit", "-r", str(RAIZ / "legereocr"), "-ll", "-q"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-3000:]


def test_modelo_alterado_no_llega_a_ort(tmp_path, ort_espia, modelo_registrado):
    modelo_registrado.write_bytes(HOSTIL)
    with pytest.raises(ModeloAlteradoError):
        sesiones.crear_sesion(modelo_registrado, dir_cache=tmp_path / "cache")
    assert ort_espia.cargas == []


def test_la_sesion_no_retiene_la_copia_del_modelo(tmp_path, ort_espia, modelo_registrado):
    for _ in range(2):                                   # sin caché y desde el caché
        s = sesiones.crear_sesion(modelo_registrado, dir_cache=tmp_path / "cache")
        assert s._model_bytes is None and s.fallback is False


def test_uvdoc_carga_los_bytes_verificados(tmp_path, ort_espia, monkeypatch):
    from legereocr.pre import foto

    ruta = tmp_path / "uvdoc.onnx"
    ruta.write_bytes(LEGITIMO)
    monkeypatch.setattr(foto, "UVDOC_SHA256", _sha(LEGITIMO))
    monkeypatch.setattr(foto, "_sesion_uvdoc", {})
    ort_espia.atacar = staticmethod(lambda: ruta.write_bytes(HOSTIL))
    assert foto._sesion(str(ruta)).contenido == LEGITIMO
    monkeypatch.setattr(foto, "_sesion_uvdoc", {})
    with pytest.raises(RuntimeError, match="sha256"):    # ahora sí está alterado en disco
        foto._sesion(str(ruta))


@pytest.mark.slow
@pytest.mark.skipif(not CLS.exists(), reason="modelos/ no descargados")
def test_carga_por_bytes_da_la_misma_salida_que_por_ruta(tmp_path):
    import onnxruntime as ort

    x = np.random.default_rng(0).random((2, 3, 80, 160), dtype=np.float32)
    por_ruta = ort.InferenceSession(str(CLS), providers=["CPUExecutionProvider"])
    nombre = por_ruta.get_inputs()[0].name
    esperado = por_ruta.run(None, {nombre: x})[0]
    fria = sesiones.crear_sesion(CLS, dir_cache=tmp_path)       # bytes del ONNX
    caliente = sesiones.crear_sesion(CLS, dir_cache=tmp_path)   # bytes del grafo cacheado
    for s in (fria, caliente):
        assert s._model_bytes is None
        np.testing.assert_allclose(s.run(None, {nombre: x})[0], esperado, rtol=1e-5, atol=1e-6)

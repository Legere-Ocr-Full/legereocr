"""Regresiones de la auditoría de seguridad del 18-oct-2026 (periferia).

Cubre el charset fijado de ``rec_latin`` (H3), el descargador (H8: hash antes de
ORT, redirecciones solo https y tope de bytes), la CLI (``mejorar`` que pisaba el TIFF de origen, ``lote``
con nombres que solo difieren en mayúsculas) y el cliente VLM (plazo total,
credenciales en la URL, socket de un ``HTTPError``). Todo sintético.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import re
import shutil
import urllib.request
from pathlib import Path

import pytest

from legereocr.motores import descarga
from legereocr.motores.descarga import ErrorDescarga, Espejo, Modelo, ModeloAlteradoError

REPO = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
CHARSET_REAL = MODELOS / "rec_latin_charset.txt"


def _sha(datos: bytes) -> str:
    return hashlib.sha256(datos).hexdigest()


class _RespFalsa:
    """Respuesta HTTP mínima: ``read(n)`` sobre bytes fijos o un flujo de trozos."""

    def __init__(self, datos: bytes = b"", trozos=None, cabeceras=None):
        self._buf = io.BytesIO(datos)
        self._trozos = trozos
        self.headers = cabeceras or {}
        self.lecturas = 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n: int = -1) -> bytes:
        self.lecturas += 1
        if self._trozos is not None:
            return next(self._trozos, b"")
        return self._buf.read(n)


# --------------------------------------------------------------------------- #
# H3. Charset de rec_latin fijado por SHA-256                                  #
# --------------------------------------------------------------------------- #

def test_rec_latin_tiene_charset_sha256_fijado():
    assert descarga.REGISTRO["rec_latin"].charset_sha256 == (
        "3c0a8a79b612653c25f765271714f71281e4e955962c153e272b7b8c1d2b13ff")


def test_charset_latin_con_cifras_intercambiadas_se_rechaza(tmp_path):
    if not CHARSET_REAL.is_file():
        pytest.skip("sin modelos/rec_latin_charset.txt")
    descarga.verificar_charset("rec_latin", CHARSET_REAL)
    entradas = CHARSET_REAL.read_text(encoding="utf-8").split("\n")
    i1, i7 = entradas.index("1"), entradas.index("7")
    entradas[i1], entradas[i7] = "7", "1"                 # poc_charset.py
    alterado = tmp_path / "rec_latin_charset.txt"
    alterado.write_text("\n".join(entradas), encoding="utf-8", newline="\n")
    with pytest.raises(ModeloAlteradoError):
        descarga.verificar_charset("rec_latin", alterado)


def test_respaldo_del_diccionario_fijado_a_commit():
    for url in descarga._ESPEJOS_DICT_LATIN:
        assert url.startswith("https://")
        assert "/main/" not in url and "oar-ocr" not in url
        assert any(len(p) == 40 and all(c in "0123456789abcdef" for c in p)
                   for p in url.split("/")), url


def test_respaldo_con_diccionario_de_otra_version_no_se_escribe(tmp_path, monkeypatch):
    # El de la rama main ya tiene 836 entradas: desordenaría los índices CTC.
    otro = "".join(f"c{i}\n" for i in range(836)).encode("utf-8")
    monkeypatch.setattr(descarga, "_abrir", lambda url: _RespFalsa(otro))
    with pytest.raises(ErrorDescarga):
        descarga.asegurar_charset_latin(tmp_path)        # sin ONNX: va al respaldo
    assert list(tmp_path.iterdir()) == []                 # ni el .txt ni el .parcial


def test_respaldo_con_el_diccionario_fijado_se_acepta(tmp_path, monkeypatch):
    if not CHARSET_REAL.is_file():
        pytest.skip("sin modelos/rec_latin_charset.txt")
    crudo = CHARSET_REAL.read_bytes().replace(b"\n", b"\r\n")   # CRLF se normaliza
    monkeypatch.setattr(descarga, "_abrir", lambda url: _RespFalsa(crudo))
    ruta, fuente = descarga.asegurar_charset_latin(tmp_path)
    assert fuente.startswith("dict_oficial:https://")
    assert ruta.read_bytes() == CHARSET_REAL.read_bytes()


def test_charset_desde_onnx_alterado_no_llega_a_ort(tmp_path, monkeypatch):
    (tmp_path / descarga.REGISTRO["rec_latin"].archivo).write_bytes(b"\x08" * 1000)
    monkeypatch.setattr(descarga, "extraer_charset",
                        lambda ruta: pytest.fail("ORT parseó un ONNX sin verificar"))
    with pytest.raises(ErrorDescarga, match="conocidos"):
        descarga.asegurar_charset_latin(tmp_path)


@pytest.mark.slow
def test_legere_rechaza_charset_latin_alterado(tmp_path):
    """poc_charset.py: con el charset 1<->7 el OCR leía «7.777.000» sin aviso."""
    nombres = ("PP-OCRv6_tiny_det.onnx", "latin_PP-OCRv5_rec_mobile.onnx",
               "ch_PP-LCNet_x0_25_textline_ori.onnx", "PP-LCNet_x1_0_doc_ori.onnx")
    if not CHARSET_REAL.is_file() or not all((MODELOS / n).is_file() for n in nombres):
        pytest.skip("sin modelos")
    from PIL import Image, ImageDraw, ImageFont

    from legereocr import Legere
    from legereocr.api import ModelosFaltantesError

    carpeta = tmp_path / "modelos"
    carpeta.mkdir()
    for n in nombres:
        shutil.copy2(MODELOS / n, carpeta / n)
    entradas = CHARSET_REAL.read_text(encoding="utf-8").split("\n")
    i1, i7 = entradas.index("1"), entradas.index("7")
    entradas[i1], entradas[i7] = "7", "1"
    (carpeta / "rec_latin_charset.txt").write_text("\n".join(entradas), encoding="utf-8",
                                                   newline="\n")
    imagen = Image.new("RGB", (900, 200), "white")
    ImageDraw.Draw(imagen).text((30, 60), "Total 1.111.000 contrato 202600000926",
                                fill="black", font=ImageFont.load_default(size=40))
    ruta = tmp_path / "cifra.png"
    imagen.save(ruta)
    # La API lo envuelve como fallo de entorno (ModelosFaltantesError) al procesar.
    with pytest.raises((ModeloAlteradoError, ModelosFaltantesError), match="charset"):
        with Legere(modelos_dir=str(carpeta), perfil="minimo") as ocr:
            ocr.texto(str(ruta))


# --------------------------------------------------------------------------- #
# H8. Descargador: hash antes de ORT, redirecciones y tope de bytes            #
# --------------------------------------------------------------------------- #

def _registrar_prueba(monkeypatch, bueno: bytes, url="https://espejo.example/p.onnx"):
    modelo = Modelo(nombre="modelo_de_prueba", archivo="prueba.onnx",
                    bytes_esperados=len(bueno), espejos=(Espejo(url),),
                    rol="deteccion", sha256_conocidos=frozenset({_sha(bueno)}))
    monkeypatch.setitem(descarga.REGISTRO, "_prueba", modelo)
    return modelo


def test_archivo_presente_alterado_no_llega_al_parser_de_ort(tmp_path, monkeypatch):
    bueno = b"modelo bueno" * 10_000
    troyano = b"\x09" * len(bueno)                        # mismo tamaño: pasa el 90 %
    _registrar_prueba(monkeypatch, bueno)
    (tmp_path / "prueba.onnx").write_bytes(troyano)
    parseados: list[bytes] = []
    monkeypatch.setattr(descarga, "_sesion_onnx", lambda fuente: parseados.append(fuente))
    monkeypatch.setattr(descarga, "_abrir", lambda url: _RespFalsa(bueno))

    ruta, url = descarga._descargar_clave("_prueba", tmp_path)

    assert url is not None and ruta.read_bytes() == bueno
    assert troyano not in parseados, "ORT parseó el archivo antes de verificar su hash"
    assert parseados == [bueno]


@pytest.mark.parametrize("destino", ["http://b.example/m.onnx", "ftp://b.example/m.onnx",
                                     "file:///etc/passwd"])
def test_redireccion_fuera_de_https_se_rechaza(destino):
    manejador = descarga._RedireccionSoloHttps()
    peticion = urllib.request.Request("https://a.example/m.onnx")
    with pytest.raises(ErrorDescarga, match="redirección"):
        manejador.redirect_request(peticion, None, 302, "Found", {}, destino)


def test_redireccion_https_a_https_se_sigue():
    manejador = descarga._RedireccionSoloHttps()
    peticion = urllib.request.Request("https://a.example/m.onnx")
    nueva = manejador.redirect_request(peticion, None, 302, "Found", {},
                                       "https://cdn.example/m.onnx")
    assert nueva.full_url == "https://cdn.example/m.onnx"
    tipos = [type(h) for h in descarga._ABRIDOR.handlers]
    assert descarga._RedireccionSoloHttps in tipos
    assert urllib.request.HTTPRedirectHandler not in tipos   # el permisivo no está


def test_formulas_bajan_por_el_abridor_seguro_con_tope(tmp_path, monkeypatch):
    """La descarga de fórmulas usa el abridor que solo redirige a HTTPS y corta un cuerpo sin fin."""
    from legereocr.formulas import modelo

    pedidas = []

    def abrir(url):
        pedidas.append(url)
        return _RespFalsa(trozos=itertools.repeat(b"x" * descarga._CHUNK))

    monkeypatch.setattr(descarga, "_abrir", abrir)
    with pytest.raises(modelo.ModeloFormulasError, match="tope"):
        modelo.descargar(tmp_path)
    assert pedidas == [modelo.URL + "encoder_model.onnx"]
    assert not any(modelo.carpeta_modelo(tmp_path).iterdir())


def test_descarga_sin_fin_se_corta_en_el_tope(tmp_path, monkeypatch):
    infinito = _RespFalsa(trozos=itertools.repeat(b"x" * descarga._CHUNK))
    monkeypatch.setattr(descarga, "_abrir", lambda url: infinito)
    tmp = tmp_path / "m.parcial"
    with pytest.raises(ErrorDescarga, match="tope"):
        descarga._descargar_url("https://x.example/m.onnx", tmp, maximo=3 * descarga._CHUNK)
    assert not tmp.exists()
    assert infinito.lecturas <= 4


def test_content_length_excesivo_se_rechaza_sin_leer(tmp_path, monkeypatch):
    resp = _RespFalsa(b"x", cabeceras={"Content-Length": str(10 ** 12)})
    monkeypatch.setattr(descarga, "_abrir", lambda url: resp)
    with pytest.raises(ErrorDescarga, match="declara"):
        descarga._descargar_url("https://x.example/m.onnx", tmp_path / "m", maximo=1000)
    assert resp.lecturas == 0


def test_tope_por_defecto_es_bytes_esperados_por_1_5(tmp_path, monkeypatch):
    rec = descarga.REGISTRO["rec_latin"]
    assert descarga._tope_de_url(rec.espejos[0].url) == int(rec.bytes_esperados * 1.5)
    bueno = b"y" * 1000
    _registrar_prueba(monkeypatch, bueno)
    monkeypatch.setattr(descarga, "_abrir",
                        lambda url: _RespFalsa(trozos=itertools.repeat(b"z" * 600)))
    with pytest.raises(ErrorDescarga, match="agotados"):
        descarga._descargar_clave("_prueba", tmp_path, reintentos=1)
    assert list(tmp_path.iterdir()) == []


def test_yml_de_charset_acotado():
    with pytest.raises(ErrorDescarga, match="tope"):
        descarga._leer_acotado(_RespFalsa(b"a" * 101), 100, "https://x.example/i.yml")
    assert descarga._leer_acotado(_RespFalsa(b"a" * 100), 100, "https://x") == b"a" * 100


# --------------------------------------------------------------------------- #
# H6. `legere mejorar` no pisa el TIFF de origen al numerar las páginas         #
# --------------------------------------------------------------------------- #

def _tiff_dos_paginas(ruta: Path) -> Path:
    from PIL import Image, ImageDraw

    paginas = []
    for texto in ("pagina uno 202600000926", "pagina dos"):
        imagen = Image.new("L", (500, 200), 255)
        ImageDraw.Draw(imagen).text((20, 80), texto, fill=0)
        paginas.append(imagen)
    paginas[0].save(ruta, save_all=True, append_images=paginas[1:])
    return ruta


def _n_paginas(ruta: Path) -> int:
    from PIL import Image

    with Image.open(ruta) as imagen:
        return imagen.n_frames


def test_cli_mejorar_rechaza_numerada_que_es_el_origen(tmp_path):
    from legereocr.cli import main

    origen = _tiff_dos_paginas(tmp_path / "doc-001.tif")
    antes = origen.read_bytes()
    assert main(["mejorar", str(origen), "-o", str(tmp_path / "doc.tif")]) == 2
    assert origen.read_bytes() == antes and _n_paginas(origen) == 2
    assert not (tmp_path / "doc-002.tif").exists()


def test_mejorar_libreria_rechaza_numerada_que_es_el_origen(tmp_path):
    from legereocr.mejora import mejorar

    origen = _tiff_dos_paginas(tmp_path / "DOC-002.tif")
    antes = origen.read_bytes()
    # «doc-002.tif» en minúsculas: en Windows es el mismo archivo que el origen.
    salida = tmp_path / ("doc.tif" if (tmp_path / "doc-002.tif").exists() else "DOC.tif")
    with pytest.raises(ValueError, match="documento de entrada"):
        mejorar(origen, salida=salida)
    assert origen.read_bytes() == antes


def test_mejorar_numerado_legitimo_sigue_funcionando(tmp_path):
    from legereocr.cli import main

    origen = _tiff_dos_paginas(tmp_path / "escaneo.tif")
    assert main(["mejorar", str(origen), "-o", str(tmp_path / "doc.tif")]) == 0
    assert (tmp_path / "doc-001.tif").is_file() and (tmp_path / "doc-002.tif").is_file()
    assert _n_paginas(origen) == 2


# --------------------------------------------------------------------------- #
# H7. `legere lote`: entradas que solo difieren en mayúsculas no se pisan      #
# --------------------------------------------------------------------------- #

def test_lote_no_pisa_nombres_que_solo_difieren_en_mayusculas(tmp_path, monkeypatch):
    import argparse
    import json

    from legereocr import cli
    from legereocr.lote import ResultadoLote
    from legereocr.tipos import Documento

    class _LegereFalso:
        def iterar_lote(self, rutas, **kw):
            for ruta in rutas:
                yield ResultadoLote(ruta, documento=Documento(paginas=[], ruta=ruta,
                                                              version_pipeline="x"))

        def cerrar(self):
            pass

    monkeypatch.setattr(cli, "_crear_legere", lambda args: _LegereFalso())
    monkeypatch.setattr(cli, "_documento_json", lambda d: {"ruta": d.ruta})
    salida = tmp_path / "lote"
    rutas = ["a/Doc.pdf", "b/doc.pdf", "c/DOC.pdf"]
    args = argparse.Namespace(salida=str(salida), rutas=rutas, tablas=False, password=None)
    assert cli._cmd_lote(args) == 0
    escritos = sorted(p.name for p in salida.iterdir())
    assert len(escritos) == 3, escritos                       # antes: un solo Doc.json
    contenidos = sorted(json.loads(p.read_text(encoding="utf-8"))["ruta"]
                        for p in salida.iterdir())
    assert contenidos == sorted(rutas)


def test_ya_creado_detecta_alias_del_sistema_de_archivos(tmp_path):
    from legereocr.cli import _ya_creado

    creado = tmp_path / "doc.json"
    creado.write_text("{}", encoding="utf-8")
    assert _ya_creado(creado, [creado])
    assert not _ya_creado(tmp_path / "otro.json", [creado])
    alias = tmp_path / "DOC.json"
    assert _ya_creado(alias, [creado]) == alias.exists()      # True en Windows/macOS


# --------------------------------------------------------------------------- #
# H10 + concurrencia H9. Cliente VLM                                           #
# --------------------------------------------------------------------------- #

def _servidor_crudo(manejar):
    """Servidor TCP local de un hilo por conexión; ``manejar(conexion)`` escribe a mano."""
    import socketserver
    import threading

    class _Manejador(socketserver.BaseRequestHandler):
        def handle(self):
            # La petición entera (cabeceras + Content-Length): urllib manda el cuerpo en otro
            # segmento y cerrar con bytes sin leer hace que Windows corte con RST (10053).
            datos = b""
            while b"\r\n\r\n" not in datos:
                trozo = self.request.recv(65536)
                if not trozo:
                    return
                datos += trozo
            cabeceras, _, cuerpo = datos.partition(b"\r\n\r\n")
            largo = re.search(rb"(?i)content-length:\s*(\d+)", cabeceras)
            falta = int(largo.group(1)) - len(cuerpo) if largo else 0
            while falta > 0:
                trozo = self.request.recv(min(falta, 65536))
                if not trozo:
                    return
                falta -= len(trozo)
            try:
                manejar(self.request)
            except OSError:                                # el cliente cortó: esperado
                pass

    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Manejador)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture
def servidor_crudo():
    vivos = []

    def nuevo(manejar):
        srv = _servidor_crudo(manejar)
        vivos.append(srv)
        return srv

    yield nuevo
    for srv in vivos:
        srv.shutdown()
        srv.server_close()


def _goteo_cuerpo(conexion):
    import time

    conexion.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                     b"Content-Length: 1000\r\n\r\n")
    for _ in range(50):                                    # 1 byte cada 0.2 s, 10 s
        conexion.sendall(b" ")
        time.sleep(0.2)


def _goteo_cabeceras(conexion):
    import time

    conexion.sendall(b"HTTP/1.1 200 OK\r\n")
    for _ in range(50):
        conexion.sendall(b"X")
        time.sleep(0.2)


@pytest.mark.parametrize("manejar", [_goteo_cuerpo, _goteo_cabeceras],
                         ids=["cuerpo", "cabeceras"])
def test_vlm_plazo_total_corta_un_servicio_que_gotea(servidor_crudo, manejar):
    import time

    from legereocr.consenso import vlm as V

    srv = servidor_crudo(manejar)
    cliente = V.ClienteVLM(f"http://127.0.0.1:{srv.server_address[1]}", timeout=1.0)
    t0 = time.monotonic()
    with pytest.raises(V.ErrorVLM, match="plazo total"):
        cliente.leer(b"png")
    assert time.monotonic() - t0 < 5.0, "el timeout por operación no acota la petición"


def test_vlm_url_con_credenciales_no_llega_a_los_avisos():
    from legereocr.consenso import vlm as V

    for url in ("ftp://agente7:secreto@localhost:8000", "http://agente7:secreto@127.0.0.1:8000",
                "agente7:secreto@localhost:8000"):
        with pytest.raises(ValueError) as exc:
            V.ClienteVLM(url)
        assert "secreto" not in str(exc.value) and "agente7" not in str(exc.value)
        _, informe = V.aplicar_consenso(None, None, vlm=url)
        assert informe.avisos and not any("secreto" in a for a in informe.avisos)


def test_vlm_http_error_libera_la_respuesta(servidor_crudo):
    from legereocr.consenso import vlm as V

    def error_500(conexion):
        conexion.sendall(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 5\r\n\r\nerror")

    srv = servidor_crudo(error_500)
    with pytest.raises(V.ErrorVLM, match="HTTPError") as exc:
        V.ClienteVLM(f"http://127.0.0.1:{srv.server_address[1]}").leer(b"png")
    causa = exc.value.__cause__
    assert causa is not None and causa.fp.closed           # antes: abierta hasta el gc

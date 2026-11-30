"""Seguridad de cadena de suministro: verificación de integridad de modelos.

Auditoría defensiva (VECTOR 3). El descargador de modelos baja artefactos ONNX de
espejos públicos (ModelScope, GitHub releases de oar-ocr, HuggingFace) = fuentes que
pueden estar comprometidas. Sin verificar el hash contra un valor FIJADO EN CÓDIGO, un
mirror troyanizado serviría un modelo manipulado y el pipeline lo cargaría.

Estos tests son PoC ejecutados: simulan un espejo hostil monkeypatcheando la descarga
(sin red real) y comprueban dos cosas por cada defensa:
  (a) el ataque se BLOQUEA ahora (hash incorrecto -> rechazo + borrado del archivo);
  (b) el uso LEGÍTIMO sigue funcionando (hash conocido -> se materializa el modelo).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from legereocr.motores import descarga
from legereocr.motores.descarga import ErrorDescarga, Espejo, Modelo

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
_ARCHIVOS_MODELOS = (
    "ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx",
    "rec_latin_charset.txt", "PP-LCNet_x1_0_doc_ori.onnx",
    "ch_PP-LCNet_x0_25_textline_ori.onnx",
)
_HAY_MODELOS = all((MODELOS / nombre).exists() for nombre in _ARCHIVOS_MODELOS)
requiere_modelos = pytest.mark.skipif(not _HAY_MODELOS,
                                      reason="modelos/ no descargados")


# --------------------------------------------------------------------------- #
# Utilidades                                                                   #
# --------------------------------------------------------------------------- #

def _sha(datos: bytes) -> str:
    return hashlib.sha256(datos).hexdigest()


def _espejo_que_sirve(datos: bytes):
    """Reemplazo de _descargar_url: escribe ``datos`` en tmp y devuelve su SHA-256.

    Modela un espejo que entrega exactamente esos bytes (sin red). Permite simular
    tanto un mirror honesto como uno comprometido que sirve un binario manipulado.
    """
    def _fake(url: str, tmp):
        tmp.write_bytes(datos)
        return _sha(datos)
    return _fake


# --------------------------------------------------------------------------- #
# 1. El registro real está bien pinneado (integridad del propio gate)         #
# --------------------------------------------------------------------------- #

def test_todos_los_modelos_tienen_hash_conocido_fijado():
    """Ningún modelo del registro queda sin SHA-256 fijado en código.

    Si un modelo no tiene ``sha256_conocidos``, su integridad recae solo en tamaño +
    carga ONNX, y un troyano del tamaño correcto que cargue pasaría. El gate exige
    que TODOS tengan al menos un hash conocido (incluido el de oar-ocr que no publica
    hash, fijado desde nuestro artefacto verificado localmente).
    """
    sin_hash = [c for c, m in descarga.REGISTRO.items() if not m.sha256_conocidos]
    assert sin_hash == [], f"modelos sin hash fijado (riesgo de suministro): {sin_hash}"


def test_hash_de_cada_espejo_es_subconjunto_de_los_conocidos():
    """Todo SHA-256 declarado por un espejo está entre los conocidos del modelo.

    Garantiza coherencia interna: un espejo no puede declarar un hash que el gate a
    nivel de modelo rechazaría (eso rompería la descarga legítima desde ese espejo).
    """
    for clave, modelo in descarga.REGISTRO.items():
        for espejo in modelo.espejos:
            if espejo.sha256 is not None:
                assert espejo.sha256 in modelo.sha256_conocidos, (
                    f"{clave}: el espejo {espejo.url} declara un hash que no está "
                    f"entre los conocidos del modelo")


# --------------------------------------------------------------------------- #
# 2. PoC del ataque: mirror comprometido -> rechazo                           #
# --------------------------------------------------------------------------- #

def test_rechaza_binario_de_espejo_sin_hash_pero_distinto_al_conocido(tmp_path, monkeypatch):
    """ATAQUE: un espejo SIN hash declarado sirve un binario manipulado.

    Es el agujero clásico de oar-ocr (mirrors GitHub sin SHA publicado): sin el gate
    a nivel de modelo, solo se comprobaría tamaño + carga ORT. Aquí el binario hostil
    tiene un SHA-256 que NO está entre los conocidos -> debe rechazarse ANTES incluso
    de intentar cargarlo con onnxruntime, y NO debe quedar archivo final en disco.
    """
    troyano = b"\x00" * 5_000_000  # tamaño plausible, contenido arbitrario (no ONNX)
    modelo = Modelo(
        nombre="modelo_de_prueba",
        archivo="prueba.onnx",
        bytes_esperados=5_000_000,
        espejos=(Espejo("https://espejo-malicioso.example/prueba.onnx"),)  # sin sha256
,
        rol="deteccion",
        sha256_conocidos=frozenset({"a" * 64}),  # hash legítimo conocido != troyano
    )
    monkeypatch.setitem(descarga.REGISTRO, "_prueba", modelo)
    monkeypatch.setattr(descarga, "_descargar_url", _espejo_que_sirve(troyano))

    with pytest.raises(ErrorDescarga) as exc:
        descarga._descargar_clave("_prueba", tmp_path)

    assert "conocidos" in str(exc.value).lower() or "hash" in str(exc.value).lower()
    # No se materializó el modelo ni quedó el temporal: el daño se contuvo.
    assert not (tmp_path / "prueba.onnx").exists(), "el troyano NO debe materializarse"
    assert not list(tmp_path.glob("*.parcial")), "el temporal debe borrarse"


def test_rechaza_binario_de_espejo_que_miente_en_su_propio_sha256(tmp_path, monkeypatch):
    """ATAQUE: un espejo comprometido declara un sha256 que coincide con lo que sirve.

    El chequeo por-espejo (``espejo.sha256 == sha``) pasaría porque el atacante controla
    AMBOS (el binario y el hash declarado). Solo el gate a nivel de modelo, fijado en
    código, lo detiene: el hash servido no está entre los conocidos del artefacto.
    """
    troyano = b"\x01" * 4_000_000
    sha_troyano = _sha(troyano)
    modelo = Modelo(
        nombre="modelo_de_prueba",
        archivo="prueba.onnx",
        bytes_esperados=4_000_000,
        # El espejo declara el hash del PROPIO troyano (mirror comprometido coherente):
        espejos=(Espejo("https://espejo-comprometido.example/prueba.onnx", sha_troyano),),
        rol="deteccion",
        sha256_conocidos=frozenset({"b" * 64}),  # el hash legítimo verdadero
    )
    monkeypatch.setitem(descarga.REGISTRO, "_prueba", modelo)
    monkeypatch.setattr(descarga, "_descargar_url", _espejo_que_sirve(troyano))

    with pytest.raises(ErrorDescarga):
        descarga._descargar_clave("_prueba", tmp_path)
    assert not (tmp_path / "prueba.onnx").exists()


def test_verificar_hash_conocido_borra_y_lanza_con_hash_incorrecto():
    """El helper rechaza un hash fuera del conjunto conocido (unidad pura)."""
    modelo = Modelo("m", "m.onnx", 1000, (), "deteccion",
                    sha256_conocidos=frozenset({"c" * 64}))
    with pytest.raises(ErrorDescarga):
        descarga._verificar_hash_conocido(modelo, "d" * 64)
    # Si coincide, no lanza:
    descarga._verificar_hash_conocido(modelo, "c" * 64)


def test_verificar_hash_conocido_es_noop_si_no_hay_hashes():
    """Sin hashes conocidos el helper no exige nada (integridad recae en tamaño+ORT)."""
    modelo = Modelo("m", "m.onnx", 1000, (), "deteccion")  # sha256_conocidos vacío
    descarga._verificar_hash_conocido(modelo, "e" * 64)  # no lanza


# --------------------------------------------------------------------------- #
# 3. El uso legítimo sigue funcionando                                        #
# --------------------------------------------------------------------------- #

def test_acepta_binario_legitimo_con_hash_conocido(tmp_path, monkeypatch):
    """USO LEGÍTIMO: un espejo honesto sirve el artefacto correcto -> se materializa.

    Stubbeamos solo ``_verificar_bytes`` (la carga ONNX real necesitaría un .onnx
    válido, fuera del alcance del PoC de integridad); lo que se ejercita es que el gate
    de hash DEJA PASAR el binario cuyo SHA-256 está entre los conocidos.
    """
    bueno = b"contenido legitimo del modelo" * 1000
    sha_bueno = _sha(bueno)
    modelo = Modelo(
        nombre="modelo_de_prueba",
        archivo="prueba.onnx",
        bytes_esperados=len(bueno),
        espejos=(Espejo("https://espejo-honesto.example/prueba.onnx", sha_bueno),),
        rol="deteccion",
        sha256_conocidos=frozenset({sha_bueno}),
    )
    monkeypatch.setitem(descarga.REGISTRO, "_prueba", modelo)
    monkeypatch.setattr(descarga, "_descargar_url", _espejo_que_sirve(bueno))
    monkeypatch.setattr(descarga, "_verificar_bytes", lambda m, ruta: None)

    ruta, url = descarga._descargar_clave("_prueba", tmp_path)
    assert ruta == tmp_path / "prueba.onnx"
    assert ruta.exists() and ruta.read_bytes() == bueno
    assert url == "https://espejo-honesto.example/prueba.onnx"


def test_segundo_espejo_legitimo_rescata_tras_primero_troyanizado(tmp_path, monkeypatch):
    """Resiliencia: si el primer espejo sirve un troyano, se prueba el siguiente.

    El gate rechaza el binario manipulado del primer mirror (sin hash) pero la descarga
    NO aborta: pasa al segundo espejo, que sirve el artefacto bueno y se materializa.
    """
    bueno = b"modelo bueno" * 100_000
    sha_bueno = _sha(bueno)
    troyano = b"\x00" * len(bueno)
    modelo = Modelo(
        nombre="modelo_de_prueba",
        archivo="prueba.onnx",
        bytes_esperados=len(bueno),
        espejos=(
            Espejo("https://malo.example/prueba.onnx"),       # troyano, sin hash
            Espejo("https://bueno.example/prueba.onnx", sha_bueno),
        ),
        rol="deteccion",
        sha256_conocidos=frozenset({sha_bueno}),
    )
    monkeypatch.setitem(descarga.REGISTRO, "_prueba", modelo)
    monkeypatch.setattr(descarga, "_verificar_bytes", lambda m, ruta: None)

    def _por_url(url, tmp):
        datos = troyano if "malo" in url else bueno
        tmp.write_bytes(datos)
        return _sha(datos)
    monkeypatch.setattr(descarga, "_descargar_url", _por_url)

    ruta, url = descarga._descargar_clave("_prueba", tmp_path)
    assert ruta.read_bytes() == bueno
    assert "bueno" in url


# --------------------------------------------------------------------------- #
# 3b. Esquema de URL: solo HTTPS (bandit B310 / file:-exfiltración)            #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("url", [
    "file:///etc/passwd",
    "file://C:/Windows/win.ini",
    "ftp://servidor/modelo.onnx",
    "http://espejo-sin-tls.example/m.onnx",  # HTTP plano (degradable a MITM)
    "gopher://x",
])
def test_exigir_https_rechaza_esquemas_peligrosos(url):
    """``urlopen`` honra file:/ftp:; el guard solo deja pasar HTTPS."""
    with pytest.raises(ErrorDescarga):
        descarga._exigir_https(url)


def test_exigir_https_acepta_https():
    descarga._exigir_https("https://www.modelscope.cn/models/x.onnx")  # no lanza


def test_descargar_url_rechaza_file_scheme(tmp_path):
    """PoC end-to-end del guard: un espejo ``file://`` no llega a abrirse.

    Sin el guard, ``_descargar_url`` con un ``file:///...`` leería un archivo local
    arbitrario (lectura fuera del destino). Se verifica que lanza antes de tocar nada.
    """
    senuelo = tmp_path / "secreto.txt"
    senuelo.write_bytes(b"contenido local que NO debe exfiltrarse")
    destino = tmp_path / "robado.onnx"
    with pytest.raises(ErrorDescarga):
        descarga._descargar_url(senuelo.as_uri(), destino)
    assert not destino.exists()


def test_registro_solo_usa_https():
    """Toda URL del registro (espejos + diccionarios) es HTTPS."""
    for clave, modelo in descarga.REGISTRO.items():
        for espejo in modelo.espejos:
            assert espejo.url.startswith("https://"), f"{clave}: {espejo.url}"
    for url in descarga._ESPEJOS_DICT_LATIN:
        assert url.startswith("https://"), url


# --------------------------------------------------------------------------- #
# 4. Archivo ya en disco sustituido por un troyano -> se re-descarga          #
# --------------------------------------------------------------------------- #

def test_archivo_local_troyanizado_se_redescarga(tmp_path, monkeypatch):
    """Un modelo de confianza sustituido en disco (mismo nombre/tamaño) se detecta.

    El camino rápido ``final.exists()`` re-valida el hash del archivo presente: si no
    está entre los conocidos, lo trata como inválido y baja de nuevo del espejo bueno.
    """
    bueno = b"modelo bueno en disco" * 50_000
    sha_bueno = _sha(bueno)
    troyano_local = b"\x09" * len(bueno)
    modelo = Modelo(
        nombre="modelo_de_prueba",
        archivo="prueba.onnx",
        bytes_esperados=len(bueno),
        espejos=(Espejo("https://bueno.example/prueba.onnx", sha_bueno),),
        rol="deteccion",
        sha256_conocidos=frozenset({sha_bueno}),
    )
    monkeypatch.setitem(descarga.REGISTRO, "_prueba", modelo)
    # _verificar_bytes pasa (tamaño y "carga" ok) para AISLAR que lo que dispara la
    # re-descarga es el hash, no el tamaño.
    monkeypatch.setattr(descarga, "_verificar_bytes", lambda m, ruta: None)
    monkeypatch.setattr(descarga, "_descargar_url", _espejo_que_sirve(bueno))

    # Sembramos el troyano como si fuera el modelo ya presente:
    (tmp_path / "prueba.onnx").write_bytes(troyano_local)

    ruta, url = descarga._descargar_clave("_prueba", tmp_path)
    assert ruta.read_bytes() == bueno, "debió reemplazar el troyano local por el bueno"
    assert url is not None, "url None significaría que aceptó el archivo local troyano"


# --------------------------------------------------------------------------- #
# 4b. Verificación AL CARGAR (auditoría oct-2026, P08)                         #
# --------------------------------------------------------------------------- #
#
# Antes el SHA-256 solo se comprobaba al DESCARGAR: un ONNX sustituido en modelos/,
# el zip del release descomprimido a mano o una variante *_int8.onnx se cargaban
# sin comparar con nada. Ahora ``crear_sesion`` verifica antes de que ORT parsee.

from legereocr.motores import sesiones  # noqa: E402
from legereocr.motores.descarga import ModeloAlteradoError  # noqa: E402

# Campo protobuf desconocido (nº 1000, varint 1) al final del ModelProto: el archivo
# sigue siendo un ONNX que ORT carga sin queja, pero ya no es el artefacto fijado.
_CAMPO_PROTOBUF_EXTRA = b"\xc0\x3e\x01"


def _copiar_alterado(origen: Path, destino_dir: Path) -> Path:
    destino_dir.mkdir(parents=True, exist_ok=True)
    destino = destino_dir / origen.name
    destino.write_bytes(origen.read_bytes() + _CAMPO_PROTOBUF_EXTRA)
    return destino


def test_hashes_conocidos_por_nombre_cubren_registro_y_variantes_int8():
    for modelo in descarga.REGISTRO.values():
        assert descarga.sha256_conocidos_de_archivo(modelo.archivo) == modelo.sha256_conocidos
    for nombre in ("latin_PP-OCRv5_rec_mobile_int8.onnx", "ch_PP-OCRv5_det_mobile_int8.onnx"):
        assert descarga.sha256_conocidos_de_archivo(nombre)
        assert descarga.sha256_conocidos_de_archivo(nombre.upper())  # Windows: mismo archivo
    assert descarga.sha256_conocidos_de_archivo("mi_modelo_propio.onnx") is None


@requiere_modelos
def test_crear_sesion_rechaza_onnx_alterado_que_ort_si_cargaria(tmp_path, monkeypatch):
    """Mismo nombre, carga en ORT, contenido distinto: se rechaza ANTES de parsearlo."""
    alterado = _copiar_alterado(MODELOS / "ch_PP-LCNet_x0_25_textline_ori.onnx",
                                tmp_path / "modelos")
    monkeypatch.delenv(sesiones.VAR_VERIFICAR_MODELOS, raising=False)
    with pytest.raises(ModeloAlteradoError, match="no coincide") as exc:
        sesiones.crear_sesion(alterado, dir_cache=tmp_path / "cache")
    assert isinstance(exc.value, ErrorDescarga)          # quien captura el genérico sigue cubierto
    assert alterado.name in str(exc.value)
    assert not list((tmp_path / "cache").glob("*.onnx"))  # ORT ni llegó a optimizarlo
    # control: es un troyano "funcional" — con la verificación apagada ORT lo carga
    monkeypatch.setenv(sesiones.VAR_VERIFICAR_MODELOS, "0")
    assert sesiones.crear_sesion(alterado, dir_cache=tmp_path / "cache") is not None


@requiere_modelos
def test_crear_sesion_rechaza_variante_int8_hermana_alterada(tmp_path):
    from types import SimpleNamespace

    origen = MODELOS / "latin_PP-OCRv5_rec_mobile_int8.onnx"
    if not origen.is_file():
        pytest.skip("variante INT8 no presente en modelos/")
    carpeta = tmp_path / "modelos"
    _copiar_alterado(origen, carpeta)
    fp32 = carpeta / "latin_PP-OCRv5_rec_mobile.onnx"
    fp32.write_bytes((MODELOS / fp32.name).read_bytes())
    with pytest.raises(ModeloAlteradoError, match="_int8"):
        sesiones.crear_sesion(fp32, SimpleNamespace(int8=True), dir_cache=tmp_path / "cache")


@requiere_modelos
def test_modelos_legitimos_y_zip_del_release_pasan_la_verificacion():
    """No-regresión: todo ONNX conocido de modelos/ (y del zip del README) verifica."""
    import zipfile

    verificados = 0
    for ruta in sorted(MODELOS.glob("*.onnx")):
        if descarga.sha256_conocidos_de_archivo(ruta.name) is not None:
            assert sesiones.verificar_modelo(ruta) in descarga.sha256_conocidos_de_archivo(ruta.name)
            verificados += 1
    assert verificados >= 5
    paquete = RAIZ / "modelos-v0.2.zip"
    if paquete.is_file():
        with zipfile.ZipFile(paquete) as z:
            for info in z.infolist():
                nombre = Path(info.filename).name
                if nombre.endswith(".onnx"):
                    h = hashlib.sha256()
                    with z.open(info) as f:
                        while bloque := f.read(1 << 20):
                            h.update(bloque)
                    assert h.hexdigest() in descarga.sha256_conocidos_de_archivo(nombre), nombre


def test_errata_en_la_variable_no_desactiva_la_verificacion(tmp_path, monkeypatch, caplog):
    import logging

    falso = tmp_path / "slanet_plus.onnx"            # nombre del registro, contenido ajeno
    falso.write_bytes(b"no soy SLANet")
    monkeypatch.setenv(sesiones.VAR_VERIFICAR_MODELOS, "no")
    with caplog.at_level(logging.WARNING, logger="legereocr.motores.sesiones"):
        with pytest.raises(ModeloAlteradoError):
            sesiones.verificar_modelo(falso)
    assert any("ignorada" in r.getMessage() for r in caplog.records)
    monkeypatch.setenv(sesiones.VAR_VERIFICAR_MODELOS, "0")   # desactivar es EXPLÍCITO
    assert sesiones.verificar_modelo(falso) == _sha(b"no soy SLANet")


def test_modelo_sin_referencia_se_carga_con_aviso(tmp_path, caplog):
    import logging

    propio = tmp_path / "mi_modelo_propio.onnx"
    propio.write_bytes(b"modelo del usuario")
    with caplog.at_level(logging.WARNING, logger="legereocr.motores.sesiones"):
        assert sesiones.verificar_modelo(propio) == _sha(b"modelo del usuario")
        sesiones.verificar_modelo(propio)
    avisos = [r for r in caplog.records if "SIN verificar" in r.getMessage()]
    assert len(avisos) == 1                          # una vez por ruta, no por carga


def test_digest_se_cachea_por_identidad_del_archivo(tmp_path, monkeypatch):
    """Costo acotado: recargar el mismo archivo no lo relee; si cambia, sí."""
    import builtins
    import os

    ruta = tmp_path / "otro_modelo_propio.onnx"
    ruta.write_bytes(b"version 1" * 1000)
    lecturas = []

    def abrir_contando(*args, **kwargs):
        lecturas.append(args[0])
        return builtins.open(*args, **kwargs)

    monkeypatch.setattr(sesiones, "open", abrir_contando, raising=False)
    sesiones.verificar_modelo(ruta)
    sesiones.verificar_modelo(ruta)
    assert sesiones._estado_sha256(ruta)[0] == _sha(b"version 1" * 1000)
    assert len(lecturas) == 1                        # una sola lectura para todo
    ruta.write_bytes(b"version 2" * 1000)            # mismo tamaño: delata el mtime/ctime
    st = ruta.stat()
    os.utime(ruta, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    assert sesiones.verificar_modelo(ruta) == _sha(b"version 2" * 1000)
    assert len(lecturas) == 2


# --------------------------------------------------------------------------- #
# 5. Path traversal en escritura: la salida NO se deriva del documento        #
# --------------------------------------------------------------------------- #
#
# MODELO (documentado): el usuario controla la ruta de salida de forma EXPLÍCITA
# (CLI ``-o``/``--json``, API ``salida=``). Que pueda escribir en ``../x`` o en una
# ruta absoluta es su intención autorizada, no una vulnerabilidad. Lo que SÍ sería
# un fallo es derivar la ruta de salida de CONTENIDO no confiable del documento (su
# nombre de archivo, un título OCR, metadatos internos): un documento hostil podría
# entonces redirigir la escritura. Estos PoC fijan que eso NO ocurre.

def _imagen_texto(ruta: Path) -> Path:
    """Render mínimo legible (una línea) en ``ruta``; devuelve la ruta."""
    base = np.full((200, 900), 245, dtype=np.uint8)
    img = Image.fromarray(base, "L")
    dib = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 48)
    except OSError:
        fuente = ImageFont.load_default(size=48)
    dib.text((40, 70), "ACTA DE INICIO 202600000926", fill=10, font=fuente)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    img.save(ruta, format="PNG")
    return ruta


@requiere_modelos
@pytest.mark.slow
def test_pdf_buscable_escribe_solo_en_destino_explicito(tmp_path):
    """La salida del PDF buscable va EXACTAMENTE a la ruta dada, a ningún otro sitio.

    El nombre del documento de origen contiene secuencias de traversal (``..``):
    si el escritor derivara la ruta de salida del nombre de origen, aparecería un
    archivo fuera de ``destino``. Se verifica que el ÚNICO PDF creado es ``destino``.
    """
    from legereocr.api import Legere

    # Nombre de origen HOSTIL: incluye '..' (en Windows '/' no es separador de
    # nombre válido, pero '..' sí prueba que no se reusa el nombre para construir
    # la salida). Vive dentro de una subcarpeta de tmp_path.
    origen = _imagen_texto(tmp_path / "entrada" / "doc_..__..__hostil.png")
    destino = tmp_path / "salida" / "resultado.pdf"
    destino.parent.mkdir(parents=True, exist_ok=True)

    ocr = Legere(perfil="minimo", modelos_dir=MODELOS)
    ocr.pdf_buscable(str(origen), str(destino))

    assert destino.exists(), "el PDF debe estar en la ruta explícita"
    # Ningún PDF fuera de 'salida/': el escritor no inventó rutas desde el origen.
    pdfs = list(tmp_path.rglob("*.pdf"))
    assert pdfs == [destino], f"apareció un PDF fuera del destino explícito: {pdfs}"


@requiere_modelos
@pytest.mark.slow
def test_texto_no_escribe_archivos(tmp_path):
    """``texto()`` y ``analizar()`` no tocan el disco: ningún path desde contenido.

    Las APIs de extracción devuelven datos en memoria. Aunque el documento traiga
    texto que parezca una ruta (``..\\..\\etc``), no se materializa ningún archivo.
    """
    from legereocr.api import Legere

    origen = _imagen_texto(tmp_path / "doc.png")
    antes = set(tmp_path.rglob("*"))
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS)
    _ = ocr.texto(str(origen))
    _ = ocr.analizar(str(origen))
    despues = set(tmp_path.rglob("*"))
    assert despues == antes, f"texto/analizar crearon archivos: {despues - antes}"

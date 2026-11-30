"""Auditoría de seguridad (oct-2026): entrada no confiable que esquivaba los límites.

Tres huecos cerrados, cada uno con su ataque sintético (``benchmark/seguridad/generar_entrada.py``)
y su control de uso legítimo:

1. **Decodificadores incoherentes.** ``LEGERE_MAX_PIXELS`` se medía con Pillow, pero decodifica
   OpenCV, que elige el formato por contenido: un Radiance HDR con extensión ``.png`` daba (0,0) en
   Pillow y OpenCV lo decodificaba entero. Ahora: lista blanca por firma, Pillow debe medir el
   mismo formato, lo decodificado debe medir lo mismo y OpenCV recibe el tope al importar.
2. **Presupuesto del contenido tardío.** pdfium analiza el flujo de contenido al abrir la página;
   un PDF de 611 B declara 48 MB y uno de 2.5 KB con formularios anidados pasó de 4 GB al abrirla.
   Ahora el trabajo se mide con QPDF, con tope, ANTES de ``doc[indice]``, en la librería y la CLI.
3. **Caminos a pdfium sin límites:** figuras de Word, anonimización y la entrada del servicio.

Las pruebas que tocan bombas de pdfium reemplazan la carga de páginas por una trampa: si la
defensa retrocede, la prueba falla sin que pdfium llegue a analizar la bomba.
"""

import contextlib
import os
import subprocess
import sys
import time
import zlib

import numpy as np
import pytest
from PIL import Image

from benchmark.seguridad import generar_entrada as gen
from legereocr import ingesta, limites
from legereocr.ingesta import IngestaError, SeguridadError, imagenes
from legereocr.ingesta import pdf as ingesta_pdf
from legereocr.ingesta import presupuesto

TOPE_SEGUNDOS = 5.0
CLAVE = "clave-202600000926"


@pytest.fixture
def sin_cargar_paginas(monkeypatch):
    """Trampa: cualquier ``doc[i]`` de pdfium falla la prueba en vez de analizar la página."""
    import pypdfium2 as pdfium
    pedidas = []

    def trampa(self, indice):
        pedidas.append(indice)
        raise AssertionError("pdfium abrió una página que el presupuesto debía rechazar")
    monkeypatch.setattr(pdfium.PdfDocument, "get_page", trampa)
    return pedidas


@pytest.fixture
def espia_imdecode(monkeypatch):
    llamadas = []
    original = imagenes.cv2.imdecode

    def espia(datos, flags):
        llamadas.append(len(datos))
        return original(datos, flags)
    monkeypatch.setattr(imagenes.cv2, "imdecode", espia)
    return llamadas


def _error_de_pagina(pagina):
    try:
        pagina.imagen
    except IngestaError as exc:
        return exc
    return None


# ================================ 1. IMÁGENES =================================

def test_hdr_disfrazado_de_png_no_llega_a_opencv(tmp_path, monkeypatch, espia_imdecode):
    """Antes: Pillow (0,0), sin tope previo; OpenCV decodificaba 3 Mpx con tope de 1 Mpx."""
    ruta = gen.crear_hdr_disfrazado(tmp_path)
    monkeypatch.setenv(limites.VAR_MAX_PIXELES, "10000")
    assert imagenes._dimensiones_cabecera(np.fromfile(str(ruta), np.uint8)) == (0, 0)
    with pytest.raises(SeguridadError, match="no es PNG"):
        next(ingesta.iterar_paginas(ruta))
    monkeypatch.delenv(limites.VAR_MAX_PIXELES)
    with pytest.raises(SeguridadError):           # con el tope por defecto, igual: no es un formato admitido
        next(ingesta.iterar_paginas(ruta))
    assert espia_imdecode == []


def test_jpeg2000_con_ihdr_y_siz_distintos_se_rechaza(tmp_path, espia_imdecode):
    """JP2 cuya caja ihdr (Pillow) dice 10x10 y su SIZ (OpenJPEG) 1200x1000."""
    ruta = gen.crear_jp2_cabeceras_distintas(tmp_path)
    assert imagenes._dimensiones_cabecera(np.fromfile(str(ruta), np.uint8)) == (10, 10)
    with pytest.raises(SeguridadError):
        next(ingesta.iterar_paginas(ruta))
    assert espia_imdecode == []


def test_decodificado_distinto_de_la_cabecera_se_rechaza(tmp_path, monkeypatch):
    """Si Pillow y OpenCV leen dimensiones distintas (políglota), la medición previa no valía."""
    ruta = tmp_path / "normal.png"
    Image.new("L", (64, 48), 200).save(ruta)
    monkeypatch.setattr(imagenes, "_medir_cabecera", lambda datos: (8, 8, "PNG"))
    with pytest.raises(SeguridadError, match="políglota"):
        next(ingesta.iterar_paginas(ruta))


def test_firma_admitida_pero_pillow_lee_otro_formato_se_rechaza(tmp_path, monkeypatch):
    ruta = tmp_path / "otra.png"
    Image.new("L", (64, 48), 200).save(ruta)
    monkeypatch.setattr(imagenes, "_medir_cabecera", lambda datos: (64, 48, "GIF"))
    with pytest.raises(SeguridadError, match="no se pudo medir"):
        next(ingesta.iterar_paginas(ruta))


@pytest.mark.parametrize("formato,ext,modo", [
    ("PNG", ".png", "L"), ("PNG", ".png", "RGB"), ("JPEG", ".jpg", "RGB"),
    ("TIFF", ".tif", "RGB"), ("BMP", ".bmp", "RGB"), ("WEBP", ".png", "RGB"), ("MPO", ".jpg", "RGB"),
])
def test_formatos_admitidos_decodifican_igual_que_antes(tmp_path, formato, ext, modo):
    """Uso legítimo: el mismo array que cv2.imdecode directo (camino de antes)."""
    import cv2
    ruta = tmp_path / f"legitimo_{formato.lower()}{ext}"
    arr = (np.random.default_rng(1).random((90, 120, 3)) * 255).astype(np.uint8)
    im = Image.fromarray(arr if modo == "RGB" else arr[:, :, 0], modo)
    if formato == "MPO":
        im.save(ruta, format="MPO", save_all=True, append_images=[im])
    else:
        im.save(ruta, format=formato, **({"lossless": True} if formato == "WEBP" else {}))
    esperado = cv2.imdecode(np.fromfile(str(ruta), np.uint8),
                            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    obtenido = next(ingesta.iterar_paginas(ruta)).imagen
    assert np.array_equal(obtenido, esperado)


def test_opencv_recibe_el_tope_de_legere_al_importar(tmp_path):
    """Defensa en profundidad: OpenCV rechaza por su cuenta lo que pase del tope de Legere."""
    codigo = ("import os, legereocr, cv2, numpy as np\n"
              "print(os.environ.get('OPENCV_IO_MAX_IMAGE_PIXELS'))\n"
              "ok, b = cv2.imencode('.png', np.zeros((100, 100), np.uint8))\n"
              "try:\n    cv2.imdecode(b, cv2.IMREAD_COLOR); print('decodifica')\n"
              "except cv2.error:\n    print('rechaza')\n")

    def correr(**env):
        entorno = {k: v for k, v in os.environ.items()
                   if k not in ("LEGERE_MAX_PIXELS", "OPENCV_IO_MAX_IMAGE_PIXELS")}
        entorno.update(env)
        salida = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True,
                                env=entorno, cwd=os.getcwd(), timeout=120)
        return salida.stdout.split()

    assert correr(LEGERE_MAX_PIXELS="5000") == ["5000", "rechaza"]
    assert correr() == [str(limites.MAX_PIXELES_DEFECTO), "decodifica"]
    assert correr(LEGERE_MAX_PIXELS="0") == ["None", "decodifica"]          # 0 = sin tope: rige OpenCV
    assert correr(LEGERE_MAX_PIXELS="5000", OPENCV_IO_MAX_IMAGE_PIXELS="999999") == [
        "999999", "decodifica"]                                             # el operador manda


def test_tope_de_opencv_coincide_con_el_de_limites():
    import legereocr
    assert legereocr._MAX_PIXELES_DEFECTO == limites.MAX_PIXELES_DEFECTO


def test_servicio_valida_la_imagen_con_el_mismo_criterio(tmp_path):
    from legereocr.servicio import trabajador
    with pytest.raises(SeguridadError):
        trabajador.verificar_entrada(gen.crear_jp2_cabeceras_distintas(tmp_path), None, None)
    with pytest.raises(SeguridadError):
        trabajador.verificar_entrada(gen.crear_hdr_disfrazado(tmp_path), None, None)
    assert trabajador.verificar_entrada(gen.crear_imagen_legitima(tmp_path), None, None) == 1


# ======================== 2. PRESUPUESTO DEL CONTENIDO PDF ========================

@pytest.mark.parametrize("crear", [
    gen.crear_pdf_contenido_anidado,                                   # 48 MB en 611 B
    gen.crear_pdf_formas_anidadas,                                     # 1e6 formularios en 2.5 KB
    lambda d: gen.crear_pdf_formas_anidadas(d, predictor=True),        # los Do escondidos
    lambda d: gen.crear_pdf_formas_anidadas(d, niveles=4),             # 1e8: horas o cientos de GB
], ids=["flate_anidado", "formas_3x100", "formas_predictor", "formas_4x100"])
def test_contenido_hostil_se_rechaza_antes_de_abrir_la_pagina(tmp_path, crear, sin_cargar_paginas):
    ruta = crear(tmp_path)
    assert ruta.stat().st_size < 4000
    t0 = time.perf_counter()
    paginas = list(ingesta.iterar_paginas(ruta))
    exc = _error_de_pagina(paginas[0])
    assert isinstance(exc, SeguridadError) and "contenido" in str(exc), exc
    assert time.perf_counter() - t0 < TOPE_SEGUNDOS
    assert sin_cargar_paginas == []


def test_cargador_perezoso_tambien_pasa_por_el_presupuesto(tmp_path, sin_cargar_paginas):
    ruta = gen.crear_pdf_formas_anidadas(tmp_path)
    with pytest.raises(SeguridadError):
        ingesta_pdf._renderizar_por_ruta(str(ruta), 0, 1.0)
    assert sin_cargar_paginas == []


def test_contenido_bajo_el_tope_se_procesa(tmp_path, monkeypatch):
    """El mismo ataque con el tope subido: la página se abre (el límite decide, no el archivo)."""
    ruta = gen.crear_pdf_contenido_anidado(tmp_path, n_mb=1, nombre="anidado_1mb.pdf")
    paginas = list(ingesta.iterar_paginas(ruta))
    assert _error_de_pagina(paginas[0]) is None
    monkeypatch.setenv(limites.VAR_MAX_CONTENIDO_PAGINA, str(512 * 1024))
    ingesta_pdf._MEDIDAS_FUERA_DE_PDFIUM.clear()
    exc = _error_de_pagina(list(ingesta.iterar_paginas(ruta))[0])
    assert isinstance(exc, SeguridadError)


def test_paginas_que_comparten_un_flujo_respetan_la_razon_del_documento(tmp_path, monkeypatch):
    """10 páginas de 900 KB que apuntan al MISMO flujo de 4 KB: el costo no se multiplica."""
    ruta = gen.crear_pdf_contenido_compartido(tmp_path)
    monkeypatch.setenv(limites.VAR_MAX_CONTENIDO_PAGINA, str(2 * 1024 * 1024))
    errores = [_error_de_pagina(p) for p in ingesta.iterar_paginas(ruta)]
    assert errores[:2] == [None, None]
    assert all(isinstance(e, SeguridadError) and "veces el tamaño" in str(e) for e in errores[2:])
    monkeypatch.setenv(limites.VAR_MAX_RAZON_CONTENIDO, "0")            # 0 = sin tope de documento
    ingesta_pdf._MEDIDAS_FUERA_DE_PDFIUM.clear()
    assert [_error_de_pagina(p) for p in ingesta.iterar_paginas(ruta)] == [None] * 10


def test_pdf_cifrado_se_mide_descifrado(tmp_path, monkeypatch, sin_cargar_paginas):
    """QPDF entrega los flujos cifrados: medirlos crudos daría ~0 y dejaría pasar la bomba."""
    ruta = gen.crear_pdf_contenido_anidado_cifrado(tmp_path)
    paginas = list(ingesta.iterar_paginas(ruta, password=CLAVE))
    assert isinstance(_error_de_pagina(paginas[0]), SeguridadError)
    assert sin_cargar_paginas == []
    monkeypatch.setenv(limites.VAR_MAX_CONTENIDO_PAGINA, str(64 << 20))
    ingesta_pdf._MEDIDAS_FUERA_DE_PDFIUM.clear()
    ingesta_pdf.verificar_contenido(ruta, 0, CLAVE)                    # 40 MB < 64 MB: pasa
    trabajo, _ = ingesta_pdf._MEDIDAS_FUERA_DE_PDFIUM.popitem()[1].contenido[0]
    assert trabajo >= 40_000_000


def test_sin_medir_no_se_abre_y_cero_desactiva(tmp_path, monkeypatch):
    ruta = gen.crear_pdf_legitimo(tmp_path)

    def no_abre(*a, **k):
        raise RuntimeError("QPDF no abre")
    monkeypatch.setattr(ingesta_pdf, "_abrir_qpdf", no_abre)
    ingesta_pdf._MEDIDAS_FUERA_DE_PDFIUM.clear()
    with pytest.raises(SeguridadError, match="no pudo medir"):
        ingesta_pdf.verificar_contenido(ruta, 0)
    monkeypatch.setenv(limites.VAR_MAX_CONTENIDO_PAGINA, "0")
    ingesta_pdf.verificar_contenido(ruta, 0)


def test_pdf_legitimo_sigue_igual_y_su_trabajo_es_minimo(tmp_path):
    ruta = gen.crear_pdf_legitimo(tmp_path)
    paginas = list(ingesta.iterar_paginas(ruta))
    assert paginas[0].texto_nativo and "legitimo" in paginas[0].texto_nativo
    trabajo, acumulado = ingesta_pdf._medidas_documento(ruta, 0).contenido[0]
    assert 0 < trabajo < 1024 and acumulado == trabajo


def test_lectura_de_env_del_presupuesto(monkeypatch):
    monkeypatch.delenv(limites.VAR_MAX_CONTENIDO_PAGINA, raising=False)
    monkeypatch.delenv(limites.VAR_MAX_RAZON_CONTENIDO, raising=False)
    assert limites.max_contenido_pagina() == 32 << 20 and limites.max_razon_contenido() == 100
    assert limites.tope_contenido_documento(1000) == 32 << 20                # piso: una página
    assert limites.tope_contenido_documento(10 << 20) == 1000 << 20
    monkeypatch.setenv(limites.VAR_MAX_RAZON_CONTENIDO, "-3")                # errata: default
    assert limites.max_razon_contenido() == 100


# ---------------------------------------------------- decodificadores del medidor

def _lzw_codificar(datos: bytes) -> bytes:
    """Codificador LZW de PDF (9-12 bits, cambio temprano) solo para la prueba."""
    tabla = {bytes([i]): i for i in range(256)}
    siguiente, ancho, bits, acumulado, salida = 258, 9, 0, 0, bytearray()

    def emitir(codigo):
        nonlocal bits, acumulado
        acumulado = (acumulado << ancho) | codigo
        bits += ancho
        while bits >= 8:
            bits -= 8
            salida.append((acumulado >> bits) & 0xFF)
    emitir(256)
    w = b""
    for c in datos:
        wc = w + bytes([c])
        if wc in tabla:
            w = wc
            continue
        emitir(tabla[w])
        if siguiente < 4096:
            tabla[wc] = siguiente
            siguiente += 1
            if siguiente + 1 > (1 << ancho) and ancho < 12:
                ancho += 1
        w = bytes([c])
    emitir(tabla[w])
    emitir(257)
    if bits:
        salida.append((acumulado << (8 - bits)) & 0xFF)
    return bytes(salida)


def test_decodificadores_del_medidor():
    texto = (b"q 1 0 0 1 10 10 cm /F1 12 Tf (202600000926) Tj Q\n" * 300)
    assert presupuesto._inflar(zlib.compress(zlib.compress(texto)), 1 << 20) != texto  # una capa por vez
    assert presupuesto._inflar(zlib.compress(texto), 1 << 20) == texto
    with pytest.raises(presupuesto.Excede):
        presupuesto._inflar(zlib.compress(texto), 100)
    assert presupuesto._ascii_hex(texto.hex().encode() + b">") == texto
    import base64
    assert presupuesto._ascii85(base64.a85encode(texto) + b"~>", 1 << 20) == texto
    rl = bytearray()
    for i in range(0, len(texto), 100):
        trozo = texto[i:i + 100]
        rl += bytes([len(trozo) - 1]) + trozo
    rl += bytes([256 - 99, 0x41, 128])
    assert presupuesto._run_length(bytes(rl), 1 << 20) == texto + b"A" * 100
    assert presupuesto._lzw(_lzw_codificar(texto), 1 << 20) == texto
    with pytest.raises(presupuesto.Excede):
        presupuesto._lzw(_lzw_codificar(texto), 1000)


def test_medidor_cuenta_cada_invocacion_y_no_cuelga_con_ciclos():
    import pikepdf
    pdf = pikepdf.new()
    pdf.add_blank_page()
    forma = pdf.make_stream(b"0 0 m 1 1 l S\n", Type=pikepdf.Name.XObject,
                            Subtype=pikepdf.Name.Form, BBox=[0, 0, 1, 1])
    forma.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(F=forma))   # se invoca a sí misma
    forma.write(b"/F Do 0 0 m 1 1 l S\n")
    pagina = pdf.pages[0].obj
    pagina.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(F=forma))
    pagina.Contents = pdf.make_stream(b"/F Do\n/F%comentario\nDo\n")
    trabajo = presupuesto.Medidor(1 << 30).pagina(pagina, pagina.Resources)
    # la forma: 20 bytes + su autoinvocación (que pdfium corta) con el costo fijo
    forma_sola = 20 + presupuesto.COSTO_INVOCACION
    assert trabajo == (len(b"/F Do\n/F%comentario\nDo\n")
                       + 2 * (forma_sola + presupuesto.COSTO_INVOCACION))


def _trabajo_pagina0(ruta, tope=1 << 30):
    """Trabajo que mide el ``Medidor`` para la página 0 de ``ruta`` (contexto aislado)."""
    import pikepdf

    from legereocr.ingesta.pdf import _recursos_heredados
    with pikepdf.open(str(ruta)) as pdf:
        obj = pdf.pages[0].obj
        try:
            return presupuesto.Medidor(tope).pagina(obj, _recursos_heredados(obj))
        except presupuesto.Excede:
            return None            # None = pasó del tope (se rechazaría)


# --- A2 re-ataque: bomba escondida tras la HERENCIA de recursos de un Form XObject ---
def test_medidor_cuenta_la_bomba_heredada_y_no_la_esconde_el_memo(tmp_path):
    """Una forma sin /Resources barata bajo P1 y bomba bajo P2: el memo NO debe esconder P2.

    Falla antes del arreglo: ``X`` se memoizaba por objeto y su costo bajo P1 (trivial) se
    reusaba para P2, dando un trabajo plano muy por debajo del tope.
    """
    ruta = gen.crear_pdf_formas_heredadas(tmp_path, niveles=4, invocaciones=100)
    assert ruta.stat().st_size < 4000
    t0 = time.perf_counter()
    trabajo = _trabajo_pagina0(ruta, tope=presupuesto._TROZO)      # tope 1 MiB
    assert time.perf_counter() - t0 < TOPE_SEGUNDOS                # la medición es rápida
    assert trabajo is None, f"la bomba heredada midió solo {trabajo} (el memo la escondió)"
    # con tope enorme el trabajo real supera de lejos el 1 MiB: la bomba SÍ se cuenta
    assert _trabajo_pagina0(ruta, tope=1 << 30) > (1 << 20)


def test_bomba_heredada_se_rechaza_en_la_ingesta(tmp_path, sin_cargar_paginas):
    """End-to-end: la ingesta rechaza la bomba heredada ANTES de que pdfium abra la página."""
    ruta = gen.crear_pdf_formas_heredadas(tmp_path, niveles=4, invocaciones=100)
    t0 = time.perf_counter()
    exc = _error_de_pagina(list(ingesta.iterar_paginas(ruta))[0])
    assert isinstance(exc, SeguridadError) and "contenido" in str(exc), exc
    assert time.perf_counter() - t0 < TOPE_SEGUNDOS
    assert sin_cargar_paginas == []


def test_forma_heredada_legitima_no_se_rechaza(tmp_path):
    """Control de uso legítimo: la misma herencia sin bomba se procesa (no se rechaza ni se pierde)."""
    ruta = gen.crear_pdf_forma_heredada_legitima(tmp_path)
    paginas = list(ingesta.iterar_paginas(ruta))
    assert _error_de_pagina(paginas[0]) is None
    assert paginas[0].imagen.shape[0] > 0
    # el trabajo medido es pequeño y finito (las dos invocaciones de X cuentan, sin bomba)
    assert 0 < _trabajo_pagina0(ruta) < (1 << 20)


def test_memo_por_contexto_es_estable_entre_invocaciones(tmp_path):
    """La clave de contexto no depende del ``id()`` de un envoltorio de pikepdf (se reutiliza tras GC).

    Dos invocadores con recursos DISTINTOS deben dar dos claves distintas de forma reproducible,
    da igual el estado del recolector: se mide dos veces el mismo PDF y el trabajo coincide.
    """
    import gc
    ruta = gen.crear_pdf_formas_heredadas(tmp_path, niveles=3, invocaciones=10)
    valores = []
    for _ in range(3):
        gc.collect()
        valores.append(_trabajo_pagina0(ruta, tope=1 << 30))
    assert len(set(valores)) == 1 and valores[0] > 0, valores


def test_grafo_de_formas_patologico_se_corta(tmp_path, monkeypatch):
    """Un grafo con demasiadas evaluaciones distintas (forma×contexto) se rechaza sin colgarse."""
    monkeypatch.setattr(presupuesto, "_MAX_EVALUACIONES", 50)
    ruta = gen.crear_pdf_formas_heredadas(tmp_path, niveles=80, invocaciones=2)
    t0 = time.perf_counter()
    trabajo = _trabajo_pagina0(ruta, tope=1 << 30)
    assert time.perf_counter() - t0 < TOPE_SEGUNDOS
    assert trabajo is None            # Excede por el tope de evaluaciones


# ======================= 3. CAMINOS A PDFIUM FUERA DE LA INGESTA =======================

def test_figuras_doc_pasa_por_el_presupuesto(tmp_path, sin_cargar_paginas):
    from legereocr.salidas import figuras_doc
    ruta = gen.crear_pdf_formas_anidadas(tmp_path)
    for llamar in (lambda: figuras_doc._render_pdf((ruta, 0), 200),
                   lambda: figuras_doc._objetos_imagen_pdf((ruta, 0), 200),
                   lambda: figuras_doc._recorte_nitido((ruta, 0), (0, 0, 50, 50), 1.0, 72.0, 0.0)):
        with pytest.raises(SeguridadError):
            llamar()
    assert sin_cargar_paginas == []


def test_figuras_doc_legitimo_sigue_igual(tmp_path):
    from legereocr.salidas import figuras_doc
    ruta = gen.crear_pdf_legitimo(tmp_path)
    assert figuras_doc._render_pdf((ruta, 0), 306).shape[:2] == (396, 306)
    objetos, esc, tamano = figuras_doc._objetos_imagen_pdf((ruta, 0), 306)
    assert objetos == [] and tamano == (612.0, 792.0)


def test_figuras_doc_cuenta_imagenes_que_pdfium_no_lista(tmp_path, monkeypatch):
    from legereocr.salidas import figuras_doc
    ruta = gen.crear_pdf_muchas_imagenes(tmp_path, cantidad=3, lado=1000)
    monkeypatch.setenv(limites.VAR_MAX_PIXELES_PAGINA, "2000000")      # 3 Mpx > 2 Mpx
    with pytest.raises(SeguridadError):
        figuras_doc._render_pdf((ruta, 0), 200)


def test_anonimizacion_pasa_por_el_presupuesto(tmp_path, sin_cargar_paginas):
    from legereocr import anonimizar
    ruta = gen.crear_pdf_formas_anidadas(tmp_path)
    with contextlib.ExitStack() as pila:
        with pytest.raises(SeguridadError):
            anonimizar._Renderizador(ruta, None, None, pila).tamano_pt(0)
    with pytest.raises(SeguridadError):
        anonimizar.verificar_cobertura(ruta, ["202600000926"], [(0, 0, 200.0, 200.0)], [[]])
    assert sin_cargar_paginas == []


def test_servicio_abre_el_pdf_como_la_ingesta(tmp_path):
    from legereocr.servicio import trabajador
    assert trabajador.verificar_entrada(gen.crear_pdf_legitimo(tmp_path), None, None) == 1
    with pytest.raises(trabajador.EntradaRechazada) as exc:
        trabajador.verificar_entrada(gen.crear_pdf_cifrado_sin_pass(tmp_path), None, None)
    assert exc.value.codigo == "pdf_cifrado"


# ======================= 4. CONCURRENCIA DE LAS CACHÉS DE MEDIDAS =======================

def test_medidas_se_consultan_con_el_candado_de_pdfium(tmp_path, monkeypatch):
    """Las cachés de medidas son globales: se consultan con ``_BLOQUEO_PDFIUM`` aunque quien
    llama (p. ej. ``_Renderizador._abrir`` de la anonimización) no lo haya tomado."""
    ruta = gen.crear_pdf_legitimo(tmp_path)
    original = ingesta_pdf._medidas_documento
    vistos = []

    def espia(*args, **kwargs):
        vistos.append(ingesta_pdf._BLOQUEO_PDFIUM._is_owned())
        return original(*args, **kwargs)

    monkeypatch.setattr(ingesta_pdf, "_medidas_documento", espia)
    ingesta_pdf.verificar_contenido(ruta, 0)
    ingesta_pdf._pixeles_fuera_de_pdfium(ruta, 0)
    assert vistos == [True, True]


def test_hilos_con_mas_documentos_que_la_cache_no_chocan(tmp_path):
    """Carrera evitada: un hilo desaloja (``popitem``) la clave que otro iba a mover al final
    (``move_to_end``) de la caché LRU. Con el candado, 8 hilos y 3x más documentos que la caché
    terminan sin excepciones y con la misma medida que en serie."""
    import threading

    rutas = []
    for k in range(3 * ingesta_pdf._DOCS_MEDIDOS_MAX):
        d = tmp_path / f"d{k}"
        d.mkdir()
        rutas.append(gen.crear_pdf_legitimo(d))
    esperado = ingesta_pdf._medidas_documento(rutas[0], 0).contenido[0][0]
    errores, barrera = [], threading.Barrier(8)

    def trabajar(semilla):
        barrera.wait()
        try:
            for i in range(60):
                ruta = rutas[(semilla * 7 + i) % len(rutas)]
                ingesta_pdf.verificar_contenido(ruta, 0)
                ingesta_pdf._pixeles_fuera_de_pdfium(ruta, 0)
        except Exception as exc:  # noqa: BLE001 - la prueba las cuenta
            errores.append(repr(exc))

    hilos = [threading.Thread(target=trabajar, args=(s,)) for s in range(8)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join(120)
    assert not errores
    assert len(ingesta_pdf._MEDIDAS_FUERA_DE_PDFIUM) <= ingesta_pdf._DOCS_MEDIDOS_MAX
    assert ingesta_pdf._medidas_documento(rutas[0], 0).contenido[0][0] == esperado

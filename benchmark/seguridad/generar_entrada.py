"""Generador de archivos de ENTRADA HOSTIL sintéticos (auditoría defensiva, Vector 1).

El OCR es un servicio expuesto: procesa documentos de terceros (entrada NO
confiable) a través de parsers en C (PDFium, Pillow, OpenCV) con historial de
CVEs. Este script fabrica una batería de archivos de tortura SINTÉTICOS para
verificar que las defensas de ``legereocr.ingesta`` + ``legereocr.limites``
contienen el daño: una bomba se rechaza con excepción tipada ANTES de reventar
la RAM, un multipágina abusivo no se materializa, y cada PDF malformado degrada
a ``IngestaError`` sin crash ni cuelgue.

PRIVACIDAD: todo es sintético (numpy/pikepdf/struct). Ningún documento real.
Los artefactos se escriben en ``benchmark/seguridad/_torturas/`` (gitignorado).

Uso directo (inspección manual)::

    .venv\\Scripts\\python.exe benchmark\\seguridad\\generar_entrada.py

Las funciones ``crear_*`` son reutilizables desde ``tests/test_seguridad_entrada.py``
(reciben un directorio destino y devuelven la ruta del archivo creado), así que
la batería del test y la inspección manual generan EXACTAMENTE los mismos bytes.
"""

from __future__ import annotations

import io
import struct
import zlib
from pathlib import Path

import numpy as np
import pikepdf
from PIL import Image

# Carpeta de artefactos (gitignorada por benchmark/seguridad/*).
DIR_TORTURAS = Path(__file__).resolve().parent / "_torturas"


# ----------------------------------------------------------- bombas de imagen

def _png_con_dimensiones(ancho: int, alto: int) -> bytes:
    """PNG VÁLIDO en cabecera que DECLARA ``ancho×alto`` con un IDAT mínimo.

    El IHDR lleva las dimensiones gigantes; el IDAT es una fila comprimida (no
    cubre toda la imagen, pero ``Image.open`` solo necesita el IHDR para
    exponer ``.size`` — exactamente el vector de la bomba: archivo de ~140 B
    que el decodificador querría expandir a miles de millones de píxeles).
    """
    firma = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", ancho, alto, 8, 0, 0, 0, 0)  # 8-bit gris

    def chunk(tipo: bytes, datos: bytes) -> bytes:
        cuerpo = tipo + datos
        return (struct.pack(">I", len(datos)) + cuerpo
                + struct.pack(">I", zlib.crc32(cuerpo) & 0xFFFFFFFF))

    idat = zlib.compress(b"\x00" * (ancho + 1))
    return (firma + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat)
            + chunk(b"IEND", b""))


def crear_bomba_png_cabecera(destino: Path, ancho: int = 60000,
                             alto: int = 60000) -> Path:
    """Bomba de descompresión: PNG diminuto que declara 60000×60000 (3.6 Gpx).

    Decodificada a BGR serían ~10.8 GB → OOM. La defensa debe rechazarla por la
    CABECERA, sin asignar la matriz.
    """
    ruta = destino / "bomba_cabecera.png"
    ruta.write_bytes(_png_con_dimensiones(ancho, alto))
    return ruta


def crear_bomba_png_solida(destino: Path, ancho: int = 16000,
                           alto: int = 16000) -> Path:
    """Bomba REAL y plenamente decodificable: PNG sólido 16000×16000 (256 Mpx).

    A diferencia de la de cabecera forjada, este PNG sí decodifica entero (256
    Mpx × 3 = 768 MB) — comprime a pocos MB por ser de un solo color. Verifica
    que el rechazo ocurre ANTES de pagar esa asignación, no después.
    """
    ruta = destino / "bomba_solida.png"
    buf = io.BytesIO()
    Image.fromarray(np.zeros((alto, ancho), dtype=np.uint8), "L").save(
        buf, format="PNG", compress_level=1)
    ruta.write_bytes(buf.getvalue())
    return ruta


def crear_bomba_tiff_solido(destino: Path, ancho: int = 14000,
                            alto: int = 14000) -> Path:
    """Bomba TIFF (camino frame 0 = cv2; y cabecera por PIL): 14000×14000 (196 Mpx)."""
    ruta = destino / "bomba.tiff"
    buf = io.BytesIO()
    Image.fromarray(np.zeros((alto, ancho), dtype=np.uint8), "L").save(
        buf, format="TIFF", compression="tiff_lzw")
    ruta.write_bytes(buf.getvalue())
    return ruta


# --------------------------------------------------- multipágina/multiframe abusivo

def _tiff_multi_ifd(n_frames: int) -> bytes:
    """TIFF little-endian que DECLARA ``n_frames`` IFDs de 1×1 (a mano, instantáneo).

    ``Image.save(save_all=...)`` de Pillow escribe cada IFD muy despacio (~40 s
    para 8000): se construye la cadena de IFDs a mano (cada uno con sus 6
    entradas mínimas y el offset al siguiente). El resultado es un TIFF cuyo
    ``n_frames`` Pillow lee como ``n_frames`` reales — el vector del multipágina
    abusivo — en milisegundos y pocos cientos de KB. No es para decodificar
    (la defensa rechaza antes), es para que el CONTEO de cabeceras sea enorme.
    """
    n_entradas = 6
    ifd_size = 2 + n_entradas * 12 + 4
    ifds_inicio = 8
    pixeles_inicio = ifds_inicio + n_frames * ifd_size
    salida = bytearray(b"II" + struct.pack("<HI", 42, ifds_inicio))  # 1er IFD en 8

    def entrada(tag: int, typ: int, cuenta: int, valor: int) -> bytes:
        return struct.pack("<HHII", tag, typ, cuenta, valor)

    for i in range(n_frames):
        este = ifds_inicio + i * ifd_size
        siguiente = (este + ifd_size) if i < n_frames - 1 else 0
        px = pixeles_inicio + i
        ifd = struct.pack("<H", n_entradas)
        ifd += entrada(256, 3, 1, 1)     # ImageWidth = 1
        ifd += entrada(257, 3, 1, 1)     # ImageLength = 1
        ifd += entrada(258, 3, 1, 8)     # BitsPerSample = 8
        ifd += entrada(259, 3, 1, 1)     # Compression = none
        ifd += entrada(262, 3, 1, 1)     # Photometric = BlackIsZero
        ifd += entrada(273, 4, 1, px)    # StripOffsets -> 1 byte de píxel
        ifd += struct.pack("<I", siguiente)
        salida += ifd
    salida += bytes([128]) * n_frames    # un byte de píxel por frame
    return bytes(salida)


def crear_tiff_muchos_frames(destino: Path, n_frames: int = 6000) -> Path:
    """TIFF que declara MILES de frames (multipágina abusivo): rechazo por conteo.

    Materializar todo en RAM sería el ataque; la ingesta es perezosa y el tope
    de páginas debe rechazarlo por el conteo de IFDs ANTES de iterar. 6000 > el
    default de 5000 frames.
    """
    ruta = destino / "muchos_frames.tiff"
    ruta.write_bytes(_tiff_multi_ifd(n_frames))
    return ruta


# -------------------------------------------------------------- batería de PDF

def crear_pdf_cero_bytes(destino: Path) -> Path:
    ruta = destino / "cero_bytes.pdf"
    ruta.write_bytes(b"")
    return ruta


def crear_pdf_truncado(destino: Path) -> Path:
    """Cabecera PDF válida cortada a la mitad de un objeto."""
    ruta = destino / "truncado.pdf"
    ruta.write_bytes(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<< /Type /Catalog "
                     b"/Pages 2 0 R >>\nendo")
    return ruta


def crear_pdf_no_es_pdf(destino: Path) -> Path:
    """Extensión .pdf pero contenido de otro formato (cabecera GIF)."""
    ruta = destino / "no_es_pdf.pdf"
    ruta.write_bytes(b"GIF89a" + b"\x00" * 256)
    return ruta


def crear_pdf_xref_roto(destino: Path) -> Path:
    """``startxref`` apunta a un offset inexistente y faltan objetos."""
    ruta = destino / "xref_roto.pdf"
    ruta.write_bytes(b"%PDF-1.4\n1 0 obj<</Type/Catalog>>endobj\n"
                     b"startxref\n999999\n%%EOF")
    return ruta


def crear_pdf_recursivo(destino: Path) -> Path:
    """Diccionario de objetos con referencia CÍCLICA (Pages -> Kid -> Pages).

    Un parser ingenuo que siga referencias sin marcar visitados entraría en
    bucle infinito. pdfium debe degradarlo a error/documento sin páginas
    útiles, jamás colgar.
    """
    ruta = destino / "recursivo.pdf"
    cuerpo = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [2 0 R] /Count 1 /Parent 2 0 R >>\nendobj\n"
        b"trailer\n<< /Root 1 0 R >>\n%%EOF\n"
    )
    ruta.write_bytes(cuerpo)
    return ruta


def crear_pdf_profundamente_anidado(destino: Path, profundidad: int = 5000) -> Path:
    """Arrays profundamente anidados ``[[[...]]]``: estrés del parser recursivo.

    Un descenso recursivo sin límite podría desbordar la pila (segfault). Debe
    degradar a error tipado, no tumbar el proceso.
    """
    ruta = destino / "anidado.pdf"
    relleno = b"[" * profundidad + b"]" * profundidad
    cuerpo = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox " + relleno
        + b" >>\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF\n"
    )
    ruta.write_bytes(cuerpo)
    return ruta


def crear_pdf_cifrado_sin_pass(destino: Path,
                               password: str = "clave-secreta-vector1") -> Path:
    """PDF cifrado (AES) cuyo password NO se conoce al abrir: debe pedir clave.

    Verifica que un cifrado se distingue de un corrupto (``PdfCifradoError``),
    no que se descifre. El contenido es sintético (sin datos reales).
    """
    ruta = destino / "cifrado.pdf"
    with pikepdf.new() as doc:
        doc.add_blank_page(page_size=(612, 792))
        doc.save(ruta, encryption=pikepdf.Encryption(user=password,
                                                      owner=password))
    return ruta


# ------------------------------------------------------------ archivo legítimo

def crear_imagen_legitima(destino: Path) -> Path:
    """Escaneo sintético legítimo (800×600, texto): el uso normal NO debe romperse."""
    ruta = destino / "legitimo.png"
    arr = np.full((600, 800), 245, dtype=np.uint8)
    arr[100:120, 50:750] = 20
    arr[300:320, 50:500] = 20
    Image.fromarray(arr, "L").save(ruta, format="PNG")
    return ruta


def crear_pdf_legitimo(destino: Path) -> Path:
    """PDF nativo legítimo de 1 página con texto: control de no-regresión."""
    ruta = destino / "legitimo.pdf"
    with pikepdf.new() as doc:
        doc.add_blank_page(page_size=(612, 792))
        pagina = doc.pages[0]
        fuente = doc.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
            BaseFont=pikepdf.Name.Helvetica,
            Encoding=pikepdf.Name.WinAnsiEncoding))
        pagina.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=fuente))
        texto = ("Documento de prueba legitimo numero 202600000926 para la "
                 "auditoria defensiva del vector de entrada hostil.")
        contenido = (b"BT /F1 12 Tf 72 700 Td (" + texto.encode("cp1252")
                     + b") Tj ET\n")
        pagina.Contents = doc.make_indirect(pikepdf.Stream(doc, contenido))
        doc.save(ruta)
    return ruta


def _pdf_con_imagenes(destino: Path, nombre: str, imagenes: list[bytes]) -> Path:
    """PDF de una página 200x200 pt que dibuja cada XObject imagen dado.

    Cada elemento de ``imagenes`` es el objeto completo (diccionario + stream)
    ya serializado sin número de objeto; se numeran desde el 5. Sin xref: pdfium
    reconstruye la tabla (misma ruta que los PDF de campo mal cerrados).
    """
    n = len(imagenes)
    ids = [5 + i for i in range(n)]
    recursos = b" ".join(b"/Im%d %d 0 R" % (i, o) for i, o in enumerate(ids))
    contenido = b"".join(b"q 100 0 0 100 10 10 cm /Im%d Do Q\n" % i for i in range(n))
    partes = [
        b"%PDF-1.4\n",
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
        b"/Resources << /XObject << " + recursos + b" >> >> /Contents 4 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Length %d >>\nstream\n" % len(contenido) + contenido
        + b"endstream\nendobj\n",
    ]
    for o, cuerpo in zip(ids, imagenes):
        partes.append(b"%d 0 obj\n" % o + cuerpo + b"\nendobj\n")
    partes.append(b"trailer\n<< /Root 1 0 R /Size %d >>\n%%%%EOF\n" % (5 + n))
    ruta = destino / nombre
    ruta.write_bytes(b"".join(partes))
    return ruta


def _imagen_xobject(ancho: int, alto: int, datos: bytes, flate: bool) -> bytes:
    cab = (b"<< /Type /XObject /Subtype /Image /Width %d /Height %d "
           b"/ColorSpace /DeviceGray /BitsPerComponent 8 " % (ancho, alto))
    if flate:
        cab += b"/Filter /FlateDecode "
    return cab + b"/Length %d >>\nstream\n" % len(datos) + datos + b"\nendstream"


def _flate_de_ceros(n_bytes: int) -> bytes:
    """Flate de ``n_bytes`` ceros sin materializarlos (relación ~1000:1)."""
    comp = zlib.compressobj(9)
    bloque = bytes(1 << 20)
    salida = []
    restante = n_bytes
    while restante > 0:
        paso = min(restante, len(bloque))
        salida.append(comp.compress(bloque[:paso]))
        restante -= paso
    salida.append(comp.flush())
    return b"".join(salida)


def crear_pdf_imagen_declarada_enorme(destino: Path) -> Path:
    """PDF que DECLARA una imagen de 60000x60000 (3.6 Gpx) con un stream de 16 bytes."""
    img = _imagen_xobject(60000, 60000, bytes(16), flate=False)
    return _pdf_con_imagenes(destino, "pdf_imagen_declarada.pdf", [img])


def crear_pdf_imagen_flate_expandida(destino: Path, ancho: int = 40000,
                                     alto: int = 40000) -> Path:
    """PDF con una imagen gris 40000x40000 en flate: ~1.6 GB al expandir, ~1.6 MB en disco."""
    img = _imagen_xobject(ancho, alto, _flate_de_ceros(ancho * alto), flate=True)
    return _pdf_con_imagenes(destino, "pdf_imagen_flate.pdf", [img])


def crear_pdf_muchas_imagenes(destino: Path, cantidad: int = 300,
                              lado: int = 4000) -> Path:
    """PDF con ``cantidad`` imágenes medianas (16 Mpx c/u, flate) en una página."""
    img = _imagen_xobject(lado, lado, _flate_de_ceros(lado * lado), flate=True)
    return _pdf_con_imagenes(destino, "pdf_muchas_imagenes.pdf", [img] * cantidad)


# ------------------------------------- A2: formatos que Pillow no mide (oct-2026)

def crear_hdr_disfrazado(destino: Path, ancho: int = 200, alto: int = 150) -> Path:
    """Radiance HDR con extensión ``.png``: OpenCV lo decodifica por contenido y Pillow no lo mide."""
    ruta = destino / "hdr_disfrazado.png"
    cabecera = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n" % (alto, ancho)
    ruta.write_bytes(cabecera + bytes([128, 128, 128, 128]) * (ancho * alto))
    return ruta


def crear_jp2_cabeceras_distintas(destino: Path) -> Path:
    """JPEG 2000 con extensión ``.png`` cuya caja ``ihdr`` dice 10x10 y su SIZ 1200x1000."""
    buf = io.BytesIO()
    Image.new("L", (1200, 1000), 200).save(buf, "JPEG2000")
    datos = bytearray(buf.getvalue())
    i = datos.find(b"ihdr")
    datos[i + 4:i + 12] = struct.pack(">II", 10, 10)
    ruta = destino / "jp2_disfrazado.png"
    ruta.write_bytes(bytes(datos))
    return ruta


# ------------------------------- A2: contenido de página que cuesta CPU o RAM

def _pdf_crudo(destino: Path, nombre: str, objetos: list[bytes], n_paginas: int = 1,
               contenido: int = 4, recursos: bytes = b"") -> Path:
    """PDF sin xref de ``n_paginas`` que comparten el objeto de contenido ``contenido``.

    ``objetos`` son los cuerpos serializados desde el objeto 4; las páginas van después.
    """
    primera = 4 + len(objetos)
    kids = b" ".join(b"%d 0 R" % (primera + k) for k in range(n_paginas))
    partes = [b"%PDF-1.4\n",
              b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
              b"2 0 obj\n<< /Type /Pages /Kids [" + kids + b"] /Count %d >>\nendobj\n" % n_paginas,
              b"3 0 obj\n<< >>\nendobj\n"]
    for k, cuerpo in enumerate(objetos):
        partes.append(b"%d 0 obj\n" % (4 + k) + cuerpo + b"\nendobj\n")
    for k in range(n_paginas):
        partes.append(b"%d 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
                      b"/Resources << " % (primera + k) + recursos
                      + b" >> /Contents %d 0 R >>\nendobj\n" % contenido)
    partes.append(b"trailer\n<< /Root 1 0 R /Size %d >>\n%%%%EOF\n" % (primera + n_paginas))
    ruta = destino / nombre
    ruta.write_bytes(b"".join(partes))
    return ruta


def _flujo(datos: bytes, extra: bytes = b"") -> bytes:
    return b"<< /Length %d " % len(datos) + extra + b">>\nstream\n" + datos + b"\nendstream"


def contenido_comentarios(n_bytes: int) -> bytes:
    """Operadores que pdfium recorre (comentarios y un trazo): barato de dibujar, igual de grande."""
    linea = b"% relleno del flujo de contenido sintetico 202600000926\n"
    return b"0 0 m 10 10 l S\n" + linea * max(1, n_bytes // len(linea))


def crear_pdf_contenido_anidado(destino: Path, n_mb: int = 48, capas: int = 2,
                                nombre: str = "pdf_contenido_anidado.pdf") -> Path:
    """Flujo de contenido ``[/FlateDecode]×capas`` que declara ``n_mb`` MB en ~1-2 KB."""
    datos = (b"0 0 m 1 1 l S\n" * ((n_mb << 20) // 14))
    for _ in range(capas):
        datos = zlib.compress(datos, 9)
    filtro = b"/Filter [" + b" ".join([b"/FlateDecode"] * capas) + b"] "
    return _pdf_crudo(destino, nombre, [_flujo(datos, filtro)])


def crear_pdf_contenido_compartido(destino: Path, n_paginas: int = 10,
                                   n_bytes: int = 900 * 1024) -> Path:
    """``n_paginas`` páginas que comparten UN flujo de ``n_bytes`` descomprimidos (pocos KB)."""
    datos = zlib.compress(contenido_comentarios(n_bytes), 9)
    return _pdf_crudo(destino, "pdf_contenido_compartido.pdf",
                      [_flujo(datos, b"/Filter /FlateDecode ")], n_paginas=n_paginas)


def _predictor_sub(datos: bytes, columnas: int) -> bytes:
    """Codifica con el predictor PNG «Sub» (filas de ``columnas`` bytes): oculta el texto."""
    salida = bytearray()
    for i in range(0, len(datos), columnas):
        fila = datos[i:i + columnas].ljust(columnas, b" ")
        salida.append(1)
        salida += bytes((fila[k] - (fila[k - 1] if k else 0)) & 0xFF for k in range(columnas))
    return bytes(salida)


def crear_pdf_formas_anidadas(destino: Path, niveles: int = 3, invocaciones: int = 100,
                              predictor: bool = False) -> Path:
    """«Billion laughs» de Form XObjects: cada nivel invoca ``invocaciones`` veces al anterior.

    pdfium analiza cada invocación al ABRIR la página: con 3 niveles de 100 (2.5 KB de
    archivo) pasó de 4 GB de RAM. ¡No abrir con pdfium sin el presupuesto de contenido!
    Con ``predictor`` el contenido de la página va con Flate + predictor PNG «Sub», que
    esconde los ``Do`` a quien busque texto sin deshacer el predictor.
    """
    objetos = [b""]                      # el 4 (contenido de la página) se llena al final
    hoja = b"0 0 m 1 1 l S\n"
    objetos.append(_flujo(hoja, b"/Type /XObject /Subtype /Form /BBox [0 0 10 10] "))
    for k in range(1, niveles):
        anterior = 5 + k - 1
        objetos.append(_flujo(b"/F Do\n" * invocaciones,
                              b"/Type /XObject /Subtype /Form /BBox [0 0 10 10] "
                              b"/Resources << /XObject << /F %d 0 R >> >> " % anterior))
    contenido = b"/F Do\n" * invocaciones
    if predictor:
        objetos[0] = _flujo(zlib.compress(_predictor_sub(contenido, 8)),
                            b"/Filter /FlateDecode /DecodeParms << /Predictor 11 /Columns 8 >> ")
    else:
        objetos[0] = _flujo(contenido)
    recursos = b"/XObject << /F %d 0 R >>" % (5 + niveles - 1)
    nombre = f"pdf_formas_{niveles}x{invocaciones}{'_predictor' if predictor else ''}.pdf"
    return _pdf_crudo(destino, nombre, objetos, recursos=recursos)


def _forma_pike(pdf, contenido: bytes, recursos=None):
    f = pdf.make_stream(contenido, Type=pikepdf.Name.XObject, Subtype=pikepdf.Name.Form,
                        BBox=[0, 0, 10, 10])
    if recursos is not None:
        f.Resources = recursos
    return f


def crear_pdf_formas_heredadas(destino: Path, niveles: int = 4, invocaciones: int = 100,
                               nombre: str = "pdf_formas_heredadas.pdf") -> Path:
    """Bomba de Form XObjects escondida tras la HERENCIA de recursos (A2 re-ataque).

    Una forma ``X`` SIN ``/Resources`` invoca ``/B Do``: pdfium resuelve ``/B`` contra los
    recursos del INVOCADOR. ``X`` se invoca desde ``P1`` (``/B`` = forma trivial) y desde ``P2``
    (``/B`` = cadena «billion laughs» de ``niveles``×``invocaciones``). Un medidor que memoice
    el costo de ``X`` solo por objeto mide ``X`` barata bajo ``P1`` y REUSA ese valor para ``P2``,
    sin contar nunca la bomba; pdfium sí la expande al abrir la página. El archivo queda en ~2 KB.
    """
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(200, 200))
    actual = _forma_pike(pdf, b"0 0 m 1 1 l S\n")                       # hoja
    for _ in range(niveles - 1):
        actual = _forma_pike(pdf, b"/F Do\n" * invocaciones,
                             pikepdf.Dictionary(XObject=pikepdf.Dictionary(F=actual)))
    bomba = actual
    tiny = _forma_pike(pdf, b"0 0 m 2 2 l S\n")
    x = _forma_pike(pdf, b"/B Do\n")                                    # sin /Resources
    p1 = _forma_pike(pdf, b"/X Do\n", pikepdf.Dictionary(XObject=pikepdf.Dictionary(X=x, B=tiny)))
    p2 = _forma_pike(pdf, b"/X Do\n", pikepdf.Dictionary(XObject=pikepdf.Dictionary(X=x, B=bomba)))
    pg = pdf.pages[0].obj
    pg.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(P1=p1, P2=p2))
    pg.Contents = pdf.make_stream(b"/P1 Do\n/P2 Do\n")
    ruta = destino / nombre
    pdf.save(ruta)
    return ruta


def crear_pdf_forma_heredada_legitima(destino: Path,
                                      nombre: str = "pdf_forma_heredada_ok.pdf") -> Path:
    """Control legítimo: una forma sin ``/Resources`` compartida por dos invocadores, barata en ambos.

    Mismo patrón de herencia que ``crear_pdf_formas_heredadas`` pero sin bomba: la medición por
    contexto NO debe rechazar esto ni descartar la página. ``/B`` resuelve a un trazo trivial en
    los dos invocadores.
    """
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(200, 200))
    b1 = _forma_pike(pdf, b"1 1 9 9 re S\n")
    b2 = _forma_pike(pdf, b"2 2 6 6 re f\n")
    x = _forma_pike(pdf, b"/B Do\n")                                    # sin /Resources
    p1 = _forma_pike(pdf, b"/X Do\n", pikepdf.Dictionary(XObject=pikepdf.Dictionary(X=x, B=b1)))
    p2 = _forma_pike(pdf, b"/X Do\n", pikepdf.Dictionary(XObject=pikepdf.Dictionary(X=x, B=b2)))
    pg = pdf.pages[0].obj
    pg.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(P1=p1, P2=p2))
    pg.Contents = pdf.make_stream(b"0 0 200 200 re S\n/P1 Do\n/P2 Do\n")
    ruta = destino / nombre
    pdf.save(ruta)
    return ruta


def crear_pdf_contenido_anidado_cifrado(destino: Path, n_mb: int = 40,
                                        password: str = "clave-202600000926") -> Path:
    """Flujo de ``n_mb`` MB (Flate, ~40 KB) en un PDF cifrado AES-256: QPDF entrega sus bytes cifrados."""
    ruta = destino / "pdf_contenido_anidado_cifrado.pdf"
    with pikepdf.new() as doc:
        doc.add_blank_page(page_size=(200, 200))
        doc.pages[0].Contents = doc.make_indirect(pikepdf.Stream(doc, contenido_comentarios(n_mb << 20)))
        doc.save(ruta, encryption=pikepdf.Encryption(user=password, owner=password + "-o", R=6))
    return ruta


# ------------------------------------------------------------------ orquestación

def generar_todo(destino: Path | None = None) -> dict[str, Path]:
    """Genera la batería completa y devuelve ``{nombre: ruta}``."""
    destino = Path(destino) if destino is not None else DIR_TORTURAS
    destino.mkdir(parents=True, exist_ok=True)
    return {
        "bomba_cabecera": crear_bomba_png_cabecera(destino),
        "bomba_solida": crear_bomba_png_solida(destino),
        "bomba_tiff": crear_bomba_tiff_solido(destino),
        "muchos_frames": crear_tiff_muchos_frames(destino),
        "pdf_cero": crear_pdf_cero_bytes(destino),
        "pdf_truncado": crear_pdf_truncado(destino),
        "pdf_no_es_pdf": crear_pdf_no_es_pdf(destino),
        "pdf_xref_roto": crear_pdf_xref_roto(destino),
        "pdf_recursivo": crear_pdf_recursivo(destino),
        "pdf_anidado": crear_pdf_profundamente_anidado(destino),
        "pdf_cifrado": crear_pdf_cifrado_sin_pass(destino),
        "pdf_imagen_declarada": crear_pdf_imagen_declarada_enorme(destino),
        "pdf_imagen_flate": crear_pdf_imagen_flate_expandida(destino),
        "pdf_muchas_imagenes": crear_pdf_muchas_imagenes(destino),
        "hdr_disfrazado": crear_hdr_disfrazado(destino),
        "jp2_disfrazado": crear_jp2_cabeceras_distintas(destino),
        "pdf_contenido_anidado": crear_pdf_contenido_anidado(destino),
        "pdf_contenido_compartido": crear_pdf_contenido_compartido(destino),
        "pdf_formas_anidadas": crear_pdf_formas_anidadas(destino),
        "pdf_formas_predictor": crear_pdf_formas_anidadas(destino, predictor=True),
        "pdf_formas_heredadas": crear_pdf_formas_heredadas(destino),
        "pdf_forma_heredada_ok": crear_pdf_forma_heredada_legitima(destino),
        "pdf_contenido_cifrado": crear_pdf_contenido_anidado_cifrado(destino),
        "imagen_legitima": crear_imagen_legitima(destino),
        "pdf_legitimo": crear_pdf_legitimo(destino),
    }


if __name__ == "__main__":
    creados = generar_todo()
    print(f"Batería de entrada hostil generada en {DIR_TORTURAS}:")
    for nombre, ruta in creados.items():
        print(f"  {nombre:18s} {ruta.stat().st_size:>10d} B  {ruta.name}")

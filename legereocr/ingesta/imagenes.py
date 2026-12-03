"""Lectura de imágenes sueltas (JPG/PNG/TIF/BMP) como matrices BGR.

Particularidades de Windows cubiertas aquí:
- ``cv2.imread`` falla con rutas unicode (acentos, eñes): se lee el archivo con
  ``np.fromfile`` y se decodifica en memoria con ``cv2.imdecode``.
- La rotación EXIF se aplica manualmente (decodificando con
  ``IMREAD_IGNORE_ORIENTATION``) para que el resultado no dependa de la versión
  ni del build de OpenCV, y funcione también con el chunk eXIf de PNG.

TIFF multipágina: ``contar_frames`` lee el número de frames de las cabeceras
IFD (sin decodificar píxeles) y ``leer_frame_y_dpi`` decodifica un frame
concreto — el frame 0 por el camino cv2 habitual y los siguientes vía PIL
(``seek``), porque ``cv2.imdecode`` solo entrega el primero.

Tope de MPx de la imagen de TRABAJO (espejo del render adaptativo de PDF):
una JPG de 38 MPx sin tope dispara la RAM a ~1.9 GB y multiplica el tiempo de
OCR sin ganar texto (RESULTADOS-v0.1 §3). ``escala_de_carga`` decide el factor
de reducción y el DPI de trabajo entero, y ``reescalar`` lo aplica con
``INTER_AREA``; el tope se configura con ``LEGERE_MAX_LADO_IMG`` (0 = sin tope).

Guardia de BOMBA de descompresión (entrada hostil): un PNG/TIFF de pocos bytes
puede declarar dimensiones gigantes (60000×60000 = 3.6 Gpx → 10.8 GB al
decodificar a BGR → OOM). Ni ``cv2.imdecode`` ni el camino PIL ``seek`` se
protegen solos (Pillow solo avisa hasta 2·MAX_IMAGE_PIXELS y el guardia se
puede tragar). Antes de cualquier decodificación se leen las dimensiones de la
CABECERA (``_dimensiones_cabecera``, sin decodificar píxeles) y se rechaza con
``limites.SeguridadError`` si superan ``LEGERE_MAX_PIXELS`` — ANTES de asignar
la matriz. El tope de lado de TRABAJO actúa DESPUÉS (reduce, no rechaza): el
guardia de píxeles es el que contiene la RAM.

Coherencia entre decodificadores: Pillow mide y OpenCV decodifica, y OpenCV elige
el formato por el CONTENIDO, no por la extensión. Un ``.png`` que en realidad es
Radiance HDR, PFM, PxM, Sun raster, OpenEXR o JPEG 2000 llegaba a un decodificador
que Pillow no mide (dimensiones (0,0)) y el tope no se aplicaba antes de asignar la
matriz. Por eso solo se decodifican las firmas de ``_FIRMAS_IMAGEN`` (y HEIC con su
extra), Pillow debe medir la cabecera con dimensiones > 0 y lo decodificado debe
tener EXACTAMENTE esas dimensiones. ``legereocr/__init__`` fija además
``OPENCV_IO_MAX_IMAGE_PIXELS`` al tope de Legere antes de importar cv2.

JPEG truncado (descarga o copia cortada): libjpeg no entrega nada si el flujo acaba
sin el marcador EOI. Se reintenta UNA vez con ``FF D9`` añadido al final: libjpeg
decodifica las filas presentes y rellena el resto de gris, la página sale con lo
legible y ``leer_frame_y_estado`` lo marca (``imagen_truncada`` en el diagnóstico).
Los topes no cambian: la cabecera ya se midió y lo decodificado debe medir lo mismo.
"""

import io
import logging
import math
import os
import zlib

from .. import _entorno
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .. import limites
from ..gris_bgr import es_gris_bgr, gris_por_cabecera, marcar_gris, replicar
from .pdf import IngestaError, LADO_LARGO_OBJETIVO_PX

_log = logging.getLogger("legereocr.ingesta.imagenes")

# Variable de entorno del tope en px del lado largo de trabajo (0 = sin tope;
# vacía o ausente = LADO_LARGO_OBJETIVO_PX, el mismo objetivo del render de PDF).
VAR_MAX_LADO = "LEGERE_MAX_LADO_IMG"

_TAG_ORIENTACION = 0x0112

# Firmas (bytes mágicos) de los formatos que se entregan a cv2.imdecode. Pillow y
# OpenCV leen las dimensiones del mismo campo de la cabecera en todos ellos.
_FIRMAS_IMAGEN = (
    (b"\x89PNG\r\n\x1a\n", "PNG"),
    (b"\xff\xd8\xff", "JPEG"),
    (b"II*\x00", "TIFF"), (b"MM\x00*", "TIFF"),
    (b"II+\x00", "TIFF"), (b"MM\x00+", "TIFF"),      # BigTIFF
    (b"BM", "BMP"),
)

# Corrección a vertical por valor EXIF, equivalente a PIL ImageOps.exif_transpose
# (verificado contra PIL en los tests para las 8 orientaciones).
_CORRECCION_EXIF = {
    2: lambda m: cv2.flip(m, 1),                                   # espejo horizontal
    3: lambda m: cv2.rotate(m, cv2.ROTATE_180),
    4: lambda m: cv2.flip(m, 0),                                   # espejo vertical
    5: lambda m: cv2.transpose(m),                                 # diagonal principal
    6: lambda m: cv2.rotate(m, cv2.ROTATE_90_CLOCKWISE),
    7: lambda m: cv2.flip(cv2.transpose(m), -1),                   # antidiagonal
    8: lambda m: cv2.rotate(m, cv2.ROTATE_90_COUNTERCLOCKWISE),
}


def leer_imagen(ruta: str | Path) -> np.ndarray:
    """Lee una imagen como BGR uint8 (alto, ancho, 3) con la rotación EXIF aplicada."""
    return leer_imagen_y_dpi(ruta)[0]


def leer_imagen_y_dpi(ruta: str | Path) -> tuple[np.ndarray, float | None]:
    """Como ``leer_imagen`` pero devuelve también el DPI de los metadatos (o None).

    El DPI sale de la densidad JFIF/EXIF o del chunk pHYs de PNG vía PIL; se
    descartan valores absurdos (<25 o >2400, típicos de cabeceras sin unidad).
    """
    img, dpi, _ = _leer_imagen(ruta)
    return img, dpi


_EOI_JPEG = np.array([0xFF, 0xD9], dtype=np.uint8)


def _imdecode(datos: np.ndarray, origen: str) -> np.ndarray | None:
    try:
        return cv2.imdecode(datos, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as exc:
        # OPENCV_IO_MAX_IMAGE_PIXELS (fijado al importar legereocr) rechaza antes de asignar
        raise limites.SeguridadError(
            f"{origen}: OpenCV la rechaza por su tope de píxeles "
            "(OPENCV_IO_MAX_IMAGE_PIXELS, fijado al importar legereocr)") from exc


def _leer_imagen(ruta: str | Path) -> tuple[np.ndarray, float | None, bool]:
    """``(imagen BGR, dpi, truncada)``: ``truncada`` si era un JPEG cortado y se leyó lo que había."""
    ruta = Path(ruta)
    try:
        datos = np.fromfile(str(ruta), dtype=np.uint8)
    except OSError as exc:
        raise IngestaError(f"no se pudo leer el archivo de imagen '{ruta}': {exc}") from exc
    if datos.size == 0:
        raise IngestaError(f"archivo de imagen vacío: '{ruta}'")

    # Guardia de bomba de descompresión: rechazar por la CABECERA antes de que
    # cv2.imdecode (sin protección propia) asigne la matriz BGR completa.
    heic = _es_heic(datos) and _registrar_heic()
    if not heic and _es_heic(datos):
        raise IngestaError(_motivo_sin_heic(ruta))
    origen = f"imagen '{ruta}'"
    ancho, alto = validar_cabecera(datos, origen=origen, heic=heic)
    truncada = False
    if heic:
        img = _decodificar_pil(datos)
    else:
        img = _imdecode(datos, origen)
        if img is None and formato_por_firma(datos) == "JPEG":
            # sin EOI libjpeg no entrega nada; con él, las filas presentes y el resto en gris
            img = _imdecode(np.concatenate([datos, _EOI_JPEG]), origen)
            truncada = img is not None
    if img is None:
        raise IngestaError(f"no se pudo decodificar la imagen '{ruta}' "
                           "(¿archivo corrupto o formato no soportado?)")
    # Defensa en profundidad: lo decodificado debe medir lo que dijo la cabecera.
    # Si no, los dos decodificadores leyeron cosas distintas (archivo políglota o
    # cabecera ambigua) y la medición previa no valía.
    limites.verificar_pixeles(img.shape[1], img.shape[0], origen=origen)
    if (img.shape[1], img.shape[0]) != (ancho, alto):
        raise limites.SeguridadError(
            f"{origen}: se decodificó {img.shape[1]}x{img.shape[0]} pero la cabecera "
            f"declara {ancho}x{alto}; posible archivo políglota")

    orientacion, dpi = _metadatos(datos)
    # el decodificador TIFF de OpenCV aplica la etiqueta de orientación aun con IGNORE_ORIENTATION: corregirla otra vez la deshace
    correccion = None if (not heic and formato_por_firma(datos) == "TIFF") else _CORRECCION_EXIF.get(orientacion)
    if correccion is not None:
        img = correccion(img)
    if not heic and not truncada and gris_por_cabecera(datos):
        marcar_gris(img)                      # la cabecera garantiza B == G == R: las etapas siguientes no lo recomprueban
    return img, dpi, truncada


def formato_por_firma(datos) -> str | None:
    """Formato admitido según los primeros bytes (``PNG``, ``JPEG``, ``TIFF``, ``BMP``, ``WEBP``) o None."""
    cab = bytes(datos[:16])
    for firma, formato in _FIRMAS_IMAGEN:
        if cab.startswith(firma):
            return formato
    if cab[:4] == b"RIFF" and cab[8:12] == b"WEBP":
        return "WEBP"
    return None


def validar_cabecera(datos, *, origen: str = "imagen", heic: bool = False) -> tuple[int, int]:
    """``(ancho, alto)`` de una imagen que se puede decodificar sin riesgo, o ``SeguridadError``.

    Exige una firma admitida (o HEIC con su extra registrado), que Pillow mida la
    cabecera con dimensiones > 0 y reconozca el MISMO formato que la firma, y que
    esas dimensiones quepan en ``LEGERE_MAX_PIXELS``. Nada se decodifica a ciegas.
    """
    datos = np.frombuffer(datos, dtype=np.uint8) if isinstance(datos, (bytes, bytearray)) else datos
    formato = "HEIF" if heic else formato_por_firma(datos)
    if formato is None:
        raise limites.SeguridadError(
            f"{origen}: el contenido no es PNG, JPEG, TIFF, BMP ni WebP (el formato se decide por "
            "los bytes, no por la extensión); no se decodifica")
    ancho, alto, formato_pil = _medir_cabecera(datos)
    if formato_pil is None:
        # archivo corrupto: el mismo error de siempre, pero sin entregarlo a OpenCV
        raise IngestaError(f"no se pudo decodificar {origen}: la cabecera {formato} es ilegible "
                           "(¿archivo corrupto?); no se decodifica sin medir")
    if ancho <= 0 or alto <= 0 or (not heic and formato_pil != formato):
        raise limites.SeguridadError(
            f"{origen}: la cabecera {formato} no se pudo medir con Pillow (lee {formato_pil or 'nada'} "
            f"de {ancho}x{alto}); no se decodifica sin medir")
    limites.verificar_pixeles(ancho, alto, origen=origen)
    limites.verificar_memoria(6 * ancho * alto, origen=origen)      # pico medido al decodificar y reducir: dos veces la matriz BGR
    return ancho, alto


def _medir_cabecera(datos: np.ndarray) -> tuple[int, int, str | None]:
    """``(ancho, alto, formato)`` según Pillow sin decodificar píxeles; ``(0, 0, None)`` si no abre."""
    try:
        with limites._abrir_imagen(io.BytesIO(datos.tobytes())) as im:
            ancho, alto = im.size
            # MPO (JPEG multi-imagen de cámaras) es un JPEG para la firma y para OpenCV
            formato = "JPEG" if im.format == "MPO" else im.format
            return int(ancho), int(alto), formato
    except Image.DecompressionBombError as exc:
        raise limites.SeguridadError(
            f"imagen rechazada por el guardia de Pillow: {exc}") from exc
    except Exception:
        return 0, 0, None


def _es_heic(datos: np.ndarray) -> bool:
    """Firma ISO-BMFF de HEIC/HEIF (``ftyp`` + marca heic/heix/mif1/msf1/heif/hevc)."""
    cab = datos[:16].tobytes()
    return cab[4:8] == b"ftyp" and cab[8:12] in (b"heic", b"heix", b"mif1", b"msf1",
                                                b"heif", b"hevc", b"heim", b"heis")


def _motivo_sin_heic(ruta) -> str:
    if not _entorno.booleano("LEGERE_HEIC", True):
        return f"'{ruta}' es una imagen HEIC/HEIF y el soporte está desactivado (LEGERE_HEIC=0); quite esa variable para leerla"
    return (f"'{ruta}' es una imagen HEIC/HEIF y falta el módulo opcional pillow-heif; "
            "instálelo con: pip install \"legereocr[heic]\"")


def _registrar_heic() -> bool:
    """HEIC es un extra opcional: requiere ``pillow-heif`` y ``LEGERE_HEIC`` distinta de 0.

    Sin el módulo (o con el kill-switch) devuelve False y la imagen falla con el
    ``IngestaError`` de formato no soportado de siempre.
    """
    if (not _entorno.booleano("LEGERE_HEIC", True)):
        return False
    try:
        import pillow_heif
    except ImportError:
        return False
    pillow_heif.register_heif_opener()
    return True


def _decodificar_pil(datos: np.ndarray) -> np.ndarray | None:
    """Decodifica con PIL a BGR sin rotar (la orientación EXIF se aplica después)."""
    try:
        with limites._abrir_imagen(io.BytesIO(datos.tobytes())) as im:
            rgb = np.asarray(im.convert("RGB"))
    except Exception:
        return None
    return np.ascontiguousarray(rgb[:, :, ::-1])


_FIRMA_PNG = bytes.fromhex("89504e470d0a1a0a")
# chunks que pueden traer EXIF u otros metadatos que Pillow interpreta: si aparece alguno, se usa Pillow
_PNG_CON_METADATOS = (b"eXIf", b"tEXt", b"zTXt", b"iTXt")
_LARGO_MINIMO_CHUNK = {b"pHYs": 9, b"gAMA": 4, b"cHRM": 32, b"sRGB": 1, b"cICP": 4, b"IHDR": 13}
_PNG_ANIMADO = (b"acTL", b"fcTL", b"fdAT")
_MAX_BYTES_CHUNK_VERIFICADO = 1 << 20   # chunk no-IDAT mayor que esto (p. ej. un perfil ICC enorme): no se verifica aquí, manda Pillow
MAX_CHUNKS_PNG = 100_000   # entrada hostil: millones de chunks vacíos serían millones de vueltas en Python; más allá, Pillow


def _metadatos_png(leer, tamano: int) -> tuple[bool, object] | None:
    """Recorre los chunks de un PNG SIN decodificar píxeles: ``(sin_exif, dpi)`` o ``None`` si hay que usar Pillow.

    Pillow, al pedir ``getexif()`` de un PNG, decodifica la imagen entera (el chunk eXIf puede ir tras IDAT). Aquí solo
    se leen las cabeceras de chunk (8 bytes cada una, saltando los datos). ``dpi`` es lo que Pillow dejaría en
    ``info["dpi"]`` (pHYs con unidad metro). Con eXIf, texto (tEXt/zTXt/iTXt) o estructura rara devuelve ``None`` y
    manda Pillow, que es quien interpreta esos casos.
    """
    pos = len(_FIRMA_PNG)
    dpi = None
    hay_iend = False
    for _ in range(MAX_CHUNKS_PNG):
        if pos + 8 > tamano:
            break
        cab = leer(pos, 8)
        if len(cab) < 8:
            return None
        largo = int.from_bytes(cab[:4], "big")
        tipo = bytes(cab[4:8])
        if tipo in _PNG_CON_METADATOS or largo > tamano:
            return None
        if largo < _LARGO_MINIMO_CHUNK.get(tipo, 0) or tipo in _PNG_ANIMADO:
            return None      # Pillow lanza ValueError ('Truncated gAMA chunk'...) y descarta el DPI; APNG: manda Pillow
        if tipo != b"IDAT":
            # Pillow verifica el CRC de todo chunk que lee y descarta el DPI si falla; aquí, igual: ante un CRC malo
            # (o un chunk enorme que no vale la pena leer) manda Pillow. Los IDAT no se leen: no se decodifican píxeles.
            if largo > _MAX_BYTES_CHUNK_VERIFICADO:
                return None
            bloque = leer(pos + 8, largo + 4)
            if len(bloque) < largo + 4 or zlib.crc32(cab[4:8] + bytes(bloque[:largo])) != int.from_bytes(bloque[largo:], "big"):
                return None
        if tipo == b"pHYs":
            datos = leer(pos + 8, 9)
            if largo < 9 or len(datos) < 9:
                return None
            if datos[8] == 1:
                dpi = (int.from_bytes(datos[:4], "big") * 0.0254, int.from_bytes(datos[4:8], "big") * 0.0254)
        if tipo == b"IEND":
            hay_iend = True
            break
        pos += 12 + largo
    return (True, dpi) if hay_iend else None


def _metadatos_png_archivo(ruta) -> tuple[bool, object] | None:
    try:
        with open(ruta, "rb") as f:
            if f.read(len(_FIRMA_PNG)) != _FIRMA_PNG:
                return None
            tamano = os.fstat(f.fileno()).st_size

            def leer(pos, n):
                f.seek(pos)
                return f.read(n)
            return _metadatos_png(leer, tamano)
    except Exception:
        return None


def tiene_exif_camara(ruta: str | Path) -> bool:
    """True si la imagen trae metadatos de cámara (Make/Model o exposición): señal de foto."""
    if str(ruta).lower().endswith(".png") and _metadatos_png_archivo(ruta) is not None:
        return False        # PNG sin eXIf ni texto: Pillow no vería EXIF
    try:
        with limites._abrir_imagen(ruta) as im:
            exif = im.getexif()
            ifd = exif.get_ifd(0x8769)
            return bool(exif.get(0x010F) or exif.get(0x0110) or 0x829A in ifd)
    except Exception:
        return False


def _metadatos(datos: np.ndarray) -> tuple[int, float | None]:
    """Orientación EXIF y DPI leídos de la cabecera (PIL no decodifica píxeles)."""
    if datos[:8].tobytes() == _FIRMA_PNG:
        r = _metadatos_png(lambda pos, n: datos[pos:pos + n].tobytes(), int(datos.size))
        if r is not None:
            return 1, _dpi_valido(r[1])
    try:
        with limites._abrir_imagen(io.BytesIO(datos.tobytes())) as im:
            orientacion = im.getexif().get(_TAG_ORIENTACION, 1)
            dpi = im.info.get("dpi")
    except Exception:
        return 1, None
    if not isinstance(orientacion, int) or not 1 <= orientacion <= 8:
        orientacion = 1
    return orientacion, _dpi_valido(dpi)


def _dimensiones_cabecera(datos: np.ndarray) -> tuple[int, int]:
    """``(ancho, alto)`` leídos de la cabecera SIN decodificar píxeles; (0,0) si falla.

    PIL expone ``.size`` con solo abrir el archivo (no decodifica el IDAT/strips).
    Si la cabecera es ilegible se devuelve (0,0): el guardia de píxeles lo trata
    como "sin información" (no rechaza) y la decodificación posterior lanzará el
    ``IngestaError`` legible que corresponda — no inventamos rechazos por una
    cabecera rara, solo por dimensiones gigantes verificables.

    Pillow ya lanza ``DecompressionBombError`` al abrir si las dimensiones
    superan ``2·MAX_IMAGE_PIXELS``: se traduce a nuestra ``SeguridadError`` para
    que el rechazo sea uniforme y tipado venga de donde venga el límite.
    """
    ancho, alto, _ = _medir_cabecera(datos)
    return ancho, alto


def _dpi_valido(dpi) -> float | None:
    """Normaliza un DPI de metadatos; None si es inválido o absurdo (sin unidad)."""
    if dpi is None:
        return None
    try:
        dpi = float(dpi[0]) if isinstance(dpi, (tuple, list)) else float(dpi)
    except (TypeError, ValueError, IndexError):
        return None
    return dpi if 25.0 <= dpi <= 2400.0 else None


def contar_frames(ruta: str | Path) -> int:
    """Número de frames de la imagen leyendo solo cabeceras (1 si no es multiframe).

    Para TIFF recorre los IFDs sin decodificar píxeles. Cualquier fallo devuelve
    1: la decodificación posterior lanzará el error legible que corresponda.
    """
    try:
        with limites._abrir_imagen(ruta) as im:
            try:
                return max(1, int(getattr(im, "n_frames", 1)))
            except Exception:
                # cadena de IFDs rota (TIFF truncado): contar los frames cuya cabecera sí se alcanza, para
                # no perder en silencio las páginas legibles; el frame dañado fallará al decodificarse
                n = 1
                try:
                    while True:
                        im.seek(n)
                        n += 1
                except Exception:
                    return n
    except Exception:
        return 1


def pixeles_declarados(ruta: str | Path, indices) -> int:
    """Σ ancho·alto que declaran las cabeceras de los frames ``indices`` (sin decodificar píxeles).

    Si la imagen no abre o un frame no se alcanza, devuelve lo sumado hasta ahí: la
    decodificación posterior lanzará el error legible (o el rechazo tipado) que corresponda.
    """
    total = 0
    try:
        with limites._abrir_imagen(ruta) as im:
            for indice in indices:
                im.seek(indice)
                total += int(im.width) * int(im.height)
    except Exception:
        pass
    return total


def leer_frame(ruta: str | Path, indice: int) -> np.ndarray:
    """Frame ``indice`` de una imagen multiframe como BGR (cargador perezoso)."""
    return leer_frame_y_dpi(ruta, indice)[0]


def leer_frame_y_dpi(ruta: str | Path, indice: int) -> tuple[np.ndarray, float | None]:
    """Como ``leer_imagen_y_dpi`` pero para el frame ``indice`` (TIFF multipágina).

    El frame 0 va por el camino cv2 habitual (idéntico a una imagen suelta);
    los siguientes se decodifican con PIL (``seek`` carga solo ese frame), con
    la orientación EXIF aplicada y el DPI propio del frame.
    """
    img, dpi, _ = leer_frame_y_estado(ruta, indice)
    return img, dpi


def _decodificar_frame_cv2(ruta: Path, indice: int, ancho: int, alto: int) -> np.ndarray | None:
    """Frame ``indice`` por el decodificador TIFF de OpenCV (el mismo del frame 0) o None si no lo entrega."""
    datos = None
    try:
        # mapeado, no leído entero: un TIFF de N frames y T bytes costaba N·T de lectura (200 frames de 1 MB: 4.4×
        # al doblar los frames); el mapa solo toca las páginas del frame pedido
        datos = np.memmap(str(ruta), dtype=np.uint8, mode="r")
        ok, mats = cv2.imdecodemulti(datos, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
                                     range=(indice, indice + 1))
    except (cv2.error, OSError, ValueError):
        return None
    finally:
        mapa = getattr(datos, "_mmap", None)
        del datos
        if mapa is not None:
            try:
                mapa.close()
            except (BufferError, ValueError):
                pass
    if not ok or len(mats) != 1 or mats[0] is None or mats[0].ndim != 3:
        return None
    img = mats[0]
    if sorted(img.shape[:2]) != sorted((alto, ancho)):
        return None                       # no es el frame que midió la cabecera: manda PIL
    return np.ascontiguousarray(img)


def leer_frame_y_estado(ruta: str | Path, indice: int) -> tuple[np.ndarray, float | None, bool]:
    """Como ``leer_frame_y_dpi`` más ``truncada`` (JPEG cortado leído en parte, ver el módulo)."""
    if indice == 0:
        return _leer_imagen(ruta)
    ruta = Path(ruta)
    try:
        with limites._abrir_imagen(ruta) as im:
            im.seek(indice)
            dpi = _dpi_valido(im.info.get("dpi"))
            # Guardia de bomba ANTES de materializar el frame (convert/asarray
            # decodifica): .size del frame ya seekeado sin decodificar píxeles.
            limites.verificar_pixeles(im.width, im.height,
                                      origen=f"frame {indice} de '{ruta}'")
            # cv2 (como el frame 0) aplica la orientación del TIFF y escala 16 bits; PIL satura los 16 bits
            # a blanco y no rota las orientaciones 5-8. Solo si cv2 no lo decodifica se usa PIL.
            bgr = _decodificar_frame_cv2(ruta, indice, im.width, im.height)
            if bgr is not None:
                return bgr, dpi, False
            frame = ImageOps.exif_transpose(im)
            rgb = np.asarray(frame.convert("RGB"))
    except limites.SeguridadError:
        raise                                   # rechazo tipado: no enmascarar
    except Exception as exc:
        raise IngestaError(
            f"no se pudo decodificar el frame {indice} de '{ruta}': {exc}") from exc
    return np.ascontiguousarray(rgb[:, :, ::-1]), dpi, False


# ----------------------- tope de MPx de la imagen de trabajo -----------------


def max_lado_trabajo() -> int:
    """Tope en px del lado largo de trabajo (``LEGERE_MAX_LADO_IMG``; 0 = sin tope).

    Sin variable (o vacía) rige el objetivo del render adaptativo de PDF
    (``LADO_LARGO_OBJETIVO_PX`` = 3200). Un valor inválido o negativo se ignora
    con warning: una errata jamás debe cambiar el comportamiento en silencio.
    """
    crudo = os.environ.get(VAR_MAX_LADO)
    if crudo is None or not crudo.strip():
        return LADO_LARGO_OBJETIVO_PX
    try:
        valor = int(crudo)
        if valor < 0:
            raise ValueError("debe ser >= 0")
    except ValueError as exc:
        _log.warning("%s=%r ignorada (%s): rige el tope por defecto de %d px",
                     VAR_MAX_LADO, crudo, exc, LADO_LARGO_OBJETIVO_PX)
        return LADO_LARGO_OBJETIVO_PX
    return valor


def escala_de_carga(lado_largo_px: int, dpi: int, max_lado: int) -> tuple[float, int]:
    """Factor de reducción (≤1.0) y DPI de trabajo de una imagen al cargarla.

    Si el lado largo excede ``max_lado``, la imagen de trabajo se reducirá
    hasta él. El DPI de trabajo se fija PRIMERO como entero
    (``floor(dpi · max_lado / lado)``) y la escala se deriva de él
    (``dpi_trabajo / dpi``): así ``px ≈ pt · dpi_trabajo / 72`` queda exacto
    (±0.5 px del redondeo de dimensiones) y el mapeo inverso del PDF buscable
    no hereda el error de redondear el DPI a posteriori. ``max_lado <= 0``
    desactiva el tope; un ``dpi`` inválido (<= 0) también lo desactiva (no hay
    densidad de la que derivar el trabajo); jamás se agranda (escala máxima 1.0).
    """
    if max_lado <= 0 or lado_largo_px <= max_lado or dpi <= 0:
        return 1.0, dpi
    dpi_trabajo = max(1, math.floor(dpi * max_lado / lado_largo_px))
    escala = dpi_trabajo / dpi
    if escala >= 1.0:        # degenerado (dpi ínfimo): sin tope efectivo
        return 1.0, dpi
    return escala, dpi_trabajo


def reescalar(img: np.ndarray, escala: float) -> np.ndarray:
    """Reduce ``img`` por ``escala`` (<1.0) con ``INTER_AREA``.

    ``INTER_AREA`` es el interpolador correcto para REDUCIR: promedia el área
    fuente de cada píxel destino (antialias), conservando trazos finos mejor
    que bilineal/bicúbico. Con ``escala >= 1.0`` devuelve la imagen intacta.
    """
    if escala >= 1.0:
        return img
    alto, ancho = img.shape[:2]
    tamano = (max(1, round(ancho * escala)), max(1, round(alto * escala)))
    if es_gris_bgr(img):              # bandera ya conocida (cabecera o comprobación previa): se reduce UN canal y se replica
        return replicar(cv2.resize(np.ascontiguousarray(img[:, :, 0]), tamano, interpolation=cv2.INTER_AREA))
    return cv2.resize(img, tamano, interpolation=cv2.INTER_AREA)


def leer_frame_reescalado(ruta: str | Path, indice: int, escala: float) -> np.ndarray:
    """Como ``leer_frame`` pero reducido por ``escala`` (cargador perezoso).

    Garantiza que recargar tras ``liberar_imagen()`` reproduce EXACTAMENTE las
    dimensiones de la carga original (la escala viaja fijada en el cargador,
    inmune a cambios de ``LEGERE_MAX_LADO_IMG`` a mitad de proceso).
    """
    return reescalar(leer_frame(ruta, indice), escala)

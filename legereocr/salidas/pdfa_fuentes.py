"""Limpieza de contenido AJENO para PDF/A-2B: imágenes con ``Interpolate`` y fuentes TrueType sin incrustar.

Un PDF nativo que pasa por ``pdfa=True`` conserva sus páginas tal cual (``presentable`` solo reconstruye las páginas
OCR). Si traía ``/Interpolate true`` en una imagen (ISO 19005-2 §6.2.8) o fuentes TrueType de la familia Arial /
Times New Roman / Courier New sin incrustar (§6.2.11.4.1), veraPDF lo marca no conforme. Aquí se corrige SIN tocar el
texto ni el dibujo:

- ``/Interpolate`` pasa a ``false`` (en PDF solo es una sugerencia de suavizado al ampliar).
- Cada fuente TrueType simple sin incrustar de esas tres familias se incrusta desde un archivo de fuente del sistema
  (la misma que el visor usaría de sustituta): Windows (``%WINDIR%/Fonts``) o Liberation en Linux. Se recorta a los
  caracteres WinAnsi si hay ``fontTools``; si no, va completa. Si el archivo no existe, la fuente queda como estaba y
  se avisa en el log (``legereocr.salidas.pdfa_fuentes``): el PDF/A de esa página depende del original.

Las carpetas de búsqueda se amplían con la variable ``LEGERE_FUENTES_PDFA`` (rutas separadas por ``os.pathsep``).

Entrada hostil (auditoría de seguridad): el documento solo elige la familia y el estilo, nunca la ruta (nombres fijos
en ``_ARCHIVOS``); todas las fuentes de una misma familia y estilo comparten UN flujo ``FontFile2`` (D4-1: con uno por fuente,
20 000 fuentes en 232 KB daban 1.1 GB); los recursos se recorren sin recursión y saltando lo que no es diccionario (D4-2); un
archivo cuyo ``fsType`` prohíbe incrustar (restringida sin permiso de vista o edición, o solo mapa de bits) no se incrusta y uno
que prohíbe el recorte va completo (D4-3); un archivo de más de ``_MAX_BYTES_FUENTE`` no se lee.
"""
from __future__ import annotations

import io
import logging
import os
import re
import struct
from pathlib import Path

import pikepdf
from pikepdf import Array, Dictionary, Name, Pdf, Stream

_log = logging.getLogger("legereocr.salidas.pdfa_fuentes")

# familia -> (regular, negrita, cursiva, negrita cursiva) en Windows y en Liberation (métricamente compatible)
_ARCHIVOS = {
    "arial": (("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
              ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf",
               "LiberationSans-BoldItalic.ttf")),
    "times": (("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"),
              ("LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf", "LiberationSerif-Italic.ttf",
               "LiberationSerif-BoldItalic.ttf")),
    "courier": (("cour.ttf", "courbd.ttf", "couri.ttf", "courbi.ttf"),
                ("LiberationMono-Regular.ttf", "LiberationMono-Bold.ttf", "LiberationMono-Italic.ttf",
                 "LiberationMono-BoldItalic.ttf")),
}


_MAX_BYTES_FUENTE = 64 * 1024 * 1024     # un TTF de sistema pesa < 25 MB (las CJK); más grande no se lee
_FS_RESTRINGIDA = 0x0002                  # OS/2 fsType: «Restricted License embedding»
_FS_VISTA_O_EDICION = 0x000C              # «Preview & Print» | «Editable»: permiten incrustar en documentos
_FS_SIN_RECORTE = 0x0100                  # «No subsetting»
_FS_SOLO_BITMAP = 0x0200                  # «Bitmap embedding only»


def _fs_type(ruta: Path) -> int | None:
    """``fsType`` de la tabla OS/2 leyendo solo la cabecera del TTF (sin fontTools); ``None`` si no se puede leer."""
    try:
        with open(ruta, "rb") as f:
            cabecera = f.read(12)
            if len(cabecera) < 12:
                return None
            n = struct.unpack(">H", cabecera[4:6])[0]
            directorio = f.read(16 * min(n, 512))
            for i in range(len(directorio) // 16):
                etiqueta, _, desplazamiento, largo = struct.unpack(">4sIII", directorio[16 * i:16 * i + 16])
                if etiqueta == b"OS/2" and largo >= 10:
                    f.seek(desplazamiento + 8)
                    dato = f.read(2)
                    return struct.unpack(">H", dato)[0] if len(dato) == 2 else None
    except OSError:
        return None
    return None


def _incrustable(ruta: Path) -> tuple[bool, bool]:
    """``(se puede incrustar, se puede recortar)`` según el tamaño del archivo y su ``fsType``."""
    try:
        if ruta.stat().st_size > _MAX_BYTES_FUENTE:
            return False, False
    except OSError:
        return False, False
    fs = _fs_type(ruta)
    if fs is None or fs & _FS_SOLO_BITMAP:
        return False, False                    # ilegible, o sin contornos (PDF/A los necesita)
    if fs & _FS_RESTRINGIDA and not fs & _FS_VISTA_O_EDICION:
        return False, False                    # restringida: la licencia prohíbe incrustarla
    return True, not fs & _FS_SIN_RECORTE


def _carpetas() -> list[Path]:
    extra = [Path(p) for p in os.environ.get("LEGERE_FUENTES_PDFA", "").split(os.pathsep) if p]
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    base = [Path(windir) / "Fonts"] if windir else []
    base += [Path("/usr/share/fonts/truetype/liberation"), Path("/usr/share/fonts/truetype/liberation2"),
             Path("/usr/share/fonts/liberation"), Path("/Library/Fonts"), Path("/System/Library/Fonts/Supplemental")]
    return extra + base


def _clasificar(base_font: str) -> tuple[str, int] | None:
    """(familia, estilo 0..3) de un BaseFont tipo ``TimesNewRomanPSMT``, ``Arial,BoldItalic`` o ``ABCDEF+Arial-BoldMT``."""
    nombre = re.sub(r"^[A-Z]{6}\+", "", base_font)
    plano = re.sub(r"[\s,\-_]", "", nombre).lower()
    if plano.startswith("arial") and "narrow" not in plano and "black" not in plano:
        fam = "arial"
    elif plano.startswith("timesnewroman"):
        fam = "times"
    elif plano.startswith("couriernew"):
        fam = "courier"
    else:
        return None
    negrita = "bold" in plano
    cursiva = "italic" in plano or "oblique" in plano
    return fam, (1 if negrita else 0) + (2 if cursiva else 0)


def _buscar(fam: str, estilo: int) -> Path | None:
    for nombres in _ARCHIVOS[fam]:
        for carpeta in _carpetas():
            ruta = carpeta / nombres[estilo]
            if ruta.is_file():
                return ruta
    return None


def _bytes_fuente(ruta: Path, recortar: bool = True):
    """(bytes TTF, TTFont) recortados a WinAnsi si hay fontTools y el ``fsType`` lo permite; completos si no."""
    try:
        from fontTools import subset
        from fontTools.ttLib import TTFont
    except ImportError:
        datos = ruta.read_bytes()
        return datos, None
    if not recortar:
        datos = ruta.read_bytes()
        return datos, TTFont(io.BytesIO(datos))
    opciones = subset.Options()
    opciones.layout_features = []
    opciones.name_IDs = [1, 2, 3, 4, 6]
    opciones.notdef_outline = True
    opciones.glyph_names = False
    opciones.hinting = True
    opciones.drop_tables += ["DSIG", "GSUB", "GPOS", "GDEF", "kern", "meta"]
    fuente = TTFont(str(ruta), lazy=False)
    unicodes = {ord(bytes([c]).decode("cp1252", "ignore") or " ") for c in range(32, 256)
                if bytes([c]).decode("cp1252", "ignore")}
    sub = subset.Subsetter(opciones)
    sub.populate(unicodes=sorted(unicodes))
    sub.subset(fuente)
    salida = io.BytesIO()
    fuente.save(salida)
    datos = salida.getvalue()
    return datos, TTFont(io.BytesIO(datos))


def _descriptor(pdf: Pdf, base_font: str, flujo, ttf, fam: str, estilo: int) -> Dictionary:
    escala = 1000.0 / (ttf["head"].unitsPerEm if ttf is not None else 2048)
    if ttf is not None:
        h, o2, post = ttf["head"], ttf.get("OS/2"), ttf["post"]
        bbox = [round(h.xMin * escala), round(h.yMin * escala), round(h.xMax * escala), round(h.yMax * escala)]
        asc, desc = round(ttf["hhea"].ascent * escala), round(ttf["hhea"].descent * escala)
        cap = round(getattr(o2, "sCapHeight", 0) * escala) or asc
        angulo = float(post.italicAngle)
    else:
        bbox, asc, desc, cap, angulo = [-665, -325, 2000, 1006], 905, -212, 716, 0.0
    flags = 32 | (64 if estilo & 2 else 0) | (1 if fam == "courier" else 0) | (2 if fam == "times" else 0)
    return Dictionary(Type=Name.FontDescriptor, FontName=Name("/" + base_font.replace(" ", "")),
                      Flags=flags, FontBBox=Array(bbox), ItalicAngle=angulo, Ascent=asc, Descent=desc,
                      CapHeight=cap, StemV=120 if estilo & 1 else 80,
                      FontFile2=flujo)


def _flujo_fuente(pdf: Pdf, datos: bytes):
    """El ``FontFile2`` indirecto, uno por familia y estilo en todo el documento."""
    flujo = Stream(pdf, datos)
    flujo.Length1 = len(datos)
    return pdf.make_indirect(flujo)


def _es_dic(obj) -> bool:
    """Diccionario o flujo (un flujo tiene diccionario propio); un PDF hostil pone enteros, arreglos o nombres donde va uno."""
    return isinstance(obj, (Dictionary, Stream))


def _fuentes_de(recursos, vistos: set, salida: list) -> None:
    """Fuentes de ``recursos`` y de sus formularios y patrones, con una PILA (D4-2: una cadena de 3000 formularios anidados
    agotaba la recursión de Python). Cada diccionario indirecto se visita una vez (``vistos``)."""
    pila = [recursos]
    while pila:
        rec = pila.pop()
        if not _es_dic(rec) or not _primera_vez(rec, vistos, "r"):
            continue
        fuentes = rec.get("/Font")
        if isinstance(fuentes, Dictionary):
            salida.extend(f for _, f in fuentes.items() if isinstance(f, Dictionary))
        xobjetos = rec.get("/XObject")
        if isinstance(xobjetos, Dictionary):
            for _, x in xobjetos.items():
                if isinstance(x, Stream) and x.get("/Subtype") == "/Form" and _primera_vez(x, vistos, "x"):
                    pila.append(x.get("/Resources"))
        patrones = rec.get("/Pattern")
        if isinstance(patrones, Dictionary):
            for _, pt in patrones.items():
                if _es_dic(pt) and pt.get("/Resources") is not None and _primera_vez(pt, vistos, "x"):
                    pila.append(pt.get("/Resources"))


def _primera_vez(obj, vistos: set, tipo: str = "x") -> bool:
    """Un formulario o patrón que se contiene a sí mismo (PDF hostil) con recursos directos no tiene ``objgen`` propio que
    cortar el ciclo: se corta por el del flujo, que siempre es indirecto."""
    if obj.objgen == (0, 0):
        return True                      # un objeto directo no puede cerrar un ciclo
    clave = (tipo,) + tuple(obj.objgen)
    if clave in vistos:
        return False
    vistos.add(clave)
    return True


def _recursos_de_apariencia(anot) -> list:
    """Recursos de la apariencia normal de una anotación: ``/N`` es un flujo o un diccionario de estados con flujos."""
    if not isinstance(anot, Dictionary):
        return []
    ap = anot.get("/AP")
    n = ap.get("/N") if isinstance(ap, Dictionary) else None
    if isinstance(n, Stream):
        return [n.get("/Resources")]
    if isinstance(n, Dictionary):
        return [e.get("/Resources") for _, e in n.items() if isinstance(e, Stream)]
    return []


def _incrustar_fuentes(pdf: Pdf) -> int:
    """Incrusta las fuentes TrueType simples sin incrustar de Arial / Times New Roman / Courier New. Devuelve cuántas."""
    fuentes: list = []
    vistos: set = set()
    for pagina in pdf.pages:
        _fuentes_de(pagina.get("/Resources"), vistos, fuentes)
        anotaciones = pagina.get("/Annots")
        for anot in (anotaciones if isinstance(anotaciones, Array) else []):
            for rec in _recursos_de_apariencia(anot):
                _fuentes_de(rec, vistos, fuentes)
    hechas, cache, avisadas = 0, {}, set()
    for f in fuentes:
        if f.get("/Subtype") != "/TrueType" or not isinstance(f.get("/BaseFont"), Name):
            continue
        d = f.get("/FontDescriptor")
        if _es_dic(d) and any(k in d for k in ("/FontFile", "/FontFile2", "/FontFile3")):
            continue
        base = str(f.BaseFont)[1:]
        clase = _clasificar(base)
        if clase is None:
            if base not in avisadas:
                avisadas.add(base)
                _log.warning("PDF/A: la fuente %r no está incrustada y no hay sustituta conocida", base)
            continue
        ruta = _buscar(*clase)
        if ruta is None:
            if base not in avisadas:
                avisadas.add(base)
                _log.warning("PDF/A: no se encontró un archivo de fuente para incrustar %r", base)
            continue
        if clase not in cache:
            incrustar, recortar = _incrustable(ruta)
            if incrustar:
                datos, ttf = _bytes_fuente(ruta, recortar)
                cache[clase] = (_flujo_fuente(pdf, datos), ttf)
            else:
                cache[clase] = None
                _log.warning("PDF/A: %s no se incrusta (fsType que lo prohíbe, ilegible o de más de %d MB)",
                             ruta.name, _MAX_BYTES_FUENTE // (1024 * 1024))
        if cache[clase] is None:
            continue
        flujo, ttf = cache[clase]
        f.FontDescriptor = pdf.make_indirect(_descriptor(pdf, base, flujo, ttf, *clase))
        hechas += 1
    return hechas


def _sin_interpolar(pdf: Pdf) -> int:
    """``/Interpolate`` -> false en las imágenes (también las de formularios y patrones). Devuelve cuántas cambió."""
    cambiadas = 0
    for obj in pdf.objects:
        if isinstance(obj, pikepdf.Stream) and obj.get("/Subtype") == "/Image" and obj.get("/Interpolate") is True:
            obj.Interpolate = False
            cambiadas += 1
    return cambiadas


def preparar_pdfa(pdf: Pdf) -> dict:
    """Deja el contenido ajeno apto para PDF/A-2B (sin cambiar texto ni píxeles). Devuelve conteos."""
    return {"interpolate": _sin_interpolar(pdf), "fuentes": _incrustar_fuentes(pdf)}

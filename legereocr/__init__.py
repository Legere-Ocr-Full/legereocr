"""LegereOCR: motor OCR multilingüe de propósito general sobre ONNX Runtime."""

# __version__ DEBE definirse antes de importar api (api la importa de vuelta).
__version__ = "0.3.2"


def _fijar_tope_opencv() -> None:
    """Defensa en profundidad: ``OPENCV_IO_MAX_IMAGE_PIXELS`` = ``LEGERE_MAX_PIXELS``.

    OpenCV lee la variable UNA vez, al cargar cv2, y con ella rechaza antes de asignar
    la matriz (su valor por defecto es 1 Gpx). Debe correr antes de cualquier import de
    cv2. No pisa un valor puesto por el operador ni actúa si cv2 ya estaba cargado; un
    ``LEGERE_MAX_PIXELS`` inválido rige el default, como en ``limites``.
    """
    import os
    import sys
    if "cv2" in sys.modules or os.environ.get("OPENCV_IO_MAX_IMAGE_PIXELS", "").strip():
        return
    crudo = os.environ.get("LEGERE_MAX_PIXELS", "").strip()
    try:
        tope = int(crudo) if crudo else _MAX_PIXELES_DEFECTO
    except ValueError:
        tope = _MAX_PIXELES_DEFECTO
    if tope < 0:
        tope = _MAX_PIXELES_DEFECTO
    if tope > 0:            # 0 = sin tope en Legere: rige el de OpenCV
        os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(tope)


_MAX_PIXELES_DEFECTO = 150_000_000      # = limites.MAX_PIXELES_DEFECTO (lo fija un test)
_fijar_tope_opencv()


_MODULOS_EJECUTABLES = ("legereocr.cli", "legereocr.servicio", "legereocr.servicio.__main__",
                        "legereocr.servicio.mcp_stdio")


def _fijar_hilos_blas_en_ejecutables() -> None:
    """``OPENBLAS_NUM_THREADS=1`` SOLO cuando el proceso es un ejecutable nuestro (``legere``, ``legere-servicio``,
    ``legere-mcp``): la OpenBLAS de numpy compromete ~32 MB por hilo del servidor al importar numpy (740 MB con 24
    hilos) y Legere no la usa de forma multihilo. Debe correr antes de importar numpy (``cli.main`` ya es tarde: el
    paquete lo importa al cargar). Como librería (``import legereocr`` desde código del usuario) no se toca su
    entorno; no pisa un valor puesto por el operador. ``LEGERE_BLAS_HILOS`` cambia el valor (defecto 1).
    """
    import os
    import sys
    if "numpy" in sys.modules or os.environ.get("OPENBLAS_NUM_THREADS", "").strip():
        return
    nombre = os.path.splitext(os.path.basename(sys.argv[0] if sys.argv else ""))[0].lower()
    # ``python -m legereocr.cli`` (y servicio / mcp_stdio, que la documentación presenta como equivalentes): al importar
    # el paquete, runpy aún no ha cambiado ``argv[0]``; la forma de lanzamiento está en ``orig_argv``.
    orig = list(getattr(sys, "orig_argv", None) or [])
    modulo = orig[orig.index("-m") + 1] if "-m" in orig[:-1] else ""
    if nombre not in ("legere", "legere-servicio", "legere-mcp") and modulo not in _MODULOS_EJECUTABLES:
        return
    crudo = os.environ.get("LEGERE_BLAS_HILOS", "").strip()
    os.environ["OPENBLAS_NUM_THREADS"] = crudo if crudo.isascii() and crudo.isdigit() and len(crudo) <= 6 and int(crudo) >= 1 else "1"


_fijar_hilos_blas_en_ejecutables()

from legereocr._ingles import to_dict
from legereocr.api import (Legere, LegereCerradoError, LegereClosedError, MissingModelsError,
                           ModelosFaltantesError)
from legereocr.lote import BatchResult, ResultadoLote
from legereocr.ingesta import (EncryptedPdfError, IngestaError, IngestError, PdfCifradoError,
                               SecurityError, SeguridadError)
from legereocr.tipos import (
    Block,
    Bloque,
    Campo,
    Document,
    Documento,
    Field,
    Line,
    Linea,
    Page,
    Pagina,
    Palabra,
    Transform,
    Transformacion,
    Word,
)

# Jerarquía de excepciones pública (entrada hostil / parsers de terceros):
#   IngestaError            archivo ilegible, PDF corrupto, página irrenderizable
#   ├─ PdfCifradoError      PDF cifrado sin contraseña válida
#   └─ SeguridadError       documento que supera un límite de recursos (bomba de
#                           descompresión, exceso de páginas/bytes) — rechazo
#                           ANTES de comprometer la RAM, distinguible del corrupto.
# Las tres se exportan en el nivel superior: un servicio puede capturar el
# genérico ``IngestaError`` o discriminar el rechazo de seguridad sin importar
# de submódulos internos.
__all__ = ["Legere", "ModelosFaltantesError", "ResultadoLote",
           "IngestaError", "PdfCifradoError", "SeguridadError", "LegereCerradoError",
           "Documento", "Pagina", "Linea", "Palabra", "Transformacion",
           "Bloque", "Campo", "__version__",
           # API en inglés (alias de los mismos objetos; docs/API-EN.md)
           "Document", "Page", "Line", "Word", "Block", "Field", "Transform", "BatchResult",
           "MissingModelsError", "IngestError", "EncryptedPdfError", "SecurityError",
           "LegereClosedError", "to_dict"]

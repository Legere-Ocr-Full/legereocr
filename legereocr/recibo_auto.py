"""Recibos y tickets: compuerta barata + reconocedor de apoyo (``rec_v6_small``) sobre la misma página.

El reconocedor por defecto (``rec_latin``, PP-OCRv5 mobile) lee mal los números de un ticket térmico fotografiado:
«60,000» sale «60.000», se cae el primer dígito, «M» por «H». Medido en CORD-v2 (``benchmark/recibos/``), con detección
oráculo el 6-8 % de los caracteres sale mal, y ``rec_v6_small`` baja la pérdida de valores un 40 % por el mismo
costo. En documentos corrientes ese reconocedor EMPATA, no mejora (``benchmark/catalogo``), así que solo se usa
cuando la primera pasada ya se ve como un ticket: muchas líneas CORTAS, varias con importes. Sin ese patrón la página
no cambia ni un bit. La compuerta también dispara en tablas de cifras fotografiadas (7 de 55 páginas de UVDoc y
SmartDoc-QA, sin efecto medible en su CER pero con más tiempo), y no se midió sobre GT 172, XFUND ni los 13 casos:
por eso es OPT-IN.

``LEGERE_RECIBO_AUTO=1`` lo enciende; apagado por defecto (la ruta directa de abajo, en cambio, va encendida). ``LEGERE_RECIBO_REC`` cambia el reconocedor de apoyo.
"""
from __future__ import annotations
from . import _entorno

import os
import re

import numpy as np

REC_DEFECTO = "rec_v6_small"
MIN_LINEAS = 8             # un ticket real trae decenas de piezas; menos no es base estadística
MIN_IMPORTES = 3           # líneas con un importe (miles con , o . / decimales de 2 cifras)
MIN_PROP_IMPORTES = 0.15   # y al menos esta proporción de las líneas
MAX_LARGO_MEDIO = 16.0     # caracteres medios por línea: los tickets parten cada campo (~7); un documento, 20-65

_IMPORTE = re.compile(r"(?<!\d)\d{1,3}[.,]\d{3}(?!\d)|(?<!\d)\d+[.,]\d{2}(?!\d)")


def activo() -> bool:
    return _entorno.booleano("LEGERE_RECIBO_AUTO", False)


def sin_pre() -> bool:
    """La relectura de un ticket va SIN el preprocesado (``pre.corregir``): en recibos fotografiados el aplanado de fondo, el
    afilado y el reescalado por altura de letra (que se equivoca con la tinta térmica rota) restan 0.02-0.03 de presencia
    de valores (CORD; ``benchmark/recibos/RESULTADOS-recibos2-oct23.md``). ``LEGERE_RECIBO_PRE=1`` restaura el camino anterior."""
    return (not _entorno.booleano("LEGERE_RECIBO_PRE", False))


def clave_rec() -> str:
    return os.environ.get("LEGERE_RECIBO_REC", "").strip() or REC_DEFECTO


def indicadores(lineas) -> dict:
    """Cifras de la compuerta sobre las líneas de la primera pasada (objetos con ``.texto``)."""
    textos = [(ln.texto or "").strip() for ln in lineas]
    textos = [t for t in textos if t]
    n = len(textos)
    importes = sum(1 for t in textos if _IMPORTE.search(t))
    return {"lineas": n, "importes": importes, "prop_importes": importes / n if n else 0.0,
            "largo_medio": sum(len(t) for t in textos) / n if n else 0.0}


def dispara(lineas) -> bool:
    i = indicadores(lineas)
    return (i["lineas"] >= MIN_LINEAS and i["importes"] >= MIN_IMPORTES
            and i["prop_importes"] >= MIN_PROP_IMPORTES and i["largo_medio"] <= MAX_LARGO_MEDIO)


# ----------------------------------------------------------------------------------------------------------
# Ruta directa: compuerta por la GEOMETRÍA de la detección (sin reconocer), antes de preprocesar
# ----------------------------------------------------------------------------------------------------------
# Un ticket fotografiado se ve en las cajas del detector aunque no se lea nada: pocas líneas, casi todas cortas
# (nombre, cantidad, importe) y una columna de importes pegada al borde derecho. Una página de documento (varias
# columnas, líneas largas, decenas o cientos de cajas) no. La compuerta mide eso sobre una detección REDUCIDA (la misma
# que ya usa la verificación de giro), decide, y manda el ticket directo a la configuración de recibo (sin preprocesado
# y con ``rec_v6_small``): UNA sola lectura, en vez de leer con el lector general y volver a leer.
# Calibrada y medida en ``benchmark/recibos/RESULTADOS-recibos3-oct23.md``.

LADO_COMPUERTA = 800          # lado mayor de la detección reducida de la compuerta
DIR_MIN_CAJAS = 6             # menos que esto no es base estadística
DIR_MAX_CAJAS = 60            # un ticket largo llega a ~50 cajas a 800 px; un periódico, cientos
DIR_MAX_COBERTURA = 0.25      # fracción de la imagen cubierta por las cajas (un documento ronda 0.25-0.8)
DIR_MIN_CORTAS = 0.60         # fracción de cajas con ancho < 4.5 alturas (nombres, cantidades, importes)
DIR_MIN_DERECHA = 0.55        # alineación a la derecha de la mitad derecha del contenido (columna de importes)
DIR_MIN_COBERTURA = 0.03      # menos es una página casi en blanco con unas pocas líneas
DIR_MIN_ANCHO = 0.40          # el texto ocupa al menos esta fracción del ancho: un ticket chico en una foto grande
                              # (mesa alrededor) necesita el recorte y aplanado del preprocesado y pierde sin él
DIR_X_CENTRO = (0.40, 0.65)   # centro horizontal medio de las cajas (un ticket va centrado; un documento a la izquierda)
DIR_MIN_ALTO_ANCHO = 1.0      # proporción alto/ancho de la imagen: un ticket es vertical
LADO_MINIMO = 600             # una imagen más chica (recortes de línea) no pasa por la compuerta


PAPEL_MIN_MPX = 3.0                          # una hoja a >= ~150 dpi; el único ticket con forma de hoja medido (CORD) tiene 1.2 Mpx
PAPEL_BANDAS = ((1.25, 1.322), (1.395, 1.43))  # alto/ancho de Carta (1.294) y A4 (1.414); deja libre el 4:3 de las fotos (1.333)


def papel_activo() -> bool:
    """``LEGERE_COMPUERTA_PAPEL=0`` devuelve la compuerta a correr la detección también en hojas Carta/A4."""
    return _entorno.booleano("LEGERE_COMPUERTA_PAPEL", True)


def es_hoja_de_papel(alto: int, ancho: int) -> bool:
    """Imagen con la forma y el tamaño de una hoja Carta/A4 escaneada o renderizada (>= ``PAPEL_MIN_MPX``). Un ticket
    térmico mide <= 80 mm: en una hoja así su texto no llega al 40 % del ancho que pide ``es_ticket_geometria``. Las
    fotos de celular (4:3, 3:2, 16:9) quedan fuera de las bandas."""
    if ancho <= 0 or alto * ancho < PAPEL_MIN_MPX * 1e6:
        return False
    q = alto / ancho
    return any(a <= q <= b for a, b in PAPEL_BANDAS)


def pasa_filtros_baratos(alto: int, ancho: int) -> bool:
    """Filtros SIN detectar que no cambian ninguna decisión de ``es_ticket_geometria`` en los bancos medidos:
    lado mínimo, página vertical y que no sea una hoja Carta/A4 grande (``benchmark/RESULTADOS-COMPUERTA-TICKETS.md``)."""
    if not (max(alto, ancho) >= LADO_MINIMO and alto >= DIR_MIN_ALTO_ANCHO * ancho):
        return False
    return not (papel_activo() and es_hoja_de_papel(alto, ancho))


def directo_activo() -> bool:
    """La ruta directa va ENCENDIDA por defecto; ``LEGERE_RECIBO_DIRECTO=0`` la apaga. Verificada de forma independiente
    (``benchmark/recibos/RESULTADOS-recibos3-oct23.md``, «Verificación independiente»)."""
    return _entorno.booleano("LEGERE_RECIBO_DIRECTO", True)


MIN_IMPORTES_CONFIRMA = 1     # tras la lectura directa: al menos un importe (miles o decimales de 2 cifras)


def confirma_activo() -> bool:
    """``LEGERE_RECIBO_CONFIRMAR=0`` apaga la confirmación por contenido de la ruta directa."""
    return _entorno.booleano("LEGERE_RECIBO_CONFIRMAR", True)


def confirma_ticket(lineas) -> bool:
    """Confirmación POR CONTENIDO de la lectura directa. La geometría de las cajas no separa un ticket de una carta
    fotografiada de lado y con letra chica (una carta sobre tela leyó 0.178 de CER por la ruta directa y 0.029 por la
    normal, con deskew); un ticket de compra siempre trae importes y una carta no. Sin importes la página NO se queda con
    la lectura directa: sigue su camino normal. En 251 disparos de CORD/WildReceipt solo 3 (1.2 %) no traen ninguno."""
    return indicadores(lineas)["importes"] >= MIN_IMPORTES_CONFIRMA


def rasgos_geometria(cajas, alto: int, ancho: int) -> dict:
    """Rasgos de escala libre de las cajas detectadas (cuadriláteros en px de la imagen)."""
    n = len(cajas)
    out = {"cajas": n, "cortas": 0.0, "derecha": 0.0, "cobertura": 0.0, "ancho_texto": 0.0, "centro_x": 0.0,
           "alto_ancho": alto / ancho if ancho else 0.0}
    if n < 3 or alto <= 0 or ancho <= 0:
        return out
    a = np.asarray(cajas, dtype=np.float64).reshape(-1, 4, 2)
    a = a[np.isfinite(a).all(axis=(1, 2))]            # NaN/inf no son geometría: restar inf-inf daba NaN y avisos
    if len(a) < 3:
        return out
    x0, x1 = a[:, :, 0].min(1), a[:, :, 0].max(1)
    y0, y1 = a[:, :, 1].min(1), a[:, :, 1].max(1)
    w, h = x1 - x0, y1 - y0
    ext = max(float(x1.max() - x0.min()), 1.0)
    out["ancho_texto"] = float(ext / ancho)
    out["centro_x"] = float(np.mean((x0 + x1) / 2) / ancho)
    out["cortas"] = float(np.mean(w / np.maximum(h, 1.0) < 4.5))
    out["cobertura"] = float((w * h).sum() / (alto * ancho))
    nx0 = (x0 - x0.min()) / ext
    nx1 = (x1 - x0.min()) / ext
    der = nx0 > 0.45
    if int(der.sum()) >= 3:
        hist, _ = np.histogram(nx1[der], bins=np.arange(0.0, 1.0001, 0.02))
        out["derecha"] = float(np.convolve(hist, np.ones(3), "same").max() / der.sum())
    return out


def es_ticket_geometria(rasgos: dict) -> bool:
    return (DIR_MIN_CAJAS <= rasgos["cajas"] <= DIR_MAX_CAJAS
            and DIR_MIN_COBERTURA <= rasgos["cobertura"] <= DIR_MAX_COBERTURA
            and rasgos["cortas"] >= DIR_MIN_CORTAS and rasgos["derecha"] >= DIR_MIN_DERECHA
            and rasgos["ancho_texto"] >= DIR_MIN_ANCHO and DIR_X_CENTRO[0] <= rasgos["centro_x"] <= DIR_X_CENTRO[1]
            and rasgos["alto_ancho"] >= DIR_MIN_ALTO_ANCHO)

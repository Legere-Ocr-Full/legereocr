"""Páginas sintéticas con verdad conocida para medir el control de calidad por página.

Todo se genera con PIL/cv2/numpy y semillas fijas: texto de relleno genérico (sin
documentos reales). Cada generador devuelve una imagen BGR uint8; ``degradar`` aplica una
causa conocida y devuelve la imagen más el texto esperado (para CER) cuando aplica.
"""

from __future__ import annotations

import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FUENTE = r"C:\Windows\Fonts\arial.ttf"
FUENTE_NEGRITA = r"C:\Windows\Fonts\arialbd.ttf"

_PALABRAS = (
    "informe acta reunion proyecto resultado servicio documento registro control "
    "sistema proceso periodo cantidad entrega revision solicitud respuesta archivo "
    "equipo trabajo mensual anual saldo cuenta oficina region plan avance estado "
    "detalle anexo copia original pagina seccion capitulo norma criterio valor total "
    "fecha numero codigo nombre lugar medida unidad grupo tarea meta objetivo "
    "analisis indicador muestra lote ciclo etapa fase turno visita reporte consulta"
).split()


def texto_de_relleno(semilla: int, lineas: int = 30, palabras_por_linea: int = 9) -> list[str]:
    rng = random.Random(semilla)
    salida = []
    for _ in range(lineas):
        n = rng.randint(palabras_por_linea - 2, palabras_por_linea + 2)
        frase = " ".join(rng.choice(_PALABRAS) for _ in range(n))
        salida.append(frase.capitalize() + (" " + str(rng.randint(10, 9999)) if rng.random() < .3 else ""))
    return salida


def pagina(semilla: int = 0, ancho: int = 1275, alto: int = 1650, cuerpo_px: int = 28,
           margen: int = 110, lineas: list[str] | None = None,
           titulo: str | None = "Informe de seguimiento") -> tuple[np.ndarray, list[str]]:
    """Página limpia ~150 DPI: título + párrafos. Devuelve (BGR, líneas esperadas)."""
    fuente = ImageFont.truetype(FUENTE, cuerpo_px)
    grande = ImageFont.truetype(FUENTE_NEGRITA, int(cuerpo_px * 1.5))
    img = Image.new("L", (ancho, alto), 244)
    d = ImageDraw.Draw(img)
    y = margen
    esperado: list[str] = []
    if titulo:
        d.text((margen, y), titulo, font=grande, fill=20)
        esperado.append(titulo)
        y += int(cuerpo_px * 3)
    paso = int(cuerpo_px * 1.55)
    if lineas is None:
        n = (alto - y - margen) // paso
        lineas = texto_de_relleno(semilla, lineas=n)
    for linea in lineas:
        if y + paso > alto - margen:
            break
        d.text((margen, y), linea, font=fuente, fill=25)
        esperado.append(linea)
        y += paso
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_GRAY2BGR), esperado


def en_blanco(semilla: int = 0, ancho: int = 1275, alto: int = 1650, variante: str = "limpia") -> np.ndarray:
    """Hoja sin contenido. Variantes: limpia | ruido | sombra | perforaciones | reverso."""
    rng = np.random.default_rng(semilla)
    g = np.full((alto, ancho), 244.0)
    if variante in ("ruido", "perforaciones", "reverso"):
        g += rng.normal(0, 3.0, g.shape)
    if variante == "sombra":
        g -= np.linspace(0, 28, ancho)[None, :]
    if variante == "perforaciones":
        for cy in (alto // 5, alto // 2, 4 * alto // 5):
            cv2.circle(g, (45, cy), 18, 60, -1)
    if variante == "reverso":
        # texto del reverso visto por transparencia: espejado, desenfocado y tenue
        base, _ = pagina(semilla + 77, ancho, alto)
        espejo = cv2.flip(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), 1).astype(np.float32)
        espejo = cv2.GaussianBlur(espejo, (0, 0), 2.2)
        g -= (244.0 - espejo) * 0.22
    g = np.clip(g, 0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def con_sello_y_firma(semilla: int = 0, ancho: int = 1275, alto: int = 1650) -> np.ndarray:
    """Hoja casi vacía con solo una firma garabateada y un sello circular tenue (NO es blanca)."""
    rng = np.random.default_rng(semilla)
    g = np.full((alto, ancho), 244, np.uint8)
    pts = np.cumsum(rng.normal(0, 9, (60, 2)), axis=0) + np.array([ancho * .45, alto * .7])
    cv2.polylines(g, [pts.astype(np.int32)], False, 40, 3, cv2.LINE_AA)
    cv2.circle(g, (int(ancho * .72), int(alto * .72)), 70, 120, 4, cv2.LINE_AA)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


# --------------------------------------------------------------------------- causas

def borrosa(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma)


def baja_resolucion(img: np.ndarray, factor: float) -> np.ndarray:
    """Reduce el tamaño (menos píxeles por letra) y lo deja chico, como un escaneo a pocos DPI."""
    h, w = img.shape[:2]
    return cv2.resize(img, (max(32, int(w * factor)), max(32, int(h * factor))), interpolation=cv2.INTER_AREA)


def ruidosa(img: np.ndarray, sigma: float, semilla: int = 0) -> np.ndarray:
    rng = np.random.default_rng(semilla)
    ruido = rng.normal(0, sigma, img.shape[:2])[..., None]
    sal = rng.random(img.shape[:2])
    r = img.astype(np.float32) + ruido
    r[sal < 0.012] = 0
    r[sal > 0.988] = 255
    return np.clip(r, 0, 255).astype(np.uint8)


def poco_contraste(img: np.ndarray, rango: float) -> np.ndarray:
    """Comprime el rango papel-tinta a ``rango`` niveles (tinta desvanecida / fotocopia pálida)."""
    papel = 244.0
    return np.clip(papel - (papel - img.astype(np.float32)) * (rango / 220.0), 0, 255).astype(np.uint8)


def torcida(img: np.ndarray, grados: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), grados, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(244, 244, 244))


def girada(img: np.ndarray, grados: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(img, k=-(grados // 90)))


def cortada(img: np.ndarray, fraccion: float, lado: str = "izquierda") -> np.ndarray:
    """Recorta una banda del lado indicado: el texto queda partido por el borde."""
    h, w = img.shape[:2]
    n = int(w * fraccion)
    return np.ascontiguousarray(img[:, n:] if lado == "izquierda" else img[:, :w - n])


def reescaneo(img: np.ndarray, semilla: int = 0) -> np.ndarray:
    """Otra pasada del escáner de la misma hoja: desplazamiento, giro mínimo, brillo y ruido."""
    rng = np.random.default_rng(semilla)
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), float(rng.uniform(-0.4, 0.4)), 1.0)
    m[:, 2] += rng.uniform(-4, 4, 2)
    r = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=(244, 244, 244))
    r = r.astype(np.float32) * float(rng.uniform(0.97, 1.03)) + rng.normal(0, 2.5, r.shape[:2])[..., None]
    return np.clip(r, 0, 255).astype(np.uint8)

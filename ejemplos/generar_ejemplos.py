"""Genera PDFs escaneados SINTÉTICOS de prueba (imagen sin capa de texto).

Seguridad: estos PDF se construyen aquí desde cero (texto renderizado + degradación
de escaneo) — son limpios por construcción, sin malware y sin un solo dato real. Todos
los nombres, números, NITs y montos son ficticios. Reproducible (semilla fija).

Uso:  .venv\\Scripts\\python.exe ejemplos\\generar_ejemplos.py
Salida: ejemplos\\*.pdf  (cada uno es 1 imagen escaneada por página, sin texto nativo)
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

AQUI = Path(__file__).resolve().parent
RNG = np.random.default_rng(42)  # determinista

# Fuente del sistema (Windows). Fallback a la default de PIL si no está.
def _fuente(tam: int) -> ImageFont.FreeTypeFont:
    for ruta in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(ruta).exists():
            return ImageFont.truetype(ruta, tam)
    return ImageFont.load_default()


def _lienzo(ancho=1654, alto=2339) -> Image.Image:  # ~A4 a 200 DPI
    return Image.new("RGB", (ancho, alto), (255, 255, 255))


def _texto(d: ImageDraw.ImageDraw, xy, txt, tam=30, negrita=False, gris=20):
    d.text(xy, txt, fill=(gris, gris, gris), font=_fuente(tam))


def acta_inicio() -> Image.Image:
    """Documento tipo acta con campos etiqueta/valor y un párrafo."""
    img = _lienzo()
    d = ImageDraw.Draw(img)
    _texto(d, (560, 70), "ACTA DE INICIO DEL CONTRATO", tam=40)
    campos = [
        ("Contrato No.", "ACME-2026-0457"),
        ("Fecha de suscripción", "15/03/2026"),
        ("Clase de Contrato", "PRESTACIÓN DE SERVICIOS PROFESIONALES"),
        ("Contratista", "Distribuidora Ejemplo S.A.S."),
        ("NIT", "900.123.456-7"),
        ("Valor total", "$ 78.450.000"),
        ("Plazo de ejecución", "Diez (10) meses"),
        ("Supervisor", "Oficina de Planeación Ejemplar"),
    ]
    y = 240
    for et, val in campos:
        _texto(d, (170, y), f"{et}:", tam=30)
        _texto(d, (640, y), val, tam=30)
        y += 64
    parrafo = (
        "En la ciudad de Villa Ejemplo, a los quince (15) días del mes de marzo\n"
        "de 2026, las partes acuerdan dar inicio a la ejecución del contrato de\n"
        "la referencia, conforme a la cláusula sexta y a los estudios previos que\n"
        "hacen parte integral del presente documento. El contratista declara\n"
        "conocer las obligaciones contractuales y el cronograma aprobado."
    )
    y += 40
    for linea in parrafo.split("\n"):
        _texto(d, (170, y), linea, tam=28)
        y += 50
    return img


def certificado() -> Image.Image:
    """Documento de párrafos (texto corrido)."""
    img = _lienzo()
    d = ImageDraw.Draw(img)
    _texto(d, (520, 90), "CERTIFICADO DE DISPONIBILIDAD", tam=40)
    _texto(d, (700, 150), "PRESUPUESTAL", tam=40)
    cuerpo = (
        "El suscrito Jefe de Presupuesto de la entidad Ejemplar certifica que\n"
        "existe disponibilidad presupuestal para atender el compromiso que se\n"
        "describe a continuación, con cargo al rubro de funcionamiento vigente.\n\n"
        "Objeto: Adquisición de elementos de oficina para la sede principal.\n"
        "Valor en letras: SETENTA Y OCHO MILLONES CUATROCIENTOS CINCUENTA MIL\n"
        "PESOS M/CTE ($ 78.450.000).\n\n"
        "El presente certificado se expide a solicitud del área de contratación\n"
        "y tiene una validez de treinta (30) días calendario."
    )
    y = 260
    for linea in cuerpo.split("\n"):
        _texto(d, (170, y), linea, tam=29)
        y += 56
    return img


def registro_tabla() -> Image.Image:
    """Documento con una tabla (ejercita orden de lectura y celdas)."""
    img = _lienzo()
    d = ImageDraw.Draw(img)
    _texto(d, (600, 80), "REGISTRO PRESUPUESTAL", tam=40)
    _texto(d, (170, 180), "Detalle de ítems del contrato ACME-2026-0457:", tam=28)
    cols = [("ÍTEM", 180), ("DESCRIPCIÓN", 380), ("CANTIDAD", 980), ("VALOR", 1250)]
    y0 = 260
    for et, x in cols:
        _texto(d, (x, y0), et, tam=28)
    d.line((160, y0 + 44, 1500, y0 + 44), fill=(60, 60, 60), width=2)
    filas = [
        ("1", "Resmas de papel carta", "120", "$ 2.400.000"),
        ("2", "Tóner para impresora", "30", "$ 6.300.000"),
        ("3", "Sillas ergonómicas", "45", "$ 18.000.000"),
        ("4", "Escritorios modulares", "20", "$ 14.750.000"),
        ("5", "Archivadores metálicos", "15", "$ 9.000.000"),
    ]
    y = y0 + 70
    for it, desc, cant, val in filas:
        _texto(d, (200, y), it, tam=27)
        _texto(d, (380, y), desc, tam=27)
        _texto(d, (1040, y), cant, tam=27)
        _texto(d, (1250, y), val, tam=27)
        y += 64
    d.line((160, y + 6, 1500, y + 6), fill=(60, 60, 60), width=2)
    _texto(d, (380, y + 24), "TOTAL", tam=28)
    _texto(d, (1250, y + 24), "$ 50.450.000", tam=28)
    return img


def degradar_escaneo(img: Image.Image, intensidad: float) -> Image.Image:
    """Simula un escaneo real: rotación leve, ruido, desenfoque y tono de papel."""
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    h, w = arr.shape[:2]
    # rotación leve (escaneo torcido)
    ang = float(RNG.uniform(-2.2, 2.2)) * intensidad
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    arr = cv2.warpAffine(arr, M, (w, h), borderValue=(255, 255, 255))
    # tono de papel (ligero amarilleo) + desenfoque
    arr = cv2.GaussianBlur(arr, (3, 3), 0.6 + intensidad)
    papel = np.array([245, 248, 252], dtype=np.float32)  # BGR
    arr = (arr.astype(np.float32) * (papel / 255.0)).clip(0, 255).astype(np.uint8)
    # ruido gaussiano
    ruido = RNG.normal(0, 6 + 10 * intensidad, arr.shape).astype(np.float32)
    arr = (arr.astype(np.float32) + ruido).clip(0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def a_pdf_imagen(img: Image.Image, destino: Path, calidad=80):
    """Embebe la imagen como JPEG en un PDF de 1 página, SIN capa de texto."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=calidad)
    buf.seek(0)
    Image.open(buf).convert("RGB").save(destino, format="PDF", resolution=200.0)


def main():
    AQUI.mkdir(exist_ok=True)
    docs = [
        ("acta_inicio_escaneada.pdf", acta_inicio(), 0.5),
        ("certificado_presupuestal_escaneado.pdf", certificado(), 0.8),
        ("registro_tabla_escaneado.pdf", registro_tabla(), 0.4),
        ("acta_inicio_escaneada_degradada.pdf", acta_inicio(), 1.4),
    ]
    for nombre, img, inten in docs:
        deg = degradar_escaneo(img, inten)
        destino = AQUI / nombre
        a_pdf_imagen(deg, destino)
        print(f"  {nombre}  ({destino.stat().st_size // 1024} KB)")
    print(f"Generados {len(docs)} PDF escaneados sintéticos en {AQUI}")


if __name__ == "__main__":
    main()

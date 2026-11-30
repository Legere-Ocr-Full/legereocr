"""Genera una FOTO DE CELULAR SINTÉTICA de una factura (la de la vitrina del README).

Seguridad: la factura se dibuja aquí desde cero y luego se «fotografía» (mesa, perspectiva, sombra, desenfoque y JPEG).
Todos los nombres, números, NIT y montos son ficticios. Reproducible (semilla fija).

Uso:  .venv\\Scripts\\python.exe ejemplos\\generar_foto_factura.py
Salida: ejemplos\\factura_foto.jpg y ejemplos\\factura_v2_escaneada.jpg (la versión 2, para `legere comparar`)
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RNG = np.random.default_rng(926)


def fuente(tam: int, negrita: bool = False) -> ImageFont.FreeTypeFont:
    nombres = (["arialbd.ttf", "calibrib.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"] if negrita
               else ["arial.ttf", "calibri.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf"])
    for carpeta in (r"C:\Windows\Fonts", "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/dejavu"):
        for n in nombres:
            p = Path(carpeta) / n
            if p.exists():
                return ImageFont.truetype(str(p), tam)
    return ImageFont.load_default()


def pesos(v: int) -> str:
    return "$ " + f"{v:,}".replace(",", ".")


ITEMS = [  # descripción, cantidad, valor unitario
    ("Resmas de papel carta", 40, 21_500),
    ("Tóner para impresora láser", 6, 289_000),
    ("Carpetas de archivo", 120, 1_850),
    ("Sillas ergonómicas", 4, 465_000),
    ("Marcadores borrables (caja)", 10, 18_900),
    ("Cajas de archivo inactivo", 30, 7_400),
]


def pagina(items=ITEMS, forma_pago: str = "Crédito a 30 días") -> Image.Image:
    W, H = 1275, 1650
    img = Image.new("RGB", (W, H), (250, 247, 238))
    d = ImageDraw.Draw(img)
    azul = (24, 54, 110)
    d.rectangle([70, 70, W - 70, 76], fill=azul)
    d.text((80, 100), "Distribuidora Ejemplo S.A.S.", font=fuente(44, True), fill=azul)
    d.text((80, 158), "NIT 900.123.456-7  ·  Calle 10 # 20-30, Villa Ejemplo", font=fuente(24), fill=(60, 60, 60))
    d.text((W - 80, 104), "FACTURA DE VENTA", font=fuente(30, True), fill=(20, 20, 20), anchor="ra")
    d.text((W - 80, 146), "N.º FE-0926", font=fuente(28), fill=(20, 20, 20), anchor="ra")

    y = 240
    campos = [("Fecha de emisión:", "15/03/2026"), ("Cliente:", "Comercializadora Muestra Ltda."),
              ("NIT del cliente:", "800.765.432-1"), ("Contrato:", "202600000926"), ("Forma de pago:", forma_pago)]
    for k, v in campos:
        d.text((80, y), k, font=fuente(26, True), fill=(30, 30, 30))
        d.text((380, y), v, font=fuente(26), fill=(30, 30, 30))
        y += 44

    y += 30
    cols = [80, 200, 650, 770, 1000, W - 80]
    d.rectangle([cols[0], y, cols[-1], y + 52], fill=(226, 232, 243))
    for x0, txt, der in ((cols[0] + 14, "Ítem", False), (cols[1] + 14, "Descripción", False), (cols[3] - 14, "Cant.", True),
                         (cols[4] - 14, "V. unitario", True), (cols[5] - 14, "Total", True)):
        d.text((x0, y + 12), txt, font=fuente(25, True), fill=azul, anchor="ra" if der else "la")
    y += 52
    subtotal = 0
    for i, (desc, cant, unit) in enumerate(items, 1):
        total = cant * unit
        subtotal += total
        d.line([cols[0], y + 54, cols[-1], y + 54], fill=(200, 200, 200), width=2)
        d.text((cols[0] + 14, y + 12), str(i), font=fuente(25), fill=(30, 30, 30))
        d.text((cols[1] + 14, y + 12), desc, font=fuente(25), fill=(30, 30, 30))
        d.text((cols[3] - 14, y + 12), str(cant), font=fuente(25), fill=(30, 30, 30), anchor="ra")
        d.text((cols[4] - 14, y + 12), pesos(unit), font=fuente(25), fill=(30, 30, 30), anchor="ra")
        d.text((cols[5] - 14, y + 12), pesos(total), font=fuente(25), fill=(30, 30, 30), anchor="ra")
        y += 54
    iva = round(subtotal * 0.19)
    y += 24
    for k, v, negrita in (("Subtotal", subtotal, False), ("IVA 19 %", iva, False), ("TOTAL A PAGAR", subtotal + iva, True)):
        d.text((cols[4] - 14, y), k, font=fuente(26, negrita), fill=(20, 20, 20), anchor="ra")
        d.text((cols[5] - 14, y), pesos(v), font=fuente(27, negrita), fill=(20, 20, 20), anchor="ra")
        y += 46

    y += 40
    d.text((80, y), "Observaciones:", font=fuente(25, True), fill=(30, 30, 30))
    d.text((80, y + 40), "Entrega en la sede principal. Garantía de doce (12) meses sobre las sillas.", font=fuente(24), fill=(40, 40, 40))
    d.text((80, y + 76), "Esta factura es un documento de ejemplo: todos sus datos son ficticios.", font=fuente(24), fill=(40, 40, 40))
    d.line([80, H - 190, 470, H - 190], fill=(60, 60, 60), width=2)
    d.text((80, H - 178), "Firma y sello", font=fuente(22), fill=(80, 80, 80))
    return img


def foto(pag: Image.Image) -> np.ndarray:
    p = cv2.cvtColor(np.asarray(pag), cv2.COLOR_RGB2BGR).astype(np.float32)
    p += RNG.normal(0, 3.0, p.shape).astype(np.float32)  # fibra del papel
    h, w = p.shape[:2]
    W, H = 1700, 2150
    # Mesa de madera: vetas horizontales suaves + ruido
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    veta = 10 * np.sin(yy / 23.0 + 3 * np.sin(xx / 310.0)) + 6 * np.sin(yy / 7.0)
    mesa = np.dstack([62 + veta, 92 + veta, 128 + veta]) + RNG.normal(0, 4, (H, W, 3))
    # Perspectiva: la hoja vista un poco desde abajo y girada
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[300, 170], [1430, 245], [1520, 1985], [170, 1915]])
    M = cv2.getPerspectiveTransform(src, dst)
    hoja = cv2.warpPerspective(p, M, (W, H), flags=cv2.INTER_CUBIC)
    mascara = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H))
    mascara = cv2.GaussianBlur(mascara, (5, 5), 0)[..., None]
    sombra_hoja = cv2.GaussianBlur(cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H)), (0, 0), 18)[..., None]
    img = mesa * (1 - 0.45 * np.clip(np.roll(sombra_hoja, (14, 10), (0, 1)), 0, 1))  # sombra de la hoja sobre la mesa
    img = img * (1 - mascara) + hoja * mascara
    # Luz: sombra diagonal de la mano/celular + viñeta
    luz = 1 - 0.38 * np.clip((xx * 0.55 + yy * 0.85 - 1500) / 900.0, 0, 1)
    vin = 1 - 0.22 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    img = img * (luz * vin)[..., None]
    img = img * np.float32([0.93, 0.98, 1.04])  # balance de blancos cálido
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (0, 0), 1.1)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR)


# Versión 2 de la misma factura (para `legere comparar`): 6 sillas en vez de 4 y crédito a 60 días; los totales cambian solos.
ITEMS_V2 = [(d, 6 if d == "Sillas ergonómicas" else c, u) for d, c, u in ITEMS]


def escaneo(pag: Image.Image) -> np.ndarray:
    """Escaneo plano: un poco girado, con ruido y JPEG (sin mesa ni perspectiva)."""
    p = cv2.cvtColor(np.asarray(pag), cv2.COLOR_RGB2BGR).astype(np.float32)
    p = np.clip(p * 0.97 + 4 + RNG.normal(0, 4.0, p.shape), 0, 255).astype(np.uint8)
    h, w = p.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0.6, 1.0)
    p = cv2.warpAffine(p, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(245, 245, 245))
    ok, jpg = cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR)


if __name__ == "__main__":
    salida = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "factura_foto.jpg"
    cv2.imencode(".jpg", foto(pagina()), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tofile(str(salida))
    print("escrito", salida)
    if len(sys.argv) == 1:  # sin argumentos también escribe la versión 2, escaneada (va después: no altera la foto)
        v2 = salida.with_name("factura_v2_escaneada.jpg")
        cv2.imencode(".jpg", escaneo(pagina(ITEMS_V2, "Crédito a 60 días")), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(v2))
        print("escrito", v2)

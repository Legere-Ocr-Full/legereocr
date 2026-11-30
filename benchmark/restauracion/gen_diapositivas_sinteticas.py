"""Banco sintetico de diapositivas y portadas (semilla fija). Uso: SEMILLA=n python gen_diapositivas_sinteticas.py carpeta [n]"""
import sys, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os; SEM=int(os.environ.get("SEMILLA","20261026")); random.seed(SEM); np.random.seed(SEM)
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 72
FD = 'C:/Windows/Fonts/'
FUENTES = ['arial.ttf', 'arialbd.ttf', 'times.ttf', 'calibri.ttf', 'verdana.ttf', 'georgia.ttf']
PAL = [((20, 40, 90), (60, 120, 200)), ((120, 20, 30), (220, 80, 60)), ((10, 90, 70), (120, 200, 150)), ((250, 250, 250), (200, 210, 230)),
       ((40, 40, 40), (110, 110, 120)), ((250, 235, 190), (240, 170, 80)), ((70, 20, 110), (200, 120, 220)), ((255, 255, 255), (255, 255, 255))]
TIT = ['Resumen del proyecto', 'Plan de trabajo', 'Resultados del trimestre', 'Objetivos y alcance', 'Riesgos principales', 'Conclusiones',
       'Metodologia', 'Presupuesto estimado', 'Cronograma general', 'Equipo y roles']
VIN = ['Mejorar la calidad del servicio al cliente', 'Reducir los tiempos de entrega en un veinte por ciento', 'Capacitar al personal en nuevas herramientas',
       'Revisar los indicadores cada mes', 'Documentar los procesos principales', 'Evaluar proveedores alternativos', 'Coordinar con las areas de apoyo',
       'Informe 202600000926 aprobado por el comite']
def fuente(tam, i=None):
    for _ in range(5):
        try: return ImageFont.truetype(FD + (FUENTES[i] if i is not None else random.choice(FUENTES)), tam)
        except OSError: pass
    return ImageFont.load_default()
def grad(w, h, c1, c2, modo):
    x = np.linspace(0, 1, w)[None, :]; y = np.linspace(0, 1, h)[:, None]
    t = {'h': x + 0 * y, 'v': y + 0 * x, 'd': (x + y) / 2, 'r': np.clip(np.hypot(x - .5, y - .5) * 1.4, 0, 1)}[modo]
    a = np.array(c1, float); b = np.array(c2, float)
    return Image.fromarray((a + (b - a) * t[..., None]).astype(np.uint8))
def lum(c): return .3 * c[0] + .59 * c[1] + .11 * c[2]
for n in range(N):
    W, H = random.choice([(1280, 720), (1600, 900), (1024, 768), (1920, 1080), (800, 1100)])
    c1, c2 = random.choice(PAL)
    im = grad(W, H, c1, c2, random.choice('hvdr')); d = ImageDraw.Draw(im)
    fg = (20, 20, 20) if lum(np.array(c1) * .5 + np.array(c2) * .5) > 140 else (245, 245, 245)
    portada = n % 4 == 0
    if random.random() < .6:
        for _ in range(random.randint(1, 4)):
            x0, y0 = random.randint(0, W - 100), random.randint(0, H - 100); x1, y1 = x0 + random.randint(80, W // 3), y0 + random.randint(60, H // 3)
            col = tuple(random.randint(30, 230) for _ in range(3))
            (d.ellipse if random.random() < .5 else d.rectangle)([x0, y0, x1, y1], fill=col, outline=fg, width=3)
    if random.random() < .5:
        pw, ph = random.randint(W // 5, W // 3), random.randint(H // 4, H // 2); px, py = random.randint(W // 2, W - pw - 10), random.randint(H // 3, H - ph - 10)
        foto = (np.random.rand(ph, pw, 3) * 120 + 60 + np.linspace(0, 70, pw)[None, :, None]).clip(0, 255).astype(np.uint8)
        im.paste(Image.fromarray(foto), (px, py)); d.rectangle([px, py, px + pw, py + ph], outline=fg, width=4)
    ft = fuente(int(H * (.11 if portada else .075)), random.choice([1, 1, 4, 5]))
    ty = int(H * (.35 if portada else .06)); d.text((int(W * .06), ty), random.choice(TIT), fill=fg, font=ft)
    if portada:
        d.text((int(W * .06), ty + int(H * .17)), 'Presentacion ejecutiva 2026', fill=fg, font=fuente(int(H * .045), 0))
    else:
        fv = fuente(int(H * random.choice([.04, .05])), random.choice([0, 3, 4]))
        y = int(H * .22)
        for v in random.sample(VIN, random.randint(3, 6)):
            d.text((int(W * .08), y), '\u2022 ' + v, fill=fg, font=fv); y += int(H * .11)
            if y > H * .9: break
    if random.random() < .4:
        d.text((int(W * .75), int(H * .93)), 'Pagina %d' % n, fill=fg, font=fuente(int(H * .028), 0))
    im.save('%s/dia_%03d.png' % (out, n))
print('ok', N)

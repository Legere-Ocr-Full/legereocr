"""Latencia (p50/p90/p99) y páginas por minuto del servicio con 1/2/4/8 clientes simultáneos.

Páginas SINTÉTICAS (PIL, A4 a 200 DPI, ~34 renglones): nada de corpus real. Cada cliente manda
páginas sueltas por el modo síncrono y espera la respuesta antes de mandar la siguiente.

Uso (siempre bajo el tope de memoria):
  python -I benchmark/con_tope.py --gb 8 -- ^
      .venv/Scripts/python.exe benchmark/servicio/medir.py --trabajadores 3 --salida r.json
  ... medir.py --paddle http://127.0.0.1:8781/ocr --salida p.json   (servicio de PaddleX ya levantado)
"""

from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

PALABRAS = ("el contrato de prestacion de servicios profesionales celebrado entre las partes establece "
            "que el valor total sera pagado en cuotas mensuales previa presentacion del informe de "
            "actividades y la certificacion de cumplimiento expedida por el supervisor designado").split()


def paginas_sinteticas(n: int) -> list[bytes]:
    from PIL import Image, ImageDraw, ImageFont
    try:
        fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 30)
        titulo = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 40)
    except OSError:
        fuente = titulo = ImageFont.load_default()
    salida = []
    for k in range(n):
        img = Image.new("L", (1654, 2339), 255)
        d = ImageDraw.Draw(img)
        d.text((150, 140), f"CONTRATO No. 202600000926 - HOJA {k + 1}", fill=0, font=titulo)
        for i in range(34):
            palabras = [PALABRAS[(k * 7 + i * 5 + j) % len(PALABRAS)] for j in range(11)]
            d.text((150, 260 + i * 58), " ".join(palabras).capitalize() + f" {1000 * k + i}.", fill=0, font=fuente)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        salida.append(buf.getvalue())
    return salida


class Cliente:
    def __init__(self, url: str, paddle: bool):
        u = urlparse(url)
        self.host, self.puerto, self.ruta, self.paddle = u.hostname, u.port, u.path, paddle

    def ocr(self, png: bytes) -> tuple[bool, str]:
        c = http.client.HTTPConnection(self.host, self.puerto, timeout=600)
        try:
            if self.paddle:
                cuerpo = json.dumps({"file": base64.b64encode(png).decode(), "fileType": 1,
                                     "useDocUnwarping": False, "visualize": False}).encode()   # Legere no endereza ni dibuja
                c.request("POST", self.ruta, body=cuerpo, headers={"Content-Type": "application/json"})
            else:
                c.request("POST", self.ruta, body=png, headers={"Content-Type": "image/png"})
            r = c.getresponse()
            datos = r.read()
            if self.paddle:
                ok = r.status == 200 and json.loads(datos).get("errorCode") == 0
                texto = " ".join(json.loads(datos)["result"]["ocrResults"][0]["prunedResult"]["rec_texts"]) if ok else ""
            else:
                ok, texto = r.status == 200, datos.decode("utf-8", "replace")
            return ok, texto
        finally:
            c.close()


def esperar_salud(puerto: int, plazo: float, ruta: str = "/salud") -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < plazo:
        try:
            c = http.client.HTTPConnection("127.0.0.1", puerto, timeout=2)
            c.request("GET", ruta)
            if c.getresponse().status == 200:
                return time.perf_counter() - t0
        except OSError:
            pass
        time.sleep(0.2)
    raise RuntimeError("el servicio no quedó listo")


def nivel(cliente: Cliente, paginas: list[bytes], n: int, por_cliente: int) -> dict:
    def uno(i):
        lat, errores = [], 0
        for j in range(por_cliente):
            t0 = time.perf_counter()
            ok, texto = cliente.ocr(paginas[(i * por_cliente + j) % len(paginas)])
            lat.append(time.perf_counter() - t0)
            errores += (not ok) or ("202600000926" not in texto)
        return lat, errores
    t0 = time.perf_counter()
    with ThreadPoolExecutor(n) as ex:
        res = list(ex.map(uno, range(n)))
    pared = time.perf_counter() - t0
    lat = sorted(x for l, _ in res for x in l)
    q = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))]  # noqa: E731
    return {"clientes": n, "peticiones": len(lat), "errores": sum(e for _, e in res),
            "p50": round(q(0.5), 3), "p90": round(q(0.9), 3), "p99": round(q(0.99), 3),
            "media": round(statistics.mean(lat), 3), "pared_s": round(pared, 2),
            "paginas_min": round(len(lat) / pared * 60, 1)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--trabajadores", type=int, default=1)
    p.add_argument("--puerto", type=int, default=8770)
    p.add_argument("--clientes", default="1,2,4,8")
    p.add_argument("--por-cliente", type=int, default=6)
    p.add_argument("--paddle", help="URL del endpoint OCR de PaddleX ya levantado")
    p.add_argument("--cli", action="store_true", help="mide también el arranque en frío de la CLI")
    p.add_argument("--salida", required=True)
    a = p.parse_args()
    paginas = paginas_sinteticas(8)
    resultado: dict = {"motor": "paddle" if a.paddle else "legere", "trabajadores": a.trabajadores,
                       "paginas_px": "1654x2339", "niveles": []}
    proc = None
    if a.paddle:
        cliente = Cliente(a.paddle, paddle=True)
    else:
        env = dict(os.environ, LEGERE_SERVICIO_TASA="0", LEGERE_SERVICIO_COLA="64")
        t0 = time.perf_counter()
        proc = subprocess.Popen([sys.executable, "-m", "legereocr.servicio", "--puerto", str(a.puerto),
                                 "--trabajadores", str(a.trabajadores)], env=env,
                                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        resultado["arranque_s"] = round(esperar_salud(a.puerto, 300), 2)
        cliente = Cliente(f"http://127.0.0.1:{a.puerto}/v1/sincrono/texto", paddle=False)
    try:
        # calentamiento: que cada trabajador ya haya hecho una página
        t0 = time.perf_counter()
        ok, _ = cliente.ocr(paginas[0])
        resultado["primera_peticion_s"] = round(time.perf_counter() - t0, 3)
        with ThreadPoolExecutor(max(2, a.trabajadores * 2)) as ex:
            list(ex.map(cliente.ocr, paginas[: max(2, a.trabajadores * 2)]))
        for n in (int(x) for x in a.clientes.split(",")):
            r = nivel(cliente, paginas, n, a.por_cliente)
            resultado["niveles"].append(r)
            print(json.dumps(r), flush=True)
        if a.cli:
            legere = Path(sys.executable).with_name("legere.exe")
            tmp = Path(a.salida).with_suffix(".pagina.png")
            tmp.write_bytes(paginas[0])
            tiempos = []
            for _ in range(3):
                t0 = time.perf_counter()
                subprocess.run([str(legere), "texto", str(tmp)], capture_output=True, check=True)
                tiempos.append(round(time.perf_counter() - t0, 2))
            resultado["cli_pagina_s"] = tiempos
            tmp.unlink()
    finally:
        if proc is not None:
            proc.send_signal(signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGINT)
            try:
                proc.wait(60)
                resultado["apagado"] = "ordenado"
            except subprocess.TimeoutExpired:
                proc.kill()
                resultado["apagado"] = "kill"
    Path(a.salida).write_text(json.dumps(resultado, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in resultado.items() if k != "niveles"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

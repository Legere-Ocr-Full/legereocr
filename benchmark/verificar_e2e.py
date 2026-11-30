"""Verificación end-to-end de las salidas sobre documentos reales propios.

Ejecuta el CLI real (``python -m legereocr.cli`` en subprocess, sin mocks) sobre
el acta del smoke test y un JPG propio, y comprueba:

a. ``pdf``: el PDF buscable extrae el texto esperado (tildes incluidas), el
   render visual es idéntico al original (diferencia media < 1 nivel de gris)
   y las cajas de 5 palabras clave extraídas del PDF caen donde el JSON
   canónico dice (tolerancia 15 % de la altura de línea). El mapeo px→pt del
   hit-test es INDEPENDIENTE del paquete (``x·72/dpi`` + volteo Y con el alto
   real de la página): valida de verdad deskew/rotación/y-flip/dpi.
b. ``layout``: las parejas etiqueta/valor del acta comparten fila visual.
c. ``ocr --json`` + ``info``: exit 0, JSON canónico válido con tildes.
d. ``pdf`` sobre un JPG real: PDF buscable construido desde la imagen.

Resultado: ``benchmark/salidas/verificacion.json`` (booleano + métrica por
chequeo, tiempos y rutas de evidencia). Exit 0 si TODO pasa; 1 si algo falla.

Las rutas de los documentos REALES y sus contenidos esperados NO viven en este
archivo versionable (política del repo): se cargan de
``benchmark/validacion/rutas_locales.json`` (carpeta gitignorada).

Uso (desde la raíz del repo):  .venv\\Scripts\\python.exe benchmark\\verificar_e2e.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
PYTHON = RAIZ / ".venv" / "Scripts" / "python.exe"
SALIDAS = RAIZ / "benchmark" / "salidas"
RUTAS_LOCALES = RAIZ / "benchmark" / "validacion" / "rutas_locales.json"

# Claves obligatorias de rutas_locales.json: "acta" (PDF escaneado real del
# smoke test) y "jpg" (imagen real de la carpeta local de datos); "acta_palabras_clave"
# (5 palabras de la página 1 para el hit-test: número de contrato, tilde
# mayúscula, fecha con barras, tilde minúscula y pie de página),
# "acta_parejas_layout" (parejas etiqueta/valor que comparten fila visual) y
# "acta_texto_esperado" (subcadenas que el PDF buscable debe extraer).
_CLAVES_LOCALES = ("acta", "jpg", "acta_palabras_clave",
                   "acta_parejas_layout", "acta_texto_esperado")
TOLERANCIA_HIT = 0.15          # fracción de la altura de línea (en pt)
UMBRAL_DIFF_GRIS = 1.0         # niveles de gris (0-255) de diferencia media


def cargar_rutas_locales() -> dict:
    """Rutas/contenidos de los documentos reales desde el JSON gitignorado."""
    try:
        config = json.loads(RUTAS_LOCALES.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(
            f"Falta o es ilegible {RUTAS_LOCALES} ({exc}). Crear el JSON con "
            f"las claves {list(_CLAVES_LOCALES)} apuntando a los documentos "
            "reales de la carpeta local de datos (esa carpeta está gitignorada).")
    faltantes = [clave for clave in _CLAVES_LOCALES if not config.get(clave)]
    if faltantes:
        raise SystemExit(f"{RUTAS_LOCALES} sin las claves: {faltantes}")
    return config


def correr_cli(nombre: str, args: list[str], tiempos: dict,
               stdout_a: Path | None = None) -> subprocess.CompletedProcess:
    """Corre ``legere`` real en subprocess midiendo el tiempo de pared."""
    t0 = time.perf_counter()
    resultado = subprocess.run(
        [str(PYTHON), "-m", "legereocr.cli", *args], cwd=RAIZ,
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    tiempos[nombre] = round(time.perf_counter() - t0, 2)
    if stdout_a is not None:
        stdout_a.write_text(resultado.stdout, encoding="utf-8", newline="\n")
    return resultado


def render_gris(ruta: Path, indice: int = 0, escala: float = 150.0 / 72.0) -> np.ndarray:
    pdf = pdfium.PdfDocument(str(ruta))
    try:
        pil = pdf[indice].render(scale=escala).to_pil().convert("L")
        return np.asarray(pil, dtype=np.float64)
    finally:
        pdf.close()


def union_cajas(cajas: list[tuple]) -> tuple[float, float, float, float]:
    return (min(c[0] for c in cajas), min(c[1] for c in cajas),
            max(c[2] for c in cajas), max(c[3] for c in cajas))


def hits_pdf(textpage, texto: str) -> list[tuple[float, float, float, float]]:
    """Cajas (x0, y_abajo, x1, y_arriba) en pt de cada ocurrencia de ``texto``."""
    buscador = textpage.search(texto, match_case=True, match_whole_word=True)
    resultado = []
    while (hit := buscador.get_next()) is not None:
        i0, n = hit
        resultado.append(union_cajas(
            [textpage.get_charbox(i, loose=True) for i in range(i0, i0 + n)]))
    return resultado


def hit_test(pagina_json: dict, ruta_pdf: Path, palabras_clave: list[str]) -> dict:
    """Compara las cajas de las palabras clave del PDF contra el JSON canónico.

    Mapeo independiente del paquete: ``pt = px · 72/dpi_efectivo`` y volteo Y
    con el alto REAL de la página del PDF (no el del diagnóstico). Para cada
    instancia canónica se exige un hit del PDF cuya desviación máxima por
    borde sea <= 15 % de la altura de su línea; además el número de hits debe
    coincidir con el de instancias.
    """
    dpi = float(pagina_json["diagnostico"]["dpi_efectivo"])
    factor = 72.0 / dpi
    pdf = pdfium.PdfDocument(str(ruta_pdf))
    try:
        _, alto_pt = pdf[0].get_size()
        textpage = pdf[0].get_textpage()
        palabras = [(w["texto"], w["caja"], l["caja"])
                    for l in pagina_json["lineas"] for w in l["palabras"]]
        detalle, todas_ok, desv_max = [], True, 0.0
        for clave in palabras_clave:
            instancias = [(cw, cl) for t, cw, cl in palabras if t == clave]
            hits = hits_pdf(textpage, clave)
            conteo_ok = bool(instancias) and len(hits) == len(instancias)
            por_instancia = []
            for caja_w, caja_l in instancias:
                esperada = (caja_w[0] * factor, alto_pt - caja_w[3] * factor,
                            caja_w[2] * factor, alto_pt - caja_w[1] * factor)
                tolerancia = TOLERANCIA_HIT * (caja_l[3] - caja_l[1]) * factor
                desv = min((max(abs(r - e) for r, e in zip(h, esperada))
                            for h in hits), default=float("inf"))
                por_instancia.append({"desviacion_pt": round(desv, 3),
                                      "tolerancia_pt": round(tolerancia, 2),
                                      "ok": desv <= tolerancia})
                desv_max = max(desv_max, desv)
            ok = conteo_ok and all(i["ok"] for i in por_instancia)
            todas_ok &= ok
            detalle.append({"palabra": clave, "instancias": len(instancias),
                            "hits_pdf": len(hits), "ok": ok,
                            "por_instancia": por_instancia})
        return {"ok": todas_ok, "desviacion_max_pt": round(desv_max, 3),
                "tolerancia": f"{TOLERANCIA_HIT:.0%} de la altura de línea",
                "palabras": detalle}
    finally:
        pdf.close()


def filas_con_parejas(layout: str, parejas: list[list[str]]) -> dict:
    """Cada pareja etiqueta/valor del acta debe compartir fila visual del layout."""
    filas = layout.splitlines()
    detalle = {}
    for etiqueta, valor in parejas:
        detalle[f"{etiqueta} / {valor}"] = any(
            etiqueta in fila and valor in fila for fila in filas)
    return {"ok": all(detalle.values()), "parejas": detalle}


def main() -> int:
    config = cargar_rutas_locales()
    acta, jpg = Path(config["acta"]), Path(config["jpg"])
    SALIDAS.mkdir(parents=True, exist_ok=True)
    tiempos: dict[str, float] = {}
    chequeos: dict[str, dict] = {}

    # ---- c2. legere info -----------------------------------------------------
    info = correr_cli("info_s", ["info"], tiempos)
    chequeos["info_exit_0"] = {"ok": info.returncode == 0,
                               "exit": info.returncode,
                               "muestra_perfil": "Perfil auto resuelto" in info.stdout}

    # ---- c1. legere ocr --json --resumen ------------------------------------
    ruta_json = SALIDAS / "acta.json"
    ocr = correr_cli("ocr_s", ["ocr", str(acta), "--json", str(ruta_json),
                               "--resumen"], tiempos)
    try:
        documento = json.loads(ruta_json.read_text(encoding="utf-8"))
        texto_p1 = " ".join(l["texto"] for l in documento["paginas"][0]["lineas"])
        json_valido, con_tildes = True, "PRESTACIÓN" in texto_p1
    except (OSError, json.JSONDecodeError, KeyError):
        documento, json_valido, con_tildes = None, False, False
    chequeos["ocr_json_valido_con_tildes"] = {
        "ok": ocr.returncode == 0 and json_valido and con_tildes,
        "exit": ocr.returncode, "json_valido": json_valido,
        "PRESTACIÓN_en_texto": con_tildes,
        "paginas": len(documento["paginas"]) if documento else 0}

    # ---- a. legere pdf + extracción + visual + hit-test ----------------------
    ruta_buscable = SALIDAS / "acta_buscable.pdf"
    pdf_cmd = correr_cli("pdf_s", ["pdf", str(acta), "-o", str(ruta_buscable)],
                         tiempos)
    chequeos["pdf_exit_0"] = {"ok": pdf_cmd.returncode == 0, "exit": pdf_cmd.returncode}

    pdf = pdfium.PdfDocument(str(ruta_buscable))
    try:
        texto_pdf = pdf[0].get_textpage().get_text_bounded()
    finally:
        pdf.close()
    esperadas = list(config["acta_texto_esperado"])
    presentes = {clave: clave in texto_pdf for clave in esperadas}
    chequeos["pdf_texto_extraible"] = {"ok": all(presentes.values()),
                                       "chars_pagina_1": len(texto_pdf),
                                       "contiene": presentes}

    antes, despues = render_gris(acta), render_gris(ruta_buscable)
    diff = np.abs(antes - despues) if antes.shape == despues.shape else None
    diff_media = float(diff.mean()) if diff is not None else float("inf")
    chequeos["pdf_render_identico"] = {
        "ok": diff_media < UMBRAL_DIFF_GRIS,
        "diff_media_niveles_gris": round(diff_media, 6),
        "diff_max": float(diff.max()) if diff is not None else None,
        "umbral": UMBRAL_DIFF_GRIS}

    chequeos["pdf_hit_test_palabras"] = (
        hit_test(documento["paginas"][0], ruta_buscable,
                 config["acta_palabras_clave"]) if documento
        else {"ok": False, "motivo": "sin JSON canónico"})

    # ---- b. legere layout ----------------------------------------------------
    ruta_layout = SALIDAS / "acta_layout.txt"
    layout_cmd = correr_cli("layout_s", ["layout", str(acta)], tiempos,
                            stdout_a=ruta_layout)
    parejas = filas_con_parejas(ruta_layout.read_text(encoding="utf-8"),
                                config["acta_parejas_layout"])
    chequeos["layout_parejas_misma_fila"] = {
        "ok": layout_cmd.returncode == 0 and parejas["ok"],
        "exit": layout_cmd.returncode, **parejas}

    # ---- d. legere pdf sobre JPG real ---------------------------------------
    ruta_jpg_pdf = SALIDAS / "jpg_buscable.pdf"
    jpg_cmd = correr_cli("jpg_pdf_s", ["pdf", str(jpg), "-o", str(ruta_jpg_pdf)],
                         tiempos)
    with Image.open(jpg) as imagen:
        px = imagen.size
        dpi_jpg = float((imagen.info.get("dpi") or (300, 300))[0])
    pdf = pdfium.PdfDocument(str(ruta_jpg_pdf))
    try:
        ancho_pt, alto_pt = pdf[0].get_size()
        texto_jpg = pdf[0].get_textpage().get_text_bounded()
        n_paginas_jpg = len(pdf)
    finally:
        pdf.close()
    tam_esperado = (px[0] * 72.0 / dpi_jpg, px[1] * 72.0 / dpi_jpg)
    tam_ok = (abs(ancho_pt - tam_esperado[0]) < 1.0
              and abs(alto_pt - tam_esperado[1]) < 1.0)
    chequeos["jpg_pdf_buscable"] = {
        "ok": (jpg_cmd.returncode == 0 and n_paginas_jpg == 1
               and len(texto_jpg) > 100 and tam_ok),
        "exit": jpg_cmd.returncode, "chars_capa_texto": len(texto_jpg),
        "tamano_pt": [round(ancho_pt, 2), round(alto_pt, 2)],
        "tamano_esperado_pt": [round(v, 2) for v in tam_esperado],
        "pagina_del_tamano_de_la_imagen": tam_ok}

    # ---- informe -------------------------------------------------------------
    todo_ok = all(c["ok"] for c in chequeos.values())
    informe = {
        "fecha": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ok_global": todo_ok,
        "documentos": {"acta": str(acta), "jpg": str(jpg)},
        "evidencia": {nombre: str(SALIDAS / nombre) for nombre in
                      ("acta.json", "acta_buscable.pdf", "acta_layout.txt",
                       "jpg_buscable.pdf")},
        "tiempos_s": tiempos,
        "chequeos": chequeos,
    }
    destino = SALIDAS / "verificacion.json"
    destino.write_text(json.dumps(informe, ensure_ascii=False, indent=1) + "\n",
                       encoding="utf-8", newline="\n")
    print(f"{'OK' if todo_ok else 'FALLO'} -> {destino}")
    for nombre, chequeo in chequeos.items():
        print(f"  [{'x' if chequeo['ok'] else ' '}] {nombre}")
    return 0 if todo_ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())

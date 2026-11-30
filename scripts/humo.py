"""Smoke test end-to-end del pipeline OCR sobre UN PDF escaneado (por defecto, uno de ``ejemplos/``).

Demuestra la cadena completa con los modelos ya descargados en ``modelos/``:

    render (pypdfium2, ~200 DPI) -> preprocesado DBNet -> det_mobile (ONNX)
    -> postprocesado DB (binarizar/contornos/unclip) -> recortes por perspectiva
    -> rec_latin (ONNX, lotes por aspect ratio) -> CTC greedy con charset latin

Convenciones verificadas contra las fuentes primarias:

* Canales **BGR** (convención cv2): PaddleOCR entrena det y rec con
  ``DecodeImage img_mode: BGR`` y RapidOCR alimenta la salida BGR de su
  ``LoadImage``; pypdfium2 entrega RGB vía PIL, así que aquí se invierte.
* Det (PP-OCRv5_mobile_det.yml oficial): ``NormalizeImage`` con
  mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225] sobre el array BGR/255
  (los valores son los de ImageNet pero se aplican SIN reordenar canales);
  lado máximo 960 con redondeo a múltiplo de 32.
* Post DB (PP-OCRv5 oficial): umbral binario 0.3, score de caja >= 0.6
  (media del mapa de probabilidad dentro de la caja, "fast"), unclip 1.5.
  Implementación mínima sin pyclipper: distancia = area*ratio/perímetro y
  expansión del minAreaRect (equivalente exacto para cajas rectangulares).
* Rec: alto 48, ancho por lote = 48 * max(aspect ratio del lote, 320/48),
  normalización simétrica (x/255 - 0.5)/0.5, BGR.
* CTC: la cabeza tiene len(charset)+2 clases -> blank=0, charset=1..N,
  espacio=N+1 (``use_space_char`` de PaddleOCR). Se verifica contra la shape
  real de salida y se ajusta si el artefacto trae otra convención.

Uso:
    .venv\\Scripts\\python.exe scripts\\humo.py [ruta_pdf]

Sin argumento, el PDF se resuelve desde ``LEGERE_HUMO_PDF``, desde la clave
``"acta"`` de ``benchmark/validacion/rutas_locales.json`` (gitignorado) o, si
no hay ninguna, es ``ejemplos/acta_inicio_escaneada.pdf``.

Los modelos pasan por la MISMA resolución de variantes que producción
(``perfiles.resolver_perfil`` + ``motores.sesiones.resolver_ruta_modelo``):
con ``LEGERE_INT8=1`` (opt-in explícito; la auto-activación por VNNI quedó
retirada) el humo ejercita los ``*_int8.onnx`` y la línea "Modelos:" deja
constancia de la variante usada.

Escribe la evidencia en ``benchmark/humo/resultado.json`` e imprime las
líneas reconocidas con su confianza. Sale con código != 0 si el resultado
no alcanza el criterio mínimo (10 líneas con texto y confianza media > 0.7).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))  # permite ejecutar el script sin instalar el paquete

from legereocr.motores.descarga import ruta_modelo  # noqa: E402
from legereocr.motores.sesiones import resolver_ruta_modelo  # noqa: E402
from legereocr.perfiles import resolver_perfil  # noqa: E402

# PDF por defecto: un escaneo sin texto nativo extraíble. Se resuelve desde la
# variable de entorno LEGERE_HUMO_PDF, desde la clave "acta" de
# benchmark/validacion/rutas_locales.json (gitignorado) o, en su defecto, el
# ejemplo sintético ejemplos/acta_inicio_escaneada.pdf.
VAR_PDF_HUMO = "LEGERE_HUMO_PDF"
RUTAS_LOCALES = RAIZ / "benchmark" / "validacion" / "rutas_locales.json"


def pdf_defecto() -> str | None:
    """Ruta del PDF de referencia del humo."""
    crudo = os.environ.get(VAR_PDF_HUMO, "").strip()
    if crudo:
        return crudo
    try:
        config = json.loads(RUTAS_LOCALES.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    acta = config.get("acta") if isinstance(config, dict) else None
    if acta:
        return str(acta)
    ejemplo = RAIZ / "ejemplos" / "acta_inicio_escaneada.pdf"
    return str(ejemplo) if ejemplo.is_file() else None

DPI = 200
# Det: parámetros del PP-OCRv5_mobile_det.yml oficial de PaddleOCR.
DET_LADO_MAX = 960
DET_MEAN_LISTA = [0.485, 0.456, 0.406]
DET_STD_LISTA = [0.229, 0.224, 0.225]
DET_MEAN = np.array(DET_MEAN_LISTA, dtype=np.float32)
DET_STD = np.array(DET_STD_LISTA, dtype=np.float32)
DET_UMBRAL_BIN = 0.3
DET_UMBRAL_CAJA = 0.6
DET_UNCLIP = 1.5
DET_LADO_MIN_CAJA = 3.0
# Rec: shape canónica [3, 48, 320] (RapidOCR config.yaml) y lotes pequeños de CPU.
REC_ALTO = 48
REC_ANCHO_BASE = 320
REC_LOTE = 8
REC_ANCHO_TOPE = 3200  # protege la RAM ante una caja degenerada ultra ancha


def _sesion(ruta: Path):
    """InferenceSession CPU silenciosa (mismas opciones que la verificación inicial)."""
    import onnxruntime as ort

    opciones = ort.SessionOptions()
    opciones.log_severity_level = 3
    return ort.InferenceSession(str(ruta), sess_options=opciones,
                                providers=["CPUExecutionProvider"])


def renderizar_pagina(ruta_pdf: str, indice: int = 0, dpi: int = DPI) -> np.ndarray:
    """Renderiza una página del PDF a ndarray BGR (convención cv2) a ``dpi``."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(ruta_pdf)
    try:
        pagina = doc[indice]
        mapa_bits = pagina.render(scale=dpi / 72)
        rgb = np.asarray(mapa_bits.to_pil().convert("RGB"))
    finally:
        doc.close()
    return rgb[:, :, ::-1].copy()  # RGB -> BGR


# ----------------------------- detección (DBNet) -----------------------------

def preprocesar_det(img_bgr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Resize a múltiplo de 32 (lado máx 960) + normalización PP-OCR det, NCHW.

    Devuelve (tensor [1,3,H,W], ratio_x, ratio_y) donde los ratios reescalan
    coordenadas del mapa de detección a píxeles de la imagen original.
    """
    alto, ancho = img_bgr.shape[:2]
    escala = min(1.0, DET_LADO_MAX / max(alto, ancho))
    alto_r = max(32, int(round(int(alto * escala) / 32) * 32))
    ancho_r = max(32, int(round(int(ancho * escala) / 32) * 32))
    redim = cv2.resize(img_bgr, (ancho_r, alto_r))

    norm = (redim.astype(np.float32) / 255.0 - DET_MEAN) / DET_STD
    tensor = norm.transpose(2, 0, 1)[np.newaxis, ...]
    return np.ascontiguousarray(tensor), ancho / ancho_r, alto / alto_r


def _ordenar_puntos(puntos: np.ndarray) -> np.ndarray:
    """Ordena 4 vértices como [sup-izq, sup-der, inf-der, inf-izq] (get_mini_boxes)."""
    puntos = puntos[np.argsort(puntos[:, 0])]
    izq = puntos[:2][np.argsort(puntos[:2, 1])]      # par izquierdo, por y
    der = puntos[2:][np.argsort(puntos[2:, 1])]      # par derecho, por y
    return np.array([izq[0], der[0], der[1], izq[1]], dtype=np.float32)


def _expandir_caja(caja: np.ndarray, ratio: float) -> np.ndarray | None:
    """Unclip mínimo: crece el minAreaRect la distancia ``area*ratio/perímetro``.

    Para un rectángulo es el mismo offset que aplica pyclipper en RapidOCR
    (la distancia se suma a cada lado manteniendo centro y ángulo).
    """
    (cx, cy), (w, h), ang = cv2.minAreaRect(caja.astype(np.float32))
    perimetro = 2.0 * (w + h)
    if perimetro <= 0:
        return None
    distancia = (w * h) * ratio / perimetro
    expandida = cv2.boxPoints(((cx, cy), (w + 2 * distancia, h + 2 * distancia), ang))
    return _ordenar_puntos(expandida)


def _puntuar_caja(mapa: np.ndarray, caja: np.ndarray) -> float:
    """Media del mapa de probabilidad dentro de la caja (score_mode "fast")."""
    h, w = mapa.shape[:2]
    xs, ys = caja[:, 0], caja[:, 1]
    x0 = int(np.clip(np.floor(xs.min()), 0, w - 1))
    x1 = int(np.clip(np.ceil(xs.max()), 0, w - 1))
    y0 = int(np.clip(np.floor(ys.min()), 0, h - 1))
    y1 = int(np.clip(np.ceil(ys.max()), 0, h - 1))
    mascara = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    desplazada = (caja - [x0, y0]).astype(np.int32)
    cv2.fillPoly(mascara, [desplazada.reshape(-1, 1, 2)], 1)
    return float(cv2.mean(mapa[y0:y1 + 1, x0:x1 + 1], mascara)[0])


def postprocesar_det(mapa_prob: np.ndarray, ratio_x: float, ratio_y: float,
                     ancho_orig: int, alto_orig: int) -> list[np.ndarray]:
    """Mapa de probabilidad -> cajas 4x2 en píxeles de la imagen original.

    DB clásico: binarizar (0.3) + dilatación 2x2 (como RapidOCR), contornos,
    minAreaRect, filtro por lado mínimo y score, unclip y reescalado.
    """
    binario = (mapa_prob > DET_UMBRAL_BIN).astype(np.uint8)
    binario = cv2.dilate(binario, np.ones((2, 2), np.uint8))
    contornos, _ = cv2.findContours(binario, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    cajas: list[np.ndarray] = []
    for contorno in contornos[:1000]:
        rect = cv2.minAreaRect(contorno)
        if min(rect[1]) < DET_LADO_MIN_CAJA:
            continue
        caja = _ordenar_puntos(cv2.boxPoints(rect))
        if _puntuar_caja(mapa_prob, caja) < DET_UMBRAL_CAJA:
            continue
        expandida = _expandir_caja(caja, DET_UNCLIP)
        if expandida is None:
            continue
        expandida[:, 0] = np.clip(expandida[:, 0] * ratio_x, 0, ancho_orig - 1)
        expandida[:, 1] = np.clip(expandida[:, 1] * ratio_y, 0, alto_orig - 1)
        # tras reescalar, descarta cajas degeneradas (más finas que ~5 px reales)
        if min(cv2.minAreaRect(expandida)[1]) < DET_LADO_MIN_CAJA + 2:
            continue
        cajas.append(expandida.astype(np.float32))
    return cajas


def ordenar_lectura(cajas: list[np.ndarray]) -> list[np.ndarray]:
    """Orden de lectura aproximado (sorted_boxes de PaddleOCR): arriba-abajo, izq-der."""
    ordenadas = sorted(cajas, key=lambda c: (c[0][1], c[0][0]))
    for i in range(len(ordenadas) - 1):
        for j in range(i, -1, -1):
            if (abs(ordenadas[j + 1][0][1] - ordenadas[j][0][1]) < 10
                    and ordenadas[j + 1][0][0] < ordenadas[j][0][0]):
                ordenadas[j], ordenadas[j + 1] = ordenadas[j + 1], ordenadas[j]
            else:
                break
    return ordenadas


# --------------------------- recorte y reconocimiento ---------------------------

def recortar_caja(img: np.ndarray, caja: np.ndarray) -> np.ndarray:
    """Recorte por perspectiva (get_rotate_crop_image de PaddleOCR/RapidOCR)."""
    ancho = int(max(np.linalg.norm(caja[0] - caja[1]), np.linalg.norm(caja[2] - caja[3])))
    alto = int(max(np.linalg.norm(caja[0] - caja[3]), np.linalg.norm(caja[1] - caja[2])))
    ancho, alto = max(ancho, 1), max(alto, 1)
    destino = np.float32([[0, 0], [ancho, 0], [ancho, alto], [0, alto]])
    matriz = cv2.getPerspectiveTransform(caja.astype(np.float32), destino)
    recorte = cv2.warpPerspective(img, matriz, (ancho, alto),
                                  borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if recorte.shape[0] / max(recorte.shape[1], 1) >= 1.5:
        recorte = np.rot90(recorte)  # línea vertical: tumbarla
    return recorte


def _normalizar_recorte(recorte: np.ndarray, ancho_lote: int) -> np.ndarray:
    """Resize a alto 48 conservando ratio + padding a la derecha + (x/255-0.5)/0.5."""
    h, w = recorte.shape[:2]
    ancho_r = min(ancho_lote, int(math.ceil(REC_ALTO * w / h)))
    redim = cv2.resize(recorte, (max(ancho_r, 1), REC_ALTO)).astype(np.float32)
    redim = (redim / 255.0 - 0.5) / 0.5
    lienzo = np.zeros((REC_ALTO, ancho_lote, 3), dtype=np.float32)
    lienzo[:, :redim.shape[1]] = redim
    return lienzo.transpose(2, 0, 1)


def _softmax_si_hace_falta(salida: np.ndarray) -> tuple[np.ndarray, bool]:
    """El ONNX de PP-OCR rec ya emite probabilidades; si llegan logits, softmax."""
    if salida.min() >= 0.0 and salida.max() <= 1.0 + 1e-4:
        return salida, False
    desplazada = salida - salida.max(axis=-1, keepdims=True)
    exp = np.exp(desplazada)
    return exp / exp.sum(axis=-1, keepdims=True), True


def _decodificar_ctc(probs: np.ndarray, tabla: list[str]) -> tuple[str, float]:
    """Greedy CTC: argmax por paso, colapsa repetidos, quita blank (índice 0)."""
    indices = probs.argmax(axis=-1)
    confianzas = probs[np.arange(len(indices)), indices]
    previos = np.concatenate(([-1], indices[:-1]))
    utiles = (indices != 0) & (indices != previos)
    if not utiles.any():
        return "", 0.0
    texto = "".join(tabla[i] for i in indices[utiles])
    return texto, float(confianzas[utiles].mean())


def construir_tabla_ctc(charset: list[str], clases: int) -> list[str]:
    """Tabla índice CTC -> carácter, validada contra el nº real de clases del modelo.

    Convención PaddleOCR (manifest de modelos): blank=0, charset=1..N, espacio=N+1.
    Si el artefacto trajera otra cabeza (sin espacio), se ajusta y se avisa.
    """
    if clases == len(charset) + 2:
        return [""] + charset + [" "]
    if clases == len(charset) + 1:
        print(f"AVISO: cabeza sin use_space_char ({clases} clases); espacio no decodificable")
        return [""] + charset
    raise SystemExit(f"Charset desalineado: {len(charset)} entradas vs {clases} clases "
                     "de salida del modelo rec — revisar modelos/rec_latin_charset.txt")


def reconocer(img: np.ndarray, cajas: list[np.ndarray], sesion_rec,
              tabla: list[str]) -> tuple[list[dict], bool]:
    """Recorta, agrupa por aspect ratio, infiere por lotes y decodifica CTC.

    Devuelve (líneas en el orden de ``cajas``, se_aplicó_softmax).
    """
    nombre_entrada = sesion_rec.get_inputs()[0].name
    recortes = [recortar_caja(img, caja) for caja in cajas]
    orden = sorted(range(len(recortes)),
                   key=lambda i: recortes[i].shape[1] / recortes[i].shape[0])
    lineas: list[dict | None] = [None] * len(recortes)
    hubo_softmax = False

    for inicio in range(0, len(orden), REC_LOTE):
        lote_idx = orden[inicio:inicio + REC_LOTE]
        ratio_max = max(REC_ANCHO_BASE / REC_ALTO,
                        max(recortes[i].shape[1] / recortes[i].shape[0] for i in lote_idx))
        ancho_lote = min(int(math.ceil(REC_ALTO * ratio_max)), REC_ANCHO_TOPE)
        tensor = np.stack([_normalizar_recorte(recortes[i], ancho_lote) for i in lote_idx])
        salida = sesion_rec.run(None, {nombre_entrada: tensor})[0]
        probs, aplicado = _softmax_si_hace_falta(salida)
        hubo_softmax = hubo_softmax or aplicado
        for fila, i in enumerate(lote_idx):
            texto, conf = _decodificar_ctc(probs[fila], tabla)
            caja = cajas[i]
            lineas[i] = {
                "texto": texto,
                "confianza": round(conf, 4),
                "caja": [round(float(v), 1) for v in
                         (caja[:, 0].min(), caja[:, 1].min(),
                          caja[:, 0].max(), caja[:, 1].max())],
            }
    return [ln for ln in lineas if ln is not None], hubo_softmax


def leer_charset(ruta: Path) -> list[str]:
    """Charset una-entrada-por-línea SIN strip (el espacio puede ser entrada legítima)."""
    entradas = ruta.read_text(encoding="utf-8").split("\n")
    if entradas and entradas[-1] == "":
        entradas.pop()
    return entradas


# ----------------------------------- main -----------------------------------

def main(argv: list[str]) -> int:
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(errors="replace")  # consolas Windows no-UTF8
        except (AttributeError, OSError):
            pass

    ruta_pdf = argv[0] if argv else pdf_defecto()
    if not ruta_pdf:
        print("Sin PDF de referencia: pasar la ruta como argumento, definir "
              f"{VAR_PDF_HUMO} o crear {RUTAS_LOCALES} con la clave \"acta\"",
              file=sys.stderr)
        return 2
    if not Path(ruta_pdf).is_file():
        print(f"No existe el PDF: {ruta_pdf}", file=sys.stderr)
        return 2

    ruta_det = ruta_modelo("det_mobile", RAIZ / "modelos")
    ruta_rec = ruta_modelo("rec_latin", RAIZ / "modelos")
    ruta_charset = RAIZ / "modelos" / "rec_latin_charset.txt"
    for ruta in (ruta_det, ruta_rec, ruta_charset):
        if not ruta.exists():
            print(f"Falta {ruta} — ejecutar python -m legereocr.motores.descarga",
                  file=sys.stderr)
            return 2
    # Variante INT8 con la MISMA política que producción: opt-in explícito
    # LEGERE_INT8=1 (la auto-activación por VNNI+artefacto quedó retirada;
    # LEGERE_INT8=0 fuerza FP32 — ver perfiles._resolver_int8).
    perfil = resolver_perfil("auto", modelos_dir=RAIZ / "modelos")
    ruta_det = resolver_ruta_modelo(ruta_det, perfil)
    ruta_rec = resolver_ruta_modelo(ruta_rec, perfil)

    print(f"PDF: {ruta_pdf}")
    print(f"Modelos: det={ruta_det.name}, rec={ruta_rec.name} "
          f"(int8={'si' if perfil.int8 else 'no'})")
    t0 = time.perf_counter()
    img = renderizar_pagina(ruta_pdf)
    t_render = time.perf_counter() - t0
    alto, ancho = img.shape[:2]
    print(f"Render pag 1 @ {DPI} DPI: {ancho}x{alto} px ({t_render*1000:.0f} ms)")

    sesion_det = _sesion(ruta_det)
    sesion_rec = _sesion(ruta_rec)
    charset = leer_charset(ruta_charset)
    clases = sesion_rec.get_outputs()[0].shape[-1]
    if not isinstance(clases, int):  # dimensión simbólica: resolver con una inferencia
        sonda = np.zeros((1, 3, REC_ALTO, REC_ANCHO_BASE), dtype=np.float32)
        clases = sesion_rec.run(None, {sesion_rec.get_inputs()[0].name: sonda})[0].shape[-1]
    tabla = construir_tabla_ctc(charset, clases)
    print(f"Charset: {len(charset)} entradas; cabeza CTC: {clases} clases "
          "(blank=0, espacio=ultima)")

    t0 = time.perf_counter()
    tensor, ratio_x, ratio_y = preprocesar_det(img)
    t_det_pre = time.perf_counter() - t0
    t0 = time.perf_counter()
    mapa = sesion_det.run(None, {sesion_det.get_inputs()[0].name: tensor})[0][0, 0]
    t_det_inf = time.perf_counter() - t0
    t0 = time.perf_counter()
    cajas = ordenar_lectura(postprocesar_det(mapa, ratio_x, ratio_y, ancho, alto))
    t_det_post = time.perf_counter() - t0
    print(f"Detección: {len(cajas)} cajas (entrada det {tensor.shape[3]}x{tensor.shape[2]}; "
          f"pre {t_det_pre*1000:.0f} + inf {t_det_inf*1000:.0f} + post {t_det_post*1000:.0f} ms)")
    if not cajas:
        print("Sin cajas detectadas: smoke test FALLIDO", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    lineas, hubo_softmax = reconocer(img, cajas, sesion_rec, tabla)
    t_rec = time.perf_counter() - t0
    print(f"Reconocimiento: {len(lineas)} líneas ({t_rec*1000:.0f} ms, "
          f"lotes de {REC_LOTE}, softmax_aplicado={hubo_softmax})\n")

    con_texto = [ln for ln in lineas if ln["texto"].strip()]
    for n, linea in enumerate(con_texto, 1):
        print(f"  {n:2d}. [{linea['confianza']:.3f}] {linea['texto']}")

    confs = [ln["confianza"] for ln in con_texto]
    conf_media = float(np.mean(confs)) if confs else 0.0
    sobre_07 = sum(1 for c in confs if c > 0.7)
    print(f"\nLíneas con texto: {len(con_texto)} | confianza media: {conf_media:.3f} "
          f"| >0.7: {sobre_07}/{len(confs)}")

    resultado = {
        "pdf": str(ruta_pdf),
        "pagina": 1,
        "px_imagen": [ancho, alto],
        "px_entrada_det": [int(tensor.shape[3]), int(tensor.shape[2])],
        "n_cajas": len(cajas),
        "n_lineas_con_texto": len(con_texto),
        "confianza_media": round(conf_media, 4),
        "lineas_sobre_0_7": sobre_07,
        "tiempos_ms": {
            "render": round(t_render * 1000, 1),
            "det": round((t_det_pre + t_det_inf + t_det_post) * 1000, 1),
            "det_detalle": {"pre": round(t_det_pre * 1000, 1),
                            "inferencia": round(t_det_inf * 1000, 1),
                            "post": round(t_det_post * 1000, 1)},
            "rec": round(t_rec * 1000, 1),
        },
        "primeras_15_lineas": con_texto[:15],
        "configuracion": {
            "dpi": DPI,
            "canales": "BGR (convención PaddleOCR/RapidOCR)",
            "det": {"modelo": ruta_det.name, "lado_max": DET_LADO_MAX,
                    "multiplo": 32, "mean": DET_MEAN_LISTA, "std": DET_STD_LISTA,
                    "umbral_bin": DET_UMBRAL_BIN, "umbral_caja": DET_UMBRAL_CAJA,
                    "unclip_ratio": DET_UNCLIP, "dilatacion": "2x2"},
            "rec": {"modelo": ruta_rec.name, "alto": REC_ALTO,
                    "ancho_base": REC_ANCHO_BASE, "lote": REC_LOTE,
                    "normalizacion": "(x/255 - 0.5) / 0.5",
                    "softmax_aplicado": hubo_softmax,
                    "charset_entradas": len(charset), "clases_ctc": clases,
                    "convencion_ctc": "blank=0; charset=1..N; espacio=N+1"},
        },
    }
    salida = RAIZ / "benchmark" / "humo" / "resultado.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8", newline="\n")
    print(f"Evidencia: {salida}")

    if len(con_texto) < 10 or conf_media <= 0.7:
        print("CRITERIO NO ALCANZADO (>=10 líneas y confianza media > 0.7)",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Recetas de corrección puras (imagen → imagen) y el orquestador ``corregir``.

Regla de oro: el mismo filtro que rescata una imagen mala daña una
buena, así que cada receta se aplica SOLO si la bandera del diagnóstico la
pide. Una página limpia sale de ``corregir()`` bit a bit intacta; la única excepción es la letra
menuda (< ``reescalado.UMBRAL_ALTO_PX``), que se amplía y deja la escala en la Transformacion.

Todas las recetas asumen uint8 (gris 2D o BGR 3 canales, el contrato de
ingesta) y devuelven SIEMPRE un array nuevo: la entrada no se muta.
"""

from __future__ import annotations
from .. import _entorno

import os
import threading

import cv2
import numpy as np

from ..gris_bgr import en_un_canal, es_gris_bgr
from ..tipos import Transformacion
from . import desenfoque, diagnostico, digital, foto, geometria, niveles, reescalado, rellenos, sombra_dura

UMBRAL_DESKEW = 0.4   # grados; por debajo, rotar difumina más de lo que endereza

GAMMA_BRILLO_OBJETIVO = 140.0
UMBRAL_COLOR_LEGIBLE = 40.0   # contraste de tinta (niveles de gris equivalentes) del eje de color principal desde el que el color separa la tinta
TINTA_GRIS_POS = 1.0          # tinta GRIS: el gris cae en o más allá del extremo de la tinta sobre la recta papel-tinta (ver ``diagnostico._contraste_color``)...
TINTA_GRIS_DIST = 8.0         # ...y esa recta pasa a menos de esto del eje gris (niveles de color). Papel de color con tinta gris: el color lo pone el papel
NIVELES_ENTREGAN = 100.0      # contraste en gris que dejarían los niveles (``contraste_niveles``) desde el que la receta SÍ sirve; solo con tinta gris se respeta
JUEZ_LADO = 800               # lado (px) al que el juez de ``color_legible`` detecta las líneas de cada candidata
JUEZ_LINEAS = 3               # líneas por candidata que lee el reconocedor (las más anchas, repartidas de arriba abajo)
CROMA_ACROM_MIN = 6.0           # quinta vuelta: por debajo de este croma (Lab a*b*) un píxel es acromático y conserva su luminancia
CROMA_ACROM_MAX = 18.0          # por encima, la proyección de croma manda por completo (rampa suave entre ambos)
RELLENO_OSCURO = 80             # quinta vuelta: gris por debajo del cual una región ancha se considera relleno y no tinta
RELLENO_TONO = 110              # tono medio al que se sube ese relleno (el texto claro de adentro queda a 255)
JUEZ4_MARGEN = 0.05           # cuarta vuelta: HOY es el candidato por omisión; una alternativa (cruda o croma) gana solo si supera a hoy por esta confianza
JUEZ_MARGEN = 0.12            # confianza media extra con que los niveles deben ganar a la página cruda (medido: 0 niveles indebidos en 65)
RAZON_COLOR_LEGIBLE = 3.0     # ...y como mínimo esta razón sobre el contraste en gris (kiso: 60-87 frente a 10-12; una página gris da razón 1)
NIVELES_CT_MAX = 20.0   # contraste de tinta desde el que no actúan los niveles por zona (ver _niveles_contraste_max)

CJK_CLAHE_CT_MAX = 0.0   # CJK: el CLAHE solo corre con contraste de tinta por debajo de esto (0 = nunca; ver ``_clahe_cjk_max``)

_CLAHE_CLIP = {1: 2.0, 2: 3.0}
_AFILADO = {1: 0.8, 2: 1.5}


def _gris(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _gamma_oscurece() -> bool:
    """Kill-switch ``LEGERE_GAMMA_OSCURECE=1``: devuelve la gamma que oscurece."""
    return _entorno.booleano("LEGERE_GAMMA_OSCURECE", False)


def _sombra_dura_modo() -> str:
    """``LEGERE_SOMBRA_DURA``: ``1`` (defecto) aplana con el mapa morfológico solo con borde duro de sombra profundo sobre texto
    (``pre/sombra_dura.py``, compuerta v2); ``0`` lo apaga; ``2`` además sustituye a ``aplanar_fondo`` cuando la bandera de iluminación
    desigual está encendida (NO es defecto: pierde +0.017 de CER en las páginas del GT con iluminación desigual)."""
    return os.environ.get("LEGERE_SOMBRA_DURA", "1").strip() or "1"


def _niveles_modo() -> str:
    """``LEGERE_NIVELES_ZONA``: ``2`` (defecto) niveles por zona en lugar de CLAHE y gamma (tras el aplanado de
    fondo, que sigue igual); ``3`` también en lugar del aplanado; ``1`` tras el aplanado y antes de CLAHE/gamma;
    ``0`` los apaga (receta anterior). Se mantiene `2` (20-oct-2026): sin el rescate fotométrico (el defecto actual) gana
    de forma significativa en el banco duro y no pierde en ninguno (``RESULTADOS-defectos-oct20.md`` §A.2). Solo actúan con una bandera de contraste/brillo (oscura, lavada,
    bajo_contraste, tinta_tenue): una sombra sola sigue con el aplanado (medido en el GT fase 0)."""
    return os.environ.get("LEGERE_NIVELES_ZONA", "2").strip() or "2"


def _niveles_contraste_max() -> float:
    """``LEGERE_NIVELES_CT_MAX``: contraste de tinta (papel menos tinta, niveles de gris) desde el que los niveles
    por zona NO actúan. Con tinta ya legible (lavada de ~40 niveles, luz baja) estiran de más y el CER empeora
    (verificación independiente, 19-oct-2026: lavada 0.0226 con niveles frente a 0.0094 sin ellos); el rescate de
    tinta tenue vive por debajo (ver ``benchmark/verificacion/imagen/RESULTADOS.md``)."""
    try:
        return _entorno.real("LEGERE_NIVELES_CT_MAX", NIVELES_CT_MAX)
    except ValueError:
        return NIVELES_CT_MAX


def _clahe_cjk_max() -> float:
    """``LEGERE_CJK_CLAHE_CT``: en escritura CJK (``idioma=`` zh/ja/zh-tw) el CLAHE de ``bajo_contraste`` solo corre con
    contraste de tinta MENOR que este valor. Defecto ``CJK_CLAHE_CT_MAX``; ``100`` restaura el comportamiento anterior
    (CLAHE siempre que haya la bandera). Medido con ruido fuerte: el CLAHE realza el grano, parte las líneas y el CER
    sube 0.09 (``benchmark/idiomas/RESULTADOS-cjkruido-oct21.md``). Con alfabeto latino no interviene."""
    try:
        return _entorno.real("LEGERE_CJK_CLAHE_CT", CJK_CLAHE_CT_MAX)
    except ValueError:
        return CJK_CLAHE_CT_MAX


def gamma_adaptativo(img: np.ndarray, brillo_objetivo: float = 140.0) -> np.ndarray:
    """Lleva el brillo medio (en gris) a ≈``brillo_objetivo`` con una curva gamma.

    El exponente no es fijo: se busca por bisección geométrica sobre el
    histograma (256 valores, costo despreciable), así el brillo resultante
    queda clavado al objetivo aunque la distribución sea bimodal. El exponente
    se acota a [0.1, 10] para no aniquilar medios tonos: un lavado extremo no
    alcanza el objetivo solo con gamma (en ``corregir`` el CLAHE previo lo
    compensa).
    """
    gris = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    histograma = cv2.calcHist([gris], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    total = histograma.sum()
    if total == 0:
        return img.copy()
    histograma /= total
    niveles = np.arange(256, dtype=np.float64) / 255.0
    actual = float((histograma * niveles).sum() * 255.0)
    if abs(actual - brillo_objetivo) < 2.0:
        return img.copy()
    bajo, alto, gamma = 0.1, 10.0, 1.0   # gamma > 1 oscurece, < 1 aclara
    for _ in range(30):
        gamma = (bajo * alto) ** 0.5
        prevision = float((histograma * niveles**gamma).sum() * 255.0)
        if abs(prevision - brillo_objetivo) < 0.5:
            break
        if prevision > brillo_objetivo:
            bajo = gamma
        else:
            alto = gamma
    lut = (np.clip(niveles**gamma, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return cv2.LUT(img, lut)


def clahe(img: np.ndarray, clip: float = 2.0) -> np.ndarray:
    """Equalización adaptativa por regiones (CLAHE); en color actúa solo sobre L."""
    operador = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8))
    if img.ndim == 2:
        return operador.apply(img)
    luz, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    return cv2.cvtColor(cv2.merge((operador.apply(luz), a, b)), cv2.COLOR_LAB2BGR)


def aplanar_fondo(img: np.ndarray) -> np.ndarray:
    """Flat-field: divide por el fondo estimado (blur gaussiano grande) y normaliza a 255.

    Elimina sombras de foto con celular, lomo de libro y vetas de escáner;
    el fondo queda blanco uniforme y la tinta conserva su contraste relativo.
    """
    return en_un_canal(lambda c: _aplanar_fondo(c, _colorida(img)), img)


# Un fondo oscuro alrededor del papel (mesa, borde del ticket) contamina el desenfoque que estima la luz del papel: el
# papel junto al borde se divide por un «fondo» bajo y se quema (CORD, ticket sobre mesa sin etiqueta ``foto``: la lectura
# cae de 0.89 a 0.11). El fondo se estima solo con los píxeles de papel (>= FRACCION_PAPEL del percentil 90) por
# convolución normalizada; sin zonas oscuras la máscara es toda unos y el resultado es el de siempre.
FRACCION_PAPEL = 0.35
_COBERTURA_MIN_PAPEL = 0.20     # menos papel que esto no es una página con borde oscuro: se usa el estimador de siempre
_DENSIDAD_MIN = 0.02            # peso de papel a la vista del píxel por debajo del cual no hay estimación local


_SIGMA_BORDE = 2.0
_SALTO_BORDE = 0.20            # cuánto debe superar el fondo corto al grande para contar como borde duro
_FRACCION_BORDE_MIN = 0.022   # fracción de la página con ese salto; las limpias de GT llegan a 0.0204


_SAT_MAX_BORDE = 8.0   # saturación media (HSV 0-255) por encima de la cual el piso de borde no actúa: una sombra no pinta colores
_SAT_LADO = 128


def _colorida(img: np.ndarray) -> bool:
    """¿La página tiene contenido de color (bloques, logotipos, fotos de fondo)? Una sombra es un cambio de luz y no añade croma: el
    piso de borde duro de ``_aplanar_fondo`` solo corresponde a páginas casi neutras. Medido (quinta vuelta): DocLayNet 10/10 y
    OmniDocBench 12/12 de las páginas que pasaban la compuerta de estadístico tienen saturación >= 10; las sombras de GT/dplieg, 0."""
    if img.ndim != 3:
        return False
    chico = geometria.reducir_lado(img, _SAT_LADO)
    return float(cv2.cvtColor(chico, cv2.COLOR_BGR2HSV)[..., 1].mean()) > _SAT_MAX_BORDE


def _aplanar_borde() -> bool:
    return _entorno.booleano("LEGERE_APLANAR_BORDE", True)     # apagable: =0 deja el estimador de siempre


def _aplanar_robusto() -> bool:
    return _entorno.booleano("LEGERE_APLANAR_ROBUSTO", False)     # opt-in: neutro en la PRUEBA nueva de CORD


def _aplanar_fondo(img: np.ndarray, colorida: bool = False) -> np.ndarray:
    alto, ancho = img.shape[:2]
    chico = geometria.reducir_lado(img, 256)
    # máximo local: quita la tinta para que el texto no contamine el fondo estimado
    chico = cv2.dilate(chico, np.ones((3, 3), np.uint8), iterations=2)
    sigma = max(chico.shape[:2]) / 12.0
    fondo_chico = None
    if _aplanar_robusto():
        c = chico.astype(np.float32)
        ref = float(np.percentile(c, 90))
        papel = (c >= FRACCION_PAPEL * ref).astype(np.float32)
        if ref > 0 and 1.0 - papel.mean() >= diagnostico.FRACCION_OSCURA_MIN and papel.mean() >= _COBERTURA_MIN_PAPEL:
            num = cv2.GaussianBlur(c * papel, (0, 0), sigma)
            den = cv2.GaussianBlur(papel, (0, 0), sigma)
            fondo_chico = np.where(den > _DENSIDAD_MIN, num / np.maximum(den, 1e-6), ref)
    if fondo_chico is None:
        fondo_chico = cv2.GaussianBlur(chico, (0, 0), sigma)
        if _aplanar_borde() and not colorida:
            # El desenfoque grande reparte un borde de sombra DURO (el pliegue, el canto de una mano) en una banda ancha: el
            # papel iluminado junto al borde se divide por un fondo demasiado oscuro y se quema (el texto se borra). El
            # fondo nunca baja del que se ve con un desenfoque corto; sobre una sombra suave los dos coinciden.
            corto = cv2.GaussianBlur(chico, (0, 0), _SIGMA_BORDE)
            # Compuerta (cuarta vuelta): el piso solo actúa si hay un borde duro de verdad, es decir, si el fondo corto supera
            # al grande en > _SALTO_BORDE sobre >= _FRACCION_BORDE_MIN de la página. Sin ella el piso retocaba páginas LIMPIAS
            # con luz levemente desigual (3 de 3 de GT, CER +0.0074/+0.0023/+0.0028); con ella ganan las mismas sombras duras.
            grande = np.maximum(fondo_chico.astype(np.float32), 1.0)
            if float(np.mean((corto.astype(np.float32) - grande) / grande > _SALTO_BORDE)) >= _FRACCION_BORDE_MIN:
                fondo_chico = np.maximum(fondo_chico, corto)
    if fondo_chico.dtype != np.uint8:
        fondo_chico = fondo_chico.astype(np.float32)      # sin copias float64 de página entera (una foto de 24 Mpx pesaba ~0.3 GB por copia)
    fondo = cv2.resize(fondo_chico, (ancho, alto), interpolation=cv2.INTER_LINEAR)
    # por franjas de filas: el resultado es idéntico (operación píxel a píxel) y las copias float32 son de una franja, no de la página
    salida = np.empty(img.shape, np.uint8)
    paso = max(32, (1 << 20) // max(1, ancho * (img.shape[2] if img.ndim == 3 else 1)))
    for y in range(0, alto, paso):
        f = fondo[y:y + paso]
        f = np.maximum(f if f.dtype == np.float32 else f.astype(np.float32), 1.0)
        np.divide(255.0, f, out=f)
        plano = img[y:y + paso].astype(np.float32)
        plano *= f
        np.clip(plano, 0.0, 255.0, out=plano)
        salida[y:y + paso] = plano        # la asignación trunca igual que astype(uint8); sin copias intermedias de la franja
    return salida


def quitar_ruido(img: np.ndarray, nivel: int = 1) -> np.ndarray:
    """Mediana 3×3 (sal y pimienta); nivel ≥ 2 añade bilateral suave (grano general).

    El bilateral se prefiere a fastNlMeans por costo acotado (~decenas de ms
    frente a cientos) con dosis que no difumina trazos de letra.
    """
    salida = en_un_canal(lambda x: cv2.medianBlur(x, 3), img)
    if nivel >= 2:
        salida = cv2.bilateralFilter(salida, 5, 35, 5)
    return salida


def afilar(img: np.ndarray, cantidad: float = 0.8) -> np.ndarray:
    """Un-sharp masking: ``img + cantidad·(img − blur)`` con sigma 1.2."""
    def _afilar(x: np.ndarray) -> np.ndarray:
        suave = cv2.GaussianBlur(x, (0, 0), 1.2)
        return cv2.addWeighted(x, 1.0 + cantidad, suave, -cantidad, 0.0)

    return en_un_canal(_afilar, img)


def sauvola(img: np.ndarray, ventana: int = 31, k: float = 0.2,
            r: float = 128.0) -> np.ndarray:
    """Binarización adaptativa de Sauvola por ventana (cv2/numpy puro).

    Umbral por píxel ``T = m·(1 + k·(s/R − 1))`` con ``m``/``s`` la media y la
    desviación estándar locales en una ventana cuadrada de lado ``ventana``
    (dos ``cv2.boxFilter`` en float32 — media y media de cuadrados — con
    bordes replicados; sin scikit-image) y ``R`` el rango dinámico de la
    desviación (128 para uint8). Pensada para fondos sucios, sellos y manchas
   : el fondo queda blanco (255) y la tinta negra (0). En color
    binariza el gris y devuelve BGR para conservar el contrato imagen→imagen.

    NO está en el flujo de ``corregir``: la binarización es herramienta
    condicional, nunca paso obligatorio. Su entrada a la receta
    nivel 2 se decidió con ground truth en ``benchmark/fase0/exp_nivel2.py``;
    la decisión y los números viven en el docstring de ``corregir``.
    """
    if ventana < 3 or ventana % 2 == 0:
        raise ValueError(f"ventana inválida: {ventana} (impar y >= 3)")
    gris = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = gris.astype(np.float32)
    tamano = (ventana, ventana)
    media = cv2.boxFilter(f, cv2.CV_32F, tamano,
                          borderType=cv2.BORDER_REPLICATE)
    media_cuadrados = cv2.boxFilter(f * f, cv2.CV_32F, tamano,
                                    borderType=cv2.BORDER_REPLICATE)
    # la varianza puede salir levemente negativa por redondeo float: se acota
    desviacion = cv2.sqrt(cv2.max(media_cuadrados - media * media, 0.0))
    umbral = media * (1.0 + k * (desviacion / float(r) - 1.0))
    binaria = np.where(f > umbral, 255, 0).astype(np.uint8)
    if img.ndim == 3:
        return cv2.cvtColor(binaria, cv2.COLOR_GRAY2BGR)
    return binaria


def _valido_uvdoc(salida: np.ndarray) -> np.ndarray:
    """255 donde la salida de UVDoc tiene imagen real; 0 en el vacío (la rejilla muestrea fuera de la entrada: ceros exactos)."""
    lleno = ((salida.max(axis=2) if salida.ndim == 3 else salida) > 0).astype(np.uint8) * 255
    return cv2.morphologyEx(lleno, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))     # la tinta negra pura no es vacío


def color_legible(diag: dict) -> bool:
    """Papel e tinta casi isoluminantes: en gris el contraste está bajo el piso de los niveles por zona (``NIVELES_CT_MAX``) y el eje de
    color principal separa la tinta con >= ``UMBRAL_COLOR_LEGIBLE`` y ``RAZON_COLOR_LEGIBLE`` veces más. Lo mide ``diagnosticar`` (solo con
    bandera de contraste bajo en una página a color)."""
    ct = float(diag.get("contraste_tinta", 255.0))
    cc = float(diag.get("contraste_color", 0.0))
    if (diag.get("tinta_gris_pos", 0.0) >= TINTA_GRIS_POS and diag.get("tinta_gris_dist", 255.0) < TINTA_GRIS_DIST
            and diag.get("contraste_niveles", 0.0) >= NIVELES_ENTREGAN):
        return False        # papel de color y tinta gris, y los niveles por zona SÍ dejan la tinta separada: el color lo pone el papel (+0.100 S sin niveles)
    return ct < NIVELES_CT_MAX and cc >= max(UMBRAL_COLOR_LEGIBLE, RAZON_COLOR_LEGIBLE * ct)


_juez_motores: dict = {}
_candado_juez = threading.Lock()


def _motores_juez(modelos_dir):
    """(Detector, Reconocedor) del juez o None si faltan los modelos. Cargados una vez por carpeta; solo se piden cuando dispara la compuerta."""
    from pathlib import Path

    from ..perfiles import candidatas_modelos
    carpetas = ([Path(modelos_dir)] if modelos_dir else []) + candidatas_modelos()
    clave = str(carpetas[0]) if carpetas else ""
    if clave in _juez_motores:
        return _juez_motores[clave]
    with _candado_juez:
        if clave in _juez_motores:
            return _juez_motores[clave]
        motores = None
        for c in carpetas:
            det = next((c / n for n in ("PP-OCRv6_tiny_det.onnx", "ch_PP-OCRv5_det_mobile.onnx") if (c / n).is_file()), None)
            rec = c / "latin_PP-OCRv5_rec_mobile.onnx"
            if det is not None and rec.is_file():
                from ..motores.deteccion import Detector
                from ..motores.reconocimiento import Reconocedor
                charset = c / "rec_latin_charset.txt"
                motores = (Detector(det), Reconocedor(rec, charset if charset.is_file() else None))
                break
        _juez_motores[clave] = motores
        return motores


def _lineas_juez(cajas: list) -> list:
    """Hasta ``JUEZ_LINEAS`` cajas: las más anchas, repartidas de arriba abajo."""
    if not cajas:
        return []
    anchas = sorted(cajas, key=lambda c: -float(c[:, 0].max() - c[:, 0].min()))[:JUEZ_LINEAS * 3]
    anchas.sort(key=lambda c: float(c[:, 1].mean()))
    idx = np.linspace(0, len(anchas) - 1, min(JUEZ_LINEAS, len(anchas))).round().astype(int)
    return [anchas[i] for i in sorted(set(int(i) for i in idx))]


def _juez_niveles(cruda: np.ndarray, niveles_: np.ndarray, modelos_dir=None) -> dict:
    """Juez barato de ``color_legible``: ¿los niveles dejan la tinta más legible que la página cruda? Detecta líneas a ``JUEZ_LADO`` px en
    las dos candidatas, lee ``JUEZ_LINEAS`` de cada una sobre LAS DOS (mismos recortes) y compara la confianza media del reconocedor: los
    niveles se quedan solo si ganan por ``JUEZ_MARGEN``. Sin modelos, o ante cualquier falla, decide la cruda (la compuerta de siempre)."""
    try:
        if cruda is niveles_ or cruda.shape != niveles_.shape or np.array_equal(cruda, niveles_):
            return {"decision": "cruda", "motivo": "iguales"}
        motores = _motores_juez(modelos_dir)
        if motores is None:
            return {"decision": "cruda", "motivo": "sin_modelos"}
        det, rec = motores
        cajas = _lineas_juez(det.detectar(cruda, JUEZ_LADO)) + _lineas_juez(det.detectar(niveles_, JUEZ_LADO))
        if not cajas:
            return {"decision": "cruda", "motivo": "sin_lineas"}
        c_cru = float(np.mean([l.confianza for l in rec.reconocer(cruda, cajas)]))
        c_niv = float(np.mean([l.confianza for l in rec.reconocer(niveles_, cajas)]))
        return {"decision": "niveles" if c_niv > c_cru + JUEZ_MARGEN else "cruda",
                "conf_cruda": round(c_cru, 3), "conf_niveles": round(c_niv, 3), "lineas": len(cajas)}
    except Exception as exc:        # noqa: BLE001 - el juez nunca debe tumbar el preprocesado
        return {"decision": "cruda", "motivo": "error:" + type(exc).__name__}


def proyeccion_croma(img: np.ndarray, cajas: list) -> np.ndarray | None:
    """Candidata por proyección de color: agrupa en 2 (k-means en Lab) los píxeles dentro de ``cajas`` (tinta/papel), proyecta toda la
    imagen sobre el eje papel->tinta y estira a 0-255 (tinta oscura). En papel e tinta isoluminantes la señal está en a*b*, no en L.
    Devuelve BGR (3 canales iguales) o None si la separación no es fiable. Lab en ``uint8`` y float32 por franjas de filas: una foto de
    24 Mpx no hace copias float de la página entera."""
    if img.ndim != 3 or not cajas:
        return None
    lab8 = cv2.cvtColor(np.ascontiguousarray(img[:, :, :3]), cv2.COLOR_BGR2LAB)
    mascara = np.zeros(img.shape[:2], np.uint8)
    for c in cajas:
        c = np.asarray(c, np.float32)
        if not np.isfinite(c).all():
            continue                # NaN/inf no se convierten a int32 (valor indefinido y RuntimeWarning)
        cv2.fillPoly(mascara, [c.round().astype(np.int32)], 1)
    pix = lab8[mascara > 0].astype(np.float32)
    del mascara
    if len(pix) < 200:
        return None
    if len(pix) > 40000:
        pix = pix[np.random.default_rng(0).choice(len(pix), 40000, replace=False)]
    cv2.setRNGSeed(0)
    _, etiq, centros = cv2.kmeans(pix, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    etiq = etiq.ravel()
    if min((etiq == 0).sum(), (etiq == 1).sum()) < 0.01 * len(pix):
        return None
    papel = int(np.argmax(np.bincount(etiq)))      # el grupo mayoritario dentro de las cajas es el papel
    eje = centros[1 - papel] - centros[papel]
    norma = float(np.linalg.norm(eje))
    if norma < 4.0:
        return None
    eje /= norma
    alto, ancho = img.shape[:2]
    salida = np.empty((alto, ancho), np.uint8)       # la proyección de siempre
    acrom = np.empty((alto, ancho), np.uint8)        # la misma, pero lo acromático conserva su luminancia (solo se usa dentro de un relleno)
    paso = max(64, (1 << 21) // max(1, ancho))
    for y in range(0, alto, paso):
        lab = lab8[y:y + paso].astype(np.float32)
        proy = ((lab.reshape(-1, 3) - centros[papel]) @ eje).reshape(lab.shape[:2]) / norma          # 0 = papel, norma = tinta
        gris = np.clip(255.0 * (1.0 - proy), 0, 255).astype(np.uint8)
        salida[y:y + paso] = gris
        croma_px = cv2.magnitude(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
        peso = np.clip((croma_px - CROMA_ACROM_MIN) / (CROMA_ACROM_MAX - CROMA_ACROM_MIN), 0.0, 1.0)
        peso = peso * peso * (3.0 - 2.0 * peso)
        acrom[y:y + paso] = np.clip(peso * gris.astype(np.float32) + (1.0 - peso) * lab[:, :, 0], 0, 255).astype(np.uint8)
    del lab8
    # quinta vuelta. Una región grande y plana que la proyección manda al extremo oscuro (la banda gris de una tabla, que el agrupamiento tomó por
    # tinta) es más ancha que cualquier trazo: no es tinta. Dentro de ella lo acromático (el texto gris claro de la banda) conserva su luminancia
    # y la propia banda sube a un tono medio. Fuera de esas regiones la proyección queda IDÉNTICA a la de la cuarta vuelta: aplicar lo acromático
    # en toda la página bajaba la confianza de la candidata en las páginas isoluminantes (pálidos y bordes de poco croma).
    alto_caja = float(np.median([float(np.ptp(np.asarray(c, np.float32)[:, 1])) for c in cajas]))
    lado = int(max(11, alto_caja)) | 1
    oscuro = (salida < RELLENO_OSCURO).astype(np.uint8)
    # Imagen por encima del tope de trabajo (quien llama a ``pre.corregir`` directo con un ndarray no pasó por la ingesta; D3-3): la
    # morfología, cuyo costo crece con el núcleo (el alto de renglón), corre a la escala del tope y la zona se lleva a la resolución
    # completa. Hasta el tope, el camino es el de siempre (bit a bit).
    f_pre = foto.lado_maximo_pre() / max(alto, ancho)
    if f_pre < 1.0:
        oscuro_r = cv2.resize(oscuro, (max(1, int(round(ancho * f_pre))), max(1, int(round(alto * f_pre)))), interpolation=cv2.INTER_AREA)
        oscuro_r = (oscuro_r > 0).astype(np.uint8)
        lado = max(3, int(round(lado * f_pre))) | 1
    else:
        oscuro_r = oscuro
    relleno = cv2.morphologyEx(oscuro_r, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (lado, lado)))
    if relleno.any():
        # reconstrucción: toda la mancha oscura que toca el relleno (el núcleo no cabe junto al texto de adentro) y, cerrando, el texto claro
        # y los huecos de sus letras que quedan encerrados dentro de la región
        _, etiq = cv2.connectedComponents(oscuro_r, connectivity=4)
        tocadas = np.unique(etiq[relleno > 0])
        relleno = np.isin(etiq, tocadas[tocadas > 0]).astype(np.uint8)
        del etiq
        zona = cv2.morphologyEx(relleno, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (lado, lado)))
        if f_pre < 1.0:
            zona = cv2.resize(zona, (ancho, alto), interpolation=cv2.INTER_NEAREST)
        zona = zona > 0
        salida = np.where(zona, acrom, salida)
        tabla = (RELLENO_TONO + np.arange(256, dtype=np.float32) * ((255 - RELLENO_TONO) / 255.0)).astype(np.uint8)
        salida = np.where(zona & (salida < RELLENO_OSCURO), tabla[salida], salida)
    return cv2.cvtColor(salida, cv2.COLOR_GRAY2BGR)


def _juez_candidatas(candidatas: dict, modelos_dir=None) -> dict:
    """Juez de la cuarta vuelta: lee ``JUEZ_LINEAS`` líneas (las mismas recortes) en cada candidata y compara la confianza media. La
    primera candidata (hoy) es la de omisión: otra gana solo si supera a hoy por ``JUEZ4_MARGEN``."""
    try:
        motores = _motores_juez(modelos_dir)
        if motores is None:
            return {"decision": "hoy", "motivo": "sin_modelos"}
        det, rec = motores
        cajas = []
        for img in candidatas.values():
            cajas += _lineas_juez(det.detectar(img, JUEZ_LADO))
        if not cajas:
            return {"decision": "hoy", "motivo": "sin_lineas"}
        conf = {k: float(np.mean([l.confianza for l in rec.reconocer(img, cajas)])) for k, img in candidatas.items()}
        return {"conf": {k: round(v, 3) for k, v in conf.items()}, "lineas": len(cajas), "cajas": cajas}
    except Exception as exc:        # noqa: BLE001
        return {"decision": "hoy", "motivo": "error:" + type(exc).__name__}


def vista_color(referencia: np.ndarray, luminancia: np.ndarray) -> np.ndarray:
    """Imagen de VISTA de una candidata en gris (la proyección de croma): la luminancia de ``luminancia`` con el color (a*, b* de Lab) de
    ``referencia``. El OCR lee la candidata en gris, pero lo que se muestra (``mejorar``, PDF presentable) no debe perder el color del original.
    Las dos imágenes deben tener el mismo tamaño (``referencia`` es la imagen en color de la que salió la candidata)."""
    if referencia.shape[:2] != luminancia.shape[:2] or referencia.ndim != 3:
        raise ValueError("vista_color: la referencia y la candidata deben tener el mismo tamaño y la referencia ser a color")
    lab = cv2.cvtColor(np.ascontiguousarray(referencia[:, :, :3]), cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = luminancia if luminancia.ndim == 2 else luminancia[:, :, 0]
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


VISTA_LADO_GUARDA = 1024      # lado al que se mide si hay croma falsa antes de tocar la imagen a resolución completa
VISTA_FRACCION_MIN = 0.2      # fracción de píxeles con croma inflada o tono girado desde la cual se corrige la vista entera
VISTA_GIRO_MIN = 0.003        # por debajo de la anterior, fracción de píxeles de tono girado que corrige SOLO esos píxeles
VISTA_INFLA_K, VISTA_INFLA_C0 = 1.2, 10.0     # croma de la corregida > K * croma original + C0 = inflada
VISTA_INFLA_TOPE_K, VISTA_INFLA_TOPE_C0 = 1.0, 0.0     # a qué croma se baja un píxel inflado
VISTA_GIRO_GRADOS, VISTA_CROMA_GIRO = 60.0, 12.0   # tono girado más de esto (con croma en ambas) = color falso


def vista_segura_modo() -> str:
    """``LEGERE_VISTA_SEGURA``: ``0`` apaga la guarda de color de la vista (``mejorar``, PDF presentable); por omisión APAGADA (opt-in: `1`)."""
    return os.environ.get("LEGERE_VISTA_SEGURA", "0").strip() or "0"


def _croma_falsa(ref_lab: np.ndarray, out_lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Máscaras (inflada, girada) y croma (original, corregida) por píxel; Lab de OpenCV de 8 bits (a, b con sesgo 128)."""
    ar, br = ref_lab[..., 1] - 128.0, ref_lab[..., 2] - 128.0
    ao, bo = out_lab[..., 1] - 128.0, out_lab[..., 2] - 128.0
    cr, co = np.hypot(ar, br), np.hypot(ao, bo)
    ang = np.degrees(np.abs(np.arctan2(bo, ao) - np.arctan2(br, ar)))
    ang = np.minimum(ang, 360.0 - ang)
    girada = (cr > VISTA_CROMA_GIRO) & (co > VISTA_CROMA_GIRO) & (ang > VISTA_GIRO_GRADOS)
    inflada = co > VISTA_INFLA_K * cr + VISTA_INFLA_C0
    return inflada, girada, cr, co


def _mini(ref: np.ndarray, salida: np.ndarray) -> dict | None:
    """Miniaturas (a ``VISTA_LADO_GUARDA``) y su Lab de la original y la corregida, compartidas por la vista suave y la guarda por píxel.
    ``None`` si la corregida no tiene color que vigilar: croma falsa (inflada > 10 o girada > 12 de croma) exige croma > 10 en la corregida
    en una fracción de píxeles de al menos ``VISTA_GIRO_MIN``; sin ella ni la guarda ni la vista suave por croma falsa actúan."""
    if es_gris_bgr(salida):
        return None
    f = VISTA_LADO_GUARDA / max(ref.shape[:2])
    if f < 1.0:
        tam = (max(1, int(ref.shape[1] * f)), max(1, int(ref.shape[0] * f)))
        o1 = cv2.resize(salida, tam, interpolation=cv2.INTER_AREA)
    else:
        o1 = salida
    lo = cv2.cvtColor(np.ascontiguousarray(o1), cv2.COLOR_BGR2LAB).astype(np.float32)
    if float((np.hypot(lo[..., 1] - 128.0, lo[..., 2] - 128.0) > VISTA_INFLA_C0).mean()) < VISTA_GIRO_MIN:
        return None
    r1 = cv2.resize(ref, tam, interpolation=cv2.INTER_AREA) if f < 1.0 else ref
    return {"lr": cv2.cvtColor(np.ascontiguousarray(r1), cv2.COLOR_BGR2LAB).astype(np.float32), "lo": lo}


def vista_color_segura(ref: np.ndarray, salida: np.ndarray, mini: dict | None | str = "auto") -> np.ndarray | None:
    """Imagen de VISTA con el color bajo control, o ``None`` si la corregida no tiene color falso (la vista es entonces la corregida).

    La corregida es la imagen del reconocedor: sus pasos de contraste (niveles por zona, CLAHE, gamma) actúan por canal y, en papel o tinta de
    color, inflan la croma (papel verde saturado con letras rojas y amarillas) o giran el tono (borde verde en letras sobre magenta, cian
    donde había azul). Aquí, píxel a píxel y con la luminancia de la corregida: el píxel inflado baja a poco más de la croma original, el de
    tono girado vuelve al color original. Lo que solo pierde croma (el blanqueo del papel amarillento, el recibo bajo luz de color) no se toca.
    El texto y las cajas del OCR no cambian: esto solo vive en la vista."""
    if vista_segura_modo() == "0" or ref.ndim != 3 or salida.ndim != 3 or ref.shape != salida.shape or ref.shape[2] < 3:
        return None
    ref, salida = ref[:, :, :3], salida[:, :, :3]
    if ref is salida or np.array_equal(ref, salida):
        return None
    m = _mini(ref, salida) if isinstance(mini, str) else mini
    if m is None:
        return None
    infl, gir, cr1, co1 = _croma_falsa(m["lr"], m["lo"])
    completa = float((infl | gir).mean()) >= VISTA_FRACCION_MIN
    if not completa and float(gir.mean()) < VISTA_GIRO_MIN:
        return None
    rl = cv2.cvtColor(np.ascontiguousarray(ref), cv2.COLOR_BGR2LAB).astype(np.float32)
    ol = cv2.cvtColor(np.ascontiguousarray(salida), cv2.COLOR_BGR2LAB).astype(np.float32)
    infl, gir, cr, co = _croma_falsa(rl, ol)
    ab = ol[..., 1:3] - 128.0
    tope = VISTA_INFLA_TOPE_K * cr + VISTA_INFLA_TOPE_C0
    esc = np.where(infl & completa, tope / np.maximum(co, 1e-3), 1.0)
    esc = esc.astype(np.float32)
    ab = ab * esc[..., None]
    ab = np.where(gir[..., None], rl[..., 1:3] - 128.0, ab)
    res = ol.copy()
    res[..., 1:3] = np.clip(ab + 128.0, 0, 255)
    nueva = cv2.cvtColor(np.clip(res + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    tocado = gir | (infl & completa)
    nueva[~tocado] = salida[~tocado]      # el ida y vuelta por Lab de 8 bits no debe mover lo que no se corrige
    return nueva


VISTA_SUAVE_GMAX = 2.5          # ganancia máxima del contraste de la vista suave (medida: 1.6 0.307, 2.5 0.239, 4 0.241, 8 0.264 de CER)
VISTA_SUAVE_TOPE = 30.0         # máximo de niveles de L que el estirado agrega a un píxel (una banda oscura no se vuelve más oscura: 17/banda_color)
VISTA_PAPEL_UNIFORME = 0.5      # fracción mínima de píxeles a dE < 20 del color mediano para tratar la página como documento de papel uniforme
VISTA_FONDO_CROMA = 20.0        # croma mediana desde la cual el papel es «de color» (no se aclara) y basta poca croma falsa para usar la vista suave
VISTA_FONDO_FALSA_MIN = 0.05    # fracción de croma falsa (inflada o girada) que, en un fondo de color, activa la vista suave


def vista_suave_modo() -> str:
    """``LEGERE_VISTA_SUAVE``: ``0`` apaga la vista suave (queda la guarda por píxel de ``vista_color_segura``); por omisión APAGADA (opt-in: `1`)."""
    return os.environ.get("LEGERE_VISTA_SUAVE", "0").strip() or "0"


def vista_suave(ref: np.ndarray, gmax: float = VISTA_SUAVE_GMAX) -> np.ndarray:
    """Vista de una página a color con la luminancia del ORIGINAL y su color intacto: niveles globales, sin CLAHE ni niveles por zona.

    La imagen del OCR (contraste por zona, CLAHE, proyección de croma) deja la letra hueca, con borde de otro color y moteada; esta vista no
    hereda nada de ella. Tinta más oscura que el papel: el papel pasa a un valor plano (el ruido del papel desaparece) y la tinta se estira
    hasta ``gmax`` veces su distancia al papel; tinta más clara (letra blanca sobre fondo oscuro): lo mismo en espejo. El papel neutro se
    aclara a 240; el de color conserva su tono. Se midió sin aplanado de iluminación: el aplanado a gran escala no mejoró el CER."""
    ref = np.ascontiguousarray(ref[:, :, :3])
    lab = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB)
    L = lab[..., 0].astype(np.float32)
    Lm = L[::2, ::2]
    p_lo, p_hi = np.percentile(Lm, [0.5, 99.5])
    papel = float(np.median(Lm))
    cm = float(np.median(np.hypot(lab[::4, ::4, 1].astype(np.float32) - 128, lab[::4, ::4, 2].astype(np.float32) - 128)))
    cerca = Lm[np.abs(Lm - papel) < 20]
    mad = float(np.median(np.abs(cerca - papel))) if cerca.size else 1.0
    if (papel - p_lo) >= (p_hi - papel):      # tinta más oscura que el papel
        w = papel - mad
        papel_out = max(papel, 240.0) if (papel >= 150 and cm < 10) else papel
        g = float(np.clip(papel_out * 0.9 / max(w - p_lo, 1.0), 1.0, gmax))
        Lo = np.where(L < w, papel_out + (L - w) + np.maximum((L - w) * (g - 1), -VISTA_SUAVE_TOPE), papel_out)
        Lo = np.where(L > papel + 3 * mad, np.minimum(L + (papel_out - papel), 255), Lo)
    else:
        b = papel + mad
        g = float(np.clip((255 - papel) * 0.9 / max(p_hi - b, 1.0), 1.0, gmax))
        Lo = np.where(L > b, papel + (L - b) + np.minimum((L - b) * (g - 1), VISTA_SUAVE_TOPE), papel)
        Lo = np.where(L < papel - 3 * mad, L, Lo)
    lab[..., 0] = np.clip(Lo + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _papel_uniforme(ref: np.ndarray) -> tuple[float, float]:
    """(fracción de píxeles a dE < 20 del color mediano, croma mediana) a 512 px: separa el documento de papel uniforme de la foto."""
    f = 512 / max(ref.shape[:2])
    r = cv2.resize(ref, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1.0 else ref
    lab = cv2.cvtColor(np.ascontiguousarray(r), cv2.COLOR_BGR2LAB).astype(np.float32)
    med = np.median(lab.reshape(-1, 3), axis=0)
    return float((np.linalg.norm(lab - med, axis=2) < 20).mean()), float(np.hypot(med[1] - 128, med[2] - 128))


def vista_suave_aplica(ref: np.ndarray, salida: np.ndarray, vista_cl, mini: dict | None | str = "auto") -> bool:
    """¿La vista de esta página lleva la luminancia suave del original? Solo documentos de papel uniforme (no fotos) cuando el juez eligió
    la proyección de croma, la guarda de croma falsa actúa entera, o el fondo es de color y hay croma falsa apreciable."""
    if vista_suave_modo() == "0" or ref.ndim != 3 or salida.ndim != 3 or ref.shape != salida.shape or ref.shape[2] < 3:
        return False
    ref, salida = ref[:, :, :3], salida[:, :, :3]
    if np.array_equal(ref, salida):
        return False
    if vista_cl is None:
        m = _mini(ref, salida) if isinstance(mini, str) else mini
        if m is None:
            return False
    uniforme, cm = _papel_uniforme(ref)
    if uniforme < VISTA_PAPEL_UNIFORME:
        return False
    if vista_cl is not None:
        return True
    infl, gir, _, _ = _croma_falsa(m["lr"], m["lo"])
    falsa = float((infl | gir).mean())
    return falsa >= VISTA_FRACCION_MIN or (cm >= VISTA_FONDO_CROMA and falsa >= VISTA_FONDO_FALSA_MIN)


def guarda_vista_color(ref, salida, vista_cl, diag=None, foto=False, sin_suave=False):
    """Vista final, o ``None`` = la corregida. Documento de papel uniforme con croma falsa o con proyección de croma: ``vista_suave`` del
    original; foto u otro caso: la de croma (si el juez la eligió) o la guarda por píxel ``vista_color_segura``. Encima, en lo que no es foto,
    los rellenos planos del original (``rellenos``) vuelven con su color: el reconocedor los trata como papel y los inventa."""
    mini = "auto"
    if vista_cl is None and ref.ndim == 3 and salida.ndim == 3 and ref.shape == salida.shape and ref.shape[2] >= 3 and not np.array_equal(ref, salida):
        mini = _mini(ref[:, :, :3], salida[:, :, :3])      # una sola vez para la vista suave y la guarda por píxel
    if not foto and not sin_suave and vista_suave_aplica(ref, salida, vista_cl, mini):
        if diag is not None:
            diag["vista_color_suave"] = True
        base = vista_suave(ref)
    elif vista_cl is not None:
        base = vista_cl
    else:
        base = vista_color_segura(ref, salida, mini)
        if base is not None and diag is not None:
            diag["vista_color_segura"] = True
    if foto or rellenos.modo() == "0" or ref.ndim != 3 or salida.shape != ref.shape or np.array_equal(ref, salida):
        return base
    mask = rellenos.mascara(ref)
    if mask is None:
        return base
    parte = base if base is not None else salida
    sel = mask > 0
    if np.array_equal(parte[sel][:, :3] if parte.ndim == 3 else parte[sel], ref[sel][:, :3]):
        return base
    nueva = np.ascontiguousarray(parte[:, :, :3]).copy()
    nueva[sel] = ref[sel][:, :3]
    if diag is not None:
        diag["vista_rellenos"] = True
    return nueva


def corregir(img: np.ndarray, diag: dict, nivel: int = 1,
             modelos_dir: str | os.PathLike | None = None,
             vista: dict | None = None) -> tuple[np.ndarray, Transformacion]:
    """Aplica deskew + solo las recetas que las banderas de ``diag`` piden (ver ``_corregir``). Devuelve ``(imagen, Transformacion)``."""
    salida, transformacion, _ = _corregir(img, diag, nivel, modelos_dir, vista)
    return salida, transformacion


def corregir_con_vista(img: np.ndarray, diag: dict, nivel: int = 1,
                       modelos_dir: str | os.PathLike | None = None,
                       vista: dict | None = None) -> tuple[np.ndarray, Transformacion, np.ndarray | None]:
    """Como ``corregir`` pero devuelve también la imagen de VISTA: cuando el juez de ``color_legible`` elige la proyección de croma, el OCR
    lee una página en gris y la vista es esa luminancia con el color del original (``vista_color``); en cualquier otro caso (hoy, cruda, la
    compuerta no actuó) es ``None`` y lo que se muestra es la imagen de siempre. Misma decisión del juez que ``corregir``."""
    return _corregir(img, diag, nivel, modelos_dir, vista)


def _corregir(img: np.ndarray, diag: dict, nivel: int = 1,
              modelos_dir: str | os.PathLike | None = None,
              vista: dict | None = None) -> tuple[np.ndarray, Transformacion, np.ndarray | None]:
    """Aplica deskew + solo las recetas que las banderas de ``diag`` piden.

    nivel 1 = receta suave; nivel 2 = reintento agresivo (parámetros más
    fuertes y aplana el fondo aunque la sombra sea solo moderada). Nunca
    aplica rotación 90/180/270 (eso es de ``motores.orientacion``) ni
    reescala salvo texto diminuto (``reescalado``, ``LEGERE_REESCALAR=0`` lo apaga): la Transformacion
    lleva rotacion=0, escala=1.0 (o el factor de ampliación) y ``deskew_grados`` registra la rotación antihoraria aplicada (=-skew).

    Orden de aplicación: deskew → ruido → fondo → CLAHE → gamma → afilado.
    La gamma solo se aplica para ACLARAR (brillo medio ≤ 140).
    La gamma va tras CLAHE para que el brillo final quede en el objetivo, y
    se omite si se aplanó el fondo (el flat-field ya normaliza el brillo;
    una gamma encima lo desharía).

    ``vista`` (dict de salida, opcional): en una FOTO corregida con UVDoc deja ``geo`` (la imagen con la MISMA geometría
    que la devuelta pero sin ninguna corrección fotométrica) y ``valido`` (255 = píxel real; 0 = vacío del desabombado o
    borde del giro), para que
    ``pre.vista.componer`` arme la imagen que SE MIRA (la corregida es para el reconocedor). No cambia el resultado.

    «Imagen limpia sale INTACTA» rige para el nivel 1. El nivel 2 es un reintento (solo corre si la primera pasada
    salió floja y se conserva solo si gana) y su única diferencia SIN bandera es aplanar el fondo con sombra moderada
    (``UMBRAL_SOMBRA_MODERADA`` < sombra <= ``UMBRAL_SOMBRA``): verificado en 250 páginas XFUND, las 9 que cambian
    sin bandera tienen sombra 17-28 (``benchmark/verificacion/imagen/intacta.py``). No es la ampliación de letra
    pequeña ni un defecto sin medir; se deja así a propósito.

    Decisión fase 0 (``benchmark/fase0/exp_nivel2.py``, 43 bases con GT,
    jun 2026): el escalafón nivel 2 SE QUEDA — forzado sobre degradadas baja
    el CER macro 0.2383 → 0.2263 (gana en 25 de 37 reintentos) sin dañar
    limpias (+0.00007) — y **sauvola NO entra a la receta agresiva**: como
    paso final de nivel 2 empeora el agregado (+0.0012 de CER vs nivel 2
    tal cual; gana algunas `fuerte` pero pierde `media`). Números completos
    en ``benchmark/RESULTADOS-FASE0.md`` §6.
    """
    agresivo = nivel >= 2
    transformacion = Transformacion()
    salida = img
    diag_entrada = diag        # ``diag`` se rebinda al re-diagnosticar; el registro del aplanado va al diccionario del llamador
    era_foto = bool(diag.get("foto"))
    mascara_papel = diag_pagina = geo = valido = None
    # página nacida digital (solo si alguien pide la vista): la vista es el ORIGINAL con la misma geometría (``pre.digital``)
    es_digital = (vista is not None and not era_foto and digital.activa() and not desenfoque.activo()
                  and digital.nacida_digital(img))

    if desenfoque.activo():
        # PRIMER paso (opt-in): la deconvolución va antes de todo lo no lineal (niveles, CLAHE, gamma, aplanado) y antes
        # de la perspectiva de foto, que cambiaría la PSF. Página nítida / poca luz / letra fuera de calibración: intacta.
        salida, diag["desenfoque"] = desenfoque.aplicar(salida, diag)

    if diag.get("foto"):
        # foto de celular: perspectiva/curvatura/sombras y se re-diagnostica la
        # imagen resultante (las banderas de la foto original ya no valen)
        salida, pasos = foto.corregir_foto(salida, diag, modelos_dir)
        mascara_papel = diag.pop("_papel_mascara", None)      # papel en coordenadas de la imagen corregida
        if vista is not None and "uvdoc" in pasos:
            geo = salida                      # geometría final de UVDoc, sin fotometría (``salida`` se reasigna, no se muta)
            valido = _valido_uvdoc(salida)
        diag_pagina = diag
        if pasos:
            diag["foto_correccion"] = pasos
            transformacion.invertible = False
            # Sin cjk= A PROPÓSITO: en fotos CJK el camino CJK (sin CLAHE, mediana con grano) no gana; medido en
            # benchmark/verificacion/cjkruido-oct21 (24 fotos pálidas n.s., una página mucho peor).
            sub = diagnostico.diagnosticar(salida)
            diag = {**sub, "foto": False}

    # sombra de borde duro (mano, celular, pliegue): el gaussiano de la bandera de iluminación la diluye y no la enciende;
    # el mapa morfológico respeta el escalón. Compuerta: solo un salto de papel continuo y largo; si no, no se toca nada.
    # Se aplana al principio (a la resolución de entrada: ampliar antes mezcla los bloques de JPEG que el aplanado multiplica)
    # y se re-diagnostica: con la sombra el contraste y la nitidez medidos eran los del escalón («borrosa» falsa, tamaño de letra).
    modo_sombra = _sombra_dura_modo()
    # En una foto (mesa, bordes de la hoja, fondo de colores) el borde página/mesa enciende la compuerta y el aplanado borra el texto
    # (UVDoc prueba 0.063 -> 0.137): las fotos siguen su propio camino.
    plano_hecho = False
    registro = {"motivo": "apagado" if modo_sombra == "0" else "foto"}
    if modo_sombra != "0" and not era_foto:
        borde = sombra_dura.analizar_borde(salida)
        plano_hecho = bool(borde["dispara"]) or (modo_sombra == "2" and bool(diag.get("iluminacion_desigual", False)))
        registro = {"motivo": borde["motivo"]}
    if plano_hecho:
        medida: dict = {}
        salida_plana = sombra_dura.aplanar_morfologico(salida, info=medida)
        if medida.get("aplicado", True) is False:
            plano_hecho = False       # la «sombra» cae sobre la mesa, no sobre papel: la página sigue su camino de siempre
            diag_entrada["sombra_dura"] = {"decision": "no_papel", "motivo": registro["motivo"], **medida}
        else:
            salida = salida_plana
        # solo si se aplanó (como ``foto_correccion``): una página sin sombra deja el diagnóstico del llamador intacto
    if plano_hecho:
        diag_entrada["sombra_dura"] = {"decision": "aplanada", "motivo": registro["motivo"], **medida}
        diag = {**diagnostico.diagnosticar(salida), "foto": diag.get("foto", False)}

    if not diag.get("foto"):
        # texto diminuto (entrada a ~72 dpi): se amplía ANTES del deskew (orden rotación → escala → deskew
        # que invierte pdf_buscable). Una página a resolución normal no se toca.
        previa = salida
        salida, transformacion.escala = reescalado.reescalar(salida, diag)
        if geo is not None and transformacion.escala != 1.0:
            geo = cv2.resize(geo, (salida.shape[1], salida.shape[0]), interpolation=cv2.INTER_CUBIC)
            valido = cv2.resize(valido, (salida.shape[1], salida.shape[0]), interpolation=cv2.INTER_AREA)
        if mascara_papel is not None and mascara_papel.shape[:2] != salida.shape[:2]:
            mascara_papel = cv2.resize(mascara_papel, (salida.shape[1], salida.shape[0]), interpolation=cv2.INTER_AREA)
        if transformacion.escala > 1.0 and reescalado.modo_rediagnostico() != "0":
            # el diagnóstico se midió sobre la imagen diminuta (nitidez, ruido); tras ampliar, las banderas que dependen de la
            # escala se miden de nuevo. Solo si se reescaló: una página a resolución normal sale idéntica y sin costo.
            diag = reescalado.rediagnosticar(salida, diag, previa)

    skew = float(diag.get("skew_estimado_grados", 0.0))
    if abs(skew) > UMBRAL_DESKEW:
        salida = geometria.rotar_sin_recorte(salida, -skew)
        if geo is not None:
            geo = geometria.rotar_sin_recorte(geo, -skew)
            valido = 255 - geometria.rotar_sin_recorte(255 - valido, -skew)
        transformacion.deskew_grados = -skew
        if mascara_papel is not None:     # fuera = 255 para que el borde blanco del giro sea «fuera del papel»
            mascara_papel = 255 - geometria.rotar_sin_recorte(255 - mascara_papel, -skew)

    ref_geo = salida          # el original con la geometría final (escala y giro ya aplicados), sin ninguna corrección fotométrica
    if diag.get("ruidosa", False):
        salida = quitar_ruido(salida, nivel=2 if agresivo else 1)

    modo_color = diagnostico.color_legible_modo()
    con_compuerta = modo_color != "0" and color_legible(diag)

    def _contraste(salida: np.ndarray, diag: dict) -> np.ndarray:
        sombra = float(diag.get("sombra", 0.0))
        fondo_aplanado = plano_hecho or diag.get("iluminacion_desigual", False) or (
            agresivo and sombra > diagnostico.UMBRAL_SOMBRA_MODERADA
        )
        modo_niveles = _niveles_modo()
        zona_con_bandera = modo_niveles in ("1", "2", "3") and any(
            diag.get(b, False) for b in ("oscura", "lavada", "bajo_contraste", "tinta_tenue"))
        por_zona = zona_con_bandera and float(diag.get("contraste_tinta", 0.0)) < _niveles_contraste_max()
        if fondo_aplanado and not (por_zona and modo_niveles == "3"):
            if not plano_hecho:
                salida = aplanar_fondo(salida)
            # ``niveles_tras_aplanado`` es solo para páginas SIN bandera por zona: con bandera y contraste sobre el umbral
            # (``_niveles_contraste_max``) los niveles no actúan en ninguna forma (con degradado el contraste global se
            # infla y reaplicarlos tras el aplanado empeoraba el CER: 0.254 frente a 0.120 en el banco con sombra)
            if not zona_con_bandera and modo_niveles != "0":
                # el aplanado conserva la razón tinta/papel: con tinta lavada deja ~25 niveles de contraste y el detector
                # no la ve (ablación del banco de fotometría: sombra + tinta tenue 0.026 con aplanado, 0.0024 con niveles)
                # en fotos (desenfoque + JPEG) la «tinta» local ya pasa de 100 sin estar lavada: ahí se exige la razón tinta/papel
                salida = niveles.niveles_tras_aplanado(
                    salida, razon_min=niveles.RAZON_TINTA_FOTO if era_foto else None)
        if por_zona:
            salida = niveles.niveles_por_zona(salida)

        clahe_cjk_no = bool(diag.get("cjk")) and float(diag.get("contraste_tinta", 0.0)) >= _clahe_cjk_max()
        if diag.get("bajo_contraste", False) and not (por_zona and modo_niveles in ("2", "3")) and not clahe_cjk_no:
            salida = clahe(salida, clip=_CLAHE_CLIP[2 if agresivo else 1])

        if ((diag.get("oscura", False) or diag.get("lavada", False)) and not fondo_aplanado
                and not (por_zona and modo_niveles in ("2", "3"))):
            # solo aclara: oscurecer una página «lavada» pintaba el papel de gris y
            # saturaba la tinta (auditoría 2026-10 §4); LEGERE_GAMMA_OSCURECE=1 lo restaura
            if _gamma_oscurece() or float(_gris(salida).mean()) <= GAMMA_BRILLO_OBJETIVO:
                salida = gamma_adaptativo(salida, GAMMA_BRILLO_OBJETIVO)

        if diag.get("borrosa", False):
            salida = afilar(salida, cantidad=_AFILADO[2 if agresivo else 1])

        return salida

    vista_cl = None
    ref_vista = salida        # color de la página ANTES del contraste: la guarda de la vista compara contra él
    if con_compuerta:
        # papel e tinta casi isoluminantes: el gris no los separa pero el color sí. Los pasos de contraste (niveles, CLAHE, gamma) se
        # midieron sobre el gris y estiran ruido hasta destruir la tinta (kiso: 0.22 de CER más que leer sin corregir)
        es_hoy = False        # la salida es el preprocesado de siempre (la compuerta no actuó)
        diag_cruda = {**diag, "oscura": False, "lavada": False, "bajo_contraste": False, "tinta_tenue": False}
        cruda = _contraste(salida, diag_cruda)
        elegida = cruda
        if modo_color == "3":
            # tercera vuelta (se conserva para comparar): cruda por omisión, los niveles ganan por JUEZ_MARGEN
            niv = _contraste(salida, diag)
            veredicto = _juez_niveles(cruda, niv, modelos_dir)
            diag_entrada["color_legible_juez"] = veredicto
            if veredicto.get("decision") == "niveles":
                elegida = niv
                es_hoy = True
        elif modo_color in ("1", "4"):
            # cuarta vuelta: HOY (el preprocesado de siempre) es el candidato por omisión; la cruda o la proyección de croma lo
            # reemplazan solo si el reconocedor las lee mejor por JUEZ4_MARGEN. En el peor caso la salida es la de hoy.
            hoy = _contraste(salida, diag)
            cand = {"hoy": hoy}
            if not np.array_equal(cruda, hoy):
                cand["cruda"] = cruda
            croma = None
            try:
                motores = _motores_juez(modelos_dir)
                if motores is not None:
                    croma = proyeccion_croma(salida, motores[0].detectar(cruda, JUEZ_LADO) + motores[0].detectar(hoy, JUEZ_LADO))
            except Exception:       # noqa: BLE001
                croma = None
            if croma is not None:
                cand["croma"] = croma
            if len(cand) > 1:
                v = _juez_candidatas(cand, modelos_dir)
                conf = v.pop("conf", None)
                v.pop("cajas", None)
                if conf is not None:
                    v["conf"] = conf
                    alt = max((k for k in conf if k != "hoy"), key=lambda k: conf[k])
                    v["decision"] = alt if conf[alt] > conf["hoy"] + JUEZ4_MARGEN else "hoy"
                else:
                    v["decision"] = "hoy"
                diag_entrada["color_legible_juez"] = v
                elegida = cand[v["decision"]]
                es_hoy = v["decision"] == "hoy"
            else:
                elegida = hoy
                es_hoy = True
        elif modo_color == "5":
            # investigación: croma forzada (sin juez)
            motores = _motores_juez(modelos_dir)
            croma = proyeccion_croma(salida, motores[0].detectar(cruda, JUEZ_LADO)) if motores else None
            if croma is not None:
                elegida = croma
        if not es_hoy:
            diag_entrada["color_legible"] = True
            if modo_color in ("1", "4", "5") and elegida.ndim == 3 and (elegida[..., 0] == elegida[..., 1]).all()                     and salida.shape == elegida.shape and salida.ndim == 3 and not np.array_equal(elegida, cruda):
                vista_cl = vista_color(salida, elegida[:, :, 0])      # la proyección de croma es gris: la vista conserva el color del original
        salida = elegida
    else:
        salida = _contraste(salida, diag)

    if vista is not None and geo is not None and geo.shape[:2] == salida.shape[:2]:
        vista["geo"], vista["valido"] = geo, valido

    if mascara_papel is not None and diag_pagina is not None:
        poli = foto.poligono_papel(mascara_papel)
        if poli:
            diag_pagina["foto_papel"] = poli      # contorno del papel en px de la imagen corregida (ver foto.py)

    if vista is not None and es_digital and not plano_hecho:
        diag_entrada["vista_digital"] = True
        vista_cl = None if (ref_geo.shape == salida.shape and np.array_equal(ref_geo, salida)) else ref_geo
        if vista_cl is not None and digital.activa_mixta() and ref_geo.shape == salida.shape and ref_geo.ndim == 3:
            # escaneo oscuro pegado en una página nativa: ahí la vista es la corregida (el resto sigue siendo el original). La región se mide en
            # el ORIGINAL (a escala nativa: reescalar alisaría el grano) y se lleva a la geometría final con la misma escala y giro
            reg = digital.region_ilegible(img)
            if reg is not None:
                if transformacion.escala != 1.0:
                    reg = cv2.resize(reg, (int(round(reg.shape[1] * transformacion.escala)), int(round(reg.shape[0] * transformacion.escala))),
                                     interpolation=cv2.INTER_NEAREST)
                if transformacion.deskew_grados:
                    reg = 255 - geometria.rotar_sin_recorte(255 - reg * 255, transformacion.deskew_grados)
                    reg = (reg > 127).astype(np.uint8)
                if reg.shape[:2] != ref_geo.shape[:2]:
                    reg = cv2.resize(reg, (ref_geo.shape[1], ref_geo.shape[0]), interpolation=cv2.INTER_NEAREST)
                vista_cl = ref_geo.copy()
                vista_cl[reg > 0] = salida[reg > 0]
                diag_entrada["vista_mixta"] = True
    elif vista is not None:
        mesa = False        # foto con mesa que preservar: ahí ``pre.vista`` compone papel corregido + mesa original y la vista suave no corresponde
        if geo is not None:
            from legereocr.pre import vista as _vista
            mesa = _vista.papel_de(geo, None, valido) is not None
        # la vista suave (luminancia del original) no corresponde a una foto (antes o después del recorte) ni a donde la vista de hoy refuerza
        # la tinta por desenfoque (afilado o deconvolución): ahí el original tiene menos contraste que la imagen corregida
        d_des = diag_entrada.get("desenfoque")
        des = isinstance(d_des, dict) and d_des.get("tipo") not in (None, "fuera_de_rango", "poca_luz", "letra_fuera_de_calibracion", "nitida")
        vista_cl = guarda_vista_color(ref_vista, salida, vista_cl, diag_entrada,
                                      foto=mesa or era_foto, sin_suave=bool(diag.get("borrosa")) or des)
    if vista is not None and vista_cl is not None:
        vista["color"] = vista_cl      # ``pre.vista.vista_de`` la usa como base de lo que se muestra
    return salida, transformacion, vista_cl

"""Métricas baratas por imagen (<20 ms a 2000 px) y banderas de defectos.

Cada bandera dispara (o no) su receta en ``recetas.corregir``; una página
limpia no enciende ninguna y pasa al OCR sin tocarse.
"""

from __future__ import annotations
from .. import _entorno

import os

import cv2
import numpy as np
from ..percentil import percentil

from . import foto as _foto
from . import geometria

# Umbrales del diseño (docs/DISENO.md) + calibración con fixtures sintéticas (tests/test_pre.py).
UMBRAL_OSCURA = 90.0           # brillo medio por debajo → oscura
UMBRAL_LAVADA = 180.0          # brillo medio por encima (y tinta desvanecida) → lavada
UMBRAL_BAJO_CONTRASTE = 100.0  # rango fondo-tinta (niveles de gris) por debajo
UMBRAL_SIN_TINTA = 15.0        # rango por debajo: no hay tinta que realzar (página en blanco)
UMBRAL_TINTA_TENUE = 6.0       # rango suavizado papel-tinta por encima (con rango < SIN_TINTA): hay tinta, pero tenue
UMBRAL_BORROSA = 1.5           # nitidez (varianza del laplaciano normalizada) por debajo
UMBRAL_RUIDOSA = 4.0           # diferencia media con la mediana 3×3 por encima
UMBRAL_RUIDO_FONDO_CJK = 0.5   # en escritura CJK la bandera ruidosa exige además ruido en el fondo (ver ``_ruido_fondo``)
UMBRAL_RUIDO_FONDO_CJK_FUERTE = 0.7   # en CJK, ruido de fondo desde el que la página es «ruidosa» aunque la métrica global no pase de 4
UMBRAL_SOMBRA = 30.0           # rango p95-p5 del fondo estimado por encima
UMBRAL_SOMBRA_MODERADA = 15.0  # nivel 2 de corregir() aplana el fondo desde aquí

_LADO_TRABAJO = 1600   # las métricas se miden a lo sumo a este lado (acota el costo)
_LADO_COLOR = 800      # el contraste de color se mide a este lado (a 1600 daba lo mismo en la decisión y costaba 4 veces más)
_PESOS_BGR = np.array([0.114, 0.587, 0.299], np.float32)
_CROMA_PAPEL_MIN = 15.0  # croma del papel (niveles) desde el que se juzga si la tinta es gris
_SIN_DISTANCIA = 255.0  # recta papel-tinta indeterminada: cuenta como «tinta con color» (no excluye)
_LADO_FONDO = 128      # gris reducido para estimar el fondo de iluminación


def diagnosticar(img: np.ndarray, exif_camara: bool = False, cjk: bool = False, modelos_dir=None) -> dict:
    """Mide brillo, contraste, nitidez, ruido, sombra y skew, y deriva banderas.

    Acepta BGR o gris (uint8); todas las claves del dict resultante son
    serializables a JSON (van directo a ``Pagina.diagnostico``).

    Nota sobre ``lavada``: el papel blanco normal ya da brillo medio 210-235,
    así que «brillo > 180» a secas marcaría toda página limpia; se exige
    además contraste pobre (tinta desvanecida: rango papel-tinta < 100, no la
    desviación estándar global) para respetar la regla de oro del diseño (docs/DISENO.md)
    (página limpia, aunque tenga poca tinta → intacta).
    """
    if img is None or img.size == 0:
        raise ValueError("imagen vacía: no se puede diagnosticar")
    if img.ndim == 2:
        gris = img
    else:
        codigo = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        gris = cv2.cvtColor(img, codigo)
    if gris.dtype != np.uint8:
        gris = np.clip(gris, 0, 255).astype(np.uint8)
    g = geometria.reducir_lado(gris, _LADO_TRABAJO)

    media, desviacion = cv2.meanStdDev(g)
    brillo = float(media[0, 0])
    contraste = float(desviacion[0, 0])
    contraste_tinta = _contraste_tinta(g)
    bajo_contraste = UMBRAL_SIN_TINTA <= contraste_tinta < UMBRAL_BAJO_CONTRASTE
    tinta_tenue = contraste_tinta < UMBRAL_SIN_TINTA and _contraste_tinta_suave(g) >= UMBRAL_TINTA_TENUE

    # Varianza del laplaciano normalizada por la varianza del gris: invariante
    # a brillo/ganancia (una página oscura pero nítida no debe salir "borrosa").
    _, lap_desv = cv2.meanStdDev(cv2.Laplacian(g, cv2.CV_16S, ksize=3))
    nitidez = float(lap_desv[0, 0]) ** 2 / max(contraste, 5.0) ** 2

    ruido = float(cv2.mean(cv2.absdiff(g, cv2.medianBlur(g, 3)))[0])

    sombra = _sombra(g)

    skew = geometria.estimar_skew(g)

    banderas = {
        "brillo_medio": brillo,
        "contraste": contraste,
        "contraste_tinta": contraste_tinta,
        "nitidez": nitidez,
        "ruido": ruido,
        "sombra": sombra,
        "skew_estimado_grados": skew,
        "oscura": brillo < UMBRAL_OSCURA,
        "lavada": brillo > UMBRAL_LAVADA and bajo_contraste,
        "bajo_contraste": bajo_contraste,
        "tinta_tenue": tinta_tenue,
        "borrosa": nitidez < UMBRAL_BORROSA,
        "ruidosa": _ruidosa(g, ruido, cjk),
        "iluminacion_desigual": sombra > UMBRAL_SOMBRA,
    }
    if (bajo_contraste or tinta_tenue) and img.ndim == 3 and img.shape[2] >= 3 and color_legible_modo() != "0":
        (banderas["contraste_color"], banderas["contraste_niveles"], banderas["tinta_gris_pos"],
         banderas["tinta_gris_dist"]) = _contraste_color(img)
    if cjk:
        banderas["cjk"] = True      # solo con escritura CJK: ``recetas.corregir`` ajusta el CLAHE (ver ``CJK_CLAHE_CT_MAX``)
    # foto de celular (página con fondo alrededor); apagable con LEGERE_FOTO=0
    banderas.update(_foto.detectar_foto(img, exif_camara=exif_camara, modelos_dir=modelos_dir))
    return banderas


def color_legible_modo() -> str:
    """``LEGERE_COLOR_LEGIBLE``: ``0`` apagado; ``1`` una página de bajo contraste en gris cuyo color SÍ separa la tinta
    (papel e tinta casi isoluminantes) no recibe niveles, CLAHE ni gamma (``recetas.color_legible``), salvo que el juez de
    ``recetas._juez_candidatas`` lea mejor la cruda o la proyección de croma que HOY; ``2`` = la compuerta sin juez; ``3`` = juez de la
    tercera vuelta; ``5`` = croma forzada (investigación)."""
    return os.environ.get("LEGERE_COLOR_LEGIBLE", "1").strip() or "1"


def _contraste_color(img: np.ndarray) -> tuple[float, float, float, float]:
    """Contraste de tinta (como ``_contraste_tinta``) del eje de color de mayor varianza (PCA), en niveles de GRIS equivalentes:
    la proyección sobre el eje se divide por raiz(3) (un gris puro mide en su eje lo mismo que en gris) y NO se estira a 0-255, así que
    una página gris de poco contraste no sube («lavada»), pero papel e tinta isoluminantes (verde y naranja: 10 en gris) miden cientos.
    Solo se pide en páginas a color con bandera de contraste bajo (costo cero en el resto) y a ``_LADO_COLOR`` px de lado.

    Devuelve también dónde cae el GRIS sobre la recta papel -> extremo de la tinta (``tinta_gris_pos``: 1 = en el extremo, < 1 = antes,
    entre papel y tinta; > 1 = más allá) y qué tan lejos pasa esa recta del eje gris (``tinta_gris_dist``, niveles de color). Una tinta
    GRIS sobre papel de color (el color lo pone el papel) cae más allá del extremo y pasa pegada al eje gris; una tinta con color propio
    (naranja sobre verde, azul sobre naranja) tiene el gris antes del extremo o la recta lejos de él.

    Y ``contraste_niveles``: el contraste de tinta en gris que dejaría ``niveles_por_zona`` (mismo mapa lineal de gris a los tres canales con el
    papel y la tinta globales): si es alto, los niveles SÍ entregan una página legible; si es bajo (los canales se saturan y el color se pierde)
    la receta no sirve aunque el gris diga que falta contraste."""
    chico = geometria.reducir_lado(img[:, :, :3], _LADO_COLOR)
    x = chico.reshape(-1, 3).astype(np.float32)
    paso = max(1, len(x) // 100000)
    m = x[::paso].mean(0)
    _, v = np.linalg.eigh(np.cov((x[::paso] - m).T))
    comp = ((x - m) @ v[:, -1]).reshape(chico.shape[:2]) / np.float32(3 ** 0.5)
    if float(np.median(comp)) < 0.5 * (float(comp.min()) + float(comp.max())):
        comp = -comp                     # el papel (mayoría) arriba, como en gris
    tinta = cv2.erode(comp, np.ones((3, 3), np.uint8))
    papel_p = float(np.percentile(comp, 80.0))
    tinta_p, tinta_1 = (float(q) for q in np.percentile(tinta, (0.5, 1.0)))
    cc = max(papel_p - tinta_p, 0.0)
    niveles = _contraste_niveles(chico)
    plano = comp.reshape(-1)
    extremo, papel = x[tinta.reshape(-1) <= tinta_1], x[plano >= papel_p]
    if len(extremo) < 8 or len(papel) < 8:
        return cc, niveles, 0.0, _SIN_DISTANCIA
    media_papel, media_tinta = papel.mean(0), extremo.mean(0)
    if float(_PESOS_BGR @ media_tinta) >= float(_PESOS_BGR @ media_papel):
        return cc, niveles, 0.0, _SIN_DISTANCIA       # letra más CLARA que el fondo (página invertida): no es «tinta gris sobre papel de color»
    ortogonal = np.eye(3, dtype=np.float32) - np.float32(1.0 / 3.0)          # quita la componente gris
    pc = ortogonal @ media_papel
    pu = ortogonal @ media_tinta - pc
    n2 = float(pu @ pu)
    if n2 < 1e-6 or float(pc @ pc) < _CROMA_PAPEL_MIN ** 2:
        return cc, niveles, 0.0, _SIN_DISTANCIA       # papel gris/blanco: la recta cruza el eje gris en el propio papel, la prueba no dice nada
    pos = -float(pc @ pu) / n2
    return cc, niveles, pos, float(np.linalg.norm(pc + pos * pu))


def _contraste_niveles(chico: np.ndarray) -> float:
    """Contraste de tinta en gris tras el mapa lineal de ``niveles.niveles_por_zona`` (papel p80 y tinta p0.5 globales del gris)."""
    g = cv2.cvtColor(chico, cv2.COLOR_BGR2GRAY)
    k = np.ones((3, 3), np.uint8)
    papel, tinta = percentil(g, 80.0), percentil(cv2.erode(g, k), 0.5)
    if papel - tinta < 6.0:
        return 0.0
    estirada = np.clip((chico.astype(np.float32) - tinta) * (255.0 / max(papel - tinta, 1.0)), 0.0, 255.0).astype(np.uint8)
    g2 = cv2.cvtColor(estirada, cv2.COLOR_BGR2GRAY)
    return max(percentil(g2, 80.0) - percentil(cv2.erode(g2, k), 0.5), 0.0)


def _umbral_fondo_fuerte_cjk() -> float:
    """``LEGERE_CJK_RUIDO_FONDO``: ruido de fondo (ver ``_ruido_fondo``) desde el que una página CJK es «ruidosa» aunque
    ``ruido`` no pase de ``UMBRAL_RUIDOSA``. Defecto ``UMBRAL_RUIDO_FONDO_CJK_FUERTE``; ``0`` lo apaga."""
    try:
        return _entorno.real("LEGERE_CJK_RUIDO_FONDO", UMBRAL_RUIDO_FONDO_CJK_FUERTE)
    except ValueError:
        return UMBRAL_RUIDO_FONDO_CJK_FUERTE


def _ruidosa(g: np.ndarray, ruido: float, cjk: bool) -> bool:
    """Bandera ``ruidosa``. Latino: ``ruido`` > ``UMBRAL_RUIDOSA``. CJK: además exige ruido en el fondo, y con ruido de
    fondo fuerte (grano de sensor, JPEG tosco: la mediana 3x3 de fondo es alta aunque el trazo borroso baje la métrica
    global) lo es sin más (``benchmark/idiomas/RESULTADOS-cjkruido-oct21.md``)."""
    if not cjk:
        return ruido > UMBRAL_RUIDOSA
    fondo = _ruido_fondo(g)
    if ruido > UMBRAL_RUIDOSA and fondo >= UMBRAL_RUIDO_FONDO_CJK:
        return True
    fuerte = _umbral_fondo_fuerte_cjk()
    return fuerte > 0 and fondo >= fuerte


def ruido_fondo_imagen(img: np.ndarray) -> float:
    """``_ruido_fondo`` de una imagen BGR/gris, a la escala de trabajo del diagnóstico."""
    gris = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    return _ruido_fondo(geometria.reducir_lado(gris, _LADO_TRABAJO))


def _ruido_fondo(g: np.ndarray) -> float:
    """Diferencia media con la mediana 3x3 SOLO lejos de la tinta (ventanas 7x7 sin trazo).

    La métrica ``ruido`` completa mide también los trazos: en ideogramas densos y nítidos (trazo de 1-2 px) la
    mediana 3x3 los erosiona y una página limpia sale «ruidosa» (5-10 frente al umbral 4); la receta de ruido
    (mediana) entonces destruye los trazos finos (CER 0.25 frente a 0.01). El ruido real del sensor sí aparece en el fondo.
    """
    corte = (percentil(g, 90) + percentil(g, 2)) / 2.0
    tinta = (g < corte).astype(np.uint8)
    # «cerca de tinta» = ventana 7x7 con >= 4 px oscuros: un trazo la llena, una mota suelta de ruido no
    lejos = cv2.boxFilter(tinta, cv2.CV_16U, (7, 7), normalize=False) < 4
    if not lejos.any():
        return 0.0
    return float(cv2.absdiff(g, cv2.medianBlur(g, 3))[lejos].mean())


def _contraste_tinta(g: np.ndarray) -> float:
    """Rango entre el papel y la tinta más oscura (niveles de gris, 0-255).

    Se mide sobre la tinta y no con la desviación estándar de toda la página:
    esta baja cuando hay poca tinta (formulario limpio con un logo) y confunde
    una página limpia con una desvanecida. El papel es el percentil 80 y la
    tinta el percentil 0.5 del gris erosionado (la erosión 3×3 conserva los
    trazos finos que la reducción aclara). Una página sin tinta da ≈0.
    """
    tinta = cv2.erode(g, np.ones((3, 3), np.uint8))
    papel_p, tinta_p = percentil(g, 80.0), percentil(tinta, 0.5)
    return float(max(papel_p - tinta_p, 0.0))


def _contraste_tinta_suave(g: np.ndarray) -> float:
    """Como ``_contraste_tinta`` pero sobre el gris suavizado (sigma 1.5): el ruido del sensor se promedia y el trazo no.

    Separa una página en blanco con ruido (≈1-3 niveles incluso a sigma 6) de una con tinta tenue (≈9-11 con
    papel 240 y tinta 225): ``tinta_tenue`` enciende solo la fotometría extrema opt-in, no ``bajo_contraste``.
    """
    suave = cv2.GaussianBlur(g, (0, 0), 1.5)
    minimo = cv2.erode(suave, np.ones((3, 3), np.uint8))
    return float(max(percentil(suave, 80.0) - percentil(minimo, 0.5), 0.0))


FRACCION_PAPEL = 0.35          # píxel de «papel» = fondo >= esta fracción del percentil 90 (no mesa ni borde oscuro)
_COBERTURA_MIN_PAPEL = 0.20    # con menos papel que esto no es una página con borde oscuro: estimador de siempre
FRACCION_OSCURA_MIN = 0.08     # solo hay «mesa» que separar con al menos esta fracción oscura (GT 172: máx 0.064; CORD: 39 % de las fotos la superan)


def _sombra(g: np.ndarray) -> float:
    """Rango p95-p5 del fondo de iluminación MEDIDO SOLO SOBRE EL PAPEL.

    Un ticket sobre una mesa oscura daba «sombra» 90-130 sin ser sombra (es el contraste papel-mesa) y encendía
    ``iluminacion_desigual`` en el 95 % de las fotos de recibos, con el aplanado de fondo que blanqueaba la tinta
    (CORD, lectura 0.945 sin corregir frente a 0.921). Con borde oscuro se estima el fondo por convolución normalizada
    sobre los píxeles de papel; sin él el cálculo es el de siempre. Opt-in con ``LEGERE_APLANAR_ROBUSTO=1``: en la PRUEBA
    nueva de CORD quedó neutro (−0.0001 ns), así que el defecto sigue siendo el estimador antiguo.
    """
    if _entorno.booleano("LEGERE_APLANAR_ROBUSTO", False):
        chico = cv2.dilate(geometria.reducir_lado(g, _LADO_FONDO), np.ones((3, 3), np.uint8)).astype(np.float32)
        ref = float(np.percentile(chico, 90.0))
        papel = (chico >= FRACCION_PAPEL * ref).astype(np.float32)
        if ref > 0 and 1.0 - papel.mean() >= FRACCION_OSCURA_MIN and papel.mean() >= _COBERTURA_MIN_PAPEL:
            sigma = max(chico.shape[:2]) / 12.0
            num = cv2.GaussianBlur(chico * papel, (0, 0), sigma)
            den = cv2.GaussianBlur(papel, (0, 0), sigma)
            valido = (papel > 0) & (den > 0.3)
            if int(valido.sum()) >= 100:
                fondo = (num / np.maximum(den, 1e-6))[valido]
                p5, p95 = np.percentile(fondo, (5.0, 95.0))
                return float(p95 - p5)
    fondo = _estimar_fondo(g)
    p5, p95 = np.percentile(fondo, (5.0, 95.0))
    return float(p95 - p5)


def _estimar_fondo(g: np.ndarray) -> np.ndarray:
    """Fondo de iluminación: gris reducido, tinta suprimida y blur gaussiano grande."""
    chico = geometria.reducir_lado(g, _LADO_FONDO)
    # dilatar (máximo local) borra la tinta residual para que el texto denso
    # no se confunda con una sombra
    chico = cv2.dilate(chico, np.ones((3, 3), np.uint8))
    sigma = max(chico.shape[:2]) / 12.0
    return cv2.GaussianBlur(chico, (0, 0), sigma)

"""Rescate fotométrico: varias recetas de niveles/curvas sobre la página y se queda con la que el reconocedor lee mejor.

Es lo que hace a mano quien salva una foto casi ilegible (sube el negro, baja las sombras, prueba una curva y mira si se lee):
aquí las recetas candidatas son pocas y fijas (elegidas por avaricia sobre un oráculo de 36, ``benchmark/restauracion/
fotometria/subconjunto.py``) y quien elige es la CONFIANZA TOTAL de la lectura (suma de largo x confianza por línea), que
midió -0.77 de Spearman con el CER y no se deja engañar por una página que lee poco con mucha confianza (la media sí).

Solo corre en páginas de fotometría extrema (``necesita_rescate``): una página sana ni se toca ni se re-lee.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import recetas

CONTRASTE_MAX = 100.0       # rango papel-tinta (niveles de gris) por debajo del cual la página entra al rescate (= bajo_contraste)
BRILLO_OSCURA_MAX = 90.0    # brillo medio por debajo: subexpuesta
PUNTAJE_MIN = 25.0          # confianza total (largo x confianza) mínima para aceptar una lectura de rescate: el ruido de una
                            # página en blanco amplificado lee 1-3 caracteres sueltos (medido: < 15); la tinta tenue real, cientos
GANANCIA_MIN = 1.05         # una receta reemplaza la lectura que ya se tenía solo si la supera en 5 % de confianza total: una página
                            # bien leída (limpia con sombra) sale intacta; la rota gana por mucho (xc: 0.41 a 0.10)
LADO_SONDEO = 1600          # lado mayor de la detección reducida del sondeo (800 pierde el texto de cuerpo: coincidencia 0.88 vs 0.96)
GANANCIA_MASA = 1.03        # el sondeo solo manda a lectura completa una receta cuya masa de texto supera a la base en este factor
MAX_LECTURAS_SONDEO = 2     # tras estas lecturas completas sin adoptar se abandona
MASA_MIN = 1500.0           # masa (px del lado 1600) bajo la cual una receta no vale una lectura: lo medido como ruido de páginas en blanco llega a
                            # 1360 y la menor ganadora real del banco duro tiene 9500 (una página con texto tiene varios miles)
BRILLO_BLANCA = 252.0       # brillo medio desde el cual la página es papel blanco (tinta < 1 % del área); las blancas reales miden 254-255
PREVIO_BLANCA_MAX = 100.0   # ...y la primera lectura casi no leyó nada (confianza total): una blanca que sí lee texto no se veta
LARGO_MEDIO_MIN = 5.0       # largo medio de línea bajo el cual una lectura con >= 10 líneas es ruido (medido: 2.7 en una blanca «leída»; >= 9 en texto)
LINEA_MIN_PLAUSIBLE = 10    # una lectura de rescate sin ninguna línea de este largo es ruido amplificado (medido: máx 7 en el ruido, >= 26 en texto)
DISPARA_POR_CONFIANZA = False  # medido en 150 páginas reales: las disparadas SOLO por confianza baja (8) no adoptaron nunca; el banco duro dispara por diagnóstico
CANDIDATAS_SIN_EXITO = 2    # tras estas lecturas sin llegar a PUNTAJE_MIN se abandona (página vacía: no se gastan las 5)


def necesita_rescate(diag: dict) -> bool:
    """Página de fotometría extrema: poco rango papel-tinta, subexpuesta, con tinta tenue o con sombra fuerte (el aplanado
    del fondo puede borrar la tinta tenue bajo la sombra: banco duro ``xc``)."""
    return bool(float(diag.get("contraste_tinta", 255.0)) < CONTRASTE_MAX
                or diag.get("oscura") or diag.get("tinta_tenue") or diag.get("iluminacion_desigual"))


def lectura_ruidosa(lineas, largo_medio_min: float = LARGO_MEDIO_MIN) -> bool:
    """Lectura de líneas de 1-2 caracteres (ruido de papel en blanco leído como texto): largo medio bajo con varias líneas."""
    largos = [len(l.texto.strip()) for l in lineas if l.texto.strip()]
    return len(largos) >= 10 and sum(largos) / len(largos) < largo_medio_min


def es_blanca(diag: dict, lineas) -> bool:
    """Hoja en blanco: papel saturado y la primera pasada no leyó nada o leyó ruido. Medido en 150 páginas reales: las 5 «adopciones»
    del rescate (todas con brillo 255, contraste 1-12 y confianza previa ~1) eran ruido amplificado (líneas de 1-2 caracteres, ninguna
    palabra de 4 letras); el rescate solo les costaba tiempo. Una blanca con ruido «leído» (largo medio 2.7) también se veta."""
    return bool(float(diag.get("brillo_medio", 0.0)) >= BRILLO_BLANCA
                and (confianza_total(lineas) < PREVIO_BLANCA_MAX or lectura_ruidosa(lineas)))


def lectura_plausible(lineas) -> bool:
    """¿La lectura tiene al menos una línea de texto de largo humano? El ruido de una hoja en blanco amplificada lee líneas de 1-2
    caracteres; un rescate verdadero (tinta tenue) lee renglones."""
    return any(len(l.texto.strip()) >= LINEA_MIN_PLAUSIBLE for l in lineas if l.texto)


def _gris(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def canal_principal(img: np.ndarray) -> np.ndarray:
    """Primer componente principal de los píxeles BGR orientado con el papel (mayoría) claro; gris pasa igual.

    Con papel e tinta casi isoluminantes (verde y naranja) el gris ve ~10 niveles y un canal o la proyección
    de mayor varianza ve cientos.
    """
    if img.ndim == 2:
        return img
    paso = max(1, (img.shape[0] * img.shape[1]) // 200000)
    x = img.reshape(-1, 3).astype(np.float32)
    m = x.mean(0)
    sub = x[::paso] - m
    _, v = np.linalg.eigh(np.cov(sub.T))
    comp = (x - m) @ v[:, -1]
    lo, hi = np.percentile(comp, (0.5, 99.5))
    y = np.clip((comp - lo) / max(float(hi - lo), 1e-6) * 255.0, 0, 255).astype(np.uint8).reshape(img.shape[:2])
    return y if np.median(y) > 127 else 255 - y


def estirar_global(img: np.ndarray, bajo: float = 0.5, alto: float = 99.5) -> np.ndarray:
    """Estirado global por percentiles (los «niveles» del editor del celular); sin rango suficiente devuelve copia."""
    g = _gris(img)
    lo, hi = np.percentile(g, (bajo, alto))
    if hi - lo < 2:
        return img.copy()
    lut = np.clip((np.arange(256, dtype=np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def _gamma(img: np.ndarray, g: float) -> np.ndarray:
    lut = (np.clip((np.arange(256, dtype=np.float32) / 255.0) ** g, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    return cv2.LUT(img, lut)


def _niveles(img: np.ndarray) -> np.ndarray:
    """Niveles por zona; con rango papel-tinta menor que el piso de ``niveles`` (tinta casi del color del papel) cae al
    estirado global, que sí amplifica 3-5 niveles."""
    from . import niveles
    if niveles.mapas_papel_tinta(img) is None:
        return estirar_global(img)
    return niveles.niveles_por_zona(img)


def candidatas(img: np.ndarray, nombres: set[str] | None = None) -> list[tuple[str, np.ndarray]]:
    """Recetas candidatas sobre ``img`` (la página orientada y con la geometría ya corregida).

    ``nombres``: solo esas recetas (las demás ni se calculan; el sondeo usa esto para generar a tamaño completo solo la elegida).
    Una receta que no cambia nada respecto a otra ya vista se omite: la deduplicación se evalúa con TODAS, así que un subconjunto
    devuelve las mismas imágenes que el conjunto completo.
    """
    base = canal_principal(img)
    niv = _niveles(base)
    glob = estirar_global(base)
    fabricas = [
        ("niv", lambda: niv),
        ("niv_g07", lambda: _gamma(niv, 0.7)),
        ("niv_cl2", lambda: recetas.clahe(niv, 2.0)),
        ("apl_cl4", lambda: recetas.clahe(recetas.aplanar_fondo(base), 4.0)),
        ("glob_g07", lambda: _gamma(glob, 0.7)),
    ]
    vistas: list[tuple[str, np.ndarray]] = []
    for nombre, fab in fabricas:
        if nombres is not None and nombre not in nombres:
            continue
        im = fab()
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im
        if not any(im.shape == o.shape and np.array_equal(im, o) for _, o in vistas):
            vistas.append((nombre, im))
    return vistas


def _reducir(img: np.ndarray, lado: int) -> np.ndarray:
    alto, ancho = img.shape[:2]
    esc = lado / max(alto, ancho, 1)
    if esc >= 1.0:
        return img
    return cv2.resize(img, (max(int(round(ancho * esc)), 2), max(int(round(alto * esc)), 2)), interpolation=cv2.INTER_AREA)


def confianza_total(lineas) -> float:
    """Suma de largo x confianza de las líneas con texto: el criterio de elección entre lecturas de la misma página."""
    return float(sum(len(l.texto) * l.confianza for l in lineas if l.texto))


def masa_sondeo(detector, img: np.ndarray, lado: int = LADO_SONDEO) -> float:
    """Masa de texto (suma de anchos de las cajas alargadas) de ``img`` con una detección reducida: sondeo SIN reconocimiento.

    Medido contra la lectura completa de las 5 recetas (banco duro): elige la misma receta en 96 % de los casos y retiene 95 % de la
    ganancia; el sondeo por confianza de las K líneas más anchas fue peor (79 %). Una página sin texto da 0.
    """
    from ..motores import giro
    chica = _reducir(img, lado)
    return giro.masa_texto(detector.detectar(chica, limite_lado=max(chica.shape[:2])))


def ordenar_por_sondeo(detector, base: np.ndarray, geom: np.ndarray, lado: int = LADO_SONDEO,
                       m0: float | None = None, masa_min: float = MASA_MIN) -> tuple[float, list[tuple[float, str]], dict[str, float]]:
    """(masa de la base, [(masa, receta)] de las recetas con masa > base x ``GANANCIA_MASA``, de mayor a menor masa, masas de todas).

    ``m0``: masa de la base ya conocida (se omite una detección); None la mide.

    Las recetas fotométricas no mueven píxeles: se aplican a ``geom`` YA REDUCIDA al lado del sondeo (barato) y solo la elegida se
    genera después a tamaño completo. Con base sin texto (masa 0) basta cualquier masa positiva; una página en blanco no deja nada.
    """
    if m0 is None:
        m0 = masa_sondeo(detector, base, lado)
    punt = [(masa_sondeo(detector, im, lado), n) for n, im in candidatas(_reducir(geom, lado))]
    ok = [t for t in punt if t[0] > max(m0 * GANANCIA_MASA, masa_min)]
    ok.sort(key=lambda t: -t[0])
    return m0, ok, {n: round(m, 1) for m, n in punt}

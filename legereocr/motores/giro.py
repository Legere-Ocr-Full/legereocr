"""Verificación del giro de página con el reconocedor (auditoría 2026-10, §3).

El clasificador de orientación de documento está entrenado con páginas y en imágenes que no lo son (recortes de una
línea) propone 180° con confianzas de 0.6 a 0.7. Como ya se hace con el volteo de línea, el giro solo se acepta si el
reconocedor lee MEJOR la página girada: se leen unas pocas líneas de las más anchas en ambos sentidos y gana el
sentido con mayor confianza media. ``LEGERE_GIRO_VERIFICADO=0`` lo apaga (se confía en el clasificador).

Los giros de 90° y 270° se verifican igual (se detecta sobre la página girada al candidato y se compara su lectura
directa con la invertida). Solo se paga cuando el clasificador no está seguro de que la página está derecha
(``decidir_orientacion``): una página derecha y bien clasificada no cuesta nada extra.
"""

from __future__ import annotations
from .. import _entorno


import os

import cv2
import numpy as np
from ..percentil import percentil

from .reconocimiento import recortar_caja

MARGEN_GIRO = 0.05        # confianza media extra que debe ganar la lectura girada
MAX_LINEAS_VERIFICACION = 12
LOTE_VERIFICACION = 4     # se leen de a 4 líneas y se corta cuando la diferencia ya es clara
DIFERENCIA_CLARA = 0.30
RATIO_MINIMO = 2.0        # solo líneas alargadas: sin texto suficiente la confianza no discrimina
PISO_LATERAL = 0.50       # confianza mínima de la lectura ganadora para aceptar un giro de 90/270
RATIO_MASA_MIN = 0.3      # giro lateral: la orientación candidata debe tener al menos esta fracción del texto en línea de la actual
RATIO_MASA_RESCATE = 20.0  # rescate: con este cociente (y p >= PROB_RESCATE) basta una lectura directa débil pero mayor que la girada
PROB_RESCATE = 0.80
RATIO_MASA_LATERAL = 5.0  # rescate de fotos laterales: con el clasificador en 180/0 dudoso, la página girada 90° debe tener este cociente de texto en línea
PROB_DERECHA_SEGURA = 0.80  # con p(0°) >= esto y 0° como argmax, la página se da por derecha sin verificar
PROB_ALTERNATIVA = 0.15   # con 0° dudoso, solo se prueba la alternativa si tiene al menos esta probabilidad
LADO_DETECCION = 800      # la verificación detecta sobre una copia reducida (solo necesita unas pocas líneas anchas)
_ANGULOS = (0, 90, 180, 270)
COBERTURA_ESCASA_MAX = 0.10   # página escasa: fracción de celdas de 16 px (a 512 px) con tinta <= esto
COBERTURA_ESCASA_MIN = 0.0004  # por debajo es una página en blanco: no hay nada que leer
RATIO_ESCASA = 1.0         # en páginas escasas también cuentan las líneas cortas (un número, una cifra)
MAX_CAJAS_ESCASA = 40
RAZON_ESCASA = 1.3         # la hipótesis ganadora debe superar a la segunda por este cociente
RAZON_ESCASA_DIGITOS = 1.6  # solo dígitos: 6/9 y 0/8 se leen bien de cabeza; más margen para 0 vs 180
TEXTO_ESCASA_MIN = 6.0     # evidencia mínima (suma confianza x longitud) de la hipótesis ganadora
PISO_CONF_ESCASA = 0.65    # H4: confianza media por carácter mínima de la hipótesis ganadora (barrido 0.55/0.65/0.75)
RAZON_CONTRA0 = 1.3        # un giro aceptado debe leerse mejor que la página tal como está por este cociente
RAZON_CONTRA0_DIGITOS = 1.6  # ... y por este si lo leído girado son solo dígitos (columnas de cifras de una matriz)
RATIO_CONTRA0 = 2.0        # solo líneas alargadas en la comparación con 0°
MAX_CAJAS_CONTRA0 = 40
VOTO_LINEAS = 6           # líneas más anchas que votan con el clasificador de línea antes de leerlas
VOTO_RECHAZO = 0.01       # media de p(180) por debajo de esto: la página está derecha, no se lee (barrido: rotadas >= 0.026, derechas hasta 0.016)


def giro_verificado_activo() -> bool:
    return _entorno.booleano("LEGERE_GIRO_VERIFICADO", True)


def voto_activo() -> bool:
    """``LEGERE_GIRO_VOTO=1`` enciende el descarte previo por voto del clasificador de línea (solo giros de 180).

    Opt-in (decisión del líder): ahorra ~4 ms/pág en GT pero cobra +6 % a cada página girada, y el margen es corto (la
    girada más baja da p(180) 0.026 frente al umbral 0.01): un descarte de más deja la página de cabeza."""
    return _entorno.booleano("LEGERE_GIRO_VOTO", False)


def masa_activa() -> bool:
    return _entorno.booleano("LEGERE_GIRO_MASA", True)


def escasas_activo() -> bool:
    return _entorno.booleano("LEGERE_GIRO_ESCASAS", True)


def contra0_activo(angulo: int = 90) -> bool:
    """``LEGERE_GIRO_CONTRA0``: ``1`` compara los giros laterales (90/270) con la página sin girar; ``2`` también el 180.

    Opt-in: la compuerta de masa ya deja derecha la matriz que motivó la regla y no hubo ganancia medida que pague su
    costo (~1.3 s con carga por página girada).
    """
    modo = os.environ.get("LEGERE_GIRO_CONTRA0", "").strip()
    return modo in ("1", "2") and (angulo != 180 or modo == "2")


def piso_confianza_escasa() -> float:
    """Confianza media por carácter mínima de la hipótesis ganadora (``LEGERE_GIRO_PISO_ESCASAS``; sin fijar o 0, apagada).

    Opt-in: con 0.65 quita las 4 pérdidas de una página CJK leída con el rec latino pero pierde 3 de 45 ganancias, y el
    umbral salió de esa sola página. El caso CJK es del idioma automático por página.
    """
    return _entorno.real("LEGERE_GIRO_PISO_ESCASAS", 0.0)


def cobertura_tinta(img: np.ndarray, lado: int = 512, celda: int = 16) -> float:
    """Fracción de celdas (de ``celda`` px sobre una copia de lado mayor ``lado``) con tinta: barata e invariante al giro.

    Distingue las páginas escasas (portada con una línea, pie con número, sello, firma) de las de texto corrido.
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    e = lado / max(g.shape[:2])
    g = cv2.resize(g, (max(int(g.shape[1] * e), celda), max(int(g.shape[0] * e), celda)), interpolation=cv2.INTER_AREA)
    tinta = g < (percentil(g, 90) - 60)
    h, w = (tinta.shape[0] // celda) * celda, (tinta.shape[1] // celda) * celda
    if h == 0 or w == 0:
        return 0.0
    celdas = tinta[:h, :w].reshape(h // celda, celda, w // celda, celda).mean(axis=(1, 3))
    return float((celdas > 0.02).mean())


def _ratio_caja(caja: np.ndarray) -> float:
    ancho = max(np.linalg.norm(caja[0] - caja[1]), np.linalg.norm(caja[2] - caja[3]))
    alto = max(np.linalg.norm(caja[0] - caja[3]), np.linalg.norm(caja[1] - caja[2]))
    return float(ancho / alto) if alto > 0 else 0.0


def evidencia_detalle(img: np.ndarray, angulo: int, detectar, reconocedor) -> tuple[float, bool, int]:
    """(suma de confianza x longitud de lo leído, ¿solo dígitos?, caracteres leídos) con la página des-girada ``angulo``.

    Cuenta todas las líneas con ratio >= ``RATIO_ESCASA``: la orientación correcta lee texto largo y con confianza.
    """
    pag = img if angulo == 0 else np.ascontiguousarray(np.rot90(img, k=angulo // 90))
    cajas = [np.asarray(c, dtype=np.float32).reshape(4, 2) for c in detectar(pag)][:MAX_CAJAS_ESCASA]
    cajas = [c for c in cajas if _ratio_caja(c) >= RATIO_ESCASA]
    if not cajas:
        return 0.0, False, 0
    lect = reconocedor.reconocer(pag, cajas, recortes=[recortar_caja(pag, c) for c in cajas])
    total, textos = 0.0, []
    for ln in lect:
        t = ln.texto.strip()
        total += float(ln.confianza) * len(t)
        textos.append(t)
    letras = "".join(textos)
    return total, bool(letras) and not any(ch.isalpha() for ch in letras), len(letras)


def evidencia_hipotesis(img: np.ndarray, angulo: int, detectar, reconocedor) -> tuple[float, bool]:
    """(suma de confianza x longitud de lo leído, ¿solo dígitos?) con la página des-girada ``angulo`` grados."""
    total, digitos, _ = evidencia_detalle(img, angulo, detectar, reconocedor)
    return total, digitos


def lecturas_hipotesis(img: np.ndarray, angulo: int, detectar, reconocedor, ratio_min: float = RATIO_CONTRA0,
                       maximo: int = MAX_CAJAS_CONTRA0) -> list[tuple[float, float, str]]:
    """Lee las ``maximo`` líneas más anchas (ratio >= ``ratio_min``) de la página des-girada ``angulo`` grados.

    Devuelve ``[(ratio, confianza, texto)]``. A diferencia de ``evidencia_hipotesis`` elige las MÁS ANCHAS en vez de las
    primeras: sirve para comparar dos orientaciones de una página densa con el mismo esfuerzo.
    """
    pag = img if angulo == 0 else np.ascontiguousarray(np.rot90(img, k=angulo // 90))
    cajas = [np.asarray(c, dtype=np.float32).reshape(4, 2) for c in detectar(pag)]
    cajas = [(c, _ratio_caja(c)) for c in cajas]
    cajas = [(c, r) for c, r in cajas if r >= ratio_min]
    cajas.sort(key=lambda t: -max(np.linalg.norm(t[0][0] - t[0][1]), np.linalg.norm(t[0][2] - t[0][3])))
    cajas = cajas[:maximo]
    if not cajas:
        return []
    lect = reconocedor.reconocer(pag, [c for c, _ in cajas], recortes=[recortar_caja(pag, c) for c, _ in cajas])
    return [(r, float(ln.confianza), ln.texto.strip()) for (_, r), ln in zip(cajas, lect)]


def evidencia_de(lecturas, ratio_min: float = 0.0) -> tuple[float, bool]:
    """(suma confianza x longitud, ¿solo dígitos?) de unas ``lecturas_hipotesis`` con ratio >= ``ratio_min``."""
    sel = [(c, t) for r, c, t in lecturas if r >= ratio_min]
    letras = "".join(t for _, t in sel)
    return sum(c * len(t) for c, t in sel), bool(letras) and not any(ch.isalpha() for ch in letras)


def supera_a_derecha(img: np.ndarray, angulo: int, detectar, reconocedor) -> dict:
    """¿Se lee la página girada ``angulo`` claramente mejor que tal como está (0°)?

    Las verificaciones de giro comparan el candidato con su opuesto, nunca con la página sin girar: una página derecha
    con columnas de cifras (matrices) gira a un lateral cuyas cajas anchas leen bien. Aquí se mide la evidencia
    (confianza x largo) de ambos sentidos con líneas alargadas y se exige ``RAZON_CONTRA0`` (``RAZON_CONTRA0_DIGITOS``
    si lo leído girado son solo dígitos).
    """
    ev_c, dig = evidencia_de(lecturas_hipotesis(img, angulo, detectar, reconocedor))
    ev_0, _ = evidencia_de(lecturas_hipotesis(img, 0, detectar, reconocedor))
    razon = RAZON_CONTRA0_DIGITOS if dig else RAZON_CONTRA0
    return {"supera": ev_c >= razon * ev_0, "ev_cand": round(ev_c, 2), "ev_0": round(ev_0, 2), "digitos": dig}


def decidir_escasa(img: np.ndarray, detectar, reconocedor) -> dict | None:
    """Orientación de una página escasa por lectura en las 4 hipótesis; ``None`` si no hay evidencia suficiente.

    En una página con pocas líneas el clasificador de página no es informativo (casi uniforme) y la verificación
    clásica no encuentra líneas alargadas: se lee la página en las 4 orientaciones (barato: hay pocas líneas) y gana
    la de mayor evidencia, con margen. Devuelve ``{"angulo", "evidencias", "digitos"}``.
    """
    ev, dig, nch = [], [], []
    for a in _ANGULOS:
        e, d, n = evidencia_detalle(img, a, detectar, reconocedor)
        ev.append(e)
        dig.append(d)
        nch.append(n)
    orden = sorted(range(4), key=lambda i: -ev[i])
    mejor, segundo = orden[0], orden[1]
    if ev[mejor] < TEXTO_ESCASA_MIN:
        return None
    if ev[mejor] / max(nch[mejor], 1) < piso_confianza_escasa():
        return None  # lectura basura que gana por cociente (p. ej. texto CJK leído con el reconocedor latino)
    razon = ev[mejor] / max(ev[segundo], 1e-6)
    if razon < (RAZON_ESCASA_DIGITOS if dig[mejor] else RAZON_ESCASA):
        return None
    return {"angulo": _ANGULOS[mejor], "evidencias": [round(x, 2) for x in ev], "digitos": dig[mejor]}


MEMO_DET_ENTRADAS = 4      # entradas recordadas por detector (la decisión de giro prueba varias rotaciones antes de la ruta de tickets)


def _detectar_memo(detector, entrada: np.ndarray, limite: int) -> list[np.ndarray]:
    """``detector.detectar(entrada, limite_lado=limite)`` con memoria de las últimas ``MEMO_DET_ENTRADAS`` entradas.

    La decisión de giro y la ruta directa de tickets detectan sobre la MISMA copia reducida de la página
    (medido en el corpus real: 10.4 % de las llamadas al det eran repetidas bit a bit dentro de la página). Si la entrada
    es idéntica byte a byte a una recordada (misma forma, mismo límite), se devuelve una copia de las cajas ya
    calculadas: exactamente lo mismo que volver a correr el det. Lo guardado es una copia propia de la entrada
    (<= ``LADO_DETECCION`` de lado: unos MB), así que una mutación posterior del llamador no puede dar un falso acierto.
    """
    memo = getattr(detector, "_memo_reducido", None) or []
    for lim, copia, cajas in memo:
        if lim == limite and copia.shape == entrada.shape and copia.dtype == entrada.dtype and np.array_equal(copia, entrada):
            return [np.array(c, copy=True) for c in cajas]
    cajas = detector.detectar(entrada, limite_lado=limite)
    try:     # lista nueva y asignación atómica: varios hilos pueden usar el mismo detector
        detector._memo_reducido = (memo + [(limite, np.array(entrada, copy=True), [np.array(c, copy=True) for c in cajas])])[-MEMO_DET_ENTRADAS:]
    except AttributeError:      # detector con __slots__ o de prueba sin atributos: sin memoria
        pass
    return cajas


def detectar_reducido(detector, img: np.ndarray, lado: int = LADO_DETECCION) -> list[np.ndarray]:
    """Cajas de ``img`` detectadas sobre una copia con lado mayor ``lado``, reescaladas a la imagen original.

    La lectura posterior se hace sobre la imagen completa: aquí solo se ubican las líneas.
    """
    alto, ancho = img.shape[:2]
    escala = lado / max(alto, ancho, 1)
    if escala >= 1.0:
        return _detectar_memo(detector, img, max(alto, ancho))
    chica = cv2.resize(img, (max(int(round(ancho * escala)), 2), max(int(round(alto * escala)), 2)),
                       interpolation=cv2.INTER_AREA)
    cajas = _detectar_memo(detector, chica, max(chica.shape[:2]))
    return [np.asarray(c, dtype=np.float32) / np.float32(escala) for c in cajas]


def _lineas_alargadas(cajas: list[np.ndarray]) -> list[np.ndarray]:
    candidatas = []
    for caja in cajas:
        caja = np.asarray(caja, dtype=np.float32).reshape(4, 2)
        ancho = max(np.linalg.norm(caja[0] - caja[1]), np.linalg.norm(caja[2] - caja[3]))
        alto = max(np.linalg.norm(caja[0] - caja[3]), np.linalg.norm(caja[1] - caja[2]))
        if alto > 0 and ancho / alto >= RATIO_MINIMO:
            candidatas.append((ancho, caja))
    candidatas.sort(key=lambda t: -t[0])
    return [c for _, c in candidatas[:MAX_LINEAS_VERIFICACION]]


def masa_texto(cajas: list[np.ndarray]) -> float:
    """Suma del ancho de las cajas alargadas (ratio >= ``RATIO_MINIMO``): cuánto texto en líneas hay en esa orientación."""
    total = 0.0
    for caja in cajas:
        caja = np.asarray(caja, dtype=np.float32).reshape(4, 2)
        ancho = max(np.linalg.norm(caja[0] - caja[1]), np.linalg.norm(caja[2] - caja[3]))
        alto = max(np.linalg.norm(caja[0] - caja[3]), np.linalg.norm(caja[1] - caja[2]))
        if alto > 0 and ancho / alto >= RATIO_MINIMO:
            total += float(ancho)
    return total


def _comparar(img: np.ndarray, cajas: list[np.ndarray], reconocedor) -> tuple[float, float, int]:
    """(confianza media directa, invertida 180°, líneas leídas) sobre las líneas más anchas.

    Lee de a ``LOTE_VERIFICACION`` líneas y se detiene en cuanto la diferencia es clara.
    """
    directas: list[float] = []
    giradas: list[float] = []
    for i in range(0, len(cajas), LOTE_VERIFICACION):
        lote = cajas[i:i + LOTE_VERIFICACION]
        recortes = [recortar_caja(img, c) for c in lote]
        directas += [ln.confianza for ln in reconocedor.reconocer(img, lote, recortes=recortes)]
        giradas += [ln.confianza for ln in reconocedor.reconocer(
            img, [np.roll(c, 2, axis=0) for c in lote],
            recortes=[cv2.rotate(r, cv2.ROTATE_180) for r in recortes])]
        if abs(np.mean(directas) - np.mean(giradas)) >= DIFERENCIA_CLARA:
            break
    return float(np.mean(directas)), float(np.mean(giradas)), len(directas)


def _voto_derecha(img: np.ndarray, cajas_v: list[np.ndarray], orientacion) -> bool:
    """True si el clasificador de línea ve de pie, sin dudas, las líneas más anchas (media de p(180) <= ``VOTO_RECHAZO``).

    Cuesta ~30 ms contra ~400 ms de leer las líneas en ambos sentidos. Solo descarta: nunca acepta un giro.
    """
    p180 = []
    for caja in cajas_v[:VOTO_LINEAS]:
        angulo, conf = orientacion.linea_confianza(recortar_caja(img, caja))
        p180.append(conf if angulo == 180 else 1.0 - conf)
    return bool(p180) and float(np.mean(p180)) <= VOTO_RECHAZO


def verificar_giro_180(img: np.ndarray, cajas: list[np.ndarray], reconocedor, orientacion=None) -> dict:
    """Decide si girar 180° una página cuyas ``cajas`` ya se detectaron sin girar.

    Devuelve ``{"girar": bool, "conf_directa": float|None, "conf_girada": float|None, "lineas": int}``. Sin líneas
    alargadas no hay evidencia y NO se gira.
    """
    cajas_v = _lineas_alargadas(cajas)
    if not cajas_v:
        return {"girar": False, "conf_directa": None, "conf_girada": None, "lineas": 0}
    if hasattr(orientacion, "linea_confianza") and voto_activo() and _voto_derecha(img, cajas_v, orientacion):
        return {"girar": False, "conf_directa": None, "conf_girada": None, "lineas": 0, "razon": "voto"}
    conf_directa, conf_girada, n = _comparar(img, cajas_v, reconocedor)
    return {"girar": conf_girada > conf_directa + MARGEN_GIRO,
            "conf_directa": round(conf_directa, 4), "conf_girada": round(conf_girada, 4), "lineas": n}


def verificar_giro_lateral(img: np.ndarray, angulo: int, detectar, reconocedor, prob: float = 0.0,
                           cache: dict | None = None) -> dict:
    """Verifica un giro candidato de 90° o 270° (``angulo`` = etiqueta del clasificador).

    Se detecta sobre la página ya girada al candidato (``detectar(imagen) -> cajas``). Si el texto queda de pie sus
    líneas son anchas y la lectura directa gana; si quedó de cabeza gana la invertida (el giro correcto es el
    opuesto); si el candidato era falso las líneas salen verticales (no son alargadas) o ninguna lectura es
    confiable, y NO se gira. Devuelve ``{"angulo": 0|90|270, "conf_directa", "conf_girada", "lineas"}``.
    """
    girada = np.ascontiguousarray(np.rot90(img, k=angulo // 90))
    cache = cache if cache is not None else {}
    cajas_g = cache.get(("g", angulo))
    if cajas_g is None:
        cajas_g = cache[("g", angulo)] = detectar(girada)
    cajas_v = _lineas_alargadas(cajas_g)
    if not cajas_v:
        return {"angulo": 0, "conf_directa": None, "conf_girada": None, "lineas": 0, "razon": "sin_lineas"}
    ratio = None
    if masa_activa():
        # Compuerta de masa: una página derecha con tablas o matrices en vertical NO se gira si en su orientación
        # actual hay mucho más texto en línea que en la candidata (la verificación solo compara el candidato con su
        # opuesto y jamás miraba la página tal como está).
        if "c0" not in cache:
            cache["c0"] = detectar(img)
        ratio = masa_texto(cajas_g) / (masa_texto(cache["c0"]) + 1.0)
        if ratio < RATIO_MASA_MIN:
            return {"angulo": 0, "conf_directa": None, "conf_girada": None, "lineas": 0, "razon": "masa"}
    conf_directa, conf_girada, n = _comparar(girada, cajas_v, reconocedor)
    if conf_directa >= conf_girada + MARGEN_GIRO and conf_directa >= PISO_LATERAL:
        resultado = angulo
    elif conf_girada >= conf_directa + MARGEN_GIRO and conf_girada >= PISO_LATERAL:
        resultado = (angulo + 180) % 360
    else:
        resultado = 0
        if (ratio is not None and ratio >= RATIO_MASA_RESCATE and prob >= PROB_RESCATE
                and conf_directa >= conf_girada + MARGEN_GIRO):
            resultado = angulo  # página degradada: lectura floja, pero el texto solo está en línea en la candidata
    return {"angulo": resultado, "conf_directa": round(conf_directa, 4),
            "conf_girada": round(conf_girada, 4), "lineas": n}


def candidato_giro(probs) -> int:
    """Ángulo (90/180/270) que vale la pena verificar, o 0 si la página se da por derecha.

    ``probs``: probabilidades de (0, 90, 180, 270). Derecha segura: 0° es el argmax con p >= ``PROB_DERECHA_SEGURA``.
    Con 0° dudoso solo se prueba la mejor alternativa si tiene p >= ``PROB_ALTERNATIVA``; si el argmax no es 0° ese
    argmax es el candidato (aunque su confianza sea baja: la verificación decide).
    """
    probs = np.asarray(probs, dtype=np.float64)
    mejor = int(probs.argmax())
    if mejor != 0:
        return _ANGULOS[mejor]
    if probs[0] >= PROB_DERECHA_SEGURA:
        return 0
    alt = 1 + int(probs[1:].argmax())
    return _ANGULOS[alt] if probs[alt] >= PROB_ALTERNATIVA else 0


def _rescate_lateral(img: np.ndarray, probs, detectar, reconocedor, cache: dict) -> dict | None:
    """Foto de página de lado que el clasificador tomó por 0°/180°: si girada 90° hay ``RATIO_MASA_LATERAL`` veces más
    texto en línea que tal como viene, se resuelve 90° contra 270° leyendo (``verificar_giro_lateral``)."""
    if "c0" not in cache:
        cache["c0"] = detectar(img)
    girada = np.ascontiguousarray(np.rot90(img, k=1))
    cache[("g", 90)] = detectar(girada)
    ratio = masa_texto(cache[("g", 90)]) / (masa_texto(cache["c0"]) + 1.0)
    if ratio < RATIO_MASA_LATERAL:
        return None
    return verificar_giro_lateral(img, 90, detectar, reconocedor, prob=float(max(probs[1], probs[3])), cache=cache)


def decidir_orientacion(img: np.ndarray, orientacion, detectar, reconocedor) -> tuple[int, dict]:
    """Orientación de página (0/90/180/270 horaria) verificada con el reconocedor.

    ``detectar(imagen) -> cajas`` detecta con el límite de la página. Devuelve ``(angulo, diagnostico)``; el
    diagnóstico queda vacío si no hubo candidato (página derecha segura) y, si lo hubo, trae
    ``orientacion_candidato``, ``orientacion_verificada`` y las confianzas.
    """
    probs = orientacion.pagina_probs(img)
    candidato = candidato_giro(probs)
    if escasas_activo() and COBERTURA_ESCASA_MIN < cobertura_tinta(img) <= COBERTURA_ESCASA_MAX:
        e = decidir_escasa(img, detectar, reconocedor)
        if e is not None:
            return e["angulo"], {"orientacion_candidato": candidato, "orientacion_verificada": e["angulo"] != 0,
                                 "orientacion_conf_directa": None, "orientacion_conf_girada": None,
                                 "orientacion_escasa": True}
    cache: dict = {}
    if candidato == 0:
        return 0, {}
    if candidato == 180:
        cache["c0"] = detectar(img)
        v = verificar_giro_180(img, cache["c0"], reconocedor, orientacion)
        angulo = 180 if v["girar"] else 0
    else:
        v = verificar_giro_lateral(img, candidato, detectar, reconocedor,
                                   prob=float(probs[_ANGULOS.index(candidato)]), cache=cache)
        angulo = v["angulo"]
        if angulo == 0 and v.get("razon") in ("masa", "sin_lineas") and masa_activa():
            # el texto está en línea tal como viene (la candidata lateral es falsa): solo cabe 0° o 180°
            if "c0" not in cache:
                cache["c0"] = detectar(img)
            v180 = verificar_giro_180(img, cache["c0"], reconocedor, orientacion)
            if v180["girar"]:
                v, angulo = v180, 180
    if masa_activa() and candidato == 180:
        v2 = _rescate_lateral(img, probs, detectar, reconocedor, cache)
        if v2 is not None and v2["angulo"] != 0:
            v, angulo = v2, v2["angulo"]
    diag = {"orientacion_candidato": candidato, "orientacion_verificada": angulo != 0,
            "orientacion_conf_directa": v["conf_directa"], "orientacion_conf_girada": v["conf_girada"]}
    if angulo != 0 and contra0_activo(angulo):
        # El giro aceptado debe leerse mejor que la página tal como está: las verificaciones solo lo comparan con su
        # opuesto (una matriz de cifras, girada, da cajas anchas que leen bien).
        c0 = supera_a_derecha(img, angulo, detectar, reconocedor)
        diag["orientacion_contra0"] = c0
        if not c0["supera"]:
            return 0, {**diag, "orientacion_verificada": False}
    return angulo, diag

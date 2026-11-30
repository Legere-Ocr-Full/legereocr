"""Sombras de borde duro (mano o celular sobre la hoja, pliegues): mapa de papel MORFOLÓGICO.

El flat-field de ``recetas.aplanar_fondo`` estima el fondo con un máximo local y un gaussiano enorme: una sombra de borde
nítido sale emborronada (queda una banda) y una sombra local pequeña ni siquiera enciende la bandera de iluminación desigual
(el gaussiano la diluye). Aquí el papel se estima con un CIERRE morfológico (el cierre rellena lo oscuro más estrecho que el
elemento estructurante, es decir, los trazos, y conserva un escalón de iluminación tal cual), con el elemento relativo a la altura x
del texto. Medido en ``benchmark/restauracion/sombras/`` (RESULTADOS-sombras-oct23.md).

- ``altura_x``: mediana de la altura de los componentes de tinta (umbral adaptativo local).
- ``hay_borde_duro``: compuerta; solo un salto de papel continuo y largo (con trazos en el lado oscuro) la enciende, así que una
  página sin sombra dura sale intacta (la función que la usa no toca la imagen).
- ``aplanar_morfologico``: divide por el mapa de papel (el papel queda a 255).

Todo puro (imagen → imagen / bool), sin estado.
"""

from __future__ import annotations

import cv2
import numpy as np

K_REL = 2.0            # diámetro del elemento estructurante, en alturas x del texto (mayor que el grosor de un trazo en negrita)
SE_PX_PUERTA = 10      # idem para la COMPUERTA (más gruesa: 3x más rápida, mismas decisiones salvo 2 de 438 medidas)
SE_PX = 15             # diámetro del elemento en la imagen de trabajo (la imagen se reduce hasta que mida esto)
SUAV = 0.0             # suavizado gaussiano (px de trabajo) del mapa: 0 conserva el borde de la sombra
VENT_REL = 1.6         # ventana (alturas x) para medir el salto del papel
SALTO = 0.45           # razón máx/mín del papel en la ventana a partir de la cual hay un borde (0.45 = un escalón del 31 % de luz)
LARGO_REL = 0.20       # un borde duro es un trazo continuo de al menos esta fracción del lado mayor
MARGEN_REL = 0.04      # se ignora el borde de la imagen (marco de la foto)
TINTA_MIN = 0.0        # (heredado; la compuerta usa ahora TINTA_OSC_MIN)
# Compuerta v2 (sombras2, oct-2026): un escalón sale de una sombra real solo si el lado oscuro (a) no es negro (un margen de
# escáner o un fondo vacío no tienen nada que rescatar), (b) tiene tinta (una sombra cae sobre texto; un logo, una franja de color o
# un margen son bloques sin letras) y (c) es profundo (papel oscuro < PROF_MAX del claro: los escalones suaves, ~0.5, los resuelve el
# camino de siempre; medido: pliegues de 30-55 % no ganan nada con el aplanado y los logos de color dan justo ese 0.5).
PROF_MIN = 0.04        # razón papel oscuro / claro mínima (por debajo es negro)
PROF_MAX = 0.45        # razón máxima (por encima el escalón es suave: no se toca)
TINTA_REL = 0.15       # un píxel es tinta si el cierre supera a la imagen en esta fracción del papel local
TINTA_OSC_MIN = 0.01   # fracción mínima de tinta en el lado oscuro
ZONA_BORDE = 0.12      # un escalón entero dentro de esta franja del borde (fracción del lado) es la orilla de un margen, no una sombra
BANDA_REL = 6.0        # radio (alturas x) de la banda alrededor del escalón donde se mide
GANANCIA_MEDIANA = 1.6  # donde el aplanado multiplica por más de esto, el ruido también: mediana 3x3 solo ahí (0 = nunca)
# Firma de una sombra (sombras3, oct-2026): el escalón v2 debe ser ademas un campo oscuro grande y suave sobre PAPEL. Medido contra 2800
# imagenes sin sombra (OmniDocBench, XFUND, CORD, WildReceipt, SmartDoc, corpus real) y 826 disparos de sombras sinteticas.
FIRMA = True
MESETA_CLARO_MAX = 0.02  # desv. est. de log(papel) en el lado claro: una pagina con fotos o graficos grandes no es lisa
PAPEL_MIN = 0.75         # fraccion de la pagina que es papel (el pixel coincide con el cierre)
D_CHROMA_MAX = 0.05      # distancia de crominancia del papel claro y el oscuro (una sombra no cambia el matiz; una foto o un logo si)
MESETA_MAX = 0.8         # idem en el lado oscuro (meseta: una penumbra ancha la sube)
MAYOR_COMP_MIN = 0.8     # el campo oscuro es UNA mancha (la mayor componente tiene al menos esta fraccion del area oscura)...
TINTA_OSC_MAX = 0.27     # fraccion de tinta en el lado oscuro: sobre esto el «oscuro» es una foto, un grafico o una pantalla, no papel
N_COMP_MAX = 3           # ...y no una colección de bloques sueltos (logos, franjas, recuadros)
# Rechazos de sombras4 (oct-2026): campo oscuro que NO es sombra. Medidos contra 77 disparos buenos del generador del verificador
# (ninguno rechazado) y los falsos positivos de DocLayNet, licitaciones, XFUND y WildReceipt (benchmark/restauracion/sombras3/RESULTADOS-sombras4-oct23.md).
RECHAZO_LETRA_CLARA = True   # campo oscuro con letra CLARA (menús oscuros, cabeceras de tabla con letra blanca, retratos)
POL_CLA_MAX = 0.25       # fracción de «letras» del núcleo del campo que son más claras que su entorno (una sombra: <= 0.14)
POL_N_MIN = 40           # mínimo de píxeles de letra (clara u oscura) para fiarse de esa fracción
RECHAZO_GEOMETRICO = True    # campo oscuro rectangular, alineado a los ejes y de borde nítido: un bloque de color, no una sombra
RECT_MIN = 0.95          # área del campo / área de su rectángulo mínimo (las sombras del generador: <= 0.94)
ANG_MAX = 2.0            # grados de desvío del rectángulo respecto de los ejes
LADOS_MAX = 1            # lados de la imagen que toca el campo: una sombra de borde recto (lomo, tapa del escáner) cruza la página y toca 2-4
ANCHO_XH_MAX = 0.7       # ancho de la transición claro-oscuro en alturas x (una penumbra de sombra real: > 3)
RECHAZO_CLARO_VACIO = True   # el lado claro no tiene tinta: es el margen o la mesa, no papel iluminado con texto
TINTA_CLA_MIN = 0.02     # fracción de tinta mínima del lado claro (los disparos buenos: >= 0.056)
POL_REL = 0.25         # un píxel es «letra clara/oscura» si difiere de la mediana local en esta fracción de ella
COMPUERTA_V2 = True    # False = compuerta original (solo largo del escalón)
ALTURA_X_DEFECTO = 12.0
# Aplanado solo dentro de la sombra (sombras3, oct-2026)
MODO_APLANADO = "mascara"   # "global" = flat-field original sobre toda la página
MEDIANA = "auto"            # "auto" | "si" | "no"
XH_MEDIANA = 14.0           # altura x (px) desde la que se usa la mediana 3x3 (con 10, la letra chica de altura x mal estimada perdía; 14 iguala a no usarla)
REF_PERCENTIL = 95.0        # nivel claro del papel = este percentil del mapa
SOMBRA_HI = 0.92            # razón papel/claro por encima de la cual NO se toca (banda muerta: variación normal del papel)
SOMBRA_LO = 0.80            # razón por debajo de la cual el peso es 1 (sombra franca)
GANANCIA_MAX = 12.0
CONTRASTE = "no"            # "si": estira la tinta de la sombra hasta el contraste medido en la zona iluminada
K_CONTRASTE_MAX = 1.6
CROMA = "ycc"               # "bgr" = ganancia igual en los tres canales (sombras4); "ycc" = ganancia en la luminancia y croma del papel iluminado
CROMA_K = 0.5               # cuanto del desvio de croma del papel (tinta, ruido) se conserva en la zona aplanada (1 = sin amplificar)
SOLO_PAPEL = True           # True = el aplanado solo toca el PAPEL (croma del papel iluminado + zona con tinta); mesa y fondo quedan como estaban
PAPEL_D_CROMA = 0.06        # distancia L1 del croma normalizado de un píxel al del papel iluminado: más allá no es papel (madera, mantel de color)
PAPEL_D_SOMBRA = 0.12       # holgura extra de croma donde hay sombra franca (el velo de la cámara tiñe la sombra)
PAPEL_MARGEN_REL = 30.0     # radio (alturas x) con que se extiende la zona de texto hacia los márgenes en blanco del papel
PAPEL_DENS = 0.012          # fracción de tinta (a escala de ~8 alturas x) que debe haber alrededor para que una zona cuente como papel con texto
PAPEL_LEJOS_RATIO = 0.10    # sombra sin texto cerca cuenta como papel si su papel/claro supera esto y es contigua al papel con texto (0 = apagado)
CRUCE_MIN = 0.30            # un lado claro sin tinta se perdona si los renglones del lado oscuro CRUZAN al claro (sombra sobre texto tenue): fracción mínima
CRUCE_MIN_PX = 8            # píxeles de tinta (imagen de la compuerta) para decir que un renglón tiene tinta en un lado
PAPEL_LADO = 320.0          # lado mayor (px) de la miniatura donde se calcula la máscara de papel: el costo no crece con la foto
PAPEL_COBERTURA_MIN = 0.35  # fracción de la sombra franca que debe ser papel; menos: «sombra» sobre mesa, no se aplana nada
_LADO_X = 1400
# Memoria acotada (seguridad2, oct-2026): el aplanado completo gasta ~73 B/px (75 Mpx = 5.5 GB; LEGERE_MAX_PIXELS admite 150 Mpx). Sobre
# PIXELES_ACOTADO el cálculo va en una copia de PIXELES_TRABAJO y se aplica a la imagen completa por franjas de ~FRANJA_PX px. El umbral
# queda por ENCIMA de toda página de GT 172 (9.7 Mpx) y del banco de salidas (27.3 Mpx): ahí el resultado es el de siempre, byte a byte.
PIXELES_ACOTADO = 40_000_000
PIXELES_TRABAJO = 16_000_000
FRANJA_PX = 2_000_000
MARGEN_FRANJA = 8           # filas de contexto de cada franja (el desenfoque gaussiano de la mediana alcanza 4, la mediana 1)


def altura_x(g: np.ndarray) -> float:
    """Altura x (px de ``g``): mediana de la altura de los componentes de tinta; 12 px si hay muy pocos."""
    h, w = g.shape
    s = min(1.0, _LADO_X / max(h, w))
    ch = cv2.resize(g, (max(int(w * s), 16), max(int(h * s), 16)), interpolation=cv2.INTER_AREA) if s < 1.0 else g
    b = cv2.adaptiveThreshold(ch, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    n, _, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n <= 1:
        return ALTURA_X_DEFECTO
    alto, area = st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_AREA]
    ok = (alto >= 4) & (alto <= 90) & (area >= 8)
    if int(ok.sum()) < 20:
        return ALTURA_X_DEFECTO
    return float(np.median(alto[ok])) / s


def _cierre(g: np.ndarray, xh: float, suav: float, se_px: float = SE_PX):
    """Cierre sobre la imagen reducida; devuelve (mapa reducido, imagen reducida). El elemento mide K_REL alturas x."""
    h, w = g.shape
    diam = max(K_REL * xh, 6.0)
    f = float(np.clip(se_px / diam, 1.0 / 32.0, 1.0))
    if f < 1.0:
        chico = cv2.resize(g, (max(int(round(w * f)), 8), max(int(round(h * f)), 8)), interpolation=cv2.INTER_AREA).astype(np.float32)
    else:
        chico = g.astype(np.float32)
    d = max(int(round(diam * f)) | 1, 3)
    cierre = cv2.morphologyEx(chico, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    crudo = cierre
    if suav > 0:
        cierre = cv2.GaussianBlur(cierre, (0, 0), suav)
    cierre = cierre - float(np.median(cierre - chico))      # sesgo del máximo de ruido
    return cierre, chico, f, crudo


def _gris(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def hay_borde_duro(img: np.ndarray, tinta_min: float | None = None) -> bool:
    """¿El papel tiene un escalón de iluminación continuo y largo (borde de sombra o pliegue)? (solo la decisión)

    Ver ``analizar_borde``, que devuelve además la medición (área y profundidad de la sombra, firma del papel)."""
    return bool(analizar_borde(img, tinta_min)["dispara"])


def analizar_borde(img: np.ndarray, tinta_min: float | None = None, detalle: bool = False) -> dict:
    """Decide si hay un borde duro de sombra y mide la sombra.

    En el mapa reducido se toma, en una ventana de ``VENT_REL`` alturas x, la razón máx/mín; los píxeles con razón > 1 + SALTO
    forman trazos; un borde duro es un trazo continuo de al menos ``LARGO_REL`` del lado mayor (sin contar el margen de la imagen).
    Un viñeteo, un degradado o una mancha suave no la encienden (su pendiente por ventana es pequeña).

    Devuelve ``{"dispara": bool, "motivo": str, ...}``; con escalón válido (compuerta v2) añade ``area`` (fracción de la página en
    sombra) y ``profundidad`` (1 - papel oscuro / claro), y, con ``detalle=True``, los rasgos de la firma de sombra (``rasgos``)."""
    g = _gris(img)
    sc = min(1.0, _LADO_X / max(g.shape))
    if sc < 1.0:        # la compuerta trabaja sobre la imagen reducida (altura_x ya lo hacía): el cvtColor/resize pesan menos que el cierre
        g = cv2.resize(g, (max(int(g.shape[1] * sc), 16), max(int(g.shape[0] * sc), 16)), interpolation=cv2.INTER_AREA)
    xh = altura_x(g)
    cierre, chico, f, crudo = _cierre(g, xh, 1.0, SE_PX_PUERTA)
    ch, cw = cierre.shape
    v = max(int(round(VENT_REL * xh * f)) | 1, 3)
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (v, v))
    razon = cv2.dilate(cierre, ker) / np.maximum(cv2.erode(cierre, ker), 1.0)
    m = int(round(MARGEN_REL * max(ch, cw)))
    if m > 0:
        razon[:m], razon[-m:], razon[:, :m], razon[:, -m:] = 1.0, 1.0, 1.0, 1.0
    cand = (razon > 1.0 + SALTO).astype(np.uint8)
    if not cand.any():
        return {"dispara": False, "motivo": "sin_escalon"}
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    ext = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT])
    largos = np.nonzero(ext / max(ch, cw) >= LARGO_REL)[0]
    if largos.size == 0:
        return {"dispara": False, "motivo": "escalon_corto"}
    minimo = TINTA_MIN if tinta_min is None else tinta_min
    if minimo > 0:
        oscuro = cierre < 0.75 * float(np.percentile(cierre, 90.0))
        dc = cierre - chico
        tinta = float(np.mean(dc[oscuro] > np.maximum(0.05 * cierre[oscuro], 3.0))) if oscuro.any() else 0.0
        return {"dispara": tinta >= minimo, "motivo": "tinta"}
    if not COMPUERTA_V2:
        return {"dispara": True, "motivo": "v1"}
    R = max(int(round(BANDA_REL * xh * f)), 5)
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R + 1, 2 * R + 1))
    rel = np.where(crudo >= 8.0, (crudo - chico) / np.maximum(crudo, 1.0), 0.0) >= TINTA_REL
    zx, zy = ZONA_BORDE * cw, ZONA_BORDE * ch
    motivo = "v2_rechaza"
    for k in largos[np.argsort(-ext[largos])][:4]:
        x0, y0, bw, bh = (int(st[k + 1, c]) for c in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        if x0 + bw <= zx or x0 >= cw - zx or y0 + bh <= zy or y0 >= ch - zy:
            continue        # escalón pegado y paralelo al borde de la imagen: orilla de un margen de escáner o de la mesa
        banda = cv2.dilate((lab == k + 1).astype(np.uint8), el) > 0
        pb = cierre[banda]
        claro = float(np.percentile(pb, 95.0))
        if claro < 1.0:
            continue
        prof = float(np.percentile(pb, 5.0)) / claro
        if not (PROF_MIN <= prof < PROF_MAX):
            continue
        osc = banda & (cierre < float(np.sqrt(np.percentile(pb, 5.0) * claro)))
        if osc.sum() >= 50 and float(rel[osc].mean()) >= TINTA_OSC_MIN:
            res = {"profundidad": 1.0 - prof, "banda": banda, "cierre": cierre, "claro": claro, "xh": xh, "f": f}
            if not FIRMA:
                return {"dispara": True, "motivo": "v2", "profundidad": round(1.0 - prof, 3)}
            rasgos = rasgos_firma(img, res)
            falla = _falla_firma(rasgos)
            if falla is None:
                return {"dispara": True, "motivo": "firma", "profundidad": round(1.0 - prof, 3), "area": round(rasgos["area"], 3),
                        **({"rasgos": rasgos} if detalle else {})}
            motivo = "sin_firma:" + falla
            if detalle:
                return {"dispara": False, "motivo": motivo, "rasgos": rasgos}
    return {"dispara": False, "motivo": motivo}


def _falla_firma(r: dict) -> str | None:
    """Primera condición de la firma de sombra que NO se cumple (``None`` = cumple todas)."""
    if r["meseta_claro"] > MESETA_CLARO_MAX:
        return "papel_claro_no_liso"
    if r["papel"] < PAPEL_MIN:
        return "papel_no_domina"
    if r.get("d_chroma", 0.0) > D_CHROMA_MAX:
        return "color_distinto"
    if r["meseta"] > MESETA_MAX:
        return "lado_oscuro_no_liso"
    if r["mayor_comp"] < MAYOR_COMP_MIN or r["n_comp"] > N_COMP_MAX:
        return "no_es_un_campo"
    if r["tinta_osc"] > TINTA_OSC_MAX:
        return "lado_oscuro_con_contenido"
    if RECHAZO_LETRA_CLARA and r.get("pol_n", 0) >= POL_N_MIN and r.get("pol_cla", 0.0) > POL_CLA_MAX:
        return "campo_con_letra_clara"
    if RECHAZO_GEOMETRICO and r.get("rect", 0.0) >= RECT_MIN and r.get("ang", 45.0) <= ANG_MAX and r.get("ancho_xh", 99.0) <= ANCHO_XH_MAX             and r.get("lados", 4) <= LADOS_MAX:
        return "campo_geometrico"
    if RECHAZO_CLARO_VACIO and r["tinta_cla"] < TINTA_CLA_MIN and r.get("cruce", 0.0) < CRUCE_MIN:
        return "claro_sin_tinta"
    return None


def _cruce_renglones(ink: np.ndarray, oscuro: np.ndarray, claro: np.ndarray, xh: float) -> float:
    """Fracción de los renglones con tinta en el lado oscuro que TAMBIÉN traen tinta en el lado claro (una sombra cruza los renglones;
    un recuadro oscuro, una foto o una mesa no tienen el mismo renglón a ambos lados). Banda de 1.5 alturas x; 0 si no hay renglones."""
    alto = max(int(round(1.5 * xh)), 3)
    nb = ink.shape[0] // alto
    if nb < 2:
        return 0.0
    r = lambda z: z[: nb * alto].reshape(nb, alto, -1).sum((1, 2))
    ko = r(ink & oscuro) >= CRUCE_MIN_PX
    kc = r(ink & claro) >= CRUCE_MIN_PX
    return float((ko & kc).sum() / max(int(ko.sum()), 1)) if ko.any() else 0.0


def rasgos_firma(img: np.ndarray, res: dict) -> dict:
    """Rasgos de la «firma de una sombra» sobre PAPEL para un disparo de ``analizar_borde`` (imagen reducida al tamaño del cierre).

    Una sombra es un campo oscuro grande y suave que multiplica la página: el lado oscuro es una meseta (poca variación del papel
    estimado), conserva la tinta y la crominancia del papel del lado claro, y el papel domina la página. Una foto, un gráfico o un
    bloque de color no cumplen eso (el lado «oscuro» varía mucho, trae color propio o ni siquiera es papel)."""
    cierre = res["cierre"]
    ch, cw = cierre.shape
    chico = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
    g = _gris(chico).astype(np.float32)
    ref = float(np.percentile(cierre, REF_PERCENTIL))
    oscuro = cierre < 0.8 * ref
    claro = cierre >= SOMBRA_HI * ref
    papel = (np.abs(g - cierre) < 0.12 * np.maximum(cierre, 1.0))
    out = {"area": float(oscuro.mean()), "prof": float(res["profundidad"]),
           "papel": float(papel.mean())}
    lc = np.log(np.maximum(cierre, 1.0))
    out["meseta"] = float(np.std(lc[oscuro])) if oscuro.sum() > 20 else 9.0
    out["meseta_claro"] = float(np.std(lc[claro])) if claro.sum() > 20 else 9.0
    n, _, st, _ = cv2.connectedComponentsWithStats(oscuro.astype(np.uint8), connectivity=8)
    out["n_comp"] = int(n - 1)
    out["mayor_comp"] = float(st[1:, cv2.CC_STAT_AREA].max() / max(int(oscuro.sum()), 1)) if n > 1 else 0.0
    if chico.ndim == 3:
        hsv = cv2.cvtColor(chico, cv2.COLOR_BGR2HSV).astype(np.float32)
        sat = hsv[:, :, 1] / 255.0
        out["color_frac"] = float(np.mean((sat > 0.35) & (hsv[:, :, 2] > 50)))
        for nom, zona in (("osc", oscuro & papel), ("cla", claro & papel)):
            if zona.sum() > 50:
                bgr = chico[zona].astype(np.float32)
                c = np.median(bgr, 0)
                out["chroma_" + nom] = (c / max(float(c.sum()), 1.0)).tolist()
                out["sat_" + nom] = float(np.median(sat[zona]))
        if "chroma_osc" in out and "chroma_cla" in out:
            out["d_chroma"] = float(np.abs(np.array(out["chroma_osc"]) - np.array(out["chroma_cla"])).sum())
            out["d_sat"] = abs(out["sat_osc"] - out["sat_cla"])
    else:
        out["color_frac"] = 0.0
    ink = (np.where(cierre >= 8.0, (cierre - g) / np.maximum(cierre, 1.0), 0.0) >= TINTA_REL).astype(np.uint8)
    out["tinta_osc"] = float(ink[oscuro].mean()) if oscuro.any() else 0.0
    out["tinta_cla"] = float(ink[claro].mean()) if claro.any() else 0.0
    nn, _, sst, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    area_c = sst[1:, cv2.CC_STAT_AREA]
    cx = (sst[1:, cv2.CC_STAT_LEFT] + sst[1:, cv2.CC_STAT_WIDTH] // 2).clip(0, cw - 1)
    cy = (sst[1:, cv2.CC_STAT_TOP] + sst[1:, cv2.CC_STAT_HEIGHT] // 2).clip(0, ch - 1)
    letra = (area_c >= 3) & (area_c <= 600) & (sst[1:, cv2.CC_STAT_HEIGHT] <= 60)
    out["letras_osc"] = float(np.sum(letra & oscuro[cy, cx]) / max(int(oscuro.sum()), 1) * 1000.0)
    out["letras_cla"] = float(np.sum(letra & claro[cy, cx]) / max(int(claro.sum()), 1) * 1000.0)
    xh = res.get("xh", ALTURA_X_DEFECTO)
    d = max(int(round(max(K_REL * xh * res.get("f", 1.0), 3.0))) | 1, 3)
    ap = cv2.morphologyEx(g, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    claro_pt = ((g - ap) >= TINTA_REL * np.maximum(cierre, 1.0)) & (g >= 8.0)
    out["claro_osc"] = float(claro_pt[oscuro].mean()) if oscuro.any() else 0.0
    out["claro_cla"] = float(claro_pt[claro].mean()) if claro.any() else 0.0
    banda = res["banda"]
    bo, bc = banda & oscuro, banda & claro
    out["b_tinta_osc"] = float(ink[bo].mean()) if bo.sum() > 20 else 0.0
    out["b_tinta_cla"] = float(ink[bc].mean()) if bc.sum() > 20 else 0.0
    out["b_meseta"] = float(np.std(lc[bo])) if bo.sum() > 20 else 9.0
    out["b_claro_osc"] = float(claro_pt[bo].mean()) if bo.sum() > 20 else 0.0
    bordes = cv2.Canny(g.astype(np.uint8), 60, 140) > 0
    out["bordes_osc"] = float(bordes[oscuro].mean()) if oscuro.any() else 0.0
    out["bordes_cla"] = float(bordes[claro].mean()) if claro.any() else 0.0
    out.update(_rasgos_forma(cierre, oscuro, banda, res))
    out["cruce"] = _cruce_renglones(ink, oscuro, claro, max(res.get("xh", ALTURA_X_DEFECTO) * res.get("f", 1.0), 3.0))
    g8 = np.clip(g, 0, 255).astype(np.uint8)
    med = cv2.medianBlur(g8, min(max(d, 3), 31) | 1).astype(np.float32)
    nucleo = cv2.erode(oscuro.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    cla = (g - med) > POL_REL * np.maximum(med, 8.0)
    osc = (med - g) > POL_REL * np.maximum(med, 8.0)
    nc, no = int(cla[nucleo].sum()), int(osc[nucleo].sum())
    out["pol_cla"] = float(nc / max(nc + no, 1))
    out["pol_n"] = nc + no
    return out


def _rasgos_forma(cierre: np.ndarray, oscuro: np.ndarray, banda: np.ndarray, res: dict) -> dict:
    """Forma del campo oscuro: ``rect`` (área / área del rectángulo mínimo), ``ang`` (grados al eje más cercano) y ``ancho`` (px
    de la transición claro-oscuro en la banda: píxeles entre el 20 % y el 80 % del escalón por píxel de contorno)."""
    out = {"rect": 0.0, "ang": 45.0, "ancho": 99.0, "ancho_xh": 99.0, "lados": 4}
    n, lab, st, _ = cv2.connectedComponentsWithStats(oscuro.astype(np.uint8), connectivity=8)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        x0, y0, bw, bh = (int(st[k, c]) for c in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        ch_, cw_ = cierre.shape
        out["lados"] = int(x0 <= 0) + int(y0 <= 0) + int(x0 + bw >= cw_) + int(y0 + bh >= ch_)
        cnts = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            (_, _), (rw, rh), ang = cv2.minAreaRect(c)
            out["rect"] = float(st[k, cv2.CC_STAT_AREA] / max(rw * rh, 1.0))
            a = ang % 90.0
            out["ang"] = float(min(a, 90.0 - a))
    pb = cierre[banda]
    if pb.size:
        lo, hi = float(np.percentile(pb, 5.0)), float(res["claro"])
        if hi > lo:
            medio = (cierre < lo + 0.5 * (hi - lo)).astype(np.uint8)
            contorno = (medio > 0) & (cv2.erode(medio, np.ones((3, 3), np.uint8)) == 0) & banda
            entre = banda & (cierre >= lo + 0.2 * (hi - lo)) & (cierre <= lo + 0.8 * (hi - lo))
            if contorno.sum() > 10:
                out["ancho"] = float(entre.sum() / contorno.sum())
                out["ancho_xh"] = out["ancho"] / max(res.get("xh", ALTURA_X_DEFECTO) * res.get("f", 1.0), 1.0)
    return out


def mapa_papel(g: np.ndarray) -> np.ndarray:
    """Mapa de papel (float32, tamaño de ``g``) por cierre morfológico."""
    xh = altura_x(g)
    cierre = _cierre(g, xh, SUAV)[0]
    h, w = g.shape
    return cv2.resize(cierre, (w, h), interpolation=cv2.INTER_LINEAR)


def _suave(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def peso_sombra(papel: np.ndarray, ref: float | None = None) -> tuple[np.ndarray, float]:
    """Peso de sombra en [0, 1] por píxel: 0 donde el papel está en su nivel claro (banda muerta ``SOMBRA_HI``), 1 en la sombra
    franca (``SOMBRA_LO``), con una transición suave en la penumbra. Devuelve (peso, nivel claro del papel)."""
    if ref is None:
        ref = float(np.percentile(papel, REF_PERCENTIL))
    r = papel / max(ref, 1.0)
    return _suave((SOMBRA_HI - r) / (SOMBRA_HI - SOMBRA_LO)), ref


def _param_contraste(salida: np.ndarray, orig: np.ndarray, w: np.ndarray, info: dict | None):
    """Parámetros de ``_restaurar_contraste`` (k, nivel de referencia por canal) o ``None`` si no hay nada que estirar."""
    gs, go = _gris(salida).astype(np.float32), _gris(orig).astype(np.float32)
    lit, som = w <= 0.0, w >= 0.9
    if lit.sum() < 2000 or som.sum() < 2000:
        return None
    def contraste(g, z):
        v = g[z]
        return float(np.percentile(v, 98.0) - np.percentile(v, 2.0))
    c_lit, c_som = contraste(go, lit), contraste(gs, som)
    k = float(np.clip(c_lit / max(c_som, 1.0), 1.0, K_CONTRASTE_MAX))
    if info is not None:
        info["k_contraste"] = round(k, 3)
    if k <= 1.02:
        return None
    f = salida.astype(np.float32)
    ref = np.percentile(f[lit].reshape(-1, f.shape[2]) if f.ndim == 3 else f[lit], 98.0, axis=0)
    return k, ref


def _aplicar_contraste(salida: np.ndarray, w: np.ndarray, k: float, ref) -> np.ndarray:
    f = salida.astype(np.float32)
    kk = 1.0 + (k - 1.0) * (w[:, :, None] if f.ndim == 3 else w)
    return np.clip(ref - (ref - f) * kk, 0, 255).astype(np.uint8)


def _restaurar_contraste(salida: np.ndarray, orig: np.ndarray, w: np.ndarray, ganancia: np.ndarray, info: dict | None) -> np.ndarray:
    """Tras dividir, la tinta de la sombra queda menos oscura que la de la zona iluminada (la cámara suma un velo fijo a la luz):
    se mide el contraste papel-tinta (papel - percentil 2 de la luminosidad) en la zona iluminada y en la sombra ya aplanada y se
    estira la tinta de la sombra hacia el papel por el cociente (tope ``K_CONTRASTE_MAX``), ponderado por ``w``."""
    p = _param_contraste(salida, orig, w, info)
    return salida if p is None else _aplicar_contraste(salida, w, *p)


def _croma_nuevo(img: np.ndarray, papel: np.ndarray, w: np.ndarray, g: np.ndarray):
    """Croma (Cr, Cb) del papel iluminado en la zona de peso ``w``, a escala reducida (float32); ``None`` si no hay papel iluminado."""
    h, wd = g.shape
    f = min(0.5, 700.0 / max(h, wd))        # el croma es de baja frecuencia (el JPEG ya lo submuestrea 2x): se trabaja a escala reducida
    sz = (max(int(wd * f), 8), max(int(h * f), 8))
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    cc = cv2.resize(ycc[:, :, 1:], sz, interpolation=cv2.INTER_AREA).astype(np.float32)
    pm = cv2.resize((np.abs(g.astype(np.float32) - papel) < 0.12 * papel).astype(np.uint8), sz, interpolation=cv2.INTER_AREA).astype(np.float32)
    wc = cv2.resize(w, sz, interpolation=cv2.INTER_AREA)
    litm = wc <= 0.0
    sig = max(6.0, 0.02 * max(sz))
    mapa = cv2.GaussianBlur(cc * pm[:, :, None], (0, 0), sig) / np.maximum(cv2.GaussianBlur(pm, (0, 0), sig)[:, :, None], 1e-3)
    ok = litm & (pm > 0.9)
    if int(ok.sum()) < 200:
        return None
    ref = np.median(cc[ok], axis=0)
    # el croma local del papel pasa a ser el del papel iluminado: salida = ref + K * (croma - mapa local)
    wv = wc[:, :, None]
    return cc * (1.0 - wv) + (ref[None, None, :] + CROMA_K * (cc - mapa)) * wv


def _poner_croma(salida: np.ndarray, w: np.ndarray, nuevo: np.ndarray) -> np.ndarray:
    """Pone el croma ``nuevo`` (a la resolución de ``salida``) donde ``w`` > 0; fuera de la sombra la salida queda idéntica bit a bit."""
    ys = cv2.cvtColor(salida, cv2.COLOR_BGR2YCrCb)
    en = (w > 0.0)[:, :, None]
    ys[:, :, 1:] = np.where(en, np.clip(nuevo + 0.5, 0, 255).astype(np.uint8), ys[:, :, 1:])
    return np.where(en, cv2.cvtColor(ys, cv2.COLOR_YCrCb2BGR), salida)


def _croma_iluminado(img: np.ndarray, salida: np.ndarray, papel: np.ndarray, w: np.ndarray, ganancia: np.ndarray,
                     g: np.ndarray) -> np.ndarray:
    """Aplana en luminancia y devuelve el croma del PAPEL iluminado a la zona aplanada.

    Multiplicar los tres canales por la ganancia (hasta 12x) amplifica también el croma de la sombra (velo de la cámara distinto por
    canal, bloques de croma del JPEG): queda un velo rosado o azulado con moteado. Aquí la luminancia sube igual, pero el croma del
    papel (mapa suave por convolución normalizada sobre los píxeles de papel) se sustituye por el del papel iluminado en la zona de
    peso ``w``; el desvío de croma local (tinta, ruido) se conserva SIN amplificar."""
    h, wd = g.shape
    nuevo = _croma_nuevo(img, papel, w, g)
    if nuevo is None:
        return salida
    return _poner_croma(salida, w, cv2.resize(nuevo, (wd, h), interpolation=cv2.INTER_LINEAR))


def mascara_papel(img: np.ndarray, papel: np.ndarray, w: np.ndarray, g: np.ndarray, xh: float) -> np.ndarray:
    """Máscara suave [0, 1] de lo que es PAPEL: croma parecido al del papel iluminado y tinta cerca (el texto vive en el papel).

    La mesa o el fondo de color tienen otro croma (madera, mantel); una mesa neutra oscura no trae tinta. Se calcula a escala reducida."""
    h, wd = g.shape
    f = min(1.0, PAPEL_LADO / max(h, wd))
    sz = (max(int(wd * f), 8), max(int(h * f), 8))
    gc = cv2.resize(g, sz, interpolation=cv2.INTER_AREA).astype(np.float32)
    pc = cv2.resize(papel, sz, interpolation=cv2.INTER_AREA)
    wc = cv2.resize(w, sz, interpolation=cv2.INTER_AREA)
    ink = ((pc - gc) >= TINTA_REL * np.maximum(pc, 1.0)).astype(np.float32)
    r = max(int(round(4.0 * xh * f)), 3)
    dens = cv2.blur(ink, (2 * r + 1, 2 * r + 1))
    texto = (dens >= PAPEL_DENS).astype(np.uint8)
    texto = cv2.morphologyEx(texto, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    r2 = max(int(round(PAPEL_MARGEN_REL * xh * f)), r)
    # márgenes en blanco del propio papel: dilatación por disco = distancia al texto <= r2 (cuesta O(píxeles), no O(píxeles x radio²))
    texto = (cv2.distanceTransform((texto == 0).astype(np.uint8), cv2.DIST_L2, 3) <= r2).astype(np.uint8)
    if img.ndim == 3:
        c = cv2.resize(img, sz, interpolation=cv2.INTER_AREA).astype(np.float32)
        c = c / np.maximum(c.sum(2, keepdims=True), 1.0)
        c = cv2.blur(c, (2 * r + 1, 2 * r + 1))
        pap = np.abs(gc - pc) < 0.12 * np.maximum(pc, 1.0)
        lit = (wc <= 0.0) & pap
        sel = lit if int(lit.sum()) >= 200 else pap
        c0 = np.median(c[sel], axis=0)
        cerca = (np.abs(c - c0).sum(2) < PAPEL_D_CROMA + PAPEL_D_SOMBRA * wc).astype(np.uint8)   # en sombra profunda el croma medido es más ruidoso
    else:
        cerca = np.ones_like(texto)
    if PAPEL_LEJOS_RATIO > 0 and img.ndim == 3:
        # la sombra lejos del texto también es papel: zona de croma igual al del papel iluminado, CONECTADA con la zona de texto y no
        # más oscura que ``PAPEL_LEJOS_RATIO`` del nivel claro (solo descarta lo casi negro; la mesa de otro croma ya cayó en ``cerca``)
        n_c, lab = cv2.connectedComponents(cerca.astype(np.uint8), connectivity=4)
        if n_c > 1:
            con_texto = np.zeros(n_c, bool)
            con_texto[np.unique(lab[(texto > 0) & (cerca > 0)])] = True
            con_texto[0] = False
            lejos = con_texto[lab] & ((pc / max(float(np.percentile(pc, REF_PERCENTIL)), 1.0)) >= PAPEL_LEJOS_RATIO)
            texto = (texto > 0) | lejos
            texto = texto.astype(np.uint8)
    m = (cerca & texto).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), max(r * 0.6, 1.0))
    return cv2.resize(m, (wd, h), interpolation=cv2.INTER_LINEAR) if f < 1.0 else m


def _campos(img: np.ndarray, g: np.ndarray, modo: str, info: dict | None):
    """Campos del aplanado: ``(papel, w, ref, ganancia)`` (todos del tamaño de ``img``) o ``None`` si la «sombra» no cae sobre papel."""
    papel = np.maximum(mapa_papel(g), 1.0)
    if modo == "global":
        ref, w = 255.0, np.ones_like(papel)
    else:
        w, ref = peso_sombra(papel)
    if SOLO_PAPEL and modo != "global":
        mp = mascara_papel(img, papel, w, g, altura_x(g))
        fuerte = w >= 0.5
        cobertura = float((mp[fuerte] >= 0.5).mean()) if fuerte.any() else 0.0
        if info is not None:
            info["papel_cobertura"] = round(cobertura, 3)
        if cobertura < PAPEL_COBERTURA_MIN:
            if info is not None:
                info["aplicado"] = False
            return None
        w = w * mp
    ganancia = 1.0 + w * (np.clip(ref / papel, 1.0, GANANCIA_MAX) - 1.0)
    if info is not None:        # registro para el diagnóstico: fracción de la página en sombra franca y profundidad (1 - papel oscuro / claro)
        info["area"] = round(float(np.mean(w >= 0.5)), 4)
        info["profundidad"] = round(float(max(0.0, 1.0 - np.percentile(papel, 2.0) / max(ref, 1.0))), 3)
    return papel, w, ref, ganancia


class _Ampliador:
    """Amplía un campo suave ``a`` (``hr`` x ``wr`` [x c], float32) a ``h`` x ``w`` por franjas de filas, con la misma interpolación
    bilineal de ``cv2.resize`` (separable: columnas una vez, filas por franja): el costo de memoria es ``hr x w``, no ``h x w``."""

    def __init__(self, a: np.ndarray, h: int, w: int):
        hr = a.shape[0]
        self.col = cv2.resize(a, (w, hr), interpolation=cv2.INTER_LINEAR)
        sy = (np.arange(h, dtype=np.float64) + 0.5) * (hr / h) - 0.5
        i0 = np.floor(sy).astype(np.int64)
        t = sy - i0
        t[i0 < 0] = 0.0
        i0 = np.clip(i0, 0, hr - 1)
        t[i0 >= hr - 1] = 0.0
        self.i0, self.i1, self.t = i0, np.minimum(i0 + 1, hr - 1), t.astype(np.float32)

    def __call__(self, a: int, b: int) -> np.ndarray:
        t = self.t[a:b].reshape((-1,) + (1,) * (self.col.ndim - 1))
        return self.col[self.i0[a:b]] * (1.0 - t) + self.col[self.i1[a:b]] * t


def _aplanar_acotado(img: np.ndarray, modo: str, mediana: str, info: dict | None) -> np.ndarray:
    """Mismo aplanado para páginas enormes con memoria acotada (unos 8 B/px, no 73): el mapa de papel, el peso, la máscara de papel, la
    ganancia y el croma se calculan en una copia reducida a ``PIXELES_TRABAJO`` (son campos suaves) y se amplían y aplican a la imagen
    COMPLETA por franjas de filas (con ``MARGEN_FRANJA`` filas de contexto para el suavizado y la mediana, así que no hay costuras)."""
    h, wd = img.shape[:2]
    color = img.ndim == 3
    s = min(1.0, (PIXELES_TRABAJO / float(h * wd)) ** 0.5)
    img_r = cv2.resize(img, (max(int(wd * s), 16), max(int(h * s), 16)), interpolation=cv2.INTER_AREA)
    g_r = _gris(img_r)
    campos = _campos(img_r, g_r, modo, info)
    if campos is None:
        return img.copy()
    papel_r, w_r, ref, gan_r = campos
    xh_lleno = altura_x(g_r) * (wd / float(img_r.shape[1]))        # px de la imagen completa
    nuevo = _croma_nuevo(img_r, papel_r, w_r, g_r) if CROMA == "ycc" and color else None
    param = None
    if CONTRASTE == "si" and modo != "global":
        sal_r = np.clip(img_r.astype(np.float32) * (gan_r[:, :, None] if color else gan_r), 0, 255).astype(np.uint8)
        if nuevo is not None:
            sal_r = _poner_croma(sal_r, w_r, cv2.resize(nuevo, (img_r.shape[1], img_r.shape[0]), interpolation=cv2.INTER_LINEAR))
        param = _param_contraste(sal_r, img_r, w_r, info)
        del sal_r
    del img_r, g_r, papel_r
    usar = mediana == "si" or (mediana == "auto" and xh_lleno >= XH_MEDIANA)
    usar = usar and GANANCIA_MEDIANA > 0 and float(gan_r.max()) > GANANCIA_MEDIANA
    amp_w, amp_g = _Ampliador(w_r, h, wd), _Ampliador(gan_r, h, wd)
    amp_c = _Ampliador(nuevo, h, wd) if nuevo is not None else None
    del w_r, gan_r
    out = np.empty_like(img)
    filas = max(FRANJA_PX // wd, 4 * MARGEN_FRANJA)
    for y0 in range(0, h, filas):
        y1 = min(h, y0 + filas)
        a, b = max(0, y0 - MARGEN_FRANJA), min(h, y1 + MARGEN_FRANJA)
        w, gan = amp_w(a, b), amp_g(a, b)
        sal = np.clip(img[a:b].astype(np.float32) * (gan[:, :, None] if color else gan), 0, 255).astype(np.uint8)
        if amp_c is not None:
            sal = _poner_croma(sal, w, amp_c(a, b))
        if param is not None:
            sal = _aplicar_contraste(sal, w, *param)
        if usar:
            zona = cv2.GaussianBlur((gan > GANANCIA_MEDIANA).astype(np.float32), (0, 0), 1.5) * (w > 0)
            zona = zona[:, :, None] if color else zona
            suave = cv2.medianBlur(sal, 3).astype(np.float32)
            sal = np.clip(sal * (1.0 - zona) + suave * zona + 0.5, 0, 255).astype(np.uint8)
        out[y0:y1] = sal[y0 - a:y1 - a]
    return out


def aplanar_morfologico(img: np.ndarray, modo: str | None = None, mediana: str | None = None,
                        info: dict | None = None) -> np.ndarray:
    """Aplana SOLO dentro de la sombra (``modo='mascara'``, defecto): fuera de ella la salida es idéntica a la entrada.

    El papel sombreado sube hasta el nivel claro del propio papel (no a 255: no se blanquea el papel de color ni el crema) con la
    transición de ``peso_sombra``; en la zona iluminada la ganancia es exactamente 1. ``modo='global'`` es el flat-field original
    (``img · 255 / papel`` en toda la página), que se conserva solo para comparar. La mediana 3x3 contra el ruido amplificado solo
    corre si la letra es grande (``mediana='auto'``: altura x >= ``XH_MEDIANA``): en letra chica borra los trazos de 1-2 px. ``info`` (dict) recibe el área y la profundidad.

    Una página de más de ``PIXELES_ACOTADO`` px usa ``_aplanar_acotado`` (memoria acotada); por debajo, el cálculo es el de siempre."""
    modo = modo or MODO_APLANADO
    mediana = mediana or MEDIANA
    if img.shape[0] * img.shape[1] > PIXELES_ACOTADO:
        return _aplanar_acotado(img, modo, mediana, info)
    g = _gris(img)
    campos = _campos(img, g, modo, info)
    if campos is None:
        return img.copy()
    papel, w, ref, ganancia = campos
    gn = ganancia[:, :, None] if img.ndim == 3 else ganancia
    salida = np.clip(img.astype(np.float32) * gn, 0, 255).astype(np.uint8)
    if CROMA == "ycc" and img.ndim == 3:
        salida = _croma_iluminado(img, salida, papel, w, ganancia, g)
    if CONTRASTE == "si" and modo != "global":
        salida = _restaurar_contraste(salida, img, w, ganancia, info)
    usar = mediana == "si" or (mediana == "auto" and altura_x(g) >= XH_MEDIANA)
    if usar and GANANCIA_MEDIANA > 0 and float(ganancia.max()) > GANANCIA_MEDIANA:
        # la zona aclarada multiplica también el ruido de sensor y de JPEG (sal y pimienta tras recortar): mediana solo ahí
        zona = (ganancia > GANANCIA_MEDIANA).astype(np.float32)
        zona = cv2.GaussianBlur(zona, (0, 0), 1.5) * (w > 0)
        zona = zona[:, :, None] if img.ndim == 3 else zona
        suave = cv2.medianBlur(salida, 3).astype(np.float32)
        salida = np.clip(salida * (1.0 - zona) + suave * zona + 0.5, 0, 255).astype(np.uint8)
    return salida

"""Consenso de dos motores de estructura: SLANet (aprendido) + líneas reales (geométrico).

Medido en corpus real (piloto ago 2026, ``benchmark/salidas/piloto-tablas/``):
ningún motor domina solo. SLANet acierta donde las líneas dibujadas son ruido
(subrayados, firmas) pero puede salir revuelto con ``dudosa=False`` y PIERDE
tablas enteras que el layout no detecta (competencia de clases table/image);
el motor de líneas (``salidas.estructura_tabla``) clava las tablas RULADAS
(la mayoría en formularios y licitaciones) pero inventa rejillas-monstruo cuando
la "malla" son subrayados. La señal que ninguno da solo es el ACUERDO:

* Coinciden en dims (±1) → gana la versión de LÍNEAS (celdas ancladas a las
  reglas reales) y la tabla sale con ``consenso="ambos"``.
* Solo líneas (el layout no la vio) → se acepta ÚNICAMENTE si su calidad
  interna la respalda (``_calidad_visual``: rejilla coherente, cobertura del
  área lógica, celdas con texto) — las rejillas-monstruo mueren aquí.
* Solo SLANet (tabla sin bordes o líneas ilegibles) → queda tal cual, con su
  verificación geométrica clásica.
* Discrepan → gana la de mejor calidad y la tabla sale ``dudosa=True`` con
  motivo ``sin consenso`` (honestidad: que el consumidor sepa que los dos
  motores vieron rejillas distintas).

``LEGERE_TABLAS_CONSENSO=0`` apaga el consenso (vuelve al camino SLANet puro).
``LEGERE_TABLAS_CONSENSO_MIN=N`` (opt-in) lo aplica solo a las parejas cuya rejilla de líneas tiene >= N celdas: en
tablas chicas de imágenes (fotos, escaneos, periódicos) las líneas pierden contra SLANet (ver
``benchmark/tablas_pagina/RESULTADOS-consenso-oct20.md``).
Núcleo agnóstico: aquí no hay idioma ni dominio, solo geometría.
"""

from __future__ import annotations
from .. import _entorno

import logging
import os

from .registros import (confianza_de_celda, construir_registros,
                        nombres_de_columnas, titulo_de_tabla)

_log = logging.getLogger("legereocr.tablas.consenso")

# Solape mínimo (IoU) para considerar que ambos motores hablan de LA MISMA tabla.
_IOU_MISMA_TABLA = 0.4
# Tolerancia de acuerdo en dims: |Δfilas| y |Δcolumnas| <= 1 = misma rejilla.
_TOLERANCIA_DIMS = 1
# Calidad interna mínima para aceptar una tabla que SOLO vio el motor de líneas.
_CALIDAD_MIN_SOLO_LINEAS = 0.5
# Cobertura lógica sana: el área de las celdas físicas debe llenar la rejilla
# (~1.0). Muy por debajo = rejilla fantasma (fronteras espurias); muy por
# encima = celdas incoherentes con la rejilla (sobre-segmentación).
_COBERTURA_MIN = 0.55
_COBERTURA_MAX = 1.3
# Fracción mínima de celdas con texto (una tabla real casi siempre tiene texto
# en buena parte de sus celdas; un checklist ralo real ronda 0.35).
_LLENADO_MIN = 0.2


def consenso_activo(imagen_bgr=None) -> bool:
    """``LEGERE_TABLAS_CONSENSO``: ``0`` lo apaga; sin valor (o ``1``) está siempre encendido (defecto, el consenso fue
    la señal en documentos escaneados reales); ``auto`` (opt-in) lo apaga solo cuando la imagen no tiene fondo blanco puro
    (escaneo o foto): en TabRecSet, 90 fotos, TEDS +0.029 (IC95 +0.005 a +0.059), pero en reales no se pudo
    comprobar que no quite rescates (ver ``benchmark/tablas/RESULTADOS-escaneo-oct20.md``)."""
    crudo = (os.environ.get("LEGERE_TABLAS_CONSENSO") or "").strip().lower()
    if crudo == "auto" and imagen_bgr is not None:
        from .fondo import parece_escaneo
        return not parece_escaneo(imagen_bgr)
    return crudo != "0"


def arbitro_bandas() -> bool:
    """``LEGERE_TABLAS_BANDAS_ARBITRO=1`` (opt-in): si las bandas reemplazaron a la lectura entera y la rejilla de líneas
    coincide con las dimensiones de la ENTERA (no con las de las bandas), gana la de líneas como acuerdo."""
    return _entorno.booleano("LEGERE_TABLAS_BANDAS_ARBITRO", False)


def consenso_min_celdas() -> int:
    """``LEGERE_TABLAS_CONSENSO_MIN``: celdas físicas mínimas de la rejilla de líneas para que cuente como segunda
    opinión de una tabla que SLANet también vio (0 o sin valor = sin compuerta, defecto). Con un valor menor, la
    pareja queda con SLANet puro; el rescate de tablas que SLANet no vio (``solo_lineas``) no depende de esto."""
    try:
        return max(0, int((os.environ.get("LEGERE_TABLAS_CONSENSO_MIN") or "0").strip()))
    except ValueError:
        return 0


def _iou(a: tuple, b: tuple) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _calidad_visual(tv) -> float:
    """Calidad interna [0..1] de una ``TablaVisual`` (rejilla de líneas reales).

    Tres señales puras de geometría:
    - cobertura: área lógica de las celdas (spans incluidos) sobre el área de
      la rejilla — una rejilla real ronda 1.0; las fantasma quedan lejos.
    - llenado: fracción de celdas con texto.
    - forma: al menos 2x2 y 4 celdas (ya lo filtra ``construir_tablas``, se
      re-verifica por si el llamador trae tablas de otra fuente).
    """
    slots = tv.n_filas * tv.n_columnas
    if slots <= 0 or len(tv.celdas) < 4 or tv.n_filas < 2 or tv.n_columnas < 2:
        return 0.0
    cobertura = sum(c.rowspan * c.colspan for c in tv.celdas) / slots
    if not (_COBERTURA_MIN <= cobertura <= _COBERTURA_MAX):
        return 0.0
    llenado = sum(1 for c in tv.celdas if c.texto()) / len(tv.celdas)
    if llenado < _LLENADO_MIN:
        return 0.0
    # cobertura ideal = 1.0; se penaliza la distancia. El llenado aporta el resto.
    return max(0.0, min(1.0, 0.6 * (1.0 - abs(1.0 - cobertura)) + 0.4 * llenado))


def _calidad_slanet(tabla) -> float:
    """Calidad comparable de una ``Tabla`` SLANet: su verificación + confianzas."""
    if tabla.n_filas < 1 or tabla.n_columnas < 1 or not tabla.celdas:
        return 0.0
    con_texto = sum(1 for c in tabla.celdas if c.texto.strip())
    llenado = con_texto / len(tabla.celdas)
    base = 0.5 * float(tabla.verificacion.get("confianza_estructura", 0.5)) \
        + 0.3 * llenado + 0.2 * min(1.0, tabla.confianza_region * 2)
    if tabla.dudosa:
        base *= 0.5
    return max(0.0, min(1.0, base))


def tabla_desde_visual(tv, calidad: float, consenso: str):
    """``TablaVisual`` → ``Tabla`` de nivel 3 (mismos registros/serializaciones).

    Convenciones idénticas al camino SLANet sin ``<thead>``: la PRIMERA fila
    son los encabezados. La confianza por celda es la mínima de sus palabras
    (texto nativo = 1.0); ``conf_estructura`` refleja la calidad de la rejilla
    de líneas. ``confianza_region`` lleva la calidad interna (no hay score de
    layout: la tabla viene de las líneas dibujadas, no de un detector).
    """
    from . import Celda, Tabla                  # import local: evita ciclo

    orden = sorted(tv.celdas, key=lambda c: (c.fila, c.columna))
    textos = [c.texto() for c in orden]
    confs_ocr: list[float | None] = []
    for c in orden:
        confs = [p.confianza for p in c.palabras if p.texto.strip()]
        confs_ocr.append(round(min(confs), 4) if confs else None)
    conf_estructura = round(calidad, 4)
    confianzas = [confianza_de_celda(conf_estructura, confs_ocr[i])
                  for i in range(len(orden))]
    con_encabezado = not _primera_fila_es_dato(orden, textos)
    celdas = [Celda(fila=c.fila, columna=c.columna, rowspan=c.rowspan,
                    colspan=c.colspan, caja=tuple(float(v) for v in c.caja),
                    texto=textos[i], confianza=confianzas[i],
                    conf_estructura=conf_estructura, conf_ocr=confs_ocr[i],
                    es_encabezado=con_encabezado and c.fila < 1)
              for i, c in enumerate(orden)]
    if con_encabezado:
        encabezados, filas_encabezado = nombres_de_columnas(
            celdas, textos, tv.n_columnas)
    else:
        # Tabla SIN fila de encabezado (la rejilla arranca en datos: p. ej. la
        # de grupos de un presupuesto multi-lote). Declarar la primera fila
        # como encabezado escondería un registro entero y rompería las sumas.
        encabezados = [f"col_{i + 1}" for i in range(tv.n_columnas)]
        filas_encabezado = 0
    registros = construir_registros(celdas, textos, confianzas, encabezados,
                                    filas_encabezado, tv.n_filas)
    for celda in celdas:                        # coherencia html()/registros
        celda.es_encabezado = celda.fila < filas_encabezado
    return Tabla(region=tuple(float(v) for v in tv.caja),
                 confianza_region=round(calidad, 4),
                 n_filas=tv.n_filas, n_columnas=tv.n_columnas,
                 celdas=celdas, encabezados=encabezados, registros=registros,
                 dudosa=False, motivo_dudosa="",
                 verificacion=_con_titulo(
                     {"consenso": consenso, "motor": "lineas",
                      "celdas_fisicas": len(tv.celdas),
                      "calidad_lineas": round(calidad, 4)},
                     titulo_de_tabla(celdas, textos, tv.n_columnas, tv.n_filas)))


def _con_titulo(verificacion: dict, titulo: str) -> dict:
    if titulo:
        verificacion["titulo"] = titulo
    return verificacion


def _primera_fila_es_dato(celdas_ordenadas: list, textos: list[str]) -> bool:
    """¿La primera fila de la rejilla es un REGISTRO y no un encabezado?

    Señal pura: un encabezado real no es un número/monto. Si alguna celda de
    la primera fila parsea como número no-porcentual (``aritmetica.numero_de``),
    la rejilla arranca en datos (tabla sin fila de encabezado dibujada).
    """
    from .aritmetica import numero_de

    for celda, texto in zip(celdas_ordenadas, textos):
        if celda.fila != 0:
            continue
        parseo = numero_de(texto)
        if parseo is not None and not parseo[1]:
            return True
    return False


# Calidad por debajo de la cual un motor NO cuenta como "segunda opinión":
# su rejilla es ruido y no debe volver dudoso al motor que sí vio la tabla.
_CALIDAD_OPINION_MIN = 0.2


def ajuste_activo() -> bool:
    """``LEGERE_TABLAS_AJUSTE=0`` apaga el desempate por ajuste al OCR (vuelve a comparar calidades internas)."""
    return _entorno.booleano("LEGERE_TABLAS_AJUSTE", True)


# Diferencia mínima de ajuste al OCR para que mande sobre la comparación de calidades internas.
_MARGEN_AJUSTE = 0.1


def _cubierta(a: tuple, b: tuple) -> float:
    """Fracción del área de ``a`` que cae dentro de ``b``."""
    ancho = min(a[2], b[2]) - max(a[0], b[0])
    alto = min(a[3], b[3]) - max(a[1], b[1])
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return max(0.0, ancho) * max(0.0, alto) / area


# Una rejilla que cubre por entero (>= esta fracción) a otra tabla del otro motor está fundiendo dos tablas.
_FRAC_FUNDIDA = 0.8


# Una rejilla de líneas que deja fuera de su caja una parte grande del texto que SÍ cae en la región de la otra (y la
# otra no deja fuera casi nada de la suya) recortó la tabla: le faltan columnas o filas de los bordes (reglas rotas o
# desvanecidas), no es una lectura distinta de la misma tabla.
_RECORTE_PERDIDA_MIN = 0.25
_RECORTE_VENTAJA_MIN = 0.2


def _fraccion_fuera(lineas, dentro: tuple, de: tuple) -> float:
    """Fracción de las líneas con centro en ``dentro`` cuyo centro cae fuera de ``de``."""
    centros = [((l.caja[0] + l.caja[2]) / 2.0, (l.caja[1] + l.caja[3]) / 2.0) for l in lineas if l.texto.strip()]
    en = [c for c in centros if dentro[0] <= c[0] <= dentro[2] and dentro[1] <= c[1] <= dentro[3]]
    if not en:
        return 0.0
    fuera = [c for c in en if not (de[0] <= c[0] <= de[2] and de[1] <= c[1] <= de[3])]
    return len(fuera) / len(en)


def _lineas_recortan(tv, ts, lineas) -> bool:
    if not _entorno.booleano("LEGERE_TABLAS_RECORTE", True):
        return False
    perdida_v = _fraccion_fuera(lineas, tuple(ts.region), tuple(tv.caja))
    perdida_s = _fraccion_fuera(lineas, tuple(tv.caja), tuple(ts.region))
    return perdida_v >= _RECORTE_PERDIDA_MIN and perdida_v - perdida_s >= _RECORTE_VENTAJA_MIN


def _gana_lineas(tv, ts, calidad_v: float, calidad_s: float, lineas, visuales=(), tablas_slanet=()) -> bool:
    """En una discrepancia real: ¿se queda la rejilla de líneas? Si una de las dos rejillas funde dos tablas (cubre
    entera a otra tabla del otro motor) pierde. Si no, manda el ajuste al OCR (``tablas.ajuste``) cuando la
    diferencia es clara; si no, la calidad interna de siempre."""
    if (lineas and _lineas_recortan(tv, ts, lineas)
            and not any(o is not tv and _cubierta(o.caja, ts.region) >= _FRAC_FUNDIDA for o in visuales)):
        ts.verificacion["lineas_recortan"] = True
        return False
    if lineas and ajuste_activo():
        s_funde = any(o is not tv and _cubierta(o.caja, ts.region) >= _FRAC_FUNDIDA for o in visuales)
        v_funde = any(o is not ts and _cubierta(o.region, tv.caja) >= _FRAC_FUNDIDA for o in tablas_slanet)
        if s_funde != v_funde:
            return s_funde
        from .ajuste import ajuste
        aj_v = ajuste(tv.celdas, lineas, tv.caja)
        aj_s = ajuste(ts.celdas, lineas, ts.region)
        ts.verificacion["ajuste_ocr"] = {"lineas": round(aj_v, 3), "slanet": round(aj_s, 3)}
        if abs(aj_v - aj_s) >= _MARGEN_AJUSTE:
            return aj_v > aj_s
    return calidad_v > calidad_s


# Una rejilla de líneas cuyas filas salieron del texto (tabla de tres reglas) y que ajusta así de bien al OCR no es dudosa.
_AJUSTE_BANDA_VIRTUAL_MIN = 0.9


def _banda_virtual_firme(tv, lineas) -> bool:
    if not lineas or not getattr(tv, "bandas_virtuales", False) or not ajuste_activo():
        return False
    from .ajuste import ajuste

    return ajuste(tv.celdas, lineas, tv.caja) >= _AJUSTE_BANDA_VIRTUAL_MIN


def combinar(tablas_slanet: list, visuales: list, lineas=None) -> list:
    """Fusiona las tablas de ambos motores según las reglas del consenso.

    ``tablas_slanet``: ``Tabla`` del camino SLANet (con su verificación).
    ``visuales``: ``TablaVisual`` del motor de líneas sobre la MISMA imagen.
    Devuelve la lista final de ``Tabla`` en orden de lectura. Un motor cuya
    rejilla es ruido (calidad < ``_CALIDAD_OPINION_MIN``) no cuenta como
    segunda opinión: no vuelve dudoso al que sí vio la tabla. ``lineas`` (las del OCR de la página) permite desempatar
    una discrepancia por el ajuste de cada rejilla al texto (``tablas.ajuste``).
    """
    usadas_slanet: set[int] = set()
    finales: list = []
    minimo = consenso_min_celdas()
    for tv in visuales:
        calidad_v = _calidad_visual(tv)
        pareja_i = None
        mejor_iou = _IOU_MISMA_TABLA
        for i, ts in enumerate(tablas_slanet):
            if i in usadas_slanet:
                continue
            iou = _iou(tv.caja, ts.region)
            if iou >= mejor_iou:
                mejor_iou, pareja_i = iou, i
        if pareja_i is None:
            # Solo líneas: el layout no la vio (competencia de clases, tabla
            # rala). Se acepta ÚNICAMENTE con calidad interna que la respalde.
            if calidad_v >= _CALIDAD_MIN_SOLO_LINEAS:
                finales.append(tabla_desde_visual(tv, calidad_v, "solo_lineas"))
            continue
        ts = tablas_slanet[pareja_i]
        usadas_slanet.add(pareja_i)
        calidad_s = _calidad_slanet(ts)
        if (minimo and len(tv.celdas) < minimo and calidad_v >= _CALIDAD_OPINION_MIN
                and calidad_s >= _CALIDAD_OPINION_MIN):
            # Compuerta opt-in: rejilla de líneas chica = no es segunda opinión confiable; queda SLANet.
            ts.verificacion.setdefault("consenso", "solo_slanet")
            finales.append(ts)
            continue
        acuerdo = (abs(tv.n_filas - ts.n_filas) <= _TOLERANCIA_DIMS
                   and abs(tv.n_columnas - ts.n_columnas) <= _TOLERANCIA_DIMS)
        entera = ts.verificacion.get("bandas_entera") if arbitro_bandas() else None
        if not acuerdo and entera:
            acuerdo = (abs(tv.n_filas - entera[0]) <= _TOLERANCIA_DIMS
                       and abs(tv.n_columnas - entera[1]) <= _TOLERANCIA_DIMS)
        if acuerdo and calidad_v >= _CALIDAD_OPINION_MIN:
            # Ambos ven la misma rejilla: gana la anclada a las líneas reales.
            finales.append(tabla_desde_visual(tv, max(calidad_v, 0.8), "ambos"))
        elif calidad_v < _CALIDAD_OPINION_MIN:
            # La rejilla de líneas es ruido (sobre-segmentación): no es una
            # segunda opinión — SLANet queda tal cual estaba.
            ts.verificacion.setdefault("consenso", "solo_slanet")
            finales.append(ts)
        elif calidad_s < _CALIDAD_OPINION_MIN:
            # SLANet es ruido: la de líneas gana LIMPIA (no hay discrepancia
            # real entre dos motores útiles).
            finales.append(tabla_desde_visual(tv, calidad_v, "solo_lineas"))
        elif _gana_lineas(tv, ts, calidad_v, calidad_s, lineas, visuales, tablas_slanet):
            tabla = tabla_desde_visual(tv, calidad_v, "discrepancia")
            if _banda_virtual_firme(tv, lineas):
                tabla.verificacion["consenso"] = "lineas_por_texto"
            else:
                tabla.dudosa = True
                tabla.motivo_dudosa = (f"sin consenso: líneas {tv.n_filas}x"
                                       f"{tv.n_columnas} vs slanet {ts.n_filas}x"
                                       f"{ts.n_columnas}")
            finales.append(tabla)
        else:
            ts.verificacion["consenso"] = "discrepancia"
            ts.verificacion["lineas_dims"] = [tv.n_filas, tv.n_columnas]
            if not ts.dudosa:
                ts.dudosa = True
                ts.motivo_dudosa = (f"sin consenso: slanet {ts.n_filas}x"
                                    f"{ts.n_columnas} vs líneas {tv.n_filas}x"
                                    f"{tv.n_columnas}")
            finales.append(ts)
    for i, ts in enumerate(tablas_slanet):
        if i not in usadas_slanet:
            ts.verificacion.setdefault("consenso", "solo_slanet")
            finales.append(ts)
    finales.sort(key=lambda t: (t.region[1], t.region[0]))
    return finales

"""Filtro de líneas por confianza y señales de calidad por página.

ADVERTENCIA de calibración (validación interna sobre escaneos reales, confirmada
con ground truth en fase 0): la confianza CTC CRUDA viene sobre-confiada —
en una fotocopia legible se midieron fechas mal leídas con 0.94 de confianza
('09/04/2025' → '08/04/2026') y en el corpus GT las líneas de confianza
≥ 0.97 solo son exactas ~2 de cada 3 veces. La MEDIA cruda de página esconde
ese modo de fallo: una página con 43 % de líneas flojas puede promediar
> 0.85. Por eso ``resumen_confianza`` expone, además de la media:

- ``n_conf_baja``/``prop_conf_baja`` (líneas bajo ``UMBRAL_CONF_BAJA``): la
  señal que un consumidor debe mirar antes de fiarse de números y fechas;
- ``confianza_calibrada_media`` (fase 0): la media tras el *temperature
  scaling* de ``post.calibracion`` — el número honesto de la página
  (~fracción esperada de líneas exactamente correctas). ``Linea.confianza``
  sigue siendo la cruda: contrato congelado.
"""

from legereocr.post.calibracion import calibrar
from legereocr.tipos import Linea, Pagina

# Una línea por debajo de esto se considera "floja" para la señal de calidad
# de página: no se descarta (eso es ``umbral`` de ``filtrar``), pero cuenta en
# ``prop_conf_baja``. 0.85 separa bien en los degradados medidos en validación.
UMBRAL_CONF_BAJA = 0.85


def filtrar(lineas: list[Linea], umbral: float) -> tuple[list[Linea], list[Linea]]:
    """Separa ``lineas`` en ``(buenas, dudosas)`` conservando el orden de entrada.

    Una línea es dudosa si su confianza es menor que ``umbral`` o si su texto,
    sin espacios en los bordes, queda vacío o es un único carácter no
    alfanumérico (ruido típico de detección: motas, plecas, bordes de tabla).
    ``isalnum`` es Unicode: "ñ", "á" o "5" sueltos cuentan como contenido y no
    se marcan por esta regla.

    No muta ni copia nada: las dudosas conservan el objeto ``Linea`` completo
    (caja, palabras, orden) para el re-OCR futuro.
    """
    buenas: list[Linea] = []
    dudosas: list[Linea] = []
    for linea in lineas:
        if _es_dudosa(linea, umbral):
            dudosas.append(linea)
        else:
            buenas.append(linea)
    return buenas, dudosas


def _es_dudosa(linea: Linea, umbral: float) -> bool:
    # not(>=) en vez de (<) para que una confianza NaN caiga en dudosas
    if not linea.confianza >= umbral:
        return True
    texto = linea.texto.strip()
    if not texto:
        return True
    return len(texto) == 1 and not texto.isalnum()


def resumen_confianza(lineas: list[Linea],
                      umbral_baja: float = UMBRAL_CONF_BAJA) -> dict:
    """Señal de calidad de página para el diagnóstico (la media SOLA engaña).

    Devuelve ``confianza_media`` (None sin líneas), ``confianza_calibrada_media``
    (la misma media tras ``calibracion.calibrar`` por línea — aproxima la
    fracción de líneas EXACTAMENTE correctas; None sin líneas), ``n_conf_baja``
    y ``prop_conf_baja`` (líneas con confianza < ``umbral_baja``; NaN cuenta
    como baja). En el caso medido en validación la página del certificado promediaba
    0.8566 con AMBAS fechas mal leídas: su ``prop_conf_baja`` de 0.43 sí
    delataba el riesgo. Claves planas y serializables (van al
    ``Pagina.diagnostico``).
    """
    confianzas = [linea.confianza for linea in lineas]
    if not confianzas:
        return {"confianza_media": None, "confianza_calibrada_media": None,
                "n_conf_baja": 0, "prop_conf_baja": 0.0}
    n_baja = sum(1 for c in confianzas if not c >= umbral_baja)
    return {
        "confianza_media": round(float(sum(confianzas)) / len(confianzas), 4),
        "confianza_calibrada_media": round(
            float(sum(calibrar(c) for c in confianzas)) / len(confianzas), 4),
        "n_conf_baja": n_baja,
        "prop_conf_baja": round(n_baja / len(confianzas), 4),
    }


def lineas_confiables(pagina: Pagina) -> list[Linea]:
    """Líneas de la página SIN las dudosas: la vista para salidas de texto plano.

    Política única de la librería (``Legere.texto`` y ``salidas.layout_texto``
    la comparten): las dudosas no se proyectan al texto — incrustar garabatos
    de margen dentro de un párrafo o contenido reordenado al final de la página
    es peor que omitirlos — pero siguen ÍNTEGRAS en ``Pagina.lineas``.

    Invariante del pipeline (api): las dudosas son las ÚLTIMAS
    ``diagnostico["n_dudosas"]`` líneas de la lista, con ``orden`` continuo.
    Sin esa clave (páginas construidas a mano, JSON ajeno) devuelve todo.
    """
    diagnostico = pagina.diagnostico or {}
    try:
        n_dudosas = int(diagnostico.get("n_dudosas", 0) or 0)
    except (TypeError, ValueError):
        n_dudosas = 0
    if 0 < n_dudosas <= len(pagina.lineas):
        return list(pagina.lineas[:-n_dudosas])
    return list(pagina.lineas)

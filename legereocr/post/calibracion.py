"""Calibración por temperatura de la confianza CTC (fase 0, jun 2026).

La confianza que entrega el reconocedor NO está calibrada: en la validación
interna una fotocopia con ambas fechas mal leídas promediaba 0.94, y en el corpus
GT de fase 0 las líneas con confianza ≥ 0.97 solo son exactamente correctas
~2 de cada 3 veces. Este módulo aplica *temperature scaling* de un parámetro
en el espacio logit::

    confianza_calibrada = sigmoide(logit(confianza) / TEMPERATURA)

de modo que el número publicado se acerque a P(la línea es EXACTAMENTE
correcta) — texto normalizado idéntico a su línea de ground truth.

Procedencia de la constante (reproducible con ``benchmark/fase0/sintetizar.py``,
corpus de semilla 42):

- Datos: 4 873 líneas de ``legere-default`` sobre el corpus GT fase 0
  (43 documentos × 4 niveles de degradación) CON pareja GT 1:1
  (``metricas.alinear_lineas``, umbral 0.5). Las líneas sin pareja (32 %) se
  excluyen del ajuste: son mayormente artefactos de segmentación del GT
  (rótulos cortos que la capa nativa funde con su valor), no errores de OCR,
  y con ellas dentro la relación confianza→acierto deja de ser monotónica y
  la temperatura degenera (T→∞).
- Ajuste: mínima NLL por sección áurea sobre ln T. Resultado **T = 5.504**.
- Efecto medido (10 bins): ECE 0.266 → 0.055, NLL 1.417 → 0.573,
  Brier 0.267 → 0.193. Robustez 2-fold por documento: T = 5.28 / 5.76 con
  ECE cruzados 0.056 / 0.048.

Límites documentados (por eso v0.2 expone SOLO la media de página):

1. La confianza CTC es media por carácter y no sabe de longitudes: una línea
   larga puede tener confianza altísima y aun así fallar en un carácter. La
   temperatura no corrige eso (es ciega a la longitud).
2. Ajustada sobre líneas emparejables con el GT; para alucinaciones puras
   (detección de ruido) la calibración es optimista.
3. Un solo dominio de corpus (documentos administrativos es-CO impresos).

Contrato v0.2: ``Linea.confianza`` NO cambia (sigue siendo la confianza cruda
del reconocedor — el contrato de tipos está congelado). Lo calibrado se
publica como ``Pagina.diagnostico["confianza_calibrada_media"]`` vía
``post.resumen_confianza``. La calibración completa por línea (con señales de
longitud y contexto) es una mejora posible, no implementada.
"""

import math

# Temperatura ajustada en fase 0 (ver procedencia en el docstring del módulo).
# T > 1 "enfría": comprime las confianzas hacia 0.5 — castiga la
# sobreconfianza de arriba (0.999 → ~0.84) y matiza el pesimismo de abajo.
TEMPERATURA = 5.504

# Clip del logit: confianzas 0.0/1.0 exactas no deben producir ±inf. Mismo
# epsilon usado en el ajuste (sintetizar.py) — cambiarlo movería el tope de
# la escala calibrada (con 1e-6, calibrar(1.0) ≈ 0.925).
_EPS = 1e-6


def calibrar(confianza: float, temperatura: float = TEMPERATURA) -> float:
    """Confianza calibrada en [0, 1]: ``sigmoide(logit(confianza) / T)``.

    Monótona (no reordena líneas), fija en 0.5 (logit 0) y NaN propaga NaN —
    el mismo comportamiento que ya tiene la media cruda de
    ``resumen_confianza`` ante una confianza NaN.
    """
    confianza = float(confianza)
    if math.isnan(confianza):
        return confianza
    p = min(max(confianza, _EPS), 1.0 - _EPS)
    logit = math.log(p / (1.0 - p))
    return 1.0 / (1.0 + math.exp(-logit / temperatura))

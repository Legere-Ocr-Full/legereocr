# Reescalado por altura de letra: medición del umbral (oct-2026)

**Pregunta.** El reescalado (`legereocr/pre/reescalado.py`) amplía la página cuando la letra de
cuerpo mide menos de `UMBRAL_ALTO_PX = 18` px. A 200 dpi eso alcanza a la mayoría de páginas
limpias (factor 1.37, limitado por el tope de lado de 3200 px). ¿Conviene bajar el umbral para
que solo actúe en escaneos de baja resolución?

**Respuesta.** No. Por debajo de 16 px se pierde la ganancia en escaneos degradados de 100-150
dpi, y en los limpios no se gana nada medible. El umbral se queda en 18.

## Método

- GT fase0: 43 bases, variantes `limpia` y `fuerte` (augraphy: tinta corrida, ruido de
  fotocopia, sombra, JPEG 58-75). Cada imagen de 300 dpi se reduce con INTER_AREA a 100, 120,
  150 y 200 dpi.
- Perfil `equilibrado` (detector `det_v6_tiny`). CER micro sobre el texto normalizado.
  Delta pareado con bootstrap por base (1000 remuestreos, semilla 42); «S» = el IC95 excluye 0.
- Configuraciones: apagado (`LEGERE_REESCALAR=0`), umbral 18 (actual), 15 y 13, las cuatro
  corridas de verdad. Los umbrales intermedios se simularon por imagen: con alto
  < T se toma la fila de u18, si no la de apagado. El factor no depende del umbral, así que la
  simulación reproduce las corridas reales u15/u13 (Δ ≤ 0.0006).
- Reproducir:
  `LEGERE_REESCALAR=0|1 python benchmark/resolucion/medir.py --perfil equilibrado --dpis 100,120,150,200 --variante limpia|fuerte [--umbral 15] --salida x.json`

## CER por dpi

| variante | dpi | apagado | u18 (actual) | u18 − apagado | u15 − u18 | u13 − u18 |
|---|---|---|---|---|---|---|
| limpia | 100 | 0.0708 | 0.0281 | −0.0427 S | +0.0000 | +0.0000 |
| limpia | 120 | 0.0414 | 0.0282 | −0.0132 S | +0.0000 | +0.0019 |
| limpia | 150 | 0.0279 | 0.0269 | −0.0010 | +0.0000 | −0.0001 |
| limpia | 200 | 0.0260 | 0.0268 | +0.0008 | −0.0003 | −0.0003 |
| fuerte | 100 | 0.2559 | 0.1426 | −0.1133 S | +0.0000 | +0.0084 S |
| fuerte | 120 | 0.1719 | 0.1260 | −0.0460 S | +0.0125 S | +0.0162 S |
| fuerte | 150 | 0.1622 | 0.1340 | −0.0282 S | +0.0051 | +0.0154 |
| fuerte | 200 | 0.1365 | 0.1253 | −0.0112 | +0.0039 | +0.0112 |

Tiempo por imagen (apagado → u18): limpia 200 dpi 1.41 → 1.58 s (+12 %); limpia 150 dpi
1.37 → 1.57 s; fuerte 150 dpi 1.75 → 2.12 s. Pico de RAM del proceso: 1.0-1.2 GB (limpia) y
1.4-1.6 GB (fuerte).

## Por altura de letra

Con la ganancia por franja de alto medido (px), el corte queda claro:

- **limpia:** la mejora se concentra en ≤ 12 px (−0.013 a −0.041 por franja). De 13 a 17 px,
  |Δ| ≤ 0.002: ampliar ni ayuda ni daña.
- **fuerte:** la mejora sigue hasta 16 px (−0.03 a −0.04 por franja en 14, 15 y 16 px) y
  desaparece en 17-18 px.

Los umbrales 16 y 17 son neutros frente a 18 (|Δ| ≤ 0.004, ninguno significativo) y ahorran
4-5 % de tiempo a 200 dpi. Es una diferencia de ruido sobre 43 bases y no justifica mover la
constante.

## Regla condicional (descartada)

Se probó «18 px solo si la página está degradada, si no 13». Las banderas del diagnóstico no
separan las variantes por la causa. `ruidosa` se enciende en 14 de 43 limpias a 100 dpi. La
única que separa la `fuerte` es `iluminacion_desigual` (39-40 de 43), pero marca la sombra
sintética. La ampliación ayuda con la tinta corrida y el ruido de fotocopia. Ajustar la regla
a esa bandera sería ajustarla al generador del corpus.

## Qué cambió

Nada de código. Se corrigieron las promesas de «imagen intacta» en `pre/reescalado.py`,
`pre/recetas.py` y `docs/CONFIGURACION.md`. Ahora dicen que a 300 dpi
la página sale intacta y que la letra menor de 18 px se amplía.

# Bandas de tablas: ¿qué ganancia mínima de filas? (20-oct-2026)

**Cubre:** OmniDocBench con 3 variantes medidas, 2 muestras nuevas de 5 bancos, reglas alternativas,
defecto, docs y tests, cell-F1 y suite rápida.

## Veredicto
**Defecto nuevo: `LEGERE_TABLAS_BANDAS_GANANCIA=5`** (las bandas reemplazan la lectura entera solo si añaden >= 5 filas).
`LEGERE_TABLAS_BANDAS` sigue activo por defecto, pero ya no acepta el 1 a 4 de filas de diferencia, que es donde
perdía. `GANANCIA=0` restaura el comportamiento anterior; `LEGERE_TABLAS_BANDAS=0` apaga todo.

## Cómo se midió
- Una pasada de OCR por tabla y dos lecturas (sin bandas / compuerta vigente): cualquier regla más estricta solo elige
  cuál de las dos se queda, así que las reglas se simulan sobre lo medido (`analizar_bandas2.py`). `G3` en OmniDocBench
  además se midió de verdad con `banco.py` + evaluador oficial y coincide con la simulación (+2.45 [0.00, +5.93]).
- IC95 pareado, bootstrap de 10 000 (semilla 60000); `*` = el IC no contiene 0. TEDS en puntos, diferencia contra
  «sin bandas». Datos nuevos: muestras de **tablas altas (>= 15 filas de verdad)** de los bancos C.1, ids distintos de
  todo lo visto antes. Muestra A = semilla 60000 (70 tablas por banco, 72 sintéticas); muestra B = semilla 61000
  (confirmación, mismo tamaño). Escaneo simulado usa semilla +1 para no repetir las tablas de PubTabNet.
- Reproducir: `muestras_altas_nuevas.py`, `generar_altas.py` (no publicado; con `LEGERE_SEMILLA_ALTAS`), `medir_bandas.py` (no publicado)
  (modo `region`; sintéticas en `pipeline`), `traza_bandas.py` (OmniDocBench), `analizar_bandas2.py`.

## 1. OmniDocBench (58 tablas; banco del +3.01)
| Variante | TEDS pareado vs sin bandas | Tablas que conserva de las 5 que cambian |
|---|---|---|
| G0 (vigente antes) | +3.01 [+0.46, +6.50]* | 5 de 5 |
| G3 | +2.45 [0.00, +5.93] | 3 (pierde 44 a 44 filas, +5.1, y 27 a 28, +26.8) |
| G5 | +2.45 (misma decisión que G3) | 3: 8 a 81, 33 a 44, 25 a 30 filas |
| sin bandas | 0 | 0 |
La ganancia de OmniDocBench viene sobre todo de 3 tablas con truncado real (+68, +52, +22); las otras dos (+27 y +5) eran
mejoras sin cambio apreciable de filas. Con G2 a G5 la decisión en este banco es la misma: OmniDocBench no distingue entre
ellas, ninguna regla entre G2 y G5 se puede elegir con él solo (anotado abajo).

## 2. Muestra A (semilla 60000), TEDS pareado vs sin bandas
| Regla | FinTabNet | PubTabNet | Escaneo sim. | TabRecSet | Sintéticas altas |
|---|---|---|---|---|---|
| G0 | -0.45 [-2.17, +1.44] | -0.26 [-1.64, +0.96] | -0.31 [-1.42, +0.66] | +0.49 [-0.56, +1.73] | +9.74 [+3.69, +16.72]* |
| G3 | **-1.14 [-2.41, -0.21]*** | +0.33 [-0.50, +1.19] | +0.22 [0.00, +0.65] | +0.13 [0.00, +0.39] | +9.76 [+3.69, +16.70]* |
| G5 | 0.00 | +0.20 [-0.55, +1.01] | +0.22 [0.00, +0.65] | 0.00 | +7.02 [+1.68, +13.39]* |
Todos los bancos juntos: G0 +1.89 [+0.49, +3.48]*, G3 +1.90 [+0.57, +3.46]*, G5 +1.52 [+0.44, +2.83]*.

## 3. Muestra B (semilla 61000, confirmación)
| Regla | FinTabNet | PubTabNet | Escaneo sim. | TabRecSet | Sintéticas altas |
|---|---|---|---|---|---|
| G0 | +0.36 [-0.30, +1.07] | -0.07 [-0.69, +0.64] | **-0.86 [-1.82, -0.10]*** | -0.05 [-0.26, +0.13] | +4.70 [+0.61, +9.91]* |
| G3 | 0.00 | +0.25 [0.00, +0.75] | 0.00 | 0.00 | +4.48 [+0.38, +9.60]* |
| G5 | 0.00 | +0.25 [0.00, +0.75] | 0.00 | 0.00 | +3.09 [0.00, +7.21] |
Todos juntos: G0 +0.84 [-0.03, +1.95], G3 +0.96 [+0.13, +2.04]*, G5 +0.68 [+0.05, +1.58]*.
Reserva de tablas cortas (<= 14 filas, 4 bancos × 60, semillas 40000): G3, G4 y G5 no cambian nada (0.00); G0 -0.15.

## 4. Reglas alternativas (exploradas; todas las tablas están en la simulación)
G1, G2, G4, G6, G8; «G3 o filas leídas < 0.7 renglones» (SLANet truncó); «celdas +25 %»; «G1 y mismas columnas».
- Las de umbral bajo (G1, G2, «trunca») heredan la pérdida de FinTabNet de la muestra A (-1.3, IC sin cero).
- «celdas +25 %» y «mismas columnas» son más débiles en sintéticas (+4.0 / +7.1) y en OmniDocBench (+2.45 / +0.46).
- G4 queda a -0.21 [-0.64, 0.00] en FinTabNet A; G6 y G8 ceden OmniDocBench (+1.55) y sintéticas (+1.75 en B).
- **Honestidad sobre la elección:** OmniDocBench empata G2 a G5, de modo que el umbral 5 se escogió mirando la muestra A
  (donde G3 perdía en FinTabNet). La muestra B, que no se miró al elegir, lo confirma: 0.00 de pérdida en los 4 bancos
  públicos y ganancia significativa agregada. G0 en cambio pierde de forma significativa en escaneo simulado de B, y
  (verificación anterior) en FinTabNet y escaneo: su perfil es inestable; G5 no.

## 5. Regla de decisión
G5: gana significativamente (sintéticas altas A; agregado A y B) y no pierde de forma significativa en ningún banco
(0.00 en FinTabNet, TabRecSet y escaneo de B; los IC de PubTabNet incluyen 0). Cede frente a G0: 2.7 puntos en sintéticas
A (7.0 contra 9.7) y 1.6 en B (3.1 contra 4.7), que son las tablas que ganaban con 1 a 4 filas; es el precio de no
perder en los bancos reales. G0 queda disponible con `LEGERE_TABLAS_BANDAS_GANANCIA=0`.

## 6. cell-F1 y costo
`benchmark/tablas/medir.py` con el defecto nuevo: global 0.9939, idéntico (esas tablas tienen menos de 22 renglones, no
disparan bandas). El costo no cambia: la compuerta decide después de leer por bandas; solo se descarta más a menudo.
Límite: los bancos públicos recortados no son páginas; el corpus real no se midió (sin verdad).

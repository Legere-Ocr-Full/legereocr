# Verificación independiente de las bandas por defecto — 20-oct-2026

Datos nuevos (semillas 40000+), pares con y sin bandas, bootstrap pareado de 4000 (IC95).
Código: `benchmark/verificacion/bandas/` (no publicado; `generar_altas.py`, `medir_bandas.py`, `real_bandas.py` (no publicados), `analizar.py`,
`simular_compuertas.py` (no publicado)). Una misma pasada de OCR por imagen; las bandas se apagan con `LEGERE_TABLAS_BANDAS=0`. Máquina
con carga: los tiempos son solo relativos.

## 1. Sintéticas altas (72 páginas, 20-80 filas, con/sin reglas, escaneo, vacías, fusionadas)
Dispara 5, acepta 5. TEDS pareado global +2.72 [-0.10, +6.92]; en las 5 aceptadas +39.2 [+0.5, +77.9]: 3 ganan
(dos con SLANet entera sin salida: 0 filas a 81 y 51, +98 y +87) y 2 pierden (-3.7, -4.7). 57 tablas de 22+ filas no
disparan porque SLANet las leyó completas. **Verificado: ayuda cuando SLANet trunca.**

## 2. Bancos C.1 recortados (región; TEDS)
| Banco | Tablas | Dispara/acepta | Pares, todas las tablas | Solo aceptadas |
|---|---|---|---|---|
| FinTabNet (>=15 filas) | 62 | 22/13 | **-1.90 [-3.27, -0.76]** | -9.06 [-13.3, -5.1], gana 1, pierde 12 |
| PubTabNet (>=15) | 84 | 27/27 | +0.07 [-0.65, +0.78] | +0.21, gana 8 pierde 9 |
| Escaneo simulado (>=15) | 84 | 31/26 | **-2.07 [-3.83, -0.58]** | -6.70 [-11.7, -1.8], gana 5 pierde 19 |
| TabRecSet (>=15) | 23 | 7/5 | +2.27 [-0.55, +6.46] | +10.4, gana 2 pierde 2 |
| Cuatro bancos, tablas cortas (<=14 filas, 60 c/u, reserva) | 240 | 9 | -0.15 [-0.35, +0.01] | 8 aceptadas, 4 pierden >=9 |
Total en altas: -0.12 [-1.04, +0.95] (nulo, con dos bancos significativamente peores). Falla típica: SLANet ya leyó
bien las filas (renglones inflados por celdas de varias líneas, razón 1.0) y las bandas suman o pierden 1-3 filas.
Además, 9 tablas pasan a `dudosa` por discrepancia filas/columnas geometría-estructura (2 el otro sentido).

## 3. Corpus real (65 pliegos, 5 páginas al azar de cada uno = 325 páginas, 245 tablas)
0 caídas. Dispara en 41 páginas, acepta en 37 (el consenso con líneas reales descarta casi todo: de 43 tablas finales
pareadas, solo 6 cambian). Cambios: 4 con más filas, 2 con menos; 672 celdas con bandas frente a 256 sin. Una tabla
pasa de 5 a 22 filas y de 20 a 36 columnas con 98 renglones (sospechosa); otra pierde 4 filas. `dudosa` sin bandas ->
con bandas 13 tablas, al revés 1. Sin verdad no se puede puntuar: queda como señal de riesgo, no de mejora.

## 4. cell-F1 y costo
`medir.py`: 0.9939 con y sin bandas (idéntico, menos de 22 renglones). Costo cuando dispara (extracción de tablas,
con carga): mediana +0.3 s por tabla en bancos; en corpus real la página con aceptación tarda ~2-5x en tablas.

## Veredicto: **PARCIAL. No confirmar como defecto tal cual; endurecer la compuerta.**
Las bandas ganan solo cuando SLANet truncó. Simulación sobre los datos medidos (sin re-correr), regla «las bandas
deben añadir >= 3 filas a la lectura entera»: sintéticas +2.57, FinTabNet 0.00, PubTabNet 0.00, escaneo +0.31,
TabRecSet +2.56, todos +0.83 [+0.13, +1.78] frente a -0.12 con la vigente; en la reserva de tablas cortas 0 disparos
aceptados. Se eligió mirando estos mismos datos: falta medirla en OmniDocBench (¿conserva las 4 tablas que dan el +3.01
del autor?). Se añadió `LEGERE_TABLAS_BANDAS_GANANCIA` (entero, defecto 0 = comportamiento vigente) con prueba.
**Pedido:** medir `LEGERE_TABLAS_BANDAS_GANANCIA=3` con `banco.py` y, si conserva la ganancia, hacerlo defecto.
Caso 82 filas -> 8 (+98 aquí) lo cubre; 41x11 (-11.7) tampoco pasa.

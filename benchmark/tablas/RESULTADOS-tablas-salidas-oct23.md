# Tablas y salidas (23-oct)

F1, F3, F4 e I quedan por defecto; F2 queda como opt-in medido. No hecho: validar F2 con un banco de escaneos
con reglas finas antes de encenderlo; el Word aun no enmarca la tabla que solo ve el nivel 3 sin reglas finas.

## Descomposicion y numeros

| Idea | Que hace | Numero | Veredicto |
|---|---|---|---|
| F1 ajuste al OCR | En discrepancia, gana la rejilla que ajusta mejor al texto (lineas enteras, sin filas/columnas fusionadas, pocas vacias). Una rejilla que cubre entera a otra tabla del otro motor (funde dos tablas) pierde | pagina de prueba: SLANet 0.86/0.99 contra lineas 0.19/0.26; OmniDocBench ajuste (15 tablas) TEDS 67.5 -> 76.8 (IC95 0 a +23.7, dos tablas +61 y +78, 0 perdidas); prueba (43 tablas) 67.2 = 67.2 | defecto (`LEGERE_TABLAS_AJUSTE=0` apaga) |
| F2 reglas finas | Black-hat suma las reglas grises (~180-195) que Otsu (170) pierde | pagina de prueba: lineas 15x4 y 7x4, consenso `ambos`; Omni prueba +0.88 (IC95 -0.13 a +2.34, n.s.); corpus real: 33 tablas cambian en pliegos (4 pasan a dudosa, 9 nuevas), una tabla pasa de 6x6 a 21x9, y 4 cabeceras pasan de 3x3 a 6x8 | opt-in `LEGERE_TABLAS_REGLAS_FINAS=1` |
| F3 grafico como tabla | Rejilla de 1 columna sobre region `chart`/`image` con texto en 2D se descarta en Excel/Word | la hoja 3x1 desaparece; Word sin el recuadro del grafico | defecto |
| F4 filas fusionadas | Se parte una fila si todas sus celdas con texto llevan k>=2 bandas alineadas; guardas: parrafo envuelto (linea >=0.7 del ancho con otra debajo) y simbolos (alfanumerico <0.6) | ticket 7x2 sin dudosa; Omni prueba 0 cambios tras las guardas (sin ellas -30.7/-7/-4 en 3 paginas) | defecto |
| I miles | `16,500` sin otra pista es 16500 en Campos de Excel; `0,500` y `1,5` siguen decimales | 16500, 13000, 16000 | defecto |

cell-F1 sintetico: 0.9939 identico en base, nuevo y con reglas finas.

## Corpus real (solo conteos; 43 tablas del piloto y 302 de pliegos)

| Politica | Tablas | Dudosas | Cambian | Dudosa si->no | no->si |
|---|---|---|---|---|---|
| A (sin F1 ni F4) pliegos | 302 | 83 | - | - | - |
| B (defecto) pliegos | 303 | 84 | 8 | 0 | 1 |
| C (B + reglas finas) pliegos | 309 | 82 | 32 | 3 | 4 |
| A piloto | 43 | 17 | - | - | - |
| B piloto | 43 | 17 | 3 | 0 | 0 |
| C piloto | 43 | 13 | 11 | 4 | 0 |

Mirado a mano (render de la pagina): la politica B cambio de 5x2 a 17x3 una tabla correcta, porque SLANet dibujaba una
sola tabla sobre dos; se corrigio con la guarda de rejilla fundida (con ella B vuelve a 5x2, dudosa). Con C una tabla
de 6x6 pasa a 21x9 y las cabeceras de membrete (logo + titulos) cambian de 3x3 a 6x8: sin evidencia de mejora, por eso
opt-in. Un formulario de hoja de vida (3x7 a 11x6) no se puede juzgar a ojo: ninguna de las dos rejillas es limpia.

## e2e (pagina de prueba y ticket), antes / defecto / reglas finas

- Excel: hojas de tabla 3x1 (grafico), 3x4, 2x4 -> 3x4, 2x4 -> 14x4, 7x4. Ticket: Campos 16.5 -> 16500.
- Word renderizado con LibreOffice y mirado: antes, recuadro vacio alrededor del grafico y ultima tabla sin rejilla;
  defecto, el recuadro desaparece; con reglas finas, ademas la ultima tabla sale con rejilla. Ticket sin cambio visible.

## Reproducir

```
python benchmark/tablas/medir.py
python benchmark/tablas/real_tabsal_ab.py --corpus --pliegos --salida out.json   # bajo benchmark/con_tope.py --gb 8
pytest -q tests/test_tablas_ajuste.py
```

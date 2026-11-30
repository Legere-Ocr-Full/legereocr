# Casillas: Legere (`casillas.py`) frente a PaddleOCR PP-OCRv5 y PP-StructureV3

Banco: `paddle_banco.py` (864 casillas sintéticas en 48 páginas PIL: dpi 150/300 x limpio/medio/fuerte, cuadradas y
redondas, estados vacía/x/visto/rellena/tachón; semilla fija). Paddle 3.7, engine onnxruntime, sin orientación ni
desdoblado; PP-StructureV3 con tablas/fórmulas/gráficos/sellos apagados. Una casilla es «leída» por Paddle si una línea
de su OCR cubre el centro de la casilla y empieza por un glifo (vacía: □ ☐ ○ 口…; marcada: ☑ ☒ ⊠ ⊗ ■ 区…).

| Motor (todo el banco) | casillas leídas | acc. vacía/marcada de las leídas | P marcada | R marcada | F1 marcada |
|---|---|---|---|---|---|
| Legere `detectar_casillas` | 0.987 | 1.000 | 1.000 | 0.987 | 0.993 |
| Paddle PP-OCRv5 (rec. de línea) | 0.068 | 0.983 | 0.960 | 0.036 | 0.069 |
| Paddle PP-StructureV3 (OCR interno) | 0.068 | 0.898 | 1.000 | 0.013 | 0.026 |

- El detector de Paddle deja la casilla FUERA de la línea de texto casi siempre: solo emite un glifo en el 7 % de
  los casos. Cuando lo emite, el glifo sí distingue (PP-OCRv5: □/☐/○ vacía; ☑/⊠/⊗ marcada), pero lo emite al azar
  respecto del estado: un ☑ aparece también sobre casillas vacías. PP-StructureV3 lee la X como «区» y mezcla □
  sobre casillas marcadas (6 de 15).
- No hay estado de casilla en ninguna API de Paddle: el recall de «marcada» sobre el banco es 0.036 / 0.013 frente a
  0.987 de Legere, y el motor no da tachado ni tipo de marca.
- Tiempo del OCR de Paddle sobre las 48 páginas: 125 s (OCR) y 246 s (StructureV3); `detectar_casillas` no usa modelo.
- Límites: banco sintético (el mismo del que se entrenó/ajustó `casillas.py`, así que el número de Legere es un techo
  optimista); la «O» inicial de una línea puede ser una casilla redonda vacía leída como letra, no se cuenta; el
  gap en tinta real (formularios escaneados) no está medido.
- Adopción: nada que adoptar de Paddle; la paridad con Paddle queda como «Legere, medido».

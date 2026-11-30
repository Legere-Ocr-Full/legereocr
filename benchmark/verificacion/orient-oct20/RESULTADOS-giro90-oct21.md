# Página Omni girada 90° (ítem 19) - 21-oct-2026

**Alcance: E0 (a-e), barrido, H2 (por región, sobre las tablas) y verificación de no-cambio. Veredicto: H2 por
defecto (`LEGERE_TABLAS_GIRO=0` lo apaga). H1 y H3 no aplican.**

## E0 sobre `scihub_j.1528` (página «Epilepsia», artículo de dos columnas con una tabla impresa de lado)
- (c) Página MIXTA: cuerpo y cabecera derechos; solo la tabla (columna izquierda, ~1/3 del ancho) está girada.
- (a) Clasificador de página: p(0,90,180,270) = 0.64 / 0.02 / 0.03 / 0.30. El argmax es 0°, la alternativa 270° (0.30 ≥ 0.15) se verifica.
- (b) La compuerta de masa la bloquea con razón correcta: masa de texto en línea 7 054 (girada 90) y 6 977
  (270) contra 33 778 a 0°, cociente 0.21 < 0.3. Girar la página entera dejaría el cuerpo de lado: H1 refutada.
- **Hallazgo clave: el 0.707 era una cifra vieja.** `cache_md_v3` es anterior a la compuerta: guardaba la página
  girada 270° entera (cuerpo de lado). Con el código vigente el texto da ED **0.0129** (Paddle 0.470, mismo evaluador).
  No había nada que ganar en texto. Las 65 líneas verticales ya se leen de pie (recorte tumbado + volteo verificado).
- Lo que sí falla es la TABLA: SLANet recibe el recorte de lado y devuelve 2x2 (una celda gigante): TEDS **0.024**
  (Paddle 0.404). El orden da 0.1 (Paddle 0.2).
- (e) Techo: recorte de la región girado a mano + Legere (12x12 celdas, 86 con texto): TEDS **0.696**, texto igual.
- Barrido de las 191 páginas Omni (cajas del detector a 800 px, alto/ancho ≥ 1.5): fracción vertical 0.47 aquí; la
  siguiente es 0.16 (cabeceras verticales de un cuadro derecho, no girado), luego ≤ 0.12. **Páginas parecidas: 1.**

## H2 implementada: `legereocr/tablas/lateral.py` + `Legere._girar_tablas_laterales`
Tras extraer las tablas, una región con ≥ 6 líneas verticales y ≥ 50 % de las suyas se recorta (EXACTO: con margen
de 1 % SLANet pasa de 12x12 a 2x2), se decide 90/270 con `decidir_orientacion` sobre el recorte (aquí 270, conf
directa 0.97 contra 0.29), se relee (`_ocr_nucleo`), se extrae con `extraer_en_region` y la geometría vuelve a la
página con el giro inverso exacto (probado con las 4 rotaciones). Sustituye a la original solo con más celdas con texto.

| Página | texto ED | orden | TEDS |
|---|---|---|---|
| Legere antes (código vigente) | 0.0129 | 0.1 | 0.024 |
| **Legere con H2** | 0.0129 | 0.1 | **0.664** |
| Techo (giro a mano) | 0.0129 | 0.1 | 0.696 |
| Paddle | 0.470 | 0.2 | 0.404 |

## No-cambio y costo
- Corrida fresca con `tablas=True`: Omni 191 y GT 172 (363 págs, 0 errores). Giros disparados: **1 (esta página)**; GT 0.
  Las demás páginas salen de la función antes de tocar nada (solo se miran las líneas): idénticas por construcción
  (hash del texto de cada una en `disparo.jsonl`, no hace falta compararlo con otra corrida).
- Costo en las 362 no disparadas: 0.05 s de 3 732 s en total (1.00001x, con carga). La página girada paga +3.0 s de 12.4 (relectura del recorte).
- Orientación: `decidir_orientacion` y `giro.py` NO se tocan: los bancos de 544 y 240 quedan idénticos por construcción.
- Suite `-m "not slow"`: 2498 passed, 20 skipped. Pruebas nuevas: `tests/test_tablas_lateral.py` (4).

## Límites
- Con margen de recorte distinto de 0 SLANet falla en esta tabla (fragilidad de SLANet, no del giro).
- Solo tablas con la región ya detectada; una región de texto (no tabla) girada no se trata (no hay caso en Omni).
- Texto/orden: ya estaban bien; el orden 0.1 no cambia.

## Reproducir
`python benchmark/verificacion/orient-oct20/giro90_barrido.py` y `giro90_disparo.py` (no publicados; variables en su cabecera);
ED/TEDS por página con `benchmark/markdown/medir.evaluar`.

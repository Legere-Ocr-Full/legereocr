# Orientación: Legere vs Paddle, cara a cara (18-oct-2026)

Bancos de `bancos.py` (semilla fija; (b)(c)(d) sintéticos con PIL, (a) = 12 ids x {limpia, media} x 4 giros del corpus GT, (e) = 13 casos reales sin girar).
Legere `equilibrado`; Paddle = PaddleOCR 3.7 con ONNX Runtime, PP-OCRv5 server det+rec, doc_ori + textline_ori ON, `PP_DET_LADO=1600:max` (sin eso la RAM revienta el tope de 8 GB). Reproducir: `bancos.py`, `correr_motor.py`, `resumen.py`.

## Paso 1. Cara a cara (n=96/16/18/16/13)

| Banco | Métrica | Paddle | Legere (antes) | Legere (rescate) |
|---|---|---|---|---|
| a páginas giradas | acierto 0/90/180/270 | 24/24 en cada giro | 24/24 en cada giro | igual |
| a | CER medio (0/90/180/270) | 0.058/0.057/0.063/0.050 | 0.030/0.029/0.028/0.033 | idéntico |
| b líneas a 180° | recall palabras girado / normal | 0.271 / 0.914 | 0.940 / 1.000 | **1.000 / 1.000** |
| c texto vertical en celda | recall vertical / horizontal | 0.861 / 0.524 | 0.976 / 0.982 | **0.994** / 0.982 |
| d mixtas | tabla / margen / sello | 0.870 / 0.750 / 0.562 | 0.997 / 1.0 / 1.0 | **1.0 / 1.0 / 1.0** |
| e 13 casos reales | páginas giradas / con línea volteada | 5/13 / 5/13 | 0/13 / 0/13 | 0/13 / 0/13 |
| ms/pág (a) | | ~4000 | ~4700 | ~5200 (ruido de carga; no medible aquí) |

El CER de (a) de Paddle mezcla orientación y el reconocedor v5 server (peor con tildes); el acierto de orientación de página es el mismo. Las diferencias de (b)(c)(d) vienen de la orientación de línea.

## Paso 2. Por qué gana cada uno

- Página: ambos usan el mismo PP-LCNet doc_ori (`inference.yml` resize_short 256, crop 224): empate. Legere añade candidato + verificación con el reconocedor (`motores/giro.py`); Paddle gira sin verificar (`paddlex/.../doc_preprocessor/pipeline.py:171-176`) y falla en recortes pequeños (2 de 13 casos reales girados 180 por error, texto mal leído).
- Línea: Paddle aplica textline_ori x1_0 a TODOS los recortes (`ocr/pipeline.py:431-442`), sin umbral ni verificación, con el recorte aplastado a 160x80 (`inference.yml` ResizeImage size [160, 80]: pierde la proporción). Resultado: no detecta líneas largas boca abajo (b: 0.27) y voltea mal celdas cortas (c horizontal 0.52, 5/13 falsas alarmas en reales). Legere: ch_PP-LCNet_x0_25 con proporción conservada y pad (`motores/orientacion.py preparar_linea`), solo recortes con ratio >= 2, umbral 0.9, y el giro solo se acepta si el CTC lo confirma por `MARGEN_VOLTEO` (`api.py` `_aplicar_volteo_verificado`). Ambos tumban la línea vertical igual (`rot90` si alto >= 1.5 ancho: `reconocimiento.py recortar_caja`, `crop_image_regions.py:207`).
- Lo único propio de Paddle sin equivalente nuestro: orientación POR REGIÓN de tabla con doc_ori sobre el recorte (`table_recognition/pipeline_v2.py:1316-1330`, solo en su pipeline de tablas).

## Paso 3 y 4. Punto de partida y techo

Nada que portar de Paddle en línea (su variante pierde en todo). Brecha de Legere: líneas giradas que textline_ori no propone (p180 0.77-0.89 o recorte corto): 3 de 99 a voltear en (b)(c), pero en la página real eran 1-3 líneas por página. Idea medida: **rescate** (`LEGERE_ORI_RESCATE`): líneas con lectura directa < 0.6 y ratio >= 1.2 que textline_ori no propuso se leen también volteadas y se aceptan si la volteada saca >= 0.85 y margen 0.05. Las ideas «probar ambos sentidos en verticales» y «clasificar por región» quedan cubiertas por esto (el rot90 deja una vertical antihoraria boca abajo, que es justo una línea floja de 180°); la geometría sin red no se probó (el rescate ya usa el CTC como árbitro).

## Paso 5. Adopción (compuerta 18-oct, rescate ON vs OFF)

- CER GT 172: 0.04768 en ambos (limpia .026, leve .0271, media .0264, fuerte .1112); 0 de 172 textos distintos.
- XFUND 150: 0 de 150 textos distintos (F1 y CER libre idénticos).
- 13 casos: 0 páginas giradas, 0 líneas volteadas.
- Ganancia: b +6 pts, c vertical +1.8, d tabla +0.3, todo en sintéticos; costo: solo se paga en líneas flojas (no medible en los bancos reales). Adoptado, con kill-switch `LEGERE_ORI_RESCATE=0`.
- Pendiente: la ganancia sobre documentos reales con celdas giradas no está probada (no hay corpus); `giro_celda` conserva 2/3 celdas verticales (una celda de 2 letras).

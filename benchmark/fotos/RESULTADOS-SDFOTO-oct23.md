# Carta fotografiada sobre tela oscura (SmartDoc-QA): ruta de tickets por error y foto no segmentada (23-oct-2026)

Alcance: H1, H2, H3, H4. Sin medir: el efecto de H3 sobre los tickets de CORD/WildReceipt (53 imágenes cambian de bandera) antes de proponerla por defecto.

## Reproducir
- Rasgos de la compuerta en la versión actual (orientación y carga como la API): `benchmark/recibos/compuerta_rasgos.py --giro-verificado --lados 800`.
- Variantes por entorno: `benchmark/fotos/medir_variantes_env.py` y `benchmark/fotos/puntuar_variantes.py` (CER, delta pareado, IC95 bootstrap de imágenes).

## H1: la medición de falsos positivos era anterior a `giro-lateral` (CONFIRMADA)
Rasgos con la orientación de la API sobre 440 páginas de no-tickets + SmartDoc/UVDoc: GT 172: 0 disparos; XFUND 150: 0; Omni 50: 0; 13 casos: 0; UVDoc 25: 0; **SmartDoc 30: 1** (la carta a 270°: cajas 23, cortas 0.83, derecha 0.60, cobertura 0.16, alto/ancho 1.33). Con solo el clasificador de giro (como la medición vieja) la misma carta queda apaisada y no dispara. Recall de tickets en HEAD, igual que antes: CORD 224/300, WildReceipt 27/472.

## H2: la geometría no separa; sí el contenido (ADOPTADO por defecto)
Ningún rasgo de las cajas separa esa carta de los tickets que disparan (n = 251): `derecha` 0.60 (umbral 0.55), `centro_x` 0.41 (0.40), bloque alto/ancho 1.26 (tickets 0.4-2.3), altura de letra relativa 0.029 (un ticket de WildReceipt 0.031). Un umbral hecho con un solo caso sería sobreajuste. Lo que sí los separa es el contenido: la lectura directa de los 251 tickets trae >= 1 importe en 248 (los 3 sin importes son de CORD); la de la carta, 0.
Cambio: tras la lectura directa, `recibo_auto.confirma_ticket` exige >= 1 importe; si no, descarta y la página sigue su camino normal (con copias del diagnóstico y `base`, porque el hijo marca `pre_desactivado`). `LEGERE_RECIBO_CONFIRMAR=0` lo apaga.
- 251 disparos de CORD/WildReceipt: 248 textos idénticos bit a bit, 3 vuelven al camino normal (1.2 %); no había páginas no-ticket que disparen salvo la carta.
- SmartDoc 30 (CER, n = 30): defecto anterior 0.1526; con confirmación 0.1477, delta -0.0050 [-0.0149, +0.0000] (la ganancia es UNA imagen: la carta, 0.178 -> 0.029; las otras 29 idénticas). Costo: solo el de leer dos veces la página que se descarta (la carta).

## H3: fondo oscuro saturado (OPT-IN `LEGERE_FOTO_FONDO_COLOR=1`)
Raíz: anillo con mediana 35-45 (< 45) = «marco de escáner». Saturación HSV mediana del anillo: marcos de escáner (GT, 9 de 9) = 0; tela roja de SmartDoc (8 de 8) = 228-234; CORD/WildReceipt oscuros 0-255 (continuo). Con el umbral 100: fotos detectadas SmartDoc 22 -> 30 de 30; GT 6 -> 6; XFUND, Omni, 13 casos, UVDoc sin cambio (0 fotos falsas); WildReceipt 212 -> 247, CORD 68->75, 54->61, 60->64 (53 tickets cambian).
CER SmartDoc n = 30 contra el defecto anterior: +0.0004 [-0.0005, +0.0016] (1 mejor / 5 peor, no significativo); con la confirmación de H2: delta contra solo-H2 +0.0010 (la carta 0.029 -> 0.047). Mediana de s/pág 3.7 -> 5.4 (con carga). **El CER no mejora**, pero los paneles (`sdfoto_vis`, ver informe) muestran que el transcrito y el Word salen claramente mejores: hoja recortada y enderezada, letra del tamaño correcto, logos como imagen, sin marcas sueltas, página completa. No cumple la regla de defecto (mejora significativa) por la métrica; queda opt-in y se recomienda al equipo mirar los paneles.

## H4: `escala_carga` en letra chica (REFUTADA)
SmartDoc n = 30, referencia = defecto (tope 3200 px): sin tope (`LEGERE_MAX_LADO_IMG=0`) CER +0.127 [+0.027, +0.255] (peor, 19 peor / 6 mejor) y pico de RAM 7.96 GB (rozó el tope de 8); tope 4000: -0.0020 [-0.0065, +0.0015]. No reducir la carga no ayuda.

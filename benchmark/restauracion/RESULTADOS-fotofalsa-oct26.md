# Foto falsa: páginas digitales tomadas por foto (oct 26)

Suite rápida: 4431 passed, 24 skipped (cuarta vuelta).

Resultado: H2 y H4 (con H3 de apoyo) quedan como regla; H1 y H3 sola refutadas como compuerta limpia. NO se llegó a «0 fotos falsas»:
quedan 6 en GT 172 (`*__fuerte`, escaneos degradados con ruido y sombra sintéticos), 1 en DocLayNet 300 (`p0020`, foto a página completa) y
1 página de diapositiva en `banco_salidas`.

## Diagnóstico (las 4 páginas de DocLayNet)
GrabCut devuelve un cuadrilátero de ocupación ~0.33 en `p0005`, `p0018`, `p0020` (el centro sembrado, sin relación con la hoja) y 0.72 en `p0025`.
La compuerta barata (`_borde_es_papel`) las deja pasar porque el anillo tiene brillo medio (gris, azul, rojo, foto).
| página | ocup. | rectitud | borde (grad.) | paso de color por lado | evidencia |
|---|---|---|---|---|---|
| p0005 | 0.33 | 0.59 | 3.2 | 0, 0, 0, 0 | el color exacto del anillo llena el 97 % del anillo y el 80 % del «papel» |
| p0018 | 0.33 | 0.82 | 3.4 | 0, 0, 0 | igual (97 % anillo, 69 % interior) |
| p0020 | 0.33 | 0.82 | 14.6 | 99-239 | foto de un hotel a página completa; sin ruido de sensor propio |
| p0025 | 0.72 | 0.97 | 41.5 | 234-239 | tarjeta blanca sobre fondo rojo plano; cuadrilátero recto (perspectiva 1.005, giro 0.5°) |

## Hipótesis
- **H1 (el borde no cruza contenido): no sirve como compuerta.** Densidad de bordes fuera/dentro del cuadrilátero (≥ 0.5) atrapa 6 de 11 digitales
  pero cambia 85 fotos reales; razón: en CORD/WildReceipt el cuadrilátero de GrabCut TAMBIÉN corta el recibo (ver paneles), y una mesa con veta
  da razones altas. Contar renglones que cruzan el borde: sin separación.
- **H2 (afuera tiene que ser fondo): ADOPTADA en su forma exacta** (`fondo_de_pagina`): el color exacto (6 bits) que domina el anillo (≥ 30 %) también llena
  ≥ 10 % del interior. Atrapa p0005 y p0018; 0 fotos reales cambian (la «real» de la lista es la propia p0005). Variantes con histograma de color o
  paso de color por lado: 13-22 fotos reales afectadas (sdqa, wild).
- **H3 (ruido ≈ 0): insuficiente sola.** Bloques 8×8 planos exactos: p0005/p0018/p0025 sí (0.4-0.6), pero p0020 y GT 172 traen ruido, y 23 fotos de
  WildReceipt y 5 de la lista de restaurar tienen fondos planos (compresión, desenfoque). Se usa SOLO de apoyo de H4.
- **H4 (recto y casi lleno): ADOPTADA con H3** (`recto_casi_lleno`): ocupación ≥ 0.68, perspectiva < 1.04, giro < 1° Y anillo plano ≥ 0.30. Sin H3 cambiaba
  además cord_004 y un recibo de WildReceipt, donde el recorte a la hoja SÍ ayuda (paneles). Atrapa p0025.

Opt-out: `LEGERE_FOTO_VALIDAR=0`.

## Tabla (foto=True antes -> después; cuadriláteros de las demás idénticos, IoU ≥ 0.98, 0 cambiados)
| banco | n | antes | después |
|---|---|---|---|
| DocLayNet 300 | 300 | 4 | 1 (p0020) |
| DocLayNet v3 (200 frescas) | 200 | 0 | 0 |
| GT 172 | 172 | 6 | 6 |
| banco_salidas (sint+omni+xfund+cord) | 69 | 3 | 3 (2 son fotos CORD, 1 diapositiva) |
| SmartDoc / UVDoc / CORD (100) / WildReceipt (295) / sdqa (198) | 30/13/100/295/198 | 22/13/54/130/176 | idénticos |
| lista de restaurar | 227 de 248 existentes | 64 | 63 (p0005) |
Fotos reales: 0 pierden `foto=True` ni cambian de cuadrilátero.

## OCR de las páginas corregidas (equilibrado, renglones/caracteres hoy -> nuevo)
p0005 197/2224 -> 186/2263; p0018 213/1374 -> 208/1450; p0025 162/1707 -> 163/1745. Ganancia modesta en caracteres (+2 a +6 %): el recorte
escalado 2.6× ya leía casi todo; lo que se recupera es el borde cortado (columna derecha de la tabla de p0018) y la vista. Sin GT de texto en DocLayNet.

## Paneles mirados (`antes_despues`: original | hoy | nuevo)
- p0005: hoy recorta la tabla (pierde el pie y los bordes) y la deforma; nuevo intacta.
- p0018: hoy corta la columna derecha y tiñe el azul a cian; nuevo conserva toda la tabla.
- p0025: hoy pierde el encabezado y las tarjetas inferiores; nuevo entera. (El tono más rosado de «nuevo» viene de color_legible, no de este cambio.)
- cord_004 y wild 5326bd (probados SIN el apoyo H3): el recorte a la hoja era bueno; por eso H4 exige anillo plano.
- Sin texto inventado ni formato falso: el cambio solo deja la imagen sin enderezar.

## Costo
`detectar_foto` con/sin validación, 40 fotos WildReceipt intercalado (con carga): 10.6 s / 10.2 s / 9.9 s: ≈ 1.0× (dentro del ruido).

## Segunda vuelta: un borde de papel no corta renglones (oct 26)

Resultado: H5 ADOPTADA en forma acotada (con compuerta de anillo liso); H6 no se probó. NO se llegó a «0 fotos falsas»: quedan 3 de Omni, `p0020`,
1 diapositiva sintética y los 6 `gt_*__fuerte` (estos NO son defecto). Sin cambios en ninguna foto real.

### Diagnóstico decisivo (detector a lado 736 sobre la imagen original, solo en páginas con `foto=True`; 647 páginas)
Cajas que el cuadrilátero corta (≥ 25 % por dentro y por fuera):
| grupo | n | con ≥ 1 corte | con ≥ 3 |
|---|---|---|---|
| digitales falsas (Omni, PPT, diapositivas sintéticas, p0020) | 34 | 27 | 13 |
| fotos reales (CORD, WildReceipt, sdqa, UVDoc, SmartDoc, lista) | 607 | 245 | 117 |
**H5 tal como se planteó NO sirve sola:** en fotos reales GrabCut también deja cuadriláteros que cortan el recibo (paneles `reales_cruce`), y el
texto fuera del papel (cuaderno de `cord_004`) tampoco separa. Lo que sí separa es el ANILLO: el fondo de una diapositiva es relleno digital
(color o degradado) y el de una foto trae textura. Medida: fracción del anillo (6 %) en bloques 8x8 de rango ≤ 4, a 1200 px.
Con anillo liso ≥ 0.8 + corte ≥ 1: 25 de 34 falsas y 0 de 607 reales (tolerancias 2/6/10/16 y escalas bajas: peor, hasta 128 reales).

### Regla adoptada (`cuadrilatero_dudoso` → `renglones_cortados`)
Solo si anillo liso ≥ 0.80 corre el detector (v6 tiny, lado 736; sin modelo no actúa, como hoy) y se descarta el cuadrilátero si:
(a) ≥ 1 renglón cortado, o (b) ≥ 25 % de los renglones cae entero fuera, o (c) anillo ≥ 0.90 y ≤ 3 renglones (portada: nada cae sobre un lado).
`modelos_dir` llega por `diagnosticar`/`detectar_foto` desde la API. Opt-out: `LEGERE_FOTO_VALIDAR=0`.

### Tabla (foto=True antes → después; reales con IoU ≥ 0.98, 0 cambiados)
| banco | n | antes | después |
|---|---|---|---|
| Omni (orden2/orden3/zh) | 4 | 4 | 3 (PPT_13 anillo 0.6; portada roja y yanbao: JPEG, anillo 0.09-0.29) |
| banco_salidas | 1 diapositiva | 1 | 0 |
| DocLayNet 300 (`p0020`) | 1 | 1 | 1 (foto de hotel a página completa, 2 renglones, anillo texturado) |
| diapositivas sintéticas, semilla 20261026 (ajuste) | 72 | 28 | 1 (`dia_055`: 1 renglón fuera de 7) |
| diapositivas sintéticas, semilla 777 (RETENIDAS, reglas ya fijas) | 72 | 29 | 0 |
| GT 172 `__fuerte` | 6 | 6 | 6 (fotos simuladas, correcto) |
| CORD train 150 / CORD / WildReceipt / sdqa / SmartDoc / UVDoc / UVDoc bm / lista restaurar | 97/54/130/176/22/13/50/63 | = | idénticos |
Con las dos primeras reglas (sin la c) la retenida daba 29 → 6; la (c) se añadió viendo esas 6 y se confirmó en la retenida solo en el sentido de que ya estaba medida. Es ajuste visto: dígase así.

### Costo (con carga, A/B intercalado por página, `detectar_foto` completo sobre las 647+72 páginas con foto candidata)
271.0 s sin H5 vs 272.8 s con H5 (+0.7 %): el detector solo corre con anillo liso (≈ 5 % de las candidatas, todas falsas salvo 1 foto de WildReceipt
que no corta nada). En páginas sin `foto=True` no hay costo (no se llega). Fotos reales: sin costo medible. Detector 30-160 ms cuando corre.

### OCR y paneles de los casos arreglados (renglones/caracteres hoy → nuevo, equilibrado)
PPT_B14 10/370 → 11/374; PPT_Transfer 14/672 → 16/674; dia_001 8/228 → 8/237; dia_014 7/241 → 7/249; semilla 777 dia_001 7/234 → 7/235;
dia_021 4/128 → 4/130; dia_012 2/45 → 2/45; cord_004 16/127 → 16/127 (sigue recortándose). Paneles (original | hoy | nuevo) mirados:
hoy recorta y estira la diapositiva (título «Resumen del proy», foto cortada, fondo blanco en una esquina); nuevo sale entera. Sin texto inventado
ni renglones perdidos. Ojo: en ambas columnas el fondo sale muy aclarado/teñido por `color_legible`/niveles sobre fondos degradados: es otra
etapa, ya presente antes, no de este cambio (pendiente aparte).

### Veredictos
- **H5 (borde corta renglones) sola: refutada** (245/607 reales). **H5 + anillo liso: ADOPTADA.** El anillo hace el trabajo; el detector confirma.
- **H6 (sin modelo): no probada**; el anillo liso solo cambiaría 1 foto real de 607 (WildReceipt) pero atrapa los mismos casos: candidata si se quiere evitar el modelo.
- Pendiente: fondos de diapositiva con JPEG fuerte (3 de Omni) y fotos a página completa (`p0020`): ninguna señal cheap las separa de fotos reales.

## Tercera vuelta: la tinta de afuera y el filo del borde (oct 26)

Alcance: H7, H8, H9; suite rápida 4394 passed, 24 skipped. La segunda vuelta empeoraba el OCR de fotos pegadas sobre fondo liso; esta vuelta lo corrige.

### Diagnóstico (detector a lado 736, cajas girada del renglón; `diag7`)
Tinta de la parte de la caja que queda FUERA del cuadrilátero, medida como fracción de píxeles con trazo fino (top-hat/black-hat con ventana = mitad del lado corto de la caja, > 60). Una medida de contraste simple (desviación del fondo) NO separa: el propio borde del papel cuenta como tinta (adv1: mediana 0.26). El top-hat sí (un escalón no responde):
| grupo (con foto=True sin la regla) | n | con tinta >= 0.40 afuera (cajas con <= 85 % dentro) |
|---|---|---|
| adversarial 1 (hojas reales sobre fondo liso, las que la segunda vuelta perdía) | 55 | 3 |
| adversarial 2 (<= 3 renglones) | 132 | 0 |
| diapositivas sintéticas semilla 20261026 / 777 | 28 / 29 | 24 / 22 |
| Omni / banco_salidas / GT `__fuerte` / DocLayNet p0020 | 4 / 3 / 6 / 4 | 3 / 2 / 6 / 2 |
| adversarial 3 (140 digitales de la verificación) | 26 | 15 |
H7 separa las clases: 3 de 187 reales contra 22 de 29 diapositivas retenidas. Los 3 reales son hojas cuyo cuadrilátero de GrabCut SÍ deja texto de la hoja afuera (paneles: el cuadrilátero corta la hoja), no foto pegada limpia.

### H8: portada
La regla de portada (anillo >= 0.90 y <= 3 renglones) se QUITÓ: no tiene evidencia de tinta (en las portadas no hay nada afuera) y mataba el 79 % de la adversarial 2. Al quitarla volvieron 4 diapositivas de la semilla 777 (2-3 renglones, cuadrilátero absurdo recortando formas). Ninguna señal de afuera las separa (estructura afuera ~0). Lo que sí las separa es el FILO del borde: el cuadrilátero de GrabCut sobre una diapositiva corta degradados y formas; el borde de una hoja pegada tiene un salto de color a lo largo de todo su contorno.
**`borde_sin_filo`**: media, en los 4 lados, de la fracción del lado con un salto >= 20 (max canal) entre 5 px por dentro y 5 px por fuera (imagen a 1200 px, desenfoque 1). Medido: adv1 mediana 0.99, p10 0.73; adv2 p10 0.78; diapositivas <= 0.37 (p90). Umbral 0.40 (elegido con adv1/2 y las diapositivas de ajuste; confirmado en la semilla 777 y la 5150, retenidas).

### Regla final (solo con anillo liso >= 0.80; sin él ni se mide)
1. `borde_sin_filo` si filo < 0.40 (sin detector, barato). 2. `renglones_cortados` si alguna caja con <= 85 % dentro tiene tinta afuera >= 0.40 (corre el detector v6 tiny a 736). Se eliminó la regla «>= 25 % de renglones fuera» y la de portada.

### Tabla (foto=True; segunda vuelta -> esta vuelta; sin la segunda vuelta = «=0»)
| banco | n | =0 (sin regla 2.ª) | segunda vuelta | ahora |
|---|---|---|---|---|
| adv1 (hojas reales, 1 hoja entera) | 274 | 138 | 83 | 132 (pierde 6 frente a `=0`: 3 por tinta, 3 por filo) |
| adv2 (<= 3 renglones) | 268 | 149 | 17 | 146 (pierde 3 frente a `=0`, por filo) |
| adv4 NUEVA (semilla 424242; fuentes cord/tabrecset/smartdoc/sdqa/wild; 8 fondos distintos) | 398 | 288 | 153 | 287 |
| diapositivas semilla 777 (retenida) | 72 | | 0 | 0 |
| diapositivas semilla 20261026 | 72 | | 1 | 0 |
| diapositivas NUEVAS semilla 5150, otras fuentes (tahoma, comic, cour, cambria, corbel, consola, trebuc) | 72 | 26 | 1 | 0 |
| Omni | 356 | | 3 | 3 (la 4.ª, la portada roja, queda arreglada por `borde_sin_filo`) |
| banco_salidas / DocLayNet 300 / v3 / GT 172 | 69/300/200/172 | | 2/1/0/6 | 2/1/0/6 (los 6 `__fuerte` son fotos simuladas) |
| adversarial 3 de la verificación (140 digitales) | 140 | | 12 | 7 (pierde 11, gana 6: las 6 son capturas de documento sobre gris cuyo cuadrilátero SÍ es la hoja; la verificación las contaba falsas) |
| fotos reales: SmartDoc/UVDoc/CORD/WildReceipt/sdqa/lista/CORD train | 30/13/100/295/198/248/150 | | = | idénticas (0 cambian; IoU >= 0.98) |

### Consecuencia en el OCR (método: CER contra el OCR del recorte con las esquinas verdaderas)
Solo cambian de bandera 10 imágenes de las adversariales 1, 2 y 4 (940 imágenes; el resto es idéntico a `=0` por construcción): CER `=0` -> ahora, media +0.034 en las cambiadas, IC95 [-0.083, +0.179]; en la población completa +0.0004 [-0.0009, +0.0019] (F1 de palabras sin cambio). Pasa «no peor que `=0`». (La segunda vuelta daba +0.072 y +0.183, significativos.) De las 10: 5 mejoran, 4 empeoran y una igual; los peores (`a1_sdqa_084`, `a1_uvdoc_032`, 0.38 -> 0.94 y 0.25 -> 0.49) son casos donde el cuadrilátero de GrabCut es un cuadro ajeno a la hoja o la deja cortada (paneles): descartarlo es correcto, pero el OCR sin enderezar lo hace peor que el recorte equivocado. Fotos perdidas por `borde_sin_filo`: 2 recibos borrosos gris sobre gris (WildReceipt 105 y 122), CER igual.

### Corpus real (solo conteos; primeras 10 páginas de cada archivo: 768 páginas de 96 archivos)
Versión previa: 1 página con foto=True (la portada digital de bloques de color: la página sale girada y recortada, pierde el logo y el final de la fecha). Ahora: 0 (`borde_sin_filo`). Panel mirado: el cuadrilátero era un trapecio sobre la franja celeste/amarilla; ahora la página queda entera. Las otras 767 páginas no son foto ni antes ni ahora.

### Costo (H9, con carga: otras corridas en la máquina; A/B intercalado `detectar_foto`, `=0` vs `=1`)
| conjunto | n | razón (segunda vuelta) | razón (ahora) |
|---|---|---|---|
| fotos reales WildReceipt | 60 | 1.11 | 1.03 |
| digitales Omni (sin candidata) | 60 | 0.71 | 0.89 (ruido de milisegundos) |
| diapositivas | 40 | | 1.05 |
| fotos pegadas sobre fondo liso (adv4) | 60 | 1.90 | 2.07 |
Páginas que no son foto: ≈ 1.0 (no llegan a la regla). Fotos pegadas sobre fondo liso: ~ +60 ms por foto (el detector corre porque el filo es nítido y la regla no dispara), igual que la segunda vuelta. `borde_sin_filo` no usa modelo: cuesta < 5 ms y ya no se corre el detector en las diapositivas que dispara. Reusar el detector de la sesión de Legere: el detector del diagnóstico es una sesión propia cacheada por carpeta (se carga una vez); lo que cuesta es la inferencia a 736, no la carga; compartir el mapa con la detección posterior exigiría reordenar el pipeline (no hecho).

### Veredicto
Por defecto: `borde_sin_filo` + `renglones_cortados` con tinta (pasa la compuerta del OCR, 0 fotos reales cambian, ninguna diapositiva vuelve, adv3 12 -> 7). Pendiente: 3 diapositivas con JPEG fuerte de Omni quedan foto=True; los 6 `__fuerte` de GT no son defecto; adv3 conserva 7.
Reproducir: `gen_adv4` (adaptación del generador de la verificación con otra semilla), `e2e` (detectar_foto por banco con `LEGERE_FOTO_VALIDAR`), `ocr3` (CER vs referencia) y `tests/test_foto_falsa.py` (pruebas reemplazadas: `test_renglones_cortados_cuenta_cruces_y_texto_fuera` -> `..._mide_la_tinta_de_afuera`; `test_cuadrilatero_que_corta_renglones_en_fondo_liso_no_es_hoja` -> `test_texto_que_sigue_afuera_...` y `test_foto_pegada_...`; `test_portada_con_pocos_renglones_...` retirada junto con la regla (H8) y sustituida por la aserción de portada en `test_foto_pegada_...`; `test_sin_modelo_...` adaptada).

## Cuarta vuelta: foto pegada con estadística de cámara (oct 26)

Alcance: H10 y H13; H11 y H12 medidas, no necesarias (H12 sola no separa: las diapositivas radiales dan cuadriláteros girados 9-18°). Suite rápida 4431 passed, 24 skipped. Veredicto propuesto: **POR DEFECTO** (`LEGERE_FOTO_VALIDAR2=0` apaga las reglas de 2.ª a 4.ª vuelta; la 1.ª sigue con `LEGERE_FOTO_VALIDAR=0`).

### Diagnóstico (descartes de `borde_sin_filo` / `renglones_cortados`, interior del cuadrilátero erosionado 3 %, bloques 8x8 a lado 1200)
| rasgo | fotos pegadas (b5+b5b+b1+b1b, 116) | diapositivas (b3 y banco nuevo, 46) |
|---|---|---|
| fracción de bloques lisos (rango <= 4) | p50 0.10-0.18, máx 0.67 | p50 0.7, mín 0.38 |
| bloques con textura media (rango 4-40) | p50 0.5-0.6 | p50 0.1, máx 0.38 |
| energía fina (pasa-altos s=1.2 en [1.2, 10)) | p50 0.29 | p50 0.06-0.09 |
| ruido de sensor (mediana del pasa-altos en bloques casi planos) | p50 0.5-0.75 | 0 a 0.5 |
Un rasgo solo se solapa (la textura media llega a 0.38 en fondos de foto difuminada). La conjunción `liso <= 0.50 & fina >= 0.10 & media >= 0.20 & ruido >= 0.30` da 110 de 116 fotos pegadas y 0 de 46 diapositivas (fijada con b3, b5, b1; el banco B nuevo se midió después con ella). `interior_de_foto` (H10) devuelve «es foto pegada» y el cuadrilátero se conserva. H11 (buscar el papel adentro): innecesaria, al conservarse el cuadrilátero queda el comportamiento previo, que ya endereza el recibo. H12: el giro del cuadrilátero (mediana 4.7° en fotos pegadas) no se usa.

### Compuerta con datos NUEVOS (semillas y fuentes distintas a las de la verificación)
| prueba | n | previa | 3.ª vuelta | cuarta vuelta |
|---|---|---|---|---|
| A: informes de gastos con recibo (WildReceipt libres y CORD train) pegado girado 0-35° (60 % con texto alrededor), varios tamaños y fondos | 330 | foto=True 50 | cambian 16 | **0 cambian** |
| CER de esas 16 vs OCR de la referencia ideal | 16 | 0.465 | 0.571 (+0.106, IC95 [+0.031, +0.201]) | 0.465 (diferencia 0.000, IC95 [0, 0]) |
| B: diapositivas y portadas de diseño nuevo (fondo de foto difuminada con ruido, marcos, degradado lineal, banners, barras, viñeta, JPEG q10-85) | 184 | foto=True 102 | 66 | **66** (36 menos, 0 más; McNemar exacto p = 3e-11) |
| fotos reales, WildReceipt libres (muestra distinta) | 640 | | | 0 cambian (bandera y esquinas) |
| fotos reales, banco 4 de la verificación | 658 | | | 0 cambian |
| corpus real, 768 páginas | 768 | 1 foto falsa (la portada digital) | 0 | 0; la portada queda entera; ninguna foto nueva |
Bancos de desarrollo: b5+b5b (1260) cambian 4 páginas frente a techo (la 3.ª vuelta, 86): b5_188 mejora (CER 0.33 -> 0.02), b5_274 empeora (0.02 -> 0.30), b5b_816 y b5b_839 sin cambio de CER; b1+b1b (830): 2 cambian (CER 0.85 -> 0.88 y 0.89 -> 0.85). b3: 44 -> 34 fotos falsas. Medido en las 22 páginas que cambian en alguna variante: la 3.ª vuelta repite el daño de la verificación en datos nuevos; la 4.ª lo elimina en A.

### Costo (con carga; A/B intercalado `diagnosticar`, medias)
digitales (B) 353 -> 373 ms = 1.05x; fotos reales 1.00x; fotos pegadas (A) 86 -> 90 ms = 1.05x. Primera medición, 1.14x en digitales: `interior_de_foto` y `_anillo_liso` reducían bloques 8x8 sobre int16 completo (~30 ms); reducir por ejes contiguos en uint8 es 10x más rápido (`_rango_bloques`) con resultados idénticos (banderas y esquinas iguales en los 7 bancos).

### Paneles mirados (original | techo | cuarta vuelta; 10 peores por banco)
- A (10 con mayor daño de la 3.ª vuelta): la cuarta vuelta sale idéntica a techo: recibo enderezado. Falla heredada de techo, no nueva: el enderezado recorta el título y el pie de la página («Informe de gasto…» cortado arriba, pie cortado abajo) cuando hay texto alrededor.
- B (10 al azar de los 36 que cambian): banner, portadas con foto difuminada: la página queda entera, con su texto completo y sin giro; en techo se recortaba o giraba. Sin texto inventado ni perdido. Aparte, la normalización de luz aclara y deja fantasmas los fondos de foto difuminada (`portada_difusa`), igual en techo.
- b5/b1 (los 6 que cambian): b5_188 mejora; b5_274, b5b_816 y b5b_839 quedan sin enderezar (giro 4-32°, bordes sin descartar por `liso` 0.51-0.65 o `nat` 0.17); salen con halos blancos y oscuros de la normalización de luz sobre fondo liso, igual que cualquier página no foto con fondo grande.
- b3 (10 de los que cambian): diapositivas radiales corregidas, igual que en la 3.ª vuelta.

## Quinta vuelta: el papel sobre fondo liso se segmenta por distancia al fondo (oct 27)

Resultado: H2 y H3 medidas; H1 descartada con datos; compuerta cumplida salvo 1 foto real (ver «Falla que queda»). Veredicto propuesto: adoptar `LEGERE_FOTO_FONDO_LISO` (encendido por defecto en la variante medida) si la verificación independiente confirma el único caso real que pierde.

**Causa (H2).** Sobre fondo liso el cuadrilátero salía de GrabCut con semilla central: un recibo chico o descentrado partía el papel y devolvía el trozo de fondo opuesto. Eso explica los recortes de techo que cortan el recibo o dejan un borde negro curvo.

**Cambio.** `_segmentar_fondo_liso`: plano de luz por canal ajustado al anillo (robusto, 3 pasadas), distancia al plano, umbral Otsu con piso, umbral final = 0.30 del nivel del papel, mancha mayor. Solo cuenta si la mancha es maciza (solidez >= 0.90), casi un rectángulo (>= 0.88), con contraste >= 35, sin tocar el marco y **inclinada >= 1.5 grados** (esta última se añadió tras mirar los paneles: sin ella, 4 diapositivas digitales se recortaban a una figura interna, bandera, portada, unicornio y gráfico, y se perdía el texto). Con anillo oscuro solo vale si deja fondo de sobra (ocupación <= 0.55). `corregir_foto` recorta con margen 5 % antes de UVDoc. Apagable con `LEGERE_FOTO_FONDO_LISO=0`.

**H1 (no descartar por `borde_sin_filo` si el papel es mucho más claro que el anillo): refutada para el caso real.** La foto real que pierde (recibo blanco sobre mesa blanca) tiene contraste papel/anillo de 5, no hay contraste que usar. Los demás descartes `borde_sin_filo` de las listas son diapositivas con contraste 4 a 45.

**Composiciones con verdad de esquinas** (recibos SROIE girados 3 a 35 grados sobre fondo liso oscuro, medio, claro y de color):

| banco | n | fotos techo / cuarta / nueva | IoU >= 0.9 con la verdad (techo / cuarta / nueva) | recortes que cortan papel (techo / cuarta / nueva) |
|---|---|---|---|---|
| desarrollo | 160 | 31 / 23 / 139 | 18 / 18 / 137 | 12 / 4 / 0 |
| FRESCO | 200 | 44 / 32 / 179 | 23 / 22 / 178 | 20 / 9 / 0 |

CER contra el OCR de la fuente limpia (aproximación: no hay texto de verdad de las composiciones), banco fresco, pareado: techo 0.544, cuarta 0.549, nueva 0.341. Nueva menos techo: -0.203 IC95 [-0.241, -0.166]; menos cuarta: -0.208 [-0.247, -0.169]. Mejor en 121 de 200, peor (> 0.02) en 20. Las 5 peores pasan de 0.59-0.75 a 0.75-0.87: recibos chicos en una mesa grande, ilegibles en ambos casos (miradas: el recorte es correcto, el texto mide pocos píxeles). Por tipo de fondo, nueva mejora en los cuatro (oscuro 0.57 a 0.32, color 0.52 a 0.32, medio 0.59 a 0.38, claro 0.47 a 0.39). Tiempo del pipeline completo con carga: 2.87 / 2.80 / 2.26 s (techo / cuarta / nueva).

**Bancos reales y digitales** (detección de foto, antes/después de la variante nueva; los textos solo cambian donde cambia la detección):

| banco | n | resultado |
|---|---|---|
| mall_receipt (reales) | 1801 | techo 1145, nueva 1144; 0 recortes distintos |
| recibos CORD frescos | 400 | 251 a 252 (1 nueva, un recibo sobre mesa oscura: recorte correcto) |
| SROIE escaneos | 712 | 0 y 0 |
| Inv3D | 360 | 279 y 279, idénticas |
| diapositivas, carteles, infografías (digi2, digifresh, slides, infovqa) | 2040 | fotos falsas 73=73, 30 a 29, 10=10, 19=19: no hay falsas nuevas |
| GT 172 | 172 | 6 y 6 |

**Falla que queda.** (1) Una foto real de 1801 (la misma de la verificación 3: recibo blanco sobre mesa blanca) sigue sin enderezarse con la variante nueva y sí con techo: el criterio «0» del objetivo no se cumple por 1. (2) En composiciones, `renglones_cortados` sigue descartando 7 a 8 por banco con papel chico (ocupación <= 0.15); no se relajó porque la misma regla protege diapositivas con fondo liso (ocupación 0.03 a 0.52 y contraste 60 a 210 en ambas clases). (3) `df_0305` (infografía gris) pierde la «foto» que techo y cuarta daban: el panel lo muestra como mejora (no se recorta una infografía). Paneles mirados: composiciones (enderezadas y completas, sin halos; fondo grande pero sin bordes negros), los 4 recortes falsos de diapositivas (corregidos con la inclinación mínima) y los 7 descartes restantes.

**Pruebas.** Nuevas en `tests/test_foto_falsa.py` (recibo descentrado entero, apagado vuelve a GrabCut, diapositiva no es papel, recorte antes de UVDoc, figura recta no es papel). Cuatro pruebas de `tests/test_foto.py` fijan `LEGERE_FOTO_FONDO_LISO=0` porque miden perspectiva y UVDoc, no el recorte (mismas aserciones).


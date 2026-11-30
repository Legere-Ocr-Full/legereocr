# RESULTADOS — Fase 0: ground truth, head-to-head vs PaddleOCR y calibración (jun 2026)

Fase 0 convierte en números tres afirmaciones que v0.1 dejó como proxies:
¿LegereOCR es más preciso que PaddleOCR? (NO quedó demostrado — pierde n.s.
contra el espejo, gana n.s. contra paddle-mejor; detalle en §8 — **superado
tras las mejoras de orden y recall: ver §10**, legere pasa a ganar el global contra el espejo con
significancia en este corpus), ¿cuánto vale cada pieza del pipeline?
(ablaciones con CER real) y ¿se puede confiar en la confianza? (no sin
calibrar; ahora hay temperatura medida).

**Los §2–§8 describen el estado PREVIO a las mejoras de orden y recall y se conservan como registro; el
head-to-head vigente es el de §10. El §12 (Lenguaje) mide el beam + KenLM
es-legal + hotwords sobre la misma referencia y fija el default
`beam="dudosas"` condicionado a artefactos.**

Todo es reproducible: corpus de semilla 42, bootstrap de semilla 42, scripts
en `benchmark/fase0/` (los agregados de este
informe no contienen nombres ni contenido de documentos reales).

## 1. Corpus y metodología

- **43 documentos base** → **172 imágenes** (300 DPI): 28 con ground truth
  de la capa de texto de PDFs nativos del dominio administrativo es-CO
  (corpus real, solo lectura; el manifest guarda hashes irreversibles, jamás
  nombres), **reordenado a un orden visual fila-mayor reconstruido**
  (`extraer_gt_visual`; el orden del stream se desechó por inservible — §9.2)
  + 15 sintéticos generados con PIL. GT validado con **legere-default como
  juez** sobre las limpias (`validar_corpus.py`): toda nativa con CER > 0.15
  del texto PRODUCTO de legere (que incluye penalización de orden) se
  descartó y repuso — **30 de 58 candidatas nativas cayeron**
  (`exclusiones.json`), las multicolumna sistemáticamente (el XY-cut las lee
  por columnas). No se aplicó el filtro espejo con Paddle; la dirección del
  sesgo (solo pudo favorecer a legere) está en §9.1.
- **4 variantes por documento** (Augraphy 8.2.6, semillas por efecto en el
  manifest): `limpia` (render directo), `leve` (rotación ±1°, brillo, ruido
  sutil, JPEG q88-95), `media` (+InkBleed, líneas de tinta baja, sombra
  proyectada, rotación ±2°, JPEG q72-88), `fuerte` (+plegado, fotocopia mala,
  gradiente de iluminación, rotación ±3°, JPEG q58-75).
- **Métrica**: CER/WER con divisor = longitud del GT, sobre texto normalizado
  (NFC, case-sensitive, tildes cuentan, espacios colapsados) y documento
  aplanado — partir líneas no penaliza, el orden de lectura SÍ
  (`benchmark/fase0/metricas.py`, 19 tests). Cabecera: **CER micro**
  (ponderado por caracteres); macro/medianas en `sintesis_fase0.json`.
- **Significancia**: bootstrap pareado de 1000 remuestreos, unidad = el
  DOCUMENTO (cluster de sus 4 variantes; remuestrear imágenes sueltas
  estrecharía los intervalos artificialmente), semilla 42.
- **Configs** (mismos 172 ítems para todas):
  - `legere-default`: perfil `minimo` resuelto por `auto` (equipo portátil Ryzen 5
    5600H, 7.6 GB), paquete congelado hash `a2d069e1e176fa0a`, `LEGERE_NIVEL2=0`
    (el escalafón se midió aparte, §6).
  - `legere-sin-reocr` (`LEGERE_REOCR=0`), `legere-int8` (`LEGERE_INT8=1`,
    rec INT8 sin VNNI), `legere-sin-pre` (`LEGERE_PRE=0`, palanca de ablación
    nueva en `api.py`).
  - `legere-default+dudosas`: fila de SENSIBILIDAD (texto con las dudosas
    incluidas) — no es una config del producto.
  - `paddle-espejo`: PaddleOCR 3.6.0 + PaddlePaddle 3.3.1 (`.venv-paddle`),
    réplica fiel del entorno de producción de referencia: mobile det + rec latin, sin
    orientación/unwarping/textline, tope 2200 px LANCZOS. mkldnn OFF
    (oneDNN inutilizable con paddle 3.3.1 en Windows CPU: NotImplementedError
    en el primer predict — incidencia documentada en el runner).
  - `paddle-mejor`: mismos modelos + orientación de documento y de línea,
    SIN tope de resolución (unwarping off: corpus plano y UVDoc carísimo).
- Los textos de ambos motores son su salida de producto real: Legere = líneas
  confiables en orden de lectura (política de `Legere.texto`); Paddle =
  `rec_texts` no vacíos en su orden. Determinismo verificado en ambos motores:
  2 repeticiones del subconjunto legere → textos y confianzas idénticos byte a
  byte (12/12 también en la tanda idle); 3 tandas del subconjunto paddle
  (espejo y mejor, 6 imágenes) → textos idénticos 6/6; y el CER de las reps de
  tiempos del nivel 2 se repite exacto (3 reps × 3 configs).

## 2. CER/WER por config y variante (micro, divisor GT)

### CER

| config | global | limpia | leve | media | fuerte |
|---|---|---|---|---|---|
| legere-default | 0.1341 | 0.0378 | 0.0404 | 0.0587 | 0.3995 |
| legere-sin-reocr | 0.1341 | 0.0378 | 0.0404 | 0.0588 | 0.3995 |
| legere-int8 | 0.1367 | 0.0391 | 0.0431 | 0.0619 | 0.4027 |
| legere-sin-pre | 0.1585 | 0.0392 | 0.0492 | 0.0997 | 0.4460 |
| legere-default+dudosas | 0.1344 | 0.0380 | 0.0408 | 0.0590 | 0.3997 |
| paddle-espejo | 0.1218 | 0.0264 | 0.0477 | 0.0524 | 0.3609 |
| paddle-mejor | 0.1474 | 0.0376 | 0.0542 | 0.0812 | 0.4168 |

### WER

| config | global | limpia | leve | media | fuerte |
|---|---|---|---|---|---|
| legere-default | 0.1801 | 0.0799 | 0.0822 | 0.1034 | 0.4549 |
| legere-sin-reocr | 0.1801 | 0.0799 | 0.0822 | 0.1034 | 0.4549 |
| legere-int8 | 0.1945 | 0.0893 | 0.0978 | 0.1197 | 0.4713 |
| legere-sin-pre | 0.2051 | 0.0789 | 0.0857 | 0.1500 | 0.5059 |
| legere-default+dudosas | 0.1808 | 0.0805 | 0.0832 | 0.1043 | 0.4554 |
| paddle-espejo | 0.1685 | 0.0700 | 0.0889 | 0.0995 | 0.4158 |
| paddle-mejor | 0.1967 | 0.0824 | 0.0959 | 0.1320 | 0.4766 |

Por fuente (CER micro): legere-default nativo 0.1369 / sintético 0.1240;
paddle-espejo 0.1213 / 0.1239; paddle-mejor 0.1519 / 0.1314 — la brecha
legere↔espejo vive casi entera en los documentos NATIVOS (formularios y
tablas), no en los sintéticos. **Sorpresa medida: paddle-mejor (orientación +
resolución completa) es PEOR que paddle-espejo en las 4 variantes** — la
evidencia por línea (§4) apunta a la resolución sin tope como daño principal
(cae el recall del det), y los clasificadores de orientación no tenían nada
que corregir en un corpus derecho (rotaciones ±1–3°, nunca 90/180/270); los
dos efectos no se aislaron por separado.

## 3. Significancia (bootstrap pareado por documento, 1000×, semilla 42)

Delta = CER(legere-default) − CER(paddle); **negativo = legere mejor**.

| pareja | conjunto | delta | IC95 | ¿significativo al 5 %? |
|---|---|---|---|---|
| vs paddle-espejo | global | +0.0123 | [−0.0023, +0.0270] | no (p≈0.11) |
| vs paddle-espejo | limpia | +0.0114 | [+0.0049, +0.0192] | **sí, gana paddle** |
| vs paddle-espejo | leve | −0.0073 | [−0.0246, +0.0042] | no |
| vs paddle-espejo | media | +0.0064 | [−0.0241, +0.0381] | no |
| vs paddle-espejo | fuerte | +0.0386 | [+0.0069, +0.0731] | **sí, gana paddle** |
| vs paddle-mejor | global | −0.0134 | [−0.0301, +0.0039] | no (p≈0.14) |
| vs paddle-mejor | limpia | +0.0003 | [−0.0157, +0.0140] | no (p≈0.89) |
| vs paddle-mejor | leve | −0.0138 | [−0.0336, +0.0000] | no (p≈0.052, al borde) |
| vs paddle-mejor | media | −0.0225 | [−0.0609, +0.0163] | no (p≈0.25) |
| vs paddle-mejor | fuerte | −0.0174 | [−0.0520, +0.0215] | no (p≈0.34) |

Contra paddle-mejor el signo se INVIERTE (legere delante en global y en
leve/media/fuerte) pero ninguna celda alcanza el 5 %; `leve` toca exactamente
el cero con el IC95. Con 43 documentos, deltas < ~0.02 no se distinguen de
ruido (§9.6).

## 4. De dónde sale la brecha: calidad de línea vs orden vs cobertura

Alineando línea a línea contra el GT (orden-agnóstico, 1:1 por similitud):

| config | variante | CER de línea | exactas | cobertura GT |
|---|---|---|---|---|
| legere-default | limpia | 0.0532 | 75.3 % | 94.7 % |
| paddle-espejo | limpia | 0.0542 | 74.4 % | 95.0 % |
| paddle-mejor | limpia | 0.0603 | 72.8 % | 93.8 % |
| legere-default | media | 0.0544 | 70.7 % | 93.2 % |
| paddle-espejo | media | 0.0551 | 71.7 % | 95.2 % |
| paddle-mejor | media | 0.0560 | 71.4 % | 92.7 % |
| legere-default | fuerte | 0.0709 | 67.7 % | 66.5 % |
| paddle-espejo | fuerte | 0.0748 | 64.8 % | 71.4 % |
| paddle-mejor | fuerte | 0.0673 | 67.3 % | 65.4 % |

- **La calidad de LECTURA por línea es equivalente o levemente mejor en
  Legere en todas las variantes contra el espejo, y contra mejor salvo en
  `fuerte`** (0.0709 vs 0.0673: paddle-mejor a resolución completa lee un pelo
  mejor las líneas que SÍ detecta, pero detecta menos — cobertura 65.4 %).
  Mismos modelos ONNX vs Paddle nativo: esperable; el margen viene del
  pipeline. La masa del error de legere NO son caracteres confundidos.
- **En `limpia` la brecha de documento es ORDEN DE LECTURA**: las ediciones
  de legere son del/ins/sub = 978/1074/640 vs 684/938/259 de paddle —
  bloques borrar+insertar (líneas en otra posición) y el triple de
  "sustituciones" que en realidad son desplazamientos. El orden del GT NO es
  el de la capa nativa: el orden del stream se desechó por inservible
  (medido: 23/28 páginas daban CER 0.17–1.04 con OCR esencialmente correcto)
  y `extraer_gt_visual` reconstruye un orden VISUAL fila-mayor (bandas de
  línea de arriba abajo, fragmentos de izquierda a derecha). En formularios
  y tablas, el XY-cut de legere (que corta por columnas) diverge de esa
  convención fila-mayor más a menudo que el sort simple de paddle, que se le
  parece. Ojo doble: parte de esto es preferencia de CONVENCIÓN, no error
  absoluto — pero el orden ES producto (consumo LLM), así que cuenta — y el
  corpus ya está filtrado por el juez legere (§1/§9.1), que excluyó las
  páginas donde legere-y-su-orden discrepaban > 0.15 del GT.
- **En `fuerte` la brecha es COBERTURA**: legere emite 1451 líneas vs 1701 y
  cubre 66.5 % vs 71.4 % del GT. No es el filtro de dudosas (la fila
  +dudosas no mueve el CER): es recall de DETECCIÓN sobre páginas muy
  degradadas. paddle-espejo trabaja a tope 2200 px y legere a 3200
  (`LEGERE_MAX_LADO_IMG`); el detector de legere con su límite adaptativo
  pierde más cajas en ruido fuerte.
- **paddle-mejor confirma que la resolución de detección tiene un punto
  dulce**: a resolución completa (300 DPI sin tope) su cobertura en `fuerte`
  cae a 65.4 % — peor que el espejo a 2200 px (71.4 %) e incluso que legere a
  3200 (66.5 %) — y su CER de línea en `limpia` también empeora (0.0603 vs
  0.0542). Más píxeles NO compran recall en ruido fuerte: la pista accionable
  para legere es probar un tope/`det_limite` MENOR en páginas degradadas,
  no mayor.

## 5. Tiempos por config (equipo portátil Ryzen 5 5600H, FP32 salvo int8)

| config | media ms/pág | mediana ms/pág |
|---|---|---|
| legere-default | 7 953 | 6 850 |
| legere-sin-reocr | 8 188 | 7 595 |
| legere-int8 | 6 943 | 6 514 |
| legere-sin-pre | 4 587 | 4 196 |
| paddle-espejo | 35 083 | 33 187 |
| paddle-mejor | 29 879 | 26 567 |

- **ADVERTENCIA de contención**: TODAS las celdas legere de esta tabla se
  midieron con paddle-espejo activo (20:08–21:49 UTC) y en ventanas de
  contención DISTINTAS entre configs: legere corrió en DOS procesos —
  default, sin-reocr y el primer tramo de int8 en uno anterior (~20:17–21:15,
  inferido de las duraciones registradas: los registros por imagen no llevan
  timestamp; solapado además con exp_nivel2, 20:15–21:21), y el resto de
  int8, sin-pre y las repeticiones en el segundo (21:15–21:47). También la
  fila paddle-espejo está inflada (su corrida solapó con todo lo anterior);
  paddle-mejor en cambio corrió ya casi sola (21:49–23:15 UTC). Consecuencia:
  **los deltas de tiempo ENTRE configs de esta tabla NO son afirmables** —
  lo afirmable son las tandas REPS-IDLE corridas en serie con la máquina sola
  (23:16–23:38 UTC del 10-jun: paddle t2/t3 y legere; 00:21–00:45 UTC del
  11-jun: nivel 2; 0 procesos paddle), todas deterministas en texto/CER:
  - legere, 12 imágenes (3 bases × 4 variantes), 2 reps consecutivas por
    config: default 5 571/5 556 ms/pág, sin-reocr 5 587/5 589,
    int8 5 078/5 119, sin-pre 5 550/5 983. (La corrida principal había dado
    8 532 ms/pág en ese subconjunto: ~54 % de inflación por contención.)
  - paddle, su subconjunto estratificado de 6 imágenes, tandas t2/t3:
    espejo 22 107/21 569 ms/pág (las mismas 6 costaron 34 047 en la corrida
    contendida: ~1.6× de inflación); mejor 31 881/31 350 (vs 30 179 en su
    corrida principal — consistente: cv mediano 5.5 %, su corrida ya era
    limpia).
  - escalafón nivel 2, 12 degradadas fijas × 3 reps por config: §6.
- Con tandas limpias el orden de magnitud queda así: **legere ~5.6 s/pág vs
  paddle-espejo ~22 s/pág (≈4×; la lectura contendida de corrida completa,
  7 953 vs 35 083 ms, da 4.4×) y vs paddle-mejor ~30–32 s/pág (≈5–6×)** en
  esta máquina con mkldnn roto para paddle (en Linux con oneDNN paddle sería
  más rápido que esto; el espejo replica el entorno real del proyecto
  el entorno de referencia en Windows). Ojo: los subconjuntos de repetición de cada motor no
  son idénticos (ambos estratificados por variante) — el ratio fino entre
  motores no es afirmable más allá del «≈4×». Etapas legere-default:
  rec 5 694 ms (72 %), det 1 355, pre 404, resto <130. Recursos medidos con
  la MISMA vara (peak_wset de proceso; carga = import + constructor):
  paddle-espejo 1.45 GB de RAM pico y 5.5 s de carga; paddle-mejor 2.93 GB y
  6.0 s (metas de los runners); legere ~0.53 GB tras 2 páginas (cota inferior
  de la corrida completa — el runner no registró el pico) y 1.9 s de carga
  (`medir_ram_arranque.py`, mediana de 3 reps en proceso fresco, bajo
  contención: cota superior).

## 6. Ablaciones y experimento nivel 2 / Sauvola

- **re-OCR selectivo**: CER idéntico a 4 decimales (0.1341 vs 0.1341, solo
  +0.0001 en media). En este corpus el rescate de dudosas NO mueve CER de
  documento — consistente con una fase anterior (3 rescates modestos en corpus real). Se
  queda porque su costo es ~0 (2.5 ms/pág de media) y el beneficio está en
  los tokens rescatados, pero no es palanca de precisión.
- **INT8 del rec (sin VNNI)**: +0.0026 CER global (0.1367 vs 0.1341,
  +1.9 % relativo) por **−8 % de tiempo** (tanda idle del MISMO subconjunto:
  [5078, 5119] ms vs [5571, 5556] de default, −8.4 %; la tanda contendida
  same-window había dado −7.8 % — consistente; el «−13 %» que sugieren las
  medias de corrida única es artefacto de ventanas de contención distintas,
  §5). La paridad 0.9957 del acta INT8 se sostiene razonablemente con GT; la
  activación automática sigue siendo correcta (solo con VNNI, donde el
  speedup sí paga).
- **Preprocesado**: la palanca más valiosa del pipeline en degradados.
  Sin pre: media 0.0997 vs 0.0587 (+70 % relativo de error) y fuerte 0.4460
  vs 0.3995. En limpias casi no toca nada (0.0392 vs 0.0378) — la regla
  "imagen limpia sale intacta" se cumple. Su costo real es **~0.4 s/pág**,
  NO los 3.4 s/pág que sugieren las medias de corrida única (eso es
  contención: sin-pre corrió en una ventana más calmada — su det y su rec
  también salieron "más rápidos" pese a emitir MÁS líneas, 7339 vs 7182, y
  en `limpia`, donde el pre casi no toca la imagen, default dio 8226 vs
  4869 ms). Evidencia del ~0.4: el cronómetro por etapa da pre = 404 ms/pág
  en default (de los que sin-pre conserva 54 ms de diagnóstico → ~0.35 s
  incrementales) y la tanda contendida same-window dio default [6454, 6472]
  vs sin-pre [6084, 6130] ms (brecha ~0.36 s/pág). La tanda idle salió
  equívoca para ESTA comparación (default [5571, 5556] vs sin-pre
  [5550, 5983]: una rep pareja y la otra con un pico puntual de +0.4 s) —
  con n=2 no resuelve diferencias de 0.4 s, así que lo afirmable es el
  cronómetro por etapa. ~0.4 s/pág a cambio de evitar +70 % de error
  relativo en `media`: se paga con creces.
- **Escalafón nivel 2** (`exp_nivel2.py`, 43 bases; corrió con GT, forzando
  el disparo en degradadas):
  - Degradadas (media+fuerte, n=86): CER macro 0.2383 → **0.2263** (−0.0119;
    intentado en 37 páginas, ganó en 25). Donde más paga: variante media
    0.0545 → 0.0354. En fuerte apenas 0.4221 → 0.4173.
  - Limpias: 0.03224 → 0.03231 (+0.00007) — no daña, regla de oro intacta.
  - **Sauvola como receta extra NO supera al nivel 2 existente** (+0.0012 de
    CER vs nivel2: gana en algunas fuertes pero pierde el agregado).
    Decisión medida sobre CER (determinista, inmune a contención):
    `nivel2_se_queda=True`, `sauvola_supera=False`.
  - **Costo de tiempo (tanda REPS-IDLE, 11-jun 00:21–00:45 UTC, máquina
    sola)**: 12 degradadas fijas × 3 reps consecutivas por config, CER
    idéntico entre reps (determinista 3/3). Medianas de las medias por rep:
    normal **3.20 s/pág** (reps [6.37, 3.20, 3.18] — la primera pagó
    backpressure de RAM del arranque; la mediana lo absorbe), nivel2 FORZADO
    **5.11** ([5.25, 5.11, 5.11]), nivel2+sauvola **6.30** ([6.45, 6.30,
    6.29]). El escalafón forzado cuesta **+1.9 s/pág (+60 %)** sobre
    degradadas y sauvola añade **+1.2 s/pág** más. El «+4.4 s/pág» de la
    corrida única era contención (20:15–21:21, en paralelo con paddle-espejo
    y legere). Ojo a la conflación al leer el delta b→c: en (c) sauvola
    SIEMPRE cambia la imagen (las 12 del subconjunto pagan 2.º OCR completo;
    86/86 en la corrida CER) mientras la guardia de no-op de (b) salta el
    reintento en la mitad (6/12 intentadas en el subconjunto; 37/86 en la
    corrida CER) — parte del delta es «12 vs 6 segundos-OCR», no la
    binarización. El +1.9 s/pág es el techo FORZADO del escalafón; su costo
    real con el disparador de producción se midió en §10 post-revisión
    (corre en 3/172 páginas a +2.1–2.6 s cada una, ≈ +0.04 s/pág amortizado).
  - **Hallazgo incómodo (estado PREVIO a las mejoras de orden y recall, superado)**: con el disparador de
    PRODUCCIÓN (`prop_conf_baja > 0.35`), NINGUNA página del corpus lo habría
    disparado — la sobreconfianza CTC escondía las páginas malas (§7).
    **Tras las mejoras de orden y recall esto cambió**: el score "slow" emite las líneas tenues que
    antes ni existían y el disparador SÍ se abre en 5/172 páginas con los
    defaults reales (embudo completo en §10 post-revisión).

## 7. Calibración de confianza (temperature scaling)

**Problema medido**: en las 4 873 líneas de legere-default con pareja GT, la
confianza media era 0.9908 con solo 72.4 % de líneas exactamente correctas
(brecha +0.26 en el bin 0.9–1.0). AUC confianza→exactitud: 0.638 (señal real
pero floja).

**Ajuste**: `conf_cal = sigmoide(logit(conf) / T)`, minimizando NLL (sección
áurea, sin scipy) sobre las líneas CON pareja GT. Las líneas sin pareja
(32 %) se excluyen del ajuste: son sobre todo artefactos de segmentación del
GT (rótulos cortos de formulario que la capa nativa funde con su valor) — con
ellas dentro la relación deja de ser monotónica (AUC 0.526) y T degenera al
borde de búsqueda (todo →0.5, calibrador sin resolución). La evidencia del
caso degenerado queda en `sintesis_fase0.json#diagnostico_poblacion_todas`.

| | antes | después (T=5.504) |
|---|---|---|
| ECE (10 bins) | 0.2656 | **0.0550** |
| NLL | 1.4174 | 0.5727 |
| Brier | 0.2667 | 0.1928 |

Curva de fiabilidad (conf media → fracción correcta por bin):

| bin (después) | n | conf media | correcta | brecha |
|---|---|---|---|---|
| 0.5–0.6 | 46 | 0.574 | 0.152 | +0.42 |
| 0.6–0.7 | 1733 | 0.674 | 0.612 | +0.06 |
| 0.7–0.8 | 2279 | 0.742 | 0.793 | −0.05 |
| 0.8–0.9 | 781 | 0.825 | 0.800 | +0.03 |
| 0.9–1.0 | 34 | 0.925 | 0.794 | +0.13 |

(antes, el 99 % de las líneas caía en el bin 0.9–1.0 con brecha +0.26)

- Robustez 2-fold por documento: T = 5.28 / 5.76; ECE cruzados 0.0558 /
  0.0476 — estable.
- ECE después por variante: limpia 0.036, leve 0.048, media 0.065,
  fuerte 0.077 (antes: 0.236 / 0.246 / 0.283 / 0.311).
- **Cableado en el paquete** (contrato intacto): la constante y la función
  viven en `legereocr/post/calibracion.py` (`TEMPERATURA = 5.504`,
  `calibrar(conf)`); `post.resumen_confianza` añade
  `Pagina.diagnostico["confianza_calibrada_media"]` en TODAS las páginas
  (en las nativas se fija 1.0: su confianza no es CTC; en las de error,
  None). `Linea.confianza` NO cambia — la calibración por línea (que necesita
  señales de longitud/contexto: la temperatura es ciega a la longitud) es
  una mejora posible, no implementada. Ejemplo e2e en una página
  degradada del corpus: `confianza_media` 0.9944 → calibrada 0.7687.
- Límite honesto: el bin 0.5–0.6 calibrado sigue optimista (n=46, dudosas) y
  la definición de "correcta" es exact-match conservador — la calibrada
  aproxima P(línea exacta), no P(línea utilizable).

## 8. Veredicto del head-to-head (honesto) — PREVIO a las mejoras de orden y recall, superado por §10

1. **"Más preciso que PaddleOCR" NO quedó demostrado a nivel documento — y
   el resultado depende de la config de paddle**:
   - vs **paddle-espejo** (la réplica del entorno real de referencia, la vara
     dura): paddle delante en CER global +0.0123 (n.s., p≈0.11) y con
     significancia en `limpia` (+0.0114) y `fuerte` (+0.0386); legere solo
     delante en `leve` (−0.0073, n.s.).
   - vs **paddle-mejor** (orientación + resolución completa): el signo se
     invierte — legere delante en global (−0.0134, n.s., p≈0.14) y en
     leve/media/fuerte; `leve` roza la significancia (IC95 [−0.0336,
     +0.0000], p≈0.052); empate en `limpia` (+0.0003).
   - **paddle-mejor salió PEOR que paddle-espejo en las 4 variantes**
     (global 0.1474 vs 0.1218): en este corpus la resolución sin tope daña el
     recall del detector y la orientación no paga (corpus derecho). Vale
     como dato de diseño, no como excusa: contra la config que usa el entorno de referencia
     de verdad, legere pierde el global por poco y pierde limpia/fuerte con
     significancia. Veredicto robusto al sesgo de selección (§9.1): el filtro
     del GT solo pudo FAVORECER a legere, así que el delta pro-espejo medido
     es cota inferior del real.
2. **La calidad de lectura por línea SÍ es igual o mejor en Legere** contra
   el espejo en todas las variantes (y contra mejor salvo `fuerte`, §4) — la
   brecha de documento es orden de lectura (limpia) y recall de detección
   (fuerte), ambas accionables en el pipeline, no en los modelos.
3. **Velocidad y recursos**: con tandas limpias, legere ~5.6 s/pág vs
   paddle-espejo ~22 s/pág (**≈4×**; 4.4× en la lectura contendida de
   corrida completa) y vs paddle-mejor ~30–32 s/pág (≈5–6×) en el entorno
   real de referencia (Windows CPU, mkldnn roto). En unidades homogéneas y
   MEDIDAS (§5): RAM pico de proceso ~0.53 GB (peak_wset tras 2 páginas,
   cota inferior de la corrida completa) vs 1.45 GB del espejo y 2.93 GB de
   mejor; carga de modelos (import + constructor) 1.9 s vs 5.5/6.0 s (~3×);
   footprint instalado 272 MB (v0.1, disco) vs ~1.0 GB del lado paddle
   (site-packages 880 MB + modelos 141 MB).
4. Donde Paddle gana, está dicho tal cual arriba; las líneas de trabajo
   quedaron como siguientes líneas de trabajo (mejoras de orden y recall: orden de lectura en formularios,
   recall de det en degradados — probando resolución de det MENOR, no mayor
   (§4) —, disparador del nivel 2 con confianza calibrada).

## 9. Limitaciones del corpus (leer antes de citar números)

1. **Sesgo de selección del corpus: el juez del GT fue legere-default, no un
   árbitro neutro.** `validar_corpus.py` corrió LEGERE sobre las limpias y
   descartó toda nativa con CER > 0.15 de su texto producto (que incluye la
   penalización de ORDEN): 30 de 58 candidatas nativas cayeron y se
   repusieron hasta quedar 28; las multicolumna quedaron fuera
   sistemáticamente (`construir_corpus.py` lo anticipa: el XY-cut las lee
   por columnas). Nunca se aplicó el filtro espejo con Paddle. **Dirección
   del sesgo**: el corpus quedó compuesto por documentos donde
   legere-y-su-orden funcionan razonablemente, así que el filtro solo pudo
   FAVORECER a legere — el veredicto «gana paddle» (§8.1) sobrevive como
   cota inferior; un eventual triunfo de legere con este diseño habría sido
   inválido. Corpus futuro: validar el GT con juez neutro (acuerdo entre
   ambos motores o revisión humana de una muestra).
2. **El ORDEN del GT nativo es una convención reconstruida, no la capa de
   texto**: el orden del stream se desechó por inservible (23/28 páginas
   daban CER 0.17–1.04 con OCR correcto) y `extraer_gt_visual` impone un
   orden visual fila-mayor (bandas de arriba abajo, fragmentos
   izquierda→derecha) que en formularios/tablas se parece más al sort
   simple de paddle que al XY-cut por columnas. La penalización de orden de
   legere en `limpia` (§4) es relativa a ESA convención, sobre un corpus ya
   filtrado por el punto 1. Un GT de orden humano-curado podría mover los
   números de `limpia`.
3. **Sesgo de dominio**: 28/43 documentos del mismo dominio administrativo
   es-CO; los 15 sintéticos comparten estética de oficio/formulario. Nada de
   prensa, libros, facturas de otros países, manuscritos.
4. **Degradación sintética** (Augraphy): se parece a fotocopias/escaneos
   malos pero no ES un escáner físico; `fuerte` en particular es un techo de
   estrés, no una distribución realista.
5. **Una sola máquina** (Ryzen 5 5600H, perfil `minimo`, sin VNNI) y paddle
   sin mkldnn por bug de su versión Windows: los TIEMPOS no se transfieren a
   Linux/servidor dedicado; la calidad sí. Y TODA comparación de tiempos entre
   configs debe salir de las tandas REPS-IDLE (§5/§6), no de las medias de
   corrida única; los subconjuntos de repetición de legere y paddle no son
   idénticos, así que el ratio entre motores se afirma solo a granularidad
   de «≈4×».
6. CIs anchos en `media`/`fuerte` (43 documentos): deltas < ~0.02 de CER no
   son distinguibles de ruido con este corpus.
7. La confianza calibrada se ajustó sobre líneas emparejables; para
   alucinaciones puras es optimista (§7).
8. **El corpus es CIEGO a las páginas multicolumna** (consecuencia directa
   del punto 1: el filtro juez las excluyó sistemáticamente). Ninguna cifra
   de este informe puede detectar una regresión del orden de lectura en
   multicolumna — la revisión posterior a las mejoras de orden y recall lo demostró: el criterio de valle X
   consistente de §10 degradaba a fila-mayor tres contraejemplos multicolumna
   realistas que previo a las mejoras de orden y recall se leían bien, y el corpus no lo vio. Mitigación
   vigente: el criterio refinado (§10) + 13 tests de frontera sintéticos
   permanentes en `tests/test_post.py`; la validación con páginas
   multicolumna REALES queda pendiente junto al GT de juez neutro.

## 10. Tras las mejoras de orden y recall: head-to-head tras los arreglos de orden y recall (jun 2026)

Esa tanda de mejoras atacó las tres palancas que §4/§8 dejaron señaladas. Dos entraron, una
se refutó con datos:

- **Orden de lectura** (`legereocr/post/orden.py`): un valle en X solo corta
  si es CONSISTENTE, evaluado por frontera — cada lado debe parecer columna de
  texto corrido y los lados deben solaparse en vertical ≥70 % del corto; las
  fronteras que fallan se fusionan y el grupo cae al orden fila-mayor. Los
  formularios etiqueta/valor ya no se leen por columnas. **Criterio refinado
  tras la revisión del panel** (sus 3 contraejemplos eran regresiones reales
  sobre multicolumna que el corpus no puede ver, §9.8): el "renglón" de una
  fila se mide sobre la fila visual fusionada (un renglón fragmentado por el
  detector no deja de ser columna — caso B), un final de columna de 1-2
  renglones anchos contenido en una columna alta ≥6 filas también corta
  (caso A), y dos lados con ≥6 filas cuya zona compartida atraviesa ≥50 % del
  alto de página cortan aunque sean angostos (caso D, índices/directorios; en
  el corpus GT ninguna frontera rechazada tiene ambos lados con 6 filas y su
  zona compartida máxima es 17.5 % del alto — margen 2.9×). Lo que los 13
  tests de frontera (`tests/test_post.py`) demuestran: SE PARTEN columnas
  reales intactas, desiguales, con renglones fragmentados, con final corto y
  los índices angostos a página entera; VAN POR FILAS los formularios
  etiqueta/valor (pocas o muchas filas), tablas de celdas cortas, bloques en
  diagonal, cabeceras con una fila corta, bloques de códigos y los bloques
  angostos LOCALES — ese último es el límite residual honesto: un bloque de
  columnas angostas que no atraviesa media página es geométricamente
  indistinguible de un formulario y sale intercalado.
- **Recall de detección** (`legereocr/motores/deteccion.py` +
  `legereocr/perfiles.py`): score de caja del detector en modo **"slow"**
  (media del mapa dentro del POLÍGONO exacto del contorno) como default del
  producto — el "fast" clásico (minAreaRect) arrastra fondo de probabilidad
  baja en trazos tenues y descartaba cajas reales en degradadas. `"fast"`
  queda como override (`det_score_modo`).
- **Disparador del nivel 2 con confianza calibrada: REFUTADO** — barrido
  exhaustivo de la familia completa de disparadores calibrados sobre los
  resultados GT (sin re-correr OCR): el criterio operativo (≥70 % de fuertes
  con ≤5 % de limpias) es infactible con esta señal — techo 25.6 % de
  fuertes, porque el daño dominante en fuerte es recall de detección (líneas
  que jamás se emiten) y la confianza de las emitidas no puede ver las
  ausentes. Cero cambios en el paquete; evidencia en
  `benchmark/fase0/analisis_disparador.py` (gitignorado).

**Superficie de código real** (verificada por diff de paquetes congelados;
la afirmación original «exactamente 3 archivos» era falsa): **7 .py
modificados + 1 nuevo** entre el paquete de §2–§3 y el medido aquí. Los
arreglos con efecto en el texto viven en 3 (`post/orden.py`,
`motores/deteccion.py`, `perfiles.py`); los otros 5 — `api.py`,
`post/__init__.py`, `post/confianza.py`, `pre/recetas.py` y
`post/calibracion.py` (nuevo) — son la calibración de confianza diagnóstica
(§7) y el cableado del nivel 2/diagnóstico: neutrales al texto emitido con
`LEGERE_NIVEL2=0` (nota del revisor del panel).

**Metodología**: re-corrida COMPLETA de legere-default sobre las 172 imágenes
(`correr_legere.py`, paquete congelado hash `557fe34e823dd34e`, máquina sola,
0 anomalías; determinismo 0/24 discrepancias en 2 reps × 12 imágenes, desvío
de tiempos máx 0.4 %). Paddle NO se re-corrió: sus salidas de §2 son
deterministas (verificado en §1) y los arreglos no lo tocan. Síntesis con las
MISMAS funciones de `metricas.py`/`sintetizar.py` y el MISMO bootstrap
pareado por documento (1000×, semilla 42); la fila "antes" del driver
reproduce exactamente §2/§3 (validación del aparato). **OJO (revisión del
panel): esta corrida midió con `LEGERE_NIVEL2=0`** — comparable entre
ablaciones, pero post-arreglos el disparador del escalafón SÍ se abre con los
defaults reales del producto; la subsección de abajo re-mide el paquete FINAL
(revisión incluida) en ambos estados.

### CER micro antes/después/espejo (y WER micro global)

| config | global | limpia | leve | media | fuerte | WER global |
|---|---|---|---|---|---|---|
| legere-default ANTES (§2) | 0.1341 | 0.0378 | 0.0404 | 0.0587 | 0.3995 | 0.1801 |
| legere-default las mejoras de orden y recall (corrida §10 original, nivel2 off) | 0.0681 | 0.0313 | 0.0288 | 0.0417 | 0.1706 | 0.1277 |
| legere-default FINAL sin nivel2 (post-revisión) | 0.0675 | 0.0313 | 0.0288 | 0.0417 | 0.1682 | 0.1272 |
| **legere-default FINAL defaults reales (nivel2 on)** | **0.0674** | **0.0313** | **0.0288** | **0.0417** | **0.1677** | **0.1270** |
| paddle-espejo | 0.1218 | 0.0264 | 0.0477 | 0.0524 | 0.3609 | 0.1685 |
| paddle-mejor | 0.1474 | 0.0376 | 0.0542 | 0.0812 | 0.4168 | 0.1967 |

(Las dos filas FINAL salen de la re-corrida post-revisión del panel — paquete
con el criterio de orden refinado y la fusión de junta del tiling, inerte en
el perfil `minimo` de esta corrida — descrita en la subsección de abajo; las
filas wf65-sin-nivel2 y wf65-defaults-reales que el panel exigió.)

El CER global de legere baja a la MITAD (−49 % relativo; macro 0.1360→0.0702)
y mejora en las 4 variantes; por fuente, nativo 0.1369→0.0731 y sintético
0.1240→0.0498. Contra sí mismo (wf65 − antes), todas las celdas son
significativas: global −0.0660 [−0.0864, −0.0462], limpia −0.0066, leve
−0.0116, media −0.0171, fuerte −0.2288 [−0.3109, −0.1522].

### Significancia (bootstrap pareado por documento, 1000×, semilla 42)

Delta = CER(legere-wf65) − CER(paddle); **negativo = legere mejor**. (Tabla de
la corrida wf65 original; los deltas del paquete FINAL con defaults reales —
prácticamente idénticos — están en la subsección post-revisión.)

| pareja | conjunto | delta | IC95 | ¿significativo al 5 %? |
|---|---|---|---|---|
| vs paddle-espejo | global | **−0.0538** | [−0.0761, −0.0325] | **sí, gana legere** |
| vs paddle-espejo | limpia | +0.0049 | [+0.0002, +0.0096] | **sí, gana paddle** (p≈0.048) |
| vs paddle-espejo | leve | **−0.0189** | [−0.0381, −0.0046] | **sí, gana legere** |
| vs paddle-espejo | media | −0.0107 | [−0.0348, +0.0134] | no (p≈0.41) |
| vs paddle-espejo | fuerte | **−0.1903** | [−0.2714, −0.1189] | **sí, gana legere** |
| vs paddle-mejor | global | **−0.0794** | [−0.1023, −0.0549] | **sí, gana legere** |
| vs paddle-mejor | limpia | −0.0063 | [−0.0201, +0.0052] | no (p≈0.40) |
| vs paddle-mejor | leve | **−0.0254** | [−0.0483, −0.0080] | **sí, gana legere** |
| vs paddle-mejor | media | **−0.0395** | [−0.0714, −0.0064] | **sí, gana legere** (p≈0.014) |
| vs paddle-mejor | fuerte | **−0.2462** | [−0.3316, −0.1645] | **sí, gana legere** |

### De dónde vino la mejora (por línea, orden-agnóstico; comparar con §4)

- **Fuerte = recall**: cobertura GT 66.5 % → **86.9 %** (emitidas 1451→1866;
  espejo: 71.4 %), ediciones del 26 394 → 9 324. El CER de línea en fuerte
  sube 0.0709→0.0792 y las exactas bajan 67.7 %→60.2 % — efecto de
  composición: las líneas nuevas son las tenues/difíciles que antes ni se
  emitían; el documento gana de sobra (CER 0.3995→0.1706).
- **Limpia = orden**: ediciones del/ins/sub 978/1074/640 → **752/982/492**
  (espejo: 684/938/259), CER de línea y cobertura intactos (0.0532/94.7 %).
  La brecha de convención fila-mayor contra el espejo se redujo a menos de la
  mitad (+0.0114 → +0.0049) pero NO se cerró: el residuo sigue siendo orden
  (las sub de legere casi duplican las del espejo).
- En `media` ganan las dos palancas a la vez (cobertura 93.2 %→94.1 %, del
  2583→1633).

**Tiempo**: el score "slow" no encareció el pipeline — corrida completa con la
máquina sola: media 3.6 s/pág, mediana 3.3; tanda de repetición idle del
subconjunto fijo: 4.78–4.79 s/pág (vs 5.56–5.57 de la tanda idle de §5;
sesiones distintas, así que solo es afirmable la NO regresión).

### Post-revisión del panel: paquete final y defaults reales (nivel2 on)

El panel dejó 3 hallazgos de código sin corregir; esta subsección documenta
las correcciones y la re-medición que exigían:

1. **Regresión multicolumna del valle X consistente** — corregida con el
   criterio refinado descrito arriba (renglón por fila visual, final de
   columna asimétrico, vía de columnas altas a página entera, guardas de fila
   corta y columna clara). 13 tests de frontera permanentes la fijan.
2. **§10 medido con `LEGERE_NIVEL2=0` cuando el producto shippea nivel2 on**
   — re-medido abajo.
3. **`fusionar_cajas` del tiling 2×2 duplicaba el texto de la junta del
   mosaico** (dos detecciones parciales de la misma línea sobreviven: IoU
   ~0.12 y contención ~0.21, bajo los umbrales del dedupe): corregido de raíz
   en `motores/deteccion.py` — los fragmentos con solape vertical >60 % del
   alto menor y contiguos en la zona de junta se UNEN antes del dedupe
   (`_fusionar_fragmentos_de_junta` + tests unitarios y e2e con la línea
   cruzando la junta). Solo afecta al perfil `maximo`/servidor dedicado (`tiling=True`);
   en estas corridas (perfil `minimo`) es inerte.

**Corrida**: las 172 imágenes × 2 configs con el paquete FINAL congelado
(`_paq_final`, hash `9d8fc5a65ffed06d`), por tandas con `--reanudar`:
`legere-default` (nivel2 off, comparable con las filas wf65/ablaciones) y
`legere-nivel2` (= los DEFAULTS REALES del producto). 2 anomalías de espera
externa (solo tiempos, no textos). Síntesis: `_sintetizar_corr.py` (no publicado) →
`_sintesis_corr.json` sobre `resultados_legere_default_real.json`.

- **Guardia contra wf65 (sin nivel2)**: limpia/leve/media delta de CER micro
  0.00000 — NINGÚN texto cambia; el único texto distinto del paquete final es
  una página fuerte (gt_006) cuyo CER baja 0.1675→0.0864 (la guarda de fila
  corta deshizo un corte en columnas dañino): fuerte −0.0024, global −0.0006.
  La corrección no movió el corpus salvo esa mejora. (El PRIMER intento de
  corrección sí violó la guardia — cambió 7 textos y empeoró fuerte +0.0021 —
  y no entró; evidencia en `_sintesis_corr_intento1.json`.)
- **Defaults reales vs paddle (bootstrap pareado, 1000×, semilla 42)**:
  global **−0.0545** [−0.0770, −0.0334] vs espejo y **−0.0801**
  [−0.1027, −0.0558] vs mejor (ambos significativos); leve −0.0189 y fuerte
  −0.1932 significativos vs espejo; media −0.0107 n.s.; `limpia` sigue
  perdiendo +0.0049 [+0.0002, +0.0096] (p≈0.048) solo contra el espejo.
  Las conclusiones de §10 no cambian con el escalafón activo.
- **Embudo del disparador con defaults reales**: `prop_conf_baja > 0.35` se
  ABRE en 5/172 páginas (4 fuertes + 1 media, 0.36–0.47); la guardia de no-op
  salta 2 (la receta agresiva no cambia la imagen); el reintento CORRE en 3;
  GANA en 1 (una fuerte — el único texto del corpus que cambia por nivel2,
  CER de fuerte −0.0006 micro). El umbral de tiempo (15 s) no descartó
  ninguna.
- **Costo del nivel2 con defaults reales (tiempos afirmables)**: +2.1–2.6 s
  en CADA UNA de las 3 páginas donde corre (delta pareado por página entre
  configs, corrida única; consistente con el techo REPS-IDLE forzado de §6,
  +1.9 s/pág) y ~0 en las 167 restantes (el disparador es una comparación
  sobre el resumen ya calculado). Amortizado sobre el corpus: ≈ +0.04 s/pág.
  Las medias de corrida única entre configs (4.04 vs 3.67 s/pág) NO son un
  delta afirmable — ventanas de contención distintas (§9.5).

### Veredicto actualizado (honesto)

**En este corpus, legere con los DEFAULTS REALES del producto (paquete final
post-revisión, nivel2 on) es MÁS preciso que ambas configs de paddle en el
CER global con significancia (espejo −0.0545, mejor −0.0801) y solo pierde
`limpia` contra el espejo por +0.0049 (p≈0.048, brecha reducida a menos de la
mitad; en WER limpia también pierde por ~+0.003) — con DOS asteriscos: el de
§9.1 (el corpus fue filtrado con legere como juez, así que «más preciso que
Paddle» a secas aún exige replicarlo con GT de juez neutro; lo que el sesgo
NO puede explicar es la mejora antes→después, mismo corpus para ambos
estados) y el de §9.8 (el corpus no contiene multicolumna: el orden en esas
páginas se valida con los tests de frontera, no con estas cifras).**

Salidas numéricas: `benchmark/fase0/_sintesis_wf65.json` (corrida wf65) y
`benchmark/fase0/_sintesis_corr.json` (paquete final + defaults reales,
vigente), con corridas en `resultados_legere_wf65.json` y
`resultados_legere_default_real.json` (gitignorados). La suite quedó en
**359 passed + 2 skipped** (en las mejoras de orden y recall: +5 tests de orden, +4 de detección, y
la fixture e2e del nivel 2 recalibrada de blur 1.2 a 1.4 — con el score slow
el detector lee mejor la página borrosa sintética y `prop_conf_baja` caía a
0.33, bajo el disparador que el test necesita como precondición; en la
post-revisión: +8 tests de frontera de orden — casos A/B/D del revisor,
guardas de formulario y límites declarados — y +4 de la fusión de junta del
tiling, uno e2e con modelo real).

## 11. Reproducir

```powershell
.venv\Scripts\python.exe benchmark\fase0\construir_corpus.py      # corpus semilla 42
.venv\Scripts\python.exe benchmark\fase0\correr_legere.py         # 4 configs legere
.venv-paddle\Scripts\python.exe benchmark\fase0\correr_paddle.py --config espejo
.venv-paddle\Scripts\python.exe benchmark\fase0\correr_paddle.py --config mejor
.venv\Scripts\python.exe benchmark\fase0\exp_nivel2.py            # escalafón + sauvola
.venv\Scripts\python.exe benchmark\fase0\exp_nivel2.py --solo-tiempos --reps-tiempo 3  # costo nivel2/sauvola (REPS-IDLE; --configs X parte la tanda en procesos cortos y fusiona)
.venv\Scripts\python.exe benchmark\fase0\medir_ram_arranque.py --reps 3  # RAM pico + carga (§5/§8.3)
.venv\Scripts\python.exe benchmark\fase0\sintetizar.py            # este informe (§2-§8)

# §10 (posterior a las mejoras de orden y recall): re-corrida completa de legere-default + síntesis head-to-head
.venv\Scripts\python.exe benchmark\fase0\correr_legere.py --paquete benchmark\fase0\_paq_wf65 ^
    --configs legere-default --salida benchmark\fase0\resultados_legere_wf65.json ^
    --jsonl benchmark\fase0\resultados_legere_wf65.jsonl --sin-repeticiones   # por tandas: --n 15/--n 30/completo con --reanudar
.venv\Scripts\python.exe benchmark\fase0\_sintetizar_wf65.py   # no publicado

# §10 post-revisión: paquete FINAL en ambos estados (nivel2 off + defaults reales)
.venv\Scripts\python.exe benchmark\fase0\correr_legere.py --paquete benchmark\fase0\_paq_final ^
    --configs legere-default,legere-nivel2 --salida benchmark\fase0\resultados_legere_default_real.json ^
    --jsonl benchmark\fase0\resultados_legere_default_real.jsonl --sin-repeticiones --reanudar  # por tandas: --configs uno a uno con --n 20 y luego completo
.venv\Scripts\python.exe benchmark\fase0\_sintetizar_corr.py   # no publicado
```

Salidas numéricas completas: `benchmark/fase0/sintesis_fase0.json` (§2-§8),
`benchmark/fase0/_sintesis_wf65.json` (§10) y
`benchmark/fase0/_sintesis_corr.json` (§10 post-revisión, vigente) —
gitignorados; derivados de documentos reales.

## 12. Lenguaje: beam search + KenLM es-legal + hotwords (jun 2026)

> **CIFRAS VIGENTES EN §12.1.** La auditoría de la revisión del beam, jun
> 2026) encontró que esta corrida se midió con un bug de decodificación
> activo (pyctcdecode degeneraba el beam al greedy en ~1/3 de las dudosas:
> LM y hotwords muertos en esas líneas, §12.1) y que dos afirmaciones de
> esta sección eran falsas u obsoletas (el «caso de oro» como justificación
> del default y el «hash final del repo»). Las tablas de abajo se conservan
> como registro histórico de la decisión; los números que valen para el
> código actual son los de §12.1.

Mide la F4 sobre la MISMA referencia de §10 (paquete final, defaults reales,
nivel2 on: CER global **0.0674**) con el LM es-legal real
(`modelos/lm/es_legal_4gram.bin`, 4-gram 51 MB, perplejidad 61.2; manifest al
lado) enchufado por la vía del producto: `Perfil.lm_ruta` se resuelve hacia
`modelos/lm/` si el artefacto existe y el .bin se carga PEREZOSAMENTE la
primera vez que el beam corre (`api._asegurar_beam`; con beam off jamás toca
RAM). `LEGERE_LM` pisa en runtime (`0` = sin LM, otro valor = ruta).

**Metodología**: corpus GT completo (las mismas 172 imágenes), paquete
congelado `_paq_wf7` (hash `86b2a6e1ed7e6aec`), por tandas reanudables
(`correr_wf7.py`); síntesis con la misma vara (`metricas.py`, bootstrap
pareado por documento 1000×, semilla 42) en `_sintetizar_wf7.py` (no publicado) →
`_sintesis_wf7.json`. **Guardia de identidad**: el paquete de lenguaje con beam off
reproduce la referencia en las 172/172 páginas (texto Y confianzas por línea
idénticos) — todos los cambios del paquete son inertes con beam off, la
referencia es comparable sin re-correrla. *(Corregido en la revisión del beam)* Esta sección
afirmaba «el único diff posterior a la medición es la resolución del default
en `perfiles.py` (hash final del repo `a43a5a2b345233b2`)»: ese hash quedó
obsoleto el mismo mes — se registró ANTES de añadir el bloque «Beam + LM» de
`legere info` (`cli.py`, 4 líneas de presentación), así que hubo DOS diffs
post-medición, no uno. La trazabilidad vigente (paquete de la revisión del beam, hash y puente
re-verificado) está en §12.1.

### La poda que importaba: `TOKEN_MIN_LOGP` −9 → −5

El primer intento midió con el piso de poda ampliado a −9 (calibrado sobre
juguetes para dar alcance al rescate por hotword) y los datos lo refutaron:
en las dudosas REALES (distribuciones planas de fotocopias) el beam costaba
**~2.2 s/pág** y **alucinaba texto desde ruido puro** ("LEY LEY LEY LEY LEY"
desde una línea que el greedy lee vacía, 1.6 s esa línea: el boost arma
hotwords con frames blank). Con el default de pyctcdecode (−5) la misma
línea devuelve `""` en 1 ms. Barrido del piso (rescate del glifo ambiguo
real / alucinación / costo): la alucinación empieza en −6.5 y el "rescate"
de la mezcla 0.5 exigía −9 porque ahí el modelo NO duda (p(Q)=0.9997,
p(O)=0.0002) — pisar una certeza de 0.9997 no es rescate. Los rescates
legítimos (p al alcance: 0.05–0.4) funcionan con −5. El piso quedó en −5 y
el test del modelo se recalibró a la mezcla 0.4 (la del e2e), donde el
modelo duda de verdad. La corrida con −9 quedó archivada en
`resultados_wf7_tokenlogp9.jsonl` (64 imágenes: delta CER −0.00003, es
decir, ni la versión cara movía el CER).

### CER micro vs la referencia (172 imágenes; media+fuerte = 86) — HISTÓRICO, superado por §12.1

| config | global | limpia | leve | media | fuerte | WER global |
|---|---|---|---|---|---|---|
| referencia (§10 defaults reales) | 0.0674 | 0.0313 | 0.0288 | 0.0417 | 0.1677 | 0.1270 |
| beam-dudosas + LM + hotwords base (112) | 0.0672 | 0.0313 | 0.0289 | 0.0417 | 0.1669 | 0.1269 |
| beam-dudosas + LM sin hotwords | **0.0672** | 0.0313 | 0.0289 | 0.0417 | **0.1668** | 0.1269 |
| referencia SOLO media+fuerte | 0.1047 | — | — | 0.0417 | 0.1677 | 0.1818 |
| beam-siempre + LM + hotwords (m+f) | 0.1094 | — | — | 0.0439 | 0.1748 | 0.1870 |

### Bootstrap pareado (1000×, semilla 42; delta = config − referencia, negativo = mejora) — HISTÓRICO, superado por §12.1

| pareja | conjunto | delta | IC95 | ¿significativo al 5 %? |
|---|---|---|---|---|
| dudosas+LM+hw vs ref | global | −0.00015 | [−0.00040, +0.00004] | no (p≈0.16) |
| dudosas+LM+hw vs ref | fuerte | **−0.00075** | [−0.00165, −0.00008] | **sí, mejora** (p≈0.032) |
| dudosas+LM+hw vs ref | leve | +0.00015 | [+0.00000, +0.00050] | no |
| dudosas+LM sin hw vs ref | global | −0.00018 | [−0.00043, +0.00002] | no (p≈0.078) |
| dudosas+LM sin hw vs ref | fuerte | **−0.00089** | [−0.00178, −0.00018] | **sí, mejora** (p≈0.014) |
| dudosas con hw vs sin hw | global | +0.00004 | [+0.00000, +0.00011] | no — los hotwords base no añaden nada aquí |
| siempre vs ref (m+f) | global m+f | **+0.00468** | [+0.00172, +0.00856] | **sí, EMPEORA** |
| siempre vs ref (m+f) | media | **+0.00224** | [+0.00016, +0.00607] | **sí, EMPEORA** (p≈0.012) |
| siempre vs ref (m+f) | fuerte | **+0.00713** | [+0.00288, +0.01194] | **sí, EMPEORA** |

### Costo atribuible del beam (`tiempos_ms["beam"]`, medido dentro del pipeline) — HISTÓRICO, superado por §12.1

| config | amortizado | fuerte (media / p95 / máx) | líneas dec/cambiadas |
|---|---|---|---|
| dudosas + LM + hw | **17.7 ms/pág** | 61 / 249 / 333 ms | 176 / 85 |
| dudosas + LM sin hw | 15.8 ms/pág | 56 / 234 / 267 ms | 176 / 85 |
| siempre + LM + hw (m+f) | 170.1 ms/pág | 207 / 398 / 716 ms | 3878 / 465 |

*(Anotado en la revisión del beam)* Estos `beam_ms` son de **corrida única por página**: la
re-medición ×3 de §12.1 observó dispersión intra-página de hasta 67 %
((máx−mín)/mediana; media 21 %) — el margen contra el presupuesto (≪ 500 ms)
la absorbe de sobra, pero p95/máx de UNA corrida no son característicos. La
carga del LM, declarada aquí "~0.3 s", midió 0.38–0.43 s por proceso en
la revisión del beam (×5 procesos; el kenlm crudo es ~0.014 s, el resto es el build del
decoder). Por qué "dudosas" casi no movía el CER en esta corrida: de las 85
líneas que el beam reescribía, **82 seguían dudosas** (el LM elige otro texto
pero la probabilidad CTC honesta sigue bajo el umbral → el texto del producto
no las ve) y solo 4 entraban a la capa confiable; el texto final cambiaba en
6/172 páginas. Es el comportamiento diseñado: la confianza reportada es la
del texto elegido, el rescate no se disfraza de certeza. (En §12.1, con el
beam corregido, son 163 reescritas / 154 siguen dudosas / 7 confiables /
texto cambia en 7 páginas.)

### Por qué "siempre" EMPEORA (refutado como default)

79/86 textos cambian y el CER sube con significancia en media Y fuerte. El
modo de fallo dominante (verificado en páginas SINTÉTICAS del corpus): el LM
**come los espacios alrededor de tokens fuera de su vocabulario** — códigos,
NITs, apellidos ("NIT 9xx.xxx.xxx-x" → "NIT9xx…", "NOMBRE APELLIDO" pegados)
— porque el scoring de frontera de palabra penaliza los OOV; también
"normaliza" líneas ilegibles hacia español fluido que no es lo que dice la
página. Hay reparaciones reales ("NTT" → "NIT", tildes/conformidad), pero el
neto es claramente negativo. Decodificar TODO con LM es dañino en este
dominio: los documentos legales están llenos de identificadores que ningún
LM general conoce.

### Hotwords de TAREA (extracción dirigida): donde el beam sí brilla

Los 112 hotwords base del dominio casi no tocan el corpus GT (delta n.s.,
2 páginas). Su valor medido está en la extracción con vocabulario de
DOCUMENTO (`tests/test_hotwords_extraccion.py`, 5 páginas sintéticas con
entidades degradadas por superposición de glifo Q/O, mezcla 0.4):

| modo | entidades correctas |
|---|---|
| beam="siempre" SIN hotwords (LM solo) | 1/5 (solo una palabra frecuente que el LM conoce) |
| beam="siempre" + hotwords del documento | **5/5** (incluido el apellido QSPINA→OSPINA, invisible para cualquier LM) |
| beam="dudosas" (default), con o sin hotwords | 0/5 — las lecturas erradas-confiadas (≈1.0) jamás llegan al beam |

El patrón de uso queda fijado por los tests: extracción dirigida =
`Legere(beam="siempre")` + `analizar(..., hotwords=[entidades conocidas])`
sobre las páginas objetivo; el default global protege el caso general.

### Decisión del default (criterio: mejora CER sin empeorar > 0.002 ninguna variante; presupuesto dudosas ≤ +0.5 s/pág)

**`Perfil.beam` se resuelve a `"dudosas"` SOLO si pyctcdecode Y el LM
es-legal están instalados** (`perfiles._resolver_beam`, espejo de la política
INT8: capacidad + artefacto); sin alguno queda `"off"`. *(Corregido en
la revisión del beam)* La justificación original de ese «off» — «sin LM el beam sin
hotwords reproduce al greedy (caso de oro: gasto sin ganancia)» — **era
falsa**: la identidad beam==greedy solo vale en líneas nítidas (es el test
del MAPEO de labels); en las dudosas reales el beam sin LM DIVERGE del
greedy (suma de alineaciones + poda vs argmax por frame) y puede cambiar el
texto confiable (§12.1). La justificación corregida del default `"off"` sin
LM: **es una config con costo real y SIN MEDIR en el corpus** — no se activa
sin datos, igual que todo lo demás. pyctcdecode sigue siendo dependencia
opcional (`pip install pyctcdecode`, extra `beam`; el wheel de kenlm para Windows
no se publica). Sobre el criterio de entrada: esta corrida (histórica) lo
daba por cumplido con significancia en `fuerte`; la re-medición con el beam
corregido (§12.1) conserva la dirección pero PIERDE la significancia — la
decisión re-evaluada vive allí. `"siempre"` queda refutado como default (en
§12.1 con más fuerza) y documentado como herramienta de extracción con
hotwords de tarea. Overrides: `Legere(beam=...)` y `LEGERE_BEAM`
(off/dudosas/siempre, `0`=off).

## 12.1. Revisión del beam: bug de decodificación corregido y re-medición (jun 2026) — VIGENTE

Una auditoría adversarial del paquete de lenguaje dejó 4 hallazgos verificados; este apartado
documenta las correcciones de raíz y la re-medición que exigían.

### El bug: pyctcdecode adivinaba el formato de la matriz y degeneraba el beam EN SILENCIO

`decode_beams` de pyctcdecode 0.5.0 decide si la entrada son probabilidades
o logits con `math.isclose(suma_fila.media(), 1)` (rel_tol 1e-9,
`decoder.py:590`). `_decodificar_completo` le pasaba PROBABILIDADES: cuando
la suma float32 se desvía más de 1e-9 (cosa que la salida softmax real hace
a menudo), la matriz caía en la rama de trabajo — un softmax SOBRE
probabilidades — que con 504 clases comprime todos los log-probs a
≈ log(1/504) ≈ −6.2 < `TOKEN_MIN_LOGP=−5`: **solo sobrevivía el argmax por
frame, el beam degeneraba al greedy y LM/hotwords morían sin ningún aviso**.
Medido sobre los modelos reales:

- **FP32** (esta equipo portátil, la corrida de §12): en 6 páginas instrumentadas,
  **143/272 matrices** fallan el isclose y, en las dudosas (las que el modo
  "dudosas" decodifica), **19/53 (36 %)** — la corrida histórica de §12 midió
  un beam degenerado en ~⅓ de sus líneas. (La auditoría había muestreado
  12/12 en la rama buena: la muestra era de líneas nítidas; las planas son
  las que fallan.)
- **INT8 real** (`latin_PP-OCRv5_rec_mobile_int8.onnx`, forzado en equipo portátil):
  4/6 matrices fallan — y es la configuración AUTOMÁTICA del objetivo de
  producción (VNNI + artefacto + beam default): allí la mejora del beam se
  evaporaba de forma intermitente y silenciosa.
- El síntoma del bug (beam==greedy) es EXACTAMENTE lo que el «caso de oro»
  de la suite afirmaba como comportamiento esperado — por eso ningún test lo
  veía.

**Corrección de raíz** (`motores/decodificacion.py`): a `decode_beams` se le
entregan **log-probs explícitos** (`np.log(np.clip(probs, 1e-15, 1.0))`,
espejo del `MIN_TOKEN_CLIP_P` de pyctcdecode); para log-probs verdaderos la
rama de trabajo es identidad (logsumexp≈0) y el fork del isclose deja de
decidir nada; `probs` lineales se conservan para las confianzas de
`_alinear_frames`. Verificado: el rescate por hotword del glifo ambiguo
sobrevive idéntico con suma ×(1+1e-6) (antes moría) y, por la vía INT8 real,
las 4 matrices desviadas decodifican igual que las exactas. Tests nuevos:
`test_rescate_por_hotword_sobrevive_suma_inexacta_int8` (regresión, geometría
real de 504 clases) y `test_beam_sin_lm_diverge_del_greedy_en_distribucion_plana`
(documenta la divergencia para que la suite no vuelva a fijar la identidad
como invariante).

### El «caso de oro» no es invariante: beam sin LM ≠ greedy en dudosas reales

La afirmación «sin LM el beam sin hotwords reproduce al greedy» (usada para
justificar el default y repetida en docstrings y documentación) **es falsa en la
población que el modo "dudosas" procesa**: re-ejecutando el paquete corregido
con `beam="dudosas"` + `LEGERE_LM=0` sin hotwords sobre 7 páginas del corpus
(4 fuertes + limpia/media/leve), el beam reescribe **24/26 dudosas fuertes**
decodificadas (gt_005 9/10, gt_009 5/5, gt_024 3/4, gt_033 7/7) y **cambia el
texto confiable final en 3/7 páginas** (la suma de alineaciones produce texto
y confianza distintos, que pueden cruzar el umbral 0.5 en cualquier
dirección). En líneas nítidas la identidad sí vale (distribuciones picudas:
la mejor alineación domina) — el caso de oro de la suite quedó re-acotado a
lo que de verdad verifica: el MAPEO de labels. Todas las menciones se
reformularon (docstrings de `decodificacion`/`api`/`perfiles`, la documentación,
esta sección).

### Re-medición completa con el beam corregido (paquete `_paq_wf71`)

Mismo aparato que §12 (172 imágenes, misma referencia §10, misma síntesis
bootstrap): **guardia de identidad 172/172** (beam off explícito — en este
paquete `Legere()` ya resuelve el default a "dudosas", así que la guardia lo
apaga — reproduce texto Y confianzas de la referencia: el arreglo es inerte
con beam off). Con el LM ahora vivo en TODAS las seleccionadas, el beam
reescribe 163/176 líneas (antes 85/176).

| config | global | limpia | leve | media | fuerte | WER global |
|---|---|---|---|---|---|---|
| referencia (§10 defaults reales) | 0.0674 | 0.0313 | 0.0288 | 0.0417 | 0.1677 | 0.1270 |
| beam-dudosas + LM + hotwords base | 0.0672 | 0.0313 | 0.0288 | 0.0416 | 0.1672 | 0.1268 |
| beam-dudosas + LM sin hotwords | 0.0672 | 0.0313 | 0.0288 | 0.0417 | 0.1671 | 0.1268 |
| referencia SOLO media+fuerte | 0.1047 | — | — | 0.0417 | 0.1677 | — |
| beam-siempre + LM + hw (m+f) | 0.1096 | — | — | 0.0422 | 0.1771 | — |

Bootstrap pareado (1000×, semilla 42; delta = config − referencia):

| pareja | conjunto | delta | IC95 | ¿significativo al 5 %? |
|---|---|---|---|---|
| dudosas+LM+hw vs ref | global | −0.00014 | [−0.00033, +0.00001] | no (p≈0.074) |
| dudosas+LM+hw vs ref | fuerte | −0.00051 | [−0.00128, +0.00007] | **no** (p≈0.104) |
| dudosas+LM sin hw vs ref | global | −0.00013 | [−0.00033, +0.00002] | no (p≈0.102) |
| dudosas+LM sin hw vs ref | fuerte | −0.00053 | [−0.00131, +0.00002] | **no** (p≈0.080) |
| dudosas con hw vs sin hw | global | −0.00001 | [−0.00004, +0.00002] | no — hotwords base siguen neutros |
| siempre vs ref (m+f) | global m+f | **+0.00496** | [+0.00246, +0.00776] | **sí, EMPEORA** |
| siempre vs ref (m+f) | fuerte | **+0.00942** | [+0.00447, +0.01509] | **sí, EMPEORA** |

**Lo que cambia respecto de §12 — dicho sin maquillaje**: con el beam
corregido, la mejora de `fuerte` **pierde la significancia** (−0.0005,
p≈0.08–0.10, frente a −0.0007/−0.0009 con p≈0.03/0.014 de la corrida con el
bug — la ironía es que el beam a medias medía «mejor»). Nada empeora (techo
+0.00001 por variante, muy bajo el 0.002 del criterio) y la dirección es
consistente hacia mejora, pero **el default ya NO puede venderse como
«mejora fuerte con significancia»**: queda como «no daña nada medible,
tendencia n.s. a mejorar, y habilita hotwords/rescate por ~21 ms/pág» — se
conserva con esa justificación (el valor demostrado del mecanismo sigue
siendo la extracción dirigida: hotwords de tarea 1/5 → 5/5, que no dependen
de esta cifra). `"siempre"` queda refutado con MÁS fuerza que antes (fuerte
+0.0094, SIG: con el LM vivo en todas las líneas come más espacios
alrededor de OOV). De las 163 líneas reescritas, 154 siguen dudosas, 7
entran a la capa confiable y el texto final cambia en 7/172 páginas.

### Tiempos con repeticiones (corrige la corrida única de §12)

`medir_imagen` medía cada página UNA vez. Re-medición de las 43 fuerte ×3
repeticiones (procesos separados, beam-dudosas+LM+hw, código corregido):

- beam_ms por rep: media 70.5 / 71.1 / 69.7 ms; **sobre medianas por página:
  media 68.5 / p95 257 / máx 325 ms** (la corrida única de la tabla de §12
  daba 61 / 249 / 333 — mismo orden, pero ahora con respaldo).
- **Dispersión intra-página entre reps idénticas: media 21 %, máx 67 %**
  ((máx−mín)/mediana) — los beam_ms de corrida única no son característicos
  por página; el presupuesto (≪ 500 ms) los absorbe igual.
- Amortizado sobre el corpus completo (corrida de la revisión del beam): **21.2 ms/pág** con
  hotwords, 20.1 sin (≈ +3–4 ms sobre la corrida con bug: el LM ahora
  trabaja de verdad en más líneas). `siempre` (m+f): 214.5 ms/pág.
- Carga del beam+LM por proceso: **0.38–0.43 s** medida ×5 (la cifra
  «~0.31 s» de §12 era de una sola medición; el kenlm crudo es ~0.014 s, el
  resto es el build del decoder de pyctcdecode).
- Las medias de pared entre corridas siguen sin ser delta afirmable (§9.5):
  entre tandas de esta misma re-medición la media de pared del corpus varió
  >30 % con código idéntico.

### Trazabilidad (corrige el hash obsoleto de §12)

- Las corridas de la revisión del beam se midieron con el paquete congelado hash
  `e095963e075ee653`. Tras la síntesis hubo UN diff de texto (docstrings de
  `perfiles.py`/`api.py`/`decodificacion.py`/`cli.py`: la frase «mejora
  fuerte con significancia» dejó de ser cierta y los punteros pasaron a
  §12.1; cero cambios de código). A diferencia de §12, el diff se declara,
  el paquete se RE-congeló y se re-verificó: **hash final del repo ==
  `_paq_wf71` == `f4aeb67ad87763cd`**, que reproduce bit-exacto (texto Y
  confianzas por línea) los registros medidos — `beam-dudosas` 8/8 páginas,
  guardia beam-off 6/6 vs referencia §10 (la guardia completa 172/172 corrió
  con el paquete de medición; los diffs posteriores son solo docstrings). El
  congelado histórico `_paq_wf7` sí casa con su hash documentado
  (`86b2a6e1ed7e6aec`).
- Historia del hash roto de §12: `a43a5a2b345233b2` correspondía al repo con
  el `cli.py` del paquete congelado — el bloque «Beam + LM» de `legere info`
  se añadió DESPUÉS de registrarlo; quedaron DOS diffs no documentados
  (perfiles.py + cli.py). Mitigante verificado entonces: cli.py es
  presentación pura (el runner jamás lo importa).
- **Puente re-verificado**: `Legere()` puro del repo actual (defaults
  resueltos, sin kwargs) reproduce bit-exacto los registros
  `beam-dudosas-sinhw` de la revisión del beam en 8/8 páginas sondeadas, incluidas las
  sensibles (gt_005/gt_009/gt_028/gt_031).
- Sigue sin haber `git init` (decisión pendiente del usuario): el hash de
  paquete es la única ancla de identidad de código — por eso se exige
  hash == repo al cierre y diffs declarados con re-verificación.

### Reproducir (§12.1)

```powershell
# guardia + 3 configs con el paquete corregido (por tandas reanudables)
.venv\Scripts\python.exe benchmark\fase0\correr_wf7.py --paquete benchmark\fase0\_paq_wf71 ^
    --configs beam-off-guardia,beam-dudosas,beam-dudosas-sinhw,beam-siempre ^
    --salida benchmark\fase0\resultados_wf71.json --jsonl benchmark\fase0\resultados_wf71.jsonl --reanudar
.venv\Scripts\python.exe benchmark\fase0\_sintetizar_wf7.py --entrada benchmark\fase0\resultados_wf71.json ^   # no publicado
    --salida benchmark\fase0\_sintesis_wf71.json
.venv\Scripts\python.exe benchmark\fase0\_check_guardia_wf71.py            # identidad 172/172   # no publicado
.venv\Scripts\python.exe benchmark\fase0\_remedir_beam_fuerte.py --rep 1   # (y 2, 3) + --sintetizar   # no publicado
.venv\Scripts\python.exe benchmark\fase0\_audit_wf7_rerun.py --modo golden --paquete benchmark\fase0\_paq_wf71 ^   # no publicado
    --claves gt_005__fuerte,gt_009__fuerte,gt_024__fuerte,gt_033__fuerte   # divergencia sin LM
.venv\Scripts\python.exe benchmark\fase0\_audit_wf7_rerun.py --modo defaults --resultados benchmark\fase0\resultados_wf71.json ^   # no publicado
    --claves gt_001__limpia,gt_003__media,gt_005__fuerte,gt_009__fuerte,gt_021__leve,gt_024__fuerte,gt_028__fuerte,gt_031__fuerte
.venv\Scripts\python.exe benchmark\fase0\_audit_corr_isclose_fp32.py       # 143/272 y 19/53 del isclose   # no publicado
.venv\Scripts\python.exe benchmark\fase0\_audit_corr_int8.py               # 4/6 INT8 + rescate vivo   # no publicado
```

Salidas numéricas: `benchmark/fase0/_sintesis_wf71.json`,
`resultados_wf71.json`/`.jsonl`, `_remedir_beam_fuerte.jsonl` —
gitignorados; derivados de documentos reales.

### Reproducir (§12)

```powershell
# corridas por tandas (reanudables); el LM entra por Perfil.lm_ruta
.venv\Scripts\python.exe benchmark\fase0\correr_wf7.py --configs beam-off-guardia --n 6
.venv\Scripts\python.exe benchmark\fase0\correr_wf7.py --configs beam-dudosas --n 20
.venv\Scripts\python.exe benchmark\fase0\correr_wf7.py --configs beam-dudosas --reanudar
.venv\Scripts\python.exe benchmark\fase0\correr_wf7.py --configs beam-dudosas-sinhw --reanudar
.venv\Scripts\python.exe benchmark\fase0\correr_wf7.py --configs beam-siempre --reanudar
.venv\Scripts\python.exe benchmark\fase0\_sintetizar_wf7.py   # tablas + _sintesis_wf7.json   # no publicado
.venv\Scripts\python.exe -m pytest -q tests\test_hotwords_extraccion.py   # extracción 1/5 -> 5/5
```

Salidas numéricas: `benchmark/fase0/_sintesis_wf7.json` y corridas en
`resultados_wf7.json`/`.jsonl` (+ `resultados_wf7_tokenlogp9.jsonl`, el
intento con piso −9) — gitignorados; derivados de documentos reales. La
suite quedó en **586 passed + 2 skipped** (+1 test de resolución del LM,
+2 de extracción con hotwords; el rescate del glifo ambiguo recalibrado a
mezcla 0.4).

# Verificación independiente — grupo Expediente (18-oct-2026)

Verificación independiente de quien construyó las funciones. Datos generados aparte (otras fuentes, estilos y semillas),
chequeo con páginas reales del corpus (SOLO LECTURA; nada real en el repo, en consola solo conteos), CLI con entrada
hostil. Evidencia con datos reales en `benchmark/salidas/verificacion/expediente/` (gitignorada).

| Función | Reportado | Re-medido (datos nuevos) | Chequeo real | e2e CLI | Veredicto |
|---|---|---|---|---|---|
| Anclaje | estricto P/R 1.00/1.00 limpio y degradado; fuerte R 0.80 | 166 presentes (3 formatos), 193 alterados, 72 fabricados. Limpio: R 1.000, 0 alterados aceptados, 0 fabricados. Degradado: R 0.970 estricto / 0.988 laxo, 0 aceptados. Fuerte (blur 2.0, ruido 22, JPEG 25): R 0.663 / 0.759, P estricta 0.98 | no repetido (el brief no lo pedía) | `ubicar` unicode OK; valor de 5000 caracteres rechazado en español | **Verificado** (la cifra «fuerte» es peor que la reportada con otro generador) |
| Calidad por página | P/R 1.00; AUC 1.0; duplicadas 7/7, 0 FP | 66 páginas, 6 fuentes: 0/6 limpias con aviso; causa esperada detectada en ruido 6/6, contraste 6/6, giro 6/6, torcida 6/6, cortada 6/6, poca resolución 6/6, borrosa 5/6; en blanco (limpia, ruido, reverso fantasma) 18/18; AUC CER>0.10 = 1.000 (6 mal, 36 bien); duplicadas 2/2, plantilla con otras cifras 0 FP | — | `ocr --resumen` sin trazas | **Verificado**, con un hallazgo: una página muy desenfocada (σ 4.5, CER ~1) quedó `en_blanco`/`omitir` (1/6) |
| Foliación | lectura P 0.997 R 0.929 (real sobre PIL) | 27 documentos × 10 págs con estilos nuevos («Pág. n», «[n]», «— n —», «Hoja n de N», «p. n», n/N, desnudo): 240/240 folios correctos, cobertura 1.000, 0 inventados en docs sin folio; salto 3/3, desorden 3/3, total distinto 3/3, anexo que reinicia 3/3 sin falso aviso, repetido con desplazamiento 3/3, limpios 6/6 sin aviso; **repetido aislado (una página copia el folio anterior) 0/3 como aviso**: sale solo como `lectura_dudosa` (info) 3/3 | 147 páginas reales, 20 PDFs: 94 con folio leído; por documento 12 ok, 1 con avisos, 7 sin folios. Conteo visual no completado (montajes en `foliacion_real/`) | `ocr --resumen` unicode/mezcla OK | **Verificado** (lectura); el repetido aislado queda como informativo |
| Códigos QR/barras | 1.00 en limpio/giro/ruido; duro bajo | Code 39, Code 128-B y EAN-13 con codificadores propios, QR con cv2 (niveles ECC L-H), Data Matrix/PDF417 con el escritor de zxing (circular): limpio ortogonal 13/13 todas; desenfoque 10-13/13; perspectiva+JPEG35+contraste 4-7/13; con mancha 18 %: 0-3/13. Giro libre 0-359: 1-3 de 3 limpio. 0 lecturas con texto distinto de las legítimas salvo EAN-13 fantasma en fondos de rayas paralelas (15 en ~380 págs) y 4/20 páginas de bloques tipo texto. Texto con fuentes reales: 0 espurios en 40 págs | 479 págs reales: 3 lecturas (2 QR, 1 Code 128). Contraste con cv2.QRCodeDetector: 17 candidatos, vistos a ojo: solo 1 era un QR (el que zxing leyó); 0 QR perdidos | cortes/ocr con códigos corruptos: sin lecturas ni traza | **Verificado**; riesgo: EAN-13 espurios en patrones de rayas regulares |
| Casillas | recall 0.987 (banco propio) | Generador nuevo (trazos con temblor, glifos ☑✓X, círculos, tenues, JPEG). Detector solo, núcleo (vacía, X, visto, relleno): detección 0.82, estado correcto 0.78. En pipeline con líneas OCR: detección 0.70 y estado 0.66 (vacía 20/20 de las leídas, marcada 80-90 %). Tachón horizontal 3 rayas: casi siempre mal. Sin casillas en texto: 0 FP con el detector y 0 en pipeline | — | `--casillas` sobre PDF vacío: error limpio | **Parcial**: 0.987 no generaliza. Causa localizada: `_parte_de_palabra` descarta casillas con una X/«O» leída por el OCR (quitar el filtro sube detección en pipeline de 0.67 a 0.80 y a 0.98 en celdas limpias, pero aparecen 8 FP en 12 págs de texto con O/Q/0). Tachado solo medido en garabato, no en rayas |
| Firmas visuales | 32 págs sintéticas 1.00; real 60 págs sin etiquetas (2 si, 36 no, 7 dudoso de 45 rótulos) | No re-medido en sintético | 479 págs reales (91 PDFs, últimas 6 de cada uno): 34 rótulos, **30 `no`, 4 `dudoso`, 0 `si`**. Revisión visual de los 34 recortes: de los 30 `no`, 24 estaban realmente sin firma (campos vacíos, celdas con el rótulo de firma, la palabra en prosa) y **6 estaban firmados o con rúbrica/X** (1 firma manuscrita clara; 5 de un mismo formato con iniciales y una X junto al rótulo de firma). De los 4 `dudoso`, 2 estaban firmados (firma con sello; firma sobre un rótulo de verificación), 1 era una X y 1 una tabla sin firma. Ninguna firma real se marcó `si` (recall de `si` 0 de ~9) | `ocr --firmas-visuales` unicode OK | **Parcial/refutado en lo real**: el «0 firmas» y «36 no» eran sospechosos con razón: la mayoría de `no` son campos vacíos legítimos, pero la detección de firma manuscrita real falla (rúbricas, firmas sobre línea o cerca de otras figuras). El 1.00 sintético no generaliza |
| Partir lote | sintético F1 0.958; real construido 0.771 | Sintético nuevo (4-6 docs, 40 % con anexo que reinicia, reversos en blanco): **P 0.635 R 0.753 F1 0.689**; los 35 falsos cortes caen todos en anexos que reinician; 20 perdidos (documentos sin título/membrete/folio) | Real construido, otras páginas (últimas 6 de 55 PDFs, 60 flujos, semilla 41): P 0.788 R 0.857 **F1 0.821**; sin folio 0.661; sin formato/papel 0.775 | `cortes` vacío/0 bytes/texto/truncado: error en español rc 1; mezcla de tamaños y unicode OK | **Parcial**: lo real confirma (0.82 vs 0.77/0.88); lo sintético con anexos queda lejos de 0.958 (la debilidad conocida pesa mucho si hay muchos anexos) |
| Comparar versiones | F1 limpio 0.857; 0 falsos por ruido nativo-nativo y escaneo-escaneo, 2 nativo-escaneo | — | 10 páginas reales nativas: ediciones inyectadas (cifra, palabra, tramo quitado, línea añadida) recuperadas 39/43 (R 0.91; cifra 15/16, modificado 9/10, quitado 10/10, agregado 5/7) pero **31 falsos** (P 0.56, F1 0.69). Pares SIN cambios: nativo vs escaneo 31 falsos en 10 pares (2-4 por página; con rasterizado limpio, sin degradar, 36 falsos: casi todos «agregado»/«quitado»); escaneo vs escaneo degradado 31 falsos en 10 pares (con rasterizado idéntico, 0) | `comparar` de PDFs de 0/1/mezcla/unicode: OK; vacío o 0 bytes: error limpio rc 1 | **Refutado en lo real**: «0 falsos por ruido» vale para el banco sintético de una columna, no para páginas reales (tablas, letra pequeña, logos): ~3 falsos por página |

## Método

- Generadores propios en este directorio (`_gen.py`, `casillas_v.py`, `codigos_v.py`, `foliacion_v.py`, `anclaje_v.py` (no publicados),
  `calidad_v.py`, `lote_sint_v.py` (no publicados)); no reutilizan los bancos de `benchmark/casillas|codigos|foliacion|...`.
- Real: `codigos_real_v.py`, `foliacion_real_v.py`, `firmas_real_v.py`, `lote_real_v.py`, `comparar_real_v.py` (no publicados).
- e2e: `e2e_cli_v.py` (no publicado; 23 invocaciones de CLI con entrada hostil: 0 trazas de Python, todos los errores en español,
  códigos de salida 0/1). Un PDF de 0 páginas da «no se pudo abrir el PDF» (mensaje correcto en sentido amplio, poco preciso).
- Caveats: el generador de «alterados» de anclaje produjo 2 valores idénticos al original (descartados en el script);
  el escritor de zxing es circular para Data Matrix/PDF417; en comparar el lado «escaneo» es un rasterizado propio
  degradado (desenfoque 1.0-1.5, ruido, JPEG 35-55) y la verdad de una edición se empareja por texto normalizado.

## Reproducir

```
.venv\Scripts\python.exe benchmark\verificacion\expediente\casillas_v.py --n 15 [--pipeline] [--sin-filtro-palabra]   # no publicado
.venv\Scripts\python.exe benchmark\verificacion\expediente\codigos_v.py --n 16   # no publicado
python -I benchmark/con_tope.py --gb 8 -- .venv\Scripts\python.exe benchmark\verificacion\expediente\<script>.py
   foliacion_v.py --n 27 | anclaje_v.py --n 8 | calidad_v.py --fuentes 6 | lote_sint_v.py --n 20   # no publicado
   lote_real_v.py pool --max-pdfs 60 ; lote_real_v.py evaluar --flujos 60 --semilla 41   # no publicado
   comparar_real_v.py --paginas 10 [--nivel 0] | codigos_real_v.py | foliacion_real_v.py | firmas_real_v.py correr   # no publicado
   e2e_cli_v.py   # no publicado
```

## Arreglos (19-oct-2026)

Medido con los scripts del verificador sobre los MISMOS bancos y páginas de ajuste (por eso las cifras «después» son de ajuste, no de confirmación).

| Pieza | Antes | Después (ajuste) | Cambio |
|---|---|---|---|
| Casillas (`_parte_de_palabra`: conserva la X/O suelta y la marca separada por hueco de la palabra contigua) | pipeline, núcleo: detección 0.70, estado 0.66 | detección 0.82 (0.96-1.00 en celdas limpias; la celda tenue+desenfoque+JPEG queda en 0.18); FP en 12 páginas de texto 0 -> 1; 59 páginas reales: 92 -> 92 casillas | el cambio |
| Comparar (anula quitado/agregado cortos iguales; con OCR, 1-2 palabras sueltas o texto corto de cabecera y lecturas de confianza media < 0.95 son `incierto`) | falsos: nativo-vs-editado 31, nativo-vs-escaneo 31, escaneo-vs-escaneo 31; recall de ediciones 0.918 | falsos 14 / 15 / 11; recall 0.918 sin cambio (P 0.56 -> 0.76) | el cambio |
| Firmas visuales (zona hasta 35 % del ancho; lecturas cortas o dudosas no explican la tinta) | 34 rótulos reales: firmas reales 3/9 `dudoso`, 6/9 `no`, 0 `si` | 9/9 `dudoso`; vacíos con `dudoso` 1/25 -> 2/25; sigue sin haber `si` (no hay figura clasificada firma) | el cambio |
| Partir lote (marca «etiqueta + número» no leída como folio: `folio_otra_serie`, anula `serie_cerrada`) | sintético con anexos P 0.635 R 0.753 F1 0.689 | P 0.910 R 0.753 F1 0.824 (los 6 falsos restantes: hoja en blanco antes del anexo; 20 perdidos: documentos sin título/membrete/folio) | el cambio |

Confirmación con semillas 30000+: corrida lanzada pero NO terminada al cerrar (máquina saturada); queda pendiente.


## Segunda verificación (19-oct-2026)

Cuatro arreglos aplicados (queda propuesto el ajuste de casillas para la «O» suelta y el conteo a mano de las casillas nuevas en páginas reales). Palabras de dominio: hecho.

Método: «antes» = versión previa a cada arreglo, en una copia de trabajo aparte; «después» = versión final; generadores nuevos `v2_*.py` en este directorio (semillas 30000+; otras fuentes, estilos y tamaños); IC95 por bootstrap pareado. Corridas bajo `con_tope.py --gb 8`.

| Arreglo | Re-medido (datos nuevos) | Veredicto |
|---|---|---|
| Casillas el cambio (`v2_casillas.py` (no publicado): 69 págs con 1725 casillas en formularios y tablas, glifos ☐☑☒ ✘ ✔ √ x X, 4 DPI, limpia/degradada/tenue) | Detección 0.554 → 0.726 (delta +0.172, IC95 [+0.155, +0.191]); estado correcto 0.515 → 0.675 (+0.159 [+0.143, +0.177]). Limpia 0.63 → 0.84, degradada 0.60 → 0.72, tenue 0.43 → 0.62; tablas 0.61 → 0.82. Glifo de marca 0.34 → 0.68, trazo 0.39 → 0.70; vacías y relleno sin cambio. **Falsos positivos en 16 págs de solo texto con muchas «O», «X», «0»: 1 → 21** (casi todas «O» suelta leída por el OCR; 14 de 21 `dudosa`); en págs con casillas 47 → 51. | **Parcial**: la mejora se sostiene con otro generador (el 0.96-1.00 de celdas limpias no: 0.84 limpia), pero el costo en falsos positivos es mayor que el reportado (0 → 1) con texto adverso. Real (173 págs nuevas, 90 PDFs, solo conteos): 40 → 47 casillas (págs con casillas 26 → 28; `dudosa` 15 → 19, `vacia` 1 → 4, marcadas 21 → 21); verdad no etiquetada. |
| Comparar el cambio (`v2_comparar.py` (no publicado): 16 págs reales nuevas, otro rasterizado 200 dpi + giro, ediciones en Times; 16 págs sintéticas) | Real, nativo vs escaneo editado: falsos 116 → 72 (delta por página −2.75, IC95 [−6.00, −0.06]), precisión 0.326 → 0.446, recall 0.862 → 0.892. Sin cambios, nativo vs escaneo: 123 → 83 falsos (−2.50 [−5.44, −0.12]); escaneo vs escaneo 55 → 31 (−1.50 [−2.62, −0.44]). Los inciertos suben de 7 a 42 y de 61 a 102: parte de lo que se quitó pasó a `incierto`. Sintético (0 falsos antes y después; recall 0.875 sin cambio). | **Verificado en la dirección, no en la magnitud**: reduce falsos de forma significativa, pero quedan ~4-5 falsos por página real (el 0.76 de precisión reportado no se reproduce: 0.45). |
| Firmas el cambio (`v2_firmas.py` (no publicado): 24 págs, 240 rótulos, firma cursiva, rúbrica, iniciales, vacíos, nombre mecanografiado, sellos) | Firmadas con alerta (`si` o `dudoso`): 0.556 → 0.583 (delta +0.028, IC95 [−0.019, +0.074], sin efecto demostrable). Vacías con alerta: 0.136 → 0.167 (+0.030 [+0.008, +0.061], empeora). `si` en vacías 1 → 3 (precisión de `si` 26/27 → 28/31). Rúbricas: 1 → 5 de 19 con alerta. **Causa del empeoramiento localizada**: la zona superior se ensanchó hasta el 35 % del ancho y alcanza la firma del bloque vecino en formularios de dos columnas: campos vacíos con vecino firmado pasan de 0/32 a 3/32 con `si`/`dudoso`. | **Refutado en sintético** (no mejora y introduce falsos `si` por vecindad). Real (46 rótulos en páginas distintas de las del autor, etiquetados a mano en el scratchpad: 7 firmados, 39 vacíos o en prosa): firmados con alerta 4/7 → 7/7 `dudoso`, ninguno `si`; vacíos con `dudoso` 2/33 → 8/39 (los rótulos son los mismos salvo 6 que solo aparecen en la corrida «después»). La alerta sube en ambos lados: sirve para revisión humana, no para decidir. **Parcial en real, refutado como mejora de precisión.** **Arreglo aplicado** (el cambio): la zona del rótulo termina antes de otro rótulo de la misma fila. Sintético: `si` en vacíos 3 → 1, falsa alarma 0.167 → 0.159 (−0.008, IC95 [−0.038, +0.023]), recall de alerta 0.583 sin cambio; real, 40 rótulos comunes: firmados 7/7 `dudoso`, vacíos `dudoso` 5 → 2. Prueba nueva en `tests/test_firmado.py` (38 pasan). |
| Partir lote el cambio (`v2_lote.py` (no publicado): 40 lotes, 7 estilos de etiqueta de anexo, trampa de código de formato en la 1.ª hoja de un documento nuevo) | F1 0.700 → 0.755 (delta +0.055, IC95 [+0.024, +0.088], bootstrap por lote); P 0.649 → 0.750; R 0.759 sin cambio. Falsos 65 → 40, de ellos 39 en hojas de anexo (estilos no cubiertos: `A-1` sin tres letras 12/12 siguen, «Anexo 1 pagina k» 6, «Anexo B - k» 7, «Cuadro k» 6, «Hoja anexa k» 5). Cortes perdidos en documentos con código de formato en el margen: 14 → 17 de 63 (no significativo). | **Parcial**: mejora significativa pero menor que 0.689 → 0.824. **Banco original** (`v2_segbanco.py` (no publicado), semillas 30000+, pool nuevo de 100 documentos por parte, 96 flujos): ajuste F1 0.9708 → 0.9708 y prueba 0.9455 → 0.9455 (idénticos, delta 0.000 [0.000, 0.000]: sin regresión, el banco no tiene anexos sin etiquetar); real construido de `real.py` (no publicado; primeras 6 págs de 93 PDFs, 96 flujos): F1 0.791 → 0.800 (+0.009, IC95 [+0.003, +0.015]), falsos 338 → 297 pero cortes perdidos 56 → 69 (R 0.930 → 0.914). |

Núcleo sin palabras de dominio: `grep -E "CONTRATO|NIT|MUNICIPIO|CDP"` sobre `legereocr/` sin `dominios/` da 4 líneas, todas falsos positivos por subcadena (`NITIDEZ_*` en `calidad.py`, `GC_INIT_WITH_MASK` en `pre/foto.py`); con límite de palabra da 0; los cuatro cambios no añaden ninguna.

Propuesto, no aplicado (casillas): la «O» suelta que el OCR lee con confianza queda como casilla `dudosa` en texto corrido (21 falsos en 16 págs adversas). Una opción pequeña es exigir, para una «O»/«0» suelta, un hueco a ambos lados mayor que el de un espacio normal; no se aplicó porque la medición real no deja ver el tamaño del problema (+7 candidatas sin etiquetar) y cambia el recall de casillas redondas.

## Tercera verificación: firmas (19/20-oct-2026)

Resultado: A verificada con matices; B, causa hallada y arreglo aplicado. Sin hacer: etiquetar a mano las 4 firmas reales que pasan a `si`.

Método: generador NUEVO `v3_firmas.py` (no publicado; semillas 40000+, 40 págs, 510 bloques en 2 y 3 columnas, rótulos muy juntos en la mitad de las páginas, rótulo debajo o sobre la línea, firma cursiva, rúbrica, iniciales, firma que cruza la línea y se desborda al bloque vecino, sello encima de la firma, vacíos con nombre mecanografiado, sello solo, vacío junto a una firma desbordada). Cuatro puntos en copias de trabajo aparte: A = original, B = versión previa al arreglo, C = con el arreglo, D = C más el ajuste de B. 106 de 510 bloques quedan `sin_rotulo` (el OCR no leyó el rótulo; igual en los cuatro y cuentan como sin alerta). IC95 por bootstrap pareado.

**(A) el cambio (zona del rótulo termina antes del rótulo vecino)**

| | A original | B la versión previa | C el cambio |
|---|---|---|---|
| Firmadas con alerta (n=257) | 0.226 | 0.479 | 0.459 |
| Vacías con alerta (n=253) | 0.166 | 0.296 | 0.202 |
| `si` en firmadas / en vacías | 32 / 8 | 38 / 10 | 32 / 6 |
| Precisión de `si` | 32/40 | 38/48 | 32/38 |

- B vs A (el cambio): firmadas con alerta +0.253 [+0.202, +0.304]; **vacías con alerta +0.130 [+0.083, +0.182]**. El ensanchado del 35 % empeora mucho más que en el banco anterior (+0.030), sobre todo en 3 columnas (vacías con alerta 22/95 estrechas contra 4/36 en 2 columnas).
- C vs B (el cambio): vacías con alerta **−0.095 [−0.138, −0.051]**, `si` en vacías −0.016 [−0.032, −0.004]; firmadas con alerta −0.019 [−0.047, +0.004] (sin pérdida demostrable). Pero `si` en firmadas −0.023 [−0.043, −0.008] (38 → 32): las firmas cercanas al rótulo vecino pierden el `si`.
- C vs A: firmadas con alerta +0.233 [+0.179, +0.288]; vacías con alerta +0.036 [0.000, +0.071] (queda algo de falsa alarma, en el límite); `si` sin cambio en firmadas (0.125) y vacías 0.032 → 0.024 (−0.008 [−0.020, 0.000]).
- Por tipo (C, con alerta / total, incluidos los `sin_rotulo`): firma sola 44/89, firma desbordada 39/70, firma con sello 19/34, rúbrica 9/37, iniciales 7/27; vacíos: nombre mecanografiado 2/27, sello solo 21/47, vacío liso 28/179.

**Veredicto A: verificado.** El arreglo corrige lo que rompió el cambio (vacías con alerta 0.296 → 0.202) sin perder alerta en firmadas; el balance total frente al original es más recall de alerta (+0.23) a cambio de +0.04 de falsa alarma. Límite: sigue sin ser un decisor: el `si` solo llega a 0.125 de las firmadas.

**(B) Por qué ninguna firma real sale en `si`**

Causa localizada: `si` exige una figura de clase `firma` (`salidas/figuras_doc.py`), y esa figura nace de la masa de tinta fuera de las palabras OCR. El OCR lee la firma como texto de 1 a 5 caracteres con confianza alta (0.77-0.97 en real; 0.87 en sintético, p. ej. «20000») y `figuras_de_pagina` borra de la masa las palabras de confianza firme, así que no hay figura. En sintético, solo 2 de 91 bloques de firma simple salen `si`. En real (34 rótulos, 200 PDFs con semilla 48, últimas 6 págs; 11 `dudoso`): 0 con figura `firma` en la zona; 5 de los 11 tienen una lectura de 1 carácter 2-4 veces más alta que el rótulo; el resto son prosa o tablas. Esa lectura ya contaba como «garabato» para no explicar la tinta, lo que mantenía `dudoso` pero nunca `si`.

Cambio (pequeño): una lectura de 3 caracteres o menos, de al menos 2 alturas de rótulo de alto y 8 o menos de ancho, que termina a 2.5 alturas o menos por encima del rótulo, que empieza a la derecha de este rótulo y antes de cualquier otro de la fila, y que no está en un sello, da `si` (`figura` None). Primero sin el límite vertical: vacías con `si` 0.024 → 0.040 (+0.016 [+0.004, +0.032], significativo, por filas anteriores); con el límite:

| Sintético 40000+ | C | D (con el cambio) |
|---|---|---|
| Firmadas con `si` | 0.125 | **0.257** (+0.132 [+0.093, +0.175]) |
| Vacías con `si` | 0.024 | 0.028 (+0.004 [0.000, +0.012], no significativo) |
| Firmadas con alerta | 0.459 | 0.510 (+0.051 [+0.027, +0.078]) |
| Vacías con alerta | 0.202 | 0.202 (sin cambio) |
| Precisión de `si` | 32/38 | 66/73 |

Real (mismas 34 rótulos, solo conteos): `si` 0 → 4, `dudoso` 11 → 7, `no` 23 → 23. **Sin etiquetas humanas**: los 4 tienen la forma de una firma leída como letra, pero no se revisaron a ojo; es la tarea pendiente. Pruebas: `test_firmado.py` 20 pasan (5 nuevas); `-m "not slow"` 2137 pasan, 1 falla ajena (`test_docs_configuracion`: variables `LEGERE_*` de otros procesos sin documentar).

Por tipo en D (`si` / total): firma sola 13/89 (C: 2), rúbrica 17/37 (C: 1), iniciales 2/27 (C: 2), firma con sello 8/34 (C: 2); vacíos: sello solo 1/47, nombre 2/27, liso 4/179. Sigue sin ayudar a las iniciales ni a los vacíos con sello (21/47 `dudoso`: tinta del sello sin explicar).

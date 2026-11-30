# Verificación independiente: grupo Imagen y OCR (19-oct-2026)

Quien verifica no es quien construyó las funciones: banco, generadores y puntuación son propios
(`lib.py` (no publicado): páginas con vocabulario y fuentes distintos, modelo físico de captura en luz lineal con ruido Poisson-Gauss, JPEG).
Nada real va al repo: la evidencia con datos reales está en `benchmark/salidas/verificacion/imagen/` (gitignorada) y aquí solo hay conteos.

## Veredictos

| Función | Reportado | Re-medido (banco propio) | Chequeo real (corpus, solo conteos) | E2E por CLI | Veredicto |
|---|---|---|---|---|---|
| Niveles por zona (`tinta_tenue`) | 0.319 a 0.019; extremo 0.0211 a 0.0063 (Paddle 0.025); lavada con manchas 0.0131 a 0.0025; 0 de 238 reales | Tinta tenue: t10 0.258 frente a 0.451 sin niveles (IC95 de la diferencia +0.10..+0.30), t14 0.111 frente a 0.142 (sig.). Banco extremo (24 imágenes): 0.0063 con y 0.0064 sin niveles (sin efecto); Paddle 0.017 y 0.043. Lavada: 0.0226 con y 0.0094 sin (empeora, sig.); lavada con manchas 0.0101 con y 0.0095 sin (sin efecto). Luz baja/desigual: 0.003 a 0.004 peor con niveles (sig., magnitud pequeña) | Se dispara en 6 de 548 escaneadas (1.1 %), no en 0; las 6 vienen con `borrosa`. En 9 de 10 páginas con imagen cambiada, más líneas buenas (de 0 a 58 en la mejor); montajes: papel muy lavado y rotado que pasa a legible. 1 de 10 empeora en confianza (un logo sobre negro, sin texto) | t14 con 4 imágenes: 0.271 frente a 0.298 sin niveles; 0 tracebacks | **Parcial.** Rescata la tinta tenue de verdad (y en lo real), pero el efecto fuera de ella no se reproduce y en lavada/luz baja empeora levemente. El «0 de 238» no se reproduce |
| Pliegues (opt-in `LEGERE_PLIEGUES=1`) | 0.079 frente a 0.111 | Total 0.131 frente a 0.205 (diferencia -0.073, IC95 -0.115..-0.038, n=64). Leve y fuerte iguales (0.002); extremo 0.376 a 0.134; brutal 0.438 a 0.388 | No hay pliegues reales etiquetados | extremo, 4 imágenes: 0.326 a 0.108 | **Verificado** en dirección y sin daño en leves; magnitud distinta (banco más duro) |
| Rescate de orientación | 180 grados: recall 1.00 frente a 0.27; 0 de 13 falsas alarmas | b_rot (3 líneas a 180 por página): 0.998; sin el rescate 0.979; Paddle 0.579. Control sin giradas: 0 palabras perdidas (horizontales 0.988 igual con y sin) | 5 de 40 páginas escaneadas cambian de texto con rescate (distancia 2 a 6 caracteres); 33 líneas cambiadas, confianza media 0.80 a 0.88; los recortes de las líneas cambiadas están en orientación normal (no hay volteos de líneas derechas). No hay verdad para decidir a mano las 33 | b_rot, 4 imágenes: recall 1.000 con y sin rescate | **Parcial.** El recall 1.00 se reproduce, pero lo hace `textline_ori`; el rescate aporta +0.019. El 0.27 es de Paddle en el banco del autor (aquí 0.58). Las 13 falsas alarmas no se comprueban |
| Texto vertical en celdas | 0.994 frente a 0.86 | Recall de palabras: 90 grados 0.962 y 270 grados 0.934 (Paddle 0.635 y 0.920); sin rescate igual | no aplica | no aplica | **Parcial.** Gana a Paddle, pero 0.95 y no 0.994 |
| Fotos | 0.081 / 0.167 / 0.137 frente a Paddle 0.321 / 0.251 / 0.229 | foto suave / fuerte / sombra: 0.0019 / 0.0022 / 0.0026 frente a Paddle 0.0064 / 0.113 / 0.024. Sin la función de foto, fuerte sube a 0.404 (sig.) | no aplica | no aplica | **Verificado en dirección** (Legere mejor y la función es necesaria); magnitudes no reproducibles: mi banco es más fácil |
| Sellos (opt-in) | CER 0.284 frente a 0.81 | 36 sellos: recall de localización 0.667, CER de los hallados 0.378, CER total 0.584; 0 falsos positivos. Palabras del sello recuperadas: 0.158 en texto principal a 0.367 con la función; circulares 0.19 a 0.52, ovalados 0.14 a 0.44, **rectangulares 0.14 a 0.08**. Aparte: rectangulares simples 12 de 12 con CER 0; texto en arco/rotado 2 de 12 (recall 0.167) | no aplica | 1 sello en `diagnostico['sellos']`, código 0 | **Parcial.** Mejora circulares y ovalados; en rectangulares y rotados no sirve. Sin la ampliación automática, recall 0.083 y 21 falsos positivos |
| Imagen limpia INTACTA | Principio | XFUND, nivel 1 (defecto): 135 de 250 idénticas; cambian por `ruidosa` 59, deskew 46, iluminación 10. Páginas GT limpias: 34 de 43 idénticas (los 9 restantes con bandera). Sintéticas de letra grande: 8 de 12 ampliadas (letra de 36 px, cerca del umbral de 18 px). Nivel 2: 9 de 250 cambian **sin ninguna bandera** | no aplica | | **Verificado** a nivel 1: solo cambia con bandera, deskew medido o letra pequeña. Nivel 2 no cumple (9 sin bandera) |
| Entrada hostil por CLI | | 13 casos por `legere ocr` y `legere pdf` (26 corridas): 0 tracebacks; 9 casos raros con éxito (negra, blanca, 1 píxel, 16 bits, CMYK, alfa, TIFF multipágina) y 4 casos con rechazo limpio (GIF, PNG truncado, cabecera basura, vacío) | | | **Verificado** |

## Hallazgos para quien corrige (no se arreglaron: no son locales ni pequeños)

1. Niveles por zona empeoran la foto lavada (0.0226 frente a 0.0094) y la luz baja con degradado; sin preprocesado la lavada da 0.0041. Revisar el umbral de activación.
2. El «0 de 238 páginas reales» es falso en el corpus actual: `tinta_tenue` salta en 6 de 548 (todas borrosas); en lo visto, correctamente.
3. Sellos rectangulares con texto en el banco más variado y texto rotado: recall bajo.
4. El rescate de orientación apenas suma sobre `textline_ori` en líneas a 180 grados.
5. Nivel 2 modifica 9 de 250 páginas sin bandera.

## Método y reproducción

Carpeta de trabajo: `S=benchmark/salidas/verificacion/imagen`. Bancos: `generar_fotometria.py`, `generar_fotos_pliegues.py` (no publicados),
`generar_orientacion.py`, `generar_sellos.py` (no publicados; cada uno con `--salida` a `$S/...`). Corridas bajo tope y con al menos 16 GB libres:
`python -I benchmark/con_tope.py --gb 8 -- .venv/Scripts/python.exe -I benchmark/verificacion/imagen/medir.py correr --banco $S/foto/banco.json --salida $S/foto_def.jsonl [--env LEGERE_NIVELES_ZONA=0] [--kw sellos=True]` (no publicado).
Paddle: `paddle_banco.py` con el venv de Paddle (`--config v6` o `v6sinuv`). Puntuar: `medir.py puntuar`, `puntuar_cond.py` (CER por condición con IC95 pareado),
`puntuar_orientacion.py`, `puntuar_sellos.py` y `puntuar_sellos_base.py` (no publicados; línea base de sellos). Real: `real.py fase1|fase2` y `real_ori.py`/`real_ori2.py` (no publicados)
(solo conteos; la raíz del corpus es de solo lectura). Imagen intacta: `intacta.py` (no publicado). Hostil: `hostil.py`. Punta a punta: `e2e.py --base $S --salida $S/e2e` (no publicado).
Límites: bancos de 12 imágenes por condición (los IC lo reflejan); un solo conjunto de semillas; Paddle en ONNX con su configuración v6; la suite completa y la compuerta
quedan para el paso 4 del método (método de paridad, paso H).

## Seguimiento (19-oct-2026): hallados 1, 5 y 3 tras el arreglo

- Nivel 2 sin bandera (hallazgo 5): las 9 de 250 son el aplanado de fondo con sombra moderada (17 a 28, entre `UMBRAL_SOMBRA_MODERADA` 15 y `UMBRAL_SOMBRA` 30), propio de la receta agresiva; no es la ampliación de letra pequeña. Es un reintento que solo se conserva si gana; el principio de imagen intacta rige para el nivel 1. `intacta.py` (no publicado) los clasifica ahora como `sombra_moderada(nivel2)`.

- Sellos (hallado 3): no era el tratamiento sino la localización. El texto de la página que cruza el marco rectangular (sobre todo girado) lo parte en dos contornos y ninguno pasa la validación; la función nunca quita texto del OCR principal, así que lo que «empeoraba» era recall de la función sola (1 de 12 hallados). Segunda pasada con cierre ancho (`_CIERRE_ANCHO` 0.045 del lado menor) que solo suma candidatos nuevos. Antes y después, banco de 36: recall de localización 0.667 a 0.944, CER total 0.584 a 0.271; palabras recuperadas circular 0.188 a 0.542, ovalado 0.139 a 0.444 (igual), rectangular 0.139 a 0.917 (antes 0.083). Banco de rotados (12): recall 0.167 a 1.000, palabras 0.167 a 0.972. Falsos positivos: 0 y 2 (igual que antes); 19 candidatos en 120 páginas XFUND (igual).

## Segunda verificación (19-oct-2026)

Banco propio nuevo: `generar_v2.py` (no publicado; otras fuentes y tamaños, papel de color, ruido gaussiano sRGB, semillas 30000+), `generar_sellos_v2.py`, `intacta_v2.py`, `xfund_nivel2.py`, `real_sellos.py`, `real_sellos_ocr.py` (no publicados). Antes = misma versión con `LEGERE_NIVELES_CT_MAX=1000` (equivale al versión previa al cambio).

**1. el cambio (niveles solo con contraste de tinta < 20): PARCIAL / refutado en banco con sombra.**
- Banco del verificador anterior (216 imágenes), re-medido: defecto frente a sin umbral -0.0045 (IC95 -0.0070..-0.0023): lavada, luz baja y jpg_t30 mejoran. Se sostiene.
- SmartDoc-QA real (30 fotos): -0.0003 (IC95 -0.0018..+0.0008). Neutro.
- Banco nuevo (135 imágenes, contraste nominal 10 a 55, 5 papeles, 1/3 con degradado): defecto 0.139 frente a 0.100 sin umbral (diferencia +0.039, IC95 +0.017..+0.066). Peor en 28 de 47 imágenes con contraste medido 30-45.
- Causa: con la bandera por zona y contraste >= 20, `por_zona` queda en falso y entra `niveles_tras_aplanado` (rama pensada solo para páginas SIN bandera). Con iluminación desigual da 0.254 frente a 0.140 (sin umbral) y 0.120 (niveles apagados). Sin iluminación desigual, igual.
- El contraste global se infla con el degradado (nominal 17-19 mide 33-43).
- Propuesta (4 líneas): `niveles_tras_aplanado` solo si no hay bandera por zona.
- Corpus real: de 693 escaneadas, el umbral cambia 3 (contraste 83-93).
- Imagen limpia: XFUND nivel 1, 135 de 250 idénticas (115 cambian por deskew 46, ruidosa 59, iluminación 10; el umbral no las toca). Propias nuevas: todas las que cambian son ampliación de letra pequeña.

**2. el cambio (nivel 2 sin bandera): verificado, poca potencia.** El cambio solo documenta (sin cambio de comportamiento). Banco nuevo con sombra (70, sombra 12-52): nivel 2 se intenta y gana en 2, ambas mejoran (257 a 8 y 523 a 236 errores); 0 empeoran; CER -0.0040 (IC95 -0.0101..0.0000).

**4. Confianza 0.713 a 0.615: sin pérdida real.** Es una imagen de un escudo de 227x187 px con fondo transparente (oscura, contraste 93): único caso real donde el umbral cambia el resultado. Antes lee dos palabras y un acento sin sentido; ahora las mismas dos palabras (la segunda más cerca de la real) y una línea vacía con confianza 0.0 que baja el promedio. Ninguna versión lee la tercera palabra.

Nivel 2 en páginas reales (pieza 2, complemento): en 250 páginas XFUND con verdad por palabra, el escalafón no se intenta en ninguna (17 tienen sombra 17-28). Las 9 que `intacta.py` (no publicado) ve cambiar llaman a `corregir(nivel=2)` directo; en el flujo real no corren. Efecto real: nulo.

**3. el cambio (sellos, cierre ancho): verificado en dirección; magnitud menor y sin mejora en parciales.**
- Banco nuevo (48 sellos y 30 páginas sin sello; tintas rojo, violeta, azul real, verde y negro-azulado; circular con estrella, ovalada, rectangular de doble borde y de fecha; completo, parcial, girado 30-90 grados y con firma encima).
- Recall de localización 0.396 a 0.667 (+0.271, IC95 +0.146..+0.396; 13 ganados, 0 perdidos); CER total 0.837 a 0.700.
- Por variante: completo 0.50 a 0.83, girado 0.33 a 0.75, firma 0.50 a 0.83, parcial 0.25 sin cambio. Tinta negro-azulada 0.11 sin cambio. Rectangulares completos: CER 1.00 a 0.43.
- Falsos positivos: 4 de 30 páginas sin sello (logos de color), iguales antes y después. El «sin más falsos» se sostiene, pero la línea base ya tenía 4.
- Corpus real (176 páginas escaneadas, solo conteos): páginas con candidato 47 antes y 47 después; la segunda pasada suma 1 candidato (un rectángulo grande sobre texto: falso positivo). En una muestra de 12 páginas con candidatos de color, 12 de 12 eran logos, enlaces o marca de agua; ninguna con sello real.

Sellos con la función completa en páginas reales (40 páginas con candidato de color, solo conteos): el resultado trae sellos en 40 de 40, 74 antes y 75 después; ninguno de los vistos era un sello real (logos, enlaces). Es una propiedad de la función opt-in, no del arreglo (suma 1).

**1, corregida (el arreglo de umbral):** `niveles_tras_aplanado` solo en páginas sin bandera por zona (restablece el comportamiento previo al umbral). Re-medido: banco nuevo (135) 0.1391 a 0.0910 (frente a sin umbral 0.1001: -0.0091, IC95 -0.0147..-0.0042); banco anterior (216) 0.0496 a 0.0497 (-0.0002..+0.0002); SmartDoc (30) +0.0007 (IC95 0.0000..+0.0022). Prueba nueva en `tests/test_niveles_contraste_max.py` (falla en la versión anterior). Aviso: en el banco nuevo, apagar los niveles por completo da 0.0761 (mejor que ambos), es decir, el rescate de tinta tenue por niveles no se reproduce con otro generador (contraste 10: 0.312 con niveles, 0.285 sin). Queda como pendiente para el coordinador: decidir con corpus real de tinta tenue.

**5. GT de 172 en el arreglo de umbral (perfil auto, `legere-nivel2`, sin repeticiones):** CER 0.04768 (limpia 0.0260, leve 0.0271, media 0.0264, fuerte 0.1112); 0 anomalías; mediana 1.73 s por página. Dentro de 0.0477-0.0479: se sostiene.

## Tercera verificación (19/20-oct-2026)

Medido: A y B (B decidida por el banco propio; XFUND y GT 172 no se corrieron porque la regla de decisión falla antes).

Banco nuevo: `generar_v3.py` (no publicado; otras fuentes, encabezados, listas y cifras, ruido gaussiano sRGB, semillas 40000+), 144 páginas = 8 condiciones x 18 (limpia, contraste 10-40, tinta tenue, luz desigual, tinta tenue con luz desigual, papel de color, sombras, foto de celular simulada con perspectiva y fondo). Corridas: perfil `auto`, bajo tope, una a la vez; «antes» = la versión previa  en una copia de trabajo aparte. Comando: `medir.py correr --banco $S/v3/banco.json --salida ... [--env K=V]`, puntuar con `medir.py puntuar`.

**A. el arreglo de umbral: VERIFICADO.** CER micro, 144 páginas: sin el arreglo (la versión previa) 0.0138, con él 0.0077 (diferencia -0.0062, IC95 pareado -0.0131..-0.0008, significativa). Gana en celular (0.0794 a 0.0329) y en tinta tenue con luz desigual (0.0054 a 0.0036); el resto idéntico (limpia, contraste, tenue, papel, sombras; luz 0.0031 a 0.0032, ruido). Ninguna condición empeora. Con las cifras del verificador anterior (135: 0.1391 a 0.0910; 216 sin cambio; SmartDoc +0.0007) coincide la dirección en un tercer generador.

**B. Niveles por zona: se MANTIENEN (no se toca el defecto).** Variantes sobre el mismo banco:

| condición | actual | `LEGERE_NIVELES_ZONA=0` | `LEGERE_NIVELES_CT_MAX=12` | `=30` |
|---|---|---|---|---|
| limpia | 0.0032 | 0.0032 | n/c | n/c |
| contraste 10-40 | 0.0109 | 0.0202 | 0.0126 | 0.0114 |
| tinta tenue | 0.0027 | 0.0027 | 0.0027 | 0.0027 |
| luz desigual | 0.0032 | 0.0048 | 0.0032 | 0.0032 |
| tinta tenue + luz | 0.0036 | 0.0036 | 0.0036 | 0.0036 |
| papel de color | 0.0017 | 0.0017 | n/c | n/c |
| sombras | 0.0029 | 0.0095 | 0.0029 | 0.0029 |
| celular | 0.0329 | 0.0329 | n/c | n/c |
| TODO (144) | 0.0077 | 0.0098 | n/c | n/c |

- Apagar (`LEGERE_NIVELES_ZONA=0`) empeora: +0.0021 (IC95 +0.0004..+0.0046), significativo. En este banco el rescate de tinta tenue sí se reproduce con otro generador: contraste 10-40 de 0.0202 a 0.0109 (con contraste medido < 20, 7 de 18 páginas), y las sombras sin bandera de contraste (14 de 18) de 0.0095 a 0.0029 por `niveles_tras_aplanado`.
- Nota de método: `NIVELES_ZONA=0` apaga a la vez los niveles por zona y `niveles_tras_aplanado`; con contraste >= 20 y bandera, ambos modos dan lo mismo (CLAHE y gamma). Por eso la diferencia se concentra en contraste < 20 y en sombras sin bandera. El 0.076 del banco anterior (135) era un banco dominado por degradado + tinta lavada, con contraste nominal 10-55 y una tercera parte con degradado; aquí no se repite.
- Umbral alternativo: 12 (+0.0003, IC95 -0.0011..+0.0022, n=90) y 30 (+0.0001, IC95 0.0000..+0.0002) quedan empatados con 20 (30 aún sin las 144 páginas completas en el momento de puntuar; la diferencia con 20 es de una milésima). Sin base para mover el 20.
- Regla de decisión: apagar NO gana en el tercer banco (pierde), así que no se implementó ningún cambio de defecto y no se corrieron XFUND ni GT 172 (GT 172 en el arreglo de umbral ya estaba en 0.04768 en el punto 5). Los dos bancos anteriores y este discrepan sobre la tinta tenue con degradado extremo; el tercero respalda el defecto actual.

**Imagen limpia INTACTA (`intacta_v3.py` (no publicado)):** 49 páginas limpias (7 papeles x 7 semillas, 40500+, tinta de contraste 150-190), nivel 1 y 2: 5 idénticas y 44 cambian, las 44 por ampliación de letra pequeña (la excepción documentada del principio); ni los niveles ni el aplanado las tocan, y con `LEGERE_NIVELES_ZONA=0` el resultado es idéntico (5 y 44). Aviso: las fuentes de 24-33 px de este generador caen casi todas bajo el umbral de letra pequeña, así que la prueba mide la ausencia de efecto de los niveles, no la tasa de ampliación en páginas reales (XFUND nivel 1: 135 de 250 idénticas, ver segunda verificación).

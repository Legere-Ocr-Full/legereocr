# T2c (22-oct-2026): módulo de traducción local `legereocr.traduccion`

**Alcance: 9 piezas; la compuerta de calidad NO se cumple completa (ver «Veredicto»); falta una decisión
del usuario (alojar los ONNX).**
Piezas: (1) `Legere.traducir` + `legere traducir`; (2) protección ampliada de cifras, validación con el haz y mayúsculas;
(3) registro de modelos con sha256 + script de conversión + avisos CC-BY; (4) INT8 vs fp32 pareado; (5) glosario
es-legal en->es; (6) entrada hostil y tests; (7) banco de PRUEBA disjunto; (8) reproducción del banco de AJUSTE;
(9) este informe.

## Qué se entregó

- `legereocr/traduccion/` (`marian.py` runtime numpy + onnxruntime + sentencepiece, `proteccion.py`, `traductor.py`,
  `modelos.py`). `import legereocr` no lo carga (test). Extra `[traducir]` = solo `sentencepiece`; optimum y torch solo
  en el extra de desarrollo `traducir-conversion` y en `scripts/convertir_traduccion.py`.
- `Legere.traducir(ruta, a, de, salida, glosario, precision="int8", beam=4, ...)` y `legere traducir RUTA -o SALIDA --a en`.
  El traductor se construye ANTES del OCR (sin modelos falla enseguida). Un solo pase de OCR. Prueba e2e con una imagen
  sintética: 5.9 s en total (0.78 s de traducción); `202600000926`, `$1.500.000` y `4(1)` quedan intactos.
- Glosario legal en `legereocr/dominios/es_legal_traduccion.py` (283 claves). El núcleo no contiene palabras de dominio
  (hay un test). Se fijó en el código ANTES de correr ningún banco con él.
- Entrada hostil: 20 000 caracteres por segmento, 2 M tokens por documento, 510 pasos por frase, troceo de texto sin
  puntuación en ventanas de 60 palabras, controles eliminados. Al pasar un tope el segmento queda igual y con su estado.
- Modelos: no hay ONNX público fiable de tc-big (el de un tercero para es->en se descartó; en->es no existe). Se dejó el
  script de conversión y el registro con el sha256 de NUESTROS ONNX. **Alojarlos para descarga con sha256 es decisión
  del usuario: no se hizo.** El export de optimum no es determinista: una conversión propia no coincidirá con el
  registro (usar `LEGERE_VERIFICAR_MODELOS=0` o actualizar el registro tras validar). Avisos CC-BY 4.0 en
  `legereocr/recursos/AVISOS-TRADUCCION.txt`.
- Tests: `tests/test_traduccion_modulo.py` (35, sin modelos) y `tests/test_traduccion_modelos.py` (4, slow, con modelos,
  pasan). Suite rápida del copia de trabajo: 2914 passed, 24 skipped.

## Diseño de la medición (contra el sobreajuste)

- **AJUSTE** = banco de T2b (300 segmentos: FLORES 100, JRC 100, sintético 100), ya mirado en T2b. Solo sanidad.
- **PRUEBA** = banco NUEVO y disjunto: FLORES dev 80, JRC 80 no solapado, sintético 100 segmentos (30 páginas) con
  plantillas y semilla nuevas (`t2c_plantillas.py`, `t2c_banco.py`). Referencias LLM escritas por mí traduciendo solo el
  lado de origen. El glosario se escribió antes de mirar errores del banco, desde vocabulario a priori de contratación.
- Honestidad: antes de escribir el glosario ya había visto 4 errores del sintético viejo en el informe T2b (acta de
  inicio, garantía de cumplimiento, Objeto, ACTA DE LIQUIDACIÓN). Y hay **circularidad**: el mismo redactor escribió
  glosario y plantillas sintéticas, y la referencia del sintético no es humana. FLORES y JRC sí tienen referencia humana
  y casi no usan términos del glosario (2 segmentos JRC).
- chrF++ (sacrebleu, word_order=2); diferencias PAREADAS con IC95 por bootstrap (2000 remuestreos de segmentos).
- Tiempo y RAM: una configuración por proceso bajo `con_tope.py --gb 8`, CON CARGA (máquina con carga ajena, CPU del
  74 al 100 %): no son cifras publicables, solo comparan configuraciones entre sí.

## Resultados en PRUEBA, chrF++ (compuerta = LLM - 5; 0 números alterados en TODAS las corridas)

es -> en:

| Banco | Legere int8 | Legere fp32 | LLM | int8 - LLM [IC95] | Compuerta int8 / fp32 |
|---|---|---|---|---|---|
| FLORES (80) | 57.16 | 57.50 | 62.42 | -5.26 [-7.0, -3.6] | no (por 0.26) / sí |
| JRC (80) | 70.34 | 71.38 | 76.00 | -5.65 [-9.3, -2.6] | no / sí |
| Sintético (100) | 68.50 | 68.13 | 74.68 | -6.18 [-10.1, -2.4] | no / no |
| Todo (260) | 65.04 | 65.48 | 70.67 | -5.64 | no / no (-5.20) |

en -> es (int8):

| Banco | sin glosario | con glosario | fp32 sin | LLM | con glos. - LLM | Compuerta con glos. |
|---|---|---|---|---|---|---|
| FLORES (80) | 53.06 | 53.06 | 53.09 | 55.67 | -2.62 | sí |
| JRC (80) | 69.78 | 69.72 | 69.68 | 74.94 | -5.22 | no (por 0.22) |
| Sintético (100) | 67.71 | 76.20 | 68.53 | 84.43 | -8.24 | no (sin glosario: -16.72) |
| Todo (260) | 62.84 | 64.77 | 63.01 | 69.69 | -4.92 | sí en total |

## INT8 contra fp32 (pareado, PRUEBA)

| Dirección | int8 - fp32 (todo) | IC95 | RSS pico | s/página sintética (con carga) |
|---|---|---|---|---|
| es->en | -0.44 | [-1.52, +0.30] no significativa | 0.97 vs 2.18 GB | 1.3 vs 3.2 |
| en->es | -0.17 | [-1.19, +0.53] no significativa | 0.97 vs 2.18 GB | 1.3 vs 3.8 |

Solo el sintético en->es baja de forma significativa (-0.82 [-1.47, -0.20]). En AJUSTE: es->en -0.20 y en->es -0.41
(esta última significativa por poco). **Decisión: INT8 por defecto** (pierde menos de 0.5 chrF++, 0 cifras alteradas,
2.2 veces menos RAM y 2.4 a 3 veces más rápido, con carga). fp32 queda por `precision="fp32"` y es la que cumple la
compuerta en FLORES y JRC es->en. Segmentos sin traducir por falla seguro (cifra no conservable): es->en int8 3
(JRC) y fp32 2; en->es int8 1.

## Glosario en->es (hipótesis: cierra al menos la mitad de la caída del sintético)

| | Brecha vs LLM sin glosario | con glosario | Cerrado |
|---|---|---|---|
| PRUEBA (nuevo) int8 | -16.72 | -8.24 | 8.48 pts = **51 %** (IC95 de la ganancia [+5.6, +12.0]) |
| PRUEBA fp32 | -15.90 | -8.16 | 7.74 pts = 49 % |
| AJUSTE (viejo, no independiente) int8 | -19.17 | -13.74 | 5.44 pts = 28 % |

Hipótesis **cumplida por poco en la PRUEBA y no en el AJUSTE**: el cierre depende del banco (y el nuevo tiene
circularidad). Desglose PRUEBA int8: en los 72 segmentos sintéticos donde el glosario actúa, 65.97 -> 77.75 (+11.78); en
los 28 restantes, sin cambio. FLORES: +0.00. JRC: -0.05 [-0.25, +0.09] (el glosario actúa en 2 segmentos); no baja. La
brecha que queda en el sintético (-8 pts) es de redacción libre del LLM, no de terminología.

## Sanidad contra T2b (AJUSTE, 300 segmentos)

El módulo reproduce el prototipo: fp32 sin glosario es->en 68.01 (T2b 68.01) y en->es 63.86 (T2b 63.86). Con INT8:
67.81 y 63.45. Contra el LLM de T2b, int8: es->en FLORES -3.42, JRC -4.90 (cumplen), sintético +4.12; en->es FLORES
-0.70, JRC -3.19 (cumplen), sintético -19.17 (-13.74 con glosario, no independiente).

## Veredicto

- Compuerta de calidad (LLM - 5 por banco, 0 alterados): **no se cumple completa en PRUEBA con INT8**. Los 0 números
  alterados sí se cumplen (ninguna corrida altera una cifra; lo dudoso queda sin traducir). es->en falla por 0.3 a 1.2
  pts; en->es falla por 0.2 en JRC y 3.2 en el sintético tras el glosario. Con fp32 es->en cumple FLORES y JRC.
- Mis referencias LLM de PRUEBA son más fuertes que las de T2b, así que la compuerta es más exigente que en AJUSTE,
  donde int8 cumple FLORES y JRC en ambas direcciones.
- Sirve hoy para traducir sin alterar cifras, en local y con 1 GB de RAM. No sustituye al LLM en redacción libre.

## Reproducción

```
python benchmark/traduccion/t2c_banco.py        # banco nuevo (variables T2_FLORES, T2_JRC, T2C_BANCO_PREVIO)
python benchmark/con_tope.py --gb 8 -- python benchmark/traduccion/t2c_medir.py --banco B.json --par en-es \
    --precision int8 --glosario es-legal --carpeta CARPETA_DEL_PAR --salida OUT.json
python benchmark/traduccion/t2c_puntuar.py --banco B.json --corridas DIR --llm-esen X.tsv --llm-enes Y.tsv \
    --comp en-es_int8_es-legal::en-es_int8_ en-es_int8_:LLM
```

(`PYTHONPATH` debe incluir la raíz del repo; los modelos, `LEGERE_MODELOS` o `--carpeta`.)

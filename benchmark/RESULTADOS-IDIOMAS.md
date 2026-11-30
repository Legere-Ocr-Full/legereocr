# Idiomas: soportados y medidos (idioma=)

> **Medición del 17-oct (80 códigos, 74 medidos, nivel A 48).** Superada: hoy `idioma=` acepta 113 códigos, 88 medidos y 62 en nivel A (`benchmark/idiomas/RESULTADOS-idiomas-oct20.md`). Se conserva como historia.


Medido el 2026-10-17 con `benchmark/idiomas/medir.py` (perfil auto = `maximo`, det_server, beam off). Extractos de la Declaración Universal de Derechos Humanos (`unicode-org/udhr`, ver LICENSES.md; ~400-800 caracteres por idioma), renderizado con Chrome headless y fuentes de Windows (shaping y bidi correctos) y degradado en 3 niveles (limpia / media: giro 1.2°, desenfoque, ruido, JPEG 40 / fuerte: giro 2.5°, desenfoque 1.8, ruido, JPEG 20, contraste 0.65). CER = Levenshtein / largo del GT, sin espacios ni saltos de línea, NFC. Resultados crudos: `benchmark/idiomas/resultados.json`.

## Resumen (el número que va al README)

- `idioma=` acepta **80** códigos ISO 639-1 (78 + `zh` y `ja`, más las variantes `zh-tw`, `zh-hant` y `zh-hk`); **74 están medidos**, **7 sin medir** (av, ba, ce, ms, oc, ro, sd: no hay texto UDHR público o no se obtuvo).
- **Nivel A (48 idiomas medidos):** CER limpia <= 0.03 y fuerte <= 0.10. **Nivel B (23):** funcionan pero con CER mayor (ver tabla).
- Cobertura de alfabetos medida: latino, cirílico, hangul, árabe-persa, devanagari, tailandés, griego, tamil, telugu, chino y japonés (ver más abajo). Sin modelo oficial ONNX: hebreo, bengalí, georgiano, armenio, etc. (**no** son parte de esta lista).
- **"80+ idiomas" no se sostiene**: el número medido y defendible es el de arriba (los 78 códigos son lo que cubre la documentación de los modelos; la calidad real solo está probada en los medidos).
- **Español sin cambios**: `Legere(idioma='es')` y `Legere()` usan el mismo `rec_latin` y dan CER idéntico en los 3 niveles (0.000 / 0.000 / 0.012) y mismo perfil.

## Modelos (oficiales PaddlePaddle en HuggingFace, ONNX, apache-2.0, fijados a commit + SHA-256)

| clave | repo (`PaddlePaddle/<x>_PP-OCRv5_mobile_rec_onnx`) | idiomas del modelo según la doc de PaddleOCR |
|---|---|---|
| rec_latin | latin (ya existente, espejo ModelScope/HF) | 46 latinos + en |
| rec_korean | korean | ko, en |
| rec_eslav | eslav | ru, be, uk, en |
| rec_cyrillic | cyrillic | bg, sr, mk, mn, kk, ky, tg, tt, cv, ba, os, ab, ce, av, kv, ru, be, uk... |
| rec_arabic | arabic | ar, fa, ug, ur, ps, sd, ku, bal |
| rec_devanagari | devanagari | hi, mr, ne, sa, bh, mai, bho, new, gom, bgc |
| rec_th | th | th, en |
| rec_el | el | el, en |
| rec_ta | ta | ta, en |
| rec_te | te | te, en |
| rec_zh_server | `PaddlePaddle/PP-OCRv5_server_rec_onnx` (84.5 MB) | zh (simplificado), zh-tw/zh-hant/zh-hk (tradicional), ja, en: UN diccionario de 18 383 entradas |
| rec_zh | `PaddlePaddle/PP-OCRv5_mobile_rec_onnx` (16.5 MB, mismo diccionario) | solo por `rec_modelo='rec_zh'`; no es el defecto |

Los modelos multilingües se descargan bajo demanda al primer `Legere(idioma=...)` (SHA-256 del ONNX y del `inference.yml` fijados en código; el charset derivado del yml también se fija y se re-verifica al cargar). El diccionario NO viene embebido en estos ONNX: se materializa como `modelos/<clave>_charset.txt`. El PP-OCRv6 medium rec ("50 idiomas") NO se integró: su model card no lista los idiomas ni da CER por idioma, por lo que no se puede defender una lista; queda como pendiente.

## Tabla de CER (limpia / media / fuerte)

`Antes` = el mismo texto leído con el `rec_latin` por defecto (sin `idioma=`).

| idioma | reconocedor | CER con idioma= | Antes (rec_latin) |
|---|---|---|---|
| af | rec_latin | 0.006 / 0.006 / 0.007 | = (mismo modelo) |
| bs | rec_latin | 0.007 / 0.007 / 0.027 | = (mismo modelo) |
| ca | rec_latin | 0.000 / 0.000 / 0.021 | = (mismo modelo) |
| cs | rec_latin | 0.009 / 0.009 / 0.091 | = (mismo modelo) |
| cy | rec_latin | 0.002 / 0.003 / 0.027 | = (mismo modelo) |
| da | rec_latin | 0.010 / 0.013 / 0.051 | = (mismo modelo) |
| de | rec_latin | 0.000 / 0.000 / 0.007 | = (mismo modelo) |
| en | rec_latin | 0.003 / 0.003 / 0.012 | = (mismo modelo) |
| es | rec_latin | 0.000 / 0.000 / 0.012 | 0.000 / 0.000 / 0.012 |
| et | rec_latin | 0.012 / 0.014 / 0.042 | = (mismo modelo) |
| eu | rec_latin | 0.000 / 0.000 / 0.009 | = (mismo modelo) |
| fi | rec_latin | 0.000 / 0.009 / 0.028 | = (mismo modelo) |
| fr | rec_latin | 0.001 / 0.004 / 0.010 | = (mismo modelo) |
| ga | rec_latin | 0.000 / 0.000 / 0.043 | = (mismo modelo) |
| gl | rec_latin | 0.000 / 0.000 / 0.011 | = (mismo modelo) |
| hr | rec_latin | 0.007 / 0.007 / 0.027 | = (mismo modelo) |
| hu | rec_latin | 0.003 / 0.003 / 0.019 | = (mismo modelo) |
| id | rec_latin | 0.000 / 0.000 / 0.003 | = (mismo modelo) |
| it | rec_latin | 0.000 / 0.000 / 0.005 | = (mismo modelo) |
| la | rec_latin | 0.000 / 0.000 / 0.006 | = (mismo modelo) |
| lb | rec_latin | 0.000 / 0.003 / 0.023 | = (mismo modelo) |
| mi | rec_latin | 0.000 / 0.000 / 0.004 | = (mismo modelo) |
| nl | rec_latin | 0.000 / 0.000 / 0.003 | = (mismo modelo) |
| no | rec_latin | 0.010 / 0.015 / 0.038 | = (mismo modelo) |
| pl | rec_latin | 0.019 / 0.023 / 0.046 | = (mismo modelo) |
| pt | rec_latin | 0.000 / 0.000 / 0.005 | = (mismo modelo) |
| qu | rec_latin | 0.000 / 0.000 / 0.002 | = (mismo modelo) |
| rm | rec_latin | 0.000 / 0.002 / 0.008 | = (mismo modelo) |
| sk | rec_latin | 0.017 / 0.015 / 0.048 | = (mismo modelo) |
| sl | rec_latin | 0.002 / 0.002 / 0.030 | = (mismo modelo) |
| sv | rec_latin | 0.008 / 0.014 / 0.040 | = (mismo modelo) |
| sw | rec_latin | 0.000 / 0.000 / 0.006 | = (mismo modelo) |
| tl | rec_latin | 0.002 / 0.002 / 0.003 | = (mismo modelo) |
| uz | rec_latin | 0.026 / 0.025 / 0.038 | = (mismo modelo) |
| ko | rec_korean | 0.000 / 0.174 / 0.037 | 0.982 / 0.985 / 0.991 |
| ru | rec_eslav | 0.000 / 0.000 / 0.004 | 0.988 / 0.991 / 0.986 |
| be | rec_eslav | 0.013 / 0.034 / 0.062 | 0.982 / 0.979 / 0.963 |
| uk | rec_eslav | 0.005 / 0.036 / 0.072 | 0.990 / 0.987 / 0.974 |
| bg | rec_cyrillic | 0.000 / 0.000 / 0.002 | 0.981 / 0.981 / 0.986 |
| sr | rec_cyrillic | 0.000 / 0.016 / 0.019 | 0.988 / 0.988 / 0.984 |
| mk | rec_cyrillic | 0.000 / 0.002 / 0.015 | 0.981 / 0.981 / 0.966 |
| mn | rec_cyrillic | 0.000 / 0.000 / 0.039 | 0.991 / 0.994 / 0.986 |
| kk | rec_cyrillic | 0.013 / 0.017 / 0.089 | 0.990 / 0.990 / 0.968 |
| ky | rec_cyrillic | 0.009 / 0.011 / 0.045 | 0.988 / 0.988 / 0.986 |
| tg | rec_cyrillic | 0.025 / 0.045 / 0.076 | 0.976 / 0.982 / 0.982 |
| tt | rec_cyrillic | 0.005 / 0.070 / 0.100 | 0.991 / 0.987 / 0.979 |
| el | rec_el | 0.000 / 0.001 / 0.042 | 0.677 / 0.794 / 0.865 |
| ta | rec_ta | 0.023 / 0.016 / 0.048 | 0.986 / 0.980 / 0.990 |
| az | rec_latin | 0.134 / 0.132 / 0.157 | = (mismo modelo) |
| is | rec_latin | 0.028 / 0.035 / 0.108 | = (mismo modelo) |
| lt | rec_latin | 0.031 / 0.033 / 0.056 | = (mismo modelo) |
| lv | rec_latin | 0.111 / 0.111 / 0.123 | = (mismo modelo) |
| mt | rec_latin | 0.060 / 0.060 / 0.081 | = (mismo modelo) |
| sq | rec_latin | 0.000 / 0.005 / 0.107 | = (mismo modelo) |
| tr | rec_latin | 0.031 / 0.028 / 0.051 | = (mismo modelo) |
| cv | rec_cyrillic | 0.129 / 0.137 / 0.119 | 1.000 / 0.997 / 0.989 |
| os | rec_cyrillic | 0.283 / 0.350 / 0.355 | 0.974 / 0.967 / 0.984 |
| ab | rec_cyrillic | 0.077 / 0.093 / 0.134 | 0.962 / 0.960 / 0.962 |
| kv | rec_cyrillic | 0.000 / 0.017 / 0.108 | 0.975 / 0.977 / 0.983 |
| ar | rec_arabic | 0.004 / 0.010 / 0.125 | 0.996 / 0.994 / 0.998 |
| fa | rec_arabic | 0.010 / 0.172 / 0.266 | 0.998 / 0.996 / 1.000 |
| ug | rec_arabic | 0.001 / 0.267 / 0.467 | 0.994 / 0.993 / 1.000 |
| ur | rec_arabic | 0.057 / 0.267 / 0.391 | 1.000 / 1.000 / 1.000 |
| ps | rec_arabic | 0.020 / 0.097 / 0.232 | 0.996 / 0.996 / 0.996 |
| hi | rec_devanagari | 0.054 / 0.075 / 0.094 | 0.998 / 0.998 / 1.000 |
| mr | rec_devanagari | 0.108 / 0.114 / 0.173 | 1.000 / 1.000 / 0.999 |
| ne | rec_devanagari | 0.082 / 0.119 / 0.195 | 0.993 / 1.000 / 1.000 |
| sa | rec_devanagari | 0.132 / 0.165 / 0.217 | 0.983 / 0.980 / 0.986 |
| bh | rec_devanagari | 0.040 / 0.099 / 0.074 | 0.998 / 1.000 / 0.996 |
| th | rec_th | 0.014 / 0.009 / 0.218 | 1.000 / 1.000 / 1.000 |
| te | rec_te | 0.058 / 0.072 / 0.129 | 0.976 / 0.978 / 0.980 |
| zh | rec_zh_server | 0.315 / 0.026 / 0.028 | 1.000 / 0.996 / 0.998 |
| zh-tw | rec_zh_server | 0.130 / 0.065 / 0.240 | 0.996 / 0.996 / 1.000 |
| ja | rec_zh_server | 0.000 / 0.011 / 0.248 | 0.948 / 0.948 / 1.000 |

Comparativas de modelo: ru con `rec_cyrillic` 0.000 / 0.000 / 0.003 (vs eslav 0.000 / 0.000 / 0.004); uk con cyrillic 0.003 / 0.002 / 0.011 (vs eslav 0.005 / 0.036 / 0.072); bg con eslav 0.000 / 0.000 / 0.011 (vs cyrillic 0.000 / 0.000 / 0.002). Se mantiene la asignación de la documentación (ru/be/uk → eslav).

## Chino y japonés (oct-2026)

Mismo método (`medir.py`, ~460 caracteres UDHR por idioma: `cmn_hans`, `cmn_hant`, `jpn`; fuentes YaHei / JhengHei / Yu Gothic). Mobile frente a server, CER limpia / media / fuerte:

| idioma | rec_zh (mobile) | rec_zh_server |
|---|---|---|
| zh | 0.354 / 0.035 / 0.058 | 0.315 / 0.026 / 0.028 |
| zh-tw | 0.147 / 0.043 / 0.419 | 0.130 / 0.065 / 0.240 |
| ja | 0.000 / 0.028 / 0.322 | 0.000 / 0.011 / 0.248 |

Se eligió el **server** (mejor en 7 de 9 celdas; cuesta 84 MB y es más lento por línea). Español y coreano sin cambios (es 0.000 / 0.000 / 0.012, ko 0.000 / 0.174 / 0.037, idénticos a los de arriba). `zh-CN` cae a `zh`.

- **Límite medido (zh limpia 0.31, zh-tw 0.13):** en páginas LIMPIAS y nítidas de texto CJK denso el detector se pasa de fino y fragmenta las líneas en cajas de 1-2 caracteres (179 cajas en zh limpia frente a ~14 líneas en la fuerte, donde el desenfoque las funde). Con `LEGERE_DET_DPI=1 LEGERE_DET_LADO=960` el CER baja a 0.099 y con `LEGERE_PRE=0` a 0.18 (una sola página sintética: no se cambió el comportamiento por defecto sin un corpus que lo respalde). Es el mismo tipo de fallo que ko 'media'.
- Resultados crudos en `benchmark/idiomas/resultados.json` (claves `zh`, `zh-tw`, `ja`).

## Hallazgos y límites

- **Vietnamita (`vi`) NO se soporta**: el charset de `rec_latin` no trae ~40 letras vietnamitas (ũ ơ ư ạ ả ấ ầ ế ệ ọ ộ ớ...); CER 0.22 / 0.23 / 0.27. `idioma='vi'` da error claro.
- **Árabe/persa/urdu/pashto/uigur**: el modelo emite en orden VISUAL; se añadió el reordenamiento a orden lógico (`RECONOCEDORES_RTL`, rachas LTR de latín/dígitos conservadas). Sin él el CER era 0.81 en árabe limpio; con él 0.004. Con `beam` activo en estos idiomas el reordenamiento NO se aplica (el beam construye su propia línea): no usarlos juntos.
- **Bug previo destapado y corregido** (`motores/sesiones.py`): el caché de grafo optimizado serializaba mal estos ONNX (53 entradas en vez de `x`) y toda inferencia desde la 2.ª ejecución fallaba. Ahora un caché incoherente no se publica.
- ko 'media' (0.174) es un fallo de DETECCIÓN (la página degradada se fragmenta en cientos de cajas), no de reconocimiento; ko limpia 0.000 y fuerte 0.037.
- Texto de 'fuerte' en th (0.218), fa/ur/ug (0.27-0.47) y árabe fuerte (0.125): degradación dura sobre escrituras cursivas/conjuntos; úsese con imágenes de calidad razonable.
- Nivel B con CER limpia > 0.10: az, lv, cv, os (0.28), mr, sa. `os` y `cv` son los más débiles.
- El dominio `es-legal` no se combina con idiomas no latinos (`ValueError`).
- Alcance de la medición: ~600 caracteres por idioma, UNA fuente por idioma, texto renderizado (no escaneos reales). Es evidencia de que el modelo lee el alfabeto, no un benchmark de calidad documental.
- Sin medir: av, ba, ce, ms, oc, ro, sd.

# Idiomas: segunda verificación (20-oct-2026)

Piezas: nivel con datos nuevos, regresión GT/XFUND, 8 idiomas ext pareado, seguridad de descarga, sustituciones.

Objeto: la versión con los idiomas añadidos. «Antes» = la versión previa (copia de trabajo propia), «después» = el cambio (otra copia), mismos modelos (copia propia de `modelos/`; `rec_latin_ext` bajado por el propio mecanismo del código), perfil `auto`.
Scripts en esta carpeta: `textos_v2.py`, `generar_v2.py`, `generar_v2b.py`, `correr_v2.py`, `correr_lista.py`, `analizar_v2.py`, `analizar_v2b.py` (no publicados), `v2_*.py`. Salidas: `analisis.txt`, `analisis2.txt`. Los `v2_*.py` leen `VER_REPO` (copia de trabajo del «después»), `VER_MODELOS` y `VER_MODELOS_ALT` (copia para el archivo alterado).

## Veredicto por pieza

| Pieza | Veredicto |
|---|---|
| Regresión (es, en, pt, fr, de y latinos no movidos) | VERIFICADO: texto idéntico en 100 % |
| `rec_latin_ext` en los 8 idiomas: no empeora | VERIFICADO (mejora en limpia/media; en degradado fuerte sin diferencia significativa) |
| Modelo ausente: error claro, sin caída silenciosa | VERIFICADO |
| Descarga: sha256, HTTPS, origen oficial, alterado rechazado | VERIFICADO |
| Sustituciones az/os: alcance | VERIFICADO (solo `idioma=az` / `os`); eficacia nula |
| Nivel A 48 -> 62 con datos nuevos | PARCIAL: se sostiene en limpia/media; en degradado fuerte solo parte |
| Conteo «80 -> 113 códigos» | PARCIAL: antes eran 83, ahora 113 (+30; la descripción del cambio dice «33 nuevos») |

## 1. Nivel con texto propio (24 idiomas, 4 fuentes/tamaños, semillas 40001+)

Textos propios (4 oraciones, no UDHR), Chrome headless: Times New Roman 28 px, Verdana 24, Segoe UI negrita 34, Calibri 21, y una tanda con Arial 30 px (condiciones del banco original) con las degradaciones del harness original (media/fuerte). Criterio de la documentación: nivel A = CER limpia <= 0.03 y fuerte <= 0.10.
Aviso: «fuerte» sobre Calibri 21 px destruye hasta es/en/pt (CER 0.45-1.0); se excluye de los promedios por ilegible para todos.

Arial 30 px (CER limpia / media / fuerte):

| idioma | limpia | media | fuerte | A |
|---|---|---|---|---|
| tr (ext) | 0.005 | 0.005 | 0.014 | sí |
| lt (ext) | 0.006 | 0.006 | 0.053 | sí |
| mt (ext) | 0.016 | 0.011 | 0.055 | sí |
| lv (ext) | 0.005 | 0.011 | 0.095 | sí (justo) |
| ro (ext) | 0.009 | 0.009 | 0.118 | no |
| is (ext) | 0.005 | 0.011 | 0.180 | no |
| az / vi (ext) | 0.073 / 0.147 | 0.073 / 0.160 | 0.107 / 0.245 | no (ya eran B) |
| ms | 0.000 | 0.000 | 0.005 | sí |
| sr-latn | 0.006 | 0.006 | 0.045 | sí |
| ku | 0.000 | 0.023 | 0.099 | sí (justo) |
| sah | 0.026 | 0.026 | 0.088 | sí |
| tyv | 0.000 | 0.006 | 0.062 | sí |
| oc | 0.000 | 0.000 | 0.103 | no (justo) |
| kv | 0.006 | 0.000 | 0.177 | no |
| mah | 0.071 | 0.064 | 0.109 | no (limpia 0.07: õ leída ō, ā leída ã) |
| kaa / mai / bho | 0.102 / 0.070 / 0.025 | 0.107 / 0.095 / 0.032 | 0.173 / 0.139 / 0.152 | no (B) |
| control es pt fr de en | 0.000 | 0.000-0.005 | 0.005-0.032 | sí |

Con las 4 fuentes (promedio, 3 fuentes legibles en fuerte): limpia <= 0.03 en todos salvo vi 0.153, az 0.073, mah 0.066, kaa 0.104, mai 0.152, bho 0.092; fuerte <= 0.10 solo en tr 0.048, lt 0.080, ms, oc 0.064, sr-latn; no en lv 0.177, mt 0.146, ro 0.157, is 0.171, ku 0.119, tyv 0.146, sah 0.153.
Lectura: la parte limpia/media del nivel A se sostiene (lv, mt, ro, lt, is, tr: 0.002-0.016 limpia). La parte «fuerte <= 0.10» depende de fuente y texto: con Arial 30 se sostiene en tr, lt, mt, lv, ms, sr-latn, ku, sah, tyv; NO en ro, is, kv, oc (justo). Las cifras del informe original (ro 0.073, is 0.090, kv 0.100) están en el borde y salen peores con otros textos/fuentes: no son un techo robusto.

## 2. Sin regresión (antes la versión previa vs después, texto exacto)

Mapa `IDIOMAS`: 83 -> 113 códigos, 11 -> 12 reconocedores; cambian de modelo SOLO az is lt lv mt ro tr (rec_latin -> rec_latin_ext); vi es nuevo; ningún código se quita; es, en, pt, fr, de, pl, hu, it... siguen en `rec_latin`.

| corrida | n | textos idénticos |
|---|---|---|
| GT 172: limpia, media, fuerte, sin `idioma=` (43 c/u) | 129 | 129 |
| GT limpia con `idioma=` es, fr, de, pt, en, pl, hu, it | 344 | 344 |
| GT media con `idioma=es` | 43 | 43 |
| XFUND 150 docs (es pt fr it de), sin `idioma=` | 150 | 150 |
| XFUND con `idioma=<su idioma>` (es pt fr it de) | 150 | 150 |

Errores en cualquiera de las corridas: 0. (GT estrato «leve» no corrido.)

## 3. Los 8 idiomas movidos: antes vs después pareado (IC95 bootstrap sobre imágenes)

312 imágenes (16 por idioma y nivel: 3 fuentes x 5 semillas + Arial 30) más 288 de la tanda 1. «Antes» de `vi` = `rec_latin` sin `idioma=` (antes `idioma='vi'` se rechazaba).

| idioma | media: antes -> después, delta [IC95] | fuerte: antes -> después, delta [IC95] |
|---|---|---|
| vi | 0.206 -> 0.158, -0.048 [-0.050,-0.045] | 0.305 -> 0.288, -0.017 [-0.035,+0.003] ns |
| az | 0.129 -> 0.073, -0.055 [-0.058,-0.052] | 0.186 -> 0.142, -0.044 [-0.052,-0.037] |
| is | 0.023 -> 0.013, -0.010 [-0.015,-0.006] | 0.150 -> 0.170, +0.020 [+0.000,+0.040] ns (borde) |
| lt | 0.048 -> 0.005, -0.043 [-0.045,-0.041] | 0.097 -> 0.088, -0.008 [-0.030,+0.022] ns |
| lv | 0.105 -> 0.010, -0.095 [-0.098,-0.092] | 0.156 -> 0.162, +0.006 [-0.016,+0.031] ns |
| mt | 0.058 -> 0.011, -0.047 [-0.050,-0.045] | 0.105 -> 0.095, -0.009 [-0.025,+0.008] ns |
| ro | 0.080 -> 0.011, -0.070 [-0.073,-0.066] | 0.139 -> 0.136, -0.003 [-0.026,+0.022] ns |
| tr | 0.027 -> 0.002, -0.025 [-0.028,-0.022] | 0.100 -> 0.063, -0.037 [-0.052,-0.019] |
| los 8 | -0.049 [-0.053,-0.045] n=128 | -0.012 [-0.019,-0.004] n=128 |

Limpia y leve (tanda 1): mejoras significativas en vi, az, lt, lv, mt, ro, tr (-0.03 a -0.10); is -0.004 ns. Ninguno empeora de forma significativa. Vigilar `is` en fuerte (+0.020, cota inferior del IC en 0.000). `az`: la ə se pierde siempre (0 ə emitidas en 33 imágenes). `vi`: las letras con punto debajo se borran (ạ ộ ủ ở ấ ọ ệ...), como dice el informe original.

### Modelo no descargado

Con red bloqueada (proxy inválido) y carpeta sin el modelo, `Legere(idioma='lv'|'vi'|'tr')` lanza `ModelosFaltantesError: No se pudo obtener el reconocedor rec_latin_ext (idioma='vi'): rec_latin_ext: agotados todos los espejos: https://huggingface.co/PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx/resolve/<commit>/inference.onnx ...`. Nombra modelo, idioma y espejo; NO cae a `rec_latin`. Con red: descarga bajo demanda, 8 042 023 bytes, sha256 `78881130...` (`v2_modelo_ausente.py` (no publicado)).

## 4. Seguridad de la descarga (`v2_descarga_alterada.py` (no publicado))

- sha256 del ONNX, del `inference.yml` y del charset fijados en código; HTTPS a `huggingface.co/PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx` (repo oficial) con commit fijo; el archivo bajado coincide con el hash fijado.
- `http://` y `file:///` se rechazan (`ErrorDescarga`).
- Descarga con 1 byte alterado: RECHAZADA, no queda archivo final.
- ONNX en disco con 1 byte alterado: RECHAZADO al crear la sesión (`modelo alterado ... SHA-256 ... no coincide`). Charset alterado: RECHAZADO.
- Nota: la verificación al cargar es perezosa (al crear la sesión de reconocimiento, p. ej. con una imagen con texto); con una página en blanco no se carga el modelo.

## 5. Sustituciones (az, os)

- `sustituciones_idioma()` devuelve algo solo para az y os (y variantes `AZ`, `az-Latn`, `az_az`); `None` para tr, es, kk, ru, ab, oc, vacío y `None`. `Legere(idioma=tr|vi|kk|es|ru)`, `Legere()` y `Legere(rec_modelo='rec_latin_ext')` sin `idioma=` NO la reciben (tabla CTC idéntica).
- Con `az` difieren 2 entradas de la tabla (Ǝ->Ə, ǝ->ə); con `os`, 2 (Æ->Ӕ, æ->ӕ). `Ə` ya existía: la sustitución duplica una columna (inocuo).
- Eficacia nula: 33 imágenes az con texto idéntico con y sin sustitución (33/33), 0 ə emitidas. `os` no medido (sin texto propio). Código inofensivo, sin beneficio demostrado.

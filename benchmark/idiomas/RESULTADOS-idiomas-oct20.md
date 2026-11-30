# Idiomas: cierre de la brecha con Paddle (20-oct-2026)

Alcance: inventario, modelos, medición, `legere info`/pruebas. Sin medir: los idiomas sin texto UDHR público siguen sin medir (lista abajo) y la paridad numérica contra el runtime Paddle no se corrió
(los ONNX son el export OFICIAL de PaddlePaddle, no una conversión propia).

Reproducir: `anadir_textos.py` (textos nuevos) y `medir.py --idiomas ... --extra iso=rec_latin_ext,...` (ver abajo).
Corridas con perfil `auto` actual (`equilibrado`, det_v6_tiny), distinto del de 17-oct (`maximo`, det_server): las celdas re-medidas
de lo ya existente no son comparables al milímetro (kv 0.108 -> 0.100, sq 0.107 -> 0.115); los números por idioma salen de
`resultados_oct20.json`.

## 1. Inventario (documentación PP-OCRv5 multilingüe de Paddle frente a `IDIOMAS`)

Paddle no tiene más modelos que los 12 de Legere (latin, eslav, cyrillic, arabic, devanagari, korean, th, el, ta, te, ch/server, en).
La brecha NO era de modelos sino de códigos que la documentación de Paddle asigna a esos mismos reconocedores y de DOS hallazgos:

- **Códigos que faltaban** (todos ya aceptados por `idioma=`): latin `ku pi rs_latin` (+ `sr-latn`); cyrillic `ady kbd dar inh lki lez tab mhr mo udm bua xal tyv sah kaa rs_cyrillic`;
  devanagari `mai ang bho sck new gom bgc`; arabic `bal`; vietnamita `vi`. Antes 80 códigos; ahora **113** (incluye alias de región y variantes zh).
- **Hallazgo 1:** el `rec_latin` de Legere es el espejo ModelScope/RapidOCR (502 entradas, 7.9 MB). El ONNX oficial VIGENTE de
  `PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx` (commit 89d3a50e), 8.04 MB, 836 entradas) es OTRO: trae letras que el espejo no
  (letón ā ē ģ ī ķ ļ ņ, maltés ċ ġ ħ, rumano ă ș ț, vietnamita ũ ơ ư...). Entra como `rec_latin_ext` (sha256 del onnx, del yml y del charset
  fijados en código, HTTPS HuggingFace, carpeta `descargas\idiomas_oct20`). Los otros 10 repos oficiales coinciden byte a byte con lo ya fijado.
- **Hallazgo 2:** el "vi" que Paddle declara sí tiene modelo, pero las letras con punto debajo (ạ ả ấ ầ ệ ọ ộ ớ...) no están en NINGÚN diccionario
  de Paddle: piso de error ~12 % de los caracteres. Vietnamita mejora (0.224 -> 0.157 limpia) pero sigue en nivel B.

## 2. Medición (mismo método: UDHR renderizado, Chrome, 3 niveles; CER limpia/media/fuerte)

Latinos, `rec_latin` -> `rec_latin_ext` (los 8 que cambian de reconocedor por defecto; el resto de latinos, incluido es, NO cambia):

| idioma | rec_latin | rec_latin_ext |
|---|---|---|
| lv | 0.111/0.111/0.128 | 0.002/0.003/0.068 A |
| mt | 0.065/0.060/0.079 | 0.009/0.008/0.039 A |
| ro | 0.065/0.071/0.090 | 0.006/0.008/0.073 A |
| lt | 0.031/0.033/0.056 | 0.000/0.010/0.040 A |
| is | 0.033/0.033/0.100 | 0.018/0.018/0.090 A |
| tr | 0.029/0.028/0.059 | 0.000/0.000/0.015 |
| az | 0.135/0.134/0.171 | 0.095/0.096/0.132 (falta la ə) |
| vi | 0.224/0.224/0.264 | 0.157/0.157/0.210 |

Pruebas con `rec_latin_ext` en TODO latino (no se adopta fuera de los 8: sin diferencia que pague tocar el camino por defecto): da 0.010->0.000, pl 0.020->0.001, no, sv, hu... iguales o mejores dentro de ruido;
únicos peores: `oc` fuerte 0.080 -> 0.107 (pierde el nivel A, por eso oc queda en `rec_latin`) y es fuerte 0.009 -> 0.012. Cambiar el default de es/en/fr exigiría GT 172: NO hecho.

Idiomas nuevos medidos (13 con texto UDHR): A: oc 0.008/0.013/0.080, ms 0.000/0.000/0.002, ku 0.004/0.025/0.082, sr-latn 0.013/0.013/0.036, mah 0.000/0.000/0.005,
sah 0.019/0.021/0.057, tyv 0.021/0.015/0.060. B: kaa 0.018/0.033/0.102, kbd 0.051/0.037/0.054, ady 0.080/0.059/0.093, mai 0.070/0.079/0.155, bho 0.055/0.053/0.064.

## 3. Por qué los medidos no están en nivel A, e ideas probadas

Cobertura del diccionario (letras del texto que el modelo NO puede emitir): az ə (61/738), os ӕ (74/495), ab ҵ (5/595), vi 87/712 letras con punto debajo. Es piso duro: el modelo no se re-entrena aquí.

- **Sustitución de letras parecidas** (`SUSTITUCIONES_IDIOMA`: az ǝ/ә -> ə, os æ -> ӕ, 1 a 1 en la tabla CTC): az 0.095 -> 0.095 (sin efecto) y, con la probabilidad de la columna ə multiplicada hasta x100, tampoco cambia: el modelo **nunca** emite ə (la borra). os 0.283 -> 0.269 (mejora marginal, sigue B). **Veredicto: refutado como palanca de nivel; se deja el mecanismo (inocuo, solo con `idioma=az|os`).**
- **Devanagari (hi 0.069, mr, ne, sa, bh) y telugu (0.074):** diff por carácter: el modelo pierde matras/anusvara/conjuntos (ं ा ो, ्र, ्त) y confunde conjuntos; es error de reconocimiento, no de normalización Unicode (NFC no cambia nada) ni de dirección. Sin palanca barata. Árabe/persa/urdu/uigur: la caída está en media/fuerte (degradación), RTL ya resuelto.
- **Lo que sí subió el nivel:** el diccionario ampliado (lv, mt, ro, lt, is) y la medición de idiomas nuevos.

## 4. Resultado

- Códigos aceptados: 80 -> **113** (idiomas distintos cubiertos = los ~106 de Paddle; la diferencia son alias).
- Medidos: 74 -> **88** (+vi). **Nivel A: 48 -> 62** (+is lt lv mt ro tr kv, +oc ms ku sr-latn mah sah tyv; ninguno pierde nivel). 
  Aviso: tr y kv suben en parte por la recorrida con el perfil actual (kv 0.108 -> 0.100, justo en el umbral).
- Sin medir (sin texto público utilizable): av ba ce sd dar inh lki lez tab mhr mo udm bua xal ang sck new gom bgc bal pi.
- Costo: `rec_latin_ext` 8 MB, descarga bajo demanda al primer `Legere(idioma=...)` de esos 8; sin variables `LEGERE_*` nuevas.

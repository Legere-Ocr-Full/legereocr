# VLM por API frente a Legere + LLM de texto: calidad y costo REAL

Arnés para medir, con páginas de bancos PÚBLICOS, si un VLM leyendo la imagen (qwen3-vl-plus) rinde
más que Legere + un LLM de texto barato (qwen3.7-plus, mimo-v2.6-pro), y cuánto cuesta cada pila según el `usage`
facturado. La preparación (fase 1) no usa red; la corrida real requiere claves de API.

**Prohibido enviar** el GT 172, los 13 casos o algo de el corpus real. Solo estos bancos:

| tarea | banco | páginas | verdad / métrica |
|---|---|---|---|
| T1 transcripción | OmniDocBench `prueba`, inglés, sin tablas ni fórmulas aisladas (esas tienen su evaluador) | 50 | texto de los bloques de lectura en su `order`; CER sin espacios + F1 de palabras (con encabezados y pies) |
| T1 transcripción | XFUND val es+de, degradadas con el `fuerte` de `benchmark/idiomas/medir.py` | 30 (15+15) | texto de los segmentos; igual |
| T2 campos | CORD v2 test (fotos de recibos) | 100 | `gt_parse` aplanado, F1 de pares (campo, valor) de Donut: estricto y laxo |
| T2 pares | XFUND val es+de | 50 (25+25) | pares pregunta→respuesta de `linking`; F1 voraz con clave y valor normalizados (exacto y similitud ≥ 0.8) |

## Pilas (mismo prompt por tarea; solo cambia la frase de modalidad, ver `comun.py`)

`a_legere` (T1, sin API) · `b_legere_qwen37` · `c_legere_mimo` · `d_vl_plus` (qwen3-vl-plus con imagen ~150 DPI: lado largo
1753 px, nunca se amplía) · `e_qwen37_img` (qwen3.7-plus con imagen; si la API responde 400 a la primera, se marca
`_NO_ACEPTA_IMAGEN` y se omite). Temperatura 0, sin thinking (`enable_thinking:false` en Qwen, `thinking:{type:disabled}`
en MiMo: **verificar en la prueba de humo** que el `usage` no trae tokens de razonamiento). A Legere → LLM entra el
Markdown (T1) o el layout-texto (T2).

## Comando exacto (PowerShell; el python del repo = `.venv\Scripts\python.exe`)

```powershell
$env:VLM_TRABAJO='<carpeta-de-trabajo>'                       # carpeta de trabajo FUERA del repo (~0.8 GB)
$env:LEGERE_OMNI_BASE='<repo>\benchmark\externos\datos\omnidocbench'
$env:LEGERE_DESCARGAS='<descargas>'       # xfund/ y cord_v2/
$env:LEGERE_MODELOS='<repo>\modelos'; $env:LEGERE_ARENA='0'
$env:VLM_ENV='<archivo llm.env>'             # DASHSCOPE_API_KEY, DASHSCOPE_BASE_URL, MIMO_API_KEY, MIMO_BASE_URL
$env:VLM_TOKENIZADORES='<descargas>\costo_tokenizadores'   # solo para --simular

# 1) bancos, verdades e imágenes (local)
.venv\Scripts\python.exe -X utf8 benchmark\comparativa\vlm_api\banco.py
# 2) salidas de Legere (CPU, bajo tope, segundo plano; reanudable)
python -I <repo>\benchmark\con_tope.py --gb 8 -- .venv\Scripts\python.exe -X utf8 benchmark\comparativa\vlm_api\legere_lado.py
# 3) estimacion sin red (python con `tokenizers`, SIN -I si esta en el sitio de usuario); corrida completa estimada: ~1.05 USD
& <python con tokenizers> -X utf8 benchmark\comparativa\vlm_api\correr.py --simular
# 4) humo: 2 páginas por pila (una T1, una T2); revisar cache\ y gasto antes de seguir
.venv\Scripts\python.exe -I -X utf8 benchmark\comparativa\vlm_api\correr.py --humo
# 5) corrida completa (reanudable; caché por (pila, página); para sola al llegar a 15 USD de `usage` acumulado)
.venv\Scripts\python.exe -I -X utf8 benchmark\comparativa\vlm_api\correr.py [--hilos 4] [--pilas d_vl_plus,...]
# 6) puntuar (calidad, invento, USD reales, latencia p50/p95, pareado con IC95)
.venv\Scripts\python.exe -I -X utf8 benchmark\comparativa\vlm_api\puntuar.py --salida r.json
```

Una clave o URL vacía cuenta como ausente: `correr.py` no envía nada y lo dice. Las claves y cabeceras nunca se
imprimen ni se guardan (la caché guarda solo texto, `usage`, USD, latencia). 429/5xx: reintento con espera
exponencial (respeta `Retry-After`). `data_inspection` u otro 400 por página: queda en `errores.json` y no se cobra.

## Métricas y las cuatro hipótesis

- Calidad: T1 CER (menor mejor) y F1 de palabras; T2 F1 de campos / de pares. Tablas por banco en `puntuar.py`.
- **Invento**: palabras (T1, ≥ 3 letras) o valores (T2) emitidos que no están en la verdad ni en el OCR de la página.
- **USD reales** = `usage.prompt_tokens` y `completion_tokens` × precio de `costo_pagina.PRECIOS`; en las pilas con
  Legere se suma su CPU (0.41056 USD/h × 1.06 s). Se compara con `simulacion.json` (la estimación de este arnés).
- Latencia p50/p95 (en b/c: llamada + segundos de Legere). Con carga y `--hilos > 1` no es cifra publicable: repetir con
  `--hilos 1` para la cifra final.
- Pareado: bootstrap de la diferencia media (10 000 remuestreos) entre cada par de pilas en la métrica principal.
- H1 (limpio: VLM ≈ Legere; degradado: Legere gana) = `omni` y `xfund_deg`, `a` frente a `d`. H2 (CORD: VLM ≥ Legere+LLM;
  XFUND: Legere+LLM ≥ VLM) = `cord` y `xfund_kv`, `d` frente a `b`/`c`. H3 = `tasa_invento`. H4 = `h4_*`: tokens de imagen
  facturados (`prompt_tokens_details.image_tokens`, o prompt − instrucción) frente a `tokens_imagen`.

## Límites conocidos

- Las páginas OmniDocBench son las 191 imágenes locales; la partición `prueba` en inglés sin tablas/fórmulas limita el
  universo, y es una muestra sembrada (semilla 2026), no el banco completo.
- La salida estimada en `--simular` es la longitud de la verdad (T1) o 1.3× su JSON (T2): una cota, no el costo real.
- JPEG q92 para el VLM: la compresión es parte de lo enviado. El tope de píxeles de la API (2 621 440) reduce de nuevo
  las pocas imágenes que lo pasan.
- No hay más de una repetición por página (temperatura 0): la varianza entre corridas no se mide.

# CJK denso y limpio: «ruidosa» falsa y reglas partidas por trazos de ideograma (oct-2026)

Límite: queda el ruido `fuerte` en zh-tw/ja (residual, abajo). Este informe reúne las cifras de las corridas.

## Causa raíz (no era el detector)

1. La bandera `ruidosa` del diagnóstico (diferencia con la mediana 3x3) sale verdadera en ideogramas nítidos de trazo
   fino. La receta de ruido (mediana) entonces destruye los trazos: CER 0.25 frente a 0.01.
2. `partir_en_reglas` toma el trazo vertical de 日 中 上 (~90 % del alto) por una regla de celda y trocea la línea.
   Eso daba las «cajas de 1–2 ideogramas» que se atribuían al detector .

Arreglo, solo con idioma CJK (`zh`, `zh-tw`, `ja`; `perfiles.es_cjk`):
- `ruidosa` exige además ruido en el fondo, lejos de la tinta (`_ruido_fondo` ≥ 0.5);
- una regla debe cubrir el 97 % del alto y seguir por encima y por debajo de la caja (`_regla_continua`).

Con alfabeto latino nada cambia: `cjk=False` por defecto deja los caminos tal cual, y `_ruido_fondo` ni se evalúa
(cortocircuito). Se probó también unir cajas vecinas antes del rec (H1 del ítem 7). Se quitó porque la causa no era
el detector.

## Números

Banco de líneas fijas (texto UDHR, `benchmark/idiomas/cjk_banco.py`), CER por condición:

| Idioma | Condición | Antes | Después |
|---|---|---|---|
| zh | limpia / media / fuerte | 0.300 / 0.151 / 0.026 | **0.000 / 0.004** / 0.026 |
| zh-tw | limpia / media / fuerte | 0.210 / 0.246 / 0.259 | **0.006 / 0.058** / 0.259 |
| ja | limpia / media / fuerte | 0.039 / 0.028 / 0.325 | **0.000 / 0.000 / 0.220** |

Páginas de 7 líneas (letra de 22, 26 y 30 px, dos variantes; 6 páginas por idioma). Legere, techo (rec sobre las cajas
verdaderas) y Paddle (PP-OCRv5 por defecto, mismo banco):

| Idioma | Legere | Techo | Paddle |
|---|---|---|---|
| zh | **0.0007** | 0.0007 | 0.0021 |
| zh-tw | **0.0065** | 0.0065 | 0.0079 |
| ja | **0.0000** | 0.0000 | 0.0023 |

Legere alcanza su techo y queda a la par de Paddle o por delante.

XFUND (50 formularios por idioma, CER de página con el orden de la verdad; lo que vale es la comparación pareada):

| Idioma | Antes | Después | Mejor / peor / igual | Signo, p |
|---|---|---|---|---|
| zh | 0.436 | 0.426 | 42 / 2 / 6 | 1e-10 |
| ja | 0.308 | 0.298 | 35 / 3 / 12 | 7e-8 |

Suite rápida: 2342 passed, 15 skipped.

## Residual

Ruido `fuerte` en zh-tw (0.259) y ja (0.220): la receta de ruido sigue siendo la que corresponde ahí, pero los trazos
finos no la aguantan. Ideas para otra iteración: mediana más suave o bilateral solo en CJK, y medir el techo con la página
sin preprocesar.

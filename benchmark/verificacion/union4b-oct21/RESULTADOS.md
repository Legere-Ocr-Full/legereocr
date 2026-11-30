# Segunda verificacion de `mejora-union4` (colmap/colnum, sintabla/sinext) - 21-oct-2026

Piezas: falsas de colmap, falsas de sintabla, positivos perdidos, reales. Veto propuesto y medido en la versión de prueba.
Veredicto: **parcial**. En un banco adversario nuevo la etapa 4 integrada deja 31/126 falsas de `colmap` (0.246, IC95 [0.179,0.328]) y 10/126 de
`sintabla` (0.079 [0.044,0.140]); con tres vetos pequenos (`numrob`, `colseq`, `sinperfil`, por defecto en esta versión) ambas bajan a 0/126
(IC95 superior 0.030) y el recall del autor no se mueve (union2 289/324, aj 35/35, cf 29/29, ad 10/44; 0 falsas en todos sus bancos).

## Banco (generador propio `generar.py`, semillas 60000+, 28 tipos x 7 documentos x {limpio, degradado} = 392 documentos de 2 paginas)

Tabla al pie de la 1.a pagina; la 2.a trae otra tabla (colmap) o renglones sin lineas (sintabla). Acentos, 6 familias de letra, 5 estilos de tabla,
contrato sintetico 202600000926. Datos en carpeta temporal fuera del repo.

| Familia | Integrada (etapa 4) | Con vetos | Tipos |
|---|---|---|---|
| nc (falsas colmap, n=126) | 31 = 0.246 [0.179,0.328] | **0 [0,0.030]** | 3a4/4a3 con numeracion que reinicia 3+3, anexo sin titulo 6, firmas 10, resumen sin titulo 9; con titulo o con `Item` reiniciando: 0 |
| ns (falsas sintabla, n=126) | 10 = 0.079 [0.044,0.140] | **0 [0,0.030]** | numerales «n. Anexo / folios / pag.» que siguen la cuenta 10; indice, pie de contacto, firmas, texto a 3 columnas: 0 |
| ambiguas (n=28) | 19 | 19 | 3a4 con numeracion que SIGUE 13/14; lista con cabecera repetida y sin `Item` 6/14 |
| positivos (n=112) | 79 = 0.705 (base etapa 3: 14) | 73 = 0.652 | col perdida 35/56 -> 31/56; sin bordes 33/42 -> 31/42; cabecera con ruido 11/14 igual |

Las «ambiguas» no son falsas medibles: tabla chica -> grande con la cuenta que sigue, o la misma tabla sin su columna `Item`, es indistinguible de una
continuacion con una columna perdida; se reportan aparte y no se intenta vetarlas. Positivos que siguen sin unirse: cabecera con ruido y columna perdida
(3/14) y continuacion sin cabecera ni bordes (9/14).

## Causas de las falsas

1. **Numeracion ilegible**: el OCR deja la primera celda del cuerpo como «e», «←» o «-» y el veto `numeracion_reinicia` no ve nada; la cabecera chica
   esta contenida en la grande y `colmap` une. Solo pasa en degradado; `numrob` quita 8 de las 31.
2. **Sin numeracion que contradiga**: resumen tras detalle, firmas o subtabla con la cabecera contenida y las fronteras izquierdas en la otra: la
   cabecera «repetida» pesa 3.0 y basta sola (las 23 restantes).
3. **sintabla con una sola senal**: numerales «13. 14. 15.» con tres columnas de renglones alineadas; la numeracion sigue por casualidad (10).

## Veto (en `legereocr/post/union_paginas.py`; por defecto en esta versión)

- `numrob`: si la primera fila del cuerpo es ilegible, lee el numero de las 3 filas siguientes y resta su posicion (afecta tambien a positivos).
- `colseq`: `colmap` solo perdona columnas distintas si ademas hay `numeracion_continua` (la cabecera contenida deja de bastar sola).
- `sinperfil`: en `sintabla` con una sola senal, cada columna con >= 3 fragmentos debe ser numerica/texto igual que la de la tabla previa
  (columna asignada por el borde izquierdo mas cercano).
- `sinambas` (opt-in, no por defecto): `sintabla` exige cabecera repetida Y numeracion; quita las 16 de `ns` pero cuesta 1 en aj y 1 en cf y 10/14 de `p_sin_cab`.

Bancos del autor (`medir_autor.py` (no publicado); casa no se re-midio: su cache no esta en esta máquina):

| Banco | etapa 4 integrada | + numrob | + numrob,colseq,sinperfil |
|---|---|---|---|
| u2 (324 pos / 72 neg) | 289, 0 falsas | 291 (dR +0.086 [+0.056,+0.117]) | **289**, 0 falsas (dR +0.080 [+0.052,+0.111]) |
| aj / cf / ad | 35 / 29 / 10, 0 falsas | igual | igual, 0 falsas |

`numrob` solo gana 2 en u2 pero `colseq` los devuelve (esos 2 no tenian cuenta legible que sigue). Costo del veto: positivos con la columna perdida SIN numeracion
legible (ya no se unen). Todos los 17 sintabla de u2 traen ambas senales; aj y cf ganan 1 cada uno con una sola senal, y siguen ganandolo con `sinperfil`.

## Reales (solo conteos)

50 PDFs (semilla 9090, ventana de 4 paginas, 189 paginas): 71 fronteras con tabla a ambos lados, 10 uniones en la base; `colmap`: 0 nuevas, 0 perdidas;
`sintabla`: **0 decisiones**. Fronteras «tabla -> pagina sin tabla»: 11 en esa muestra; con las caches de los verificadores anteriores (13 + 25 PDFs
mas) son 20 (18 distintas). Revise a mano las 18: 12 prosa o clausulas tras una tabla chica o ficha, 3 paginas casi vacias o de fotos, 1 otra tabla
distinta, 2 continuaciones reales SIN cabecera ni numeracion (una lista de casillas, una fila de total + firma): ninguna alcanzable por `sintabla`
(correctamente en silencio; 0 falsas). No hubo 20 decisiones nuevas que revisar: la etapa 4 no se ejercita en este corpus, como ya decia el autor.
Una segunda corrida de 150 PDFs con ventana 6 se cancelo (5 PDFs por 35 min con la máquina ocupada).

## Reproducir

```
python -I -X utf8 benchmark/verificacion/union4b-oct21/generar.py DIR 12 60000     # luego dejar man.json con id < 7 por tipo   # no publicado
PYTHONPATH=<wt> python -X utf8 benchmark/verificacion/union2-oct20/ocr.py DIR       # bajo con_tope.py   # no publicado
PYTHONPATH=<wt> python -X utf8 benchmark/verificacion/union4b-oct21/medir.py DIR CFG1 [CFG2..]              # CFG = LEGERE_UNION_EXTRA   # no publicado
PYTHONPATH=<wt> python -X utf8 benchmark/verificacion/union4b-oct21/medir_autor.py DATOS2 AJENOS CFG1 [..]   # no publicado
LEGERE_CORPUS_REAL=... LEGERE_V4B_CACHE=... python benchmark/verificacion/union4b-oct21/reales.py 9090 50 4 SALIDA_LOCAL.json   # no publicado
```
Pruebas nuevas: `tests/test_union_vetos_verif.py` (7). Suite rapida: 2525 passed, 20 skipped. No se borro ni cambio ninguna prueba existente.

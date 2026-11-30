# Verificacion independiente de la escalada con eleccion por texto

Alcance: cuatro piezas (fuera de alcance: un banco con tablas de lineas finas y mas documentos distintos, ver Veredicto).

Metodo: arbol de codigo = copia aislada del código, perfil `auto` (equilibrado), `LEGERE_ESCALAR=0` («sin») frente a
`LEGERE_ESCALAR=1` con `LEGERE_ESCALAR_ELECCION=reemplazar` y `=texto`; una pasada de punta a punta por config (no se
re-puntuan salidas guardadas). CER sobre las lineas confiables, agregado = Σ distancia / Σ caracteres GT. IC95 = bootstrap
pareado por pagina (o por documento donde se dice), 5000 remuestras. Banco propio: `generar.py` (semillas 40000-40143, texto
100 % sintetico, contrato `202600000926`), 144 paginas de 1654x2339, 5 maquetas (prosa, formulario, tabla, letra chica,
listado), 12 fuentes, 72 `fuerte` (3-4 danos de: desenfoque, ruido, JPEG q6-18, baja resolucion, tinta tenue, sombra,
pliegue, margenes sucios) y 72 `moderado` (1-2 danos). Scripts: `medir.py`, `analizar.py`; datos por pagina (sin texto):
`banco_por_pagina.json`, `gt_por_pagina.json`.

## 1. Banco nuevo (144 paginas)
| config | CER agregado | vs sin (IC95) |
|---|---|---|
| sin escalada | 0.1239 | - |
| reemplazar | 0.1140 | -0.0099 [-0.0335, +0.0073] (no signif.) |
| texto | 0.1126 | -0.0113 [-0.0322, -0.0005] (signif., por poco) |
texto vs reemplazar: -0.0014 [-0.0115, +0.0063] (sin diferencia). 36 paginas (25 %; 31 % de las `fuerte`, 19 % de las
`moderado`) pasan la compuerta 0.07; `texto` adopta la pasada grande en 11 y mantiene la base en 25; `reemplazar` adopta
las 36. Paginas con el texto distinto de «sin» fuera de las 36: 0 de 108.
- Por estrato: `fuerte` 0.1627 / 0.1529 (reemplazar) / 0.1584 (texto); `moderado` 0.0848 / 0.0749 / 0.0665.
  En `fuerte`, `texto` NO supera a `reemplazar` (+0.0055, IC [-0.0008, +0.0149]); en `moderado` si (-0.0084, no signif.).
- Por maqueta (sin / reemplazar / texto): tabla 0.4376 / 0.4198 / 0.4316; letra chica 0.1283 / 0.1119 / 0.1052; formulario
  0.0406 / 0.0399 / 0.0411; prosa 0.0250 / 0.0253 / 0.0248; listado 0.0098 / 0.0088 / 0.0098. Solo letra chica mejora con `texto`
  de forma apreciable; formulario empeora un pelo (+0.0005, IC [-0.0050, +0.0064]).
- **La ganancia NO se sostiene fuera de unas pocas paginas**: 4 paginas dan el 99.9 % de los 4044 caracteres ganados (una sola,
  una letra chica donde el detector tiny no ve bloques enteros, da el 81 %: 3587 -> 329 errores). Quitadas esas 4, el delta es
  -0.0000 [-0.0003, +0.0003]. CER medio por pagina: mejora en 7 paginas, igual en 134, peor en 3.
- Oraculo por pagina entre «sin» y «reemplazar» sobre las 36: 0.1087 (texto 0.1126 recoge el 74 % de esa brecha).
- GT 172 de punta a punta (misma metodologia, `gt_por_pagina.json`): sin 0.0477, reemplazar 0.0492, texto 0.0452.
  texto vs sin -0.0025, IC95 por pagina [-0.0062, -0.0000], por documento (43) [-0.0058, -0.0001]; texto vs reemplazar -0.0040
  [-0.0083, -0.0008]. Reproduce el patron del autor (0.0477 / 0.0491 / 0.0446): el orden y el signo se confirman, la magnitud de
  `texto` es algo menor (0.0452 vs 0.0446; el autor re-puntuo salidas de otra config). 23 paginas escaladas (13 %), `texto`
  adopta 7. 4 paginas dan el 102 % de la ganancia (las demas, neto +0.0001); sin ellas el delta es +0.0001 [-0.0000, +0.0002].

## 2. Donde pierde `texto`
Entre las 11 paginas del banco donde adopta la pasada grande, 3 empeoran (p106 +39 car., p100 +5, p121 +5); en GT, 2 de 7
(gt_002 fuerte +17, gt_021 media +1). Mecanismo, visto en p106 (formulario con cajas, desenfoque + ruido + pliegue + sombra):
la pasada grande lee MAS caracteres «confiables» pero parte son basura de los marcos (`|`, `[`, `1 1 1 2 1 8 1 1 1`,
`20260XXX926`); contar caracteres premia ese texto. Igual en p121: motas de margen leidas como `�`. Lo contrario tambien pasa:
`texto` mantiene la base en 25 paginas donde `reemplazar` habria ganado (p022 612 -> 9, p081 30 -> 0, p059 17 -> 0): ahi la
mejora es de sustitucion (misma cobertura), que la regla por cantidad de texto no ve; pero `reemplazar` tambien pierde
fuerte donde `texto` se salva (p143 894 -> 2351; en GT gt_033 +0.0703, gt_031 +0.0476).
Prueba de arreglo (repeticion offline sobre los textos de las dos pasadas, banco y GT): contar solo alfanumericos, lineas con
>= 60 % alfanumericos o tokens de >= 2 letras da CER de 0.1108-0.1116 (banco) y 0.0451 (GT) frente a 0.1113 y 0.0452 con la regla
actual; contar palabras empeora el GT (0.0466). Diferencias dentro del ruido (decenas de caracteres sobre 4 paginas), asi que
NO se toca el codigo: no hay arreglo pequeno y robusto.

## 3. Vigilancia
- **Paginas limpias** (60 sinteticas sin dano, semillas 41000+, 5 maquetas; `limpias_por_pagina.json`): `texto` nunca empeora
  (0 peores; texto distinto de «sin» en 3 de 60, las 3 mejores), CER 0.0508 -> 0.0506 (-0.0002 [-0.0006, +0.0000]). Pero 10 de
  60 limpias (17 %) pasan la compuerta 0.07 y pagan la segunda pasada (`prop_conf_baja` max 0.245: letra chica y tablas con marcos).
  `reemplazar` en esas mismas 60 mejora las 10 (0.0508 -> 0.0501, -0.0007 [-0.0013, -0.0003], signif.) y `texto` deja
  parte de esa mejora (diferencia texto-reemplazar +0.0005 [+0.0001, +0.0009]). GT limpia (43): 3 escaladas, 0 adoptadas, 0 textos
  distintos de «sin». Paginas no escaladas: texto identico a «sin» en 108/108 (banco) y 149/149 (GT, no escaladas).
- **XFUND** (150 docs, de punta a punta, `xfund.json`): sin F1 0.9220 / CER libre 0.0673; texto 0.9225 / 0.0662 (vs sin: F1
  +0.0005 [-0.0006, +0.0017], CER -0.0011 [-0.0027, +0.0003]); reemplazar 0.9232 / 0.0649 (F1 +0.0012 [-0.0004, +0.0028], CER
  -0.0024 [-0.0052, -0.0003], signif.). texto vs reemplazar: CER +0.0013 [-0.0001, +0.0036]. 43 docs escalados (29 %), `texto`
  adopta 22. Ninguna regla pierde: confirma «XFUND sin perdida» (las cifras coinciden con las del autor: 0.9220/0.0673 y 0.9225/0.0664).
- **Paginas reales** (80 al azar, semilla 40500, `LEGERE_ESCALAR=1` + texto; solo conteos): 1 escalada (1.3 %), 0 adoptadas; 1 con
  `prop_conf_baja` > 0.07; cuantiles 50/90/99 de `prop_conf_baja`: 0.000 / 0.040 / 0.109. La escalada casi nunca se dispara en
  paginas reales de este tipo (el 13 % del GT y el 25 % del banco son estratos degradados a proposito).

## 4. Costo relativo (intercalado, CON CARGA: otros procesos corren a la vez)
Mismo proceso, dos instancias, orden alternado por pagina, calentadas (`intercalado.py` (no publicado); banco de 144, 36 escaladas = 25 %):
texto / sin = 1.44 en total (IC95 por pagina [1.31, 1.59]); paginas escaladas 2.20x (36), no escaladas 1.05x (108; ruido de carga).
Con la fraccion real de 1.3 % de paginas reales el costo esperado seria ~1.02x; con el 13 % del GT, ~1.2x (el autor: 1.14x con
compuerta del 10 %, 1.41 el cociente de la variante completa). No se afirma ninguna velocidad absoluta.

## Veredicto por afirmacion del autor
| Afirmacion | Veredicto |
|---|---|
| GT 172: 0.0477 -> 0.0491 (reemplazar) -> 0.0446 (texto) | Confirmada en orden y signo de punta a punta: 0.0477 / 0.0492 / 0.0452 (texto vs sin -0.0025 [-0.0062, -0.0000]; texto vs reemplazar -0.0040 [-0.0083, -0.0008]) |
| Apoyada en pocos documentos (4 = 55 %) | Confirmada y agravada: 4 paginas = 102 % de la ganancia GT, 99.9 % en el banco nuevo; sin ellas el delta es 0 |
| 13 % de paginas escaladas | GT 13 % (23/172); banco 25 %; XFUND 29 %; paginas reales 1.3 % |
| Se sostiene fuera del GT | Parcial: banco nuevo -0.0113 [-0.0322, -0.0005] (signif. por poco), pero por 4 paginas; XFUND no signif. |
| `texto` mejor que `reemplazar` | Solo en GT. Banco: -0.0014 [-0.0115, +0.0063]; XFUND y limpias: `reemplazar` igual o mejor. Que reemplazar «empeora» se debe a ~7 paginas GT y a p143 del banco |
| Costo 1.14x con compuerta 10 % | Parcial: 1.44x al 25 % escaladas, pagina escalada 2.2x; ~1.02x en reales |
| XFUND sin perdida; 13 casos 10/13 | XFUND confirmada. Los 13 casos no se repitieron |

**Merece ser defecto de `maximo`?** Si, con reservas. No se vio dano en cuatro conjuntos (GT, banco, XFUND, 60 limpias; 0 paginas
sin escalar cambian) y su costo en paginas reales es ~1-2 %; rescata paginas donde el detector tiny pierde bloques enteros, que es
el caso grave. Pero la evidencia es de un rescate raro y concentrado (3 % de paginas) y de significacion limite; la ventaja
sobre `reemplazar` solo existe en el GT, y la regla pierde ante marcos/motas leidos como texto (p106, p121). Si se activa, que sea
solo en `maximo` y manteniendo `LEGERE_ESCALAR_ELECCION=reemplazar` como alternativa documentada; no en `equilibrado`.

## Reproducir
`generar.py <tmp>/ver_selector/banco --n 144` (y `--n 60 --semilla 41000 --limpias`), luego `medir.py LISTA SALIDA {sin|reemplazar|texto}`
con `LEGERE_ARBOL`/`LEGERE_MODELOS` y bajo `con_tope.py --gb 8`; `analizar.py`, `puntuar_xfund.py`, `intercalado.py`, `conteos_reales.py` (no publicados).

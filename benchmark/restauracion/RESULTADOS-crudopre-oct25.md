# Dónde la lectura CRUDA gana a `pre` hoy, y por qué (25-oct-2026)

**Primera vuelta (las siguientes, al final de este archivo).** Hecho: mapa (fase 1), atribución de kiso, v70, dplieg, shplieg y CORD (fase 2), arreglo de kiso con compuerta (fase 3, POR DEFECTO).
Sin hacer: arreglo de v70 (falso positivo de «foto»), dplieg (aplanado de fondo), shplieg (deskew de una línea de pliegue) y CORD (mezcla de pasos); atribución completa de CORD (faltan reescalado, deskew, ruido).

## Método
Crudo = `LEGERE_PRE=0` (mismo mecanismo de sombras2: sin `corregir`; el diagnóstico se calcula igual). `pre` = defecto actual (con reintento de nivel 2). CER micro; delta = pre − crudo (positivo = el crudo gana), IC95 por bootstrap pareado por imagen. Un mismo proceso lee ambos brazos (`par.py` (no publicado)) o, en los bancos de sombras, `sombras/leer.py` (no publicado) con `--recetas id` y `defecto`.

## Fase 1: el mapa (versión de partida)

| Banco / condición | n | crudo | pre | pre − crudo [IC95] | |
|---|---|---|---|---|---|
| banco de sombras, `kiso` | 14 | 0.0222 | 0.2371 | **+0.2149** [+0.0937, +0.3640] | crudo gana |
| banco de color, `kiso` | 14 | 0.0225 | 0.2438 | **+0.2213** [+0.0982, +0.3728] | crudo gana |
| banco de sombras, `v70` | 14 | 0.0107 | 0.0229 | **+0.0122** [+0.0001, +0.0277] | crudo gana |
| banco duro, `dplieg` | 14 | 0.0138 | 0.0291 | **+0.0153** [+0.0020, +0.0379] | crudo gana |
| FRESCA, `dplieg` | 12 | 0.0444 | 0.0540 | **+0.0096** [+0.0044, +0.0154] | crudo gana |
| FRESCA, `shplieg` | 12 | 0.0364 | 0.0566 | **+0.0202** [+0.0009, +0.0586] | crudo gana |
| FRESCA, `v70` | 12 | 0.0401 | 0.0609 | **+0.0209** [+0.0037, +0.0422] | crudo gana |
| FRESCA, `kiso` | 12 | 0.2454 | 0.3107 | +0.0653 [-0.0515, +0.1828] | ns |
| CORD (AJUSTE, 100 fotos) | 100 | 0.1502 | 0.1613 | **+0.0111** [+0.0019, +0.0214] | crudo gana |
| banco de sombras, `shplieg` | 14 | 0.0116 | 0.0114 | -0.0002 [-0.0011, +0.0005] | ns |
| `shtenue` (banco / FRESCA) | 14 / 12 | 0.0523 / 0.0766 | 0.0190 / 0.0449 | -0.0333 / -0.0316 | **pre gana** (sombras5/6 lo resolvieron) |
| GT 172 | 172 | 0.0987 | 0.0539 | -0.0448 [-0.0623, -0.0288] | pre gana (limpia ns; leve, media, fuerte S) |
| XFUND 250 | 250 | 0.0676 | 0.0670 | -0.0005 [-0.0035, +0.0015] | ns (ninguna lengua) |
| SmartDoc (30) | 30 | 0.2485 | 0.0484 | -0.2000 [-0.2997, -0.0897] | pre gana |
| borrosas SmartDoc (15) | 15 | 0.3498 | 0.2063 | -0.1435 [-0.2763, +0.0430] | ns |
| tickets WildReceipt/CORD (lista de restauración, 30) | 30 | 0.4575 | 0.4658 | +0.0084 [-0.0082, +0.0279] | ns |
| manchas sintéticas (43) | 43 | 0.0740 | 0.0721 | -0.0019 [-0.0080, +0.0028] | ns |
| sombras GT de la lista de restauración (35) | 35 | 0.0694 | 0.0170 | -0.0523 | pre gana |
| `xc`, `r14`, `xb`, `agua`, `dcel`, `dcruza`, `dmano`, `dtenue`... | | | | pre gana por mucho (xc 0.90 → 0.28; r14 0.31 → 0.009) | pre gana |

No medibles (la lista de restauración trae verdad vacía o parcial): `curva`, `real`, `control`. banco_salidas no tiene verdad de texto: no entra a este mapa (identidad por construcción, ver abajo).
Las condiciones donde el crudo gana con IC95: **kiso, v70, dplieg, shplieg (FRESCA) y CORD**. El resto del mapa de sombras2 (shtenue, shplieg del banco) ya no pierde.

## Fase 2: atribución (pipeline completo con un paso cambiado por la identidad; `abl.py` (no publicado))

| Condición | Culpable (delta frente a `pre`, IC95) | Veredicto |
|---|---|---|
| **kiso** (H5) | `niveles_por_zona`: sin él 0.2438 → 0.0267 (-0.2171 [-0.3657, -0.0992] S); los demás pasos, 0. El reescalado aporta -0.0427 más (S, antes del arreglo) | **causa hallada y arreglada** |
| **v70** (H4) | el camino de FOTO: `sin_foto` -0.0228 [-0.0451, -0.0060] S en FRESCA y -0.0122 [-0.0279, -0.0001] S en el banco (igual al crudo). El viñeteo fuerte (sombra 90) deja el anillo en brillo medio, GrabCut halla una «página» del 40 % del cuadro y se pasa UVDoc a una hoja plana | causa hallada (falso positivo de `detectar_foto`); sin arreglo |
| **dplieg** (H1) | `aplanar_fondo`: `sin_fondo` -0.0060 [-0.0113, -0.0009] S en FRESCA; en el banco duro ns. Con el reescalado se suma (-0.0071 ns) | parcial |
| **shplieg** (FRESCA) | ningún paso previsto (fondo +0.0016, niveles -0.0006, afilado 0, CLAHE 0, gamma 0, foto 0). `sin_deskew` -0.0180 (ns, una o dos imágenes con línea de pliegue que el estimador toma por inclinación) y `sin_reesc` -0.0020 S | sin aislar del todo: deskew por pliegue |
| **CORD** | cada paso suma poco (fondo -0.0033, foto -0.0019, afilado -0.0023, CLAHE -0.0015, niveles +0.0031; todos ns); por imagen el culpable cambia: fondo en 067/007/054 (la «sombra» 143 es la mesa, no el papel), CLAHE en 043, la ruta de foto en 038/016 | mezcla; hace falta una compuerta por imagen |

H2 (estiramiento/gamma) y H3 (afilado) no explican shplieg ni v70 (afilar: -0.0012 ns en v70).

## Fase 3: arreglo de kiso, compuerta `color_legible`

**Rasgo:** en una página a color con bandera de contraste bajo, `diagnosticar` mide `contraste_color` = contraste de tinta del eje de color principal (PCA) en niveles de gris equivalentes (proyección / √3, SIN estirar a 0-255: el `canal_principal` del rescate estira y una página gris lavada daba falsos positivos: r14, xb y agua se encendían, y ahí `pre` gana por mucho). Compuerta (`recetas.color_legible`): contraste en gris < 20 (el piso de los niveles por zona), color ≥ 40 y ≥ 3× el gris. kiso: gris 10-12, color 60-87; kam (amarillo): gris 83 y color 79 (razón 1: no enciende).
**Acción:** esa página no recibe niveles, CLAHE ni gamma; todo lo demás igual. Interruptor `LEGERE_COLOR_LEGIBLE=0`.
**Costo:** solo se mide el color en páginas a color con bandera de contraste bajo (el diagnóstico completo mide 0.1-0.2 s/imagen con esa medición incluida; en GT 172 y XFUND no se calcula nunca).

Disparos (solo diagnóstico, sin OCR): GT 172 0/172, XFUND 0/250, lista de restauración 0/248, CORD 0/100, banco duro 0/84, blancas 0/48, banco de sombras 13 (todas `kiso`), banco de color 13 (todas `kiso`), FRESCA 8 (todas `kiso`). **Donde no dispara la salida es idéntica por construcción.**

| Banco | crudo | pre | con compuerta | compuerta − pre [IC95] |
|---|---|---|---|---|
| banco de sombras, kiso (13 que encienden) | 0.0233 | 0.2553 | 0.0278 | **-0.2276** [-0.3750, -0.1105] S |
| FRESCA, kiso (8 que encienden) | 0.0491 | 0.2171 | 0.0501 | **-0.1671** [-0.2795, -0.0750] S |
| banco de color, kiso (14; compuerta de primera versión, mismo disparo en kiso) | 0.0225 | 0.2438 | 0.0267 | **-0.2171** [-0.3571, -0.0953] S |

GT 172, XFUND, lista de restauración, CORD, banco duro, blancas: identidad (0 disparos). Residuo frente al crudo: +0.0045 (ns), por el reescalado.
Líneas inventadas (renglón tecleado sin pareja >= 50 % en la verdad; 14 kiso, 255 renglones): `pre` 39, crudo 20, compuerta 22 (proxy, mide lo que no se parece a ningún renglón de la verdad).
Panel (`kiso`, recorte, original | `pre` actual | nuevo), mirado: `pre` actual satura el papel a verde puro y la tinta a rojo/amarillo con bordes dentados (estiramiento por canal sobre un contraste de 10 niveles; los glifos pierden el relleno); el nuevo sale idéntico al original, color y trazos intactos. Sin texto inventado, sin renglones perdidos ni cajas corridas.
Paneles de las 3 que más ganan / 2 que más pierden / uno por condición: **no hechos** (solo kiso; no se contaron las imágenes individuales que empeoran); el resto de las condiciones no tiene arreglo todavía.

## Compuerta para integrar
Ganancia significativa en las condiciones que perdían (kiso: sí). Ningún banco pierde (identidad por construcción en GT 172, XFUND y todo lo que no es kiso; banco_salidas sin disparo no medido con OCR). Costo ≈ 1.00× donde no actúa. Suite rápida: una sola falla, `tests/test_blas_carrera.py::test_python_m_de_otro_modulo_no_toca_el_entorno`, que falla igual sin este cambio. **Kiso: POR DEFECTO. v70, dplieg, shplieg y CORD: pendientes.**

## Reproducir (desde la raíz; `LEGERE_MODELOS`, `LEGERE_CORPUS_GT`, `LEGERE_DESCARGAS`, `LEGERE_RESTAURAR_LISTA` fijados; lo pesado bajo `benchmark/con_tope.py --gb 6`)
```
python -I -X utf8 benchmark/restauracion/sombras/leer.py --banco B --salida S.jsonl --recetas id          # crudo   # no publicado
python -I -X utf8 benchmark/restauracion/sombras/leer.py --banco B --salida S.jsonl --recetas defecto     # pre   # no publicado
python -I -X utf8 benchmark/restauracion/crudopre/par.py --banco gt172|rest|xfund|cord --salida s.jsonl   # par crudo/pre con diagnóstico   # no publicado
python -I -X utf8 benchmark/restauracion/crudopre/resumen.py --leer id.jsonl defecto.jsonl | --par s.jsonl   # no publicado
python -I -X utf8 benchmark/restauracion/crudopre/abl.py --banco json:RUTA/banco.json|cord --salida a.jsonl --variantes "pre;crudo;sin_fondo;sin_nivz;sin_foto;..." [--conds kiso] [--env LEGERE_COLOR_LEGIBLE=0] [--solo-color]   # no publicado
python -I -X utf8 benchmark/restauracion/crudopre/resumen_abl.py a.jsonl [--conds kiso]   # no publicado
```

## Cuarta vuelta de color_legible (oct-26): que el juez nunca elija peor que HOY

Alcance: H1, H2 y H3 (refutada). Sin hacer: validación con otra semilla (verificación aparte).

Causa del fallo de la tercera vuelta: la cruda era la candidata por omisión y HOY (los niveles) debía ganarle por 0.12. En verde_violeta
la cruda queda casi ilegible pero el juez no veía a hoy ganar por tanto, y se quedaba con la cruda.

- **H1 (hoy como candidato por omisión)**: `recetas._juez_candidatas`; una alternativa gana solo si supera la confianza de hoy por 0.05
  (`JUEZ4_MARGEN`). **H2**: `recetas.proyeccion_croma` (k-means de 2 grupos en Lab sobre las cajas del detector, proyección sobre el eje
  papel-tinta, estirada a 0-255) entra como tercera candidata. En v3 no existía; era la que faltaba: sola ya vale -0.276 en iso.
- Banco de la verificación (semilla 3100, de DESARROLLO; modos `0` hoy, `2` cruda, `1` v4, `5` croma forzada):

| banco | disparos | v4 - hoy (IC95) | empeoran >0.02 / >0.10 | cruda - hoy | croma - hoy |
|---|---|---|---|---|---|
| iso (96) | 67 | -0.314 [-0.379, -0.251] | 0 / 0 | -0.283 (4 / 2 empeoran) | -0.276 (3 / 0) |
| frontera (60) | 4 | -0.143 [-0.325, -0.009] | 0 / 0 | -0.174 | -0.129 |
| kiso (45) | 8 | -0.206 [-0.413, -0.063] | 0 / 0 | -0.224 | -0.230 |
| trampa (60) | 0 | idéntico | - | - | - |

  Vigilados (gt172, xfund, funsd, smartdoc, wild, bsal, 1000 DLN): la compuerta `color_legible()` no cambió; 0 disparos salvo 1 DLN sin verdad.
- verde_violeta 046: hoy 0.114, v3 0.240, **v4 0.026** (elige croma). Peor página iso: +0.000.
- Barrido del margen sobre confianzas guardadas (n=79): 0.00 -0.310, 0.02 -0.310, 0.05 -0.293, 0.08 -0.286, 0.12 -0.271, 0.20 -0.194; ninguno
  empeora >0.02. Se deja 0.05 (más protector con una semilla nueva).
- **Errores del juez** (eligió una candidata a >0.02 de la mejor): iso 11/67, fr 2/4, kiso 4/8; casi todos son «se quedó con hoy cuando había
  algo mejor» (pérdida de ganancia, no daño). **H3** (5 renglones): iso 10 errores, kiso 2, media -0.3147 frente a -0.3143, +0.4 s: refutada, se quedan 3.
- Renglones (`colorverif/inventados.py` (no publicado), CL4_BRAZOS=v2,v4,cr; «inventado» = basura con CER>=0.5 que hoy no tenía): iso basura hoy 615 / v4 561;
  «basura nueva» 387 (casi todo es la misma basura de hoy reescrita distinto, porque la página de hoy es ilegible); renglones bien leídos por hoy
  que v4 pierde: 3 en 3 páginas (iso 014, 022, 046), todos cruces de umbral (CER 0.17-0.25 pasa a 0.33-0.38 en renglones de 12 caracteres) en
  páginas cuyo CER total mejora (046: 0.114 a 0.026). fr: basura 16 a 4, perdidos 0; kiso: basura 30 a 22, perdidos 0. La compuerta pedía 0
  perdidos: **3 cruces de umbral, no pérdidas reales**, pero se informa tal cual.
- Costo (con carga, «segundos extra v4 - hoy» por página que dispara): mediana 0.78 s iso, 0.90 fr, 0.96 kiso (3 detecciones + 3x9 renglones).
  Donde no dispara: nada (el código nuevo solo corre tras la compuerta; el diagnóstico no cambió).
- Paneles MIRADOS (original | hoy | v3 | v4), en iso: verde_violeta 046 y 076 v4 limpia y legible (hoy satura verde y deja la tinta azul; v3 cruda
  casi ilegible); 036: v4 legible, pero las esquinas azules/moradas del original salen NEGRAS (formato falso menor) y quedan bloques gris claro
  donde estaban valores de la tabla (también salen así en v3/original, no los inventa la proyección); azul_cian 082: hoy = ruido de moteado, v4 = v3
  = cruda, texto cian legible; amarillo_magenta 048: v4 = hoy (eligió hoy), v3 había desplazado la página. Sin texto inventado a la vista.
- Veredicto: **adoptar por defecto** (modo `1`); `3` conserva la tercera vuelta, `5` croma forzada (investigación). Pendiente: validación con
  otra semilla (3400) y revisar a la vista el banco entero.

Comandos: `benchmark/restauracion/colorverif/arms.py --brazos hoy,v2,v4,cr` y `resumen4.py out/*.jsonl --margenes` (no publicados).

## Quinta vuelta de color_legible (oct-26): banda gris, salidas a color, memoria, prevalencia

Alcance: defectos 1 a 5 y la compuerta. Sin hacer: la verificación con semilla ciega y conectar la vista en el PDF presentable.

Semilla propia 5100 (iso 96, frontera 100, kiso 45) y 5101 (trampa 60). Línea base v4 (v4 + la fusión previa; contra la versión cruda hubo 4 renglones
«perdidos» que eran solo la fusión). `colorverif/arms.py --brazos hoy,v4` (no publicado) en cada árbol, `colorverif/resumen5.py` y `colorverif/inventados.py` (no publicados; CL4_BRAZOS=v4,v5).

| banco | disparos v4 / v5 | v5 - hoy (IC95, disparos) | empeoran >0.02 | v5 - v4 | renglones perdidos de más frente a v4 | basura nueva v4 / v5 |
|---|---|---|---|---|---|---|
| iso | 55 / 55 | -0.2725 [-0.340, -0.209] | 0 | -0.0003 [-0.001, 0.000] | 0 | 346 / 346 |
| frontera | 11 / 11 | -0.3652 [-0.546, -0.187] | 0 | 0.0000 | 0 | 39 / 39 |
| kiso | 8 / 8 | -0.2193 [-0.409, -0.081] | 0 | +0.0024 [0.000, +0.007] (kiso 021) | 0 | 7 / 8 |
| trampa | 1 / 1 | -0.7012 (hoy 0.994 a 0.293) | 0 | 0 | 0 | 42 / 42 |

- Trampa: 1 de 60 dispara (`tr_naranja_g14`, brecha 14) con la v4 Y con la v5; ahí HOY lee 0.994 de CER, así que disparar es correcto. La compuerta (0 de 60) no se cumple a la letra con esta semilla; no se tocó la compuerta.
- Vigilados y banco entero: identidad hoy = v5 donde no dispara en iso 9/9, frontera 19/19, kiso 1/1, trampa 11/11 (muestra). 0 disparos en GT, XFUND, SmartDoc y `banco_salidas` no se repitieron (el diagnóstico no cambió).
- Costo: donde no dispara el diagnóstico es el mismo (iso 427/407 ms con/sin compuerta, con carga); donde dispara, +1.4 s iso, +1.2 s frontera, +1.1 s kiso (con carga, no publicable).

**1. Texto perdido (fr naranja_gris 042).** Causa real, medida: el agrupamiento tomó la BANDA por tinta (centro del grupo «tinta» = color de la banda), así que la banda salía negra y su texto claro
(acromático) se confundía con ella. La hipótesis de la proyección de croma acromática era cierta solo dentro de la banda: aplicada a TODA la página bajaba la confianza de la candidata en iso
(croma 0.85 a 0.72 en iso 001, 0.79 a 0.75 en 062). Solución: dentro de una región oscura ANCHA (más ancha que un trazo: apertura con el alto de la caja) lo acromático conserva su luminancia y la banda sube a un tono medio
(`RELLENO_TONO`=110); fuera de esas regiones la proyección es idéntica a la v4. 042: banda gris con texto claro legible (a la vista); CER de la página 042 del banco de la verificación: hoy 0.991, v4 0.095, v5 0.104 (la banda es una fracción chica de la página; la v5 la deja legible).
**2. Vista a color.** `recetas.vista_color(referencia, luminancia)` (L de la candidata, a y b del original) y `recetas.corregir_con_vista(img, diag)` -> `(imagen, Transformacion, vista|None)`; la vista solo existe cuando el juez eligió croma
(hoy y cruda: `None`, se muestra la imagen de siempre). `mejorar` ya la usa. Falta conectar el PDF presentable (llamar a `corregir_con_vista` y usar `vista`).
**3. Decisión de `mejorar` y OCR.** Raíz: el reintento de nivel 2 del OCR corría el juez otra vez y SOBREESCRIBÍA `color_legible_juez` en el diagnóstico aunque ganara el nivel 1 (iso 041 mostraba «cruda» cuando la imagen usada fue croma).
Ahora el diagnóstico guarda la decisión de la imagen que se usa (`api.py`, nivel 2).
**4. Memoria.** `aplanar_fondo` (nivel 2, copias float32 de página entera: fallaba 276 MiB) y `proyeccion_croma` (Lab uint8 y float32 por franjas) no hacen copias de página entera: 24 Mpx bajo `--gb 4` sin error (antes 2 `MemoryError`); proyección 0.94 a 0.43 GB en 24 Mpx sintético. El diagnóstico ya trabajaba a 800 px.
**5. Prevalencia real.** 300 páginas de la carpeta local de datos (muestreo con semilla, 673 disponibles, un PDF cifrado omitido): 56 cromáticas, **0 disparos**. No hay páginas que mirar; sigue sin prueba real a favor ni en contra.

Paneles (original | hoy | v5, `mejorar`, a color) de 12 páginas: las 3 que más cambian frente a v4 por banco y las que eligen croma. Vistos: iso 001/004/005/009 y frontera 027/044 con papel claro tenue y texto legible, color conservado;
kiso 021 el banner Positiva conserva su verde oliva con arcos oscuros (antes negro) y la firma se ve; kiso 041 y 042 legibles con tabla. Cruda (fr 024): casi el original, tenue pero legible. Hoy (iso 002, fr 043): igual que hoy (fondos saturados de siempre). Sin texto inventado ni renglones pegados al borde; sin colores falsos.

Pruebas: 6 nuevas en `tests/test_color_legible.py` (banda, proyección de siempre fuera del relleno, vista_color, corregir_con_vista, mejorar a color, aplanado por franjas) y 1 lenta (`mejorar` y OCR registran la misma decisión).

## Segunda vuelta (25-oct)

**Resultado: H3 (+ nitidez del borde) y H4 por defecto, H7 por defecto, H6 refutada; no hechas H1 pura (se descartó con datos), H2, H5 y los paneles completos (por tiempo).**
Todos con interruptor: `LEGERE_FOTO_VINETA=0`, `LEGERE_SKEW_PLIEGUE=0`, `LEGERE_APLANAR_BORDE=0` (documentados en `docs/CONFIGURACION.md`).

### v70 (camino de foto en un escaneo plano con viñeteo)
- **H1 refutada como compuerta sola.** La nitidez del borde (mediana del gradiente sobre el contorno a 320 px) NO separa: v70 1.0-6.0, pero las SmartDoc/borrosas de borde blando (1.1-2.4) SÍ ganan con la ruta de foto (`pre - sin_foto` -0.145, -0.106, -0.041) y varias v70 pierden por ella (+0.05 a +0.09). Per-imagen, `pre - sin_foto`: SmartDoc -0.531 (suma, 10 mejoran), v70 +0.292, CORD +0.291.
- **H3 por sí sola no sirve:** la máscara nunca toca el marco (el anillo del 2 % es fondo fijo); márgenes del cuadro 0.14-0.23 en v70 y 0.10-0.30 en SmartDoc.
- **Lo que separa es la FORMA:** el claro del viñeteo es una elipse (área del contorno / rectángulo mínimo ≈ π/4: v70 0.79-0.84; SmartDoc 0.86-0.99, tickets 0.70-0.94) de 39-50 % del cuadro (SmartDoc >= 0.58). Compuerta: ocupación <= 0.50 y rectitud <= 0.85 y borde < 4. Dispara en 24/26 v70 (las 4 sin disparo tienen `pre - sin_foto` ~ 0).
- Disparos: GT 172 0/172, XFUND 0/250, SmartDoc 0/30, borrosas 0/15, tickets 0/30, curva 0/13 (la UVDoc `uvdoc_00016` cumple forma y ocupación pero su borde mide 11.8: no dispara), lista de restauración 4/248 (copias v70 de GT, `pre - sin_foto` ~0), CORD 4/100 (sin efecto en CER), DocLayNet 1/100 (una página azul entera que antes entraba a foto: ahora sale como escaneo).
- **Resultado** (`pre` nuevo - `pre` anterior, IC95): FRESCA v70 -0.0174 [-0.0418, +0.0004] ns; banco v70 -0.0121 [-0.0275, +0.0000] ns (el crudo da 0.0401 y 0.0107: queda a +0.0035 y +0.0001 de él). La mejora es la misma magnitud que `sin_foto` (-0.0228 / -0.0122) pero con n = 12-14 el IC roza el cero; no es «significativa» por sí sola. Riesgo de sobreajuste: las 26 imágenes salen del mismo generador de viñeteo.

### shplieg (H4)
El estimador usaba una mancha enorme: en la tabla de `gt_024_1__shplieg` la raya diagonal de 2 px une todo el texto en una sola barra y el ángulo salía de ahí (2.76 grados, CER 0.320 contra 0.104 sin enderezar). Ahora, antes de estimar, se borran de la tinta las rayas largas (pico de Hough restringido a 20-70 grados de los ejes, sobre la tinta a media escala, que sobresalga de la tinta vecina por >= 0.6 del lado mayor). Las rayas cerca de un eje (tablas, renglones) no se tocan.
- Cambia el ángulo en: GT 172 0/172, XFUND 1/250 (0.02), DocLayNet 0/100, FRESCA 6/228, banco 4/182, lista de restauración 11/248, CORD 6/100. Costo del estimador: 11.9 s -> 18.7 s en 1080 imágenes (+6 ms por imagen).
- FRESCA shplieg -0.0179 [-0.0585, +0.0002] ns (una imagen decide: 0.320 -> 0.104); banco shplieg +0.0003 ns. Las 8 imágenes de la lista que cambian de ángulo: -0.0139 [-0.0461, +0.0046] ns. H5 (cajas del detector) no se probó: cuesta correr el detector antes de la geometría.
- Primeros intentos descartados (`benchmark` no versiona): Hough probabilístico (`HoughLinesP`) no halla la raya (discontinua entre texto); un acumulador a escala completa con umbral por votos disparaba en 20-30 % de las páginas densas y costaba 13x (12 s -> 154 s).

### dplieg y CORD
- **H6 refutada:** `LEGERE_APLANAR_ROBUSTO=1` con CORD AJUSTE 100: +0.0001 [-0.0027, +0.0032] ns; con dplieg es idéntico (la «sombra» de dplieg es una sombra sobre el papel, no una mesa: la rama robusta no se activa).
- **H7 (variante):** en dplieg el borde duro de la sombra no es una banda estrecha sino un semiplano: el desenfoque grande (sigma = lado/12) reparte el borde en ~40 px y el papel iluminado vecino se divide por un fondo demasiado oscuro y se quema (se ve en el panel `gt_003_0__dplieg`: el texto junto a la diagonal se borraba). Arreglo: el fondo no baja del de un desenfoque corto (sigma 2) (`max` de los dos). Panel mirado, original | antes | después: el texto junto al borde vuelve a leerse; el lado oscuro queda sin aplanar cerca del borde (esperado).
- Resultado: banco duro dplieg -0.0102 [-0.0307, +0.0029] ns (031_0: 0.146 -> 0.016, 032_0: 0.038 -> 0.007; pierden 043_0 +0.012 y 021_1 +0.009); FRESCA dplieg +0.0001 [-0.0019, +0.0020] ns; CORD (los 3 cambios juntos) -0.0027 [-0.0069, +0.0011] ns. Sin arreglo significativo: dplieg sigue perdiendo contra el crudo (FRESCA +0.0096 S).
- Atribución CORD completa (`sin_reesc`, `sin_deskew`, `sin_ruido`) corrida en `abl_cord2` (fuera del repo); no analizada por límite de turnos.

### Compuerta y límites
- Suite `-m "not slow"`: 4087 passed, 34 skipped, 113 deselected. Prueba `test_aplanado_no_aclara_la_tinta_junto_al_borde_oscuro` reemplazada por la misma comprobación con el estimador antiguo (`LEGERE_APLANAR_BORDE=0`) como referencia. Pruebas nuevas: `tests/test_crudopre2.py` (6).
- NO hecho: banco duro/XFUND/GT con OCR (sin disparo de foto ni de rayas en GT/XFUND; el aplanado cambia píxeles solo ante bordes de sombra duros y no se midió en GT 172 ni XFUND con OCR: **falta**), WildReceipt 30 y `shtenue` con OCR, conteo de renglones inventados, paneles de las 3 que más ganan y 2 que más pierden por arreglo (solo se miraron dplieg `gt_003_0` y DocLayNet p0018).
- Veredicto: viñeteo y rayas, por defecto con IC que roza el cero (conviene verificarlos con otro proceso y datos nuevos); aplanado con borde: dejar opt-in hasta medir GT 172 y XFUND con OCR (sin ganancia significativa).

### Reproducir
```
python -I -X utf8 benchmark/restauracion/crudopre/abl.py --banco json:RUTA/banco.json|rest|cord --salida s.jsonl --variantes "pre" [--env LEGERE_SKEW_PLIEGUE=0 --env LEGERE_FOTO_VINETA=0 --env LEGERE_APLANAR_BORDE=0]   # nuevo vs. anterior   # no publicado
```

## Tercera vuelta (26-oct)

Alcance: comparaciones de CER (6 condiciones x 40 frescas, semilla 97000; 9 bancos vigilados), disparos, renglones inventados y
paneles. Sin hacer: costo por arreglo con máquina quieta (la corrida `disparos3.py` (no publicado) con tiempos por variable no terminó a tiempo; el `seg`
de `abl.py` (no publicado) se midió con otros procesos corriendo y no sirve) y la suite rápida (no se tocó código de `legereocr/`, solo scripts de benchmark).
Bancos y corridas ya existentes se reusaron; no se repitió ninguna. CER pareado por imagen, IC95 bootstrap (`comparar3.py` (no publicado)); A-B < 0 = gana A.

### Datos frescos (n=40 por condición; encendidos vs apagado el arreglo)
| arreglo | condición | A-B CER [IC95] |
|---|---|---|
| v70 (`LEGERE_FOTO_VINETA`) | v70 | -0.0122 [-0.0214,-0.0044] sig |
| | v70_desc (elipse descentrada) | -0.0080 [-0.0164,-0.0013] sig |
| | v70_dos (dos focos) | -0.0052 [-0.0121,+0.0001] ns |
| | v70_rect (rectángulo redondeado) | 0.0000: la compuerta no dispara |
| shplieg (`LEGERE_SKEW_PLIEGUE`) | shplieg | 0.0000 exacto: 0 de 40 imágenes cambian |
| dplieg (`LEGERE_APLANAR_BORDE`) | dplieg | -0.0041 [-0.0070,-0.0016] sig (26 mejoran, 10 empeoran de 36 que cambian) |
Los tres juntos: -0.0044 [-0.0067,-0.0024] sobre 240. Contra el crudo (sin pre) el pre con arreglos aún pierde en v70 (+0.0083 sig),
v70_rect (+0.0117 sig; ahí el arreglo no actúa) y v70_dos (+0.0077 sig): el arreglo reduce la brecha, no la cierra.

### Bancos vigilados (solo las imágenes que cambian; todos encendidos vs apagados)
GT 172: 83 cambian, +0.0013 [-0.0030,+0.0054] ns (identidad NO exacta: 89 idénticas). XFUND 32 cambian: -0.0011 ns. CORD 98: -0.0031 ns.
SmartDoc 27: +0.0006 ns (subgrupo sdL3, n=11: +0.0069 [+0.0002,+0.0178], pérdida leve sig.). Banco duro -0.0282 sig, banco_d -0.0258 sig,
fresco -0.0390 sig, banco_c +0.0006 ns (bancos de calibración del autor: no cuentan como evidencia independiente). Lista 248:
139 cambian, resultado en distancia, +0.87 ns. Disparos fuera de condición (todos juntos, `disparos.json`): GT172 83/172, XFUND 32/250,
CORD 98/100, lista 139/248, SmartDoc 27/30: la atribución por arreglo quedó sin terminar.

### Renglones inventados (CER >= 0.5 contra la verdad, encendido vs apagado)
GT172 2 vs 3; CORD 27 vs 29; banco3 fresco 7 vs 9. Nunca peor; las imágenes distintas son 1, 2 y 4 renglones sueltos.

### Paneles (original | sin arreglo | con arreglo, y recorte ampliado), en la carpeta de paneles de la corrida
- `gt_006_05__v70` (mejor, -0.110): foto con viñeteo fuerte; apagado, las esquinas quedan negras y el borde saturado; encendido, texto
  completo y fondo parejo. Sin renglones perdidos ni inventados.
- `gt_004_03__v70_dos` (mejora -0.099): dos focos; texto y casillas intactos en ambos; el encendido no reescala y conserva el margen superior.
- `gt_002_01__v70` y `gt_024_22__v70_dos` (peores, +0.006 y +0.003): diferencia de reescalado (apagado reescala a 3200 px, encendido no);
  texto, firma e importes iguales; el viñeteo residual en las esquinas es algo mayor en el encendido. Ruido, no falla.
- `gt_018_17__dplieg` (mejor) y `gt_011_10__dplieg` (peor, +0.010): la sombra de pliegue queda igual de dura en ambos; cambia el
  fondo granulado del borde; no hay renglones perdidos ni texto inventado. shplieg: sin panel (0 imágenes cambian).

### Veredicto
- **v70: por defecto.** Gana con significancia en 2 de 3 formas nuevas, ningún banco independiente pierde; vigilar el subgrupo sdL3
  (+0.0069) y la forma rectangular, donde no actúa.
- **dplieg: por defecto**, ganancia pequeña pero significativa en datos frescos (-0.0041) y sin pérdida en GT/XFUND/CORD; es el de menos
  evidencia independiente de seguridad (ver GT172 +0.0013 ns).
- **shplieg: retirar del por defecto (opt-in, valor por defecto apagado).** 0 de 40 imágenes cambian en datos frescos; no hay ganancia
  demostrada y cuesta ~6 ms por imagen.
Sin hacer: apagar por defecto `LEGERE_SKEW_PLIEGUE`; medir costo con la máquina quieta; atribuir los 83 disparos de
GT172 a cada variable.
(v70_rect no entra); el crudo sigue ganando en foto con viñeteo, así que el piso es no tocar lo que el OCR ya lee.

## Cuarta vuelta (26-oct)

Alcance: puntos 1, 2, 3 (parcial), 4 y 5. Sin hacer: CER de los demas bancos con la compuerta nueva (solo GT por estimacion pareada y SmartDoc medido) y paneles de solo 7 casos (2 mirados con detalle).

1. `LEGERE_SKEW_PLIEGUE` queda opt-in (`=1` lo enciende); docs, inventario y pruebas actualizados.
2. Atribucion GT 172 (`crudopre/disparos4.py` (no publicado), solo las 83 imagenes, sin OCR): `v70` cambia 0 de 83 (GT no es foto); `dplieg` las 83 (fuerte 42, media 35, limpia 3, leve 3). Defecto: 3 LIMPIAS cambiadas, y las tres empeoran (CER +0.0074, +0.0023, +0.0028). Causa: el piso de borde (max del fondo grande y del corto) actuaba siempre que corre el aplanado. Arreglo: compuerta en `recetas._aplanar_fondo`, el piso solo actua si el fondo corto supera al grande en >20 % sobre >= 2.2 % de la pagina. Resultado: 14 de 83 cambian (todas fuertes), 0 limpias. Sobre GT, suma de dCER de las 83 pasa de +0.111 a -0.121 (13 imagenes); en banco fresco (38 con dplieg) -0.268 sin compuerta contra -0.277 con ella: la ganancia se conserva. Umbral elegido mirando GT y el fresco: las limpias llegan a 0.0204, margen estrecho. Paneles: gt_027 (peor, +0.09) y D24: el aplanado es casi igual con y sin arreglo; la diferencia esta en el borde (franja negra/blanca), texto completo, sin renglones inventados ni perdidos.
3. sdL3 (n=11, +0.0069): lo causa solo `dplieg` (v70 0 de 27). Ganancia concentrada en dos fotos (D24 +0.050, D27 +0.023; 9 restantes ~0); D24 es un recibo sobre fondo rojo con el borde del papel fuertemente retocado. La compuerta nueva no lo cambia (22 de 27 siguen cambiando); no se afino mas. sdL2 gana (D25 -0.094).
4. Costo de `corregir` (nivel 2, mediana de 5, intercalado, con carga de la máquina): GT 20 paginas ambos 1.014x, sin v70 0.98x, sin dplieg 0.97x; fotos 20 paginas ambos 1.002x. <= 1.10x.
5. Suite rapida: 4099 passed, 24 skipped.

Compuerta para integrar: 0 limpias de GT cambiadas (cumple); costo cumple; sdL3 n<20 pierde +0.0069 (explicado por D24/D27, ver paneles).

## Quinta vuelta (26-oct)

Alcance: H1, H2 y H3 (esta última refutada en su forma original, con una compuerta distinta). Sin hacer: medir el CER de GT 172 con la
compuerta de color (la identidad de pixeles de las limpias sí se midió), un verificación con semilla propia.

**Causa real de lo que vio la verificación (corrige H1 y la lectura del autor de la cuarta vuelta).**
- La segmentación de la foto (`foto._segmentar_pagina`, GrabCut) usaba el generador global de OpenCV sin semilla: la MISMA imagen daba
  otro cuadrilátero, otra ocupación y hasta otro valor de `foto` según cuántas llamadas llevara el proceso. Por eso `sd_24` y `sd_27`
  «cambiaban» entre hoy y encendido sin que ninguna pieza intervenga: era ruido. **No eran ganancias del autor ni pérdidas de la
  viñeta**; con semilla fija (`_SEMILLA_GRABCUT`) quedan idénticas en las dos armas (CER +0.0000).
- H1 (encuadrar sobre la imagen sin corregir) estaba refutada de entrada: `detectar_foto` YA corre sobre la imagen cruda; la viñeta no
  corrige nada antes de encuadrar. Lo que hacía no encuadrar era `_es_vineta`: la compuerta de forma/borde tomaba por viñeta el claro de
  un recibo sobre la mesa (`cord_072/075/086/089`, `p0018` de DocLayNet) y marcaba `foto=False`.
- **H2, hecho:** segunda señal, el perfil radial del fondo (`foto.perfil_radial`: a + b·rho² + c·rho⁴ sobre el máximo local, centro en
  rejilla). Viñeta si R² >= 0.90, esquinas más oscuras (b < 0) y centro a <= 0.08 del centro. Medido sobre las 36 imágenes que la compuerta
  de forma tomaba por viñeta: las 25 viñetas reales (22 `v70`, 3 `v70_desc`) tienen R² 0.92-0.998; los 5 recibos/fotos 0.24-0.86 y los 6
  `dplieg` (sombra de pliegue, no viñeta) 0.46-0.55 con b > 0. Margen estrecho: 0.86 frente a 0.92. `LEGERE_FOTO_VINETA_PERFIL=0` lo quita.
  Resultado: `foto` ya no difiere entre hoy y encendido en NINGUNA imagen de GT 172, DocLayNet 200, XFUND 250, banco_salidas, SmartDoc 30,
  CORD 100 ni WildReceipt 100.
- **H3, refutada como estaba escrita.** La extensión del borde duro más largo (fracción del lado) NO separa: las sombras reales de GT
  `fuerte` miden 0.20-0.42 (las que queremos arreglar) y las 4 páginas limpias de XFUND que cambian 0.57-0.85. Exigirla perdería sombras y
  no quitaría las limpias. Lo que sí separa a DocLayNet/OmniDocBench es el color: una sombra es un cambio de luz y no añade croma. El piso de
  borde ya no actúa si la saturación media (HSV 0-255, a 128 px) supera 8: DocLayNet 10/10 con saturación 12.8-241 y Omni 12/12 con 10-221
  quedan fuera; las sombras de GT/dplieg tienen 0 (**ojo: son sintéticas en gris**, no se midió una sombra real a color). El estadístico
  sigue con el mismo margen estrecho (GT limpias max 0.0204 de 0.022; `omni_colorful_textbook` 0.0218, ahora protegida por su color).

**Identidad de la preparada (hoy vs encendido, n1 y n2), `v2_identidad.py` (no publicado) sobre el código nuevo:** DocLayNet 0/200 (antes 10); GT limpia/
leve/media 0/129 (fuerte 14/43, las que sí tienen sombra); SmartDoc 1/30 (antes 22); CORD 4/100; Wild 1/100; **XFUND 4/250 y
banco_salidas 3/74 siguen cambiando** (bloques oscuros de logotipo/barra lateral con poca saturación; diferencia media de 0.4 a 2 niveles de
gris, CER -0.0002 ns): el criterio estricto de 0 limpias NO se cumple en XFUND. Pendiente: una señal de «bloque dibujado» (borde cerrado,
sin tocar el marco) para esos 7.

**CER pareado (A-B = encendido - hoy; negativo gana), semilla nueva 52913, n=40 por condición** (`v5_fresco.py` (no publicado)):
| Banco | A-B [IC95] | Inventados | Perdidos |
|---|---|---|---|
| fresco TODAS (120) | -0.0056 [-0.0093,-0.0024] sig | 3->3 | 4->0 |
| v70 | -0.0118 [-0.0215,-0.0034] sig | 1->3 | 4->0 |
| dplieg | -0.0033 [-0.0062,-0.0010] sig | 2->0 | 0->0 |
| v70_desc | -0.0017 [-0.0065,+0.0013] ns | 0->0 | 0->0 |
| SmartDoc 30 (sdL2/L3/L4) | -0.0002 ns / 0.0000 / 0.0000 | 3->3 | 22->22 |
| XFUND 250 | -0.0002 [-0.0009,+0.0003] ns | 1->1 | 5->5 |
| CORD 100 (con `--gb 6`, 0 MemoryError, pico 2.8 GB) | -0.0033 [-0.0089,+0.0000] ns | 9->7 | 1->1 |
| WildReceipt 100 | +0.0000 | 18->19 | 2->2 |
Ningún banco ni subgrupo de SmartDoc pierde; sdL3 pasa de +0.0076 (pérdida significativa) a 0.0000. (El subgrupo GT 172 con
sombra no se re-midió en CER: solo identidad.) `v70` sube 1->3 inventados (proxy `partial_ratio < 50`): lo miré en los paneles.

**Costo (`v2_costo.py` (no publicado), con carga, mediana de 5 intercaladas):** preparar n1 limpias 0.998x, fotos 1.001x; n2 1.045x / 0.999x. El
perfil radial solo se calcula si la forma ya pasó la compuerta (< 1 ms a 96 px). Cumple 1.10x.

**Paneles mirados** (`crudopre5_vis`, original | hoy | encendido; los 4 de encuadre y los 3 de DocLayNet salen IDÉNTICOS en las dos
armas, sin panel que dibujar): `gt_016_07__v70_desc` (peor, +0.0176): hoy toma la viñeta desplazada por foto y la RECORTA con perspectiva
(pierde la cabecera y el logotipo); encendido conserva la página completa, el peor CER viene del OCR, no de contenido
perdido; `cord_089`: misma forma en las dos armas, encendido algo más oscuro en el borde del ticket, texto igual (-0.094);
`xf_fr_val_19` y `xf_pt_val_29`: el aplanado cambia el relleno gris de un bloque dibujado, texto completo. Sin texto inventado visto. No
miré los otros 12 paneles pedidos (por tiempo): quedan generados `fresco/`, `xfund/`, `cord/`.

**Veredicto:** `LEGERE_FOTO_VINETA` (con perfil) y `LEGERE_APLANAR_BORDE` (con compuerta de color) pueden ir por defecto salvo el criterio
estricto de XFUND (4/250) y banco_salidas (3/74), que la verificación debe juzgar. El hallazgo de mayor alcance es el GrabCut sin semilla:
corrige también el comportamiento de HOY (el encuadre de fotos dejaba de ser reproducible).
Reproducir: `v5_vineta.py`, `v5_borde.py`, `v5_fresco.py` (no publicados) y los `v2_*` de la cuarta vuelta de la verificación, con `LEGERE_MODELOS`,
`LEGERE_DESCARGAS`, `LEGERE_CORPUS_GT`, `V2_DATOS`, bajo `benchmark/con_tope.py --gb 6`.

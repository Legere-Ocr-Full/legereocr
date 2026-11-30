# Espacios omitidos («palabras pegadas») y coma contra punto por geometría — oct 23

Alcance: H0 a H4 (GT 172) y la integración `LEGERE_ESPACIOS` (verificación independiente en la sección final: ADOPTADA por defecto, `0` la apaga). Sin medir antes de esa verificación: OmniDocBench y los 13
casos con la opción encendida, H4 en XFUND (ya pierde en GT 172), fila Paddle (no corrida), tiempos con máquina quieta,
F1 de campos de CORD con el arnés VLM. Cambios en `legereocr/` (módulo nuevo `motores/espacios.py`, opt-in, defecto apagado).

## Resumen

1. **Los «421 de ~630 omisiones son espacios» son un artefacto de las cajas oráculo de CORD** (una caja por fila de ticket,
   que abarca dos columnas con un vacío de ~5 avances). Con las cajas del DETECTOR de Legere solo hay 22–31 espacios
   omitidos por 100 tickets (3–5 % de los espacios) y ~60 % de ellos no tienen hueco visible: es convención de la
   verdad (`Rp25`, `x1`, cajas de la verdad que se tocan). Techo por oráculo con detector: solo −0.36 pp de CER en CORD.
2. **El hueco de tinta (H2) recupera lo recuperable; la probabilidad CTC del espacio (H1) no sirve.** Con cajas oráculo:
   CORD test 11.20 → 9.15 % (−2.05 pp); con el detector: ≈ 0 (no hay nada que recuperar en tickets).
3. **Donde sí hay palabras pegadas es en formularios (XFUND: 1.05 % de las palabras de la verdad salen pegadas).** Con
   `LEGERE_ESPACIOS=1.5`: F1 de palabras +0.218 pp, IC95 [+0.072, +0.449], significativo; GT 172 neutro
   (CER −0.0067 pp, IC95 [−0.0147, +0.0008]); CJK sin cambios (1 espacio en 60 páginas).
4. **H4 (coma/punto) se refuta fuera de CORD:** en GT 172 no gana y a τ = 0.5 pierde con significancia.

## H0 — ¿son reales los espacios omitidos? (CORD, una caja por palabra)

Un espacio de la verdad está «leído» si algún carácter de la lectura se alinea con él. Hueco = distancia entre las dos
cajas de la verdad (px normalizados del reconocedor, alto 48) / avance medio de la línea. `h0.py`.

| Banco | espacios verdad leídos | omitidos | omitidos con cajas que se tocan o solapan (hueco ≤ 0) | omitidos con hueco/avance > 0.75 |
|---|---|---|---|---|
| CORD dev, cajas oráculo | 950 | 412 | 3.6 % | 75 % (mediana 5.0 avances) |
| CORD test, cajas oráculo | 1077 | 424 | 4.7 % | 77 % (mediana 5.3) |
| CORD dev, detector | 620 | 22 | 59 % | 23 % |
| CORD test, detector | 662 | 31 | 55 % | 19 % |

Las omisiones que no son espacio: 161 (dev) y 330 (test) con cajas oráculo; 81 y 143 con detector. Con detector el
detector ya parte las filas en el vacío grande, así que el espacio omitido deja de ser el error dominante (22 de ~100
omisiones). Los pocos espacios omitidos con detector se concentran en frontera letra→dígito (`(1,0)`: 15 de 39) y
no tienen señal de tinta: AUC del hueco 0.65 contra 0.94 con cajas oráculo.

Palabras pegadas/partidas en texto de producto (`pegadas.py`, por bolsa de palabras; defecto de producto):

| Banco | palabras de la verdad | pegadas | partidas |
|---|---|---|---|
| GT 172 | 41 396 | 138 (0.33 %) | 363 (0.88 %) |
| XFUND (150) | 46 177 | 483 (1.05 %) | 54 (0.12 %) |

OmniDocBench: no medido (no tiene cajas por palabra y la corrida cuesta ~12 s/pág). Es decir, en GT 172 las palabras
partidas por el reconocedor son MÁS frecuentes que las pegadas: el problema es real pero acotado a formularios.

## H1 / H2 / H3 sobre CORD (CER %, IC95 pareado por documento en pp; `barrido.py`)

AJUSTE = CORD dev (100 tickets, validación cruzada de 2 pliegues para H3); PRUEBA = CORD test, una vez.
Techo = insertar un espacio donde la verdad lo tiene (oráculo).

| Variante | dev, cajas oráculo | test, cajas oráculo | dev, detector | test, detector |
|---|---|---|---|---|
| Legere por defecto | 9.54 | 11.20 | 3.68 | 5.03 |
| Techo (oráculo de espacios) | 5.83 (−3.71) | 8.01 (−3.19) | 3.32 (−0.36) | 4.67 (−0.36) |
| H1 prob. espacio > 0.3 | 8.99 (−0.55 S) | 10.68 (−0.52 S) | 3.70 (ns) | 5.03 (0.00) |
| H2 hueco/avance > 1.5 | 7.04 (−2.50 S) | 9.15 (−2.05 S) | 3.66 (−0.02 ns) | 5.02 (−0.01 ns) |
| H2 hueco/avance > 0.5 | 6.62 (−2.92 S) | 8.95 (−2.25 S) | 5.37 (+1.69 S, malo) | — |
| H3 log-lineal p > 0.5 (entrenada en cajas oráculo) | 6.66 (−2.88 S) | 8.65 (−2.55 S) | 3.62 (−0.06 S) | 5.04 (+0.01 ns) |

- H1 por sí sola solo gana con cajas oráculo y poco: umbral 0.2 ya inserta tantos malos como buenos (214 buenos/191
  malos en dev) y con detector cualquier umbral < 0.2 empeora con significancia. La probabilidad del espacio no
  separa «espacio omitido» de «sin espacio» salvo donde ya hay un hueco enorme.
- H2 normalizado por el hueco mediano entre letras de la línea (`gap/med`) es peor que normalizado por el avance
  (`gap/pitch`): en tickets de letra espaciada el hueco mediano es 1 px y todo parece espacio.
- H3 (regresión logística con señal CTC, hueco, distancia y contexto de clases de carácter): con cajas oráculo gana
  ~0.4 pp más que H2, pero con detector el modelo entrenado en el propio banco empeora con significancia (+0.11 pp
  dev, validación cruzada) porque solo hay 39 positivos y casi todos sin señal. Entrenada en cajas oráculo y probada
  con detector no pierde, pero tampoco gana. **Veredicto H3: no compensa la complejidad frente a H2.**
- Inserciones malas (dev, cajas oráculo, H2 > 1.5): 284 buenas / 25 malas / 10 ambiguas; con detector 4 / 0 / 2.

## Pipeline completo (el mismo que usa el producto, perfil `equilibrado`)

`LEGERE_ESPACIOS=<umbral>` (H2 dentro de `_construir_linea`). `puntuar_pipe.py`, IC95 bootstrap pareado.

| Banco | métrica | Defecto | 1.5 | 1.0 | 0.75 |
|---|---|---|---|---|---|
| XFUND (150) | F1 palabras estricto | 89.563 | 89.781 (+0.218 [+0.072, +0.449] S) | 89.928 (+0.365 [+0.171, +0.632] S) | 89.927 (+0.364 [+0.114, +0.673] S) |
| XFUND | palabras de la verdad rotas / ganadas | — | 2 / 158 (umbral 1.5 primera corrida) | 7 / 291 | 40 / 417 |
| GT 172 | CER % | 4.768 | 4.761 (−0.007 [−0.015, +0.001] ns) | 4.781 (+0.013 [−0.005, +0.035] ns) | no medido |
| GT 172 | CER sin espacios | 4.535 | 4.535 | 4.535 | — |
| GT 172 | imágenes cambiadas / espacios netos | — | 24 / +38 | 53 / +154 | — |
| CJK (zh/ja XFUND, 55 págs) | F1 palabras / imágenes cambiadas | 7.947 | 7.942 / 1 (+1 espacio) | no medido | — |

Por idioma en XFUND (1.0): pt +145 palabras recuperadas contra 23 «fuera de la verdad», de +47/−46, es +19/−20, fr +40/−43,
de +40/−11. Lo «fuera de la verdad» son sobre todo trozos de una pegada de tres o más palabras. Con 0.75 se empiezan a
romper palabras buenas (40). Umbral elegido: **1.5** (único sin pérdida en ningún banco medido: GT 172 neutro/mejor,
CORD con detector neutro, CJK neutro); 1.0 gana más en XFUND pero GT 172 sube 0.013 pp (ns).

Costo: 0.21 ms por línea, ≈ 8 ms por página de 40 líneas sobre ~0.8 s: **≈ 1.01×** (microbanco; los tiempos del pipeline
con carga no distinguen: CPU 1.10× GT 172 y 1.28× XFUND dentro del ruido de 8 procesos). Memoria: ninguna extra.

## H4 — coma contra punto por geometría (H3 de glifos)

Modelo entrenado solo con sintético y CORD (`fb_*`), nunca con las páginas evaluadas. GT 172 por páginas
(`h4_paginas.py`, CER de página pareado, texto en el orden de bandas del cache):

| τ | mitad A (86 págs) | mitad B (86 págs) |
|---|---|---|
| 0.5 | 0.0654 → 0.0654, 6 líneas cambiadas: 2 buenas / 3 malas | +0.005 pp [+0.001, +0.009] S (peor), 1 buena / 6 malas |
| 0.7 | 3 cambiadas: 1 / 1 | +0.002 pp [0.000, +0.004], 0 / 2 |
| 0.8–0.9 | 0–2 cambiadas, sin efecto | 0 cambiadas |

Con la compuerta estricta (τ ≥ 0.8) no cambia nada; con τ ≤ 0.7 pierde. En CORD valía ~0.1 pp (16 buenos/5 malos). XFUND
no se corrió (el candidato ya pierde en GT 172). **Veredicto: refutada para adoptar, ni siquiera como opt-in.**

## Veredictos

| Hipótesis | Veredicto |
|---|---|
| H0 | Los omitidos con cajas oráculo son reales (mediana 5 avances), pero con el detector casi no existen en tickets (22–31/100) y ~55–60 % son convención de la verdad. En formularios el 1.05 % de las palabras sale pegado. |
| H1 prob. de espacio | Refutada (inserta tantos malos como buenos antes de aportar nada; empeora con detector). |
| H2 hueco de tinta | **Opt-in `LEGERE_ESPACIOS=1` (umbral 1.5)**: XFUND +0.218 pp F1 S, GT 172 neutro, CORD/CJK neutro, costo ≈ 1.01×. Candidata a defecto cuando se confirme en OmniDocBench y los 13 casos (el cambio sería solo `UMBRAL_DEFECTO` y la lectura de la variable). |
| H3 combinación | No compensa: gana solo con cajas oráculo y pierde con detector si se entrena allí. |
| H4 coma/punto | Refutada (GT 172 pierde con τ ≤ 0.7, no cambia con τ ≥ 0.8). |

## Reproducir

Cachés (no versionadas): `cache_cord.py --modo gt|det` para CORD dev/test (líneas + extensión x de cada palabra de la
verdad); `ESPACIOS_DATOS` apunta a la carpeta con `cord_{aj,te}_{gt,det}.pkl`, `ext_{aj,te}.pkl` (cajas oráculo: caché de
`benchmark/glifos` (no publicado) + `cord_palabras.py`) y `tabla.json`. Análisis: `h0.py aj|te gt|det`, `auc.py`, `barrido.py --modo
gt|det [--entrena gt|det|pool] [--prueba]`, `equivalencia.py` (el módulo del paquete decide igual que la regla offline:
738/738 y 1442/1442 líneas). Pipeline: `benchmark/publico/correr_legere_trabajo.py LISTA SALIDA.jsonl --perfil equilibrado`
con `COMPARATIVA_ENV="LEGERE_ESPACIOS=1.5"`, luego `puntuar_pipe.py gt|xfund|cjk`, `pegadas.py`, `dif_tokens.py`. H4:
`glifos/paginas_cache.py` (no publicado) + `h4_paginas.py`. Corridas pesadas bajo `con_tope.py --gb 8`. Prueba nueva:
`tests/test_espacios.py` (5).

## Verificación independiente (oct 23, otro proceso, sin haber dado por buena la opción)

Paridad: cada imagen se lee con la opción apagada y encendida (1.5) en el MISMO proceso, orden alternado
(`espacios/pareado.py`); `--control` (apagada contra apagada) da 0 diferencias en 40 documentos de tablas: la corrida es
determinista. Perfil `equilibrado`, bajo `con_tope.py` 8 GB, máquina cargada (los tiempos solo valen como cociente).

| Banco (n) | Métrica | Apagada | Encendida | Δ (IC95 pareado) |
|---|---|---|---|---|
| XFUND partición NO usada antes (100 docs; fuera de los 150) | F1 palabras estricto | 88.909 | 89.029 | +0.120 pp [+0.035, +0.210] S |
| XFUND 150 (del otro proceso, no repetido) | F1 palabras estricto | 89.563 | 89.781 | +0.218 pp [+0.072, +0.449] S |
| GT 172 | CER % | 4.768 | 4.761 | -0.0074 pp [-0.0152, +0.0000] ns (con el código final; antes de la corrección de bordes, -0.0067 [-0.0147, +0.0008], la cifra del otro proceso) |
| GT 172 con `dominio=es-legal` / con `LEGERE_BEAM=texto` | CER % | 4.771 / 4.759 | 4.764 / 4.752 | -0.0067 pp ns en ambos |
| Fichas con dígitos de la verdad leídas exactas: GT 172 / XFUND 100 / XFUND 150 | recall | 88.70 / 78.20 / 78.77 | 88.92 / 78.56 / 79.04 | +0.227 [+0.032, +0.474] S / +0.363 [+0.112, +0.669] S / +0.278 [+0.108, +0.491] S |
| OmniDocBench prueba (129 págs, `analizar`+`medir`, variante `base`) | texto ED / orden ED / TEDS | 0.0541 / 0.1833 / 67.1 | 0.0541 / 0.1833 / 67.1 | texto +0.00001 [0, +0.00004] (1 pág peor); tablas ED -0.0010 [-0.0029, 0] (3 pág mejor, 0 peor) |
| CORD test (100 tickets), campos por frase exacta (1116 campos; 865 numéricos) | recall | 69.18 % (70.29 % numéricos) | 69.18 % (70.29 %) | 0.000 [0, 0] (1 ticket cambia, +2 espacios; igual con `LEGERE_VISTAS=1`) |
| 13 casos reales (con/sin `dominio=es-legal`, con `LEGERE_VISTAS=1`) | lecturas cambiadas | | | 0 de 13 en las tres configuraciones |
| Tablas sintéticas (`tablas/medir.py`, 12 tablas) | cell-F1 | 0.9939 | 0.9939 | idéntico (todas las categorías) |
| Tablas reales de pliegos (40 docs, 131 tablas, 2292 celdas; solo conteos) | celdas que cambian | | | 15 (0.65 %), 5 numéricas; aritmética, dudosas y etiqueta de consenso: 0 cambios |
| Fila de referencia PP-OCR (RapidOCR, ONNX; NO es Paddle propiamente) en XFUND 150 | F1 estricto | v5-mobile 87.56, v5-server 89.16, v6-medium 89.77 | Legere 89.56 -> 89.78 | la opción lo pone a la par del mejor |

Corrección hallada al encender la opción (`tests/test_catalogo.py` falló): un recorte en blanco insertaba un espacio entre cada par
de caracteres, y el relleno blanco de los bordes contaba como hueco. Arreglado (solo huecos interiores);
en XFUND 100 quita 1 inserción mala (`11 .` -> `11.`) y en GT 172 pasa de 24 a 22 imágenes cambiadas. Todas las cifras de la tabla,
salvo las marcadas, se midieron con el código anterior a la corrección y se repitieron con el final (XFUND 100, GT 172).

Palabras de la verdad ganadas / rotas (bolsa por imagen, código anterior): XFUND 100: 61 / 4 (23 docs mejor, 2 peor); GT 172: 51 / 0 (18
imágenes mejor, 0 peor). Fichas con dígitos que aparecen/desaparecen: GT 172 8/5, XFUND 100 13/11 (neto +8 y +8 exactas).

**Hipótesis de riesgo, una por una**

1. *Parte números o monoespaciadas:* sonda sintética (`espacios/sonda_sintetica.py`, 322 líneas con 10 números en Courier,
   Consolas, Arial y Times con interletra 0/6/12/20 px, importes, fechas, NIT, contrato `202600000926`, y los controles de
   la hipótesis 2): 0 inserciones, buenas ni malas. Donde el CTC ya separa dígitos con interletra ancha ya emite el
   espacio; el hueco entre dígitos nunca supera 1.5 veces el avance (el avance crece con la interletra). En datos reales
   hay 3 inserciones dígito-dígito en GT 172 (`2732310` -> `2732 310`, que es lo que dice la verdad, en sus 3 variantes) y
   2 en XFUND 100. Tablas: ver la fila de arriba. Inspección de formas de las 15 celdas reales cambiadas: 6 son solo
   espacios (todas entre letras, una letra-signo), 9 cambian de contenido porque una palabra pegada entre dos columnas
   se parte y sus mitades caen en celdas distintas (efecto indirecto, sin verdad para juzgarlo); un caso muestra dos
   letras separadas a cada lado de un código numérico, sospechoso. Sin verdad de celdas reales no se puede decir más.
2. *Títulos espaciados, versalitas, condensada, itálica, máquina de escribir:* 0 inserciones en esos grupos (322 líneas),
   incluida prosa con interletra 10 y 20 px. Límite: los controles positivos sintéticos (dos campos en una caja con
   vacío de 30 a 160 px) NO provocan inserción, porque el detector parte la caja y el CTC ya emite el espacio: no pude
   fabricar el caso que activa la opción; sus aciertos salen solo de formularios reales.
3. *Vertical, rotado, RTL, CJK:* 0 cambios en rotadas 90/180/270, CJK vertical y horizontal, mezcla CJK-latino y
   hebreo/árabe. `reconocimiento.py` no aplica la opción en reconocedores RTL; `espacios.py` solo mira U+0000..U+024F.
4. *Interacción con beam+LM y vistas:* el beam SUSTITUYE el texto de las líneas dudosas y borra los espacios añadidos
   (`decodificar_linea` re-decodifica de la matriz CTC); en modo `texto` el beam rechaza el cambio de una línea con
   espacio añadido (`_sustitucion_puntual`). Medido en GT 172: mismo efecto con `dominio=es-legal` y `LEGERE_BEAM=texto`
   (+38 y +37 espacios netos; CER sin espacios +0.0004 pp, 1 línea) y con `LEGERE_VISTAS=1` (XFUND 100: +0.106 pp
   [+0.026, +0.188] S; CORD igual). Las vistas pasan por el mismo `_construir_linea`, así que heredan la opción.
5. *Costo* (cociente encendida/apagada, mismas imágenes alternadas, con carga): GT 172 1.012x de pared y 1.020x de CPU;
   con dominio 1.034x; XFUND 100 1.011x; CORD 1.071x (CPU 1.032x); tablas reales 1.02x (452 contra 461 s). Todo
   por debajo de 1.10x.

Veredicto: se cumple la regla de adopción (mejora significativa en XFUND, dos particiones, y en fichas numéricas; ningún
banco pierde, ni en números ni en tablas medibles; costo <= 1.10x). Queda encendida por defecto (`LEGERE_ESPACIOS=0` la
apaga). Límites: OmniDocBench (el evaluador oficial ignora los espacios) y CORD no pueden ver la ganancia; el efecto en
celdas de tablas reales no tiene verdad; el umbral 1.5 no se tocó (no se buscó otro). Reproducir: `espacios/pareado.py`,
`puntuar_pipe.py`, `numeros.py`, `sonda_sintetica.py`, `campos_cord.py`, `tablas/real_espacios_ab.py` y, para OmniDocBench,
`markdown/analizar.py` + `markdown/medir.py` con `LEGERE_MD_CACHE=_off|_on` (`medir.py` tenía un `ENTORNOS` inexistente:
corregido a `evaluador_aislado._entornos()`).

## Umbral bajo tras signo angosto (30-nov)

Caso: en `factura_foto.jpg` salían `20-30,Villa`, `N.ºFE-0926` y `$21.500`; el hueco de tinta medía 0.71, 0.60 y 0.59
avances (bajo 1.5), mientras que pares dígito-punto dan 0.15-0.36. Cambio: `UMBRAL_SIGNO = 0.5` solo para
`,;:º°)` -> letra y `$` -> dígito; entre dígitos y letras sigue 1.5. Primera versión con `.` en la lista: REFUTADA
(parte `F.A.C.`, `C.P.`, `U.S.`, `hotmail.com`), por eso `.` no está.

| Banco | Antes | Después | Nota |
|---|---|---|---|
| XFUND 150, F1 palabras | 89.765 | 89.810 (+0.045 [+0.021, +0.070] S) | pegadas 457 -> 450, partidas 52 -> 53 |
| GT 172, CER % | 4.733 | 4.735 (+0.0011 [0.0000, +0.0024] ns) | 4 imágenes cambiadas, +4 espacios (todos tras `,` `:`, ver la verdad); pegadas 128 -> 127, partidas 367 -> 368 |
| GT 172, CER sin espacios | 4.515 | 4.515 | idéntico |

`$` -> dígito no cambia nada en GT ni XFUND (sin efecto medible allí); su única evidencia es la factura.
Harness `benchmark/validacion/correr.py` no corrido: su muestra es el corpus real.

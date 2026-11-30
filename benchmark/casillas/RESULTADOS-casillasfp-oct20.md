# Casillas: falsos positivos en paginas reales y verificacion de la red v2 (20-oct-2026)

**Alcance (clasificacion de falsas reales, oraculo, filtros generales con confirmacion en paginas nuevas, verificacion independiente de la v2 en un generador tercero). Límites: un corpus real CON casillas (sigue habiendo solo 2 positivas ciertas) y reglas para vinetas «o»/«○» huecas, que no se distinguen de una casilla redonda vacia.**

Solo conteos y metricas de lo real; ni nombres ni contenidos.

## 1. Clasificacion de las falsas reales (159 paginas etiquetadas a mano, corpus real solo lectura)

Union de detecciones de base y V2 (234 candidatos distintos, 2 ciertos). Clases (conteo por configuracion):

| clase | base (167 det) | V2 con brazos (147 det) |
|---|---|---|
| logo, icono, sello, QR, boton macizo | 85 | 93 |
| ruido de imagen (trama, JPEG por bloques, trazos, dibujo) | 49 | 18 |
| mancha gris de foto o sello (sin tinta propia) | 15 | 21 |
| letra suelta («o», «O», letras de texto girado) | 16 | 13 |
| casilla cierta | 2 | 2 |
| vinetas, cuadros de tabla de rejilla | 0 | 0 |

Hallazgo: **las clases supuestas de partida (vinetas, cuadros de tabla) no aparecen en este corpus**; el 90 % de las falsas son
elementos graficos (logos, iconos, sellos, fotos), muchos repetidos en todas las paginas de un mismo documento. Las dos ciertas
son circulares; una marcada es indistinguible, localmente, de un icono redondo (circulo con punto).

## 2. Oraculo (quitar una clase perfectamente)

FP por pagina (159 paginas) si se elimina la clase: base 1.04 total; sin logos 0.50, sin ruido 0.73, sin imagen 0.94, sin letras 0.94.
V2 0.91 total; sin logos 0.33, sin imagen 0.78, sin ruido 0.80, sin letras 0.83. Quitar las cuatro deja 0.01 (las 2 ciertas). Los
logos son el 60 % del problema: ningun filtro de texto/letra los resuelve. El oraculo de recall es trivial (quitar una clase
no toca las casillas); lo que importa es lo que cuesta cada regla real en los bancos (seccion 3).

## 3. Filtros generales (`LEGERE_CASILLAS_FP`, opt-in, `legereocr/casillas.py`)

Se aplican sobre las casillas ya elegidas (despues de solapes), con rasgos geometricos y de entorno; ninguno usa el texto del OCR
salvo la altura mediana de linea. Ajuste con las primeras 94 paginas reales y los bancos sinteticos; confirmacion en las 65 siguientes
y en 91 paginas reales nuevas sin etiquetar (solo conteo).

| regla (parametro) | que quita | costo de recall ajeno V2 (det) | FP/pag ajeno al quitarla |
|---|---|---|---|
| mancha maciza (`_FP_SOLIDO`: grosor > 0.38 lado y lado > 0.9 alturas de linea) | discos y botones negros de logos | +0.003 | 0.39 a 0.56 |
| caja sin tinta (`_FP_SIN_TINTA`) | sombra gris de foto sobre el umbral bajo | 0.000 | 0.39 a 0.41 |
| lado > 2 alturas de linea (`_FP_GRANDE`) | logos grandes | 0.000 | 0.39 a 0.45 |
| 6 % superior de la hoja (`_FP_MARGEN`) | membrete | 0.000 | sin efecto en sintetico |
| entorno cargado (`_FP_ENTORNO` 0.3) | ilustraciones, ruido | 0.000 | sin efecto en sintetico |
| letra apilada (`_FP_APILADO` 0.3): tinta pegada encima y debajo | letras de texto girado o en columna | +0.002 | sin efecto en sintetico |
| **nivel 2** cuerpo de tinta > 4 lados (`_FP_COMPONENTE`) | cuadros fundidos con tablas y texto | -0.014 a -0.024 | 0.39 a 0.19 |
| **nivel 2** estado «dudosa» y lado > 1.1 alturas (`_FP_DUDOSA_GRANDE`) | iconos que la red no sabe leer | incluido en el costo del nivel 2 | - |

Resultado, paginas reales (FP restantes entre parentesis; 2/2 ciertas conservadas siempre):

| config | 159 etiquetadas | 91 nuevas sin etiquetar |
|---|---|---|
| base | 167 | 123 |
| base + nivel 1 | 102 | 88 |
| V2 | 147 | 100 |
| V2 + nivel 1 | 58 (FP/pag 0.91 a 0.35) | 50 |
| V2 + nivel 2 | **29** (FP/pag 0.17; precision 6.9 % frente a 1.4 %) | **33** |

Residuo tras V2 + nivel 2 en las 159: logos 16, ruido 7, letras 4 (sin manchas de imagen). La precision real sigue baja: los
iconos (globo, telefono, red social) son tan casillas «redondas marcadas» como las ciertas.

Costo en bancos sinteticos (bootstrap pareado por casilla; V2 frente a V2 + filtro):

| banco | nivel 1 det | nivel 2 det | FP/pag con casillas (n1 / n2) |
|---|---|---|---|
| ajeno (8124 casillas) | -0.005 [-0.007,-0.004] | -0.019 [-0.022,-0.016] | 0.64 a 0.39 / 0.19 |
| verificación (1725) | +0.000 | -0.024 [-0.032,-0.017] | igual |
| tercero (9160) | -0.001 [-0.001,0.000] | -0.009 [-0.011,-0.007] | 0.069 a 0.050; FP en paginas de texto 2.17 a 1.98 / 1.94 |
| propio (`medir.py --paginas 40`, sin lineas) | recall 0.955 igual; FP 259 a 236 | igual | |

Con la base (sin V2) el nivel 1 cuesta -0.003 [-0.004,-0.002] en el ajeno y baja FP/pag de 1.91 a 1.39; en los otros bancos no cambia.
Los estados correctos bajan lo mismo que la deteccion (-0.005 / -0.002 nivel 1).

Ideas probadas y descartadas: arbol de decision sobre 15 rasgos (tamano, grosor, entorno, vecinos de texto, tonos medios, confianza)
entrenado con falsas reales + bancos: validado cruzado (entrenar en dos bancos y un lote real, probar en el tercero y el otro lote)
quita solo 10-46 % de las falsas restantes de forma inconsistente: **refutada**; «sin texto vecino a la izquierda ni a la derecha»
quita 80 % de las ciertas del banco ajeno (tablas y matrices): **refutada**; tamano solo (`lado > 1.5` alturas) cuesta 3 % de recall;
«plano» (desviacion de oscuridad baja) cuesta 20-36 % de recall en el banco de la verificación; marca «estructural» del candidato no separa
(la mayoria de las ciertas tampoco lo son).

## 4. Verificacion independiente de la V2 (`benchmark/casillas/tercero.py`, semillas 70000+)

Generador escrito sin reutilizar el codigo de `sintetico.py` ni de `ajeno.py`: otras fuentes (18, incluidas Wingdings para el
cuadro de fuente), disenos de cuestionario Si/No, columna con sangrias, matriz de opciones, texto en linea, dos columnas,
formulario de maquina de escribir; marcas X, visto curvo, relleno parcial, tachon, punto, raya y glifos; paginas de texto con
vinetas, listas «(a)», tablas de rejilla, logos circulares con letra, lineas para firmar. 224 paginas, 9221 casillas (9160 puntuadas).

Base frente a V2 (IC95 por remuestreo de paginas):

- deteccion 0.405 a 0.584, delta +0.179 [+0.135,+0.228]
- estado correcto 0.373 a 0.526, delta +0.152 [+0.112,+0.197]
- por forma: cuadro 0.540 a 0.598; circulo 0.668 a 0.679; corchetes 0.001 a 0.512; parentesis 0.000 a 0.509
- por condicion: limpia 0.370 a 0.568; media 0.423 a 0.675; inclinada 0.493 a 0.717; **fuerte 0.335 a 0.378** (la mejora casi desaparece)
- FP por pagina con casillas 0.87 a 0.07; FP en paginas de texto 2.34 a 2.17 (no mejora: vinetas macizas, circulos huecos y logos con letra)

**La V2 se confirma** en un generador que no ha visto: mejora significativa en todas las familias y condiciones (la menor, «fuerte»,
+0.043 [+0.015,+0.084]); la ganancia viene sobre todo de corchetes y parentesis, que la base no propone. Dos advertencias: en el
banco propio original V2 pierde recall (0.977 a 0.955) y sube los FP (165 a 259), y en el tercero las vinetas macizas («■»),
las «o» huecas y los logos circulares con letra siguen dando ~2 falsas por pagina de texto; los filtros del nivel 1 solo quitan 9 %.

## Veredicto

- **Nivel 1 (`LEGERE_CASILLAS_FP=1`): opt-in**, recomendado junto con `LEGERE_CASILLAS_V2=1` (real: 147 a 58 falsas, sin perder las 2
  ciertas). No pasa a defecto: pierde 0.005 de deteccion (pequeno pero significativo) en el banco ajeno.
- **Nivel 2 (`=2`): opt-in «estricto»** (147 a 29 falsas en las 159; 100 a 33 en las 91 nuevas), con costo de 0.009-0.024 de recall en
  tablas. Util cuando se prefiere precision a cobertura (p. ej. documentos sin casillas esperadas).
- La V2 sigue opt-in: verificada, pero con perdida en el banco propio y recall real indemostrable (2 positivas).
- Ni defecto ni nivel 1/2 resuelven los iconos redondos; haria falta un corpus real con casillas y entrenar la red con esos negativos.

Costo de tiempo: una transformada de distancia y sumas en una ventana de 2-3 lados por casilla elegida (decenas de microsegundos);
no se midio bajo carga.

## Reproduccion

```
python benchmark/casillas/tercero.py gen --salida DIR [--por 8]          # banco tercero (semillas 70000+)
python benchmark/casillas/ajeno.py grabar --datos DIR --pkl PKL          # luego dividir / evaluar / comparar
LEGERE_CASILLAS_V2=1 LEGERE_CASILLAS_FP=1 python benchmark/casillas/ajeno.py evaluar --pkl CARPETA --salida r.json
python benchmark/casillas/ajeno.py comparar v2.json fp.json
LEGERE_CASILLAS_FP=2 python benchmark/casillas/real_conteos.py grabar|contar ...   # paginas reales, solo conteos
```

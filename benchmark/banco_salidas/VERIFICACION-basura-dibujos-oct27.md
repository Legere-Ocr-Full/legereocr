# Verificación independiente de `LEGERE_BASURA_FIGURA` (27-oct-2026)

Familias de banco: (DocLayNet validación, gráficos, infografías, diapositivas, no latinos, escaneos). Suite rápida: 4451 passed, 24 skipped.
Verificación independiente. No se tocó ningún umbral.

## Veredicto: OPT-IN para la omisión en Markdown; el recorte en Word puede ir por defecto

- **Word** (línea apartada = recorte con la lectura como texto alternativo): no se pierde contenido, la imagen queda. Verdaderas apartadas: 0.18 % en DocLayNet-validación, 0.33 % en páginas sin figura; en gráficos 2.9 %, pero son fragmentos de 1 carácter (0 con ≥ 4 caracteres).
- **Markdown** (línea omitida): la compuerta «0 texto legible borrado en gráficos, infografías y no latinos» NO se cumple. Se omiten rótulos reales aunque el OCR los leyera mal. Pesa que lo omitido es casi siempre una lectura basura, y que en no latinos casi no actúa (1 línea en 60 páginas), pero la compuerta es estricta: opt-in hasta decidir.

## Tablas por banco (`=0` frente a `=1`; Word aparta / Markdown omite)

| Banco | Págs | Con figura | Líneas | Word: págs / líneas apartadas | MD: págs / líneas omitidas | Verdaderas apartadas Word (de todas) | Verdaderas omitidas MD |
|---|---|---|---|---|---|---|---|
| DocLayNet val. con figura | 200 | 194 | 14191 | 85 / 346 | 24 / 101 | 25 (0.18 %) | 3 (0 con ≥ 4 car.) |
| DocLayNet val. sin figura GT | 60 | 30 | 4792 | 4 / 25 | 0 / 0 | 16 (0.33 %) | 0 |
| ChartQA | 120 | 118 | 4355 | 81 / 316 | 29 / 140 | 125 (2.87 %) | 39 (todas de 1 car.) |
| PlotQA | 45 | 45 | 873 | 21 / 119 | 7 / 24 | 25 (2.86 %) | 11 (1 car.) |
| InfographicVQA | 90 | 89 | 5696 | 54 / 168 | 21 / 159 | sin verdad, a ojo | a ojo, ver abajo |
| SlideVQA | 100 | 95 | 3157 | 22 / 54 | 7 / 26 | sin verdad, a ojo | a ojo |
| OmniDocBench zh | 60 | 38 | 4989 | 14 / 78 | 1 / 1 | a ojo | 0 |
| XFUND zh/ja | 50 | 43 | 4096 | 13 / 41 | 0 / 0 | a ojo | 0 |
| FUNSD | 35 | 27 | 1988 | 11 / 30 | 2 / 4 | a ojo | 0 |
| SmartDoc-QA | 30 | 22 | 1109 | 11 / 31 | 2 / 3 | a ojo | 0 |
| XFUND europeo | 35 | 28 | 2701 | 12 / 34 | 1 / 8 | a ojo | 0 |

Inventadas (DocLayNet validación, oráculo `pdf_cells`, 1131 líneas inventadas en las 200 páginas con figura): Word aparta 178 (0.89 por página, IC95 0.68 a 1.11); Markdown omite 94 (0.47 por página, IC95 0.28 a 0.68). Es decir, -15.7 % en Word y -8.3 % en Markdown; ambas bajadas significativas. En páginas sin figura: 0 inventadas, 0 apartadas.

Identidad: páginas sin líneas apartadas, Word idéntico 115/115 + 56/56 + 39/39 + 24/24 + 36/36 + 78/78 + 46/46 + 37/37 + 24/24 + 19/19 + 23/23 (todas); Markdown idéntico en todas las que no omiten líneas.
Costo: Word donde no actúa 0.98 a 1.07× (IC95 incluye 1.0 en todos). Markdown marca 1.05 a 1.85× (y 4.5× en XFUND europeo), pero el tiempo absoluto es de décimas de milisegundo (0.0003 a 0.0006 s por página) frente a 3 a 5 s de OCR: ruido de medición, no costo real.

## Paneles mirados (a ojo; carpeta de paneles fuera del repo)

- Gráficos ChartQA, Markdown (24 primeras por confianza): estrellas, engranajes, columnas de puntos y líneas punteadas leídos como `*`, `#`, `EEEE`: basura correcta. Fallas: una etiqueta de dato «1 895.9» (leída `.]*895:9`) y un rótulo de eje rotado «2013» (leído `m`) se omiten del Markdown.
- Gráficos PlotQA y ChartQA, resto: dígitos sueltos de ejes con confianza 0.5 a 0.6 («0», «2», «3») se omiten; coinciden con rótulos verdaderos pero son de 1 carácter; en su mayoría son marcas de eje reales.
- Infografías, Markdown (72 líneas, 3 hojas): iconos leídos como `*`, `©`, `&`, `%`: basura correcta (~55). Texto legible omitido: «20», «Asia», «(% of exports)», «US UK China», «£432», «2011», «41 yr old», «223.6», «DISEASE», título en árabe, un «6,400» bajo íconos. En todos la lectura del OCR era errónea (`>`, `Agn`, `A8 a ecortu`, `REEEEER`, `TYXKV`, `230`), así que lo omitido era texto inventado, pero se pierde el rótulo.
- Diapositivas, Markdown (26): logotipos y barras leídos como `VVVVWWV`, `a06`, `70509s`: basura correcta. Legible omitido: «to restart the heart» y «Post resuscitation care» en texto curvo, y una cota «232 60.30», todos mal leídos.
- Escaneos, Markdown (FUNSD, SmartDoc, XFUND europeo): 15 líneas, todas casillas `□`, rayas y puntos: correctas, nada legible perdido.
- Chino, Word (omni zh, 48 al azar): se apartan renglones reales legibles («位于粉土及砂性», «小学教育机会模型», «认证、授权和计费», «地址：安徽省合肥市», «宁波市»), todos leídos como símbolos sueltos; pasan a recorte, así que se ve el texto. En Markdown no se omiten (1 línea en 60 páginas).
- XFUND zh/ja, Word (48 al azar): paréntesis, casillas, líneas de puntos, «¥», «√», «①»: son marcas reales, sin pérdida real al ir como recorte.
- DocLayNet sin figura GT, Word: 16 líneas verdaderas apartadas, todas «%» y «-» sueltos, más «O» de confianza 0.4 a 0.57, en celdas de tabla; pasan a recorte, sin pérdida de contenido.
- Páginas sin figura de layout: idénticas byte a byte en Word y Markdown.

Fallas que no encontré: texto inventado nuevo, desalineación de cajas, formato falso.

## Reproducir

`benchmark/banco_salidas/basuraverif_preparar.py`, `basuraverif_correr.py` (por banco, bajo `con_tope --gb 6`), `basuraverif_analisis.py`, `basuraverif_hoja.py` (variable `VIA=M|W`).

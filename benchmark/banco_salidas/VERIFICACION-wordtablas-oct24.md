# Verificacion del Word de tablas (negrita por grosor + indices en celdas), oct-24

A = `LEGERE_NEGRITA_CELDAS=trazo` + `LEGERE_INDICES_CELDAS=0`; B = sin variables. Un solo OCR cacheado por pagina, solo cambia el escritor.

## Veredicto
- **Indices en celdas: NO por defecto (opt-in).** Compuerta de 0 falsos fallida en corpus real y en bancos frescos.
- **Negrita por grosor: SI puede ir por defecto**, con salvedad: gana en balance pero pierde algunas cabeceras reales.

## Equivalencia frente al techo
12 paginas (dln/fin/pub): 10 con `document.xml` identico byte a byte; 2 (fin001, fin003) difieren solo en como se parten los
runs (la versión del autor separa tabuladores/espacios en runs propios). Normalizado (formato por caracter, parrafos, tablas): 12/12 equivalentes.
Las 113 paginas sin tabla: A y B identicas byte a byte.

## 1. Indices falsos (B tiene `w:vertAlign` en 17 fragmentos de 508 paginas)
| Banco | Paginas (con tabla) | vertAlign | A la vista |
|---|---|---|---|
| Corpus real (398 pag. al azar, 321 con tabla) | 398 | 3 en 2 paginas | 3 de 3 FALSOS: un "2" de `2"` pasado a superindice; dos digitos en texto de manuscrito mal leido (sobre ruido del OCR) |
| FinTabNet escaneado (30) | 24 | 1 | FALSO: monto `$6,673` leido `S6,673` queda `S` + subindice 6 (el riesgo exacto que se vigilaba) |
| PubTabNet escaneado (30) | 25 | 11 | 5 correctos (`x10^-3`, `10^-14`); 6 FALSOS: `Exon2B`, y los `-3'` de los extremos 3' de cebadores pasados a superindice; 1 cita probable |
| DocLayNet con tabla (50) | 25 | 2 | 2 digitos tras palabra (`share1`), no verificados uno a uno |
Sintetico semilla 2419 (80 pag.): indices 49/53 recuperados, 0 falsos en 1306 renglones planos. El banco sintetico no tiene los casos que fallan (OCR confundido, `S`/`$`, comillas de pulgada, primas).
Falla comun: el candidato a indice se acepta si va pegado a letra, aunque la letra sea ruido del OCR o el digito sea el valor.

## 2. Negrita
- Sintetico semilla 2419: F1 A 0.321 (P 0.895 R 0.195) frente a B 0.919 (P 0.947 R 0.893).
- Corpus real, paginas NATIVAS con verdad de negrita sacada de las fuentes del PDF (pdfium: peso >= 600 o nombre Bold; 185 paginas, 2112 celdas emparejadas, descartadas las mixtas): A F1 0.332 (P 0.737, R 0.215, 46 falsas); B F1 0.481 (P 0.955, R 0.321, 9 falsas). Solo fila 0: A tp 62 fp 6 fn 166; B tp 87 fp 4 fn 141.
- Perdidas reales: 46 celdas de negrita verdadera que A tenia y B no (23 en fila 0, en 12 paginas; p. ej. una cabecera de 3 celdas en mayusculas sale normal en B). B gana 110 que A no tenia (48 en fila 0). Balance neto positivo.
- Falsas nuevas de B: 7 celdas; a la vista, tres cifras en negrita falsa en una tabla de PubTabNet (`59.2`, `33.4`, `23.6`).

## 3. Costo (con carga; escritor, min de 3 repeticiones intercaladas A/B)
Paginas con tabla de >= 15 filas (30): A 153.4 s, B 155.2 s, razon 1.012. Sin tablas (30): 120.9 contra 120.4 s, razon 0.995. Cumple 1.10x.

## 4. Banco banco_salidas (Word, 74 paginas; IC95 pareado, bootstrap 2000, semilla 42)
perdidas, inventadas, f1_palabras, cer_orden, paginas_de_mas: diferencia 0 exacta (legere y con verdad). tinta_iou +0.0001 [-0.0001,+0.0002] / +0.0003 [0.0000,+0.0005]. pct_media_altura -0.13 [-0.32,-0.01] (legere) y +0.26 [+0.05,+0.51] (verdad): signos opuestos, despreciable. Sin perdida ni invento.

## 5. Suite
`tests/test_tablas_estilo_celdas.py`: 21 passed. Rapida completa (`-m "not slow"`): 4009 passed, 24 skipped, 113 deselected. `tests/test_blas_carrera.py`: 5 passed tres veces en la versión base y tres en la verificada; no reproduce (si fallo, es intermitente bajo carga).

## Paneles (fuera del repo), una linea por panel
- Pagina real 1 (nativa): una sigla en negrita falsa en A desaparece en B (bien); una medida en pulgadas queda con un digito en superindice en B (FALSO).
- Pagina real 2 (manuscrita): ambos con OCR basura; B pone superindices sobre dos palabras mal leidas (FALSO).
- FinTabNet fin013: B `S6,673` con subindice 6 (FALSO); cabecera "Revenue:" en negrita igual en ambos.
- PubTabNet pub021: B con `Exon2B` y `-3'` en superindice (FALSO, 6 casos).
- PubTabNet pub025: B acierta los exponentes de `x10^-n` (bien) y mete 3 cifras en negrita falsa.
- Pagina real 3: cabeceras reales en negrita pasan a normal en B salvo una (PERDIDA, 3-4 celdas).
- Pagina real 4: cabecera real en negrita (4 celdas) normal en B (PERDIDA).
- Pagina real 5: B recupera negritas de cabecera de la tabla (mejora) sin falsas visibles.
- Dos paginas sin tabla: identicas. Desalineaciones en la base de las tablas (filas solapadas en la pagina real 4) son iguales en A y B (previas).
Renglones inventados (CER >= 0.5): 0 en el banco; los indices falsos alteran el formato, no el texto.

## Que puede ir por defecto
Negrita por grosor: si (F1 0.48 frente a 0.33 en real con verdad nativa, 0.92 frente a 0.32 en sintetico; costo 1.01x; salvedad de 23 cabeceras perdidas). Indices: solo con `LEGERE_INDICES_CELDAS=1` (hoy el opt-out es `=0`: habria que invertir el defecto), o corregir antes: exigir base alfabetica del reconocedor con confianza alta, no tras `S`/`$`/digito unido a pulgada (`"`), ni primas (`'`) tras guion.

## Reproducir
`python benchmark/tablas/celdas_estilo.py --carpeta C --n 80 --semilla 2419`; banco: `generar.py --tipos word` y `medir.py --tipos word --sin-omni` con y sin las variables A; verdad nativa: pesos de fuente con pypdfium2 (`FPDFText_GetFontWeight`).

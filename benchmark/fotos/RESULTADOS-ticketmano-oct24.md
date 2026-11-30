# Tickets en foto: lo que el OCR lee mal se queda como imagen (oct-24)

**Resultado: H1 y H3 implementadas y medidas (WildReceipt AJUSTE 200 y PRUEBA 200, CORD 100, SmartDoc 30, UVDoc 25); H2 refutada; identidad en GT 172 y `banco_salidas` NO medida con el script (`identidad_fotoimagen.py`, escrito sin correr); faltan paneles de wr_1633 (fuera de la muestra) y revisar a la vista los demas. Todo OPT-IN (`LEGERE_FOTO_IMAGEN_CONF=0.80`).**

## Regla (en `pdf_transcrito.py`, solo paginas de foto)
Renglon con confianza < 0.80, o raya de simbolos (> 50 % simbolos) con confianza < 0.97 -> recorte de imagen + texto invisible. Los contiguos forman UN bloque (H3). Opcional `LEGERE_FOTO_IMAGEN_VECINAS=0.88:0.93`. No cambia texto ni cajas del Documento (vive en el escritor): GT 172 y limpias no cambian por construccion (gate por `diagnostico["foto"]`).

## Calibracion (AJUSTE, renglones tecleados con H1b; inventado = CER >= 0.5)
AUC de la confianza 0.877; pmin 0.873; ancho/alto*n 0.68. Conf < 0.7: 72 inventadas / 176 buenas; < 0.8: 96 / 280; < 0.9: 130 / 640. El residual inventado (~77) es casi todo ruido de verdad/metrica (OCR correcto contra renglon distinto de la verdad).

## Resultados, IC95 pareado (bootstrap 2000, semilla 42), contra `antes` (todo apagado)
| banco | variante | inventadas | texto en imagen (correcto) | negro |
|---|---|---|---|---|
| WR AJUSTE | h1b | +0.010 n.s. | -0.21 n.s. | -0.0048 sig |
| WR AJUSTE | h1b+c80 | **-0.145 sig** | +0.27 n.s. | -0.0048 sig |
| WR AJUSTE | h1b+c80+vecinas 88/93 | -0.23 sig | +0.93 sig | sig |
| WR PRUEBA | h1b | +0.035 sig | -0.33 n.s. | -0.0023 sig |
| WR PRUEBA | h1b+c80 | **-0.065 sig** | +0.35 n.s. | -0.0023 sig |
| WR PRUEBA | solo c80 (sin H1b) | -0.125 sig | +0.81 sig | igual |
| CORD 100 | h1b+c80 | -0.12 n.s. | +0.10 n.s. | sig |
| SmartDoc 30 | h1b+c80 | -0.13 sig | +1.33 sig | n.s. |
| UVDoc 25 | h1b+c80 | -0.12 n.s. | +0.40 n.s. | n.s. |
CER del texto: igual en todos. En SmartDoc y UVDoc h1b solo = antes en inventadas (sin efecto); la mascara de UVDoc actua en uv_00026/27/31/36 (negro -0.008 en uv_00036).

## Veredicto
- H1b + regla c80 cumple la compuerta contra `antes`: inventadas bajan (sig en WR, no suben en ningun banco), texto en imagen sube de forma NO significativa en WR/CORD/UVDoc, negro se conserva. Sola, la regla (sin H1b) baja inventadas pero sube el texto en imagen de forma significativa (+0.81 PRUEBA, +1.3 SmartDoc): no cumple la condicion estricta. Por eso queda opt-in; el lider decide si H1b+c80 pasa a defecto.
- H2 (rasgos de letra a mano: grosor, variacion, jitter de base, altura): AUC dentro de la banda de confianza 0.80-0.97 <= 0.64; refutada. Con la nota de wr_1655 la confianza es 0.87-0.92 (mas que la letra tecleada tipica), asi que c80 NO la atrapa; solo las vecinas 88/93 la atrapan (panel: bloque azulado con el papel, el original) a costa de texto correcto en imagen (+0.93 sig).
- Panel wr_1655 (original|antes|h1b|h1b+c80|+vecinas): h1b y c80 siguen tecleando «APDEDCL / GUOTOMER»; vecinas lo deja como bloque. Defecto visual: el recorte lleva el tinte del papel (azulado) frente al fondo blanco, y «Yu kon» recibio un parche azul (0.836). Los demas paneles (wr_1403, 1259, 0817, 0189, 1355, 1049, 1013, 0386, sd_10, sd_27, uv_00036, uv_00042) se generaron (no versionados) pero NO se miraron.

## Reproducir
`benchmark/fotos/medir_tickettrans.py --variantes antes,h1b,h1b_c80,h1b_c80_v88_93` (sufijos `_cNN`, `_vSS_TT`; `MEDIR_DETALLE=1` vuelca renglones), `puntuar_tickettrans.py --a antes --b h1b_c80`, `rasgos_mano.py`, `paneles_tickettrans.py`.

## Segunda vuelta (24-oct)
**Resultado: H1-H4 medidas; veredicto: la regla sigue OPT-IN (la compuerta «texto correcto en imagen sin aumento significativo» no la cumple ninguna variante, tampoco la de hoy); H2 y H3 resueltas (se activan solas con la regla); H1 (relectura) refutada como mejora sobre `c80`.**
Codigo: `legereocr/post/relectura_foto.py` (+ gancho en `api.py`, `diagnostico["foto_relectura"]`), `pdf_transcrito.py` (`LEGERE_FOTO_RELECTURA`, `LEGERE_FOTO_ISLITAS`, `LEGERE_FOTO_IMAGEN_BLANCO`; no se tocaron `_topes_de_fuente`, `_misma_fila`, `_alinear_trozos_sueltos`). PRUEBA nueva: WildReceipt 200 imagenes fuera de AJUSTE/PRUEBA (semilla 2411) y CORD 100 de train (semilla 2411); SmartDoc (solo hay 30) y UVDoc (25) son los mismos de antes.

### H1 relectura
- La distancia de edicion entre lecturas NO separa «renglon con CER >= 0.3»: AUC 0.715-0.785 contra 0.775 de la confianza (AJUSTE, 465 renglones) y 0.712 contra 0.743 (PRUEBA nueva, 1168). Se probaron 16 variantes (escalas, estirado horizontal, desenfoque, Otsu, JPEG, giros, CLAHE; `explorar_relectura.py`).
- Lo que si sirve: la MEDIA de confianzas de varias lecturas (original + Otsu + x1.5): AUC 0.834 [0.793,0.871] en AJUSTE y 0.778 [0.750,0.809] en PRUEBA nueva, contra 0.775 y 0.743 de la confianza sola.
- Contra `h1b` (IC95 pareado), WR nueva / CORD nueva, inventadas | texto correcto en imagen: `c80` -0.24* / -0.30* | +0.80* / +0.25*; `c80+vecinas` -0.35* / -0.35* | +1.75* / +0.50*; relectura r80 sola -0.20* / -0.35* | +0.67* / +0.25*; r80+c80 -0.25* / -0.36* | +1.00* / +0.32*. SmartDoc: c80 -0.13* | +1.33*; r80 -0.13* | +0.87*. UVDoc: r80 +2.5* (peor). Ningun umbral (0.60-0.92) evita el aumento significativo del texto correcto en imagen (AJUSTE).
- Costo de la relectura: +0.09 s/foto en WR (~+4.5 %), +0.035 CORD; no vale por una ganancia que `c80` iguala.
- wr_1655: la nota a mano (conf 0.87-0.92) sigue TECLEADA con `c80`, relectura y la elegida («APDEDCL», «GUOTOMER»); solo `vecinas` la atrapa. Las palabras azules («THF», «WIS») son texto tecleado con el color de tinta detectado (comportamiento previo), no islitas.

### H2 papel blanco (adoptada): recorte dividido por el papel del anillo (`_blanquear`)
ΔE del papel de los recortes (solo los `/Dud`) contra el blanco de la pagina, antes -> despues: WR nueva 9.3 -> 2.4; CORD nueva 19.4 -> 4.0 (mediana 0.8-0.9); AJUSTE 8.5 -> 1.2. El papel local por dilatacion (`LEGERE_FOTO_IMAGEN_BLANCO=local`) no mejora (1.85). La tinta conserva su color (nota azul de wr_1655).

### H3 sin islitas (adoptada)
Islitas por pagina (recorte angosto con texto tecleado en su renglon): WR nueva 0.32 -> 0.005; CORD 0.06 -> 0. «kon,» de wr_1655 ya se teclea. Ademas baja el texto correcto en imagen (+0.80 -> +0.40 en WR nueva).

### Elegida: `c80` + H2 + H3 (sin relectura), con H1b
Contra `h1b`, WR nueva / CORD nueva: inventadas -0.185* / -0.29*; texto correcto en imagen +0.40* / +0.17* (sigue significativo: NO por defecto); negro igual; costo 1.00x. SmartDoc inventadas -0.13*, imagen +1.0*; UVDoc -0.08 n.s., +1.04*.

### H4 identidad
`identidad_fotoimagen.py` (regla + relectura puestas y quitadas): GT 172: 0 distintos en paginas sin foto (6 fotos, 2 con PDF distinto); banco_salidas (60 paginas: 20 omni/sint/xfund/cord/foto): 0 distintos sin foto (5 fotos, 2 distintos). Documento (texto y cajas) identico en todas las no-foto.

### Paneles mirados (original | todo apagado | elegida; montajes reducidos)
wr_1655 nota a mano tecleada, recortes ya blancos. wr_1633 McDonald's: igual de legible, sin islas. wr_1403: renglones a mano («>in a plad at») quedan como recortes limpios, bloque con borde. wr_0386 (griego): recortes con papel blanco, caja visible de un bloque. wr_0247, wr_0826 (peores en inventadas, +4 y +1): texto de ticket borroso tecleado con errores (no cambia por la regla). wr_0391 y wr_0473 (peores en texto en imagen, +15 y +9): muchos renglones legibles pasan a recorte, fieles al original. sd_27 (+14): renglones correctos como recorte, sin texto perdido. Resolucion baja: no se vieron letra a letra los demas; sd_26/sd_16/wr_1581/1568/1484/0035/0732/0337 sin fallas gruesas (sin contenido perdido ni tinte).

### Reproducir
`medir_tickettrans.py --banco wr_nueva|cord_nueva|wr_ajuste ... --variantes antes,h1b,h1b_c80,h1b_r80,h1b_c80_B_I` (fichas `cNN`, `rNN`, `vNN_MM`, `B`=papel, `I`=islitas; `MEDIR_REL=1`), `puntuar_tickettrans.py`, `auc_relectura.py`, `explorar_relectura.py`+`auc_explorar.py`, `paneles_tickettrans.py`, `identidad_fotoimagen.py`.

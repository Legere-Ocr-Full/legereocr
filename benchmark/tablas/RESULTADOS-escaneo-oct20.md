# Tablas recortadas en escaneo degradado: oráculo, selector y OCR (20-oct-2026)

Cubre: oráculo, selector por señales, consenso por fondo, `auto` por defecto, preprocesado/escala del
recorte y A/B en documentos reales. No medido: re-OCR de celdas (ver «Pendiente»).

Datos: los 4 bancos de `RESULTADOS-EXTERNOS.md` (modo `region`, perfil maximo). Desarrollo = 30 tablas por banco (120),
prueba = 60 por banco (240). Por tabla se miden 4 variantes en UNA pasada de OCR: `s_c` (SLANet-plus + consenso, defecto
anterior), `s_n` (sin consenso), `x_c` (SLANeXt + geometría + consenso), `x_n`. Resultados por tabla en
`benchmark/validacion/tablasesc/` (no publicado; gitignorado).

## 1. Oráculo por tabla (prueba, TEDS: fintabnet / pubtabnet / escaneo / tabrecset, media)

| | fin | pub | esc | tab | media |
|---|---|---|---|---|---|
| s_c (defecto anterior) | .804 | .906 | .540 | .542 | .698 |
| x_c (xl siempre) | .761 | .898 | .688 | .520 | .717 |
| oráculo {s_c, x_c} | .846 | .927 | .707 | .591 | .768 |
| oráculo {s_c, x_c, s_n, x_n} | .846 | .927 | .707 | .655 | .784 |

El oráculo de dos motores vale +0.07 sobre el defecto; el de cuatro, +0.09. Casi todo el hueco en escaneo ya lo cierra `xl`
(.688 de .707); el resto (FinTabNet .804 -> .846) son tablas sueltas donde un motor acierta y el otro no, sin señal visible.

## 2. Descomposición del error en escaneo

TEDS-struct de `xl` 0.95 pero TEDS 0.69: la pérdida es TEXTO. Bolsa de caracteres F1 (desarrollo): PubTabNet limpio 0.973,
escaneo 0.849; bolsa de palabras 0.867 -> 0.431. La estructura ya está en su techo (Paddle V2 0.929, V3 0.933); lo que
falta es OCR de texto pequeño y borroso (confusiones del tipo «Findings»->«Eintiens»), no reparto en celdas.

## 3. Selector por señales (refutado como mejora sobre `auto`)

Señales por tabla sin OCR (`senales_por_tabla.py`): fondo, nitidez, ruido, tinta, rulado H/V, contraste, tamaño, y de
SLANet-plus y SLANeXt filas, columnas, confianza media/mínima/mediana de tokens, razones entre ambos. Árboles de decisión
(profundidad 1-4, hoja mínima 5-20) entrenados en desarrollo y probados en prueba: TEDS medio 0.723-0.731; CV 5 pliegues
sobre las 360: 0.706-0.721. La regla simple `auto` (fondo < 254) da 0.724 en prueba: ningún selector la supera de forma
fiable. Las ganancias del oráculo restantes no tienen señal. Reproducir: `selector_estructura.py`.

## 4. Consenso con líneas reales: apagarlo en escaneo/foto (OPT-IN, ver §7)

El consenso solo actúa en TabRecSet (14 de 90 tablas: `ambos`/`discrepancia`) y siempre perjudica: sin consenso, ganancia
+0.26 en esas 14 (IC95 +0.12 a +0.38). Sobre las 90 fotos: siempre apagado +0.040 (IC95 +0.014 a +0.070); apagado solo si
el fondo no es blanco +0.029 (+0.005 a +0.059). Los pliegos reales con rulado son blancos (40 PDFs de la muestra: 2 con fondo
no blanco), así que conservan el consenso. Código: `consenso_activo(imagen)`, `LEGERE_TABLAS_CONSENSO=auto` (defecto).

## 5. Resultado combinado: `auto` + consenso auto (la estructura `auto` ADOPTADA; el consenso auto, opt-in)

`LEGERE_TABLAS_ESTRUCTURA=auto` pasa a ser el defecto de `equilibrado` y `maximo` (`minimo` sigue en slanet).

| TEDS | fin | pub | esc | tab | media |
|---|---|---|---|---|---|
| defecto anterior (prueba) | .804 | .906 | .540 | .542 | .698 |
| auto + consenso auto (prueba) | .804 | .899 | .678 | .550 | .733 |
| defecto anterior (desarrollo) | .740 | .910 | .508 | .561 | .680 |
| auto + consenso auto (desarrollo) | .740 | .910 | .707 | .613 | .742 |

Pareado contra el defecto anterior, prueba (bootstrap IC95): todas las tablas +0.035 (+0.014 a +0.058); escaneo +0.138
(+0.084 a +0.196); PubTabNet -0.007 (-0.022 a 0.000); TabRecSet +0.009 (-0.051 a +0.068); FinTabNet 0. Desarrollo + prueba
(360): +0.044 (+0.026 a +0.063), escaneo +0.158 (+0.115 a +0.205). Ningún banco pierde de forma significativa. El escaneo
simulado queda en 0.678 contra 0.577 de Paddle V3 (antes 0.540 < 0.577): se gana POR DEFECTO.

Costo (con carga, intercalado, prueba 240): etapa de estructura+reparto 0.34 s/tabla con SLANet-plus contra 2.34 s con
SLANeXt (mediana 0.24 / 2.24); solo se paga en las tablas de fondo no blanco (44 % de los 4 bancos; 0 % en nacido
digital). RAM: pico del pipeline 1.66 GB -> 2.02 GB (documentado en RESULTADOS-EXTERNOS). SLANeXt (368 MB) carga perezoso
solo cuando `auto` ve fondo no blanco; sin el ONNX cae a SLANet-plus. Cell-F1 sintético (`medir.py`): sin cambio (0.994
jaccard; fondo blanco). Tablas en página (blancas): sin cambio por construcción. Suite no-slow: 2147 passed, 15 skipped.

## 6. Preprocesado y escala del recorte antes de la estructura (REFUTADO; escaneo, 50 tablas de desarrollo, `auto`)

| Variante | TEDS | TEDS-struct |
|---|---|---|
| base (x2) | 0.695 | 0.953 |
| escala x3 | 0.690 | 0.954 |
| unsharp (σ2, 1.8x) | 0.658 | 0.949 |
| normalizar fondo (cierre morfológico) | 0.693 | 0.944 |
| estirar contraste 2-98 % | 0.512 | 0.819 |
| denoise NLM (18 tablas: 0.538 contra 0.653 base) | peor | |

Ninguna mejora; el OCR ya compensa lo que el preprocesado intenta. Reproducir: `LEGERE_EXP_PRE=unsharp` (etc.) con
`medir_externos.py --escala 2`.

## 7. A/B en documentos REALES (veredicto: consenso se queda como estaba; solo estructura `auto`)

Script: `benchmark/tablas/real_consenso_ab.py` (solo conteos; el texto de las celdas se compara en memoria). Mismas páginas,
tres configuraciones en el mismo proceso: A = anterior (slanet + consenso siempre), B = estructura auto + consenso auto
(lo propuesto en §4-5), C = estructura auto + consenso siempre. Muestras: 17 páginas escaneadas del corpus de piloto (43 tablas)
y las primeras 8 páginas de los 65 pliegos de contratación pública (305 tablas), perfil auto (equilibrado).

| | corpus A / B / C | pliegos A / B / C |
|---|---|---|
| tablas | 43 / 43 / 43 | 304 / 305 / 305 |
| dudosas | 17 / 17 / 17 | 81 / 84 / 80 |
| rescatadas por líneas (`solo_lineas`) | 4 / 4 / 4 | 39 / 39 / 39 |
| `ambos` / `discrepancia` | 19 / 11 -> 19 / 10 -> 19 / 11 | 143 / 30 -> 139 / 28 -> 144 / 29 |
| tablas con estructura xl | 0 / 3 / 2 | 0 / 12 / 6 |
| consenso apagado (B) | 0 / 2 / 0 | 0 / 8 / 0 |

Emparejadas por región contra A: B cambia 3 tablas del corpus y 6 de pliegos (135 de 825 celdas y 189 de 5266; 3 y 3 con
dimensiones distintas), 3 tablas pasan de no dudosa a dudosa y 2 aparecen nuevas; C cambia 2 y 3 tablas (69 de 796 y 93 de 5273
celdas), 1 sola dudosa menos. Rescates por líneas intactos en las tres. Aritmética (totales de columna que cuadran): 0
relaciones en TODAS las configuraciones (esas 8 páginas por pliego no traen sumas verificables), así que NO discrimina; la
calibración de `dudosa` tampoco se puede comprobar sin verdad. Solo 2.6 % de las tablas reales (8 de 305) tienen fondo no blanco,
y en ellas B quita el ancla de las líneas y añade 3 dudosas sin ganancia comprobable.

Tiempo: A 1550 s, B 992 s, C 964 s en los pliegos; NO comparable (A corre primero y B/C reutilizan cachés del layout V3 por
contenido de imagen). Pico de RAM del proceso con las tres configuraciones: 2.04 GB (corpus), 2.79 GB (pliegos), con carga.

Veredicto: sin evidencia en reales de que el consenso-auto ayude y con 3 dudosas más, el consenso VUELVE al comportamiento
anterior (siempre encendido); `LEGERE_TABLAS_CONSENSO=auto` queda como opt-in. Se conserva `LEGERE_TABLAS_ESTRUCTURA=auto`
(C): en reales cambia pocas tablas, no quita rescates y deja 1 dudosa menos.

Resultado sintético de C (estructura auto + consenso siempre), pareado contra el defecto anterior:

| | fin | pub | esc | tab | media | todas (IC95) |
|---|---|---|---|---|---|---|
| prueba | 0.804 | 0.899 | 0.678 | 0.513 | 0.723 | +0.025 (+0.006 a +0.046) |
| dev + prueba | | | | | 0.729 | +0.037 (+0.020 a +0.055) |

Escaneo simulado +0.138 (IC95 +0.085 a +0.191) en prueba; PubTabNet -0.007 (-0.022 a 0.000); TabRecSet -0.029 (-0.073 a +0.016,
no significativo; ya lo registraba RESULTADOS-EXTERNOS para xl). El 0.678 contra Paddle V3 0.577 se mantiene. Las cifras de §5
con «consenso auto» (0.733) son las del opt-in `LEGERE_TABLAS_CONSENSO=auto`.

## Ingeniería inversa de Paddle en escaneo

Ya cerrada en RESULTADOS-EXTERNOS: la estructura de Paddle sale de SLANeXt (TEDS-struct 0.929) y su KMeans reparte peor el
texto; Legere con `xl`+geometría supera a ambos (0.948 struct, 0.678-0.688 TEDS).

## Comandos

    LEGERE_MODELOS=<repo>\modelos python -I -X utf8 benchmark\tablas\externos\variantes_por_tabla.py --particion prueba --max 60 --salida r.jsonl
    python -I -X utf8 benchmark\tablas\externos\senales_por_tabla.py --ids-de r.jsonl --salida s.jsonl
    python benchmark\tablas\externos\analiza_variantes.py r.jsonl ; python benchmark\tablas\externos\selector_estructura.py

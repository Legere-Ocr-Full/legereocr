# Verificación independiente de sellos

## Verificación del arco 

Verificador independiente (20-oct-2026), sin haber visto el generador ni el informe del autor antes de construir el banco.
«Antes» = clásico (`leer_sello(..., clasico=True)`, misma versión) y, para el núcleo, la versión previa en una copia de trabajo propia. Cada modo se lee una vez por candidato.

### 1. Banco propio (`generar.py`, semillas 40000+)
150 sellos + 40 páginas sin sello (190 páginas JPEG de escaneo, desenfoque, ruido, calidad 40-85). Texto dibujado glifo a glifo sobre círculo o elipse
con otras fuentes del sistema (Georgia, Palatino, Segoe UI, Calibri, Cambria, Constantia, Corbel, Candara, Franklin, Bahnschrift): 1 y 2 anillos de texto
(continuo o arriba/abajo), circulares (110) y ovalados (40), azul/rojo/violeta/negro, tinta normal (102) o desvaída (48, alfa 0.28-0.5), parciales cortados
por el borde (26), firma (35) o texto impreso (46) encima, giro aleatorio (59 con giro > 10°). Verdad: texto de cada anillo y del centro. Sin rectangulares.

### 2. Pareado clásico / nuevo / nuevo+tenue (CER de bolsa de palabras; no hallado = 1.0; bootstrap pareado 2000 remuestreos)
| modo | localizados | CER total | CER de los hallados | falsos/pág (190) | falsos/pág (40 sin sello) |
|---|---|---|---|---|---|
| clásico | 121/150 | 0.552 | 0.446 | 0.063 | 0.250 |
| nuevo | 121/150 | 0.401 | 0.259 | 0.063 | 0.250 |
| nuevo+tenue | 131/150 | 0.362 | 0.270 | 0.063 | 0.250 |

| comparación | métrica | diferencia | IC95 |
|---|---|---|---|
| clásico -> nuevo | CER total | -0.151 | [-0.190, -0.113] significativo |
| clásico -> nuevo | localizados | 0.000 | (misma localización, como es de esperar) |
| nuevo -> tenue | CER total | -0.039 | [-0.066, -0.016] significativo |
| nuevo -> tenue | tasa de localizados | +0.067 (+10 sellos) | [+0.033, +0.107] significativo |
| nuevo -> tenue | falsos por página | 0.000 | [0.000, 0.000] |

La vista «página» (solo lo que acepta `lectura_valida`, como sale de `sellos_de_pagina`) da lo mismo: 0.547 -> 0.396 -> 0.357, localizados 122/122/132.
Los 0.250 falsos por página sin sello son los 10 aros oscuros tipo logo que puse como distractor: idénticos en los tres modos (no los causa el arco).

**¿Algún estilo donde el nuevo pierda?** De 33 estratos (forma, anillos, color, tinta, sobreimpreso, parcial, anillo continuo/partido, giro, fuente) ninguno
empeora con significancia: todos mejoran o quedan sin cambio. Los de menos mejora: negro -0.057 [-0.120, -0.008] (CER 0.93 -> 0.87, sigue siendo casi ilegible),
ovalado -0.048 [-0.086, -0.013], parcial -0.049 [-0.101, -0.001]; fuentes con n pequeño (Candara -0.006, Corbel -0.149 con IC que cruza 0). A nivel de sello individual
(cambio de CER > 0.2): el nuevo mejora 43 y empeora **1** (de 150).

**Fallo hallado (no arreglado):** en 1 sello rojo circular sobre texto de cuerpo de la página, la lectura nueva arrastra líneas de la página al arco/centro
(CER 0.49 -> 1.47). Es el problema ya conocido del autor («sellos negros arrastran texto de la página»), de diseño del aislado proyectado, no un arreglo
pequeño y local. Límite adicional: los 10 sellos negros desvaídos (gris) no se localizan en ningún modo; la pasada tenue es de croma y no los alcanza.

### 3. Corpus real (solo lectura; solo conteos)
314 páginas que pasaron por `anotar_pagina` (65 + 33 archivos, hasta 12 págs por archivo; 2 archivos con error de ingesta, ajenos al sello).
| | clásico | nuevo | nuevo+tenue |
|---|---|---|---|
| páginas con >= 1 sello válido | 6 | 6 | 6 |
| sellos válidos | 7 | 7 | 7 |
| legibles (conf >= 0.6, >= 4 letras) | 3 | 4 | (igual que nuevo) |

La pasada tenue añade **0** candidatos válidos en las 314 páginas (0 falsos nuevos, 0 localizados nuevos): no hay evidencia real a favor ni en contra.
De los 7 válidos, 5 (4 páginas) coinciden con los positivos que ya contó el autor; los otros 2 (2 páginas de un mismo documento) son una marca de agua institucional azul
(falso positivo previo, igual en los tres modos, no atribuible al arco). Corpus con muy pocos sellos reales: la ganancia de lectura real no es medible aquí
(+1 legible entre 7). Los recortes temporales se borraron; nada del corpus está en el repo.

### 4. Núcleo intacto
`Legere().analizar` con sellos apagado, 18 páginas (12 imágenes del GT de 172 + 6 sintéticas con sello), la versión previa frente a la versión nueva: 879 líneas
(texto, caja, confianza, palabras) y bloques **idénticos**; sin `diagnostico["sellos"]` en ninguna. Coherente con el diff del cambio: solo `sellos.py`, tests y docs.

### 5. Costo relativo (misma corrida, lecturas intercaladas con orden alterno; **CON CARGA**: otros procesos corriendo, solo orden de magnitud)
Nuevo/clásico = 1.75x sobre 143 lecturas (145.6 s vs 254.6 s). El autor dice 1.8-2.4x: consistente (algo menor).

### Veredicto de las afirmaciones del autor
- CER 0.580 -> 0.474 sin pérdidas: **confirmado en banco nuevo** (0.552 -> 0.401, -0.151 [-0.190, -0.113]); «sin pérdidas» confirmado salvo 1 sello de 150 (arrastre de texto de página).
- Tenue: localizados +4 de 96 (autor) -> **+10 de 150** [+3.3, +10.7 pts], CER -0.039 [-0.066, -0.016] (autor -0.015); falsos +0.000 (autor +0.062 n.s.): no se reproduce el aumento, compatible con n.s.
- Sellos=False idéntico: **confirmado** (18 págs, 879 líneas).
- Costo 1.8-2.4x: **confirmado** (1.75x, con carga).

Reproducción: `generar.py DESTINO`, `correr_sinteticos.py RAIZ DATOS SALIDA` (no publicado), `puntuar.py DATOS SALIDA [--vista cruda|pagina]`, `nucleo_intacto.py`, `correr_real.py`, `contar_real.py` (no publicados).

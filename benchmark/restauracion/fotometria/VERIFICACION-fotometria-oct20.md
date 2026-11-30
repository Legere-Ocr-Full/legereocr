# Verificación independiente del rescate fotométrico (20-oct-2026)

**Alcance:** (costo real, 13 casos, datos nuevos, coordenadas, decisión). Sin probar: orientación 180 / pliegues / escalada / nivel 2 sobre páginas rescatadas (sin probar, ver §4).

**Veredicto: CON REPAROS.** La ganancia se confirma con un generador distinto (sin pérdidas), pero el costo en páginas reales (1.84x) rompe el umbral de 1.10x. Se recomienda NO dejarlo por defecto hasta tener una compuerta que no cueste la ganancia (§5).

Código verificado: la versión con el rescate (copia de trabajo desacoplada; `legereocr.__file__` comprobado) frente a la versión de techo. Tiempos "con carga" (máquina con carga ajena): solo valen en relativo, A/B intercalado en el mismo proceso. Corridas bajo `con_tope.py --gb 8` (pico 1.06 GB).

## 1. Costo en páginas reales (150 páginas escaneadas, muestra aleatoria semilla 95001 de 543; solo conteos)

| medida | valor |
|---|---|
| disparan el rescate | 26 de 150 (17.3 %) |
| razones (se solapan) | confianza baja 19, contraste < 100 10, sombra 7, tinta tenue 2 |
| lecturas extra | 112 (media 4.3 por disparada; 18 hacen las 5, 5 salen a las 2) |
| adoptan una receta | 6 de 150 (4.0 %); 23 % de las disparadas |
| recetas adoptadas | apl_cl4 2, niv_cl2 2, glob_g07 1, niv 1 |
| tiempo total ON/OFF | **1.84x** (páginas no disparadas 1.004x = ruido; disparadas **5.6x**, extra medio 34 s, máx 134 s con carga) |
| texto distinto | 6 páginas, todas disparadas; ninguna no disparada cambia |
| pérdida de caracteres | **ninguna**: 0 páginas con menos alfanuméricos; borrados 60, insertados 1110 |

Por razón: contraste+confianza baja (con o sin tinta tenue): 10 disparadas, 6 adoptan; confianza baja sola: 9, 0 adoptan; sombra sola: 7, 0 adoptan. Casi en blanco (el defecto lee < 20 alfanuméricos): 12 páginas, 10 disparan, 5 adoptan; el extra medio es 19 s y la lectura pasa de 24 a 254 alfanuméricos. No se pudo comprobar (contenido real, no se inspecciona) si esos 254 son texto tenue real o ruido leído con confianza; el autor midió falsos positivos solo en 7 páginas sintéticas en blanco. Las páginas de solo imagen/sello no se separaron del grupo "casi en blanco".

## 2. 13 casos (privados; solo conteos)

Código del copia de trabajo, perfil `equilibrado`, rescate apagado y encendido: **10 PASA / 3 FALLA en ambos, idénticos** (coincide con el autor: sin cambio).

## 3. Datos nuevos (otro generador, semillas 95000+, páginas gt_001..gt_029 que el autor no usó)

Generador `verif_banco_nuevo.py`: curva de tono, caída de lente, sombra de mano y de pliegue, papel amarillo, tinta azul tenue, poca luz con ruido de sensor y JPEG.

| banco | n | CER sin rescate | con rescate | delta pareado IC95 |
|---|---|---|---|---|
| moderado (12 condiciones x 12 páginas) | 144 | 0.0348 | 0.0348 | 0.0000 [0.0000, 0.0000]: **nunca adopta**; dispara en 8 de 12 condiciones y cuesta 4-5x |
| duro (5 condiciones x 6 páginas) | 30 | 0.1152 | **0.0396** | **-0.0756 [-0.1197, -0.0344]** |

En el duro, por condición: mano+gamma 0.181 a 0.041; amarillo tenue con pliegue 0.288 a 0.079; azul de rango 8 0.060 a 0.031; gamma extremo y luz extrema sin cambio (0.021, 0.027). Ninguna condición empeora. La ganancia es real y fuera de muestra, pero está en páginas donde el defecto ya falla; donde lee bien (CER 0.02-0.04), el rescate solo cuesta.

## 4. Coordenadas

En 15 páginas duras del banco (11 con receta adoptada) frente a la misma página limpia: ancho/alto de la página, `Transformacion` y tamaño del PDF buscable idénticos a la referencia; el bbox de página del hOCR coincide con el de la imagen corregida; IoU mediano de líneas 0.83-0.98; las palabras del PDF buscable caen a 0.02-0.05 alturas de caja de la referencia (extraviadas > 1 altura: 0-5 de 59-245). La sustitución por `transf_geom` es correcta. **Sin probar**: orientación 180, imágenes con inclinación, pliegues, escalada, nivel 2 ganador y el tope `RESCATE_TIEMPO_MAX_S` (el banco sintético es recto). Por lectura del código, la receta adoptada reemplaza `corregida` y la escalada/pliegue operan sobre ella.

## 5. Decisión

Costo 1.84x > 1.10x. Compuerta probada (`compuerta C/O/T`: rescatar solo si contraste < 100, oscura o tinta tenue; sin sombra sola ni confianza baja sola): costo real 1.84x a 1.33x, 0 páginas reales cambian de texto, pero en el banco duro el CER vuelve a 0.1094 (delta contra apagado -0.0059 [-0.0196, 0.0000]): pierde casi toda la ganancia, porque la ganancia está en la sombra. `prop_conf_baja` y la magnitud de `sombra` no separan los casos que ganan de los que no (en el moderado, 39 disparos por sombra sin ganancia; en el duro, 11 de 12 ganan). Propuesta: dejar el rescate en opt-in (`LEGERE_FOTOMETRIA_RESCATE=1`) hasta medir una compuerta con otro discriminante (p. ej. confianza media baja o pocas líneas leídas frente al tamaño de la página) o un presupuesto de 2 recetas para disparos por sombra/confianza; las páginas en blanco ya salen a las 2 lecturas. No se cambió el código del núcleo: es decisión del equipo.

## Reproducir

```
verif_costo_real.py --codigo <raiz> --raiz <corpus> --salida c.jsonl --n 150 --semilla 95001   ->  verif_resumen_costo.py c.jsonl
verif_banco_nuevo.py --salida <dir> [--duras --paginas 6]  ->  medir_banco.py (con/sin LEGERE_FOTOMETRIA_RESCATE=0)  ->  puntuar.py
verif_casos13.py <raiz> equilibrado        verif_coordenadas.py --codigo <raiz> --banco b.json --limpias l.json --salida r.json
```

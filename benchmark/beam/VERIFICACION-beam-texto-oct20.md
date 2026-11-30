# Verificación independiente de `LEGERE_BEAM=texto` (20-oct-2026)

Piezas: 13 casos, sintético nuevo, corpus real y modos de fallo.
**Veredicto: CONFIRMADO CON REPAROS.** Verificado sobre una copia aislada del código (modelos por `LEGERE_MODELOS`).

## 1. 13 casos
| configuración | pasan |
|---|---|
| plano (sin dominio) | 10/13 |
| `dominio="es-legal"` sin `beam=texto` | 10/13 |
| `dominio="es-legal"` + `LEGERE_BEAM=texto` | **12/13** (pasan c04b y c04d; sigue fallando c04e) |

Reproducido. Reparo: los dos casos ganados son una sola palabra de vocabulario legal que el LM conoce; el beneficio
exige `dominio=`/LM.

## 2. Datos nuevos con verdad conocida (semillas 80000+)
Generador propio `benchmark/beam/verificar_beam.py` (PIL, fuentes y degradación distintas de los generadores
anteriores, texto inventado): 240 páginas, 40 por categoría, perfil `equilibrado`. CER medio por página, diferencia
pareada con IC95 (bootstrap 2000). Negativo = `texto` mejora.

| categoría | texto menos dominio | texto menos plano | palabras: arregla / rompe (texto vs dominio) |
|---|---|---|---|
| todas | -0.0015 [-0.0021, -0.0009] sig. | -0.0020 [-0.0025, -0.0016] sig. | 503 / 31 |
| común | -0.0009 sig. | -0.0009 n.s. | 63 / 2 |
| nombres propios | -0.0013 n.s. | -0.0029 sig. | 134 / 5 |
| siglas | -0.0015 sig. | -0.0013 sig. | 76 / **11** |
| palabras raras (fuera de vocabulario) | -0.0001 n.s. | -0.0015 sig. | 87 / 9 |
| palabra partida con guion | -0.0026 sig. | -0.0029 sig. | 76 / 4 |
| MAYÚSCULAS | -0.0027 sig. | -0.0027 sig. | 67 / 0 |

No se encontró ninguna categoría donde empeore el CER. Donde más «rompe» es en siglas (11 palabras, 13 % de sus
cambios) y en raras (9). Reparo importante: el generador usa ~100 palabras legales y ~20 nombres repetidos, justo el
terreno del LM; la ganancia en nombres propios está inflada y no vale para léxico realmente nuevo.

Costo (con carga, 240 páginas incluida la carga de modelos, no publicable): plano 1.58, dominio 2.23, texto 2.54
s/pág (texto +0.31 s/pág, +14 % sobre dominio). RAM pico: 1.01 / 1.08 / 1.08 GB; en los 13 casos 0.82 / 0.89 GB.

## 3. Corpus real (solo lectura; 78 páginas de 28 PDF y 5 imágenes, 4 páginas por PDF; solo conteos)
- 6384 líneas, 0 páginas caídas por `texto` (2 PDF cifrados dan `PdfCifradoError` igual en todas las configuraciones).
- Contra dominio con beam apagado: `texto` cambia 35 de 78 páginas; ~134 líneas se sustituyen 1 a 1 (125 con una sola
  letra, 8 con dos, 1 con cinco), es decir ~2 % de las líneas. De esos cambios: 104 son letra distinta, 25 solo tilde,
  5 solo mayúscula/minúscula. 4 pares cambian de longitud y 64 bloques de 128 líneas se reordenan o se fusionan
  (efecto en cascada: la confianza cambia y cambia el re-OCR).
- Ninguna página pierde más de 3 caracteres en total contra dominio (diferencia neta +46 caracteres); contra plano 2
  páginas pierden más de 3.
- 1 par viola la guarda (5 letras): viene del cascado de re-OCR, no de la decodificación beam en sí.
- Sin verdad no se puede decir si esos ~134 cambios mejoran: queda pendiente una anotación a mano de una muestra.
- Peso: pico 1.62 GB en las tres configuraciones.

## 4. Modos de fallo (`LEGERE_BEAM=texto`)
| situación | resultado |
|---|---|
| sin `pyctcdecode` | **ANTES: `ImportError` en cada página (rompía)**. Ahora greedy con un aviso (arreglado, test) |
| sin `kenlm` | aviso, decodifica sin LM, sigue |
| LM corrupto | aviso, decodifica sin LM, sigue |
| `LEGERE_LM=0` / sin dominio / hotwords vacías | corre sin LM, sin errores |
| `lm_ruta=` inexistente | `FileNotFoundError` al construir (por diseño: una ruta pedida no se degrada en silencio) |

## 5. Reparos y recomendación
1. Seguir opt-in (con `dominio=`): la ganancia en datos nuevos es real pero pequeña (-0.0015 de CER) y medida en
   léxico cercano al LM.
2. Con LM, `texto` no es superconjunto de `dudosas`: su guarda de sustitución puntual también revierte cambios
   grandes que `dudosas` aceptaba.
3. Siglas y palabras raras son donde más aciertos se pierden; vigilar en corpus legal real con verdad.
4. Corregido: beam pedido sin `pyctcdecode` ya no rompe.

## Reproducir
```
python benchmark/beam/verificar_beam.py generar DIR
python benchmark/beam/verificar_beam.py correr DIR s_dominio.json --config dominio   # plano | dominio | texto
python benchmark/beam/verificar_beam.py comparar DIR s_dominio.json s_texto.json
```

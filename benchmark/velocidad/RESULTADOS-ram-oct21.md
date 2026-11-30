# Subida de RAM pico de Legere desde el 18-oct - 21-oct-2026

Se examinaron seis hipótesis. Tiempos CON CARGA (máquina compartida: dos corridas idénticas difieren hasta 1.7x página a página), por eso el costo se acota con la fracción de tiempo que ocupa el modelo implicado.
Banco: 20 págs de la muestra de velocidad (`correr_recursos.py --modo estable`), perfil `equilibrado`, 8 hilos, pico = working set del proceso. Paquete anterior contra el actual; mismo ORT 1.31 y OpenVINO 2026.4.1.

## Causa única: PP-DocLayoutV3 (orden de lectura por red, modo `auto`)
Desde el 18-oct `LEGERE_ORDEN=auto` abre el modelo `pp_doclayoutv3` (131 MB) en las páginas con columnas sospechosas (12 de 172 en GT; páginas ~6-10 de la muestra). Se ve en la lista de sesiones: ORT viejo 4 sesiones (doc_ori, det, textline_ori, rec) frente a 5 con una de 130 MB que aparece en mitad de la corrida (`ram_descomponer.py`).

| celda (pico MB, sonda / arnés) | viejo 18-oct | HEAD | HEAD `LEGERE_ORDEN=heuristica` | explicado |
|---|---|---|---|---|
| ORT | 581 / 490 | 826 / 700-790 | 583 / ~490 | +245 de +245 = **100 %** |
| OpenVINO | 1748 / 1540-1580 | 2786 / 2477-2570 | 1836 / 1619-1668 | +950 de +1038 = **92 %**; el resto (+88) es `det_v6_tiny` frente a `det_mobile` (con `LEGERE_DET_MODELO=det_mobile` baja a 1742-1758: 100 % explicado) |

Hipótesis descartadas con dato (pico, sonda): OV caché de compilados `LEGERE_OV_CACHE=0` 1872 contra 1836 (sin efecto: los bytes del blob no quedan vivos); `LEGERE_OV_POOL=1` 2836 contra 2786 (nada); `LEGERE_ARENA_REC=0` en ORT: 0 MB una vez quitado el V3 (581 contra 583); caché firmada de grafos ORT: 0 (idem); modelos extra por defecto (giro, idioma, blanco): ninguna sesión nueva salvo V3; acumulación por página: RSS 111 -> 123 MB de la pág 1 a la 60, igual que el paquete viejo (117 -> 124).
Por qué pesa: ORT retiene 144 MB (pesos) y suma ~490 MB de activaciones solo durante la inferencia a 800x800 (tensores de hasta 54 MB; el backbone hace Concat grandes); OpenVINO retiene ~950 MB (activaciones de su ejecutor + hilos).

## Arreglo adoptado POR DEFECTO (OpenVINO): V3 siempre en ORT
`_SOLO_ORT` de `motores/sesiones.py` ahora incluye `doclayoutv3` (el mecanismo `LEGERE_OV_SOLO_ORT` ya existía; se vuelve fijo). Mediciones:
- RAM OV (arnés 20 págs, 2 corridas): 2477/2570 -> 1798/1821 MB (**-710**). GT 172 completo: 3630/3600 -> 2911/2853 MB (**-720**).
- Texto: idéntico en las 20 págs y en las 172 de GT (0 diferencias, 2 iteraciones).
- Tiempo: V3 en ORT 0.33-0.35 s/inferencia contra 0.32-0.45 s en OV (12 inferencias en 172 págs = ~4-5 s de ~200, 2 %); microbanco 0.34-0.36 (ORT) contra 0.44 (OV). Creación única de la sesión: 1.0 s (ORT) contra 0.65 s (OV): +0.35 s una vez por proceso y solo si alguna página dispara el V3. Tiempo total GT con carga: razón 1.02 y 1.13 en dos iteraciones intercaladas, ruido de carga (identico `antes2/antes1` página a página 0.63-1.69); la cota física es <= +1 % en GT. Veredicto de tiempo: dentro de 1.02 en trabajos largos; en trabajos de <30 págs el +0.35 s único puede rozar 1.01-1.02.
- Resultado final OV: 1800 MB (+260 sobre el 18-oct, de los cuales ~250 son el V3 en ORT y ~90 el cambio de detector).

## Opciones medidas que NO entran por defecto
| opción | efecto | costo | veredicto |
|---|---|---|---|
| `LEGERE_OV_LIBERAR=run` (ya existía) | OV: 2477/2570 -> 1703/1697 (-830) sin V3 en ORT; texto idéntico | +0-9 % (ovram2) | opt-in, número para el equipo |
| `LEGERE_OV_LIBERAR=run:doclayoutv3` | -350 | - | superado por mover el V3 a ORT |
| `enable_mem_pattern=False` en el V3 (ORT) | pico del V3 735 -> 657 MB (-80) | V3 0.56 -> 0.82 s (+45 %) | refutado como defecto; sirve de opción si el equipo prioriza RAM de ORT |
| nivel de optimización EXTENDED/BASIC, 1/4 hilos, sin prepack | 0 MB (710 +-20) | - | sin efecto |
| arena ON en el V3 | pico 1109 MB | - | peor |
| `LEGERE_ORDEN=heuristica` | quita el 100 % del salto de ORT | pierde la ganancia de Omni (ED 0.37 -> 0.22) | el equipo decide; no se cambia |

Lo que queda en ORT (+245 MB pico, solo en páginas con columnas) es inherente al tamaño de activaciones del modelo: bajarlo exige otro grafo (otro modelo de layout, troceo del backbone) o planificación de vida de tensores dentro del motor.

## Reproducir
`COMPARATIVA_ENV="LEGERE_ORDEN=heuristica" python benchmark/velocidad/ram_descomponer.py PAQUETE ort|openvino 20 TRABAJO.json` (sesiones y pico); celdas del arnés con interruptores: `COMPARATIVA_ENV="K=V;K2=V2"` más `COMPARATIVA_REUSAR=1` en `correr_recursos.py` (el runner `correr_legere_trabajo.py` también lo lee). Texto GT: `preparar_muestra.py --paso 1 --max 172`.

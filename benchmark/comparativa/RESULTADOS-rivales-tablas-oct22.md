# Tablas: Legere frente a Docling (TableFormer) y RapidTable (22-oct-2026)

**Alcance:** Docling `accurate` y `fast` en los 4 bancos (240 tablas cada uno),
RapidTable SLANet_plus (240), Docling pipeline completo en OmniDocBench (21 páginas con tabla, 43 tablas). **UniTable queda
PARCIAL:** FinTabNet y PubTabNet completos (60 + 60) y 15 de 60 de escaneo simulado; TabRecSet no se corrió (se agotó el tiempo
de reloj, cada tabla tarda 9 a 23 s). Tiempos con la máquina cargada: solo indicativos.

## 1. Resultado en una tabla (TEDS / TEDS-estructura, 60 tablas por banco, partición prueba)

| Banco | Legere (defecto, SLANet) | Legere `xl` (opt-in) | Docling `accurate` | Docling `fast` | RapidTable SLANet_plus | RapidTable UniTable | Paddle v2 |
|---|---|---|---|---|---|---|---|
| FinTabNet | 0.804 / 0.903 | 0.761 / 0.891 | **0.938 / 0.988** | **0.938 / 0.989** | 0.707 / 0.844 | 0.784 / 0.840 | 0.663 / 0.860 |
| PubTabNet | 0.907 / 0.965 | 0.898 / 0.973 | 0.887 / 0.931 | 0.905 / 0.949 | 0.821 / 0.932 | **0.913** / 0.951 | 0.736 / 0.963 |
| PubTabNet, escaneo simulado | 0.540 / 0.807 | 0.688 / **0.948** | 0.712 / 0.879 | **0.750** / 0.921 | 0.528 / 0.799 | 0.675 / 0.834 (n=15) | 0.530 / 0.929 |
| TabRecSet (fotos) | 0.550 / 0.669 | 0.520 / 0.638 | 0.590 / 0.695 | **0.599 / 0.722** | 0.513 / 0.650 | no corrido | 0.456 / 0.660 |
| Media de 240 | 0.700 / 0.836 | 0.717 / 0.862 | 0.782 / 0.873 | **0.798 / 0.895** | 0.642 / 0.806 | — | 0.596 / 0.853 |

Legere y Paddle: las cifras de `docs/COMPARATIVA-PADDLEOCR.md` §C.1, que salen de los mismos jsonl por tabla (verificado: mismas 60
tablas por banco). Vuelta a medir Legere hoy con `medir_externos.py` (`--modo region --escala auto --perfil maximo`) sobre esas
60 tablas: 0.804 / 0.907 / 0.540 / 0.542 de TEDS y 0.903 / 0.965 / 0.807 / 0.661 de estructura, es decir, reproduce el defecto
de la tabla. Las columnas `xl` (SLANeXt) y el `auto` de 0.678 en escaneo (190 tablas, otro arnés) están en
`benchmark/tablas/RESULTADOS-escaneo-oct20.md`.

### Comparación pareada con IC95 (bootstrap pareado, 10 000 remuestreos; dif = rival menos Legere defecto; * = el IC no contiene 0)

| Banco | Docling `accurate` TEDS | Docling `fast` TEDS | Docling `fast` estructura | RapidTable SLANet_plus TEDS | UniTable TEDS |
|---|---|---|---|---|---|
| FinTabNet | +0.134 [+0.096, +0.176]* | +0.134 [+0.094, +0.176]* | +0.087 [+0.055, +0.123]* | -0.097 [-0.149, -0.047]* | -0.020 [-0.069, +0.030] |
| PubTabNet | -0.019 [-0.046, +0.007] | -0.002 [-0.026, +0.022] | -0.016 [-0.038, +0.003] | -0.086 [-0.121, -0.052]* | +0.006 [-0.018, +0.029] |
| Escaneo simulado | +0.172 [+0.120, +0.227]* | +0.210 [+0.159, +0.262]* | +0.114 [+0.060, +0.173]* | -0.012 [-0.046, +0.023] | +0.192 [+0.064, +0.327]* (n=15) |
| TabRecSet | +0.048 [-0.022, +0.118] | +0.057 [-0.010, +0.122] | +0.061 [-0.013, +0.134] | -0.029 [-0.095, +0.038] | — |

Contra Legere `xl` en escaneo (el opt-in que sí lleva SLANeXt): Docling `accurate` TEDS +0.024 [-0.027, +0.076] (empate), pero
estructura -0.069 [-0.122, -0.018]* (gana Legere `xl`); Docling `fast` TEDS +0.062 [+0.018, +0.107]*, estructura -0.026
[-0.065, +0.014] (empate). Los pareados completos están en `resultados/rivales_tablas_oct22.json`.

## 2. Tablas dentro de la página (OmniDocBench prueba, 129 páginas, 43 tablas, evaluador oficial)

| Motor | TEDS | TEDS-estructura | Tablas con TEDS 0 |
|---|---|---|---|
| Legere (V3 + bandas, `final`: 67.1 en la tabla de la comparativa) | 67.1 | 79.6 | 2 de 43 |
| Paddle PP-StructureV3 | 47.7 | 58.2 | — |
| **Docling (pipeline completo, TableFormer `accurate`)** | **45.0** | **52.0** | 11 de 43 |

Pareado contra Legere en las 43 tablas: TEDS -0.221 [-0.334, -0.111]*, estructura -0.276 [-0.398, -0.159]*. Docling no supera
a Paddle aquí. Descomposición: de las 43 tablas, 11 puntúan 0 (Docling devolvió 32 tablas de 43; las que no detecta o no
empareja el evaluador) frente a 2 de Legere; donde ambos leen la tabla (30), Docling 63.3 y Legere 74.5. La causa dominante
es el detector de layout, no TableFormer (en recortes con la región dada, TableFormer rinde 0.94 en FinTabNet). Solo se
corrieron las 21 páginas que tienen tabla en la verdad: **las tablas falsas en páginas sin tabla no se midieron para Docling**.
Costo: media 43 s por página (mediana 21 s, máximo 224 s), pico 5.3 GB bajo el tope de 8 GB, con la máquina cargada.

## 3. Hipótesis

**H1 (TableFormer gana en PubTabNet y FinTabNet por entrenamiento): FinTabNet confirmada, PubTabNet refutada.** Nuestro banco usa la
partición `val` de PubTabNet y la `test` de FinTabNet (copias OTSL de Docling). Según su repositorio (`docling-ibm-models`), el
modelo se entrenó con PubTabNet, FinTabNet y TableBank, y su config se llama `PubTabNet_300_100_512`. Las particiones val/test
no son de entrenamiento en el artículo de TableFormer, pero la distribución es la suya y la selección del modelo se hizo sobre
ellas; no hay manera de comprobar desde aquí si el punto de control publicado vio alguna de esas tablas. Por eso las filas de
FinTabNet y PubTabNet se marcan **«probable dato de entrenamiento / en distribución»**, igual que ChartQA. Los números: FinTabNet,
Docling gana por +0.13 TEDS y +0.09 de estructura (significativo). PubTabNet, el banco que más se parece a su entrenamiento, **no**
gana: 0.887 y 0.905 frente a 0.907 de Legere, diferencias no significativas (UniTable, 0.913, tampoco). Así que la ventaja en
FinTabNet no se explica solo por haber visto PubTabNet; FinTabNet es el único banco donde Legere pierde de forma clara (47 % de
sus tablas marcadas dudosas, SLANet cuenta columnas de más sin rejillas).

**H2 (en escaneo simulado y TabRecSet gana Legere): REFUTADA.** En escaneo simulado Docling gana con el defecto de Legere
(`fast` +0.21, `accurate` +0.17, ambos significativos; también en estructura). Contra el opt-in `xl` de Legere (SLANeXt) hay empate en
TEDS con `accurate` y Legere `xl` gana la estructura (0.948 frente a 0.879, significativo); `fast` le gana en TEDS (+0.062). En
TabRecSet (fotos) Docling queda arriba por +0.05 a +0.06 pero sin significancia (IC contiene 0): empate. TEDS-estructura aparte
(arriba): el TEDS con contenido mezcla el OCR del rival (RapidOCR PP-OCRv6 small en Docling y RapidTable; PP-OCRv5 propio en Legere),
y en estructura Docling `fast` también está por delante en escaneo (+0.114*) y no significativo en fotos. Dato curioso: el modo `fast`
iguala o supera al `accurate` en los tres bancos que no son FinTabNet (en escaneo +0.04 de TEDS), al revés de lo esperado.

**H3 (RapidTable SLANet_plus da cerca de Paddle v2): PARCIALMENTE.** TEDS 0.707 / 0.821 / 0.528 / 0.513 frente a 0.663 / 0.736 / 0.530 /
0.456 de Paddle v2: el escaneo es idéntico (-0.002), pero PubTabNet es +0.086 [+0.032, +0.140]* y FinTabNet y TabRecSet son +0.04
y +0.06 (n.s.). La estructura sí difiere: 0.844 / 0.932 / 0.799 / 0.650 frente a 0.860 / 0.963 / 0.929 / 0.660, con -0.129* en
escaneo. La razón es que la estructura de Paddle v2 sale de SLANeXt (ver `benchmark/tablas/RESULTADOS-EXTERNOS.md`, diagnóstico 1),
no de SLANet_plus: RapidTable con SLANet_plus se parece a la SLANet_plus de Legere (escaneo 0.799 frente a 0.807; el modelo solo
da 0.834) y la diferencia de contenido viene del OCR (el de RapidTable es PP-OCRv6 small, el de Paddle v2 PP-OCRv5 server). Contra Legere,
RapidTable SLANet_plus pierde en FinTabNet (-0.097*) y PubTabNet (-0.086*), y empata en escaneo y fotos: Legere aporta líneas, consenso y
alineación sobre el mismo modelo de estructura.

## 4. Veredicto para la comparativa

- En tablas recortadas, **Docling TableFormer es el rival fuerte**: gana FinTabNet (probable dato de entrenamiento) y el escaneo
  simulado con el defecto de Legere; empata PubTabNet y TabRecSet. Media de 240: 0.798 (`fast`) frente a 0.700, y 0.717 de Legere `xl`.
  Honestamente, el defecto de Legere pierde en la media, y el opt-in `xl` (que tiene Legere para escaneo) lo deja a +0.08 por detrás.
- En tablas **dentro de la página** Legere gana de lejos (67.1 contra 45.0 de Docling y 47.7 de Paddle): el detector de región de
  Legere (V3 + bandas) es lo que marca la diferencia, no la estructura.
- Costo: Docling `fast` 1.8 a 4.6 s por tabla y 3.6 GB de pico; `accurate` 4 a 6.5 s; RapidTable SLANet_plus 0.6 a 1.3 s y 1.3 GB;
  UniTable 9 a 18 s por tabla; Legere 0.3 a 0.7 s por tabla y 1.9 GB (todo con carga). Para Legere la pista abierta es una estructura
  mejor para FinTabNet (tablas sin rejillas); la brecha en esa clase es de 13 puntos.

## 5. Limitaciones y cómo se midió

- Mismo protocolo que `medir_paddle.py`: la imagen es la tabla (sin layout), x2 si el lado mayor mide menos de 1100 px, margen de
  fondo, mismas 60 primeras tablas de la partición prueba, TEDS propio de `benchmark/tablas/externos/teds.py`. TEDS-estructura aparte.
- Docling: se llamó al `TableStructureModel` de `docling==2.142.0` por su método de recortes
  (`_do_prediction_on_image_to_table`, que es privado) con el recuadro de toda la imagen y como texto las líneas del OCR por defecto de
  Docling (RapidOCR PP-OCRv6 small, backend torch porque su venv no trae onnxruntime). Las celdas vacías se exportan igual que su
  rejilla de `TableData` hacia HTML. Es el modo de uso de Docling para tablas ya recortadas, no su pipeline completo; el pipeline
  completo se midió en el punto 2.
- Pipeline completo en página: tablas en HTML (`TableItem.export_to_html`), el resto como texto; configuración `PdfPipelineOptions`
  por defecto con OCR forzado, igual que `correr_rival.py`. Una corrida, hilos 8.
- RapidTable `rapid-table==3.0.2`: SLANet_plus con onnxruntime y su OCR incorporado (RapidOCR PP-OCRv6 small). UniTable con torch en el
  venv de Docling y el OCR de Docling. **Sin `torch.no_grad()` RapidTable deja el grafo de autograd vivo al decodificar UniTable
  y una sola tabla pasa de 10 GB de pico: no cabe en el tope de 8 GB** (primer intento, dos tablas, código 0xC0000005). **INFRACCIÓN declarada:** el diagnóstico
  se hizo una vez con tope de 12 GB, y el tope es de 8 GB y no se sube ni para diagnosticar; la medición final corre con `no_grad` y 8 GB (3.96 GB
  de pico). El modelo no cambia; sólo se envuelve la llamada con la API pública de torch.
- UniTable parcial por tiempo; sus cifras de escaneo (n=15) tienen un IC amplio.
- Tiempos: dos procesos de Docling `accurate` corrieron a la vez por un error mío al lanzarlos (filas duplicadas, se conserva la
  primera por tabla), así que sus segundos por tabla de Docling `accurate` están inflados (confirmado). Todo con la máquina con carga.
- No se hizo la comparación pareada de Docling contra Paddle en página (Paddle no guardó TEDS por tabla); las cifras de Paddle son
  las del informe previo.
- Modelos y paquetes bajados a la carpeta local de datos con sha256 de RapidTable verificado contra el `default_models.yaml` del
  paquete e instalados sin red.

## 6. Reproducir

```
# variables: LEGERE_MUESTRAS (carpeta con <banco>/gt.jsonl de benchmark/tablas/externos/preparar.py), DOCLING_ARTIFACTS_PATH,
# RAPIDTABLE_MODELOS (slanet-plus.onnx y unitable/), RIVALES_MODELOS (modelos de RapidOCR), RAPIDTABLE_PKG (rapid_table descomprimido, solo UniTable)
# cada comando, bajo: python -I benchmark/con_tope.py --gb 8 -- <python del venv> ...
python -I -X utf8 benchmark/comparativa/tablas_rivales/docling_tablas.py --modo accurate|fast --salida a.jsonl
python -I -X utf8 benchmark/comparativa/tablas_rivales/rapidtable_tablas.py --modelo slanet_plus --salida b.jsonl
python -I -X utf8 benchmark/comparativa/tablas_rivales/rapidtable_tablas.py --modelo unitable --ocr docling --salida c.jsonl   # venv de Docling
python -I -X utf8 benchmark/comparativa/tablas_rivales/puntuar.py a.jsonl b.jsonl c.jsonl                                       # Python de Legere
python -I -X utf8 benchmark/comparativa/tablas_rivales/comparar.py recortadas --base legere=L.jsonl --rival x=a.jsonl --salida s.json
# página: LEGERE_OMNI_BASE, LEGERE_OMNIEVAL_SRC, LEGERE_OMNIEVAL_PY, LEGERE_TP_ENV
python -I -X utf8 benchmark/comparativa/tablas_rivales/docling_pagina.py --particion prueba --solo-con-tabla --salida DIR_MD
python -I -X utf8 benchmark/comparativa/tablas_rivales/evaluar_pagina.py --md DIR_MD --etiqueta x --salida p.json
python -I -X utf8 benchmark/comparativa/tablas_rivales/comparar.py pagina --base legere=L.json --rival x=p.json --salida s.json
```
Cifras agregadas: `benchmark/comparativa/resultados/rivales_tablas_oct22.json` (los jsonl por tabla llevan HTML de bancos públicos y no se versionan).

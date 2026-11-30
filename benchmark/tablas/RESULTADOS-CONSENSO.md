# Tablas — geometría nativa + consenso de dos motores + aritmética (ago 2026)

**Qué se atacó**: la queja medida de los consumidores LLM («el extractor no sabe qué
columnas van con cuáles») y los tres fallos nombrados del corpus de pliegos de contratación pública:
celdas corruptas con confianza alta, sub-tabla tomada por el total, y presupuesto
multi-lote (un grupo extraído en vez del total del presupuesto). Todo con la tesis
del proyecto: cambios validados con números, núcleo agnóstico de dominio.

## Las tres piezas

1. **Geometría nativa** — una página de PDF nativo salía SIN geometría
   (`caja=(0,0,0,0)`, `palabras=[]`): sin mapa, sin campos, sin tablas. Ahora la
   ingesta extrae las cajas de carácter de pdfium (mismo recorrido de chars que la
   capa de texto → texto idéntico; paridad del recorte de `get_text_bounded` por
   origen de carácter — el texto fuera de página es invisible y sería canal de
   inyección oculta), agrupa palabras/líneas y aplica `/Rotate` (fórmulas fijadas
   por tests 0/90/180/270). Con cajas reales, las nativas ganan mapa espacial,
   capa relacional, hOCR/ALTO con geometría y extracción de tablas.
2. **Consenso de dos motores** — SLANet (aprendido) y el motor de líneas reales
   (geométrico) corren sobre la misma imagen y se combinan: acuerdo en dims (±1) →
   gana la versión anclada a las líneas (`consenso="ambos"`); tabla que el layout
   no vio (competencia de clases `table` vs `image` en la misma caja) → rescatada
   solo si su calidad interna la respalda (cobertura lógica + llenado — las
   rejillas-monstruo de subrayados/firmas mueren aquí); un motor con calidad <0.2
   NO es segunda opinión; discrepancia real → `dudosa=True` honesta con motivo.
   Una rejilla cuya primera fila es numérica se trata como tabla SIN encabezados
   (`col_N`): declarar los datos como encabezado escondía el primer registro y
   rompía las sumas. `LEGERE_TABLAS_CONSENSO=0` = camino SLANet clásico.
3. **Aritmética de totales** — qué celda es un total se PRUEBA con suma, no se
   adivina por la palabra «TOTAL» (cero dominio en el núcleo): relaciones
   intra-columna (`verificacion["aritmetica"]`) y ENTRE tablas del documento
   (`verificacion["aritmetica_doc"]`, cableado en `analizar`). Parseo de montos es-CO
   y anglosajón; guarda de significancia (valor ≥ 1000 o ≥ 3 sumandos) medida:
   sin ella una tabla de puntajes 0/3/6/10 fabricaba «6 = 2 + 4» y una de menús
   explotaba en 66 relaciones espurias.

## Números (todas las corridas del 2026-08-17, esta máquina)

| Medición | Antes (SLANet solo) | Ahora (consenso) |
|---|---|---|
| cell-F1 sintético (12 tablas, semilla 42) | 0.989 | **0.9892 (idéntico)** |
| Corpus real escaneado (17 págs con tablas) | 29 tablas, 17 dudosas (59 %) | **37 tablas (+8 rescatadas), 8 dudosas (22 %)** |
| Pliegos de contratación pública (65 docs, 780 págs, 12 primeras c/u) | — (nativas sin tablas) | **386 tablas, 0 crashes**: 138 `ambos` + 142 `solo_lineas` + 85 `solo_slanet` + 21 `discrepancia`; 70 dudosas (18 %) |
| Aritmética en pliegos | — | 93 relaciones intra-columna + 26 entre tablas |
| Harness de validación (32 docs reales) | referencia | 30/32 ok, 0 errores; nativas byte-idénticas salvo **+1 línea en 1 doc** (bounded pegaba `Fechacompromiso`; el recorrido respeta los saltos de pdfium — texto MEJOR) |
| Velocidad nativas (12 págs con tablas) | — | 1.4–5.5 s/doc (perfil auto) |

- Las 142 `solo_lineas` son tablas que el camino SLANet-solo perdía o descartaba
  (37 % del total): la mayor parte del valor nuevo. Las 21 `discrepancia` (5 %)
  son la honestidad del sistema: dos motores vieron rejillas distintas.
- El **caso multi-lote queda resuelto e2e** (un pliego público de obra
  con varios lotes): la tabla de grupos (pag 5 visual,
  que el layout NO detectaba — `table` 0.26 vs `image` 0.58) se rescata con sus
  3 registros completos y la aritmética emite la relación probada
  `total del certificado presupuestal (pag 7) = Σ(col_4 de los 3 grupos, pag 5)` en
  `verificacion["aritmetica_doc"]`. El juez LLM recibe el total demostrado.
- otro pliego público (celdas corruptas con `find_tables` de fitz): las tablas
  de puntaje salen perfectas (`ambos`, conf 1.00, pareo años→puntaje exacto) y los
  pies de página ruidosos salen `dudosa` honesta — lo contrario del fallo original
  (corrupto con apariencia de alta confianza).
- Costo conocido y aceptado: 1 página del corpus real antes limpia ahora sale
  `discrepancia` (una rejilla de subrayados rozó el umbral de opinión 0.2). El
  contenido emitido sigue siendo el de SLANet; solo se marca la duda.

## Contratos y kill-switches

- `LEGERE_TABLAS_CONSENSO=0` → SLANet clásico puro (verificación geométrica de
  siempre). El e2e sintético de la suite fija AMBOS caminos.
- `analizar(tablas=True)` en nativas SIN los modelos opcionales degrada en
  silencio (contrato clásico); escaneadas sin modelos siguen fallando claro.
- La serialización semántica (`estructura --json`) arrastra `verificacion`
  completa: `consenso`, `aritmetica`, `aritmetica_doc` llegan al consumidor LLM
  sin código nuevo.
- Páginas nativas sin cajas (documentos re-cargados de JSON viejo, capas sin
  geometría): comportamiento clásico intacto (texto plano en todas las vistas).

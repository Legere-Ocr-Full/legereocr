# Vistas por línea (test-time augmentation) — oct 2026

Cubre H1, H2, H3, H4 y la vista de niveles por línea. No medido: GT 172 completo (se midió 1 de cada 3 páginas, n=58), Paddle por fila y el banco CJK girado (no medidos; ver «Pendiente»).

## Método
Captura por línea (`capturar_cord.py`, `capturar_duro.py`): se toma la primera llamada del pipeline al reconocedor (imagen corregida, cajas, recortes), se empareja cada caja con su texto verdadero y se lee cada línea con 53 vistas (CTC disperso guardado). Análisis: `analizar.py` (vista sola + oráculo), `fusion_eval.py` (mejor/ROVER/promedio), `subconjunto.py` (avaricia H3), `config_eval.py` (IC95 pareado por página). A nivel de página: `pagina_nivel.py` (pipeline completo, variantes intercaladas). Bancos de línea: CORD validación (AJUSTE, 971 líneas), CORD test (PRUEBA, 942 líneas, una vez), banco duro fotométrico (GT = lectura de la página limpia). Página: SmartDoc (30), UVDoc prueba (25), CORD test (100), GT 172 (58 de 172). Con carga de la máquina: los tiempos son indicativos.

## Oráculo (mejor de K por línea con la verdad)
CORD AJUSTE: CER de línea 0.0416 → 0.0139; CORD test 0.0521 → 0.0166; duro 0.0199 → 0.0101. Solo las dudosas (<0.5) son el 1 % de las líneas y ≈11 % de los errores: la ganancia está en líneas de confianza media/alta, no en las dudosas (H4).

## H1: vistas solas (CORD AJUSTE, dif de CER vs base, IC95 pareado)
Ganan: `escalto1.1` -0.0056 [-0.0108,-0.0014]*, `escalto1.2` -0.0038 (n.s.; CORD test -0.0094*), `giro-2` -0.0034*, `sinaj` (sin ajuste a la tinta) -0.0031*, `reocr` -0.0026 (test -0.0109*). Empatan: dy/dx, gamma, suave, niveles, CLAHE. Pierden: margen de tinta 0/0.05 (+0.022/+0.010*), `escalto0.8`, `ancho1.1`, afilado (+0.006*), binarizar (+0.027*), Lanczos x2 (+0.005*). Idea de fondo: la caja del detector queda justa y el recorte más alto (texto más chico en el marco) lee mejor; el giro de ±1° y el desplazamiento no aportan solos. Duro: `escalto1.2` -0.0072, `e12_suave` -0.0070.
**Niveles por línea (pedido):** papel = percentil 90, tinta = percentil 3 estirados (`niv_linea`) y mapa continuo a lo largo de la línea (`niv_continuo`). Solas: CORD AJUSTE -0.0011 / +0.0003 (n.s.), test +0.0004 / -0.0001; duro_aj +0.0019* / +0.0007 (peor), duro_pr +0.0017 / -0.0022. Combinadas con el alto 1.2 (`e12_niv_continuo`): CORD AJUSTE -0.0049, test -0.0094*, duro -0.0056*; es decir, igual que `escalto1.2` solo. Los niveles no aportan por sí mismos en estos bancos (las sombras fuertes ya las trata el pipeline); el oráculo sí sube un poco (duro_pr 0.0107 en continuo vs 0.0129).

## H2: fusión (CORD AJUSTE, 4 vistas, compuerta por confianza base)
Umbral <0.9 (7.7 % de líneas): mejor confianza -0.0065 [-0.0117,-0.0019]*; ROVER -0.0051*; promedio de posteriores -0.0051*. Umbral <1.01 (todas): mejor -0.0094, ROVER -0.0073, promedio -0.0035 (n.s.). Con 39 vistas, ROVER y promedio empeoran frente a «mejor». Veredicto: (a) mejor confianza gana; (b) promedio refutado como mejora (los marcos temporales de recortes distintos no se alinean); (c) ROVER peor que (a).

## H3: subconjunto por avaricia (umbral 0.9, AJUSTE → PRUEBA)
Selección: `e12_niv_continuo`, `escalto1.5`, `afilado2` (la primera da casi todo). PRUEBA CORD test -0.0076 [-0.0152,-0.0016]* con una vista; con tres -0.0073. Con `e12_clahe` sola: -0.0098*. Costo de reconocimiento ≈ 1 + fracción_gateada × K (1.08x con K=1 a <0.9; 1.4x con K=5).

## H4: compuerta
Umbral <0.5 (solo dudosas) rinde -0.0033; <0.9 -0.0065; <0.95 -0.0088 con 1.9x. Las líneas de confianza media sí ganan.

## Página completa (pipeline real; r1 = `alto12_clahe`, r2 = +suave, r3 = +alto18; umbral 0.9)
| banco | n | CER base | r1 dif [IC95] | r2 | r3 | tiempo |
|---|---|---|---|---|---|---|
| SmartDoc | 30 | 0.0525 | +0.0001 [-0.0003,+0.0006] | -0.0000 | -0.0000 | 0.94-1.03x |
| UVDoc | 25 | 0.1055 | +0.0004 [+0.0000,+0.0010] | +0.0004 | +0.0003 | 0.90-0.96x |
| CORD test | 100 | 0.1760 | -0.0045 [-0.0152,+0.0026] | -0.0026 | +0.0004 | ~0.98x |
| GT 172 (1 de 3) | 58 | 0.0501 | +0.0004 [+0.0000,+0.0010]* | +0.0003 | +0.0004* | 0.91-0.99x |
Nada significativo a favor; en GT 172 hay una pérdida pequeña y significativa. Tiempos con carga, no concluyentes (≈1.0x).

## Por qué la ganancia de línea no llega a la página
La línea base de la captura es la primera lectura, ANTES del re-OCR selectivo que ya hace el pipeline (caja +15 %, Lanczos x2): la vista `reocr` iguala al mejor (CORD test -0.0109). Las vistas rescatan casi las mismas líneas que ese re-OCR, así que sobre el pipeline real el aporte marginal es ≈0 y a veces cambia lecturas buenas por otras con más confianza pero peores.

## Veredicto
- H1: parcial (alto de la caja gana; giro, desplazamiento, gamma, afilado, binarizado: no). H2: «mejor confianza» gana a ROVER y al promedio. H3: una sola vista basta. H4: la compuerta útil es <0.9, no solo dudosas. Niveles por línea: refutados como vista sola; neutros en la fusión.
- Integración: NO por defecto (sin mejora significativa en página y pérdida significativa en GT 172). Queda opt-in `LEGERE_VISTAS` (`legereocr/motores/vistas.py`, documentado en `docs/CONFIGURACION.md`).
- Techo (oráculo de línea) 0.014-0.017 frente a base 0.042-0.052: el hueco existe, pero hace falta un selector mejor que la confianza (la confianza no distingue lecturas buenas de erradas con seguridad).

## Reproducir
`LEGERE_MODELOS=... python -I -X utf8 benchmark/vistas/capturar_cord.py --parquet P --tmp T --salida S`; luego `analizar.py vista S`, `fusion_eval.py S --vistas todas`, `subconjunto.py S_AJ --prueba S_PR --umbral 0.9`, `pagina_nivel.py --banco smartdoc --salida r.jsonl --variantes "base=LEGERE_VISTAS=0;r1=LEGERE_VISTAS=1"` y `--resumir`. Siempre bajo `benchmark/con_tope.py --gb 8`.

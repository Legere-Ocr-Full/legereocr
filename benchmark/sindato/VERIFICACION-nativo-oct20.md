# Verificación independiente de la capa nativa, 20-oct-2026

Alcance: otros generadores, corpus real, seguridad; 2 defectos corregidos. Antes = versión previa a las correcciones (copia de trabajo).
Datos sintéticos con semillas 40000+ (`ver_nativo_banco.py`, `ver_nativo_fuentes.py`; medición `ver_nativo_medir.py`);
reportlab, fpdf2 y PDF a mano con pikepdf (un Tj por renglón, por palabra o TJ), español con tildes y ñ.
CER con orden / bolsa / orden (LCS), diferencias pareadas con IC95 bootstrap; negativo = mejora.

## 1. Banco de otros generadores (102 PDF: 1, 2 y 3 columnas, tablas, formularios, /Rotate, guiones)
Antes -> después: CER 0.446 -> 0.089 (d -0.357, IC [-0.420, -0.295], sig.); orden 0.387 -> 0.064; bolsa 0.0127 -> 0.0116 (n.s.).
Efecto de cada cambio (variable o parche que lo apaga; después contra sin-el-cambio):
- (b) /Rotate: CER -0.101 [-0.153, -0.056] sig. (90/270 de lado y 180: de ~0.55 a ~0.01). Pie por matriz: sin cambio.
- (c) desguionado: bolsa -0.058 [-0.068, -0.048] sig.; sin él las mitades «xxx-» «yyy» quedan sueltas (bolsa 0.070 vs 0.012).
  Guion real («ex-ministro», «teórico-práctico») a mitad de renglón: no se une; roto en fin de renglón: se une sin guion
  (inevitable: pdfium ya lo marca igual; CER 0.0006).
- (d) columnas: con calle clara el XY-cut ya acierta tras (c); aporta en columnas desfasadas (CER 0.0178 -> 0.0005, sig.).
  DEFECTO: tabla de 2 columnas con celdas de 5-9 palabras se leía columna a columna: CER 0.253 -> 0.668 (+0.415, sig.).
- (a) fuentes: ver 2.
Residual no atribuible al cambio: en hojas /Rotate 90 con guiones pdfium mismo emite palabras mezcladas («ingpresupuesto»);
bolsa r90 0.166 -> 0.164 (igual que antes).

## 2. Fuentes sin Unicode (63 PDF)
Type0 Identity con CID=GID y palabras colocadas sin glifo de espacio (Word y similares): antes CER 0.97 de texto falso
plausible; ahora OCR (confirmado). Type3 sin /ToUnicode (nombres uniXXXX o g1..): antes 0.90, ahora OCR. Con /ToUnicode
bueno, Helvetica con Type3 de viñetas, Type3 sin uso o escondido en un formulario, TTF reportlab/fpdf2 con ToUnicode:
siguen en capa nativa (sin falsos positivos). Con control de caracteres (sin /ToUnicode) el código viejo ya mandaba a OCR.
HUECO: `/ToUnicode` presente pero vacío, basura o parcial se tomaba por fiable: CER 0.97 sin ir a OCR.

## 3. Corpus real (solo conteos): 28 PDF de corpus real A + 11 de corpus real B (muestra distinta de la del autor), 1389 págs
766 con capa nativa (623 ya iban a OCR). Cambian 59 (7.7 %), TODAS solo de orden (bolsa igual); 0 páginas nuevas a OCR;
(b) toca 1 página, (d) 1. Criterio objetivo: orden frente a OCR de la misma página (LCS), 14 páginas cambiadas al azar
(semilla 40100): 3 mejor, 0 peor, 11 igual. Sin (c) habría 24 páginas con bolsa distinta (mitades sueltas).

## 4. Seguridad
- Forzar OCR con Type3/Identity sin ToUnicode: acotado por MAX_PAGINAS (5000) y topes de píxeles; es el mismo efecto que
  una página-imagen o en blanco, no una capacidad nueva (amplificación de coste por byte, sí).
- Escaneo de fuentes: 200 000 entradas de /Font compartidas x 50 páginas (3.2 MB): 88.8 s nuevo vs 91.0 s antes; 50 000
  formularios x 30 págs: 52.9 vs 48.7 s. No lo agrega el cambio, pero la amplificación (~1.8 s/pág por 3 MB) preexiste:
  conviene acotar `list(fuentes.items())` y el bucle de XObject (el tope de 400 solo cuenta fuentes).
- `unir_pares_guion`: 8 000 pares en un renglón 0.27 s; 80 000 renglones 2.2 s; `_columnas` 60 000 palabras 0.4 s. Sin
  recursión ni coste cuadrático apreciable.

## Veredicto
(a) CONFIRMADO, con hueco corregido (ToUnicode vacío/basura -> no fiable, lectura acotada a 64 KiB; parcial sigue sin cubrir).
(b) CONFIRMADO. (c) CONFIRMADO (fija además el orden: 59 págs reales mejoran o igualan). (d) CORREGIDO: guarda de tabla
(arranques de fila coincidentes en >= 3 alturas en todas las columnas -> se lee fila a fila): tabla_celdas2 vuelve a
0.253; columnas de prosa intactas. Tests: tests/test_ingesta_nativa_fuentes_rotacion.py (+1), tests/test_orden_nativo_columnas_tabla.py (3).
Suite `-m "not slow"`: 2230 passed, 2 skipped.

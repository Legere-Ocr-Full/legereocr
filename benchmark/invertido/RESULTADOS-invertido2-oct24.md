# Regla continua, segunda vuelta (24-oct-2026)

Alcance: hipótesis H0, H1, H2, H3; la compuerta queda completa. Mediciones con la máquina cargada (solo CER y conteos).

Método: arnés de la verificación (`verif_puntuar.py`, bootstrap pareado 2000, semilla 42, inventado = CER de renglón >= 0.5 después y < 0.5 antes).
Base = `LEGERE_REGLA_CONTINUA=0`. Variantes en un solo proceso con `inv2_correr.py` (`--rapido` repite la página solo si el recorte cambia).

## Elección con páginas PARES del generador degradado (20 pág. por categoría), inventados/recuperados

| Categoría | defecto previo | H1 | H2 (con H3) | H3 | H1+H2+H3 |
|---|---|---|---|---|---|
| tachado | 5/2 | 5/2 | 3/10 (CER 1.41->1.27) | 3/10 | 3/10 |
| banda 96 dpi 8 pt | 3/8 | 2/8 | 3/8 | 3/8 | 2/8 |
| banda oscura | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| cuerpo, negrita, banda clara, reglas finas, subrayado | 0-1 / 3-8 | = | = | = | = (sin pérdida; subrayado mejora con H3: CER -0.0136 sig) |

H2 sola (primera versión) anulaba todo y dejaba el tachado idéntico a la base: el halo se medía contra filas continuas sin excluir las de tachado; corregido (solo vecinas de filas que sí se anulan). H3 es la que arregla el tachado; H2 evita perder halos de reglas; H1 arregla `fr_val_17`.
**Decisión: las tres, por defecto (kill-switch `LEGERE_REGLA_CONTINUA=0`).**

## Impares (una sola mirada, código final): inventados/recuperados, dif CER
tachado 4/15 (CER 1.26->1.23, ambos ilegibles > 1); 96 dpi 8 pt 8/11 (ns); banda oscura 0/6 sig; cuerpo 2/5 sig; negrita 1/9 sig; banda clara 1/5 sig; banda media 2/7 ns; reglas finas 0/3; subrayado 0/1. Ninguna categoría con más inventados que recuperados.

## Bancos reales (final = H1+H2+H3; pareado contra base)
XFUND latino 250: 0.0674->0.0674 ns, inv/rec 3/3. CJK 100: ns, 1/2. CORD 100: +0.0012 ns, 0/0. WildReceipt 150: ns, 1/2. SmartDoc 30: -0.0001 sig mínimo. OmniDoc 64: -0.0002, 2/3. GT 172 (`gt_cer.py`): 0.04621->0.04624 [-0.00012,+0.00023] ns, 7 imágenes cambian. Sin pérdida significativa.

## A la vista (paneles fieles, `inv2_panel.py`)
- `fr_val_17`: recorte de 2 renglones ya NO cambia respecto de la base (se lee "HAUTE-GARONNE.FR" 0.99); la versión de la 1ª vuelta leía basura. Arreglado por H1.
- `pt_val_48`: ningún recorte cambia frente a la base.
- `it_val_29` (borrosa ilegible): base recortaba a 2-10 px y leía vacío o "EaE"; final deja 14-16 px y lee "rou opnua", "uou apuet": texto inventado sobre ruido ilegible (confianza 0.55-0.68). Es la falla que queda; está en el recuento 3/3 de XFUND. "FONDO PENSIONE" y "Cod.Paese" bien.
- tachado_005 (la peor de tachado): el final conserva el renglón entero (25 px) y lee las palabras unidas por guiones ("tax-summary-section..."), contra recortes de 10 px que leían basura; legible con la raya, no inventa palabras.
- 96 dpi (peor, `banda_96_8pt_031`): mezcla de rescates y cambios; balance 8/11.
No se vio contenido perdido ni cajas corridas.

## H0 y mecánico
`_racha_mayor` vectorizada (equivalencia con la lenta en 300 filas al azar); `LEGERE_FONDO_OSCURO` opt-in (`1`); `ESTADISTICA_POLARIDAD` con `threading.Lock`. Costo del ajuste: dos Otsu más solo en renglones con fondo oscuro; no medido aparte (con carga).

## Veredictos
- Regla continua + H1+H2+H3: **por defecto** (cumple la compuerta). Salvedad: `it_val_29`.
- Fondo oscuro Word: **opt-in**.

## Reproducir
`inv2_correr.py` (variantes), `inv2_tabla.py`, `inv2_panel.py`; generador y listas con `verif_generar.py --duro` y `verif_preparar.py`. Corridas bajo `benchmark/con_tope.py --gb 8`.

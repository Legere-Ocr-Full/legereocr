# Tope de costo de la traducción (22-oct-2026)

**Alcance: glosario opt-in y tope de costo.**

## Glosario del dominio
Ya no entra solo con `dominio="es-legal"`: se pide con `glosario="dominio"` (`"domain"`). Motivo: -4.73 chrF++ [-6.20, -3.44]
en 120 pares DGT (ver `RESULTADOS.md`, punto 2).

## (a) Tope proporcional de la decodificación
`maxlen = min(510, ceil(k × tokens_fuente) + c)` con **k = 1.5, c = 20** (antes 2.0 y 10).

Banco: FLORES nuevo 150 + DGT 150 + DGT glosario 120 (los de `v2_banco.py` (no publicado)), en las dos direcciones, INT8. Se midió, por
decodificación, la hipótesis más larga del haz contra los tokens de la fuente (898 decodificaciones; fuente hasta 91 tokens):
razón máxima 1.60 (en->es) y 1.53 (es->en); sin tope habría bastado k=1.5 con c=3. Con k=1.5, c=20 la holgura mínima es de
17 pasos.

| Medida | Resultado |
|---|---|
| Salidas del banco de verificación (840) frente a k=2, c=10 | **840 idénticas byte a byte** |
| Decodificaciones que tocaron el tope | **0** de 898 |
| Banco de oraciones largas (20 grupos de 3 oraciones unidas con «;», fuente hasta 143 tokens, 40 salidas) | 40 idénticas, 0 tocaron el tope |

Un primer banco con grupos de 6 (fuente hasta ~400 tokens, k=2 c=10) ya tocaba el tope 8 veces en la base: son
«oraciones» artificiales de 6 frases sin punto, no una compuerta válida; se descartó por costo (20 min por dirección).
Limitación: con fuentes de 300+ tokens el tope sigue siendo 510 (k×n ya lo supera), así que para esos trozos solo vale el plazo.

## (b) Plazo por segmento
60 s por defecto, `LEGERE_TRADUCCION_MAX_SEG` (`0` = sin plazo), comprobado en cada paso de decodificación. Vencido:
original intacto, estado `tiempo` en `sin_traducir`; no se guarda en la caché.

Segmento de basura Unicode de 4 000 caracteres (`v4_hostil.py` (no publicado), semilla 40401), es->en, **con carga** (máquina compartida
con otros procesos; no es cifra publicable):

| | Segundos | Tokens generados | Estado |
|---|---|---|---|
| Antes (k=2, c=10, sin plazo) | 878.8 | 61 384 | `fallo_seguro` (14 trozos) |
| Después (k=1.5, c=20, plazo 60 s) | 60.0 | 5 064 | `tiempo`, original intacto |

No se aisló el efecto del tope solo: el segmento tiene fuentes de hasta ~200 tokens por trozo y el costo lo dominan los 5
estilos × 4 hipótesis por trozo, que el plazo corta. Costo: un párrafo legítimo enorme (decenas de miles de caracteres) que
tarde más de 60 s pasa a `tiempo`; se sube con la variable.

## Reproducir
`LEGERE_MODELOS=<raíz con traduccion/<par>> K=1.5 C=20 LEGERE_TRADUCCION_MAX_SEG=0 python benchmark/con_tope.py --gb 8 --
python benchmark/verificacion/traducir-oct22/tope_medir.py BANCO.json SALIDA.json` (no publicado; comparar `SALIDA` con una corrida K=2 C=10),
y `tope_basura.py` (no publicado) para el segmento de basura.

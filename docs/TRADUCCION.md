# Traducción local (extra `[traducir]`)

Opt-in. `import legereocr` no carga el módulo; `Legere().traducir(...)` y `legere traducir` sí.

## Uso

```python
from legereocr import Legere
doc = Legere().traducir("contrato.pdf", a="en", salida="contract_en.md")   # es -> en
doc = Legere().traducir("scan.pdf", a="es", de="en", glosario={"supervisor": ("interventor", "m")})
doc = Legere(dominio="es-legal").traducir("scan.pdf", a="es", glosario="dominio")   # glosario del dominio, pedido
```

```powershell
legere traducir RUTA -o salida.md --a en            # es -> en
legere traducir RUTA -o salida.pdf --a es --de en --glosario-legal --precision fp32
```

Flujo: OCR (un solo pase) -> `segmentos_traducibles` (T1) -> traducción -> `reinsertar`. Pares: `es->en` y `en->es`.
El traductor se construye ANTES del OCR: sin modelos falla enseguida con el mensaje de qué falta.

## Qué hace el traductor

- Opus-MT tc-big (Marian) sobre ONNX Runtime + sentencepiece. Sin torch ni transformers. Haz de 4.
- Protección: números, fechas, códigos, referencias compuestas (`4(1)`), unidades (`km²`) y glosario se sustituyen por
  marcadores antes de traducir y se restauran después. Se prueban 5 estilos de marcador y las hipótesis del haz;
  si ninguna conserva las cifras, el segmento queda SIN traducir (falla seguro) y se informa en
  `doc.diagnostico["traduccion"]["motor"]`.
- Títulos en MAYÚSCULAS se traducen en minúsculas y vuelven a mayúsculas.
- Glosario (`glosario=` dict origen -> destino, o `(destino, "m"|"f")`): las claves no distinguen mayúsculas, aceptan
  plural regular y corrigen el artículo previo al restaurar. Un dict del usuario va solo.
  El glosario legal en->es de contratación estatal (`legereocr/dominios/es_legal_traduccion.py`) es **opt-in**: NO entra
  por tener `dominio="es-legal"`, solo con `glosario="dominio"` (o `"domain"`; exige `dominio=`) o `--glosario-legal` en
  la CLI. La verificación independiente midió -4.73 chrF++ [IC95 -6.20, -3.44] con él en 120 pares de texto legal
  paralelo real (la referencia es español de la UE, no colombiano) y gramática rota alrededor del marcador
  («A acuerdo marco»): úselo solo si su destino es contratación colombiana. Para combinarlo con el propio:
  `glosario={**es_legal.glosario_traduccion("en", "es"), **propio}` (`from legereocr.dominios import es_legal`).
- Párrafos partidos en tabla: si el detector de tablas parte un párrafo en filas de ancho completo consecutivas
  (página torcida), `segmentos_traducibles` las une en UN segmento (cada renglón suelto perdía su contexto y el
  modelo soltaba palabras). Salvaguarda contra la pérdida silenciosa (`traduccion/perdida.py`): meses, días y
  números escritos con letra de la fuente deben reaparecer en la traducción, y la razón de palabras debe caer en
  [0.45, 2.4]; si no, el traductor prueba la siguiente hipótesis del haz y, si ninguna cumple, entrega la que menos
  pierde y lo anota en `doc.diagnostico["traduccion"]["motor"]["contenido_perdido"]` (`{id: [palabras]}`).
- Precisión: `int8` o `fp32` (`precision=`). Ver el informe `benchmark/traduccion/RESULTADOS-t2c-oct22.md`.

## Entrada hostil

Tope de 20 000 caracteres por segmento, 2 000 000 de tokens generados por documento, 510 pasos por frase,
troceo de textos sin puntuación en ventanas de 60 palabras y control de caracteres de control. Pasado un tope el
segmento queda sin traducir con su estado (`demasiado_largo`, `presupuesto`).

Tope de costo por defecto: (a) cada decodificación lleva un tope proporcional a la fuente,
`min(510, ceil(K × tokens_fuente) + C)` (`FACTOR_SALIDA`/`CONSTANTE_SALIDA` en `traduccion/marian.py`, medidos en
`benchmark/verificacion/traducir-oct22/RESULTADOS-tope-oct22.md`); (b) un plazo de reloj por segmento de 60 s
(`LEGERE_TRADUCCION_MAX_SEG`, `0` = sin plazo; `Traductor(plazo_segmento=)`), comprobado dentro del bucle de
decodificación: vencido, el segmento conserva su texto original y queda en el informe con el motivo `tiempo`
(`doc.diagnostico["traduccion"]["motor"]["sin_traducir"]["tiempo"]`). Un párrafo legítimo enorme que necesite más de
60 s por segmento (decenas de miles de caracteres con carga alta) debe subir la variable.

## Modelos

Carpeta `<LEGERE_MODELOS>/traduccion/<modelo>/` (o `modelos_traduccion=` / `--modelos-traduccion`). Registro con
tamaño y sha256 de cada archivo en `legereocr/traduccion/modelos.py`; se verifican al cargar
(`LEGERE_VERIFICAR_MODELOS=0` lo apaga). Los `.spm` se bajan por HTTPS a revisión fija. Los ONNX NO tienen
publicación fiable de terceros: se generan con `scripts/convertir_traduccion.py` (extra de desarrollo
`traducir-conversion`). Alojar nuestros ONNX para descarga directa queda como decisión del proyecto (no hecho).
Licencia de los modelos: CC-BY 4.0, ver `legereocr/recursos/AVISOS-TRADUCCION.txt`.

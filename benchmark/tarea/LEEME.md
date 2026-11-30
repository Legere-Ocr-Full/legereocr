# Prueba de TAREA — extracción ciega de campos (L1-L4)

Mide lo que le importa al consumidor final: **¿desde qué salida de OCR un
extractor (LLM, humano o script) saca más campos correctos?** No mide CER:
mide tarea cumplida.

## Carriles (anonimizados por documento)

| Carril | Qué es |
|---|---|
| A | paddle-espejo, texto crudo (réplica fase0 del entorno de referencia, `.venv-paddle`) |
| B | `legere texto()` — texto plano confiable |
| C | `legere layout_texto()` — cuadrícula espacial |
| D | `legere markdown()` — relaciones (bloques/campos) + tablas como registros (nivel 3) |

Por documento los carriles se barajan (semilla 42) a etiquetas **L1-L4**; el
mapeo real vive en `mapeo.json`, APARTE de `ciego/` — **el extractor no debe
verlo**.

## Corpus (20 documentos-imagen, 225 campos de verdad conocida)

- `doc_01..doc_12` **sintéticos** (`generar.py`, semilla 42): actas,
  formularios con cajas, certificados y órdenes de compra; 8-12 campos c/u
  (expediente, fechas en 3 formatos, montos, nombres ficticios, NITs
  sintéticos, celdas de tabla). Cero datos reales.
- `doc_13..doc_20` **derivados** del corpus GT de fase0 (variante `limpia` de
  8 items nativos): campos curados a mano desde el texto GT y verificados
  visualmente contra el render (`derivados_campos.json`). **PRIVADO**: por eso
  todo este directorio menos los scripts está gitignorado.

## Flujo

```powershell
# 1. corpus (imágenes + campos_gt.json)
.venv\Scripts\python.exe benchmark\tarea\generar.py --corpus
# 2. carril A (venv paddle aparte; reanudable)
.venv-paddle\Scripts\python.exe benchmark\tarea\correr_paddle_tarea.py
# 3. carriles B/C/D (un solo analizar(tablas=True) por doc) + volcado de A
.venv\Scripts\python.exe benchmark\tarea\generar.py --carriles
# 4. paquete ciego (L1-L4 + solicitud.json) y mapeo.json aparte
.venv\Scripts\python.exe benchmark\tarea\generar.py --ciego
```

## El extractor (paso manual/LLM, fuera de este repo)

Entregarle SOLO `ciego/`. Por documento responde un JSON con un objeto por
etiqueta (formato de `solicitud.json`):

```json
{"L1": {"numero_contrato": "...", "fecha_acta": null}, "L2": {...}, "L3": {...}, "L4": {...}}
```

Guardar todo en un único JSON `{"doc_01": {...}, ...}` (o una carpeta con
`doc_NN.json`).

## Puntuación

```powershell
.venv\Scripts\python.exe benchmark\tarea\puntuar.py EXTRACCIONES.json --salida resultado.json
```

Compara contra `campos_gt.json` vía `mapeo.json` con normalización que no
castiga formato (tildes/mayúsculas; fechas → ISO; montos → número; códigos
sin espacios) y reporta exactitud por carril, por tipo de campo, por origen
(sintético/derivado) y por documento.

## Sanidad

`_sanidad_contencion.py` (no publicado) mide el TECHO por carril (¿el valor siquiera aparece
en el texto del carril?). Estado al empaquetar (2026-06-11): A 223/225,
B/C/D 224/225 — los valores no contenidos son confusiones OCR honestas
(glifos confundibles tipo l/I) compartidas por todos los carriles, no fallos
del paquete; el detalle vive en `contencion.json` (privado).

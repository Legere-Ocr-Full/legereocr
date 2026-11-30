# UVDoc: qué empeoró a Legere entre el 18 y el 22-oct (0.081 a 0.089) — 27-oct

Alcance: reproducción, bisección, atribución, intercambio, arreglo. Sin re-correr: la suite rápida completa.

## Reproducción
V1 con perfil `auto` y la verdad anterior del banco UVDoc (25 fotos): **CER 0.0809**. Trampa: en ese cambio la ruta de UVDoc
no respetaba `modelos_dir` (se arregló en V2); en una copia de trabajo hay que fijar `LEGERE_UVDOC` al ONNX o la foto sale sin
desabombar (0.1937). El perfil `auto` es el mismo en todo el tramo para este banco (no es el detector ni el perfil).

## Bisección (`git log --first-parent`, 487 cambios, perfil `auto`, misma verdad)
| versión | fecha | CER |
|---|---|---|
| V1 | 18-oct | 0.0809 |
| V3 | 18-oct | 0.0809 |
| **V4** `niveles tras el aplanado cuando la tinta queda tenue` | 18-oct 17:27 | **0.0891** |
| V5, V6, otra versión ... V7 (22-oct), V8, V9, V10, V11 | | 0.0891 |
| última versión | 27-oct | 0.0894 |
Los puntos aislados 0.0861 (V12) y 0.1221 (otra versión) del barrido grueso son transitorios de otros cambios intermedios; no cambian la atribución.
Contraprueba en la punta: apagar solo esa etapa da **0.0811**.

## Atribución
Un solo cambio: V4 (`pre/niveles.py::niveles_tras_aplanado`, llamado desde `recetas._contraste`). Regla: tras aplanar el fondo,
si la tinta mediana del mapa local es > 100, estira por zona. Se calibró con corpus de sombra (máx 82), no con fotos.
En fotos (desenfoque + JPEG) la «tinta» local sale a 58-155 sobre papel ~250 (razón tinta/papel 0.2-0.68) sin que esté lavada;
la tinta lavada que el cambio quería rescatar tiene razón 0.73-0.87. Dispara en 22 de 25 fotos UVDoc; el estiramiento engruesa y
funde los trazos (ver paneles: más oscuro y pegado) y el CER sube.
Pareado V3 a V4: +0.0082 IC95 [+0.0022, +0.0158]; peores: uv_00039 +0.070, uv_00047 +0.053, uv_00027 +0.029, uv_00029 +0.022.
Paneles original | antes (sin el estiramiento) | después: uv_00047 (tabla): con el estiramiento los dígitos quedan engrosados y las
rayas se funden; no se vio texto inventado ni contenido perdido a la vista, solo trazo más grueso y contraste de fondo mayor.

## Intercambio
Sí. El cambio ganó en el banco de fotometría (sombra + tinta lavada: x4 0.0131 a 0.0025, x6 0.0359 a 0.0020, x2 0.0047 a 0.0003).
Un umbral por razón tinta/papel solo (>= 0.7) pierde x2 (razón 0.52-0.60, solapa con UVDoc), y apagar la etapa en CORD pierde
0.0901 a 0.0948 (3 recibos, no son «foto»). Lo que separa es la bandera de foto.

## Arreglo
`niveles_tras_aplanado(..., razon_min)`; en recetas se pasa `RAZON_TINTA_FOTO = 0.7` **solo si la página entró como foto**
(`era_foto`; tras la corrección de foto el diag ya dice `foto=False`). Fuera de fotos, comportamiento idéntico bit a bit.
| banco | antes | después | delta IC95 pareado |
|---|---|---|---|
| UVDoc (25) | 0.0897 | **0.0812** | -0.0086 [-0.0168, -0.0023], peor página +0.0022 |
| SmartDoc-QA (30) | 0.1474 | 0.1474 | 0 (idéntico) |
| CORD (30) | 0.0901 | 0.0901 | 0 (idéntico) |
| fotometría (216, 18 cond., incluye x2/x4/x6) | 0.0522 | 0.0522 | 0 (idéntico) |
Costo: ninguno (misma llamada, una mediana más). Prueba nueva `test_tras_aplanado_en_foto_exige_razon_tinta_papel`.
Los bancos fotos y UVDoc usan la verdad anterior (`uv_banco_viejo`); el banco de fotos mezclado es `fotos_banco.json` de la remedición.

## Reproducir
`benchmark/fotos/medir_legere_banco.py --banco B --salida S --perfil auto --variantes defecto` bajo `benchmark/con_tope.py --gb 6`;
fotometría: `benchmark/restauracion/fotometria/banco.py` + `medir_banco.py` + `puntuar.py`.

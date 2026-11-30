# Validación de `det_v6_tiny` dentro de los perfiles `equilibrado` y `maximo` (oct 2026)

Pregunta: el detector PP-OCRv6 tiny (1.7 MB, `LEGERE_DET_MODELO=det_v6_tiny`), que en
`RESULTADOS-CATALOGO.md` (no publicado) iguala en CER al default `det_server` con menos tiempo y RAM, ¿conserva la calidad en
tres frentes distintos? Aquí solo se mide **calidad**; los tiempos no se miden (los núcleos estaban compartidos con
otra medición). Hecho el 2026-10-17 sobre una revisión del código de esta versión. No se propone cambiar el default.

## Método

- **Variantes:** `equilibrado` y `maximo`, cada uno con su detector por defecto («default») y con
  `det_v6_tiny` («+tiny»). Nada más cambia. `LEGERE_NIVEL2=1` (configuración `legere-nivel2` de la comparativa).
- **Referencias:** las corridas defaults de la comparativa (`docs/COMPARATIVA-PADDLEOCR.md`), hechas con una revisión del código y con los hilos por defecto. Control de que siguen vigentes: el default se re-corrió en el HEAD actual
  con 4 hilos (`LEGERE_INTRA=4 LEGERE_WORKERS=1`, afinidad `0xFF0000`) sobre las 172 imágenes: el texto reconocido
  es **idéntico en 172/172** en ambos perfiles (CER y deltas = 0). Los hilos tampoco cambian el texto: en 8 imágenes
  (2 bases x 4 estratos, `equilibrado`) hilos por defecto vs 4 hilos = 0 diferencias. Por tanto las referencias
  valen sin re-correr XFUND ni los casos de otra forma.
- **Todas las corridas nuevas** con 4 hilos, 1 worker, afinidad 0xFF0000 y tope duro de 8 GB (pico real
  1.4 GB comprometidos en el GT), modelos de `modelos/`, árbol congelado del HEAD.
- **GT fase 0:** 172 imágenes (43 bases x 4 estratos), `correr_legere.py --configs legere-nivel2
  --sin-repeticiones`; CER micro; deltas A−B con bootstrap pareado por base (`sintetizar.bootstrap_delta`, 1000
  remuestreos); negativo = A mejor. `S` = IC95 no cruza 0. La config nueva solo añade `LEGERE_INTRA/WORKERS` y
  `LEGERE_DET_MODELO` (parche local al `correr_legere.py` del árbol congelado; las variables `LEGERE_*` se
  retiran del entorno antes de cada config).
- **XFUND:** 150 documentos (30 por idioma, es/pt/fr/it/de), `correr_legere_trabajo.py --motor ort`, puntuación
  con `puntuar_xfund.py` (libre de orden; IC95 pareado por documento). Antes de usarlo se comprobó que
  `puntuar_xfund.py` reproduce las cifras del §2.6 de la comparativa (maximo 0.8955 / 0.9229 / 0.0658;
  equilibrado 0.8912 / 0.9172 / 0.0735; delta pareado +0.0057 y −0.0077 con los mismos IC). En XFUND el «estrato»
  es el idioma.
- **13 casos:** `benchmark/validacion/casos13/probar.py` (no publicado; criterio de aprobación por propiedad). Cada caso es
  PASA/FALLA, así que no hay CER ni IC; no se citan lecturas.

## 1. GT fase 0 (172 imágenes): CER micro por estrato

| estrato | equilibrado default | equilibrado +tiny | maximo default | maximo +tiny |
|---|---|---|---|---|
| limpia | 0.0280 | 0.0261 | 0.0260 | 0.0261 |
| leve | 0.0276 | 0.0271 | 0.0272 | 0.0271 |
| media | 0.0290 | 0.0264 | 0.0273 | 0.0264 |
| fuerte | 0.1443 | 0.1142 | 0.1226 | 0.1183 |
| **global** | 0.0572 | 0.0484 | 0.0508 | 0.0495 |
| (nativo) | 0.0619 | 0.0544 | 0.0565 | 0.0555 |
| (sintético) | 0.0403 | 0.0267 | 0.0302 | 0.0274 |

WER micro global: 0.1141 / 0.1056 / 0.1064 / 0.1075 (mismo orden). Incidencias de la corrida: 0 en las cuatro.

### Deltas de CER micro (A−B; negativo = A mejor; IC95 pareado por base)

| estrato | equilibrado +tiny − equilibrado default | equilibrado +tiny − maximo default | maximo +tiny − maximo default | maximo +tiny − equilibrado default |
|---|---|---|---|---|
| limpia | -0.0019 [-0.0051, +0.0013] ns | +0.0000 [-0.0022, +0.0019] ns | +0.0000 [-0.0022, +0.0019] ns | -0.0019 [-0.0052, +0.0013] ns |
| leve | -0.0006 [-0.0047, +0.0039] ns | -0.0001 [-0.0036, +0.0040] ns | -0.0001 [-0.0035, +0.0040] ns | -0.0005 [-0.0047, +0.0040] ns |
| media | -0.0026 [-0.0062, +0.0004] ns | -0.0010 [-0.0029, +0.0009] ns | -0.0009 [-0.0028, +0.0009] ns | -0.0026 [-0.0062, +0.0005] ns |
| fuerte | -0.0301 [-0.0530, -0.0092] **S** | -0.0084 [-0.0311, +0.0151] ns | -0.0043 [-0.0228, +0.0144] ns | -0.0260 [-0.0495, -0.0054] **S** |
| **global** | -0.0088 [-0.0143, -0.0035] **S** | -0.0024 [-0.0086, +0.0042] ns | -0.0013 [-0.0068, +0.0039] ns | -0.0077 [-0.0139, -0.0025] **S** |
| (nativo) | -0.0075 [-0.0136, -0.0020] **S** | -0.0021 [-0.0090, +0.0050] ns | -0.0009 [-0.0070, +0.0052] ns | -0.0063 [-0.0131, -0.0007] **S** |
| (sintético) | -0.0136 [-0.0277, -0.0032] **S** | -0.0035 [-0.0159, +0.0056] ns | -0.0028 [-0.0128, +0.0050] ns | -0.0129 [-0.0264, -0.0031] **S** |

Imágenes con texto distinto de su default: equilibrado 130/172, maximo 129/172.

## 2. XFUND (150 documentos, 45 954 palabras): F1 laxo y CER libre

Valores absolutos (F1 laxo / CER libre):

| estrato (idioma) | equilibrado default | equilibrado +tiny | maximo default | maximo +tiny |
|---|---|---|---|---|
| **global** | 0.9172 / 0.0735 | 0.9221 / 0.0672 | 0.9229 / 0.0658 | 0.9209 / 0.0688 |
| es | 0.9467 / 0.0464 | 0.9533 / 0.0417 | 0.9524 / 0.0434 | 0.9517 / 0.0427 |
| pt | 0.9306 / 0.0632 | 0.9334 / 0.0610 | 0.9376 / 0.0622 | 0.9316 / 0.0640 |
| fr | 0.8824 / 0.1130 | 0.8843 / 0.1070 | 0.8882 / 0.1033 | 0.8847 / 0.1074 |
| it | 0.8875 / 0.1004 | 0.8963 / 0.0911 | 0.8939 / 0.0860 | 0.8951 / 0.0935 |
| de | 0.9436 / 0.0422 | 0.9452 / 0.0338 | 0.9459 / 0.0328 | 0.9435 / 0.0342 |

Deltas (A−B; F1 positivo = A mejor, CER libre negativo = A mejor; IC95 pareado por documento):

**F1 laxo**

| estrato (idioma) | equilibrado +tiny − equilibrado default | maximo +tiny − maximo default | equilibrado +tiny − maximo default | maximo +tiny − equilibrado default |
|---|---|---|---|---|
| **global** | +0.0049 [+0.0023, +0.0077] **S** | -0.0020 [-0.0042, +0.0003] ns | -0.0008 [-0.0031, +0.0015] ns | +0.0037 [+0.0011, +0.0064] **S** |
| es | +0.0066 [+0.0023, +0.0113] **S** | -0.0007 [-0.0044, +0.0025] ns | +0.0009 [-0.0028, +0.0040] ns | +0.0050 [+0.0002, +0.0101] **S** |
| pt | +0.0028 [-0.0020, +0.0078] ns | -0.0060 [-0.0096, -0.0029] **S** | -0.0042 [-0.0087, -0.0005] **S** | +0.0010 [-0.0033, +0.0052] ns |
| fr | +0.0019 [-0.0031, +0.0066] ns | -0.0035 [-0.0101, +0.0025] ns | -0.0039 [-0.0107, +0.0021] ns | +0.0023 [-0.0028, +0.0076] ns |
| it | +0.0088 [+0.0028, +0.0166] **S** | +0.0012 [-0.0040, +0.0070] ns | +0.0024 [-0.0025, +0.0076] ns | +0.0076 [+0.0017, +0.0153] **S** |
| de | +0.0016 [-0.0014, +0.0048] ns | -0.0024 [-0.0064, +0.0019] ns | -0.0007 [-0.0041, +0.0035] ns | -0.0001 [-0.0033, +0.0030] ns |

**CER libre**

| estrato (idioma) | equilibrado +tiny − equilibrado default | maximo +tiny − maximo default | equilibrado +tiny − maximo default | maximo +tiny − equilibrado default |
|---|---|---|---|---|
| **global** | -0.0063 [-0.0116, -0.0020] **S** | +0.0030 [+0.0000, +0.0063] ns | +0.0014 [-0.0015, +0.0046] ns | -0.0047 [-0.0100, -0.0001] **S** |
| es | -0.0047 [-0.0104, +0.0001] ns | -0.0007 [-0.0056, +0.0036] ns | -0.0017 [-0.0065, +0.0024] ns | -0.0037 [-0.0095, +0.0013] ns |
| pt | -0.0022 [-0.0071, +0.0024] ns | +0.0018 [-0.0033, +0.0058] ns | -0.0012 [-0.0064, +0.0029] ns | +0.0008 [-0.0042, +0.0060] ns |
| fr | -0.0060 [-0.0138, +0.0014] ns | +0.0041 [-0.0064, +0.0146] ns | +0.0037 [-0.0077, +0.0148] ns | -0.0056 [-0.0128, +0.0013] ns |
| it | -0.0093 [-0.0288, +0.0034] ns | +0.0075 [+0.0004, +0.0162] **S** | +0.0051 [-0.0019, +0.0136] ns | -0.0069 [-0.0272, +0.0069] ns |
| de | -0.0084 [-0.0167, -0.0018] **S** | +0.0014 [-0.0015, +0.0048] ns | +0.0010 [-0.0014, +0.0040] ns | -0.0080 [-0.0164, -0.0011] **S** |

F1 estricto global: 0.8912 / 0.8957 / 0.8955 / 0.8946 (equilibrado default / +tiny / maximo default / +tiny).

## 3. Los 13 casos (recortes reales; solo PASA/FALLA)

| | equilibrado default | equilibrado +tiny | maximo default | maximo +tiny |
|---|---|---|---|---|
| aprobados | 10/13 | 10/13 | 10/13 | 10/13 |
| fallan | c04b, c04d, c04e | c04b, c04d, c04e | c04b, c04d, c04e | c04b, c04d, c04e |

Casos cuyo veredicto cambia entre variantes: ninguno. Delta de aprobados: 0 en ambos perfiles (13 casos, binario: no aplica IC95).

## 4. Notas y límites

- El catálogo midió con `LEGERE_NIVEL2=0` y perfil `maximo`; aquí se usa `LEGERE_NIVEL2=1` (la configuración de la
  comparativa), así que las cifras de CER no son comparables una a una con `RESULTADOS-CATALOGO.md` (no publicado).
- El corpus GT tiene 43 bases: los IC por estrato son anchos y fuera de «fuerte» casi nada alcanza
  significancia. XFUND (formularios limpios) no discrimina estratos de degradación.
- Las corridas de calidad no sirven para tiempos (hilos y núcleos distintos); los tiempos y la RAM están en «Tiempos y RAM».
- Agregados sin textos: `resultados/v6tiny_gt172.json`, `v6tiny_xfund.json`, `v6tiny_casos.json`. Generador del GT:
  `benchmark/catalogo/comparar_v6tiny.py`.
- Reproducir: árbol del HEAD con una config `legere-nivel2` + `LEGERE_INTRA=4 LEGERE_WORKERS=1
  LEGERE_DET_MODELO=det_v6_tiny` en `correr_legere.py` (ahora basta `--det-modelo det_v6_tiny`); en XFUND y casos, `LEGERE_DET_MODELO=det_v6_tiny` antes de
  crear `Legere`.

## Tiempos y RAM

Medidos el 18-oct-2026 con la máquina sin otros procesos, una revisión del código (con el
reconocedor acelerado). 20 páginas, 3 iteraciones intercaladas, mediana, afinidad `0x5555`, 8 hilos, tope de 8 GB
(`benchmark/con_tope.py`); frío = una página sin calentar. Método completo y Paddle como referencia en
`docs/COMPARATIVA-PADDLEOCR.md` §3. Celdas: `benchmark/comparativa/correr_recursos.py --solo legere-*-tiny ...`.

| celda | s/pág | RAM pico MB | frío: pared s | frío: RAM MB |
|---|---|---|---|---|
| Legere equilibrado (ORT) | 1.51 | 462 | 3.97 | 330 |
| Legere equilibrado + det_v6_tiny (ORT) | 1.34 | 454 | 3.96 | 261 |
| Legere equilibrado + `rapido` | 0.70 | 1520 | 3.23 | 702 |
| Legere equilibrado + det_v6_tiny + `rapido` | 0.67 | 1563 | 3.31 | 752 |
| Legere maximo (ORT) | 2.41 | 1665 | 5.17 | 1286 |
| Legere maximo + det_v6_tiny (ORT) | 1.40 | 497 | 4.00 | 247 |
| Legere maximo + `rapido` | 1.77 | 2259 | 4.42 | 1339 |
| Legere maximo + det_v6_tiny + `rapido` | 0.66 | 1551 | 3.22 | 737 |

Lectura: con `det_v6_tiny` `equilibrado` pasa de 1.51 a 1.34 s/pág (ORT) y `maximo` de 2.41 a 1.40, y `maximo` cae
de 1.7 GB a 0.5 GB de RAM (queda igual que `equilibrado`+tiny: el costo de `maximo` era el detector grande). Con
`rapido` (OpenVINO) las combinaciones con tiny rondan 0.66-0.67 s/pág, con ~1.5 GB. Es una sola sesión en un
máquina compartida; las diferencias de ~0.03 s/pág entre celdas `-tiny` están dentro del ruido.

## Conclusión

Con `det_v6_tiny` el perfil `maximo` queda sin diferencia significativa en GT (−0.0013 CER global), con un retroceso mínimo en XFUND (+0.0030 CER libre; −0.0020 F1 laxo), y `equilibrado` mejora de forma significativa en GT (−0.0088 CER global, −0.0301 en fuerte) y en XFUND (+0.0049 F1 laxo), con los 13 casos idénticos (10/13) en las cuatro variantes; la decisión sobre el default es del dueño.

**Decisión (2026-10-18, del dueño del proyecto):** `det_v6_tiny` pasa a ser el detector de
`equilibrado` y `maximo`, y `auto` elige `equilibrado` en máquinas de 6 GB o más (revisión medida del código).
`det_server` queda disponible con `det_modelo=` y para la escalada opt-in.

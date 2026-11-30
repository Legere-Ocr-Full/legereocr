# Preproceso: paginas grises en BGR y hilos de cv2 (cv2gris) - 21-oct-2026

Medido: H1 y H2 (H3 sin tiempo; ver «Pendiente»). Tiempos CON CARGA de la máquina: valen las razones (A-B-B-A en el mismo proceso,
media geometrica de razones por pagina, IC95 bootstrap). Bancos: GT 172 + XFUND 150 + 13 casos + 20 PDF (olmocr_bench, semilla 3) = 355.

## H1 - paginas grises guardadas como BGR
Fraccion con B==G==R (exacta, todos los pixeles): GT 145/172 (84 %; 129 son PNG de gris real, 43 PNG RGB), XFUND 7/150 (5 %, fotos JPEG
en color), casos 4/13 (diminutos). Escaneos tipo GT: la gran mayoria.
Nucleos medidos en 8 MPx gris (mediana de 6 paginas, 1/2/4/8 hilos de cv2), ms:
| hilos | warp 3 canales | warp 1 canal | merge | resize 3c | resize 1c |
|---|---|---|---|---|---|
| 1 | 264 | 124 | 11 | 43.0 | 15.4 |
| 2 | 169 | 94 | 13 | 29.1 | 11.3 |
| 4 | 96 | 46 | 14 | 19.2 | 7.7 |
| 8 | 58 | 28 | 10 | 12.6 | 7.5 |
Comprobar «es gris» exacto cuesta ~17 ms en 8 MPx (numpy en vistas; las variantes con cv2 split/absdiff son mas lentas, 25-50 ms).
Con esa comprobacion y el merge, `resize` NO compensa (se probo en `reescalar` y se retiro). El warp compensa a pocos hilos.
Adoptado (`legereocr/gris_bgr.py`, `en_un_canal`): `rotar_sin_recorte`, `aplanar_fondo`, `afilar`, mediana de `quitar_ruido`, `niveles_por_zona`
(todo por canal; el bilateral y CLAHE mezclan canales y NO se tocan). Color: descarte en 8 franjas, coste ~0.
A-B-B-A de ingesta+diagnostico+correccion sobre 43 paginas GT, con 2 hilos de cv2 (perfil equilibrado): reloj 0.972 [0.941, 1.007],
CPU del hilo 0.974 [0.948, 0.998]. Con 8 hilos: 1.046 [1.007, 1.085] (peor: la comprobacion no se paga). Ganancia pequena y solo en
paginas que giran o aplanan; en CPU total (lote, donde los nucleos compiten) el ahorro del warp es ~40 %.
Viajar en 1 canal hasta el det/rec: no probado (toca toda la tuberia; el techo es ~17 ms de comprobacion + 11 ms de merge por pagina).
Idea barata pendiente: el encabezado del archivo dice si es PNG gris (ct0) o JPEG de 1 componente (129/172 en GT): bandera gratis
en la ingesta que evitaria la comprobacion.

## H2 - hilos de cv2 con UNA pagina en vuelo
A-B-B-A, 43 paginas GT, ingesta+diag+corregir, 2 hilos (A) contra N (B), atajo gris activo:
| B | reloj total | CPU del hilo |
|---|---|---|
| 4 hilos | 0.882 [0.810, 0.976] | 0.756 |
| 8 hilos | 0.855 [0.795, 0.920] | 0.714 |
Implementado como OPT-IN `LEGERE_CV2_HILOS_SOLO=N` (`paralelo._HilosCv2`): al haber UNA pagina en vuelo en el pool usa N hilos; con 2 o mas
vuelve a `Perfil.cv2_hilos`. Distingue pagina suelta de lote por el contador de paginas en vuelo. En una pagina de ~3 s el ahorro es
~60 ms (2 %); H1 y H2 se solapan (a 8 hilos el atajo gris deja de ganar).

## Identidad
`pycal_huella.py huella` sobre los 355 (base contra la variante, variante con `LEGERE_CV2_HILOS_SOLO=8`): **355 355 distintas 0** (355/355 identicas si es 0, incluida gt_033__fuerte). Suite rapida: 2835 passed, 20 skipped; 1 fallo de tiempo (`test_union_de_costura_no_es_cuadratica_en_python`) que pasa solo (carga).
Pruebas nuevas `tests/test_cv2gris_identidad.py` (11): deteccion exacta, 7 operaciones contra el camino de tres canales, color intacto,
salida de cv2 identica con 1/3/8 hilos, conmutacion de hilos del pool.

## Segunda vuelta - la bandera gris se decide UNA vez (H1, H3; H2 no)
Medido: H1 y H3; H2 (llevar 1 canal hasta det/rec) NO intentada: el resto de etapas mezcla canales o exige 3.
Causa de la ganancia chica de la primera vuelta confirmada: `es_gris_bgr` (~17 ms/8 MPx) se pagaba en cada operacion.
Cambios (`legereocr/gris_bgr.py`, `ingesta/imagenes.py`):
- Registro de arreglos conocidos grises por OBJETO (id + referencia debil, muere con el arreglo): `marcar_gris`. `replicar` marca su
  salida (es gris por construccion), `es_gris_bgr` marca tras una comprobacion positiva. Una copia o una vista NO hereda la bandera.
- Bandera gratis del decodificador: `gris_por_cabecera` (PNG de tipo de color 0/4, JPEG de 1 componente). Se decodifica igual con
  `IMREAD_COLOR` (cv2 ya replica el gris); no hace falta decodificar en gris. Verificado en las 172 imagenes de GT: 129 con cabecera
  gris, 0 con cabecera gris y canales distintos (145 son grises reales; el resto, PNG RGB, cae a la comprobacion unica). No se
  excluyo ningun formato. TIFF y PDF no se marcan por cabecera (la primera comprobacion los registra).
- H3: `reescalar` reduce UN canal y replica cuando la bandera ya es conocida (antes no compensaba por la comprobacion).
Fraccion que toma la ruta gris: GT 145/172 (84 %), XFUND 7/150 (5 %), casos 4/13; por cabecera, 129/172 de GT sin pagar comprobacion.
A-B-B-A (off / primera vuelta / segunda), 40 paginas GT (20 fuerte + 20 leve), ingesta+diagnostico+correccion, 2 hilos de cv2, CON CARGA:
| comparacion | CPU del hilo | reloj |
|---|---|---|
| segunda vs sin atajo | 0.928 [0.898, 0.960] | 0.872 [0.806, 0.943] |
| segunda vs primera | 0.882 [0.850, 0.914] | 0.954 [0.887, 1.025] |
| primera vs sin atajo | 1.052 [1.005, 1.100] | 0.914 [0.825, 1.012] |
La CPU del hilo no cuenta los hilos auxiliares de cv2. Ahorro de CPU > 3 %: se conserva la ruta gris.
Identidad: `pycal_huella.py huella` base contra la variante (con `LEGERE_CV2_HILOS_SOLO=8`) sobre los 355: **355 comparadas, 0 distintas**;
reloj 3.074 -> 2.639 s/pag, razon 0.859 [0.819, 0.900] (con carga, con hilos solos a 8). Pruebas nuevas (4) en `test_cv2gris_identidad.py`.
Reproducir: `benchmark/velocidad/ab_gris.py RAIZ_CORPUS N off,v1,v2,v2,v1,off` bajo `con_tope.py --gb 8`.

## Reproducir
`ab.py`/`abh.py` (A-B-B-A; no publicados), `pycal_huella.py huella LISTA SAL` con `PYCAL_RAIZ`, todo bajo `con_tope.py --gb 8`.

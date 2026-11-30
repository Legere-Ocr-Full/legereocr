# LegereOCR en contenedor

Imagen CPU con la CLI `legere` como punto de entrada. Los modelos ONNX **no** van dentro: se
montan en `/modelos` (solo lectura), así la imagen pesa lo que pesan las dependencias y los
modelos se actualizan sin reconstruir.

## Construir

El contexto de build es el árbol versionado, no la carpeta de trabajo (que trae `modelos/`,
`.venv/` y salidas gitignoradas):

```bash
git archive --format=tar HEAD pyproject.toml README.md legereocr | tar -x -C /tmp/legere-ctx
git archive --format=tar HEAD:servicios/legere Dockerfile constraints.txt | tar -x -C /tmp/legere-ctx
docker build -t legere /tmp/legere-ctx
```

La base va fijada por digest y las dependencias por versión exacta (`constraints.txt`, que
también fija el `setuptools` del build): dos builds del mismo commit instalan lo mismo. Para
actualizarlas, ver el encabezado de `constraints.txt`.

La imagen instala los extras `[rapido]` (OpenVINO), `[word]` y `[excel]`. Con OpenVINO, el motor por defecto
(`LEGERE_MOTOR=auto`) es OpenVINO f32; `-e LEGERE_MOTOR=ort` fuerza ONNX Runtime.

## Usar

El OCR procesa documentos de terceros: el contenedor va sin red, con la raíz de solo lectura,
sin capacidades y sin poder escalar privilegios (SEGURIDAD.md §4). `/tmp` y el home (caché
de grafos en `~/.cache`; OpenVINO escribe ahí su archivo de telemetría) van en tmpfs; las
salidas, en una carpeta montada.

```bash
ENDURECIDO="--network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --tmpfs /tmp:rw,noexec,nosuid,size=256m \
  --tmpfs /home/legere:rw,noexec,nosuid,size=512m,uid=10001,gid=10001"

# hardware visto desde dentro (respeta --cpus y --memory: los lee del cgroup)
docker run --rm --cpus=4 --memory=4g $ENDURECIDO -v "$PWD/modelos:/modelos:ro" legere info

# un documento
docker run --rm $ENDURECIDO -v "$PWD/modelos:/modelos:ro" -v "$PWD:/trabajo" \
  legere ocr escaneo.pdf --json out.json

# un lote: un JSON por entrada en /salida
docker run --rm $ENDURECIDO -v "$PWD/modelos:/modelos:ro" -v "$PWD/entrada:/in:ro" \
  -v "$PWD/salida:/salida" legere lote --perfil equilibrado -s /salida /in/*.png
```

El proceso corre como el usuario `legere` (uid 10001): la carpeta montada para escribir
salidas debe admitir ese uid. `--network none` vale porque los modelos llegan montados: la
descarga (`python -m legereocr.motores.descarga`) se hace fuera del contenedor.

## Perfil y memoria

`auto` elige el perfil con los límites del contenedor, no con los del host. Con menos de 6 GB
de memoria da `minimo` (2 workers × 2 hilos). Desde 6 GB da `equilibrado`. Los dos usan `det_v6_tiny`.
Para fijarlo, pasa `--perfil equilibrado` (o `maximo`). El arena de ONNX Runtime viene apagado
en todos los perfiles, así que la RAM queda plana en un servicio de larga vida. Todas las
variables están en [`docs/CONFIGURACION.md`](../../docs/CONFIGURACION.md).

`pdf` transcrito y `word` guardan la imagen corregida de cada página hasta el final: ~22 MB por
página, 1 GiB en RAM y el resto a disco en `TMPDIR`. El `/tmp` del ejemplo es tmpfs, o sea RAM del
contenedor, y solo tiene 256 MB. Para documentos de más de ~45 páginas, monte un volumen en disco
y apunte `TMPDIR` a él: `-v "$PWD/tmp:/scratch" -e TMPDIR=/scratch` (escribible por el uid 10001).

## Rendimiento

Cifras de varios contenedores repartiéndose una misma máquina: en
[`docs/GUIA-SACARLE-EL-100.md`](../../docs/GUIA-SACARLE-EL-100.md), sección «Contenedores».

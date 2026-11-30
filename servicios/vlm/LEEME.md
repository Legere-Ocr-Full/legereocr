# Servicio VLM (opcional) para el consenso de campos críticos

PaddleOCR-VL-1.6 (0.96 B, GGUF oficial) servido por `llama.cpp server` en un contenedor Docker. Licencia del modelo:
**Apache-2.0** (tarjeta oficial en Hugging Face). La imagen base `ghcr.io/ggml-org/llama.cpp:server` es MIT.

## Cómo levantarlo

1. Descargue los dos archivos del modelo a una carpeta local (no van en el repositorio ni en la imagen):
   `PaddleOCR-VL-1.6-GGUF.gguf` y `PaddleOCR-VL-1.6-GGUF-mmproj.gguf`.
2. Construya la imagen y arranque el contenedor (ajuste `MODELOS` a su carpeta; funciona en cualquier host con Docker):

```bash
MODELOS=/ruta/a/los/gguf
docker build -t legere-vlm:v1 servicios/vlm
docker run -d --name legere-vlm --restart unless-stopped \
  -p 127.0.0.1:8460:8080 -v "$MODELOS":/modelos:ro \
  -e VLM_HILOS=8 --memory 6g legere-vlm:v1
curl http://127.0.0.1:8460/health      # responde cuando el modelo terminó de cargar (20-60 s en frío)
```

- El puerto se publica SOLO en `127.0.0.1`: el servicio no tiene clave de API, así que no lo exponga a la red.
- Variables de la imagen: `VLM_HILOS` (8 por defecto), `VLM_CONTEXTO` (4096) y `VLM_PUERTO` (8080, dentro del contenedor).
- Atiende un recorte a la vez (`-np 1`), con temperatura 0 y sin interfaz web (`arranque.sh`).
- Ver el registro: `docker logs legere-vlm`. Parar y borrar: `docker rm -f legere-vlm`.
- En Windows, use el Docker de su instalación habitual (Docker Desktop o el daemon de WSL) y las mismas órdenes.

## Uso desde Legere

```python
Legere(vlm="http://127.0.0.1:8460")      # o LEGERE_VLM=http://127.0.0.1:8460;  CLI: legere ocr RUTA --vlm URL
```
Sin URL no hay red ni imports pesados (`vlm=False` apaga aunque exista la variable). Presupuesto por página:
`LEGERE_VLM_MAX` (8 renglones; `aplicar_consenso(max_recortes=)`), en orden: valores de la capa relacional, montos,
fechas, cifras/códigos. Una discrepancia NO quita texto: queda en `diagnostico["consenso_vlm"]["discrepancias"]`
(renglón, caja, lectura del reconocedor y del VLM). Uso directo:

```python
from legereocr.consenso import aplicar_consenso
pagina, informe = aplicar_consenso(pagina, imagen_corregida_bgr, "http://127.0.0.1:8460")
```

## Notas

- Costo: ~15-45 s por renglón en CPU (prefill del recorte + generación lenta; cifras en `benchmark/RESULTADOS-VLM.md`).
  Solo se envían recortes de renglones con cifras, fechas o códigos; nunca la página.
- Los recortes viajan por HTTP a localhost; el cliente rechaza hosts no locales salvo `permitir_remoto=True`.

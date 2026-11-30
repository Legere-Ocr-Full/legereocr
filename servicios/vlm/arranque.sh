#!/bin/sh
# Un solo recorte por petición (-np 1), temperatura 0, sin interfaz web. Escucha dentro del contenedor;
# el aislamiento a localhost lo da la publicación del puerto (-p 127.0.0.1:...), ver LEEME.md.
exec /app/llama-server \
  -m /modelos/PaddleOCR-VL-1.6-GGUF.gguf \
  --mmproj /modelos/PaddleOCR-VL-1.6-GGUF-mmproj.gguf \
  --host 0.0.0.0 --port "${VLM_PUERTO}" \
  -t "${VLM_HILOS}" -c "${VLM_CONTEXTO}" -np 1 --temp 0 --no-webui

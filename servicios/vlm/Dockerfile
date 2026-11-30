# Servicio VLM opt-in de LegereOCR: PaddleOCR-VL-1.6 (GGUF) sobre llama.cpp `server`.
# Los pesos NO van en la imagen: se montan en /modelos (solo lectura). Ver LEEME.md.
FROM ghcr.io/ggml-org/llama.cpp:server

ENV VLM_HILOS=8 VLM_CONTEXTO=4096 VLM_PUERTO=8080
COPY arranque.sh /arranque.sh
ENTRYPOINT ["/bin/sh", "/arranque.sh"]

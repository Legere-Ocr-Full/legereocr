# LegereOCR en contenedor (CPU). Los modelos ONNX NO van en la imagen: se montan en /modelos
# (solo lectura). Contexto de build: el árbol versionado (git archive), ver LEEME.md.
# Base fijada por digest (python:3.12-slim, Python 3.12.15, 6-oct-2026): una etiqueta es mutable.
FROM python:3.12-slim@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LEGERE_MODELOS=/modelos

WORKDIR /opt/legere
COPY constraints.txt pyproject.toml README.md ./
COPY legereocr ./legereocr
# [rapido] = OpenVINO: con él LEGERE_MOTOR=auto lo usa; LEGERE_MOTOR=ort fuerza ONNX Runtime.
# [word] y [excel]: sin ellos `legere word` / `legere excel` fallan dentro del contenedor.
# PIP_CONSTRAINT (no -c) para que las versiones fijadas valgan también en el build aislado.
RUN PIP_CONSTRAINT=/opt/legere/constraints.txt pip install ".[rapido,word,excel]" \
    && rm -rf /opt/legere/build \
    && useradd --create-home --uid 10001 legere

USER legere
WORKDIR /trabajo
ENTRYPOINT ["legere"]
CMD ["info"]
